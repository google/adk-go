// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package openapitoolset_test

import (
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"errors"
	"io"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/adk/v2/internal/clientcert"
	"google.golang.org/adk/v2/internal/clientcert/clientcerttest"
	"google.golang.org/adk/v2/tool/openapitoolset"
)

func TestMain(m *testing.M) {
	clientcerttest.PinOff()
	os.Exit(m.Run())
}

type mtlsTestCA struct {
	cert    *x509.Certificate
	key     *ecdsa.PrivateKey
	pemPath string
	pool    *x509.CertPool
}

func newMTLSTestCA(t *testing.T, cn string) *mtlsTestCA {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: cn},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(time.Hour),
		IsCA:                  true,
		BasicConstraintsValid: true,
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	pemBytes := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	pemPath := filepath.Join(t.TempDir(), "ca.pem")
	clientcerttest.WriteFile(t, pemPath, pemBytes)
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(pemBytes) {
		t.Fatal("failed to append test CA cert to pool")
	}
	return &mtlsTestCA{cert: parsed, key: key, pemPath: pemPath, pool: pool}
}

func (ca *mtlsTestCA) issueLeaf(t *testing.T, dnsNames []string, ips []net.IP) tls.Certificate {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(2),
		Subject:      pkix.Name{CommonName: "leaf"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		DNSNames:     dnsNames,
		IPAddresses:  ips,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, ca.cert, &key.PublicKey, ca.key)
	if err != nil {
		t.Fatal(err)
	}
	return tls.Certificate{
		Certificate: [][]byte{der},
		PrivateKey:  key,
	}
}

type rtFunc func(*http.Request) (*http.Response, error)

func (f rtFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func swapDefaultTransport(t *testing.T, rt http.RoundTripper) {
	t.Helper()
	orig := http.DefaultTransport
	http.DefaultTransport = rt
	t.Cleanup(func() { http.DefaultTransport = orig })
}

func okJSONResponse(body string) *http.Response {
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func clientCertDERFromTLSConfig(t *testing.T, cfg *tls.Config) ([]byte, bool) {
	t.Helper()
	if cfg == nil {
		return nil, false
	}
	if cfg.GetClientCertificate == nil {
		return nil, false
	}
	cert, err := cfg.GetClientCertificate(&tls.CertificateRequestInfo{})
	if err != nil {
		t.Fatalf("GetClientCertificate() error = %v", err)
	}
	if cert == nil || len(cert.Certificate) == 0 {
		return nil, false
	}
	return cert.Certificate[0], true
}

func minimalSpec(baseURL string) map[string]any {
	return map[string]any{
		"openapi": "3.0.0",
		"info":    map[string]any{"title": "t", "version": "1"},
		"servers": []any{map[string]any{"url": baseURL}},
		"paths": map[string]any{
			"/v1": map[string]any{
				"get": map[string]any{
					"operationId": "callApi",
					"responses":   map[string]any{"200": map[string]any{"description": "ok"}},
				},
			},
		},
	}
}

func TestNewAndNewTool_TLSConfigValidationAndCloneIsolation(t *testing.T) {
	hc := &http.Client{Transport: rtFunc(func(*http.Request) (*http.Response, error) { return okJSONResponse(`{}`), nil })}
	combos := []struct {
		name               string
		insecureSkipVerify bool
		caBundlePath       string
		tlsConfig          *tls.Config
		httpClient         *http.Client
	}{
		{"skip_and_ca_nil_client", true, "/ca.pem", nil, nil},
		{"skip_and_tls_nil_client", true, "", &tls.Config{}, nil},
		{"ca_and_tls_nil_client", false, "/ca.pem", &tls.Config{}, nil},
		{"all_three_nil_client", true, "/ca.pem", &tls.Config{}, nil},
		{"skip_and_ca_with_client", true, "/ca.pem", nil, hc},
		{"skip_and_tls_with_client", true, "", &tls.Config{}, hc},
		{"ca_and_tls_with_client", false, "/ca.pem", &tls.Config{}, hc},
		{"all_three_with_client", true, "/ca.pem", &tls.Config{}, hc},
	}
	for _, tc := range combos {
		t.Run("New/"+tc.name, func(t *testing.T) {
			ts, err := openapitoolset.New(openapitoolset.Config{
				Spec:               minimalSpec("https://example.com"),
				HTTPClient:         tc.httpClient,
				InsecureSkipVerify: tc.insecureSkipVerify,
				CABundlePath:       tc.caBundlePath,
				TLSConfig:          tc.tlsConfig,
			})
			if ts != nil || !errors.Is(err, openapitoolset.ErrInvalidToolConfig) {
				t.Fatalf("New() = (%v, %v), want (nil, ErrInvalidToolConfig)", ts, err)
			}
		})
		t.Run("NewTool/"+tc.name, func(t *testing.T) {
			rt, err := openapitoolset.NewTool(openapitoolset.ToolConfig{
				Name:               "t",
				Endpoint:           openapitoolset.Endpoint{BaseURL: "https://example.com", Path: "/v1", Method: "get"},
				Operation:          map[string]any{},
				HTTPClient:         tc.httpClient,
				InsecureSkipVerify: tc.insecureSkipVerify,
				CABundlePath:       tc.caBundlePath,
				TLSConfig:          tc.tlsConfig,
			})
			if rt != nil || !errors.Is(err, openapitoolset.ErrInvalidToolConfig) {
				t.Fatalf("NewTool() = (%v, %v), want (nil, ErrInvalidToolConfig)", rt, err)
			}
		})
	}

	// Defensive TLSConfig cloning in New and NewTool.
	poolA := newMTLSTestCA(t, "pool-a").pool
	var seenInfo openapitoolset.RequestInfo
	var hasInfo bool
	swapDefaultTransport(t, rtFunc(func(req *http.Request) (*http.Response, error) {
		seenInfo, hasInfo = openapitoolset.RequestInfoFromContext(req.Context())
		return okJSONResponse(`{"ok":true}`), nil
	}))

	callerTLS := &tls.Config{RootCAs: poolA}
	ts, err := openapitoolset.New(openapitoolset.Config{
		Spec:                      minimalSpec("https://example.com"),
		TLSConfig:                 callerTLS,
		AllowPrivateNetworkAccess: true,
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	callerTLS.InsecureSkipVerify = true
	callerTLS.RootCAs = nil

	toolFromSet, ok := ts.Tool("call_api")
	if !ok {
		t.Fatal("tool call_api not found")
	}
	if _, err := toolFromSet.Run(nil, nil); err != nil {
		t.Fatalf("toolFromSet.Run() error = %v", err)
	}
	if !hasInfo || seenInfo.TLSConfig == nil {
		t.Fatalf("RequestInfo missing TLSConfig: hasInfo=%v info=%+v", hasInfo, seenInfo)
	}
	if seenInfo.TLSConfig.InsecureSkipVerify || seenInfo.TLSConfig.RootCAs != poolA {
		t.Fatalf("New did not clone TLSConfig: InsecureSkipVerify=%v RootCAs match=%v", seenInfo.TLSConfig.InsecureSkipVerify, seenInfo.TLSConfig.RootCAs == poolA)
	}

	callerTLS2 := &tls.Config{RootCAs: poolA}
	rt, err := openapitoolset.NewTool(openapitoolset.ToolConfig{
		Name:                      "t",
		Endpoint:                  openapitoolset.Endpoint{BaseURL: "https://example.com", Path: "/v1", Method: "get"},
		Operation:                 map[string]any{},
		TLSConfig:                 callerTLS2,
		AllowPrivateNetworkAccess: true,
	})
	if err != nil {
		t.Fatalf("NewTool() error = %v", err)
	}
	callerTLS2.InsecureSkipVerify = true
	callerTLS2.RootCAs = nil
	seenInfo, hasInfo = openapitoolset.RequestInfo{}, false
	if _, err := rt.Run(nil, nil); err != nil {
		t.Fatalf("rt.Run() error = %v", err)
	}
	if !hasInfo || seenInfo.TLSConfig == nil {
		t.Fatalf("RequestInfo missing TLSConfig: hasInfo=%v info=%+v", hasInfo, seenInfo)
	}
	if seenInfo.TLSConfig.InsecureSkipVerify || seenInfo.TLSConfig.RootCAs != poolA {
		t.Fatalf("NewTool did not clone TLSConfig: InsecureSkipVerify=%v RootCAs match=%v", seenInfo.TLSConfig.InsecureSkipVerify, seenInfo.TLSConfig.RootCAs == poolA)
	}

	// RequestInfoFromContext returns a defensive clone of TLSConfig on each read.
	var infoAfterMut openapitoolset.RequestInfo
	var hasInfoAfterMut bool
	swapDefaultTransport(t, rtFunc(func(req *http.Request) (*http.Response, error) {
		info1, ok1 := openapitoolset.RequestInfoFromContext(req.Context())
		if !ok1 || info1.TLSConfig == nil {
			t.Errorf("first RequestInfoFromContext = (%+v, %v), want non-nil TLSConfig", info1, ok1)
			return okJSONResponse(`{}`), nil
		}
		info1.TLSConfig.InsecureSkipVerify = true
		info1.TLSConfig.ServerName = "mutated.example.test"
		infoAfterMut, hasInfoAfterMut = openapitoolset.RequestInfoFromContext(req.Context())
		return okJSONResponse(`{"ok":true}`), nil
	}))
	if _, err := rt.Run(nil, nil); err != nil {
		t.Fatalf("rt.Run() for RequestInfo clone check error = %v", err)
	}
	if !hasInfoAfterMut || infoAfterMut.TLSConfig == nil {
		t.Fatalf("second RequestInfoFromContext = (%+v, %v), want non-nil TLSConfig", infoAfterMut, hasInfoAfterMut)
	}
	if infoAfterMut.TLSConfig.InsecureSkipVerify || infoAfterMut.TLSConfig.ServerName != "" || infoAfterMut.TLSConfig.RootCAs != poolA {
		t.Fatalf("RequestInfoFromContext leaked mutation: InsecureSkipVerify=%v ServerName=%q RootCAs match=%v",
			infoAfterMut.TLSConfig.InsecureSkipVerify, infoAfterMut.TLSConfig.ServerName, infoAfterMut.TLSConfig.RootCAs == poolA)
	}
}

func TestRun_DefaultClientMTLSRealTLSHandshakeAndVerifyModes(t *testing.T) {
	clientcert.ClearCache()
	t.Cleanup(clientcert.ClearCache)
	clearProxyEnv(t)

	cfgPath, clientDER := clientcerttest.Workload(t)
	clientCertParsed, err := x509.ParseCertificate(clientDER)
	if err != nil {
		t.Fatal(err)
	}
	clientPool := x509.NewCertPool()
	clientPool.AddCert(clientCertParsed)

	serverCA := newMTLSTestCA(t, "test-server-ca")
	distinctClientCA := newMTLSTestCA(t, "distinct-client-ca")

	serverLeaf := serverCA.issueLeaf(t,
		[]string{"aiplatform.mtls.googleapis.com", "aiplatform.googleapis.com", "api.example.com"},
		[]net.IP{net.ParseIP("127.0.0.1")},
	)

	dialToAddr := func(targetAddr string) *http.Transport {
		tr := http.DefaultTransport.(*http.Transport).Clone()
		d := &net.Dialer{Timeout: 5 * time.Second}
		tr.DialContext = func(ctx context.Context, network, _ string) (net.Conn, error) {
			return d.DialContext(ctx, network, targetAddr)
		}
		return tr
	}

	// Subtest 1: Real mTLS server requiring verified client cert + Run and RunRaw.
	t.Run("real_mtls_handshake_and_run_raw", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		var (
			mu         sync.Mutex
			seenHost   string
			seenSNI    string
			seenPeers  [][]byte
			returnList atomic.Bool
		)
		srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			seenHost = r.Host
			seenSNI = r.TLS.ServerName
			seenPeers = nil
			for _, c := range r.TLS.PeerCertificates {
				seenPeers = append(seenPeers, c.Raw)
			}
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			if returnList.Load() {
				_, _ = io.WriteString(w, `["a"]`)
				return
			}
			_, _ = io.WriteString(w, `{"ok":true}`)
		}))
		srv.TLS = &tls.Config{
			Certificates: []tls.Certificate{serverLeaf},
			ClientAuth:   tls.RequireAndVerifyClientCert,
			ClientCAs:    clientPool,
		}
		srv.StartTLS()
		t.Cleanup(srv.Close)

		_, port, err := net.SplitHostPort(srv.Listener.Addr().String())
		if err != nil {
			t.Fatal(err)
		}
		swapDefaultTransport(t, dialToAddr(srv.Listener.Addr().String()))

		rt := newTool(t, openapitoolset.ToolConfig{
			Name:                      "mtls_call",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com:" + port, Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			CABundlePath:              serverCA.pemPath,
			AllowPrivateNetworkAccess: true,
		})
		got, err := rt.Run(nil, nil)
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if got["ok"] != true {
			t.Fatalf("Run() = %v, want {ok: true}", got)
		}
		mu.Lock()
		if len(seenPeers) != 1 || !bytes.Equal(seenPeers[0], clientDER) {
			t.Fatalf("server saw %d peer certs (match=%v), want 1 matching clientDER", len(seenPeers), len(seenPeers) == 1 && bytes.Equal(seenPeers[0], clientDER))
		}
		if wantHost := "aiplatform.mtls.googleapis.com:" + port; seenHost != wantHost {
			t.Errorf("server r.Host = %q, want %q", seenHost, wantHost)
		}
		if seenSNI != "aiplatform.mtls.googleapis.com" {
			t.Errorf("server r.TLS.ServerName = %q, want aiplatform.mtls.googleapis.com", seenSNI)
		}
		mu.Unlock()

		returnList.Store(true)
		raw, err := rt.RunRaw(nil, nil)
		if err != nil {
			t.Fatalf("RunRaw() error = %v", err)
		}
		arr, ok := raw.([]any)
		if !ok || len(arr) != 1 || arr[0] != "a" {
			t.Fatalf("RunRaw() = %#v, want []any{\"a\"}", raw)
		}
	})

	// Subtest 2: Server with RequestClientCert + non-empty DISTINCT ClientCAs still receives client cert.
	t.Run("distinct_client_cas_still_receives_client_cert", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		var seenPeers [][]byte
		srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			for _, c := range r.TLS.PeerCertificates {
				seenPeers = append(seenPeers, c.Raw)
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		}))
		srv.TLS = &tls.Config{
			Certificates: []tls.Certificate{serverLeaf},
			ClientAuth:   tls.RequestClientCert,
			ClientCAs:    distinctClientCA.pool,
		}
		srv.StartTLS()
		t.Cleanup(srv.Close)

		_, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
		swapDefaultTransport(t, dialToAddr(srv.Listener.Addr().String()))

		rt := newTool(t, openapitoolset.ToolConfig{
			Name:                      "mtls_distinct_ca",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com:" + port, Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			CABundlePath:              serverCA.pemPath,
			AllowPrivateNetworkAccess: true,
		})
		if _, err := rt.Run(nil, nil); err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if len(seenPeers) != 1 || !bytes.Equal(seenPeers[0], clientDER) {
			t.Fatalf("server with distinct ClientCAs saw %d peer certs, want 1 matching clientDER", len(seenPeers))
		}
	})

	// Subtest 3: Directory CABundlePath (valid directory succeeds, empty directory fails).
	t.Run("directory_ca_bundle", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		var seenPeers [][]byte
		srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			for _, c := range r.TLS.PeerCertificates {
				seenPeers = append(seenPeers, c.Raw)
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		}))
		srv.TLS = &tls.Config{
			Certificates: []tls.Certificate{serverLeaf},
			ClientAuth:   tls.RequestClientCert,
		}
		srv.StartTLS()
		t.Cleanup(srv.Close)

		_, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
		swapDefaultTransport(t, dialToAddr(srv.Listener.Addr().String()))

		caDir := t.TempDir()
		if err := os.Mkdir(filepath.Join(caDir, "nested"), 0o700); err != nil {
			t.Fatal(err)
		}
		caBytes, err := os.ReadFile(serverCA.pemPath)
		if err != nil {
			t.Fatal(err)
		}
		clientcerttest.WriteFile(t, filepath.Join(caDir, "root.pem"), caBytes)
		clientcerttest.WriteFile(t, filepath.Join(caDir, "notes.txt"), []byte("not a cert"))

		rt := newTool(t, openapitoolset.ToolConfig{
			Name:                      "mtls_dir_ca",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com:" + port, Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			CABundlePath:              caDir,
			AllowPrivateNetworkAccess: true,
		})
		if _, err := rt.Run(nil, nil); err != nil {
			t.Fatalf("Run(valid CA dir) error = %v", err)
		}
		if len(seenPeers) != 1 || !bytes.Equal(seenPeers[0], clientDER) {
			t.Fatalf("valid CA dir saw %d peer certs, want 1 matching clientDER", len(seenPeers))
		}

		emptyDir := t.TempDir()
		rtEmpty := newTool(t, openapitoolset.ToolConfig{
			Name:                      "mtls_empty_dir",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com:" + port, Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			CABundlePath:              emptyDir,
			AllowPrivateNetworkAccess: true,
		})
		if _, err := rtEmpty.Run(nil, nil); err == nil {
			t.Fatalf("Run(empty CA dir) succeeded, want error")
		}
		if _, err := rtEmpty.RunRaw(nil, nil); err == nil {
			t.Fatalf("RunRaw(empty CA dir) succeeded, want error")
		}
	})

	// Subtest 4: Toolset with InsecureSkipVerify + prefixed tool copy.
	t.Run("toolset_insecure_skip_verify_prefixed", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		var seenPeers [][]byte
		srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			for _, c := range r.TLS.PeerCertificates {
				seenPeers = append(seenPeers, c.Raw)
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		}))
		srv.TLS = &tls.Config{
			Certificates: []tls.Certificate{serverLeaf},
			ClientAuth:   tls.RequestClientCert,
		}
		srv.StartTLS()
		t.Cleanup(srv.Close)

		_, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
		swapDefaultTransport(t, dialToAddr(srv.Listener.Addr().String()))

		ts, err := openapitoolset.New(openapitoolset.Config{
			Spec:                      minimalSpec("https://aiplatform.googleapis.com:" + port),
			ToolNamePrefix:            "gcp",
			InsecureSkipVerify:        true,
			AllowPrivateNetworkAccess: true,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		tools, err := ts.Tools(nil)
		if err != nil || len(tools) != 1 {
			t.Fatalf("Tools() = (%d, %v), want (1, nil)", len(tools), err)
		}
		prefixed, ok := tools[0].(*openapitoolset.RESTAPITool)
		if !ok || prefixed.Name() != "gcp_call_api" {
			t.Fatalf("unexpected tool %v", tools[0].Name())
		}
		if _, err := prefixed.Run(nil, nil); err != nil {
			t.Fatalf("prefixed.Run() error = %v", err)
		}
		if len(seenPeers) != 1 || !bytes.Equal(seenPeers[0], clientDER) {
			t.Fatalf("Toolset InsecureSkipVerify saw %d peer certs, want 1 matching clientDER", len(seenPeers))
		}
	})

	// Subtest 5: Direct loopback plain-TLS CABundlePath / InsecureSkipVerify, non-Google, and mTLS-off.
	t.Run("plain_tls_loopback_non_google_and_mtls_off", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		var peerCounts []int
		srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			peerCounts = append(peerCounts, len(r.TLS.PeerCertificates))
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		}))
		srv.TLS = &tls.Config{
			Certificates: []tls.Certificate{serverLeaf},
			ClientAuth:   tls.RequestClientCert,
		}
		srv.StartTLS()
		t.Cleanup(srv.Close)

		// Direct loopback with untouched default transport.
		rtLoopCA := newTool(t, openapitoolset.ToolConfig{
			Name:                      "loop_ca",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			CABundlePath:              serverCA.pemPath,
			AllowPrivateNetworkAccess: true,
		})
		if _, err := rtLoopCA.Run(nil, nil); err != nil {
			t.Fatalf("loopback CABundlePath Run() error = %v", err)
		}
		rtLoopSkip := newTool(t, openapitoolset.ToolConfig{
			Name:                      "loop_skip",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			InsecureSkipVerify:        true,
			AllowPrivateNetworkAccess: true,
		})
		if _, err := rtLoopSkip.Run(nil, nil); err != nil {
			t.Fatalf("loopback InsecureSkipVerify Run() error = %v", err)
		}

		// Non-Google host and Google host with mTLS disabled.
		_, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
		swapDefaultTransport(t, dialToAddr(srv.Listener.Addr().String()))

		rtNonGoogle := newTool(t, openapitoolset.ToolConfig{
			Name:                      "non_google",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: "https://api.example.com:" + port, Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			CABundlePath:              serverCA.pemPath,
			AllowPrivateNetworkAccess: true,
		})
		if _, err := rtNonGoogle.Run(nil, nil); err != nil {
			t.Fatalf("non-Google Run() error = %v", err)
		}

		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "false")
		rtOff := newTool(t, openapitoolset.ToolConfig{
			Name:                      "mtls_off",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com:" + port, Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			CABundlePath:              serverCA.pemPath,
			AllowPrivateNetworkAccess: true,
		})
		if _, err := rtOff.Run(nil, nil); err != nil {
			t.Fatalf("mTLS-off Run() error = %v", err)
		}

		if len(peerCounts) != 4 {
			t.Fatalf("expected 4 requests, got %d", len(peerCounts))
		}
		for i, c := range peerCounts {
			if c != 0 {
				t.Errorf("request %d presented %d client certs, want 0", i+1, c)
			}
		}
	})

	// Subtest 6: Invalid CABundlePath errors propagate loudly with 0 requests sent.
	t.Run("invalid_ca_bundle_errors_propagate", func(t *testing.T) {
		clientcert.ClearCache()
		var reqs atomic.Int64
		swapDefaultTransport(t, rtFunc(func(*http.Request) (*http.Response, error) {
			reqs.Add(1)
			return okJSONResponse(`{}`), nil
		}))

		badPEM := filepath.Join(t.TempDir(), "bad.pem")
		clientcerttest.WriteFile(t, badPEM, []byte("not valid pem"))
		missingPEM := filepath.Join(t.TempDir(), "missing.pem")

		for _, caPath := range []string{missingPEM, badPEM} {
			for _, tc := range []struct {
				name    string
				baseURL string
				certEnv string
			}{
				{"google_mtls_on", "https://aiplatform.googleapis.com", "true"},
				{"google_mtls_off", "https://aiplatform.googleapis.com", "false"},
				{"non_google", "https://api.example.com", "true"},
			} {
				clientcert.ClearCache()
				clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", tc.certEnv)
				clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)
				rt := newTool(t, openapitoolset.ToolConfig{
					Name:                      "bad_ca",
					Endpoint:                  openapitoolset.Endpoint{BaseURL: tc.baseURL, Path: "/v1", Method: "get"},
					Operation:                 map[string]any{},
					CABundlePath:              caPath,
					AllowPrivateNetworkAccess: true,
				})
				if _, err := rt.Run(nil, nil); err == nil {
					t.Errorf("Run(%s, %s) succeeded, want error", tc.name, filepath.Base(caPath))
				}
				if _, err := rt.RunRaw(nil, nil); err == nil {
					t.Errorf("RunRaw(%s, %s) succeeded, want error", tc.name, filepath.Base(caPath))
				}
			}
		}
		if reqs.Load() != 0 {
			t.Fatalf("sent %d requests on invalid CABundlePath, want 0", reqs.Load())
		}
	})

	// Subtest 7: HTTPClient != nil opts out of default mTLS completely.
	t.Run("http_client_opts_out", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		var (
			seenURLHost string
			seenInfo    openapitoolset.RequestInfo
			hasInfo     bool
		)
		customClient := &http.Client{
			Transport: rtFunc(func(req *http.Request) (*http.Response, error) {
				seenURLHost = req.URL.Host
				seenInfo, hasInfo = openapitoolset.RequestInfoFromContext(req.Context())
				return okJSONResponse(`{"ok":true}`), nil
			}),
		}

		// AllowPrivateNetworkAccess: true -> no RequestInfo attached, host not rewritten.
		rtPriv := newTool(t, openapitoolset.ToolConfig{
			Name:                      "custom_priv",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com", Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			HTTPClient:                customClient,
			AllowPrivateNetworkAccess: true,
		})
		if _, err := rtPriv.Run(nil, nil); err != nil {
			t.Fatalf("Run(AllowPrivate=true) error = %v", err)
		}
		if seenURLHost != "aiplatform.googleapis.com" {
			t.Errorf("seenURLHost = %q, want aiplatform.googleapis.com", seenURLHost)
		}
		if hasInfo {
			t.Errorf("RequestInfoFromContext = (%+v, true), want (zero, false)", seenInfo)
		}

		// AllowPrivateNetworkAccess: false -> RequestInfo present with TLSConfig == nil, host not rewritten.
		var lookedUp string
		rtSSRF := newTool(t, openapitoolset.ToolConfig{
			Name:       "custom_ssrf",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com", Path: "/v1", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: customClient,
			LookupHost: func(_ context.Context, host string) ([]netip.Addr, error) {
				lookedUp = host
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			},
		})
		if _, err := rtSSRF.Run(nil, nil); err != nil {
			t.Fatalf("Run(AllowPrivate=false) error = %v", err)
		}
		if lookedUp != "aiplatform.googleapis.com" {
			t.Errorf("LookupHost = %q, want aiplatform.googleapis.com", lookedUp)
		}
		if !hasInfo || seenInfo.TLSConfig != nil {
			t.Errorf("RequestInfo = (%+v, %v), want hasInfo=true and TLSConfig=nil", seenInfo, hasInfo)
		}
	})

	// Subtest 8: Toolset with CABundlePath forwards custom CA bundle to generated tools.
	t.Run("toolset_ca_bundle_path", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		var seenPeers [][]byte
		srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			for _, c := range r.TLS.PeerCertificates {
				seenPeers = append(seenPeers, c.Raw)
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		}))
		srv.TLS = &tls.Config{
			Certificates: []tls.Certificate{serverLeaf},
			ClientAuth:   tls.RequestClientCert,
		}
		srv.StartTLS()
		t.Cleanup(srv.Close)

		_, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
		swapDefaultTransport(t, dialToAddr(srv.Listener.Addr().String()))

		ts, err := openapitoolset.New(openapitoolset.Config{
			Spec:                      minimalSpec("https://aiplatform.googleapis.com:" + port),
			CABundlePath:              serverCA.pemPath,
			AllowPrivateNetworkAccess: true,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		toolFromSet, ok := ts.Tool("call_api")
		if !ok {
			t.Fatal("tool call_api not found")
		}
		got, err := toolFromSet.Run(nil, nil)
		if err != nil {
			t.Fatalf("toolFromSet.Run() error = %v", err)
		}
		if got["ok"] != true {
			t.Fatalf("toolFromSet.Run() = %v, want {ok: true}", got)
		}
		if len(seenPeers) != 1 || !bytes.Equal(seenPeers[0], clientDER) {
			t.Fatalf("Toolset CABundlePath saw %d peer certs, want 1 matching clientDER", len(seenPeers))
		}
	})
}

func TestRun_PreSSRFMTLSRewriteEdgesAndCancellation(t *testing.T) {
	clientcert.ClearCache()
	t.Cleanup(clientcert.ClearCache)
	clearProxyEnv(t)

	cfgPath, clientDER := clientcerttest.Workload(t)
	serverCA := newMTLSTestCA(t, "ssrf-ca")

	// Subtest 1: Happy-path pre-SSRF rewrite pins mTLS host to 8.8.8.8 with SNI and client cert.
	t.Run("happy_path_pre_ssrf_rewrite_and_pinning", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		var (
			lookedUp string
			seenReq  *http.Request
			seenInfo openapitoolset.RequestInfo
		)
		swapDefaultTransport(t, rtFunc(func(req *http.Request) (*http.Response, error) {
			seenReq = req
			seenInfo, _ = openapitoolset.RequestInfoFromContext(req.Context())
			return okJSONResponse(`{"ok":true}`), nil
		}))

		rt := newTool(t, openapitoolset.ToolConfig{
			Name:      "pin_mtls",
			Endpoint:  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com", Path: "/v1/models", Method: "get"},
			Operation: map[string]any{},
			LookupHost: func(_ context.Context, host string) ([]netip.Addr, error) {
				lookedUp = host
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			},
		})
		if _, err := rt.Run(nil, nil); err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if lookedUp != "aiplatform.mtls.googleapis.com" {
			t.Errorf("LookupHost = %q, want aiplatform.mtls.googleapis.com", lookedUp)
		}
		if seenReq.URL.Host != "8.8.8.8" || seenReq.Host != "aiplatform.mtls.googleapis.com" {
			t.Errorf("req.URL.Host=%q req.Host=%q, want 8.8.8.8 / aiplatform.mtls.googleapis.com", seenReq.URL.Host, seenReq.Host)
		}
		if seenInfo.ServerName != "aiplatform.mtls.googleapis.com" {
			t.Errorf("info.ServerName = %q, want aiplatform.mtls.googleapis.com", seenInfo.ServerName)
		}
		if seenInfo.TLSConfig == nil || seenInfo.TLSConfig.ServerName != "aiplatform.mtls.googleapis.com" {
			t.Errorf("info.TLSConfig.ServerName = %v, want aiplatform.mtls.googleapis.com", seenInfo.TLSConfig)
		}
		gotDER, ok := clientCertDERFromTLSConfig(t, seenInfo.TLSConfig)
		if !ok || !bytes.Equal(gotDER, clientDER) {
			t.Fatalf("info.TLSConfig missing expected clientDER")
		}
	})

	// Subtest 2: Rewritten mTLS host resolving to private IP is refused with 0 HTTP requests.
	t.Run("private_ip_refused_on_rewritten_host", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		var (
			lookedUp string
			reqs     int
		)
		swapDefaultTransport(t, rtFunc(func(*http.Request) (*http.Response, error) {
			reqs++
			return okJSONResponse(`{}`), nil
		}))
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:      "pin_private",
			Endpoint:  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com", Path: "/v1", Method: "get"},
			Operation: map[string]any{},
			LookupHost: func(_ context.Context, host string) ([]netip.Addr, error) {
				lookedUp = host
				return []netip.Addr{netip.MustParseAddr("127.0.0.1")}, nil
			},
		})
		res, err := rt.Run(nil, nil)
		if err != nil {
			t.Fatalf("Run() error = %v, want nil (model-facing error map)", err)
		}
		if _, ok := res["error"]; !ok {
			t.Fatalf("Run() = %v, want error map", res)
		}
		if reqs != 0 {
			t.Errorf("HTTP requests = %d, want 0", reqs)
		}
		if lookedUp != "aiplatform.mtls.googleapis.com" {
			t.Errorf("LookupHost = %q, want aiplatform.mtls.googleapis.com", lookedUp)
		}
	})

	// Subtest 3: GOOGLE_API_USE_MTLS_ENDPOINT=never and multi-region us.rep pin unrewritten host with client cert.
	t.Run("never_and_multi_region_pin_without_rewrite", func(t *testing.T) {
		for _, tc := range []struct {
			name     string
			baseURL  string
			mtlsEnv  string
			wantHost string
		}{
			{"endpoint_never", "https://aiplatform.googleapis.com", "never", "aiplatform.googleapis.com"},
			{"multi_region_us_rep", "https://aiplatform.us.rep.googleapis.com", clientcerttest.Unset, "aiplatform.us.rep.googleapis.com"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				clientcert.ClearCache()
				clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
				clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", tc.mtlsEnv)
				clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

				var (
					lookedUp string
					seenReq  *http.Request
					seenInfo openapitoolset.RequestInfo
				)
				swapDefaultTransport(t, rtFunc(func(req *http.Request) (*http.Response, error) {
					seenReq = req
					seenInfo, _ = openapitoolset.RequestInfoFromContext(req.Context())
					return okJSONResponse(`{"ok":true}`), nil
				}))
				rt := newTool(t, openapitoolset.ToolConfig{
					Name:      "pin_no_rewrite",
					Endpoint:  openapitoolset.Endpoint{BaseURL: tc.baseURL, Path: "/v1", Method: "get"},
					Operation: map[string]any{},
					LookupHost: func(_ context.Context, host string) ([]netip.Addr, error) {
						lookedUp = host
						return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
					},
				})
				if _, err := rt.Run(nil, nil); err != nil {
					t.Fatalf("Run() error = %v", err)
				}
				if lookedUp != tc.wantHost {
					t.Errorf("LookupHost = %q, want %q", lookedUp, tc.wantHost)
				}
				if seenReq.URL.Host != "8.8.8.8" || seenReq.Host != tc.wantHost || seenInfo.ServerName != tc.wantHost {
					t.Errorf("pinned mismatch: urlHost=%q reqHost=%q sni=%q want %q", seenReq.URL.Host, seenReq.Host, seenInfo.ServerName, tc.wantHost)
				}
				gotDER, ok := clientCertDERFromTLSConfig(t, seenInfo.TLSConfig)
				if !ok || !bytes.Equal(gotDER, clientDER) {
					t.Fatalf("clientDER not presented on pinned request")
				}
			})
		}
	})

	// Subtest 4: B9 + CABundlePath vs B9 + TLSConfig opt-out.
	t.Run("ssrf_with_ca_bundle_and_tls_config_opt_out", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		var (
			lookedUp string
			seenInfo openapitoolset.RequestInfo
		)
		swapDefaultTransport(t, rtFunc(func(req *http.Request) (*http.Response, error) {
			seenInfo, _ = openapitoolset.RequestInfoFromContext(req.Context())
			return okJSONResponse(`{"ok":true}`), nil
		}))

		// CABundlePath keeps mTLS rewrite and client cert + RootCAs.
		rtCA := newTool(t, openapitoolset.ToolConfig{
			Name:         "pin_ca",
			Endpoint:     openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com", Path: "/v1", Method: "get"},
			Operation:    map[string]any{},
			CABundlePath: serverCA.pemPath,
			LookupHost: func(_ context.Context, host string) ([]netip.Addr, error) {
				lookedUp = host
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			},
		})
		if _, err := rtCA.Run(nil, nil); err != nil {
			t.Fatalf("rtCA.Run() error = %v", err)
		}
		if lookedUp != "aiplatform.mtls.googleapis.com" || seenInfo.ServerName != "aiplatform.mtls.googleapis.com" {
			t.Errorf("CA bundle SSRF: lookup=%q sni=%q", lookedUp, seenInfo.ServerName)
		}
		if seenInfo.TLSConfig == nil || seenInfo.TLSConfig.RootCAs == nil {
			t.Fatalf("CA bundle SSRF missing RootCAs")
		}
		gotDER, ok := clientCertDERFromTLSConfig(t, seenInfo.TLSConfig)
		if !ok || !bytes.Equal(gotDER, clientDER) {
			t.Fatalf("CA bundle SSRF missing clientDER")
		}

		// TLSConfig opts out of mTLS rewrite and client cert.
		lookedUp = ""
		seenInfo = openapitoolset.RequestInfo{}
		rtTLS := newTool(t, openapitoolset.ToolConfig{
			Name:      "pin_tls",
			Endpoint:  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com", Path: "/v1", Method: "get"},
			Operation: map[string]any{},
			TLSConfig: &tls.Config{RootCAs: serverCA.pool},
			LookupHost: func(_ context.Context, host string) ([]netip.Addr, error) {
				lookedUp = host
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			},
		})
		if _, err := rtTLS.Run(nil, nil); err != nil {
			t.Fatalf("rtTLS.Run() error = %v", err)
		}
		if lookedUp != "aiplatform.googleapis.com" || seenInfo.ServerName != "aiplatform.googleapis.com" {
			t.Errorf("TLSConfig SSRF: lookup=%q sni=%q, want aiplatform.googleapis.com", lookedUp, seenInfo.ServerName)
		}
		if seenInfo.TLSConfig == nil || seenInfo.TLSConfig.GetClientCertificate != nil || len(seenInfo.TLSConfig.Certificates) != 0 {
			t.Fatalf("TLSConfig opt-out should not attach default client cert: %+v", seenInfo.TLSConfig)
		}
	})

	// Subtest 5: B9 + outbound Proxy.
	t.Run("ssrf_with_proxy", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		proxyURL, _ := url.Parse("http://proxy.example.com:8080")
		var (
			lookedUp string
			seenReq  *http.Request
			seenInfo openapitoolset.RequestInfo
		)
		swapDefaultTransport(t, rtFunc(func(req *http.Request) (*http.Response, error) {
			seenReq = req
			seenInfo, _ = openapitoolset.RequestInfoFromContext(req.Context())
			return okJSONResponse(`{"ok":true}`), nil
		}))

		rt := newTool(t, openapitoolset.ToolConfig{
			Name:      "pin_proxy",
			Endpoint:  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com", Path: "/v1", Method: "get"},
			Operation: map[string]any{},
			Proxy:     func(*http.Request) (*url.URL, error) { return proxyURL, nil },
			LookupHost: func(_ context.Context, host string) ([]netip.Addr, error) {
				lookedUp = host
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			},
		})
		if _, err := rt.Run(nil, nil); err != nil {
			t.Fatalf("Run(proxy) error = %v", err)
		}
		if lookedUp != "aiplatform.mtls.googleapis.com" {
			t.Errorf("LookupHost = %q, want aiplatform.mtls.googleapis.com", lookedUp)
		}
		if seenReq.URL.Host != "aiplatform.mtls.googleapis.com" || seenReq.Host != "aiplatform.mtls.googleapis.com" {
			t.Errorf("proxied req host mismatch: url=%q host=%q", seenReq.URL.Host, seenReq.Host)
		}
		if seenInfo.Proxy == nil || seenInfo.Proxy.String() != "http://proxy.example.com:8080" || seenInfo.ServerName != "" {
			t.Errorf("proxied RequestInfo mismatch: proxy=%v sni=%q", seenInfo.Proxy, seenInfo.ServerName)
		}
		gotDER, ok := clientCertDERFromTLSConfig(t, seenInfo.TLSConfig)
		if !ok || !bytes.Equal(gotDER, clientDER) {
			t.Fatalf("proxied RequestInfo missing clientDER")
		}
	})

	// Subtest 6: Canceled ctx returns context.Canceled and sends 0 HTTP requests.
	t.Run("canceled_ctx", func(t *testing.T) {
		clientcert.ClearCache()
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

		var reqs int
		swapDefaultTransport(t, rtFunc(func(*http.Request) (*http.Response, error) {
			reqs++
			return okJSONResponse(`{}`), nil
		}))
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		rt := newTool(t, openapitoolset.ToolConfig{
			Name:      "canceled_mtls",
			Endpoint:  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com", Path: "/v1", Method: "get"},
			Operation: map[string]any{},
			LookupHost: func(c context.Context, _ string) ([]netip.Addr, error) {
				return nil, c.Err()
			},
		})
		if _, err := rt.Run(toolContextWith(t, ctx), nil); !errors.Is(err, context.Canceled) {
			t.Fatalf("Run(canceled) err = %v, want context.Canceled", err)
		}
		if reqs != 0 {
			t.Errorf("HTTP requests = %d, want 0", reqs)
		}
	})
}

func TestRun_DefaultClientMTLSConcurrentAndDefaultTransportSwap(t *testing.T) {
	clientcert.ClearCache()
	t.Cleanup(clientcert.ClearCache)
	clearProxyEnv(t)

	cfgPath, clientDER := clientcerttest.Workload(t)
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

	// Subtest 1: Swapping http.DefaultTransport from double A to double B takes effect immediately.
	t.Run("default_transport_swap", func(t *testing.T) {
		var hitA, hitB int
		var infoB openapitoolset.RequestInfo
		orig := http.DefaultTransport
		t.Cleanup(func() { http.DefaultTransport = orig })

		http.DefaultTransport = rtFunc(func(*http.Request) (*http.Response, error) {
			hitA++
			return okJSONResponse(`{"from":"A"}`), nil
		})
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:                      "swap_tool",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: "https://aiplatform.googleapis.com", Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			AllowPrivateNetworkAccess: true,
		})
		if _, err := rt.Run(nil, nil); err != nil {
			t.Fatalf("Run(A) error = %v", err)
		}
		http.DefaultTransport = rtFunc(func(req *http.Request) (*http.Response, error) {
			hitB++
			infoB, _ = openapitoolset.RequestInfoFromContext(req.Context())
			return okJSONResponse(`{"from":"B"}`), nil
		})
		if _, err := rt.Run(nil, nil); err != nil {
			t.Fatalf("Run(B) error = %v", err)
		}
		if hitA != 1 || hitB != 1 {
			t.Fatalf("hits = (A:%d, B:%d), want (1, 1)", hitA, hitB)
		}
		gotDER, ok := clientCertDERFromTLSConfig(t, infoB.TLSConfig)
		if !ok || !bytes.Equal(gotDER, clientDER) {
			t.Fatalf("double B did not observe clientDER")
		}

		// Swapping between two distinct *http.Transport instances on plain-default calls.
		var plainHitA, plainHitB int
		srvA := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			plainHitA++
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"from":"plainA"}`)
		}))
		t.Cleanup(srvA.Close)
		srvB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			plainHitB++
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"from":"plainB"}`)
		}))
		t.Cleanup(srvB.Close)

		dialTo := func(addr string) *http.Transport {
			d := &net.Dialer{Timeout: 5 * time.Second}
			return &http.Transport{
				DialContext: func(ctx context.Context, network, _ string) (net.Conn, error) {
					return d.DialContext(ctx, network, addr)
				},
			}
		}
		trA := dialTo(srvA.Listener.Addr().String())
		trB := dialTo(srvB.Listener.Addr().String())
		t.Cleanup(func() {
			trA.CloseIdleConnections()
			trB.CloseIdleConnections()
		})

		plainTool := newTool(t, openapitoolset.ToolConfig{
			Name:                      "swap_plain_transport",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: "http://plain.example.test", Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			AllowPrivateNetworkAccess: true,
		})

		http.DefaultTransport = trA
		resA, err := plainTool.Run(nil, nil)
		if err != nil {
			t.Fatalf("plain Run(trA) error = %v", err)
		}
		if resA["from"] != "plainA" {
			t.Fatalf("plain Run(trA) = %v, want {from: plainA}", resA)
		}

		http.DefaultTransport = trB
		resB, err := plainTool.Run(nil, nil)
		if err != nil {
			t.Fatalf("plain Run(trB) error = %v", err)
		}
		if resB["from"] != "plainB" {
			t.Fatalf("plain Run(trB) = %v, want {from: plainB}", resB)
		}
		if plainHitA != 1 || plainHitB != 1 {
			t.Fatalf("plain *http.Transport hits = (A:%d, B:%d), want (1, 1)", plainHitA, plainHitB)
		}
	})

	// Subtest 2: nil and typed-nil http.DefaultTransport do not panic.
	t.Run("nil_and_typed_nil_default_transport", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		}))
		t.Cleanup(srv.Close)

		rt := newTool(t, openapitoolset.ToolConfig{
			Name:                      "nil_dt",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/v1", Method: "get"},
			Operation:                 map[string]any{},
			AllowPrivateNetworkAccess: true,
		})
		orig := http.DefaultTransport
		t.Cleanup(func() { http.DefaultTransport = orig })

		http.DefaultTransport = nil
		if res, err := rt.Run(nil, nil); err != nil || res["ok"] != true {
			t.Fatalf("Run(DefaultTransport=nil) = (%v, %v), want ({ok:true}, nil)", res, err)
		}
		var typedNil *http.Transport
		http.DefaultTransport = typedNil
		if res, err := rt.Run(nil, nil); err != nil || res["ok"] != true {
			t.Fatalf("Run(DefaultTransport=typed-nil) = (%v, %v), want ({ok:true}, nil)", res, err)
		}
	})

	// Subtest 3: 16 concurrent goroutines calling shared Toolset's Google and non-Google tools.
	t.Run("concurrent_shared_toolset", func(t *testing.T) {
		var errCount atomic.Int64
		swapDefaultTransport(t, rtFunc(func(req *http.Request) (*http.Response, error) {
			info, ok := openapitoolset.RequestInfoFromContext(req.Context())
			if !ok || info.TLSConfig == nil {
				errCount.Add(1)
				return okJSONResponse(`{}`), nil
			}
			switch req.URL.Path {
			case "/google":
				if req.Host != "aiplatform.mtls.googleapis.com" || info.TLSConfig.GetClientCertificate == nil {
					errCount.Add(1)
				} else if cert, err := info.TLSConfig.GetClientCertificate(&tls.CertificateRequestInfo{}); err != nil || cert == nil || !bytes.Equal(cert.Certificate[0], clientDER) {
					errCount.Add(1)
				}
			case "/other":
				if req.Host != "api.example.com" || info.TLSConfig.GetClientCertificate != nil || len(info.TLSConfig.Certificates) != 0 {
					errCount.Add(1)
				}
			default:
				errCount.Add(1)
			}
			return okJSONResponse(`{"ok":true}`), nil
		}))

		tsGoogle, err := openapitoolset.New(openapitoolset.Config{
			Spec: map[string]any{
				"openapi": "3.0.0",
				"info":    map[string]any{"title": "g", "version": "1"},
				"servers": []any{map[string]any{"url": "https://aiplatform.googleapis.com"}},
				"paths": map[string]any{
					"/google": map[string]any{"get": map[string]any{"operationId": "g", "responses": map[string]any{"200": map[string]any{"description": "ok"}}}},
				},
			},
			AllowPrivateNetworkAccess: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		tsOther, err := openapitoolset.New(openapitoolset.Config{
			Spec: map[string]any{
				"openapi": "3.0.0",
				"info":    map[string]any{"title": "o", "version": "1"},
				"servers": []any{map[string]any{"url": "https://api.example.com"}},
				"paths": map[string]any{
					"/other": map[string]any{"get": map[string]any{"operationId": "o", "responses": map[string]any{"200": map[string]any{"description": "ok"}}}},
				},
			},
			AllowPrivateNetworkAccess: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		gTool, _ := tsGoogle.Tool("g")
		oTool, _ := tsOther.Tool("o")

		var wg sync.WaitGroup
		for i := range 16 {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				for range 15 {
					if id%2 == 0 {
						if _, err := gTool.Run(nil, nil); err != nil {
							errCount.Add(1)
						}
					} else {
						if _, err := oTool.Run(nil, nil); err != nil {
							errCount.Add(1)
						}
					}
				}
			}(i)
		}
		wg.Wait()
		if errCount.Load() != 0 {
			t.Fatalf("concurrent run reported %d errors", errCount.Load())
		}
	})
}
