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
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"errors"
	"io"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool/openapitoolset"
	"google.golang.org/adk/v2/tool/toolauth"
)

type recordedAttempt struct {
	url       *url.URL
	host      string
	header    http.Header
	body      string
	info      openapitoolset.RequestInfo
	hasInfo   bool
	hostCount int
}

type ssrfStubTransport struct {
	mu       sync.Mutex
	attempts []recordedAttempt
	handler  func(attempt int, req *http.Request) (*http.Response, error)
}

func (s *ssrfStubTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	var bodyText string
	if req.Body != nil {
		b, err := io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		bodyText = string(b)
	}
	info, hasInfo := openapitoolset.RequestInfoFromContext(req.Context())
	hostCount := 0
	if req.Host != "" {
		hostCount++
	}
	for k, vs := range req.Header {
		if strings.EqualFold(k, "Host") {
			hostCount += len(vs)
		}
	}
	uCopy := *req.URL
	if req.URL.User != nil {
		uc := *req.URL.User
		uCopy.User = &uc
	}
	s.mu.Lock()
	s.attempts = append(s.attempts, recordedAttempt{
		url:       &uCopy,
		host:      req.Host,
		header:    req.Header.Clone(),
		body:      bodyText,
		info:      info,
		hasInfo:   hasInfo,
		hostCount: hostCount,
	})
	attempt := len(s.attempts)
	s.mu.Unlock()

	if s.handler != nil {
		return s.handler(attempt, req)
	}
	return jsonHTTPResponse(http.StatusOK, `{"ok":true}`), nil
}

func (s *ssrfStubTransport) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.attempts)
}

func (s *ssrfStubTransport) snapshot() []recordedAttempt {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]recordedAttempt(nil), s.attempts...)
}

func jsonHTTPResponse(status int, body string) *http.Response {
	return &http.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

type errReadCloser struct{ err error }

func (e errReadCloser) Read([]byte) (int, error) { return 0, e.err }
func (e errReadCloser) Close() error             { return nil }

type timeoutErr struct{ msg string }

func (e timeoutErr) Error() string { return e.msg }
func (e timeoutErr) Timeout() bool { return true }

type countingLookup struct {
	mu    sync.Mutex
	calls []string
	fn    func(ctx context.Context, host string) ([]netip.Addr, error)
}

func (l *countingLookup) lookup(ctx context.Context, host string) ([]netip.Addr, error) {
	l.mu.Lock()
	l.calls = append(l.calls, host)
	l.mu.Unlock()
	return l.fn(ctx, host)
}

func (l *countingLookup) count() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.calls)
}

func (l *countingLookup) hosts() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]string(nil), l.calls...)
}

func clearProxyEnv(t *testing.T) {
	t.Helper()
	for _, k := range []string{"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy"} {
		t.Setenv(k, "")
	}
}

func TestRun_SSRFRefusesBlockedTargetsWithoutDNS(t *testing.T) {
	targets := []string{
		"http://example.com:70000",
		"http://metadata",
		"http://metadata.goog",
		"http://sub.metadata.goog",
		"http://sub.localhost",
		"http://LOCALHOST.",
		"http://[::1]",
		"http://[fc00::1]",
		"http://[fe80::1]",
		"http://100.64.0.1",
		"http://[::ffff:127.0.0.1]",
		"http://[::127.0.0.1]",
		"http://[2002:7f00:0001::1]",
		"http://[64:ff9b::169.254.169.254]",
		"http://127.1",
		"http://2130706433",
		"http://\u2100.example.com",
		"http://127\u30020\u30020\u30021",
	}
	for _, base := range targets {
		t.Run(base, func(t *testing.T) {
			clearProxyEnv(t)
			lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			}}
			tr := &ssrfStubTransport{}
			rt := newTool(t, openapitoolset.ToolConfig{
				Name:       "x",
				Endpoint:   openapitoolset.Endpoint{BaseURL: base, Path: "/api", Method: "get"},
				Operation:  map[string]any{},
				HTTPClient: &http.Client{Transport: tr},
				LookupHost: lookup.lookup,
			})

			got, err := rt.Run(toolContext(t), nil)
			if err != nil {
				t.Fatalf("Run() error = %v, want nil", err)
			}
			msg, _ := got["error"].(string)
			if !strings.HasPrefix(msg, "Tool x execution failed.") {
				t.Errorf("Run() error map = %v, want Tool x execution failed prefix", got)
			}

			rawGot, rawErr := rt.RunRaw(toolContext(t), nil)
			if rawErr != nil {
				t.Fatalf("RunRaw() error = %v, want nil", rawErr)
			}
			rawMap, _ := rawGot.(map[string]any)
			if rawMsg, _ := rawMap["error"].(string); !strings.HasPrefix(rawMsg, "Tool x execution failed.") {
				t.Errorf("RunRaw() error map = %v, want Tool x execution failed prefix", rawGot)
			}

			if lookup.count() != 0 {
				t.Errorf("lookup count = %d, want 0", lookup.count())
			}
			if tr.count() != 0 {
				t.Errorf("transport count = %d, want 0", tr.count())
			}
		})
	}
}

func TestRun_SSRFRefusesZonedIPv6Literal(t *testing.T) {
	clearProxyEnv(t)
	for _, base := range []string{
		"http://[fe80::1%25eth0]",
		"http://[2001:4860:4860::8888%25eth0]",
	} {
		t.Run(base, func(t *testing.T) {
			lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			}}
			tr := &ssrfStubTransport{}
			rt := newTool(t, openapitoolset.ToolConfig{
				Name:       "x",
				Endpoint:   openapitoolset.Endpoint{BaseURL: base, Path: "/x", Method: "get"},
				Operation:  map[string]any{},
				HTTPClient: &http.Client{Transport: tr},
				LookupHost: lookup.lookup,
			})
			got, err := rt.Run(toolContext(t), nil)
			if err != nil {
				t.Fatalf("Run() error = %v, want nil", err)
			}
			if msg, _ := got["error"].(string); !strings.HasPrefix(msg, "Tool x execution failed.") {
				t.Errorf("Run() = %v, want error map", got)
			}
			if lookup.count() != 0 || tr.count() != 0 {
				t.Errorf("lookup=%d transport=%d, want 0, 0", lookup.count(), tr.count())
			}
		})
	}
}

func TestRun_SSRFDirectDNSScreeningEdges(t *testing.T) {
	clearProxyEnv(t)

	t.Run("empty and invalid address slices refused", func(t *testing.T) {
		for _, addrs := range [][]netip.Addr{{}, {{}}} {
			tr := &ssrfStubTransport{}
			rt := newTool(t, openapitoolset.ToolConfig{
				Name:       "x",
				Endpoint:   openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/api", Method: "get"},
				Operation:  map[string]any{},
				HTTPClient: &http.Client{Transport: tr},
				LookupHost: func(context.Context, string) ([]netip.Addr, error) { return addrs, nil },
			})
			got, err := rt.Run(toolContext(t), nil)
			if err != nil {
				t.Fatalf("Run() error = %v, want nil", err)
			}
			if msg, _ := got["error"].(string); !strings.HasPrefix(msg, "Tool x execution failed.") {
				t.Errorf("Run() = %v, want error map", got)
			}
			if tr.count() != 0 {
				t.Errorf("transport count = %d, want 0", tr.count())
			}
		}
	})

	t.Run("non-ASCII invalid IDNA label skips LookupHost while ASCII non-canonical reaches LookupHost", func(t *testing.T) {
		lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
			return nil, errors.New("no such host")
		}}
		tr := &ssrfStubTransport{}
		badIDNA := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://bücher..example", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: lookup.lookup,
		})
		got, err := badIDNA.Run(toolContext(t), nil)
		if err != nil || !strings.HasPrefix(got["error"].(string), "Tool x execution failed.") {
			t.Fatalf("badIDNA Run() = (%v, %v), want error map", got, err)
		}
		if lookup.count() != 0 || tr.count() != 0 {
			t.Errorf("badIDNA lookup=%d transport=%d, want 0, 0", lookup.count(), tr.count())
		}

		asciiNonCanon := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "http://a..b.example", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: lookup.lookup,
		})
		got, err = asciiNonCanon.Run(toolContext(t), nil)
		if err != nil || !strings.HasPrefix(got["error"].(string), "Tool x execution failed.") {
			t.Fatalf("asciiNonCanon Run() = (%v, %v), want error map", got, err)
		}
		if lookup.count() != 1 || tr.count() != 0 {
			t.Errorf("asciiNonCanon lookup=%d transport=%d, want 1, 0", lookup.count(), tr.count())
		}
	})

	t.Run("deduplicates public IPs in order and calls LookupHost once", func(t *testing.T) {
		lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
			return []netip.Addr{
				netip.MustParseAddr("8.8.8.8"),
				netip.MustParseAddr("8.8.8.8"),
				netip.MustParseAddr("8.8.4.4"),
			}, nil
		}}
		tr := &ssrfStubTransport{
			handler: func(attempt int, _ *http.Request) (*http.Response, error) {
				if attempt == 1 {
					return nil, &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
				}
				return jsonHTTPResponse(http.StatusOK, `{"ok":true}`), nil
			},
		}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: lookup.lookup,
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		if lookup.count() != 1 {
			t.Errorf("lookup count = %d, want 1", lookup.count())
		}
		attempts := tr.snapshot()
		if len(attempts) != 2 {
			t.Fatalf("attempts = %d, want 2", len(attempts))
		}
		gotHosts := []string{attempts[0].url.Hostname(), attempts[1].url.Hostname()}
		if diff := cmp.Diff([]string{"8.8.8.8", "8.8.4.4"}, gotHosts); diff != "" {
			t.Errorf("transport hosts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("caller ctx cancellation in LookupHost returns Go error", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		tr := &ssrfStubTransport{}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				cancel()
				return nil, context.Canceled
			},
		})
		got, err := rt.Run(toolContextWith(t, ctx), nil)
		if got != nil || !errors.Is(err, context.Canceled) {
			t.Errorf("Run() = (%v, %v), want (nil, context.Canceled)", got, err)
		}
	})
}

func TestRun_SSRFPinsPublicIPLiteralsAndIDNA2008(t *testing.T) {
	clearProxyEnv(t)

	t.Run("public IPv4 literal skips DNS and strips default port 443", func(t *testing.T) {
		lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
			return nil, errors.New("should not be called")
		}}
		tr := &ssrfStubTransport{}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://8.8.8.8:443", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: lookup.lookup,
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		if lookup.count() != 0 {
			t.Errorf("lookup count = %d, want 0", lookup.count())
		}
		a := tr.snapshot()[0]
		if a.url.Hostname() != "8.8.8.8" || a.host != "8.8.8.8" || len(a.header["Host"]) != 0 || a.info.ServerName != "" {
			t.Errorf("attempt = {url.Host:%q, host:%q, header[Host]:%v, ServerName:%q}", a.url.Host, a.host, a.header["Host"], a.info.ServerName)
		}
	})

	t.Run("public IPv6 literal brackets Host header and keeps non-default port", func(t *testing.T) {
		lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
			return nil, errors.New("should not be called")
		}}
		tr := &ssrfStubTransport{}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://[2001:4860:4860::8888]:8443", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: lookup.lookup,
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		if lookup.count() != 0 {
			t.Errorf("lookup count = %d, want 0", lookup.count())
		}
		a := tr.snapshot()[0]
		if a.host != "[2001:4860:4860::8888]:8443" || a.info.ServerName != "" {
			t.Errorf("host = %q ServerName = %q", a.host, a.info.ServerName)
		}
	})

	t.Run("IDNA 2008 non-transitional preserves sharp s", func(t *testing.T) {
		lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
			return []netip.Addr{netip.MustParseAddr("93.184.216.34")}, nil
		}}
		tr := &ssrfStubTransport{}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://straße.example:8443", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: lookup.lookup,
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		if diff := cmp.Diff([]string{"xn--strae-oqa.example"}, lookup.hosts()); diff != "" {
			t.Errorf("lookup hosts mismatch (-want +got):\n%s", diff)
		}
		a := tr.snapshot()[0]
		if a.host != "xn--strae-oqa.example:8443" || a.info.ServerName != "xn--strae-oqa.example" {
			t.Errorf("host = %q, ServerName = %q", a.host, a.info.ServerName)
		}
	})

	t.Run("overwrites Host from DefaultHeaders AdditionalHeaders and header parameter", func(t *testing.T) {
		lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
			return []netip.Addr{netip.MustParseAddr("93.184.216.34")}, nil
		}}
		tr := &ssrfStubTransport{}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:     "x",
			Endpoint: openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/api", Method: "get"},
			Operation: map[string]any{
				"parameters": []any{map[string]any{"name": "host", "in": "header", "schema": map[string]any{"type": "string"}}},
			},
			DefaultHeaders: map[string]string{"host": "a"},
			AuthScheme:     &toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"},
			AuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeHTTP,
				HTTP: &toolauth.HTTPAuth{
					Scheme:            "bearer",
					Credentials:       toolauth.HTTPCredentials{Token: "tok"},
					AdditionalHeaders: map[string]string{"HOST": "b"},
				},
			},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: lookup.lookup,
		})
		got, err := rt.Run(toolContext(t), map[string]any{"host": "c"})
		wantResult(t, got, err, okResult)
		a := tr.snapshot()[0]
		if a.host != "api.example.com" || a.hostCount != 1 {
			t.Errorf("host = %q (hostCount=%d), want api.example.com (1)", a.host, a.hostCount)
		}
		for k := range a.header {
			if strings.EqualFold(k, "Host") {
				t.Errorf("unexpected Host header key %q in req.Header", k)
			}
		}
	})
}

func TestRun_SSRFPinnedRealTLSServerAndClientImmutability(t *testing.T) {
	clearProxyEnv(t)

	priv, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "api.example.com"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageKeyEncipherment | x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		DNSNames:     []string{"api.example.com"},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &priv.PublicKey, priv)
	if err != nil {
		t.Fatal(err)
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	pool := x509.NewCertPool()
	pool.AddCert(cert)

	var (
		gotSNI  string
		gotHost string
		gotAuth string
	)
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.TLS != nil {
			gotSNI = r.TLS.ServerName
		}
		gotHost = r.Host
		gotAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"ok":true}`)
	}))
	srv.TLS = &tls.Config{
		Certificates: []tls.Certificate{{Certificate: [][]byte{der}, PrivateKey: priv}},
	}
	srv.StartTLS()
	t.Cleanup(srv.Close)

	srvURL, _ := url.Parse(srv.URL)
	_, port, _ := net.SplitHostPort(srvURL.Host)

	var dialCalled atomic.Bool
	sentinelRedirect := func(*http.Request, []*http.Request) error { return nil }
	baseTr := &http.Transport{
		Proxy:           nil,
		TLSClientConfig: &tls.Config{RootCAs: pool},
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			dialCalled.Store(true)
			if addr != "8.8.8.8:"+port {
				return nil, errors.New("unexpected dial address: " + addr)
			}
			return (&net.Dialer{}).DialContext(ctx, network, srvURL.Host)
		},
	}
	callerClient := &http.Client{
		Transport:     baseTr,
		CheckRedirect: sentinelRedirect,
	}

	rt := newTool(t, openapitoolset.ToolConfig{
		Name:       "x",
		Endpoint:   openapitoolset.Endpoint{BaseURL: "https://user:pass@api.example.com:" + port, Path: "/api", Method: "get"},
		Operation:  map[string]any{},
		HTTPClient: callerClient,
		LookupHost: func(context.Context, string) ([]netip.Addr, error) {
			return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
		},
	})
	got, err := rt.Run(toolContext(t), nil)
	wantResult(t, got, err, okResult)
	if !dialCalled.Load() {
		t.Error("expected pinned dialer to be called")
	}
	if gotSNI != "api.example.com" {
		t.Errorf("TLS ServerName = %q, want api.example.com", gotSNI)
	}
	if gotHost != "api.example.com:"+port {
		t.Errorf("Host = %q, want %q", gotHost, "api.example.com:"+port)
	}
	wantAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte("user:pass"))
	if gotAuth != wantAuth {
		t.Errorf("Authorization = %q, want %q", gotAuth, wantAuth)
	}
	if callerClient.CheckRedirect == nil {
		t.Error("caller CheckRedirect was mutated to nil")
	} else if err := callerClient.CheckRedirect(nil, nil); err != nil {
		t.Errorf("caller CheckRedirect(nil, nil) = %v, want nil", err)
	}
	if baseTr.Proxy != nil {
		t.Error("caller Transport.Proxy was mutated")
	}
	if baseTr.TLSClientConfig.ServerName != "" {
		t.Errorf("caller TLSClientConfig.ServerName mutated to %q", baseTr.TLSClientConfig.ServerName)
	}

	t.Run("pinned HTTPS IP literal clears stale caller TLSClientConfig.ServerName", func(t *testing.T) {
		ipTmpl := &x509.Certificate{
			SerialNumber: big.NewInt(2),
			NotBefore:    time.Now().Add(-time.Hour),
			NotAfter:     time.Now().Add(time.Hour),
			KeyUsage:     x509.KeyUsageKeyEncipherment | x509.KeyUsageDigitalSignature,
			ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
			IPAddresses:  []net.IP{net.ParseIP("8.8.8.8")},
		}
		ipDER, err := x509.CreateCertificate(rand.Reader, ipTmpl, ipTmpl, &priv.PublicKey, priv)
		if err != nil {
			t.Fatal(err)
		}
		ipCert, err := x509.ParseCertificate(ipDER)
		if err != nil {
			t.Fatal(err)
		}
		ipPool := x509.NewCertPool()
		ipPool.AddCert(ipCert)

		var ipGotSNI string
		ipSrv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.TLS != nil {
				ipGotSNI = r.TLS.ServerName
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		}))
		ipSrv.TLS = &tls.Config{
			Certificates: []tls.Certificate{{Certificate: [][]byte{ipDER}, PrivateKey: priv}},
		}
		ipSrv.StartTLS()
		t.Cleanup(ipSrv.Close)

		ipSrvURL, _ := url.Parse(ipSrv.URL)
		_, ipPort, _ := net.SplitHostPort(ipSrvURL.Host)
		ipBaseTr := &http.Transport{
			TLSClientConfig: &tls.Config{
				RootCAs:    ipPool,
				ServerName: "stale.example.com",
			},
			DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
				if addr != "8.8.8.8:"+ipPort {
					return nil, errors.New("unexpected dial address: " + addr)
				}
				return (&net.Dialer{}).DialContext(ctx, network, ipSrvURL.Host)
			},
		}
		ipTool := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://8.8.8.8:" + ipPort, Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: ipBaseTr},
		})
		got, err := ipTool.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		if ipGotSNI != "" {
			t.Errorf("TLS ServerName = %q, want empty", ipGotSNI)
		}
		if ipBaseTr.TLSClientConfig.ServerName != "stale.example.com" {
			t.Errorf("caller TLSClientConfig.ServerName = %q, want stale.example.com", ipBaseTr.TLSClientConfig.ServerName)
		}
	})
}

func TestRequestInfoFromContext(t *testing.T) {
	clearProxyEnv(t)

	var nilCtx context.Context
	if info, ok := openapitoolset.RequestInfoFromContext(nilCtx); ok || info.Proxy != nil || info.ServerName != "" || info.CheckRedirect != nil {
		t.Errorf("RequestInfoFromContext(nil) = (%+v, %v), want zero/false", info, ok)
	}
	if info, ok := openapitoolset.RequestInfoFromContext(context.Background()); ok || info.Proxy != nil || info.ServerName != "" || info.CheckRedirect != nil {
		t.Errorf("RequestInfoFromContext(bg) = (%+v, %v), want zero/false", info, ok)
	}

	t.Run("unprotected has no RequestInfo", func(t *testing.T) {
		tr := &ssrfStubTransport{}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:                      "x",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/api", Method: "get"},
			Operation:                 map[string]any{},
			HTTPClient:                &http.Client{Transport: tr},
			AllowPrivateNetworkAccess: true,
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		if tr.snapshot()[0].hasInfo {
			t.Error("expected hasInfo == false when AllowPrivateNetworkAccess is true")
		}
	})

	t.Run("direct pinned https sets ServerName and direct pinned http leaves ServerName empty", func(t *testing.T) {
		for _, tc := range []struct {
			base           string
			wantServerName string
		}{
			{"https://api.example.com", "api.example.com"},
			{"http://example.com", ""},
		} {
			tr := &ssrfStubTransport{}
			rt := newTool(t, openapitoolset.ToolConfig{
				Name:       "x",
				Endpoint:   openapitoolset.Endpoint{BaseURL: tc.base, Path: "/api", Method: "get"},
				Operation:  map[string]any{},
				HTTPClient: &http.Client{Transport: tr},
				LookupHost: func(context.Context, string) ([]netip.Addr, error) {
					return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
				},
			})
			got, err := rt.Run(toolContext(t), nil)
			wantResult(t, got, err, okResult)
			a := tr.snapshot()[0]
			if !a.hasInfo || a.info.Proxy != nil || a.info.ServerName != tc.wantServerName || !errors.Is(a.info.CheckRedirect(nil, nil), http.ErrUseLastResponse) {
				t.Errorf("%s: info = (%+v, %v), want ServerName=%q", tc.base, a.info, a.hasInfo, tc.wantServerName)
			}
		}
	})

	t.Run("proxied RequestInfo clones Proxy defensively", func(t *testing.T) {
		proxyURL, _ := url.Parse("http://proxy.example.com:8080")
		var gotCtx context.Context
		tr := &ssrfStubTransport{
			handler: func(_ int, req *http.Request) (*http.Response, error) {
				gotCtx = req.Context()
				return jsonHTTPResponse(http.StatusOK, `{"ok":true}`), nil
			},
		}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			Proxy:      http.ProxyURL(proxyURL),
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			},
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		info1, ok1 := openapitoolset.RequestInfoFromContext(gotCtx)
		if !ok1 || info1.Proxy == nil || info1.Proxy.String() != "http://proxy.example.com:8080" || info1.ServerName != "" {
			t.Fatalf("info1 = (%+v, %v)", info1, ok1)
		}
		info1.Proxy.Host = "mutated"
		info2, ok2 := openapitoolset.RequestInfoFromContext(gotCtx)
		if !ok2 || info2.Proxy.Host != "proxy.example.com:8080" {
			t.Errorf("Proxy mutation leaked: info2.Proxy.Host = %q", info2.Proxy.Host)
		}
	})
}

func TestRun_SSRFFailoverEdgesAndBodyRewind(t *testing.T) {
	clearProxyEnv(t)

	postOp := map[string]any{
		"requestBody": map[string]any{
			"content": map[string]any{
				"application/json": map[string]any{
					"schema": map[string]any{
						"type":       "object",
						"properties": map[string]any{"item": map[string]any{"type": "string"}},
					},
				},
			},
		},
	}

	t.Run("dial timeout retries next address with rewound POST body", func(t *testing.T) {
		tr := &ssrfStubTransport{
			handler: func(attempt int, _ *http.Request) (*http.Response, error) {
				if attempt == 1 {
					return nil, &net.OpError{Op: "dial", Net: "tcp", Err: timeoutErr{msg: "i/o timeout"}}
				}
				return jsonHTTPResponse(http.StatusOK, `{"ok":true}`), nil
			},
		}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://two.example.com", Path: "/p", Method: "post"},
			Operation:  postOp,
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8"), netip.MustParseAddr("8.8.4.4")}, nil
			},
		})
		got, err := rt.Run(toolContext(t), map[string]any{"item": "abc"})
		wantResult(t, got, err, okResult)
		attempts := tr.snapshot()
		if len(attempts) != 2 {
			t.Fatalf("attempts = %d, want 2", len(attempts))
		}
		if attempts[1].url.Hostname() != "8.8.4.4" || attempts[1].body != `{"item":"abc"}` {
			t.Errorf("attempt 2 host=%q body=%q", attempts[1].url.Hostname(), attempts[1].body)
		}
	})

	t.Run("TLS handshake timeout retries next address", func(t *testing.T) {
		tr := &ssrfStubTransport{
			handler: func(attempt int, _ *http.Request) (*http.Response, error) {
				if attempt == 1 {
					return nil, timeoutErr{msg: "net/http: TLS handshake timeout"}
				}
				return jsonHTTPResponse(http.StatusOK, `{"ok":true}`), nil
			},
		}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://two.example.com", Path: "/p", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8"), netip.MustParseAddr("8.8.4.4")}, nil
			},
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		if tr.count() != 2 || tr.snapshot()[1].url.Hostname() != "8.8.4.4" {
			t.Errorf("attempts = %+v", tr.snapshot())
		}
	})

	t.Run("all addresses dial timeout returns ConnectTimeout error map", func(t *testing.T) {
		tr := &ssrfStubTransport{
			handler: func(int, *http.Request) (*http.Response, error) {
				return nil, &net.OpError{Op: "dial", Net: "tcp", Err: timeoutErr{msg: "i/o timeout"}}
			},
		}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://two.example.com", Path: "/p", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8"), netip.MustParseAddr("8.8.4.4")}, nil
			},
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, execErr("x", "Request timed out (ConnectTimeout)."))
		if tr.count() != 2 {
			t.Errorf("attempts = %d, want 2", tr.count())
		}
	})

	t.Run("all addresses ECONNREFUSED returns sanitized Go error", func(t *testing.T) {
		tr := &ssrfStubTransport{
			handler: func(int, *http.Request) (*http.Response, error) {
				return nil, &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
			},
		}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://u:secret@two.example.com", Path: "/p?k=secret", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8"), netip.MustParseAddr("8.8.4.4")}, nil
			},
		})
		got, err := rt.Run(toolContext(t), nil)
		if got != nil || err == nil || strings.Contains(err.Error(), "secret") || tr.count() != 2 {
			t.Errorf("Run() = (%v, %v), attempts = %d", got, err, tr.count())
		}
	})

	t.Run("post-connect errors and canceled ctx do not retry", func(t *testing.T) {
		for _, tc := range []struct {
			name        string
			handler     func(req *http.Request, cancel context.CancelFunc) (*http.Response, error)
			wantErr     bool
			wantTimeout string
		}{
			{
				name: "ReadTimeout",
				handler: func(*http.Request, context.CancelFunc) (*http.Response, error) {
					return nil, context.DeadlineExceeded
				},
				wantTimeout: "ReadTimeout",
			},
			{
				name: "write_timeout",
				handler: func(*http.Request, context.CancelFunc) (*http.Response, error) {
					return nil, &net.OpError{Op: "write", Net: "tcp", Err: os.ErrDeadlineExceeded}
				},
				wantTimeout: "WriteTimeout",
			},
			{
				name: "body read error",
				handler: func(*http.Request, context.CancelFunc) (*http.Response, error) {
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": []string{"application/json"}},
						Body:       errReadCloser{err: errors.New("stream reset")},
					}, nil
				},
				wantErr: true,
			},
			{
				name: "canceled ctx",
				handler: func(_ *http.Request, cancel context.CancelFunc) (*http.Response, error) {
					cancel()
					return nil, context.Canceled
				},
				wantErr: true,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				tr := &ssrfStubTransport{
					handler: func(_ int, req *http.Request) (*http.Response, error) {
						return tc.handler(req, cancel)
					},
				}
				rt := newTool(t, openapitoolset.ToolConfig{
					Name:       "x",
					Endpoint:   openapitoolset.Endpoint{BaseURL: "https://two.example.com", Path: "/p", Method: "get"},
					Operation:  map[string]any{},
					HTTPClient: &http.Client{Transport: tr},
					LookupHost: func(context.Context, string) ([]netip.Addr, error) {
						return []netip.Addr{netip.MustParseAddr("8.8.8.8"), netip.MustParseAddr("8.8.4.4")}, nil
					},
				})
				got, err := rt.Run(toolContextWith(t, ctx), nil)
				if tc.wantErr && (err == nil || got != nil) {
					t.Errorf("Run() = (%v, %v), want (nil, non-nil err)", got, err)
				}
				if !tc.wantErr {
					wantResult(t, got, err, execErr("x", "Request timed out ("+tc.wantTimeout+")."))
				}
				if tr.count() != 1 {
					t.Errorf("attempts = %d, want 1", tr.count())
				}
			})
		}
	})
}

func TestRun_SSRFRedirectBlockedOnProxiedRoute(t *testing.T) {
	clearProxyEnv(t)

	proxySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/final" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
			return
		}
		w.Header().Set("Location", "http://api.example.com/final")
		w.WriteHeader(http.StatusFound)
		_, _ = io.WriteString(w, "moved")
	}))
	t.Cleanup(proxySrv.Close)

	proxyURL, _ := url.Parse(proxySrv.URL)
	callerClient := &http.Client{
		Transport:     &http.Transport{Proxy: http.ProxyURL(proxyURL)},
		CheckRedirect: nil,
	}
	rt := newTool(t, openapitoolset.ToolConfig{
		Name:       "x",
		Endpoint:   openapitoolset.Endpoint{BaseURL: "http://api.example.com", Path: "/start", Method: "get"},
		Operation:  map[string]any{},
		HTTPClient: callerClient,
		LookupHost: func(context.Context, string) ([]netip.Addr, error) {
			return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
		},
	})
	got, err := rt.Run(toolContext(t), nil)
	wantResult(t, got, err, execErr("x", "Status Code: 302, moved"))
	if callerClient.CheckRedirect != nil {
		t.Error("callerClient.CheckRedirect was mutated")
	}
}

func TestRun_SSRFProxyValidationEdges(t *testing.T) {
	clearProxyEnv(t)

	t.Run("HTTP_PROXY and NO_PROXY", func(t *testing.T) {
		clearProxyEnv(t)
		t.Setenv("HTTP_PROXY", "http://proxy.example.com:8080")
		t.Setenv("NO_PROXY", "api.example.com")
		tr := &ssrfStubTransport{}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "http://api.example.com", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			},
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		a := tr.snapshot()[0]
		if a.url.Hostname() != "8.8.8.8" || a.info.Proxy != nil {
			t.Errorf("expected direct pinned 8.8.8.8, got host=%q proxy=%v", a.url.Hostname(), a.info.Proxy)
		}
	})

	t.Run("ALL_PROXY on default client and cloned DefaultTransport plus NO_PROXY", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			client *http.Client
		}{
			{"nil HTTPClient", nil},
			{"stub RoundTripper", &http.Client{Transport: &ssrfStubTransport{}}},
			{"cloned DefaultTransport ProxyFromEnvironment", &http.Client{Transport: http.DefaultTransport.(*http.Transport).Clone()}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				clearProxyEnv(t)
				lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
					return nil, errors.New("no such host")
				}}
				if tc.client != nil {
					if tr, ok := tc.client.Transport.(*ssrfStubTransport); ok {
						t.Setenv("ALL_PROXY", "http://proxy.example.com:8080")
						rt := newTool(t, openapitoolset.ToolConfig{
							Name:       "x",
							Endpoint:   openapitoolset.Endpoint{BaseURL: "https://split.example.com", Path: "/api", Method: "get"},
							Operation:  map[string]any{},
							HTTPClient: tc.client,
							LookupHost: lookup.lookup,
						})
						got, err := rt.Run(toolContext(t), nil)
						wantResult(t, got, err, okResult)
						a := tr.snapshot()[0]
						if a.info.Proxy == nil || a.info.Proxy.String() != "http://proxy.example.com:8080" {
							t.Errorf("info.Proxy = %v, want http://proxy.example.com:8080", a.info.Proxy)
						}
						if lookup.count() != 1 {
							t.Errorf("lookup count = %d, want 1", lookup.count())
						}
						return
					}
				}

				proxySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{"ok":true}`)
				}))
				t.Cleanup(proxySrv.Close)
				t.Setenv("ALL_PROXY", proxySrv.URL)

				rt := newTool(t, openapitoolset.ToolConfig{
					Name:       "x",
					Endpoint:   openapitoolset.Endpoint{BaseURL: "http://split.example.com", Path: "/api", Method: "get"},
					Operation:  map[string]any{},
					HTTPClient: tc.client,
					LookupHost: lookup.lookup,
				})
				got, err := rt.Run(toolContext(t), nil)
				wantResult(t, got, err, okResult)
				if lookup.count() != 1 {
					t.Errorf("lookup count = %d, want 1", lookup.count())
				}

				t.Setenv("NO_PROXY", "split.example.com")
				got2, err2 := rt.Run(toolContext(t), nil)
				msg, _ := got2["error"].(string)
				if err2 != nil || !strings.HasPrefix(msg, "Tool x execution failed.") {
					t.Errorf("NO_PROXY override should fail closed on direct route, got (%v, %v)", got2, err2)
				}
			})
		}
	})

	t.Run("active proxy still blocks lexical hostnames and blocked IP literals", func(t *testing.T) {
		proxyURL, _ := url.Parse("http://proxy.example.com:8080")
		for _, base := range []string{"http://localhost", "http://service.internal", "http://169.254.169.254", "http://127\u30020\u30020\u30021"} {
			var proxyCalls atomic.Int32
			lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			}}
			tr := &ssrfStubTransport{}
			rt := newTool(t, openapitoolset.ToolConfig{
				Name:       "x",
				Endpoint:   openapitoolset.Endpoint{BaseURL: base, Path: "/api", Method: "get"},
				Operation:  map[string]any{},
				HTTPClient: &http.Client{Transport: tr},
				Proxy: func(req *http.Request) (*url.URL, error) {
					proxyCalls.Add(1)
					return proxyURL, nil
				},
				LookupHost: lookup.lookup,
			})
			got, err := rt.Run(toolContext(t), nil)
			if err != nil || !strings.HasPrefix(got["error"].(string), "Tool x execution failed.") {
				t.Errorf("%s: Run() = (%v, %v), want error map", base, got, err)
			}
			if proxyCalls.Load() != 0 || lookup.count() != 0 || tr.count() != 0 {
				t.Errorf("%s: proxy=%d lookup=%d transport=%d, want 0, 0, 0", base, proxyCalls.Load(), lookup.count(), tr.count())
			}
		}
	})

	t.Run("active proxy skips DNS for public IP literal and rewrites IDN to punycode", func(t *testing.T) {
		proxyURL, _ := url.Parse("http://proxy.example.com:8080")
		lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
			return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
		}}
		tr := &ssrfStubTransport{}

		ipTool := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://8.8.8.8", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			Proxy:      http.ProxyURL(proxyURL),
			LookupHost: lookup.lookup,
		})
		got, err := ipTool.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		if lookup.count() != 0 || tr.snapshot()[0].info.Proxy == nil {
			t.Errorf("ipTool lookup=%d proxy=%v", lookup.count(), tr.snapshot()[0].info.Proxy)
		}

		var sawProxyURL string
		var sawProxyMethod string
		var sawProxyHost string
		var sawProxyUserNil bool
		idnTool := newTool(t, openapitoolset.ToolConfig{
			Name:           "x",
			Endpoint:       openapitoolset.Endpoint{BaseURL: "https://u:pw@bücher.example:8443", Path: "/api", Method: "post"},
			Operation:      map[string]any{},
			DefaultHeaders: map[string]string{"host": "spoof.example"},
			HTTPClient:     &http.Client{Transport: tr},
			Proxy: func(req *http.Request) (*url.URL, error) {
				sawProxyURL = req.URL.Host
				sawProxyMethod = req.Method
				sawProxyHost = req.Host
				sawProxyUserNil = req.URL.User == nil
				return proxyURL, nil
			},
			LookupHost: lookup.lookup,
		})
		got, err = idnTool.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		if !sawProxyUserNil || sawProxyURL != "xn--bcher-kva.example:8443" || sawProxyMethod != http.MethodPost || sawProxyHost != "xn--bcher-kva.example:8443" {
			t.Errorf("Proxy probe saw Method=%q Host=%q URL.Host=%q User==nil:%v", sawProxyMethod, sawProxyHost, sawProxyURL, sawProxyUserNil)
		}
		a := tr.snapshot()[1]
		if a.url.Host != "xn--bcher-kva.example:8443" || a.host != "xn--bcher-kva.example:8443" || a.hostCount != 1 || a.info.ServerName != "" {
			t.Errorf("proxied IDN attempt = {url.Host:%q, host:%q, hostCount:%d, ServerName:%q}", a.url.Host, a.host, a.hostCount, a.info.ServerName)
		}
		for k := range a.header {
			if strings.EqualFold(k, "Host") {
				t.Errorf("unexpected Host header key %q in proxied req.Header", k)
			}
		}
	})

	t.Run("lowercase all_proxy takes precedence over ALL_PROXY", func(t *testing.T) {
		clearProxyEnv(t)
		t.Setenv("ALL_PROXY", "http://upper.example.com:8080")
		t.Setenv("all_proxy", "http://lower.example.com:8080")
		tr := &ssrfStubTransport{}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			},
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		a := tr.snapshot()[0]
		if a.info.Proxy == nil || a.info.Proxy.String() != "http://lower.example.com:8080" {
			t.Errorf("info.Proxy = %v, want http://lower.example.com:8080", a.info.Proxy)
		}
	})

	t.Run("proxied ASCII non-canonical hostnames pass through after 1 lookup", func(t *testing.T) {
		proxyURL, _ := url.Parse("http://proxy.example.com:8080")
		for _, base := range []string{
			"http://a..b.example",
			"http://" + strings.Repeat("a", 64) + ".corp.example",
		} {
			lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
				return nil, errors.New("no such host")
			}}
			tr := &ssrfStubTransport{}
			rt := newTool(t, openapitoolset.ToolConfig{
				Name:       "x",
				Endpoint:   openapitoolset.Endpoint{BaseURL: base, Path: "/api", Method: "get"},
				Operation:  map[string]any{},
				HTTPClient: &http.Client{Transport: tr},
				Proxy:      http.ProxyURL(proxyURL),
				LookupHost: lookup.lookup,
			})
			got, err := rt.Run(toolContext(t), nil)
			wantResult(t, got, err, okResult)
			if lookup.count() != 1 || tr.count() != 1 {
				t.Errorf("%s: lookup=%d transport=%d, want 1, 1", base, lookup.count(), tr.count())
			}
		}
	})

	t.Run("Proxy callback error returns error map", func(t *testing.T) {
		lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
			return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
		}}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			Proxy:      func(*http.Request) (*url.URL, error) { return nil, errors.New("proxy down") },
			LookupHost: lookup.lookup,
		})
		got, err := rt.Run(toolContext(t), nil)
		if err != nil || !strings.HasPrefix(got["error"].(string), "Tool x execution failed.") || lookup.count() != 0 {
			t.Errorf("Run() = (%v, %v), lookup=%d", got, err, lookup.count())
		}
	})

	t.Run("Transport with Proxy nil ignores HTTP_PROXY", func(t *testing.T) {
		clearProxyEnv(t)
		t.Setenv("HTTP_PROXY", "http://proxy.example.com:8080")
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		}))
		srv.Listener = ln
		srv.Start()
		t.Cleanup(srv.Close)

		srvURL, _ := url.Parse(srv.URL)
		_, port, _ := net.SplitHostPort(srvURL.Host)
		var dialedAddr string
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:      "x",
			Endpoint:  openapitoolset.Endpoint{BaseURL: "http://api.example.com:" + port, Path: "/api", Method: "get"},
			Operation: map[string]any{},
			HTTPClient: &http.Client{Transport: &http.Transport{
				Proxy: nil,
				DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
					dialedAddr = addr
					return (&net.Dialer{}).DialContext(ctx, network, srvURL.Host)
				},
			}},
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			},
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		if dialedAddr != "8.8.8.8:"+port {
			t.Errorf("dialedAddr = %q, want %q", dialedAddr, "8.8.8.8:"+port)
		}
	})

	t.Run("ctx cancellation during proxied LookupHost returns Go error", func(t *testing.T) {
		proxyURL, _ := url.Parse("http://proxy.example.com:8080")
		ctx, cancel := context.WithCancel(t.Context())
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:      "x",
			Endpoint:  openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/api", Method: "get"},
			Operation: map[string]any{},
			Proxy:     http.ProxyURL(proxyURL),
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				cancel()
				return nil, context.Canceled
			},
		})
		got, err := rt.Run(toolContextWith(t, ctx), nil)
		if got != nil || !errors.Is(err, context.Canceled) {
			t.Errorf("Run() = (%v, %v), want (nil, context.Canceled)", got, err)
		}
	})

	t.Run("typed-nil Transport rejected at construction and safe on post-construction mutation", func(t *testing.T) {
		typedNilClient := &http.Client{Transport: (*http.Transport)(nil)}
		if _, err := openapitoolset.NewTool(openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: typedNilClient,
		}); !errors.Is(err, openapitoolset.ErrInvalidToolConfig) {
			t.Errorf("NewTool(typed-nil) error = %v, want ErrInvalidToolConfig", err)
		}
		if _, err := openapitoolset.New(openapitoolset.Config{
			SpecText:   `{"paths":{"/api":{"get":{"operationId":"op"}}}}`,
			HTTPClient: typedNilClient,
		}); !errors.Is(err, openapitoolset.ErrInvalidToolConfig) {
			t.Errorf("New(typed-nil) error = %v, want ErrInvalidToolConfig", err)
		}

		// Mutate client.Transport to typed-nil after construction: must reach both
		// effectiveProxyFunc and cloneBaseTransport without panicking.
		clearProxyEnv(t)
		proxySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true}`)
		}))
		t.Cleanup(proxySrv.Close)
		t.Setenv("ALL_PROXY", proxySrv.URL)

		mutClient := &http.Client{Transport: &http.Transport{}}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "http://split.example.com", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: mutClient,
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			},
		})
		mutClient.Transport = (*http.Transport)(nil)
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
	})

	t.Run("scheme_proxy_takes_precedence_over_all_proxy", func(t *testing.T) {
		clearProxyEnv(t)
		t.Setenv("HTTP_PROXY", "http://http-proxy.example:8080")
		t.Setenv("HTTPS_PROXY", "http://https-proxy.example:8443")
		t.Setenv("ALL_PROXY", "http://all-proxy.example:9090")

		for _, tc := range []struct {
			name      string
			baseURL   string
			wantProxy string
		}{
			{"http", "http://split.example.com", "http://http-proxy.example:8080"},
			{"https", "https://split.example.com", "http://https-proxy.example:8443"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				tr := &ssrfStubTransport{}
				rt := newTool(t, openapitoolset.ToolConfig{
					Name:       "x",
					Endpoint:   openapitoolset.Endpoint{BaseURL: tc.baseURL, Path: "/api", Method: "get"},
					Operation:  map[string]any{},
					HTTPClient: &http.Client{Transport: tr},
					LookupHost: func(context.Context, string) ([]netip.Addr, error) {
						return nil, &net.DNSError{Err: "no such host", IsNotFound: true}
					},
				})
				got, err := rt.Run(toolContext(t), map[string]any{})
				wantResult(t, got, err, okResult)
				a := tr.snapshot()[0]
				if a.info.Proxy == nil || a.info.Proxy.String() != tc.wantProxy {
					t.Errorf("info.Proxy = %v, want %q", a.info.Proxy, tc.wantProxy)
				}
			})
		}
	})
}

func TestNew_ForwardsLookupHostAndProxy(t *testing.T) {
	clearProxyEnv(t)
	proxyURL, _ := url.Parse("http://proxy.example.com:8080")
	var proxyCalls atomic.Int32
	lookup := &countingLookup{fn: func(context.Context, string) ([]netip.Addr, error) {
		return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
	}}
	tr := &ssrfStubTransport{}
	ts := newToolset(t, openapitoolset.Config{
		SpecText:   `{"servers":[{"url":"https://api.example.com"}],"paths":{"/api":{"get":{"operationId":"ping"}}}}`,
		HTTPClient: &http.Client{Transport: tr},
		LookupHost: lookup.lookup,
		Proxy: func(*http.Request) (*url.URL, error) {
			proxyCalls.Add(1)
			return proxyURL, nil
		},
	})
	rt := mustTool(t, ts, "ping")
	got, err := rt.Run(toolContext(t), nil)
	wantResult(t, got, err, okResult)
	if proxyCalls.Load() != 1 {
		t.Errorf("proxyCalls = %d, want 1", proxyCalls.Load())
	}
	if lookup.count() != 1 {
		t.Errorf("lookup count = %d, want 1", lookup.count())
	}
	a := tr.snapshot()[0]
	if a.info.Proxy == nil || a.info.Proxy.String() != proxyURL.String() {
		t.Errorf("info.Proxy = %v, want %v", a.info.Proxy, proxyURL)
	}
}

func TestRun_AllowPrivateNetworkAccessEdgesAndConcurrency(t *testing.T) {
	clearProxyEnv(t)

	t.Run("preserves Host from HeaderProvider skips Proxy and RequestInfo and fails malformed URL", func(t *testing.T) {
		var proxyCalls atomic.Int32
		tr := &ssrfStubTransport{}
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:       "x",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "http://127.0.0.1:8080", Path: "/api", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			HeaderProvider: func(agent.ReadonlyContext) (map[string]string, error) {
				return map[string]string{"Host": "custom-host.com"}, nil
			},
			Proxy: func(*http.Request) (*url.URL, error) {
				proxyCalls.Add(1)
				return nil, nil
			},
			AllowPrivateNetworkAccess: true,
		})
		got, err := rt.Run(toolContext(t), nil)
		wantResult(t, got, err, okResult)
		if proxyCalls.Load() != 0 {
			t.Errorf("proxyCalls = %d, want 0", proxyCalls.Load())
		}
		a := tr.snapshot()[0]
		if a.hasInfo || a.header.Get("Host") != "custom-host.com" {
			t.Errorf("hasInfo=%v header Host=%q", a.hasInfo, a.header.Get("Host"))
		}

		bad := newTool(t, openapitoolset.ToolConfig{
			Name:                      "x",
			Endpoint:                  openapitoolset.Endpoint{BaseURL: "http://[::1", Path: "/api", Method: "get"},
			Operation:                 map[string]any{},
			AllowPrivateNetworkAccess: true,
		})
		got, err = bad.Run(toolContext(t), nil)
		if got != nil || err == nil || !strings.Contains(err.Error(), "openapitoolset: build request URL") {
			t.Errorf("malformed URL Run() = (%v, %v)", got, err)
		}
	})

	t.Run("concurrent protected and unprotected runs under race", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		ts := newToolset(t, openapitoolset.Config{
			SpecText:                  `{"servers":[{"url":"` + srv.URL + `"}],"paths":{"/p":{"get":{"operationId":"ping"}}}}`,
			AllowPrivateNetworkAccess: true,
		})
		unprot, _ := ts.Tool("ping")

		tr := &ssrfStubTransport{}
		prot := newTool(t, openapitoolset.ToolConfig{
			Name:       "prot",
			Endpoint:   openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/p", Method: "get"},
			Operation:  map[string]any{},
			HTTPClient: &http.Client{Transport: tr},
			LookupHost: func(context.Context, string) ([]netip.Addr, error) {
				return []netip.Addr{netip.MustParseAddr("8.8.8.8")}, nil
			},
		})

		var wg sync.WaitGroup
		for range 16 {
			wg.Go(func() {
				for _, rt := range []*openapitoolset.RESTAPITool{unprot, prot} {
					got, err := rt.Run(nil, nil)
					if err != nil || got["ok"] != true {
						t.Errorf("concurrent Run() = (%v, %v)", got, err)
					}
				}
			})
		}
		wg.Wait()
	})
}
