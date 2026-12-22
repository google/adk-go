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

package authhandler

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"errors"
	"fmt"
	"io"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"golang.org/x/oauth2"

	"google.golang.org/adk/v2/internal/clientcert/clientcerttest"
	"google.golang.org/adk/v2/internal/googlemtls"
	"google.golang.org/adk/v2/internal/googlemtls/googlemtlstest"
	"google.golang.org/adk/v2/tool/toolauth"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

// stubClientCertSource makes googlemtls transports created during the test
// take their client certificate source from src. When via is non-nil, their
// mTLS requests go where via's transport sends requests, trusting the same
// roots, and bypass any proxy.
func stubClientCertSource(t *testing.T, src func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error), via *http.Client) {
	t.Helper()
	var configure func(*http.Transport)
	if via != nil {
		viaTr := via.Transport.(*http.Transport)
		configure = func(tr *http.Transport) {
			tr.Proxy = nil
			tr.DialContext = viaTr.DialContext
			tr.TLSClientConfig.RootCAs = viaTr.TLSClientConfig.RootCAs
			t.Cleanup(tr.CloseIdleConnections)
		}
	}
	t.Cleanup(googlemtls.SetTestHooks(src, configure))
}

func noClientCert() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
	return nil, nil
}

func TestDiscoverAuthServerMetadata_WellKnownOrderAndFallbacks(t *testing.T) {
	t.Run("root and empty path try two well-known URLs in order and return ErrDiscoveryFailed when all fail", func(t *testing.T) {
		for _, suffix := range []string{"", "/"} {
			t.Run("suffix="+suffix, func(t *testing.T) {
				var (
					mu    sync.Mutex
					paths []string
				)
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					mu.Lock()
					paths = append(paths, r.URL.Path)
					mu.Unlock()
					http.NotFound(w, r)
				}))
				t.Cleanup(srv.Close)

				got, err := DiscoverAuthServerMetadata(t.Context(), srv.URL+suffix)
				if !errors.Is(err, ErrDiscoveryFailed) {
					t.Fatalf("DiscoverAuthServerMetadata() error = %v, want ErrDiscoveryFailed", err)
				}
				if got != nil {
					t.Fatalf("DiscoverAuthServerMetadata() = %+v, want nil", got)
				}
				wantPaths := []string{
					"/.well-known/oauth-authorization-server",
					"/.well-known/openid-configuration",
				}
				if diff := cmp.Diff(wantPaths, paths); diff != "" {
					t.Errorf("request paths mismatch (-want +got):\n%s", diff)
				}
			})
		}
	})

	t.Run("non-root path tries three well-known URLs in order and falls back to third", func(t *testing.T) {
		var (
			mu    sync.Mutex
			paths []string
		)
		var issuer string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			paths = append(paths, r.URL.Path)
			mu.Unlock()
			if r.URL.Path == "/tenant/.well-known/openid-configuration" {
				w.Header().Set("Content-Type", "application/json")
				_, _ = fmt.Fprintf(w, `{"issuer":%q,"authorization_endpoint":"https://idp.example/auth","token_endpoint":"https://idp.example/token","scopes_supported":["read","write"],"registration_endpoint":"https://idp.example/register"}`, issuer)
				return
			}
			http.Error(w, "unavailable", http.StatusServiceUnavailable)
		}))
		t.Cleanup(srv.Close)
		issuer = srv.URL + "/tenant"

		got, err := DiscoverAuthServerMetadata(t.Context(), issuer)
		if err != nil {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
		}
		wantPaths := []string{
			"/.well-known/oauth-authorization-server/tenant",
			"/.well-known/openid-configuration/tenant",
			"/tenant/.well-known/openid-configuration",
		}
		if diff := cmp.Diff(wantPaths, paths); diff != "" {
			t.Errorf("request paths mismatch (-want +got):\n%s", diff)
		}
		wantMeta := &AuthServerMetadata{
			Issuer:                issuer,
			AuthorizationEndpoint: "https://idp.example/auth",
			TokenEndpoint:         "https://idp.example/token",
			ScopesSupported:       []string{"read", "write"},
			RegistrationEndpoint:  "https://idp.example/register",
		}
		if diff := cmp.Diff(wantMeta, got); diff != "" {
			t.Errorf("metadata mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("skips 3xx redirects without following, transport errors, oversized bodies, bad JSON, missing or null required fields, and mismatched issuer", func(t *testing.T) {
		tests := []struct {
			name         string
			firstAttempt func(w http.ResponseWriter, r *http.Request)
			transportErr bool
		}{
			{
				name: "302 redirect is not followed",
				firstAttempt: func(w http.ResponseWriter, r *http.Request) {
					http.Redirect(w, r, "/redirect-target", http.StatusFound)
				},
			},
			{
				name:         "transport error falls through",
				transportErr: true,
			},
			{
				name: "body larger than 1 MiB is rejected",
				firstAttempt: func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "application/json")
					padding := strings.Repeat("a", (1<<20)+16)
					_, _ = fmt.Fprintf(w, `{"issuer":%q,"authorization_endpoint":"https://a","token_endpoint":"https://t","pad":%q}`, "http://"+r.Host, padding)
				},
			},
			{
				name: "invalid JSON is skipped",
				firstAttempt: func(w http.ResponseWriter, _ *http.Request) {
					_, _ = io.WriteString(w, "{not valid json")
				},
			},
			{
				name: "missing authorization_endpoint is skipped",
				firstAttempt: func(w http.ResponseWriter, r *http.Request) {
					_, _ = fmt.Fprintf(w, `{"issuer":"http://%s","token_endpoint":"https://t"}`, r.Host)
				},
			},
			{
				name: "null token_endpoint is skipped",
				firstAttempt: func(w http.ResponseWriter, r *http.Request) {
					_, _ = fmt.Fprintf(w, `{"issuer":"http://%s","authorization_endpoint":"https://a","token_endpoint":null}`, r.Host)
				},
			},
			{
				name: "null issuer is skipped",
				firstAttempt: func(w http.ResponseWriter, _ *http.Request) {
					_, _ = io.WriteString(w, `{"issuer":null,"authorization_endpoint":"https://a","token_endpoint":"https://t"}`)
				},
			},
			{
				name: "non-string required field is skipped",
				firstAttempt: func(w http.ResponseWriter, r *http.Request) {
					_, _ = fmt.Fprintf(w, `{"issuer":"http://%s","authorization_endpoint":123,"token_endpoint":"https://t"}`, r.Host)
				},
			},
			{
				name: "mismatched issuer is skipped",
				firstAttempt: func(w http.ResponseWriter, _ *http.Request) {
					_, _ = io.WriteString(w, `{"issuer":"https://evil.example","authorization_endpoint":"https://evil.example/auth","token_endpoint":"https://evil.example/token"}`)
				},
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				var (
					mu             sync.Mutex
					redirectCalled bool
					issuer         string
				)
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch r.URL.Path {
					case "/redirect-target":
						mu.Lock()
						redirectCalled = true
						mu.Unlock()
						w.Header().Set("Content-Type", "application/json")
						_, _ = fmt.Fprintf(w, `{"issuer":%q,"authorization_endpoint":"https://bad/auth","token_endpoint":"https://bad/token"}`, issuer)
					case "/.well-known/oauth-authorization-server":
						tt.firstAttempt(w, r)
					case "/.well-known/openid-configuration":
						w.Header().Set("Content-Type", "application/json")
						_, _ = fmt.Fprintf(w, `{"issuer":%q,"authorization_endpoint":"https://good.example/auth","token_endpoint":"https://good.example/token"}`, issuer)
					default:
						http.NotFound(w, r)
					}
				}))
				t.Cleanup(srv.Close)
				issuer = srv.URL

				ctx := t.Context()
				if tt.transportErr {
					base := srv.Client().Transport
					client := &http.Client{
						Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
							if r.URL.Path == "/.well-known/oauth-authorization-server" {
								return nil, errors.New("simulated connection reset")
							}
							return base.RoundTrip(r)
						}),
					}
					ctx = context.WithValue(ctx, oauth2.HTTPClient, client)
				}

				got, err := DiscoverAuthServerMetadata(ctx, issuer)
				if err != nil {
					t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
				}
				if redirectCalled {
					t.Error("redirect target was requested; expected 3xx redirects not to be followed")
				}
				want := &AuthServerMetadata{
					Issuer:                issuer,
					AuthorizationEndpoint: "https://good.example/auth",
					TokenEndpoint:         "https://good.example/token",
				}
				if diff := cmp.Diff(want, got); diff != "" {
					t.Errorf("metadata mismatch (-want +got):\n%s", diff)
				}
			})
		}
	})

	t.Run("normalizes mtls.googleapis.com hosts across issuer, authorization, token, and registration endpoints", func(t *testing.T) {
		stubClientCertSource(t, noClientCert, nil)
		client := &http.Client{
			Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Path != "/.well-known/oauth-authorization-server" {
					return &http.Response{
						StatusCode: http.StatusNotFound,
						Body:       io.NopCloser(strings.NewReader("")),
					}, nil
				}
				body := `{
					"issuer": "https://auth.mtls.googleapis.com",
					"authorization_endpoint": "https://auth.mtls.googleapis.com/auth",
					"token_endpoint": "https://auth.mtls.googleapis.com/token",
					"scopes_supported": ["read", "write"],
					"registration_endpoint": "https://auth.mtls.googleapis.com/register"
				}`
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"application/json"}},
					Body:       io.NopCloser(strings.NewReader(body)),
				}, nil
			}),
		}
		ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

		got, err := DiscoverAuthServerMetadata(ctx, "https://auth.googleapis.com")
		if err != nil {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
		}
		want := &AuthServerMetadata{
			Issuer:                "https://auth.googleapis.com",
			AuthorizationEndpoint: "https://auth.googleapis.com/auth",
			TokenEndpoint:         "https://auth.googleapis.com/token",
			ScopesSupported:       []string{"read", "write"},
			RegistrationEndpoint:  "https://auth.googleapis.com/register",
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("metadata mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestDiscoverAuthServerMetadata_IssuerValidationAndInvalidInputs(t *testing.T) {
	t.Run("invalid issuer URLs return ErrDiscoveryFailed with zero HTTP requests", func(t *testing.T) {
		invalidURLs := []string{
			"",
			"not-a-url",
			"ftp://idp.example",
			"https://",
			"https://:8080",
			"://bad",
		}
		for _, issuerURL := range invalidURLs {
			t.Run("issuer="+issuerURL, func(t *testing.T) {
				calls := 0
				client := &http.Client{
					Transport: roundTripFunc(func(_ *http.Request) (*http.Response, error) {
						calls++
						return nil, errors.New("unexpected HTTP call")
					}),
				}
				ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

				got, err := DiscoverAuthServerMetadata(ctx, issuerURL)
				if !errors.Is(err, ErrDiscoveryFailed) {
					t.Fatalf("DiscoverAuthServerMetadata(%q) error = %v, want ErrDiscoveryFailed", issuerURL, err)
				}
				if got != nil {
					t.Fatalf("DiscoverAuthServerMetadata(%q) = %+v, want nil", issuerURL, got)
				}
				if calls != 0 {
					t.Errorf("HTTP calls = %d, want 0", calls)
				}
			})
		}
	})

	t.Run("issuer comparison accepts trailing slashes and plain-host mtls equivalence and rejects mix-up hosts", func(t *testing.T) {
		stubClientCertSource(t, noClientCert, nil)
		tests := []struct {
			name         string
			issuerURL    string
			metaIssuer   string
			wantAccepted bool
			wantIssuer   string
		}{
			{
				name:         "issuer URL without slash matches metadata issuer with trailing slash",
				issuerURL:    "https://idp.example",
				metaIssuer:   "https://idp.example/",
				wantAccepted: true,
				wantIssuer:   "https://idp.example/",
			},
			{
				name:         "issuer URL with trailing slash matches metadata issuer without slash",
				issuerURL:    "https://idp.example/",
				metaIssuer:   "https://idp.example",
				wantAccepted: true,
				wantIssuer:   "https://idp.example",
			},
			{
				name:         "multiple trailing slashes are trimmed symmetrically",
				issuerURL:    "https://idp.example/tenant///",
				metaIssuer:   "https://idp.example/tenant//",
				wantAccepted: true,
				wantIssuer:   "https://idp.example/tenant//",
			},
			{
				name:         "mtls issuer URL with trailing slash matches plain googleapis metadata issuer",
				issuerURL:    "https://auth.mtls.googleapis.com/",
				metaIssuer:   "https://auth.googleapis.com",
				wantAccepted: true,
				wantIssuer:   "https://auth.googleapis.com",
			},
			{
				name:         "mtls lookalike issuer spelled with U+0130 does not match plain googleapis metadata issuer",
				issuerURL:    "https://auth.mtls.googleap\u0130s.com",
				metaIssuer:   "https://auth.googleapis.com",
				wantAccepted: false,
			},
			{
				name:         "mix-up different host rejected",
				issuerURL:    "https://idp.example",
				metaIssuer:   "https://evil.example",
				wantAccepted: false,
			},
			{
				name:         "mix-up different mtls googleapis host rejected",
				issuerURL:    "https://auth.mtls.googleapis.com",
				metaIssuer:   "https://other.mtls.googleapis.com",
				wantAccepted: false,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				client := &http.Client{
					Transport: roundTripFunc(func(_ *http.Request) (*http.Response, error) {
						body := fmt.Sprintf(`{"issuer":%q,"authorization_endpoint":"https://auth.example/auth","token_endpoint":"https://auth.example/token"}`, tt.metaIssuer)
						return &http.Response{
							StatusCode: http.StatusOK,
							Header:     http.Header{"Content-Type": []string{"application/json"}},
							Body:       io.NopCloser(strings.NewReader(body)),
						}, nil
					}),
				}
				ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

				got, err := DiscoverAuthServerMetadata(ctx, tt.issuerURL)
				if !tt.wantAccepted {
					if !errors.Is(err, ErrDiscoveryFailed) {
						t.Fatalf("DiscoverAuthServerMetadata() error = %v, want ErrDiscoveryFailed", err)
					}
					if got != nil {
						t.Fatalf("DiscoverAuthServerMetadata() = %+v, want nil", got)
					}
					return
				}
				if err != nil {
					t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
				}
				if got.Issuer != tt.wantIssuer {
					t.Errorf("Issuer = %q, want %q", got.Issuer, tt.wantIssuer)
				}
			})
		}
	})
}

func TestDiscoverAuthServerMetadata_TimeoutsAndCancellation(t *testing.T) {
	t.Run("per-request timeout with live parent context falls through to next well-known URL", func(t *testing.T) {
		prevTimeout := discoveryTimeout
		discoveryTimeout = 25 * time.Millisecond
		t.Cleanup(func() { discoveryTimeout = prevTimeout })

		var (
			requests atomic.Int32
			issuer   string
		)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			requests.Add(1)
			if r.URL.Path == "/.well-known/oauth-authorization-server" {
				<-r.Context().Done()
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"issuer":%q,"authorization_endpoint":"https://idp.example/auth","token_endpoint":"https://idp.example/token"}`, issuer)
		}))
		t.Cleanup(srv.Close)
		issuer = srv.URL

		ctx, cancel := context.WithTimeout(t.Context(), 500*time.Millisecond)
		t.Cleanup(cancel)

		got, err := DiscoverAuthServerMetadata(ctx, issuer)
		if err != nil {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
		}
		if requests.Load() != 2 {
			t.Errorf("request count = %d, want 2", requests.Load())
		}
		want := &AuthServerMetadata{
			Issuer:                issuer,
			AuthorizationEndpoint: "https://idp.example/auth",
			TokenEndpoint:         "https://idp.example/token",
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("metadata mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("parent context cancel stops at first endpoint and returns context.Canceled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		t.Cleanup(cancel)

		var requests atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
			requests.Add(1)
			cancel()
			<-r.Context().Done()
		}))
		t.Cleanup(srv.Close)

		got, err := DiscoverAuthServerMetadata(ctx, srv.URL)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v, want context.Canceled", err)
		}
		if errors.Is(err, ErrDiscoveryFailed) {
			t.Errorf("error %v should not match ErrDiscoveryFailed", err)
		}
		if got != nil {
			t.Errorf("DiscoverAuthServerMetadata() = %+v, want nil", got)
		}
		if requests.Load() != 1 {
			t.Errorf("request count = %d, want 1", requests.Load())
		}
	})

	t.Run("parent context deadline stops at first endpoint and returns context.DeadlineExceeded", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 30*time.Millisecond)
		t.Cleanup(cancel)

		var requests atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
			requests.Add(1)
			<-r.Context().Done()
		}))
		t.Cleanup(srv.Close)

		got, err := DiscoverAuthServerMetadata(ctx, srv.URL)
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v, want context.DeadlineExceeded", err)
		}
		if errors.Is(err, ErrDiscoveryFailed) {
			t.Errorf("error %v should not match ErrDiscoveryFailed", err)
		}
		if got != nil {
			t.Errorf("DiscoverAuthServerMetadata() = %+v, want nil", got)
		}
		if requests.Load() != 1 {
			t.Errorf("request count = %d, want 1", requests.Load())
		}
	})

	t.Run("pre-canceled parent context makes zero requests", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		var requests atomic.Int32
		client := &http.Client{
			Transport: roundTripFunc(func(_ *http.Request) (*http.Response, error) {
				requests.Add(1)
				return nil, errors.New("unexpected HTTP call")
			}),
		}
		ctx = context.WithValue(ctx, oauth2.HTTPClient, client)

		got, err := DiscoverAuthServerMetadata(ctx, "https://idp.example")
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v, want context.Canceled", err)
		}
		if errors.Is(err, ErrDiscoveryFailed) {
			t.Errorf("error %v should not match ErrDiscoveryFailed", err)
		}
		if got != nil {
			t.Errorf("DiscoverAuthServerMetadata() = %+v, want nil", got)
		}
		if requests.Load() != 0 {
			t.Errorf("request count = %d, want 0", requests.Load())
		}
	})
}

func makeTestCert(t *testing.T, cn string, dnsNames []string, extKeyUsage x509.ExtKeyUsage) (tls.Certificate, *x509.Certificate) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatalf("GenerateKey: %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: cn},
		DNSNames:              dnsNames,
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(time.Hour),
		KeyUsage:              x509.KeyUsageDigitalSignature,
		ExtKeyUsage:           []x509.ExtKeyUsage{extKeyUsage},
		BasicConstraintsValid: true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatalf("CreateCertificate: %v", err)
	}
	leaf, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatalf("ParseCertificate: %v", err)
	}
	return tls.Certificate{
		Certificate: [][]byte{der},
		PrivateKey:  key,
		Leaf:        leaf,
	}, leaf
}

func newOfflineMTLSServer(t *testing.T, dnsNames []string, handler http.Handler) (*httptest.Server, *http.Client) {
	t.Helper()
	return newOfflineMTLSServerWithConnState(t, dnsNames, handler, nil)
}

// newOfflineMTLSServerWithConnState is newOfflineMTLSServer with connState
// set as the server's http.Server.ConnState.
func newOfflineMTLSServerWithConnState(t *testing.T, dnsNames []string, handler http.Handler, connState func(net.Conn, http.ConnState)) (*httptest.Server, *http.Client) {
	t.Helper()
	serverCert, serverLeaf := makeTestCert(t, "test-server", dnsNames, x509.ExtKeyUsageServerAuth)
	srv := httptest.NewUnstartedServer(handler)
	srv.Config.ConnState = connState
	srv.TLS = &tls.Config{
		Certificates: []tls.Certificate{serverCert},
		ClientAuth:   tls.RequestClientCert,
		MinVersion:   tls.VersionTLS12,
	}
	srv.StartTLS()
	t.Cleanup(srv.Close)

	roots := x509.NewCertPool()
	roots.AddCert(serverLeaf)
	addr := srv.Listener.Addr().String()
	dialer := &net.Dialer{}
	tr := &http.Transport{
		TLSClientConfig: &tls.Config{
			RootCAs:    roots,
			MinVersion: tls.VersionTLS12,
		},
		DialContext: func(ctx context.Context, network, _ string) (net.Conn, error) {
			return dialer.DialContext(ctx, network, addr)
		},
	}
	t.Cleanup(tr.CloseIdleConnections)
	return srv, &http.Client{Transport: tr}
}

func TestDiscoverAuthServerMetadata_GoogleMTLSClientCertAndPlainHostEdges(t *testing.T) {
	clientCert, _ := makeTestCert(t, "test-client", nil, x509.ExtKeyUsageClientAuth)
	allDNS := []string{
		"auth.googleapis.com",
		"auth.mtls.googleapis.com",
		"secretmanager.us.rep.googleapis.com",
		"secretmanager.eu.rep.googleapis.com",
		"idp.example",
	}

	t.Run("plain googleapis issuer with valid client cert presents cert and rewrites request host to mtls", func(t *testing.T) {
		t.Setenv("GOOGLE_API_USE_MTLS_ENDPOINT", "")
		var probeCalls atomic.Int32
		var (
			mu        sync.Mutex
			seenHosts []string
			seenCNs   []string
		)
		_, client := newOfflineMTLSServer(t, allDNS, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			seenHosts = append(seenHosts, r.Host)
			if r.TLS != nil && len(r.TLS.PeerCertificates) > 0 {
				seenCNs = append(seenCNs, r.TLS.PeerCertificates[0].Subject.CommonName)
			} else {
				seenCNs = append(seenCNs, "")
			}
			mu.Unlock()
			if r.URL.Path == "/.well-known/oauth-authorization-server" {
				http.NotFound(w, r)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"issuer":"https://auth.mtls.googleapis.com","authorization_endpoint":"https://accounts.mtls.googleapis.com/auth","token_endpoint":"https://oauth2.mtls.googleapis.com/token"}`)
		}))
		stubClientCertSource(t, func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
			return func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
				probeCalls.Add(1)
				return &clientCert, nil
			}, nil
		}, client)
		ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

		got, err := DiscoverAuthServerMetadata(ctx, "https://auth.googleapis.com")
		if err != nil {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
		}
		if probeCalls.Load() != 1 {
			t.Errorf("client cert callback calls = %d, want 1", probeCalls.Load())
		}
		if diff := cmp.Diff([]string{"auth.mtls.googleapis.com", "auth.mtls.googleapis.com"}, seenHosts); diff != "" {
			t.Errorf("request hosts mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"test-client", "test-client"}, seenCNs); diff != "" {
			t.Errorf("peer cert CNs mismatch (-want +got):\n%s", diff)
		}
		want := &AuthServerMetadata{
			Issuer:                "https://auth.googleapis.com",
			AuthorizationEndpoint: "https://accounts.googleapis.com/auth",
			TokenEndpoint:         "https://oauth2.googleapis.com/token",
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("metadata mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("plain googleapis issuer with explicit port preserves port when rewriting host to mtls", func(t *testing.T) {
		t.Setenv("GOOGLE_API_USE_MTLS_ENDPOINT", "")
		var (
			mu      sync.Mutex
			gotHost string
			gotCN   string
		)
		_, client := newOfflineMTLSServer(t, allDNS, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			gotHost = r.Host
			if r.TLS != nil && len(r.TLS.PeerCertificates) > 0 {
				gotCN = r.TLS.PeerCertificates[0].Subject.CommonName
			}
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"issuer":"https://auth.mtls.googleapis.com:8443","authorization_endpoint":"https://accounts.mtls.googleapis.com:8443/auth","token_endpoint":"https://oauth2.mtls.googleapis.com:8443/token"}`)
		}))
		stubClientCertSource(t, func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
			return func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
				return &clientCert, nil
			}, nil
		}, client)
		ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

		got, err := DiscoverAuthServerMetadata(ctx, "https://auth.googleapis.com:8443")
		if err != nil {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
		}
		if gotHost != "auth.mtls.googleapis.com:8443" {
			t.Errorf("request host = %q, want %q", gotHost, "auth.mtls.googleapis.com:8443")
		}
		if gotCN != "test-client" {
			t.Errorf("peer cert CN = %q, want %q", gotCN, "test-client")
		}
		want := &AuthServerMetadata{
			Issuer:                "https://auth.googleapis.com:8443",
			AuthorizationEndpoint: "https://accounts.googleapis.com:8443/auth",
			TokenEndpoint:         "https://oauth2.googleapis.com:8443/token",
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("metadata mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("closes its mtls connections when it returns", func(t *testing.T) {
		t.Setenv("GOOGLE_API_USE_MTLS_ENDPOINT", "")
		var open atomic.Int32
		_, client := newOfflineMTLSServerWithConnState(t, allDNS, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"issuer":"https://auth.googleapis.com","authorization_endpoint":"https://auth.googleapis.com/auth","token_endpoint":"https://auth.googleapis.com/token"}`)
		}), func(_ net.Conn, state http.ConnState) {
			switch state {
			case http.StateNew:
				open.Add(1)
			case http.StateClosed, http.StateHijacked:
				open.Add(-1)
			}
		})
		stubClientCertSource(t, func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
			return func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
				return &clientCert, nil
			}, nil
		}, client)
		ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

		if _, err := DiscoverAuthServerMetadata(ctx, "https://auth.googleapis.com"); err != nil {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
		}
		deadline := time.Now().Add(5 * time.Second)
		for open.Load() != 0 && time.Now().Before(deadline) {
			time.Sleep(10 * time.Millisecond)
		}
		if n := open.Load(); n != 0 {
			t.Errorf("%d server connections still open 5s after discovery returned, want 0", n)
		}
	})

	t.Run("custom RoundTripper does not carry Google API requests, which present the client cert on the mtls host", func(t *testing.T) {
		t.Setenv("GOOGLE_API_USE_MTLS_ENDPOINT", "")
		var (
			mu        sync.Mutex
			gotHost   string
			peerCount int
		)
		_, baseClient := newOfflineMTLSServer(t, allDNS, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			gotHost = r.Host
			if r.TLS != nil {
				peerCount = len(r.TLS.PeerCertificates)
			}
			mu.Unlock()
			if r.Host == "auth.mtls.googleapis.com" && (r.TLS == nil || len(r.TLS.PeerCertificates) == 0) {
				http.Error(w, "client certificate required", http.StatusForbidden)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"issuer":"https://auth.googleapis.com","authorization_endpoint":"https://accounts.googleapis.com/auth","token_endpoint":"https://oauth2.googleapis.com/token"}`)
		}))
		stubClientCertSource(t, func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
			return func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
				return &clientCert, nil
			}, nil
		}, baseClient)
		var customCalls atomic.Int32
		wrappedClient := &http.Client{
			Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				customCalls.Add(1)
				return baseClient.Transport.RoundTrip(r)
			}),
		}
		ctx := context.WithValue(t.Context(), oauth2.HTTPClient, wrappedClient)

		got, err := DiscoverAuthServerMetadata(ctx, "https://auth.googleapis.com")
		if err != nil {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
		}
		if gotHost != "auth.mtls.googleapis.com" {
			t.Errorf("request host = %q, want %q", gotHost, "auth.mtls.googleapis.com")
		}
		if peerCount != 1 {
			t.Errorf("peer cert count = %d, want 1", peerCount)
		}
		if n := customCalls.Load(); n != 0 {
			t.Errorf("custom RoundTripper calls = %d, want 0", n)
		}
		want := &AuthServerMetadata{
			Issuer:                "https://auth.googleapis.com",
			AuthorizationEndpoint: "https://accounts.googleapis.com/auth",
			TokenEndpoint:         "https://oauth2.googleapis.com/token",
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("metadata mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("mtls host, GOOGLE_API_USE_MTLS_ENDPOINT=never, and multi-region hosts still present client cert while keeping original request host", func(t *testing.T) {
		tests := []struct {
			name        string
			issuerURL   string
			mtlsEnv     string
			wantReqHost string
			wantMetaIss string
		}{
			{
				name:        "already mtls host keeps mtls host and presents cert",
				issuerURL:   "https://auth.mtls.googleapis.com",
				mtlsEnv:     "",
				wantReqHost: "auth.mtls.googleapis.com",
				wantMetaIss: "https://auth.googleapis.com",
			},
			{
				name:        "GOOGLE_API_USE_MTLS_ENDPOINT=never keeps plain host and presents cert",
				issuerURL:   "https://auth.googleapis.com",
				mtlsEnv:     "never",
				wantReqHost: "auth.googleapis.com",
				wantMetaIss: "https://auth.googleapis.com",
			},
			{
				name:        "multi-region us.rep host keeps original host and presents cert",
				issuerURL:   "https://secretmanager.us.rep.googleapis.com",
				mtlsEnv:     "",
				wantReqHost: "secretmanager.us.rep.googleapis.com",
				wantMetaIss: "https://secretmanager.us.rep.googleapis.com",
			},
			{
				name:        "multi-region eu.rep host keeps original host and presents cert",
				issuerURL:   "https://secretmanager.eu.rep.googleapis.com",
				mtlsEnv:     "",
				wantReqHost: "secretmanager.eu.rep.googleapis.com",
				wantMetaIss: "https://secretmanager.eu.rep.googleapis.com",
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Setenv("GOOGLE_API_USE_MTLS_ENDPOINT", tt.mtlsEnv)
				var (
					mu      sync.Mutex
					gotHost string
					gotCN   string
				)
				_, client := newOfflineMTLSServer(t, allDNS, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					mu.Lock()
					gotHost = r.Host
					if r.TLS != nil && len(r.TLS.PeerCertificates) > 0 {
						gotCN = r.TLS.PeerCertificates[0].Subject.CommonName
					}
					mu.Unlock()
					w.Header().Set("Content-Type", "application/json")
					_, _ = fmt.Fprintf(w, `{"issuer":%q,"authorization_endpoint":"https://auth.googleapis.com/auth","token_endpoint":"https://auth.googleapis.com/token"}`, tt.wantMetaIss)
				}))
				stubClientCertSource(t, func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
					return func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
						return &clientCert, nil
					}, nil
				}, client)
				ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

				got, err := DiscoverAuthServerMetadata(ctx, tt.issuerURL)
				if err != nil {
					t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
				}
				if gotHost != tt.wantReqHost {
					t.Errorf("request host = %q, want %q", gotHost, tt.wantReqHost)
				}
				if gotCN != "test-client" {
					t.Errorf("peer cert CN = %q, want %q", gotCN, "test-client")
				}
				if got.Issuer != tt.wantMetaIss {
					t.Errorf("Issuer = %q, want %q", got.Issuer, tt.wantMetaIss)
				}
			})
		}
	})

	t.Run("unavailable client cert keeps plain TLS on original host", func(t *testing.T) {
		t.Setenv("GOOGLE_API_USE_MTLS_ENDPOINT", "")
		var (
			mu        sync.Mutex
			gotHost   string
			peerCount int
		)
		_, client := newOfflineMTLSServer(t, allDNS, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			gotHost = r.Host
			if r.TLS != nil {
				peerCount = len(r.TLS.PeerCertificates)
			}
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"issuer":"https://auth.googleapis.com","authorization_endpoint":"https://auth.googleapis.com/auth","token_endpoint":"https://auth.googleapis.com/token"}`)
		}))
		stubClientCertSource(t, noClientCert, client)
		ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

		got, err := DiscoverAuthServerMetadata(ctx, "https://auth.googleapis.com")
		if err != nil {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
		}
		if gotHost != "auth.googleapis.com" {
			t.Errorf("request host = %q, want %q", gotHost, "auth.googleapis.com")
		}
		if peerCount != 0 {
			t.Errorf("peer cert count = %d, want 0", peerCount)
		}
		if got.Issuer != "https://auth.googleapis.com" {
			t.Errorf("Issuer = %q, want %q", got.Issuer, "https://auth.googleapis.com")
		}
	})

	t.Run("failing client cert source or callback fails discovery without serving a request", func(t *testing.T) {
		tests := []struct {
			name   string
			source func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error)
		}{
			{
				name: "Source returns error",
				source: func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
					return nil, errors.New("broken cert config")
				},
			},
			{
				name: "callback returns error",
				source: func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
					return func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
						return nil, errors.New("unreadable key file")
					}, nil
				},
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Setenv("GOOGLE_API_USE_MTLS_ENDPOINT", "")
				var served atomic.Int32
				_, client := newOfflineMTLSServer(t, allDNS, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					served.Add(1)
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{"issuer":"https://auth.googleapis.com","authorization_endpoint":"https://auth.googleapis.com/auth","token_endpoint":"https://auth.googleapis.com/token"}`)
				}))
				stubClientCertSource(t, tt.source, client)
				ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

				got, err := DiscoverAuthServerMetadata(ctx, "https://auth.googleapis.com")
				if !errors.Is(err, ErrDiscoveryFailed) {
					t.Fatalf("DiscoverAuthServerMetadata() = %+v, %v; want ErrDiscoveryFailed", got, err)
				}
				if n := served.Load(); n != 0 {
					t.Errorf("server served %d requests, want 0", n)
				}
			})
		}
	})

	t.Run("empty certificate from the callback goes to the mtls host without presenting a cert", func(t *testing.T) {
		t.Setenv("GOOGLE_API_USE_MTLS_ENDPOINT", "")
		var (
			mu        sync.Mutex
			gotHost   string
			peerCount int
		)
		_, client := newOfflineMTLSServer(t, allDNS, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			gotHost = r.Host
			if r.TLS != nil {
				peerCount = len(r.TLS.PeerCertificates)
			}
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"issuer":"https://auth.googleapis.com","authorization_endpoint":"https://auth.googleapis.com/auth","token_endpoint":"https://auth.googleapis.com/token"}`)
		}))
		stubClientCertSource(t, func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
			return func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
				return &tls.Certificate{}, nil
			}, nil
		}, client)
		ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

		got, err := DiscoverAuthServerMetadata(ctx, "https://auth.googleapis.com")
		if err != nil {
			t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
		}
		if gotHost != "auth.mtls.googleapis.com" {
			t.Errorf("request host = %q, want %q", gotHost, "auth.mtls.googleapis.com")
		}
		if peerCount != 0 {
			t.Errorf("peer cert count = %d, want 0", peerCount)
		}
		if got.Issuer != "https://auth.googleapis.com" {
			t.Errorf("Issuer = %q, want %q", got.Issuer, "https://auth.googleapis.com")
		}
	})

	t.Run("non-Google, HTTP, userinfo, and backslash authority URLs never invoke clientcert.Source or present a cert", func(t *testing.T) {
		t.Run("non-Google HTTPS host", func(t *testing.T) {
			var peerCount int
			_, client := newOfflineMTLSServer(t, allDNS, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.TLS != nil {
					peerCount = len(r.TLS.PeerCertificates)
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"issuer":"https://idp.example","authorization_endpoint":"https://idp.example/auth","token_endpoint":"https://idp.example/token"}`)
			}))
			var sourceCalls atomic.Int32
			stubClientCertSource(t, func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
				sourceCalls.Add(1)
				return func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
					return &clientCert, nil
				}, nil
			}, client)
			ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

			if _, err := DiscoverAuthServerMetadata(ctx, "https://idp.example"); err != nil {
				t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
			}
			if sourceCalls.Load() != 0 {
				t.Errorf("clientcert.Source calls = %d, want 0", sourceCalls.Load())
			}
			if peerCount != 0 {
				t.Errorf("peer cert count = %d, want 0", peerCount)
			}
		})

		t.Run("HTTP googleapis host is rejected without invoking clientcert.Source", func(t *testing.T) {
			var sourceCalls atomic.Int32
			stubClientCertSource(t, func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
				sourceCalls.Add(1)
				return func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
					return &clientCert, nil
				}, nil
			}, nil)
			var serverHits atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				serverHits.Add(1)
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"issuer":"http://auth.googleapis.com","authorization_endpoint":"http://auth.googleapis.com/auth","token_endpoint":"http://auth.googleapis.com/token"}`)
			}))
			t.Cleanup(srv.Close)
			addr := srv.Listener.Addr().String()
			dialer := &net.Dialer{}
			tr := &http.Transport{
				DialContext: func(ctx context.Context, network, _ string) (net.Conn, error) {
					return dialer.DialContext(ctx, network, addr)
				},
			}
			t.Cleanup(tr.CloseIdleConnections)
			ctx := context.WithValue(t.Context(), oauth2.HTTPClient, &http.Client{Transport: tr})

			if _, err := DiscoverAuthServerMetadata(ctx, "http://auth.googleapis.com"); !errors.Is(err, ErrDiscoveryFailed) {
				t.Fatalf("DiscoverAuthServerMetadata() error = %v, want ErrDiscoveryFailed", err)
			}
			if sourceCalls.Load() != 0 {
				t.Errorf("clientcert.Source calls = %d, want 0", sourceCalls.Load())
			}
			if serverHits.Load() != 0 {
				t.Errorf("HTTP server hits = %d, want 0", serverHits.Load())
			}
		})

		t.Run("userinfo and backslash authority never invoke clientcert.Source", func(t *testing.T) {
			for _, issuerURL := range []string{
				"https://user@auth.googleapis.com",
				`https://evil.example\auth.googleapis.com`,
				`https://evil.example\@auth.googleapis.com`,
			} {
				var peerCount int
				_, client := newOfflineMTLSServer(t, allDNS, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.TLS != nil {
						peerCount = len(r.TLS.PeerCertificates)
					}
					http.NotFound(w, r)
				}))
				var sourceCalls atomic.Int32
				stubClientCertSource(t, func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
					sourceCalls.Add(1)
					return func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
						return &clientCert, nil
					}, nil
				}, client)
				ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

				_, _ = DiscoverAuthServerMetadata(ctx, issuerURL)
				if sourceCalls.Load() != 0 {
					t.Errorf("issuerURL %q: clientcert.Source calls = %d, want 0", issuerURL, sourceCalls.Load())
				}
				if peerCount != 0 {
					t.Errorf("issuerURL %q: peer cert count = %d, want 0", issuerURL, peerCount)
				}
			}
		})
	})

	t.Run("plainGoogleAPIsURL leaves bare mtls.googleapis.com and non-ASCII names unchanged and rewrites nested mtls once", func(t *testing.T) {
		tests := []struct {
			in   string
			want string
		}{
			{
				in:   "https://mtls.googleapis.com/a",
				want: "https://mtls.googleapis.com/a",
			},
			{
				in:   "https://foo.mtls.mtls.googleapis.com:8443/p?q=1#f",
				want: "https://foo.mtls.googleapis.com:8443/p?q=1#f",
			},
			{
				in:   "https://accounts.mtls.googleapis.com/o/oauth2/v2/auth",
				want: "https://accounts.googleapis.com/o/oauth2/v2/auth",
			},
			{
				in:   "https://oauth2.mtls.googleapis.com:8443/token?realm=x",
				want: "https://oauth2.googleapis.com:8443/token?realm=x",
			},
			{
				in:   "https://idp.example/auth",
				want: "https://idp.example/auth",
			},
			{
				in:   "https://accounts.mtls.googleap\u0130s.com/auth",
				want: "https://accounts.mtls.googleap\u0130s.com/auth",
			},
			{
				in:   "https://[fe80::1%25a.mtls.googleapis.com]/token",
				want: "https://[fe80::1%25a.mtls.googleapis.com]/token",
			},
		}
		for _, tt := range tests {
			if got := plainGoogleAPIsURL(tt.in); got != tt.want {
				t.Errorf("plainGoogleAPIsURL(%q) = %q, want %q", tt.in, got, tt.want)
			}
		}
	})
}

func TestWithDiscoveredEndpoints_PreservesSetURLsKeyAndOriginal(t *testing.T) {
	meta := &AuthServerMetadata{
		Issuer:                "https://disc.example",
		AuthorizationEndpoint: "https://disc.example/auth",
		TokenEndpoint:         "https://disc.example/token",
	}

	t.Run("fills all four flow types, pins key, and leaves original config untouched", func(t *testing.T) {
		orig := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: "https://disc.example",
				Flows: &toolauth.OAuthFlows{
					Implicit:          &toolauth.OAuthFlow{Scopes: map[string]string{"read": "read"}},
					Password:          &toolauth.OAuthFlow{},
					ClientCredentials: &toolauth.OAuthFlow{},
					AuthorizationCode: &toolauth.OAuthFlow{},
				},
			},
		}
		snapshot := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: "https://disc.example",
				Flows: &toolauth.OAuthFlows{
					Implicit:          &toolauth.OAuthFlow{Scopes: map[string]string{"read": "read"}},
					Password:          &toolauth.OAuthFlow{},
					ClientCredentials: &toolauth.OAuthFlow{},
					AuthorizationCode: &toolauth.OAuthFlow{},
				},
			},
		}

		got := WithDiscoveredEndpoints(orig, "pre-key", meta)

		want := &toolauth.Config{
			CredentialKey: "pre-key",
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: "https://disc.example",
				Flows: &toolauth.OAuthFlows{
					Implicit: &toolauth.OAuthFlow{
						AuthorizationURL: "https://disc.example/auth",
						Scopes:           map[string]string{"read": "read"},
					},
					Password: &toolauth.OAuthFlow{
						TokenURL: "https://disc.example/token",
					},
					ClientCredentials: &toolauth.OAuthFlow{
						TokenURL: "https://disc.example/token",
					},
					AuthorizationCode: &toolauth.OAuthFlow{
						AuthorizationURL: "https://disc.example/auth",
						TokenURL:         "https://disc.example/token",
					},
				},
			},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("resolved config mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(snapshot, orig); diff != "" {
			t.Errorf("original config was mutated (-want +got):\n%s", diff)
		}
	})

	t.Run("preserves developer-set flow URLs while filling only empty ones", func(t *testing.T) {
		orig := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: "https://disc.example",
				Flows: &toolauth.OAuthFlows{
					Implicit: &toolauth.OAuthFlow{
						AuthorizationURL: "https://preset.example/auth",
					},
					Password: &toolauth.OAuthFlow{
						TokenURL: "https://preset.example/token",
					},
					ClientCredentials: &toolauth.OAuthFlow{
						TokenURL: "https://preset.example/token",
					},
					AuthorizationCode: &toolauth.OAuthFlow{
						AuthorizationURL: "https://preset.example/auth",
					},
				},
			},
		}

		got := WithDiscoveredEndpoints(orig, "pre-key", meta)

		want := &toolauth.Config{
			CredentialKey: "pre-key",
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: "https://disc.example",
				Flows: &toolauth.OAuthFlows{
					Implicit: &toolauth.OAuthFlow{
						AuthorizationURL: "https://preset.example/auth",
					},
					Password: &toolauth.OAuthFlow{
						TokenURL: "https://preset.example/token",
					},
					ClientCredentials: &toolauth.OAuthFlow{
						TokenURL: "https://preset.example/token",
					},
					AuthorizationCode: &toolauth.OAuthFlow{
						AuthorizationURL: "https://preset.example/auth",
						TokenURL:         "https://disc.example/token",
					},
				},
			},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("resolved config mismatch (-want +got):\n%s", diff)
		}
		if orig.AuthScheme.Flows.AuthorizationCode.TokenURL != "" {
			t.Errorf("original AuthorizationCode.TokenURL mutated to %q", orig.AuthScheme.Flows.AuthorizationCode.TokenURL)
		}
	})

	t.Run("preserves preset AuthorizationCode TokenURL while filling empty AuthorizationURL", func(t *testing.T) {
		orig := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: "https://disc.example",
				Flows: &toolauth.OAuthFlows{
					AuthorizationCode: &toolauth.OAuthFlow{
						TokenURL: "https://preset.example/token",
					},
				},
			},
		}

		got := WithDiscoveredEndpoints(orig, "pre-key", meta)

		want := &toolauth.Config{
			CredentialKey: "pre-key",
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: "https://disc.example",
				Flows: &toolauth.OAuthFlows{
					AuthorizationCode: &toolauth.OAuthFlow{
						AuthorizationURL: "https://disc.example/auth",
						TokenURL:         "https://preset.example/token",
					},
				},
			},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("resolved config mismatch (-want +got):\n%s", diff)
		}
		if orig.AuthScheme.Flows.AuthorizationCode.AuthorizationURL != "" {
			t.Errorf("original AuthorizationCode.AuthorizationURL mutated to %q", orig.AuthScheme.Flows.AuthorizationCode.AuthorizationURL)
		}
	})

	t.Run("nil flows still pins credential key on a copy", func(t *testing.T) {
		orig := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: "https://disc.example",
			},
		}

		got := WithDiscoveredEndpoints(orig, "pre-key", meta)
		if got.CredentialKey != "pre-key" {
			t.Errorf("CredentialKey = %q, want %q", got.CredentialKey, "pre-key")
		}
		if orig.CredentialKey != "" {
			t.Errorf("original CredentialKey mutated to %q", orig.CredentialKey)
		}
	})
}

// dialServer returns a transport that sends every connection to srv and
// trusts its certificate. A non-empty serverName replaces the TLS server name
// net/http would derive from the request's host.
func dialServer(t *testing.T, srv *googlemtlstest.Server, serverName string) *http.Transport {
	t.Helper()
	addr := srv.Listener.Addr().String()
	tr := &http.Transport{
		DialContext: func(ctx context.Context, network, _ string) (net.Conn, error) {
			var d net.Dialer
			return d.DialContext(ctx, network, addr)
		},
		TLSClientConfig: &tls.Config{RootCAs: srv.Roots, ServerName: serverName, MinVersion: tls.VersionTLS12},
	}
	t.Cleanup(tr.CloseIdleConnections)
	return tr
}

// servedRequests returns the requests srv has recorded so far.
func servedRequests(srv *googlemtlstest.Server) []googlemtlstest.Request {
	var reqs []googlemtlstest.Request
	for {
		select {
		case r := <-srv.Requests:
			reqs = append(reqs, r)
		default:
			return reqs
		}
	}
}

// An issuer host spelled with U+0130 lowercases to a *.googleapis.com name,
// but net/http dials its IDNA form, which is another host. The client
// certificate the environment configures is not presented to it.
func TestDiscoverAuthServerMetadata_NonASCIIGoogleAPIsLookalikeGetsNoClientCert(t *testing.T) {
	if !clientcerttest.Isolate(t) {
		return
	}
	srv := googlemtlstest.NewServer(t)
	srv.Route(t)
	// The server's certificate names only Google API hosts.
	client := &http.Client{Transport: dialServer(t, srv, "auth.googleapis.com")}
	ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

	got, err := DiscoverAuthServerMetadata(ctx, "https://evil.googleap\u0130s.com")
	if !errors.Is(err, ErrDiscoveryFailed) {
		t.Fatalf("DiscoverAuthServerMetadata() = %+v, %v; want ErrDiscoveryFailed", got, err)
	}
	reqs := servedRequests(srv)
	if len(reqs) == 0 {
		t.Fatal("no discovery request reached the server")
	}
	for _, r := range reqs {
		if r.PeerCerts != 0 {
			t.Errorf("server saw %+v, want no client certificate", r)
		}
	}
}

// mtls.googleapis.com has no mTLS name of its own, so discovery requests for
// it keep that host while presenting the environment's client certificate.
func TestDiscoverAuthServerMetadata_BareMTLSHostIsNotRewritten(t *testing.T) {
	if !clientcerttest.Isolate(t) {
		return
	}
	srv := googlemtlstest.NewServer(t)
	srv.Route(t)
	client := &http.Client{Transport: dialServer(t, srv, "")}
	ctx := context.WithValue(t.Context(), oauth2.HTTPClient, client)

	// The server answers 204 with no body, which holds no metadata.
	got, err := DiscoverAuthServerMetadata(ctx, "https://mtls.googleapis.com")
	if !errors.Is(err, ErrDiscoveryFailed) {
		t.Fatalf("DiscoverAuthServerMetadata() = %+v, %v; want ErrDiscoveryFailed", got, err)
	}
	reqs := servedRequests(srv)
	if len(reqs) != 2 {
		t.Fatalf("server saw %d requests, want 2: %+v", len(reqs), reqs)
	}
	leaf := googlemtlstest.Fingerprint(clientcerttest.HomeCertificate(t))
	for _, r := range reqs {
		want := googlemtlstest.Request{Host: "mtls.googleapis.com", ServerName: "mtls.googleapis.com", PeerCerts: 1, Leaf: leaf}
		if r != want {
			t.Errorf("server saw %+v, want %+v", r, want)
		}
	}
}

// net/http runs the TLS handshake with an https proxy using the transport's
// TLS config, so a proxy that asks for a client certificate would get the one
// meant for the Google API host. Discovery requests that present the
// certificate refuse such a proxy.
func TestDiscoverAuthServerMetadata_HTTPSProxyIsNotOfferedClientCert(t *testing.T) {
	if !clientcerttest.Isolate(t) {
		return
	}
	proxy := googlemtlstest.NewServer(t)
	orig := http.DefaultTransport
	t.Cleanup(func() { http.DefaultTransport = orig })
	def := dialServer(t, proxy, "")
	// The proxy's name is one the proxy's certificate covers.
	def.Proxy = func(*http.Request) (*url.URL, error) { return url.Parse("https://proxy.googleapis.com") }
	def.TLSClientConfig.ServerName = ""
	http.DefaultTransport = def

	got, err := DiscoverAuthServerMetadata(t.Context(), "https://auth.googleapis.com")
	if !errors.Is(err, ErrDiscoveryFailed) {
		t.Fatalf("DiscoverAuthServerMetadata() = %+v, %v; want ErrDiscoveryFailed", got, err)
	}
	for _, r := range servedRequests(proxy) {
		if r.PeerCerts != 0 {
			t.Errorf("proxy saw %+v, want no client certificate", r)
		}
	}
}

// metadataServer answers every request with status and a metadata document
// naming the server as its issuer, followed by pad spaces.
func metadataServer(t *testing.T, status, pad int) *httptest.Server {
	t.Helper()
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = fmt.Fprintf(w, `{"issuer":%q,"authorization_endpoint":%q,"token_endpoint":%q}`, srv.URL, srv.URL+"/auth", srv.URL+"/token")
		_, _ = io.WriteString(w, strings.Repeat(" ", pad))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestDiscoverAuthServerMetadata_RejectsMetadataInUnacceptedResponses(t *testing.T) {
	tests := []struct {
		name   string
		status int
		pad    int
	}{
		{name: "300 without a redirect", status: http.StatusMultipleChoices},
		{name: "404", status: http.StatusNotFound},
		{name: "500", status: http.StatusInternalServerError},
		{name: "200 with a body over 1 MiB", status: http.StatusOK, pad: maxDiscoveryBodyBytes},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := metadataServer(t, tt.status, tt.pad)

			got, err := DiscoverAuthServerMetadata(t.Context(), srv.URL)
			if !errors.Is(err, ErrDiscoveryFailed) || got != nil {
				t.Errorf("DiscoverAuthServerMetadata() = %+v, %v; want nil, ErrDiscoveryFailed", got, err)
			}
		})
	}
}

func TestDiscoverAuthServerMetadata_AcceptsBodyOfExactly1MiB(t *testing.T) {
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		doc := fmt.Sprintf(`{"issuer":%q,"authorization_endpoint":"https://idp.example/auth","token_endpoint":"https://idp.example/token"}`, srv.URL)
		_, _ = io.WriteString(w, doc+strings.Repeat(" ", maxDiscoveryBodyBytes-len(doc)))
	}))
	t.Cleanup(srv.Close)

	got, err := DiscoverAuthServerMetadata(t.Context(), srv.URL)
	if err != nil {
		t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
	}
	want := &AuthServerMetadata{
		Issuer:                srv.URL,
		AuthorizationEndpoint: "https://idp.example/auth",
		TokenEndpoint:         "https://idp.example/token",
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("metadata mismatch (-want +got):\n%s", diff)
	}
}

func TestDiscoverAuthServerMetadata_NextWellKnownURLReusesTheConnection(t *testing.T) {
	var newConns atomic.Int32
	var srv *httptest.Server
	srv = httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/.well-known/oauth-authorization-server" {
			w.WriteHeader(http.StatusNotFound)
			w.(http.Flusher).Flush()
			// The body arrives after the transport stops waiting to drain a body
			// closed unread, so only a caller that reads it keeps the connection.
			time.Sleep(200 * time.Millisecond)
			_, _ = io.WriteString(w, "not found")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"issuer":%q,"authorization_endpoint":"https://idp.example/auth","token_endpoint":"https://idp.example/token"}`, srv.URL)
	}))
	srv.Config.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateNew {
			newConns.Add(1)
		}
	}
	srv.Start()
	t.Cleanup(srv.Close)
	ctx := context.WithValue(t.Context(), oauth2.HTTPClient, srv.Client())

	got, err := DiscoverAuthServerMetadata(ctx, srv.URL)
	if err != nil {
		t.Fatalf("DiscoverAuthServerMetadata() error = %v", err)
	}
	want := &AuthServerMetadata{
		Issuer:                srv.URL,
		AuthorizationEndpoint: "https://idp.example/auth",
		TokenEndpoint:         "https://idp.example/token",
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("metadata mismatch (-want +got):\n%s", diff)
	}
	if n := newConns.Load(); n != 1 {
		t.Errorf("server connections = %d, want 1", n)
	}
}
