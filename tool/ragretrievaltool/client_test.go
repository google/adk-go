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

package ragretrievaltool

import (
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"errors"
	"io"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"cloud.google.com/go/auth"
	"cloud.google.com/go/auth/credentials"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/api/googleapi"
	"google.golang.org/api/option"
	"google.golang.org/genai"
)

const retrieveResponse = `{"contexts":{"contexts":[{"text":"first"},{},{"text":"second"}]}}`

// wireRecord is one request the fake service received.
type wireRecord struct {
	host string
	path string
	body map[string]any
}

// fakeService records every request and answers with status and body.
type fakeService struct {
	status int
	body   string

	mu   sync.Mutex
	reqs []wireRecord
}

func (f *fakeService) handle(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	var body map[string]any
	_ = json.Unmarshal(raw, &body)
	f.mu.Lock()
	f.reqs = append(f.reqs, wireRecord{host: r.Host, path: r.URL.Path, body: body})
	f.mu.Unlock()
	if r.Method != http.MethodPost {
		http.Error(w, "method "+r.Method, http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(f.status)
	_, _ = io.WriteString(w, f.body)
}

func (f *fakeService) records() []wireRecord {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]wireRecord(nil), f.reqs...)
}

func newFakeServer(t *testing.T, status int, body string) (*fakeService, *httptest.Server) {
	t.Helper()
	f := &fakeService{status: status, body: body}
	srv := httptest.NewServer(http.HandlerFunc(f.handle))
	t.Cleanup(srv.Close)
	return f, srv
}

// staticToken is a token provider whose token is always test-token.
type staticToken struct{}

func (staticToken) Token(context.Context) (*auth.Token, error) {
	return &auth.Token{Value: "test-token", Type: "Bearer"}, nil
}

// staticCredentials returns credentials with the token of staticToken and no
// project, so a test needs no credential lookup.
func staticCredentials() *auth.Credentials {
	return auth.NewCredentials(&auth.CredentialsOptions{TokenProvider: staticToken{}})
}

// jsonCredsLoader returns a credential loader that parses raw JSON using the
// caller's DetectOptions (including scopes and per-call HTTP transport).
func jsonCredsLoader(credType credentials.CredType, raw []byte) func(*credentials.DetectOptions) (*auth.Credentials, error) {
	return func(opts *credentials.DetectOptions) (*auth.Credentials, error) {
		return credentials.NewCredentialsFromJSON(credType, raw, opts)
	}
}

// transportFunc answers requests in process, so a client keeps its default
// endpoint and still reaches no network.
type transportFunc func(*http.Request) (*http.Response, error)

func (f transportFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestTool_DefaultFactories(t *testing.T) {
	var zero Tool
	if zero.clientFactory() == nil {
		t.Error("zero Tool.clientFactory() = nil, want defaultClient")
	}
	if zero.getenvFunc() == nil {
		t.Error("zero Tool.getenvFunc() = nil, want os.Getenv")
	}

	calledClient := false
	tl, err := New(Config{
		NewClient: func(context.Context, string, string) (Retriever, error) {
			calledClient = true
			return nil, errors.New("sentinel")
		},
		Getenv: func(k string) string { return "val-" + k },
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	if _, err := tl.clientFactory()(t.Context(), "p", "l"); err == nil || !calledClient {
		t.Errorf("clientFactory() called=%v err=%v, want custom factory invoked", calledClient, err)
	}
	if got := tl.getenvFunc()("K"); got != "val-K" {
		t.Errorf("getenvFunc()(\"K\") = %q, want %q", got, "val-K")
	}
}

func TestDefaultClient_WireRequestResponseAndCancel(t *testing.T) {
	f, srv := newFakeServer(t, http.StatusOK, retrieveResponse)
	r, err := newRESTRetrieverWithBase(t.Context(), "p", "l", srv.Client().Transport, staticCredentials(), option.WithEndpoint(srv.URL))
	if err != nil {
		t.Fatalf("newRESTRetrieverWithBase() error = %v", err)
	}
	t.Cleanup(func() { _ = r.Close() })
	store := &genai.VertexRAGStore{
		RAGCorpora:              []string{"c"},
		RAGResources:            []*genai.VertexRAGStoreRAGResource{{RAGCorpus: "rc", RAGFileIDs: []string{"f1"}}},
		VectorDistanceThreshold: new(0.4),
	}

	got, err := r.RetrieveContexts(t.Context(), RetrieveRequest{Store: store, Query: "q", SimilarityTopK: new(int32(7))})
	if err != nil {
		t.Fatalf("RetrieveContexts() error = %v", err)
	}
	if diff := cmp.Diff([]string{"first", "", "second"}, got); diff != "" {
		t.Errorf("RetrieveContexts() mismatch (-want +got):\n%s", diff)
	}
	if _, err := r.RetrieveContexts(t.Context(), RetrieveRequest{Store: store, Query: "q"}); err != nil {
		t.Fatalf("RetrieveContexts() without top-k error = %v", err)
	}

	wantStore := map[string]any{
		"ragCorpora":              []any{"c"},
		"ragResources":            []any{map[string]any{"ragCorpus": "rc", "ragFileIds": []any{"f1"}}},
		"vectorDistanceThreshold": 0.4,
	}
	want := []wireRecord{
		{
			path: "/v1beta1/projects/p/locations/l:retrieveContexts",
			body: map[string]any{
				"parent":         "projects/p/locations/l",
				"vertexRagStore": wantStore,
				"query":          map[string]any{"text": "q", "similarityTopK": 7.0},
			},
		},
		{
			path: "/v1beta1/projects/p/locations/l:retrieveContexts",
			body: map[string]any{
				"parent":         "projects/p/locations/l",
				"vertexRagStore": wantStore,
				"query":          map[string]any{"text": "q"},
			},
		},
	}
	if diff := cmp.Diff(want, f.records(), cmp.AllowUnexported(wireRecord{}), cmp.FilterPath(func(p cmp.Path) bool {
		return p.Last().String() == ".host"
	}, cmp.Ignore())); diff != "" {
		t.Errorf("wire requests mismatch (-want +got):\n%s", diff)
	}

	t.Run("HTTP error", func(t *testing.T) {
		_, srv := newFakeServer(t, http.StatusNotFound, `{"error":{"code":404,"message":"no corpus","status":"NOT_FOUND"}}`)
		r, err := newRESTRetrieverWithBase(t.Context(), "p", "l", srv.Client().Transport, staticCredentials(), option.WithEndpoint(srv.URL))
		if err != nil {
			t.Fatalf("newRESTRetrieverWithBase() error = %v", err)
		}
		t.Cleanup(func() { _ = r.Close() })
		got, err := r.RetrieveContexts(t.Context(), RetrieveRequest{Store: store, Query: "q"})
		var gerr *googleapi.Error
		if !errors.As(err, &gerr) || gerr.Code != http.StatusNotFound {
			t.Errorf("RetrieveContexts() error = %v, want a *googleapi.Error with code 404", err)
		}
		if got != nil {
			t.Errorf("RetrieveContexts() = %v, want nil", got)
		}
	})

	t.Run("canceled context", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		_, err := r.RetrieveContexts(ctx, RetrieveRequest{Store: store, Query: "q"})
		if !errors.Is(err, context.Canceled) {
			t.Errorf("RetrieveContexts() error = %v, want context.Canceled", err)
		}
	})
}

// connCounter counts the connections a server holds open.
type connCounter struct {
	mu   sync.Mutex
	open int
}

func (c *connCounter) track(_ net.Conn, s http.ConnState) {
	c.mu.Lock()
	defer c.mu.Unlock()
	switch s {
	case http.StateNew:
		c.open++
	case http.StateClosed, http.StateHijacked:
		c.open--
	}
}

func (c *connCounter) count() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.open
}

// waitForOpen polls c until it holds want connections or 5 s pass, and
// returns the last count.
func (c *connCounter) waitForOpen(want int) int {
	deadline := time.Now().Add(5 * time.Second)
	for c.count() != want && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	return c.count()
}

func newCountingServer(t *testing.T, h http.Handler) (*connCounter, *httptest.Server) {
	t.Helper()
	c := &connCounter{}
	srv := httptest.NewUnstartedServer(h)
	srv.Config.ConnState = c.track
	srv.Start()
	t.Cleanup(srv.Close)
	return c, srv
}

// tokenService is an OAuth 2.0 token endpoint. It records the scope of each
// JWT-bearer assertion it receives and answers with the token adc-token after
// stall, or not at all when the request ends first.
type tokenService struct {
	stall time.Duration

	mu     sync.Mutex
	scopes []string
}

func (s *tokenService) handle(w http.ResponseWriter, r *http.Request) {
	scope := assertionScope(r)
	s.mu.Lock()
	s.scopes = append(s.scopes, scope)
	s.mu.Unlock()
	select {
	case <-time.After(s.stall):
	case <-r.Context().Done():
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = io.WriteString(w, `{"access_token":"adc-token","token_type":"Bearer","expires_in":3600}`)
}

func (s *tokenService) requestScopes() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.scopes...)
}

// assertionScope returns the scope claim of the JWT in the request's
// assertion form field, or "" when there is none.
func assertionScope(r *http.Request) string {
	if err := r.ParseForm(); err != nil {
		return ""
	}
	parts := strings.Split(r.PostForm.Get("assertion"), ".")
	if len(parts) != 3 {
		return ""
	}
	raw, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return ""
	}
	var claims struct {
		Scope string `json:"scope"`
	}
	_ = json.Unmarshal(raw, &claims)
	return claims.Scope
}

// TestDefaultClient_CloseClosesItsServiceAndTokenConnections makes 30 calls
// through newRESTRetrieverWithCredentials with service account credentials,
// and checks on the server side that after each Close neither the service nor
// the token endpoint holds a connection of the calls, that an idle connection
// of http.DefaultTransport stays open, and that no goroutine remains.
//
// The goroutine baseline is taken after one warm-up call so process-wide
// initialization goroutines are excluded from the leak check.
func TestDefaultClient_CloseClosesItsServiceAndTokenConnections(t *testing.T) {
	tokenConns, tokenSrv := newCountingServer(t, http.HandlerFunc((&tokenService{}).handle))
	saJSON := []byte(serviceAccountJSON(t, tokenSrv.URL))
	f := &fakeService{status: http.StatusOK, body: retrieveResponse}
	conns, srv := newCountingServer(t, http.HandlerFunc(f.handle))
	otherConns, other := newCountingServer(t, http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	resp, err := http.Get(other.URL)
	if err != nil {
		t.Fatalf("http.Get() error = %v", err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	call := func(project string) {
		t.Helper()
		r, err := newRESTRetrieverWithCredentials(t.Context(), project, "l", jsonCredsLoader(credentials.ServiceAccount, saJSON), option.WithEndpoint(srv.URL))
		if err != nil {
			t.Fatalf("newRESTRetrieverWithCredentials(%q) error = %v", project, err)
		}
		if _, err := r.RetrieveContexts(t.Context(), RetrieveRequest{Store: &genai.VertexRAGStore{}, Query: "q"}); err != nil {
			t.Fatalf("RetrieveContexts() error = %v", err)
		}
		if err := r.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
	}
	call("p")
	conns.waitForOpen(0)
	tokenConns.waitForOpen(0)
	startGoroutines := runtime.NumGoroutine()

	const calls = 30
	for _, project := range []string{"p", ""} {
		for range calls / 2 {
			call(project)
		}
	}

	if got := conns.waitForOpen(0); got != 0 {
		t.Errorf("open service connections after Close = %d, want 0", got)
	}
	if got := tokenConns.waitForOpen(0); got != 0 {
		t.Errorf("open token endpoint connections after Close = %d, want 0", got)
	}
	if got := otherConns.count(); got != 1 {
		t.Errorf("open idle connections of http.DefaultTransport after Close = %d, want 1", got)
	}
	if got, want := len(f.records()), calls+1; got != want {
		t.Errorf("requests = %d, want %d (with the warm-up call)", got, want)
	}
	deadline := time.Now().Add(5 * time.Second)
	for runtime.NumGoroutine() > startGoroutines && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if got := runtime.NumGoroutine(); got > startGoroutines {
		t.Errorf("goroutines after Close = %d, want at most %d", got, startGoroutines)
	}
}

// TestDefaultClient_ContextBoundsTokenFetch checks that the context of a call
// also ends a token request the token endpoint does not answer.
func TestDefaultClient_ContextBoundsTokenFetch(t *testing.T) {
	for _, project := range []string{"p", ""} {
		t.Run("project="+project, func(t *testing.T) {
			tokenSrv := httptest.NewServer(http.HandlerFunc((&tokenService{stall: 3 * time.Second}).handle))
			t.Cleanup(tokenSrv.Close)
			saJSON := []byte(serviceAccountJSON(t, tokenSrv.URL))
			f, srv := newFakeServer(t, http.StatusOK, retrieveResponse)
			r, err := newRESTRetrieverWithCredentials(t.Context(), project, "l", jsonCredsLoader(credentials.ServiceAccount, saJSON), option.WithEndpoint(srv.URL))
			if err != nil {
				t.Fatalf("newRESTRetrieverWithCredentials() error = %v", err)
			}
			t.Cleanup(func() { _ = r.Close() })

			ctx, cancel := context.WithTimeout(t.Context(), 300*time.Millisecond)
			defer cancel()
			start := time.Now()
			_, err = r.RetrieveContexts(ctx, RetrieveRequest{Store: &genai.VertexRAGStore{}, Query: "q"})
			elapsed := time.Since(start)

			if !errors.Is(err, context.DeadlineExceeded) {
				t.Errorf("RetrieveContexts() error = %v, want context.DeadlineExceeded", err)
			}
			if elapsed > 2*time.Second {
				t.Errorf("RetrieveContexts() returned after %v, want it to return at the 300ms deadline", elapsed)
			}
			if got := len(f.records()); got != 0 {
				t.Errorf("service requests = %d, want 0", got)
			}
		})
	}
}

// TestDefaultClient_X509WorkloadIdentityFederation checks that credentials of
// an X.509 workload identity pool, whose subject token is a client
// certificate, authenticate a call with the token of the security token
// service.
func TestDefaultClient_X509WorkloadIdentityFederation(t *testing.T) {
	sts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"access_token":"sts-token","issued_token_type":"urn:ietf:params:oauth:token-type:access_token","token_type":"Bearer","expires_in":3600}`)
	}))
	t.Cleanup(sts.Close)
	adc, err := json.Marshal(map[string]any{
		"type":               "external_account",
		"audience":           "//iam.googleapis.com/projects/123/locations/global/workloadIdentityPools/pool/providers/prov",
		"subject_token_type": "urn:ietf:params:oauth:token-type:mtls",
		"token_url":          sts.URL + "/v1/token",
		"credential_source": map[string]any{
			"certificate": map[string]any{"certificate_config_location": writeCertificateConfig(t)},
		},
	})
	if err != nil {
		t.Fatalf("Marshal() error = %v", err)
	}
	var gotAuth string
	f := &fakeService{status: http.StatusOK, body: retrieveResponse}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		f.handle(w, r)
	}))
	t.Cleanup(srv.Close)

	r, err := newRESTRetrieverWithCredentials(t.Context(), "p", "l", jsonCredsLoader(credentials.ExternalAccount, adc), option.WithEndpoint(srv.URL))
	if err != nil {
		t.Fatalf("newRESTRetrieverWithCredentials() error = %v", err)
	}
	t.Cleanup(func() { _ = r.Close() })
	got, err := r.RetrieveContexts(t.Context(), RetrieveRequest{Store: &genai.VertexRAGStore{}, Query: "q"})
	if err != nil {
		t.Fatalf("RetrieveContexts() error = %v", err)
	}
	if diff := cmp.Diff([]string{"first", "", "second"}, got); diff != "" {
		t.Errorf("RetrieveContexts() mismatch (-want +got):\n%s", diff)
	}
	if got := len(f.records()); got != 1 {
		t.Fatalf("requests = %d, want 1", got)
	}
	if gotAuth != "Bearer sts-token" {
		t.Errorf("Authorization = %q, want %q", gotAuth, "Bearer sts-token")
	}
}

// writeCertificateConfig writes a self-signed client certificate, its key and
// a certificate configuration that names them, and returns the path of the
// configuration.
func writeCertificateConfig(t *testing.T) string {
	t.Helper()
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatalf("GenerateKey() error = %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "workload"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatalf("CreateCertificate() error = %v", err)
	}
	certPath := writeFile(t, "cert.pem", string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})))
	keyPath := writeFile(t, "key.pem", string(pem.EncodeToMemory(&pem.Block{Type: "RSA PRIVATE KEY", Bytes: x509.MarshalPKCS1PrivateKey(key)})))
	cfg, err := json.Marshal(map[string]any{
		"cert_configs": map[string]any{"workload": map[string]string{"cert_path": certPath, "key_path": keyPath}},
	})
	if err != nil {
		t.Fatalf("Marshal() error = %v", err)
	}
	return writeFile(t, "certificate_config.json", string(cfg))
}

func TestDefaultClient_ProjectAndLocationFallback(t *testing.T) {
	t.Run("location selects the host and the parent", func(t *testing.T) {
		tests := []struct {
			location   string
			wantHost   string
			wantParent string
		}{
			{location: "", wantHost: "aiplatform.googleapis.com", wantParent: "projects/p/locations/global"},
			{location: "global", wantHost: "aiplatform.googleapis.com", wantParent: "projects/p/locations/global"},
			{location: "us-central1", wantHost: "us-central1-aiplatform.googleapis.com", wantParent: "projects/p/locations/us-central1"},
		}
		for _, tt := range tests {
			t.Run(tt.location, func(t *testing.T) {
				var gotHost, gotPath string
				rt := transportFunc(func(r *http.Request) (*http.Response, error) {
					gotHost, gotPath = r.URL.Host, r.URL.Path
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": {"application/json"}},
						Body:       io.NopCloser(strings.NewReader(retrieveResponse)),
						Request:    r,
					}, nil
				})
				r, err := newRESTRetrieverWithBase(t.Context(), "p", tt.location, rt, staticCredentials())
				if err != nil {
					t.Fatalf("newRESTRetrieverWithBase() error = %v", err)
				}
				t.Cleanup(func() { _ = r.Close() })
				if _, err := r.RetrieveContexts(t.Context(), RetrieveRequest{Store: &genai.VertexRAGStore{}, Query: "q"}); err != nil {
					t.Fatalf("RetrieveContexts() error = %v", err)
				}
				if gotHost != tt.wantHost {
					t.Errorf("host = %q, want %q", gotHost, tt.wantHost)
				}
				if want := "/v1beta1/" + tt.wantParent + ":retrieveContexts"; gotPath != want {
					t.Errorf("path = %q, want %q", gotPath, want)
				}
			})
		}
	})

	t.Run("ADC authenticates the request; empty project and location take the ADC project and global", func(t *testing.T) {
		tests := []struct {
			project  string
			wantPath string
		}{
			{project: "", wantPath: "/v1beta1/projects/adc-proj/locations/global:retrieveContexts"},
			{project: "p", wantPath: "/v1beta1/projects/p/locations/global:retrieveContexts"},
		}
		for _, tt := range tests {
			t.Run("project="+tt.project, func(t *testing.T) {
				tokens := &tokenService{}
				tokenSrv := httptest.NewServer(http.HandlerFunc(tokens.handle))
				t.Cleanup(tokenSrv.Close)
				saJSON := []byte(serviceAccountJSON(t, tokenSrv.URL))
				var gotAuth string
				f := &fakeService{status: http.StatusOK, body: retrieveResponse}
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					gotAuth = r.Header.Get("Authorization")
					f.handle(w, r)
				}))
				t.Cleanup(srv.Close)

				r, err := newRESTRetrieverWithCredentials(t.Context(), tt.project, "", jsonCredsLoader(credentials.ServiceAccount, saJSON), option.WithEndpoint(srv.URL))
				if err != nil {
					t.Fatalf("newRESTRetrieverWithCredentials() error = %v", err)
				}
				t.Cleanup(func() { _ = r.Close() })
				if _, err := r.RetrieveContexts(t.Context(), RetrieveRequest{Store: &genai.VertexRAGStore{}, Query: "q"}); err != nil {
					t.Fatalf("RetrieveContexts() error = %v", err)
				}
				recs := f.records()
				if len(recs) != 1 {
					t.Fatalf("requests = %d, want 1", len(recs))
				}
				if recs[0].path != tt.wantPath {
					t.Errorf("path = %q, want %q", recs[0].path, tt.wantPath)
				}
				if gotAuth != "Bearer adc-token" {
					t.Errorf("Authorization = %q, want %q", gotAuth, "Bearer adc-token")
				}
				wantScopes := []string{"https://www.googleapis.com/auth/cloud-platform https://www.googleapis.com/auth/cloud-platform.read-only"}
				if diff := cmp.Diff(wantScopes, tokens.requestScopes()); diff != "" {
					t.Errorf("scopes of the token requests mismatch (-want +got):\n%s", diff)
				}
			})
		}
	})

	t.Run("ADC without a project is an error", func(t *testing.T) {
		userJSON := []byte(`{"type":"authorized_user","client_id":"id","client_secret":"secret","refresh_token":"token"}`)
		r, err := newRESTRetrieverWithCredentials(t.Context(), "", "us-central1", jsonCredsLoader(credentials.AuthorizedUser, userJSON))
		if err == nil {
			_ = r.Close()
			t.Fatal("newRESTRetrieverWithCredentials() error = nil, want an error")
		}
		if !strings.Contains(err.Error(), "project") {
			t.Errorf("newRESTRetrieverWithCredentials() error = %q, want it to say no project was found", err)
		}
	})

	t.Run("credential detection error is wrapped", func(t *testing.T) {
		wantErr := errors.New("no credentials")
		r, err := newRESTRetrieverWithCredentials(t.Context(), "p", "us-central1", func(*credentials.DetectOptions) (*auth.Credentials, error) {
			return nil, wantErr
		})
		if err == nil {
			_ = r.Close()
			t.Fatal("newRESTRetrieverWithCredentials() error = nil, want an error")
		}
		if !errors.Is(err, wantErr) {
			t.Errorf("newRESTRetrieverWithCredentials() error = %v, want errors.Is(_, %v)", err, wantErr)
		}
	})
}

func writeFile(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("WriteFile() error = %v", err)
	}
	return path
}

// serviceAccountJSON returns a service account key of the project adc-proj
// whose tokens come from tokenURL.
func serviceAccountJSON(t *testing.T, tokenURL string) string {
	t.Helper()
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatalf("GenerateKey() error = %v", err)
	}
	der, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		t.Fatalf("MarshalPKCS8PrivateKey() error = %v", err)
	}
	raw, err := json.Marshal(map[string]string{
		"type":           "service_account",
		"project_id":     "adc-proj",
		"private_key_id": "k",
		"private_key":    string(pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der})),
		"client_email":   "sa@adc-proj.iam.gserviceaccount.com",
		"client_id":      "1",
		"token_uri":      tokenURL,
	})
	if err != nil {
		t.Fatalf("Marshal() error = %v", err)
	}
	return string(raw)
}
