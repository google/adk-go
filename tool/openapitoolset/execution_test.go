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
	"errors"
	"fmt"
	"io"
	"math"
	"mime"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/version"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/openapitoolset"
	"google.golang.org/adk/v2/tool/toolauth"
)

// seenRequest is what the test server received.
type seenRequest struct {
	method      string
	escapedPath string
	rawQuery    string
	header      http.Header
	cookies     map[string]string
	body        string
}

// apiServer records every request it receives.
type apiServer struct {
	*httptest.Server
	mu   sync.Mutex
	reqs []seenRequest
}

// newAPIServer starts a server that records each request and then calls
// handler, or answers 200 {"ok":true} when handler is nil.
func newAPIServer(t *testing.T, handler http.HandlerFunc) *apiServer {
	t.Helper()
	s := &apiServer{}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		cookies := map[string]string{}
		for _, c := range r.Cookies() {
			cookies[c.Name] = c.Value
		}
		s.mu.Lock()
		s.reqs = append(s.reqs, seenRequest{
			method:      r.Method,
			escapedPath: r.URL.EscapedPath(),
			rawQuery:    r.URL.RawQuery,
			header:      r.Header.Clone(),
			cookies:     cookies,
			body:        string(body),
		})
		s.mu.Unlock()
		if handler != nil {
			handler(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"ok":true}`)
	}))
	t.Cleanup(s.Close)
	return s
}

func (s *apiServer) requests() []seenRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]seenRequest(nil), s.reqs...)
}

// only returns the single request the server received.
func (s *apiServer) only(t *testing.T) seenRequest {
	t.Helper()
	reqs := s.requests()
	if len(reqs) != 1 {
		t.Fatalf("server saw %d requests, want 1", len(reqs))
	}
	return reqs[0]
}

func (s *apiServer) wantNoRequests(t *testing.T) {
	t.Helper()
	if n := len(s.requests()); n != 0 {
		t.Errorf("server saw %d requests, want 0", n)
	}
}

// toolContext returns the context of tool call "call-1" in a fresh session.
func toolContext(t *testing.T) agent.Context {
	t.Helper()
	return toolContextWith(t, t.Context())
}

func toolContextWith(t *testing.T, ctx context.Context) agent.Context {
	t.Helper()
	created, err := session.InMemoryService().Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "user"})
	if err != nil {
		t.Fatalf("Create session: %v", err)
	}
	ic := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{Session: created.Session})
	return agent.NewToolContext(ic, "call-1", nil, nil)
}

// execErr is the error map RESTAPITool returns to the model.
func execErr(toolName, msg string) map[string]any {
	return map[string]any{"error": "Tool " + toolName + " execution failed. Analyze this execution error and your inputs. Retry with adjustments if applicable. But make sure don't retry more than 3 times. Execution Error: " + msg}
}

var okResult = map[string]any{"ok": true}

func wantResult(t *testing.T, got map[string]any, err error, want map[string]any) {
	t.Helper()
	if err != nil {
		t.Fatalf("Run() error = %v", err)
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Run() result mismatch (-want +got):\n%s", diff)
	}
}

func userAgent(toolName string) string {
	return "google-adk/" + version.Version + " (tool: " + toolName + ")"
}

// opTool builds a tool named "x" for one operation against base.
func opTool(t *testing.T, base, path, method string, op map[string]any) *openapitoolset.RESTAPITool {
	t.Helper()
	return newTool(t, openapitoolset.ToolConfig{Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: base, Path: path, Method: method}, Operation: op, AllowPrivateNetworkAccess: true})
}

// bodyTool builds tool "x" from a JSON spec text (which keeps property order)
// whose POST /b operation has one media type with the given media type object.
func bodyTool(t *testing.T, base, mediaType, mediaObject string) *openapitoolset.RESTAPITool {
	t.Helper()
	spec := fmt.Sprintf(`{"servers":[{"url":%q}],"paths":{"/b":{"post":{"operationId":"x","requestBody":{"content":{%q:%s}}}}}}`, base, mediaType, mediaObject)
	return mustTool(t, newToolset(t, openapitoolset.Config{SpecText: spec, AllowPrivateNetworkAccess: true}), "x")
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func stubResponse(body string) *http.Response {
	return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(body))}
}

var oauth2Scheme = toolauth.Scheme{
	Type: toolauth.SchemeTypeOAuth2,
	Flows: &toolauth.OAuthFlows{AuthorizationCode: &toolauth.OAuthFlow{
		AuthorizationURL: "https://e/a", TokenURL: "https://e/t", Scopes: map[string]string{"read": "Read"},
	}},
}

var pendingResult = map[string]any{"pending": true, "message": "Needs your authorization to access your data."}

func TestRun_PendingCredentialRequest(t *testing.T) {
	tests := []struct {
		name         string
		scheme       toolauth.Scheme
		cred         *toolauth.Credential
		wantScheme   toolauth.Scheme
		wantClientID string
	}{
		{
			name:   "oauth2 client credential",
			scheme: oauth2Scheme,
			cred:   &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "c", ClientSecret: "s"}},
			wantScheme: toolauth.Scheme{
				Type: toolauth.SchemeTypeOAuth2,
				Flows: &toolauth.OAuthFlows{AuthorizationCode: &toolauth.OAuthFlow{
					AuthorizationURL: "https://e/a", TokenURL: "https://e/t", Scopes: map[string]string{"read": "Read"},
				}},
			},
			wantClientID: "c",
		},
		{
			name:       "apiKey without credential",
			scheme:     toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"},
			wantScheme: toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{
				Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/p", Method: "get"}, Operation: map[string]any{},
				AuthScheme: &tc.scheme, AuthCredential: tc.cred,
			})
			ctx := toolContext(t)
			got, err := rt.Run(ctx, map[string]any{})
			wantResult(t, got, err, pendingResult)
			srv.wantNoRequests(t)
			reqs := ctx.Actions().RequestedAuthConfigs
			if len(reqs) != 1 {
				t.Fatalf("RequestedAuthConfigs has %d entries, want 1", len(reqs))
			}
			cfg, ok := reqs["call-1"]
			if !ok {
				t.Fatalf("RequestedAuthConfigs = %v, want an entry for call-1", reqs)
			}
			if diff := cmp.Diff(tc.wantScheme, cfg.AuthScheme); diff != "" {
				t.Errorf("requested AuthScheme mismatch (-want +got):\n%s", diff)
			}
			if tc.wantClientID != "" {
				if cfg.RawAuthCredential == nil || cfg.RawAuthCredential.OAuth2 == nil || cfg.RawAuthCredential.OAuth2.ClientID != tc.wantClientID {
					t.Errorf("requested RawAuthCredential = %+v, want OAuth2.ClientID %q", cfg.RawAuthCredential, tc.wantClientID)
				}
			}
		})
	}
}

func TestRun_CredentialConfigurationErrors(t *testing.T) {
	apiKey := toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"}
	tests := []struct {
		name     string
		scheme   toolauth.Scheme
		cred     *toolauth.Credential
		nilCtx   bool
		wantText string
	}{
		{name: "oauth2 without credential", scheme: oauth2Scheme, wantText: "auth_credential is empty for scheme oauth2.Please create AuthCredential using OAuth2Auth."},
		{
			name: "oauth2 without client id", scheme: oauth2Scheme,
			cred:     &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientSecret: "s"}},
			wantText: "OAuth2 credentials client_id is missing.",
		},
		{name: "apiKey needing an answer, nil context", scheme: apiKey, nilCtx: true, wantText: "missing auth credential"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{
				Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/p", Method: "get"}, Operation: map[string]any{},
				AuthScheme: &tc.scheme, AuthCredential: tc.cred,
			})
			var ctx agent.Context
			if !tc.nilCtx {
				ctx = toolContext(t)
			}
			got, err := rt.Run(ctx, map[string]any{})
			if got != nil {
				t.Errorf("Run() result = %v, want nil", got)
			}
			wantErr(t, err, openapitoolset.ErrMissingAuthCredential, tc.wantText)
			srv.wantNoRequests(t)
			if ctx != nil && len(ctx.Actions().RequestedAuthConfigs) != 0 {
				t.Errorf("RequestedAuthConfigs = %v, want none", ctx.Actions().RequestedAuthConfigs)
			}
		})
	}
}

func TestRun_AttachesCredential(t *testing.T) {
	apiKeyIn := func(in, name string) *toolauth.Scheme {
		return &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: in, Name: name}
	}
	apiKeyCred := func(k string) *toolauth.Credential {
		return &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: k}
	}
	httpScheme := &toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}
	basic := func(u, p string) *toolauth.Credential {
		return &toolauth.Credential{AuthType: toolauth.CredentialTypeHTTP, HTTP: &toolauth.HTTPAuth{Scheme: "basic", Credentials: toolauth.HTTPCredentials{Username: u, Password: p}}}
	}
	bearer := func(tok string) *toolauth.Credential {
		return &toolauth.Credential{AuthType: toolauth.CredentialTypeHTTP, HTTP: &toolauth.HTTPAuth{Scheme: "bearer", Credentials: toolauth.HTTPCredentials{Token: tok}}}
	}
	extra := map[string]string{"X-Extra": "e"}
	tests := []struct {
		name       string
		scheme     *toolauth.Scheme
		cred       *toolauth.Credential
		wantHeader map[string]string // "" means absent
		wantQuery  string
		wantCookie map[string]string
	}{
		{name: "apiKey header", scheme: apiKeyIn("header", "X-API-Key"), cred: apiKeyCred("k1"), wantHeader: map[string]string{"X-API-Key": "k1", "Authorization": ""}},
		{name: "apiKey query", scheme: apiKeyIn("query", "key"), cred: apiKeyCred("k2"), wantQuery: "key=k2"},
		{name: "apiKey cookie", scheme: apiKeyIn("cookie", "sid"), cred: apiKeyCred("k3"), wantCookie: map[string]string{"sid": "k3"}},
		{name: "http bearer", scheme: httpScheme, cred: bearer("tok"), wantHeader: map[string]string{"Authorization": "Bearer tok"}},
		{name: "http basic", scheme: httpScheme, cred: basic("u", "p"), wantHeader: map[string]string{"Authorization": "Basic dTpw"}},
		{name: "http basic password only", scheme: httpScheme, cred: basic("", "p"), wantHeader: map[string]string{"Authorization": "Basic OnA="}},
		{
			name: "oauth2 access token", scheme: &oauth2Scheme,
			cred:       &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{AccessToken: "at"}},
			wantHeader: map[string]string{"Authorization": "Bearer at"},
		},
		{name: "apiKey scheme, bearer credential", scheme: apiKeyIn("header", "X-API-Key"), cred: bearer("tt"), wantHeader: map[string]string{"Authorization": "Bearer tt", "X-API-Key": ""}},
		{name: "oauth2 scheme, apiKey credential", scheme: &oauth2Scheme, cred: apiKeyCred("k"), wantHeader: map[string]string{"Authorization": ""}},
		{
			name:       "no scheme, additional headers",
			cred:       &toolauth.Credential{AuthType: toolauth.CredentialTypeHTTP, HTTP: &toolauth.HTTPAuth{Scheme: "bearer", Credentials: toolauth.HTTPCredentials{Token: "unused"}, AdditionalHeaders: extra}},
			wantHeader: map[string]string{"X-Extra": "e", "Authorization": ""},
		},
		{
			name: "apiKey plus additional headers", scheme: apiKeyIn("header", "X-API-Key"),
			cred:       &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "k1", HTTP: &toolauth.HTTPAuth{Scheme: "bearer", AdditionalHeaders: extra}},
			wantHeader: map[string]string{"X-Extra": "e", "X-API-Key": "k1"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{
				Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/p", Method: "get"}, Operation: map[string]any{},
				AuthScheme: tc.scheme, AuthCredential: tc.cred, AllowPrivateNetworkAccess: true,
			})
			got, err := rt.Run(toolContext(t), map[string]any{})
			wantResult(t, got, err, okResult)
			req := srv.only(t)
			for k, want := range tc.wantHeader {
				if got := req.header.Get(k); got != want {
					t.Errorf("header %s = %q, want %q", k, got, want)
				}
			}
			if req.rawQuery != tc.wantQuery {
				t.Errorf("query = %q, want %q", req.rawQuery, tc.wantQuery)
			}
			wantCookie := tc.wantCookie
			if wantCookie == nil {
				wantCookie = map[string]string{}
			}
			if diff := cmp.Diff(wantCookie, req.cookies); diff != "" {
				t.Errorf("cookies mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// A declared parameter with the credential's name and location does not
// replace the credential, and a cookie is sent once.
func TestRun_CredentialWinsOverSameNamedArgument(t *testing.T) {
	tests := []struct {
		in         string
		wantHeader string
		wantQuery  string
		wantCookie string
	}{
		{in: "header", wantHeader: "SECRET_KEY"},
		{in: "query", wantQuery: "X-Key=SECRET_KEY"},
		{in: "cookie", wantCookie: "X-Key=SECRET_KEY"},
	}
	for _, tc := range tests {
		t.Run(tc.in, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{
				Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/p", Method: "get"},
				Operation: map[string]any{"parameters": []any{
					map[string]any{"name": "X-Key", "in": tc.in, "schema": map[string]any{"type": "string"}},
				}},
				AuthScheme:                &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: tc.in, Name: "X-Key"},
				AuthCredential:            &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "SECRET_KEY"},
				AllowPrivateNetworkAccess: true,
			})
			got, err := rt.Run(toolContext(t), map[string]any{"x_key": "MODEL_ARG"})
			wantResult(t, got, err, okResult)
			req := srv.only(t)
			if got := req.header.Get("X-Key"); got != tc.wantHeader {
				t.Errorf("header X-Key = %q, want %q", got, tc.wantHeader)
			}
			if req.rawQuery != tc.wantQuery {
				t.Errorf("query = %q, want %q", req.rawQuery, tc.wantQuery)
			}
			if got := req.header.Get("Cookie"); got != tc.wantCookie {
				t.Errorf("Cookie header = %q, want %q", got, tc.wantCookie)
			}
		})
	}
}

// Two cookie parameters with one wire name send one cookie, with the value
// of the later parameter.
func TestRun_SameNamedCookieParametersSendOneCookie(t *testing.T) {
	srv := newAPIServer(t, nil)
	op := map[string]any{"parameters": []any{
		map[string]any{"name": "c", "in": "cookie", "schema": map[string]any{"type": "string"}},
		map[string]any{"name": "d", "in": "cookie", "schema": map[string]any{"type": "string"}},
		map[string]any{"name": "c", "in": "cookie", "schema": map[string]any{"type": "string"}},
	}}
	got, err := opTool(t, srv.URL, "/p", "get", op).Run(toolContext(t), map[string]any{"c": "one", "d": "dd", "c_0": "two"})
	wantResult(t, got, err, okResult)
	if got, want := srv.only(t).header.Get("Cookie"), "c=two; d=dd"; got != want {
		t.Errorf("Cookie header = %q, want %q", got, want)
	}
}

func TestRun_RejectsInvalidCredentialCombinations(t *testing.T) {
	tests := []struct {
		name   string
		scheme toolauth.Scheme
		cred   toolauth.Credential
		secret string
	}{
		{name: "apiKey without key", scheme: toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"}, cred: toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey}},
		{
			name: "basic username with colon", scheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "basic"},
			cred:   toolauth.Credential{AuthType: toolauth.CredentialTypeHTTP, HTTP: &toolauth.HTTPAuth{Scheme: "basic", Credentials: toolauth.HTTPCredentials{Username: "u:x", Password: "pw-secret"}}},
			secret: "pw-secret",
		},
		{
			name: "basic without credentials", scheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "basic"},
			cred: toolauth.Credential{AuthType: toolauth.CredentialTypeHTTP, HTTP: &toolauth.HTTPAuth{Scheme: "basic"}},
		},
		{
			name: "http scheme, apiKey credential", scheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"},
			cred: toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "k-secret"}, secret: "k-secret",
		},
		{
			name: "apiKey in body", scheme: toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "body", Name: "k"},
			cred: toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "k-secret"}, secret: "k-secret",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{
				Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/p", Method: "get"}, Operation: map[string]any{},
				AuthScheme: &tc.scheme, AuthCredential: &tc.cred,
			})
			got, err := rt.Run(toolContext(t), map[string]any{})
			if got != nil {
				t.Errorf("Run() result = %v, want nil", got)
			}
			if !errors.Is(err, openapitoolset.ErrInvalidAuthConfig) {
				t.Fatalf("Run() error = %v, want one wrapping ErrInvalidAuthConfig", err)
			}
			if tc.secret != "" && strings.Contains(err.Error(), tc.secret) {
				t.Errorf("error %q quotes the secret", err)
			}
			srv.wantNoRequests(t)
		})
	}
}

func TestRun_ExchangeFailureIsError(t *testing.T) {
	srv := newAPIServer(t, nil)
	rt := newTool(t, openapitoolset.ToolConfig{
		Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/p", Method: "get"}, Operation: map[string]any{},
		AuthScheme:     &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Key"},
		AuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{AccessToken: "t"}},
	})
	got, err := rt.Run(toolContext(t), map[string]any{})
	if got != nil {
		t.Errorf("Run() result = %v, want nil", got)
	}
	if !errors.Is(err, openapitoolset.ErrInvalidAuthConfig) {
		t.Errorf("Run() error = %v, want one wrapping ErrInvalidAuthConfig", err)
	}
	srv.wantNoRequests(t)
}

func TestRun_ReadsClientAuthResponseUnderCredentialKey(t *testing.T) {
	answer := map[string]any{"authType": "apiKey", "apiKey": "fromclient"}
	tests := []struct {
		name     string
		credKey  string
		stateKey string
		want     map[string]any
		wantKey  string
	}{
		{name: "credential key", credKey: "custom", stateKey: "custom", want: okResult, wantKey: "fromclient"},
		{name: "temp credential key", credKey: "custom", stateKey: "temp:custom", want: okResult, wantKey: "fromclient"},
		{name: "no credential key", stateKey: "custom", want: pendingResult},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{
				Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/p", Method: "get"}, Operation: map[string]any{},
				AuthScheme:    &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"},
				CredentialKey: tc.credKey, AllowPrivateNetworkAccess: true,
			})
			ctx := toolContext(t)
			if err := ctx.State().Set(tc.stateKey, answer); err != nil {
				t.Fatalf("State().Set() error = %v", err)
			}
			got, err := rt.Run(ctx, map[string]any{})
			wantResult(t, got, err, tc.want)
			if tc.wantKey == "" {
				srv.wantNoRequests(t)
				return
			}
			if got := srv.only(t).header.Get("X-API-Key"); got != tc.wantKey {
				t.Errorf("header X-API-Key = %q, want %q", got, tc.wantKey)
			}
			if n := len(ctx.Actions().RequestedAuthConfigs); n != 0 {
				t.Errorf("RequestedAuthConfigs has %d entries, want 0", n)
			}
		})
	}
}

func TestRun_PathParameterSerialization(t *testing.T) {
	idOp := map[string]any{"parameters": []any{map[string]any{"name": "id", "in": "path", "required": true, "schema": map[string]any{"type": "integer"}}}}
	tests := []struct {
		value any
		want  string
	}{
		{float64(12), "/p/12"},
		{float64(1000000), "/p/1000000"},
		{float64(12345678), "/p/12345678"},
		{float64(1.5), "/p/1.5"},
		{int64(7), "/p/7"},
		{true, "/p/true"},
		{"a b/c", "/p/a%20b%2Fc"},
		{"é", "/p/%C3%A9"},
		{"a?b#c", "/p/a%3Fb%23c"},
		{[]any{1.0, nil, "a"}, "/p/1%2Ca"},
		{map[string]any{"a": 1.0, "b": nil}, "/p/a%2C1"},
	}
	for _, tc := range tests {
		t.Run(fmt.Sprintf("%#v", tc.value), func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := opTool(t, srv.URL, "/p/{id}", "get", idOp).Run(toolContext(t), map[string]any{"id": tc.value})
			wantResult(t, got, err, okResult)
			if got := srv.only(t).escapedPath; got != tc.want {
				t.Errorf("path = %q, want %q", got, tc.want)
			}
		})
	}
	t.Run("hyphenated name", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		op := map[string]any{"parameters": []any{map[string]any{"name": "user-id", "in": "path", "required": true}}}
		got, err := opTool(t, srv.URL, "/u/{user-id}", "get", op).Run(toolContext(t), map[string]any{"user_id": "u1"})
		wantResult(t, got, err, okResult)
		if got := srv.only(t).escapedPath; got != "/u/u1" {
			t.Errorf("path = %q, want %q", got, "/u/u1")
		}
	})
}

func TestRun_PathParameterErrors(t *testing.T) {
	idOp := map[string]any{"parameters": []any{map[string]any{"name": "id", "in": "path", "required": true}}}
	dotErr := execErr("x", "Path parameter 'id' must not contain current-directory or parent-directory segments.")
	tests := []struct {
		name string
		args map[string]any
		want map[string]any
	}{
		{"dot dot", map[string]any{"id": ".."}, dotErr},
		{"dot", map[string]any{"id": "."}, dotErr},
		{"inner dot dot", map[string]any{"id": "a/../b"}, dotErr},
		{"backslash dot dot", map[string]any{"id": `a\..\b`}, dotErr},
		{"missing", map[string]any{}, execErr("x", "Missing required path parameter 'id'.")},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := opTool(t, srv.URL, "/p/{id}", "get", idOp).Run(toolContext(t), tc.args)
			wantResult(t, got, err, tc.want)
			srv.wantNoRequests(t)
		})
	}
	t.Run("missing hyphenated name", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		op := map[string]any{"parameters": []any{map[string]any{"name": "user-id", "in": "path", "required": true}}}
		got, err := opTool(t, srv.URL, "/u/{user-id}", "get", op).Run(toolContext(t), map[string]any{})
		wantResult(t, got, err, execErr("x", "Missing required path parameter 'user_id'."))
		srv.wantNoRequests(t)
	})
	for _, v := range []string{"file..txt", ".gitignore", "a.b"} {
		t.Run("sent "+v, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := opTool(t, srv.URL, "/p/{id}", "get", idOp).Run(toolContext(t), map[string]any{"id": v})
			wantResult(t, got, err, okResult)
			if got := srv.only(t).escapedPath; got != "/p/"+v {
				t.Errorf("path = %q, want %q", got, "/p/"+v)
			}
		})
	}
}

func TestRun_NilPathArgumentIsMissing(t *testing.T) {
	srv := newAPIServer(t, nil)
	op := map[string]any{"parameters": []any{map[string]any{"name": "id", "in": "path", "required": true}}}
	got, err := opTool(t, srv.URL, "/a/{id}", "get", op).Run(toolContext(t), map[string]any{"id": nil})
	wantResult(t, got, err, execErr("x", "Missing required path parameter 'id'."))
	srv.wantNoRequests(t)
}

func TestRun_UndeclaredPathPlaceholder(t *testing.T) {
	srv := newAPIServer(t, nil)
	got, err := opTool(t, srv.URL, "/a/{other}", "get", map[string]any{}).Run(toolContext(t), map[string]any{})
	wantResult(t, got, err, execErr("x", "Missing required path parameter 'other'."))
	srv.wantNoRequests(t)
}

func TestRun_QueryHeaderCookieSerialization(t *testing.T) {
	op := map[string]any{"parameters": []any{
		map[string]any{"name": "ids", "in": "query", "schema": map[string]any{"type": "array"}},
		map[string]any{"name": "flag", "in": "query", "schema": map[string]any{"type": "boolean"}},
		map[string]any{"name": "n", "in": "query"},
		map[string]any{"name": "big", "in": "query"},
		map[string]any{"name": "nn", "in": "query"},
		map[string]any{"name": "filter", "in": "query", "schema": map[string]any{"type": "object"}},
		map[string]any{"name": "X-Flag", "in": "header", "schema": map[string]any{"type": "boolean"}},
		map[string]any{"name": "X-L", "in": "header"},
		map[string]any{"name": "X-N", "in": "header"},
		map[string]any{"name": "sid", "in": "cookie"},
	}}
	for _, preserve := range []bool{false, true} {
		t.Run(fmt.Sprintf("preserve=%v", preserve), func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/q", Method: "get"}, Operation: op, PreservePropertyNames: preserve, AllowPrivateNetworkAccess: true})
			args := map[string]any{
				"ids": []any{1.0, 2.0, nil}, "flag": true, "n": 1.5, "big": float64(1000000), "nn": nil, "zzz": "ignored",
				"filter": map[string]any{"b": 1.0, "a": "x y"},
				"x_flag": true, "x_l": []any{1.0, nil, "a"}, "x_n": nil, "sid": 7.0,
			}
			if preserve {
				args = map[string]any{
					"ids": []any{1.0, 2.0, nil}, "flag": true, "n": 1.5, "big": float64(1000000), "nn": nil, "zzz": "ignored",
					"filter": map[string]any{"b": 1.0, "a": "x y"},
					"X-Flag": true, "X-L": []any{1.0, nil, "a"}, "X-N": nil, "sid": 7.0,
				}
			}
			got, err := rt.Run(toolContext(t), args)
			wantResult(t, got, err, okResult)
			req := srv.only(t)
			query, err := url.ParseQuery(req.rawQuery)
			if err != nil {
				t.Fatalf("ParseQuery(%q) error = %v", req.rawQuery, err)
			}
			wantQuery := url.Values{"ids": {"1", "2"}, "flag": {"true"}, "n": {"1.5"}, "big": {"1000000"}, "a": {"x y"}, "b": {"1"}}
			if diff := cmp.Diff(wantQuery, query); diff != "" {
				t.Errorf("query mismatch (-want +got):\n%s", diff)
			}
			if got := req.header.Get("X-Flag"); got != "true" {
				t.Errorf("header X-Flag = %q, want %q", got, "true")
			}
			if got := req.header.Get("X-L"); got != "1,a" {
				t.Errorf("header X-L = %q, want %q", got, "1,a")
			}
			if got := req.header.Values("X-N"); len(got) != 0 {
				t.Errorf("header X-N = %q, want absent", got)
			}
			if diff := cmp.Diff(map[string]string{"sid": "7"}, req.cookies); diff != "" {
				t.Errorf("cookies mismatch (-want +got):\n%s", diff)
			}
			if got := req.header.Get("User-Agent"); got != userAgent("x") {
				t.Errorf("User-Agent = %q, want %q", got, userAgent("x"))
			}
		})
	}
}

// A map query value that JSON cannot write fails the call before it is sent.
func TestRun_QueryValueWithoutJSONFormIsError(t *testing.T) {
	srv := newAPIServer(t, nil)
	op := map[string]any{"parameters": []any{map[string]any{"name": "filter", "in": "query", "schema": map[string]any{"type": "object"}}}}
	got, err := opTool(t, srv.URL, "/q", "get", op).Run(toolContext(t), map[string]any{"filter": map[string]any{"x": map[string]any{"bad": math.NaN()}}})
	if want := `openapitoolset: query parameter "filter": encode JSON`; got != nil || err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("Run() = (%v, %v), want (nil, error containing %q)", got, err, want)
	}
	srv.wantNoRequests(t)
}

func TestRun_EmbeddedQueryAndFragment(t *testing.T) {
	op := map[string]any{"parameters": []any{
		map[string]any{"name": "z", "in": "query"},
		map[string]any{"name": "limit", "in": "query"},
	}}
	tests := []struct {
		name      string
		path      string
		args      map[string]any
		wantQuery string
	}{
		{"template values merged", "/s?q=&limit=10#tag=1&limit=3", map[string]any{"z": "q"}, "z=q&limit=10&tag=1"},
		{"explicit argument wins", "/s?q=&limit=10#tag=1&limit=3", map[string]any{"z": "q", "limit": 5.0}, "z=q&limit=5&tag=1"},
		{"repeated template key", "/s?a=1&a=2", map[string]any{}, "a=1&a=2"},
		{"invalid escapes kept as written", "/s?a=100%&b%zz=2", map[string]any{}, "a=100%25&b%25zz=2"},
		{"valid escape decoded beside invalid one", "/s?a=50%25%", map[string]any{}, "a=50%25%25"},
		{"valid escape at end of part", "/s?a=50%25", map[string]any{}, "a=50%25"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var seen *url.URL
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				seen = r.URL
				return stubResponse(`{"ok":true}`), nil
			})}
			rt := newTool(t, openapitoolset.ToolConfig{Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: "https://api.example", Path: tc.path, Method: "get"}, Operation: op, HTTPClient: client, AllowPrivateNetworkAccess: true})
			got, err := rt.Run(toolContext(t), tc.args)
			wantResult(t, got, err, okResult)
			if seen == nil {
				t.Fatal("no request sent")
			}
			if seen.RawQuery != tc.wantQuery {
				t.Errorf("query = %q, want %q", seen.RawQuery, tc.wantQuery)
			}
			if seen.Path != "/s" || seen.Fragment != "" || seen.RawFragment != "" {
				t.Errorf("URL = %q, want path /s and no fragment", seen)
			}
		})
	}
}

func TestRun_FillsRequiredDefaults(t *testing.T) {
	op := map[string]any{"parameters": []any{
		map[string]any{"name": "a", "in": "query", "required": true, "schema": map[string]any{"type": "integer", "default": 0}},
		map[string]any{"name": "b", "in": "query", "required": true, "schema": map[string]any{"type": "boolean", "default": false}},
		map[string]any{"name": "c", "in": "query", "schema": map[string]any{"type": "integer", "default": 5}},
		map[string]any{"name": "d", "in": "query", "required": true, "schema": map[string]any{"type": "string", "default": nil}},
		map[string]any{"name": "e", "in": "query", "required": true, "schema": map[string]any{"type": "string"}},
	}}
	tests := []struct {
		name      string
		args      map[string]any
		wantQuery url.Values
		wantArgs  map[string]any
	}{
		{"no arguments", map[string]any{}, url.Values{"a": {"0"}, "b": {"false"}}, map[string]any{}},
		{"explicit a", map[string]any{"a": 9.0}, url.Values{"a": {"9"}, "b": {"false"}}, map[string]any{"a": 9.0}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := opTool(t, srv.URL, "/d", "get", op).Run(toolContext(t), tc.args)
			wantResult(t, got, err, okResult)
			query, _ := url.ParseQuery(srv.only(t).rawQuery)
			if diff := cmp.Diff(tc.wantQuery, query); diff != "" {
				t.Errorf("query mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantArgs, tc.args); diff != "" {
				t.Errorf("caller args changed (-want +got):\n%s", diff)
			}
		})
	}
}

// An object or array default is sent as the value it holds, like the same
// value passed by the model.
func TestRun_FillsObjectAndArrayDefaults(t *testing.T) {
	srv := newAPIServer(t, nil)
	op := map[string]any{
		"parameters": []any{
			map[string]any{"name": "filter", "in": "query", "required": true, "schema": map[string]any{"type": "object", "default": map[string]any{"a": 1}}},
			map[string]any{"name": "ids", "in": "query", "required": true, "schema": map[string]any{"type": "array", "default": []any{1, map[string]any{"b": 2}}}},
		},
		"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{"schema": map[string]any{
			"type": "object", "required": []any{"meta"},
			"properties": map[string]any{"meta": map[string]any{"type": "object", "default": map[string]any{"k": "v"}}},
		}}}},
	}
	got, err := opTool(t, srv.URL, "/d", "post", op).Run(toolContext(t), map[string]any{})
	wantResult(t, got, err, okResult)
	req := srv.only(t)
	if want := "a=1&ids=1&ids=%7B%22b%22%3A2%7D"; req.rawQuery != want {
		t.Errorf("query = %q, want %q", req.rawQuery, want)
	}
	if want := `{"meta":{"k":"v"}}`; req.body != want {
		t.Errorf("body = %s, want %s", req.body, want)
	}
}

const (
	objectAN       = `{"schema":{"type":"object","properties":{"a":{"type":"string"},"n":{"type":"number"}}}}`
	objectA        = `{"schema":{"type":"object","properties":{"a":{"type":"string"}}}}`
	objectS        = `{"schema":{"type":"object","properties":{"s":{"type":"string"}}}}`
	objectTags     = `{"schema":{"type":"object","properties":{"tags":{"type":"array"}}}}`
	objectABTagOpt = `{"schema":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"boolean"},"tags":{"type":"array"},"opt":{"type":"string"}}}}`
	objectAB       = `{"schema":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}}}}`
	stringBody     = `{"schema":{"type":"string"}}`
	numberBody     = `{"schema":{"type":"number"}}`
	typelessBody   = `{"schema":{}}`
)

func TestRun_BodyEncodings(t *testing.T) {
	tests := []struct {
		name      string
		mediaType string
		media     string
		args      map[string]any
		wantCT    string
		wantBody  string
		wantErr   string
	}{
		{name: "json object", mediaType: "application/json", media: objectAN, args: map[string]any{"a": "x", "n": 1.0}, wantCT: "application/json", wantBody: `{"a":"x","n":1}`},
		{name: "+json object", mediaType: "application/vnd.api+json", media: objectAN, args: map[string]any{"a": "x", "n": 1.0}, wantCT: "application/vnd.api+json", wantBody: `{"a":"x","n":1}`},
		{name: "json ignores unknown argument", mediaType: "application/json", media: objectA, args: map[string]any{"a": "x", "zzz": 1.0}, wantCT: "application/json", wantBody: `{"a":"x"}`},
		{name: "form", mediaType: "application/x-www-form-urlencoded", media: objectA, args: map[string]any{"a": "x y"}, wantCT: "application/x-www-form-urlencoded", wantBody: "a=x+y"},
		{
			name: "form field order and null", mediaType: "application/x-www-form-urlencoded", media: objectABTagOpt,
			args:   map[string]any{"a": 1.0, "b": true, "tags": []any{1.0, 2.0}, "opt": nil},
			wantCT: "application/x-www-form-urlencoded", wantBody: "a=1&b=true&tags=1&tags=2&opt=",
		},
		{name: "form escaping", mediaType: "application/x-www-form-urlencoded", media: objectS, args: map[string]any{"s": "x y&z"}, wantCT: "application/x-www-form-urlencoded", wantBody: "s=x+y%26z"},
		{name: "form empty list", mediaType: "application/x-www-form-urlencoded", media: objectTags, args: map[string]any{"tags": []any{}}, wantCT: "application/x-www-form-urlencoded", wantBody: ""},
		{name: "form string body", mediaType: "application/x-www-form-urlencoded", media: stringBody, args: map[string]any{"body": "k=v"}, wantCT: "application/x-www-form-urlencoded", wantBody: "k=v"},
		{name: "form number body", mediaType: "application/x-www-form-urlencoded", media: numberBody, args: map[string]any{"body": 3.0}, wantErr: "request body: number is not valid for application/x-www-form-urlencoded"},
		{name: "form map body under typeless schema", mediaType: "application/x-www-form-urlencoded", media: typelessBody, args: map[string]any{"body": map[string]any{"b": 2.0, "a": 1.0}}, wantCT: "application/x-www-form-urlencoded", wantBody: "a=1&b=2"},
		{name: "octet-stream map body under typeless schema", mediaType: "application/octet-stream", media: typelessBody, args: map[string]any{"body": map[string]any{"b": 2.0, "a": 1.0}}, wantCT: "application/octet-stream", wantBody: "a=1&b=2"},
		{name: "text map body under typeless schema", mediaType: "text/plain", media: typelessBody, args: map[string]any{"body": map[string]any{"b": "y", "a": "x"}}, wantCT: "text/plain", wantBody: "a=x&b=y"},
		{name: "text string", mediaType: "text/plain", media: stringBody, args: map[string]any{"body": "hello"}, wantCT: "text/plain", wantBody: "hello"},
		{name: "octet-stream string", mediaType: "application/octet-stream", media: stringBody, args: map[string]any{"body": "raw"}, wantCT: "application/octet-stream", wantBody: "raw"},
		{name: "octet-stream object", mediaType: "application/octet-stream", media: objectAB, args: map[string]any{"a": 1.0, "b": 2.0}, wantCT: "application/octet-stream", wantBody: "a=1&b=2"},
		{name: "text without argument", mediaType: "text/plain", media: stringBody, args: map[string]any{}, wantCT: "text/plain", wantBody: ""},
		{name: "multipart number field", mediaType: "multipart/form-data", media: objectAB, args: map[string]any{"a": 1.0}, wantErr: "request body: number is not valid for multipart/form-data"},
		{name: "multipart null field", mediaType: "multipart/form-data", media: objectA, args: map[string]any{"a": nil}, wantErr: "request body: null is not valid for multipart/form-data"},
		{name: "multipart string body", mediaType: "multipart/form-data", media: stringBody, args: map[string]any{"body": "x"}, wantErr: "request body: string is not valid for multipart/form-data"},
		{name: "unknown media type", mediaType: "application/xml", media: stringBody, args: map[string]any{"body": "<a/>"}, wantCT: "application/xml", wantBody: ""},
		{name: "media type matched case-sensitively", mediaType: "Application/JSON", media: typelessBody, args: map[string]any{"body": map[string]any{"a": 1.0}}, wantCT: "Application/JSON", wantBody: ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := bodyTool(t, srv.URL, tc.mediaType, tc.media).Run(toolContext(t), tc.args)
			if tc.wantErr != "" {
				if got != nil || err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Errorf("Run() = (%v, %v), want (nil, error containing %q)", got, err, tc.wantErr)
				}
				srv.wantNoRequests(t)
				return
			}
			wantResult(t, got, err, okResult)
			req := srv.only(t)
			if req.method != "POST" {
				t.Errorf("method = %q, want POST", req.method)
			}
			if got := req.header.Get("Content-Type"); got != tc.wantCT {
				t.Errorf("Content-Type = %q, want %q", got, tc.wantCT)
			}
			if req.body != tc.wantBody {
				t.Errorf("body = %q, want %q", req.body, tc.wantBody)
			}
		})
	}
	t.Run("multipart file part", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		got, err := bodyTool(t, srv.URL, "multipart/form-data", objectA).Run(toolContext(t), map[string]any{"a": "x"})
		wantResult(t, got, err, okResult)
		req := srv.only(t)
		mediaType, params, err := mime.ParseMediaType(req.header.Get("Content-Type"))
		if err != nil || mediaType != "multipart/form-data" || params["boundary"] == "" {
			t.Fatalf("Content-Type = %q, want multipart/form-data with a boundary", req.header.Get("Content-Type"))
		}
		mr := multipart.NewReader(strings.NewReader(req.body), params["boundary"])
		part, err := mr.NextPart()
		if err != nil {
			t.Fatalf("NextPart() error = %v", err)
		}
		if got, want := part.Header.Get("Content-Disposition"), `form-data; name="a"; filename="upload"`; got != want {
			t.Errorf("part Content-Disposition = %q, want %q", got, want)
		}
		if got := part.Header.Get("Content-Type"); got != "application/octet-stream" {
			t.Errorf("part Content-Type = %q, want application/octet-stream", got)
		}
		if b, _ := io.ReadAll(part); string(b) != "x" {
			t.Errorf("part body = %q, want %q", b, "x")
		}
		if _, err := mr.NextPart(); err != io.EOF {
			t.Errorf("second NextPart() error = %v, want io.EOF", err)
		}
	})
}

func TestRun_ObjectBodyEdgeCases(t *testing.T) {
	tests := []struct {
		name      string
		mediaType string
		media     string
		args      map[string]any
		wantCT    string
		wantBody  string
	}{
		{name: "no arguments", mediaType: "application/json", media: objectAB, args: map[string]any{}, wantCT: "application/json", wantBody: `{}`},
		{name: "one of two", mediaType: "application/json", media: objectAN, args: map[string]any{"a": "x"}, wantCT: "application/json", wantBody: `{"a":"x"}`},
		{name: "null field", mediaType: "application/json", media: objectA, args: map[string]any{"a": nil}, wantCT: "application/json", wantBody: `{"a":null}`},
		{name: "scalar body without argument", mediaType: "application/json", media: stringBody, args: map[string]any{}, wantCT: "application/json", wantBody: ""},
		{name: "no schema", mediaType: "application/json", media: `{}`, args: map[string]any{"body": map[string]any{"a": 1.0}}, wantCT: "application/json", wantBody: `{"a":1}`},
		{name: "empty multipart", mediaType: "multipart/form-data", media: objectA, args: map[string]any{}, wantCT: "", wantBody: ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := bodyTool(t, srv.URL, tc.mediaType, tc.media).Run(toolContext(t), tc.args)
			wantResult(t, got, err, okResult)
			req := srv.only(t)
			if got := req.header.Get("Content-Type"); got != tc.wantCT {
				t.Errorf("Content-Type = %q, want %q", got, tc.wantCT)
			}
			if req.body != tc.wantBody {
				t.Errorf("body = %q, want %q", req.body, tc.wantBody)
			}
		})
	}
	t.Run("array body after deduplication", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		spec := fmt.Sprintf(`{"servers":[{"url":%q}],"paths":{"/b":{"post":{"operationId":"x",
			"parameters":[{"name":"array","in":"query"}],
			"requestBody":{"content":{"application/json":{"schema":{"type":"array","items":{"type":"number"}}}}}}}}}`, srv.URL)
		rt := mustTool(t, newToolset(t, openapitoolset.Config{SpecText: spec, AllowPrivateNetworkAccess: true}), "x")
		got, err := rt.Run(toolContext(t), map[string]any{"array": "q", "array_0": []any{1.0, 2.0}})
		wantResult(t, got, err, okResult)
		req := srv.only(t)
		if req.rawQuery != "array=q" {
			t.Errorf("query = %q, want %q", req.rawQuery, "array=q")
		}
		if req.body != "[1,2]" {
			t.Errorf("body = %q, want %q", req.body, "[1,2]")
		}
	})
}

func TestRun_HeaderPrecedence(t *testing.T) {
	op := map[string]any{
		"parameters":  []any{map[string]any{"name": "X-Extra", "in": "header"}},
		"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{"schema": map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string"}}}}}},
	}
	defaults := map[string]string{"X-Default": "d", "User-Agent": "ignored", "Content-Type": "ignored"}
	build := func(t *testing.T, base string, provider openapitoolset.HeaderProvider, cred *toolauth.Credential) *openapitoolset.RESTAPITool {
		return newTool(t, openapitoolset.ToolConfig{
			Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: base, Path: "/h", Method: "post"}, Operation: op,
			DefaultHeaders: defaults, HeaderProvider: provider, AuthCredential: cred, AllowPrivateNetworkAccess: true,
		})
	}

	t.Run("provider over defaults over generated", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		provider := func(agent.ReadonlyContext) (map[string]string, error) {
			return map[string]string{"X-From": "p", "X-Default": "provider"}, nil
		}
		got, err := build(t, srv.URL, provider, nil).Run(toolContext(t), map[string]any{"a": "v"})
		wantResult(t, got, err, okResult)
		h := srv.only(t).header
		want := map[string]string{"X-Default": "provider", "X-From": "p", "User-Agent": userAgent("x"), "Content-Type": "application/json"}
		for k, v := range want {
			if got := h.Get(k); got != v {
				t.Errorf("header %s = %q, want %q", k, got, v)
			}
		}
	})
	t.Run("defaults without provider", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		got, err := build(t, srv.URL, nil, nil).Run(toolContext(t), map[string]any{})
		wantResult(t, got, err, okResult)
		if got := srv.only(t).header.Get("X-Default"); got != "d" {
			t.Errorf("header X-Default = %q, want %q", got, "d")
		}
	})
	t.Run("nil context skips provider", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		calls := 0
		provider := func(agent.ReadonlyContext) (map[string]string, error) {
			calls++
			return map[string]string{"X-Default": "provider"}, nil
		}
		got, err := build(t, srv.URL, provider, nil).Run(nil, map[string]any{})
		wantResult(t, got, err, okResult)
		if calls != 0 {
			t.Errorf("provider called %d times, want 0", calls)
		}
		if got := srv.only(t).header.Get("X-Default"); got != "d" {
			t.Errorf("header X-Default = %q, want %q", got, "d")
		}
	})
	t.Run("provider error", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		providerErr := errors.New("no headers today")
		provider := func(agent.ReadonlyContext) (map[string]string, error) { return nil, providerErr }
		got, err := build(t, srv.URL, provider, nil).Run(toolContext(t), map[string]any{})
		if got != nil || !errors.Is(err, providerErr) {
			t.Errorf("Run() = (%v, %v), want (nil, error wrapping %v)", got, err, providerErr)
		}
		srv.wantNoRequests(t)
	})
	t.Run("provider returns empty map", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		provider := func(agent.ReadonlyContext) (map[string]string, error) { return map[string]string{}, nil }
		got, err := build(t, srv.URL, provider, nil).Run(toolContext(t), map[string]any{})
		wantResult(t, got, err, okResult)
		if got := srv.only(t).header.Get("X-Default"); got != "d" {
			t.Errorf("header X-Default = %q, want %q", got, "d")
		}
	})
	t.Run("explicit header over additional headers", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		cred := &toolauth.Credential{AuthType: toolauth.CredentialTypeHTTP, HTTP: &toolauth.HTTPAuth{Scheme: "bearer", AdditionalHeaders: map[string]string{"X-Extra": "e"}}}
		got, err := build(t, srv.URL, nil, cred).Run(toolContext(t), map[string]any{"x_extra": "explicit"})
		wantResult(t, got, err, okResult)
		if got := srv.only(t).header.Values("X-Extra"); !cmp.Equal(got, []string{"explicit"}) {
			t.Errorf("header X-Extra = %q, want [explicit]", got)
		}
	})
}

func TestRun_ResponseClassification(t *testing.T) {
	tests := []struct {
		name    string
		status  int
		body    string
		wantRun map[string]any
		wantRaw any
	}{
		{name: "object", status: 200, body: `{"ok":true}`, wantRun: map[string]any{"ok": true}, wantRaw: map[string]any{"ok": true}},
		{name: "array", status: 200, body: `[1,2]`, wantRun: map[string]any{"result": []any{1.0, 2.0}}, wantRaw: []any{1.0, 2.0}},
		{name: "string", status: 200, body: `"s"`, wantRun: map[string]any{"result": "s"}, wantRaw: "s"},
		{name: "number", status: 200, body: `12`, wantRun: map[string]any{"result": 12.0}, wantRaw: 12.0},
		{name: "null", status: 200, body: `null`, wantRun: map[string]any{"result": nil}, wantRaw: nil},
		{name: "no content", status: 204, body: ``, wantRun: map[string]any{"text": ""}, wantRaw: map[string]any{"text": ""}},
		{name: "not json", status: 200, body: `not json`, wantRun: map[string]any{"text": "not json"}, wantRaw: map[string]any{"text": "not json"}},
		{name: "not found", status: 404, body: `{"e":1}`, wantRun: execErr("x", `Status Code: 404, {"e":1}`), wantRaw: execErr("x", `Status Code: 404, {"e":1}`)},
		{name: "server error, empty body", status: 500, body: ``, wantRun: execErr("x", "Status Code: 500, "), wantRaw: execErr("x", "Status Code: 500, ")},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.body)
			})
			rt := opTool(t, srv.URL, "/r", "get", map[string]any{})
			got, err := rt.Run(toolContext(t), map[string]any{})
			wantResult(t, got, err, tc.wantRun)
			raw, err := rt.RunRaw(toolContext(t), map[string]any{})
			if err != nil {
				t.Fatalf("RunRaw() error = %v", err)
			}
			if diff := cmp.Diff(tc.wantRaw, raw); diff != "" {
				t.Errorf("RunRaw() result mismatch (-want +got):\n%s", diff)
			}
		})
	}
	t.Run("redirect not followed", func(t *testing.T) {
		srv := newAPIServer(t, func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/target" {
				return
			}
			w.Header().Set("Location", "/target")
			w.WriteHeader(http.StatusFound)
			_, _ = io.WriteString(w, "moved")
		})
		got, err := opTool(t, srv.URL, "/r", "get", map[string]any{}).Run(toolContext(t), map[string]any{})
		wantResult(t, got, err, execErr("x", "Status Code: 302, moved"))
		if req := srv.only(t); req.escapedPath != "/r" {
			t.Errorf("server saw %q, want only /r", req.escapedPath)
		}
	})
}

func TestRun_TimeoutReturnsErrorMap(t *testing.T) {
	// waitForClient blocks until the client gives up on the request.
	waitForClient := func(r *http.Request) { <-r.Context().Done() }
	headersThenStall := func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		w.(http.Flusher).Flush()
		waitForClient(r)
	}
	stallBeforeHeaders := func(_ http.ResponseWriter, r *http.Request) { waitForClient(r) }

	silent, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("Listen() error = %v", err)
	}
	var conns sync.WaitGroup
	conns.Go(func() {
		var held []net.Conn
		for {
			c, err := silent.Accept()
			if err != nil {
				for _, c := range held {
					_ = c.Close()
				}
				return
			}
			held = append(held, c)
		}
	})
	t.Cleanup(func() {
		_ = silent.Close()
		conns.Wait()
	})

	tests := []struct {
		name    string
		handler http.HandlerFunc
		base    string
		client  *http.Client
		class   string
	}{
		{name: "client timeout after headers", handler: headersThenStall, client: &http.Client{Timeout: 100 * time.Millisecond}, class: "ReadTimeout"},
		{name: "client timeout before headers", handler: stallBeforeHeaders, client: &http.Client{Timeout: 100 * time.Millisecond}, class: "ReadTimeout"},
		{name: "response header timeout", handler: stallBeforeHeaders, client: &http.Client{Transport: &http.Transport{ResponseHeaderTimeout: 50 * time.Millisecond}}, class: "ReadTimeout"},
		{name: "TLS handshake timeout", base: "https://" + silent.Addr().String(), client: &http.Client{Transport: &http.Transport{TLSHandshakeTimeout: 50 * time.Millisecond}}, class: "ConnectTimeout"},
		{
			name: "dial timeout", base: "http://127.0.0.1:1",
			client: &http.Client{Transport: &http.Transport{DialContext: func(context.Context, string, string) (net.Conn, error) {
				return nil, &net.OpError{Op: "dial", Net: "tcp", Err: os.ErrDeadlineExceeded}
			}}},
			class: "ConnectTimeout",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			base := tc.base
			if tc.handler != nil {
				base = newAPIServer(t, tc.handler).URL
			}
			rt := newTool(t, openapitoolset.ToolConfig{Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: base, Path: "/t", Method: "get"}, Operation: map[string]any{}, HTTPClient: tc.client, AllowPrivateNetworkAccess: true})
			// The caller's deadline bounds the call if the client's own timeout never fires.
			ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
			defer cancel()
			got, err := rt.Run(toolContextWith(t, ctx), map[string]any{})
			wantResult(t, got, err, execErr("x", "Request timed out ("+tc.class+")."))
		})
	}
}

// closedAddr returns a loopback address nothing listens on.
func closedAddr(t *testing.T) string {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("Listen() error = %v", err)
	}
	addr := l.Addr().String()
	_ = l.Close()
	return addr
}

func TestRun_TransportFailureIsErrorWithoutSecrets(t *testing.T) {
	addr := closedAddr(t)
	t.Run("api key in query", func(t *testing.T) {
		rt := newTool(t, openapitoolset.ToolConfig{
			Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: "http://" + addr, Path: "/p", Method: "get"}, Operation: map[string]any{},
			AuthScheme:                &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "query", Name: "key"},
			AuthCredential:            &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "sk-live-123"},
			AllowPrivateNetworkAccess: true,
		})
		got, err := rt.Run(toolContext(t), map[string]any{})
		if got != nil || err == nil {
			t.Fatalf("Run() = (%v, %v), want (nil, error)", got, err)
		}
		for _, secret := range []string{"sk-live-123", "key=", "?"} {
			if strings.Contains(err.Error(), secret) {
				t.Errorf("error %q contains %q", err, secret)
			}
		}
	})
	t.Run("user info", func(t *testing.T) {
		rt := opTool(t, "http://user:pw-secret@"+addr, "/p", "get", map[string]any{})
		got, err := rt.Run(toolContext(t), map[string]any{})
		if got != nil || err == nil {
			t.Fatalf("Run() = (%v, %v), want (nil, error)", got, err)
		}
		for _, secret := range []string{"pw-secret", "user"} {
			if strings.Contains(err.Error(), secret) {
				t.Errorf("error %q contains %q", err, secret)
			}
		}
	})
}

func TestRun_CancelledContext(t *testing.T) {
	t.Run("cancelled during the call", func(t *testing.T) {
		started := make(chan struct{})
		srv := newAPIServer(t, func(_ http.ResponseWriter, r *http.Request) {
			close(started)
			<-r.Context().Done()
		})
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		go func() {
			<-started
			cancel()
		}()
		got, err := opTool(t, srv.URL, "/c", "get", map[string]any{}).Run(toolContextWith(t, ctx), map[string]any{})
		if got != nil || !errors.Is(err, context.Canceled) {
			t.Errorf("Run() = (%v, %v), want (nil, context.Canceled)", got, err)
		}
	})
	t.Run("deadline already passed", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		ctx, cancel := context.WithDeadline(t.Context(), time.Now().Add(-time.Second))
		defer cancel()
		got, err := opTool(t, srv.URL, "/c", "get", map[string]any{}).Run(toolContextWith(t, ctx), map[string]any{})
		if got != nil || !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("Run() = (%v, %v), want (nil, context.DeadlineExceeded)", got, err)
		}
	})
}

func TestRun_UsesConfiguredHTTPClient(t *testing.T) {
	type seen struct{ method, url string }
	stub := func(got *[]seen) *http.Client {
		return &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			*got = append(*got, seen{r.Method, r.URL.String()})
			return stubResponse(`{"via":"stub"}`), nil
		})}
	}
	op := map[string]any{"parameters": []any{map[string]any{"name": "id", "in": "path", "required": true}}}
	t.Run("Config", func(t *testing.T) {
		var got []seen
		spec := map[string]any{
			"servers": []any{map[string]any{"url": "https://api.example"}},
			"paths":   map[string]any{"/p/{id}": map[string]any{"get": map[string]any{"operationId": "getP", "parameters": op["parameters"]}}},
		}
		rt := mustTool(t, newToolset(t, openapitoolset.Config{Spec: spec, HTTPClient: stub(&got), AllowPrivateNetworkAccess: true}), "get_p")
		res, err := rt.Run(toolContext(t), map[string]any{"id": "1"})
		wantResult(t, res, err, map[string]any{"via": "stub"})
		if diff := cmp.Diff([]seen{{"GET", "https://api.example/p/1"}}, got, cmp.AllowUnexported(seen{})); diff != "" {
			t.Errorf("stub requests mismatch (-want +got):\n%s", diff)
		}
	})
	t.Run("ToolConfig", func(t *testing.T) {
		var got []seen
		rt := newTool(t, openapitoolset.ToolConfig{Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: "https://api.example", Path: "/p/{id}", Method: "get"}, Operation: op, HTTPClient: stub(&got), AllowPrivateNetworkAccess: true})
		res, err := rt.Run(toolContext(t), map[string]any{"id": "1"})
		wantResult(t, res, err, map[string]any{"via": "stub"})
		if diff := cmp.Diff([]seen{{"GET", "https://api.example/p/1"}}, got, cmp.AllowUnexported(seen{})); diff != "" {
			t.Errorf("stub requests mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestRun_RejectsNonMapArgs(t *testing.T) {
	srv := newAPIServer(t, nil)
	rt := opTool(t, srv.URL, "/n", "get", map[string]any{})
	for _, args := range []any{"text", []any{}} {
		if got, err := rt.Run(toolContext(t), args); got != nil || err == nil {
			t.Errorf("Run(%#v) = (%v, %v), want (nil, error)", args, got, err)
		}
	}
	srv.wantNoRequests(t)
	got, err := rt.Run(toolContext(t), nil)
	wantResult(t, got, err, okResult)
}

func TestRun_ConcurrentCalls(t *testing.T) {
	srv := newAPIServer(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = fmt.Fprintf(w, `{"path":%q}`, r.URL.EscapedPath())
	})
	op := map[string]any{"parameters": []any{map[string]any{"name": "id", "in": "path", "required": true}}}
	rt := opTool(t, srv.URL, "/p/{id}", "get", op)
	const n = 32
	results := make([]map[string]any, n)
	errs := make([]error, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Go(func() {
			results[i], errs[i] = rt.Run(toolContext(t), map[string]any{"id": fmt.Sprint(i)})
		})
	}
	wg.Wait()
	for i := range n {
		want := map[string]any{"path": fmt.Sprintf("/p/%d", i)}
		if errs[i] != nil || !cmp.Equal(want, results[i]) {
			t.Errorf("call %d = (%v, %v), want (%v, nil)", i, results[i], errs[i], want)
		}
	}
}

func TestToolset_PrefixedToolNamesItselfAtRun(t *testing.T) {
	srv := newAPIServer(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		_, _ = io.WriteString(w, "nope")
	})
	spec := map[string]any{
		"servers": []any{map[string]any{"url": srv.URL}},
		"paths":   map[string]any{"/item": map[string]any{"get": map[string]any{"operationId": "getItem"}}},
	}
	ts := newToolset(t, openapitoolset.Config{Spec: spec, ToolNamePrefix: "my_api", AllowPrivateNetworkAccess: true})
	tools, err := ts.Tools(nil)
	if err != nil || len(tools) != 1 {
		t.Fatalf("Tools() = (%v, %v), want one tool", tools, err)
	}
	rt, ok := tools[0].(*openapitoolset.RESTAPITool)
	if !ok || rt.Name() != "my_api_get_item" {
		t.Fatalf("Tools()[0] = %T named %q, want *RESTAPITool named my_api_get_item", tools[0], tools[0].Name())
	}
	got, err := rt.Run(toolContext(t), map[string]any{})
	wantResult(t, got, err, execErr("my_api_get_item", "Status Code: 404, nope"))
	if got := srv.only(t).header.Get("User-Agent"); got != userAgent("my_api_get_item") {
		t.Errorf("User-Agent = %q, want %q", got, userAgent("my_api_get_item"))
	}
}

func TestRun_TypedCollectionDefault(t *testing.T) {
	srv := newAPIServer(t, nil)
	typed := map[string]any{
		"servers": []map[string]any{{"url": srv.URL}},
		"paths": map[string]any{"/items": map[string]any{"post": map[string]any{
			"operationId": "createItem",
			"parameters": []map[string]any{
				{"name": "limit", "in": "query", "required": true, "schema": map[string]any{"type": "integer", "default": 5}},
			},
			"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{
				"schema": map[string]any{
					"type":       "object",
					"required":   []string{"id"},
					"properties": map[string]any{"id": map[string]any{"type": "string"}},
				},
			}}},
		}}},
	}
	rt := mustTool(t, newToolset(t, openapitoolset.Config{Spec: typed, AllowPrivateNetworkAccess: true}), "create_item")
	got, err := rt.Run(toolContext(t), map[string]any{"id": "i1"})
	wantResult(t, got, err, okResult)
	req := srv.only(t)
	if req.rawQuery != "limit=5" {
		t.Errorf("query = %q, want %q", req.rawQuery, "limit=5")
	}
	if req.body != `{"id":"i1"}` {
		t.Errorf("body = %q, want %q", req.body, `{"id":"i1"}`)
	}
}

func TestRun_KeywordRenamedQueryParam(t *testing.T) {
	srv := newAPIServer(t, nil)
	op := map[string]any{"parameters": []any{map[string]any{"name": "if", "in": "query"}}}
	got, err := opTool(t, srv.URL, "/k", "get", op).Run(toolContext(t), map[string]any{"param_if": "x"})
	wantResult(t, got, err, okResult)
	if got := srv.only(t).rawQuery; got != "if=x" {
		t.Errorf("query = %q, want %q", got, "if=x")
	}
}

func TestRun_DirectToolDefaultHeadersAndMethod(t *testing.T) {
	srv := newAPIServer(t, nil)
	headers := map[string]string{"X-D": "1"}
	rt := newTool(t, openapitoolset.ToolConfig{
		Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/d", Method: "POST"}, Operation: map[string]any{},
		DefaultHeaders: headers, AllowPrivateNetworkAccess: true,
	})
	headers["X-D"] = "changed"
	got, err := rt.Run(toolContext(t), map[string]any{})
	wantResult(t, got, err, okResult)
	req := srv.only(t)
	if req.method != "POST" {
		t.Errorf("method = %q, want POST", req.method)
	}
	if got := req.header.Get("X-D"); got != "1" {
		t.Errorf("header X-D = %q, want %q", got, "1")
	}
}

// replyServer starts a server that answers every request with status, the
// Content-Type ctype (none at all when ctype is "") and body.
func replyServer(t *testing.T, status int, ctype, body string) *apiServer {
	t.Helper()
	return newAPIServer(t, func(w http.ResponseWriter, _ *http.Request) {
		if ctype == "" {
			// A nil entry keeps net/http from sniffing a Content-Type.
			w.Header()["Content-Type"] = nil
		} else {
			w.Header().Set("Content-Type", ctype)
		}
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	})
}

// The error map of a non-2xx response holds the body decoded with the charset
// its Content-Type declares, and UTF-8 when there is none or it is unknown.
func TestRun_ErrorBodyDecodedWithDeclaredCharset(t *testing.T) {
	tests := []struct {
		name  string
		ctype string // "" sends no Content-Type
		body  string
		text  string
	}{
		{name: "latin-1 keeps C1 controls", ctype: "text/plain; charset=iso-8859-1", body: "\x80\xe9", text: "\u0080é"},
		{name: "windows-1252", ctype: "text/plain; charset=windows-1252", body: "\x80", text: "€"},
		{name: "cp1252 rewrite", ctype: "text/plain; charset=cp1252", body: "\x80", text: "€"},
		{name: "US-ASCII replaces high bytes", ctype: "text/plain; charset=US-ASCII", body: "caf\xc3\xa9", text: "caf\uFFFD\uFFFD"},
		{name: "ascii alias, upper case", ctype: "text/plain; charset=ASCII", body: "caf\xc3\xa9", text: "caf\uFFFD\uFFFD"},
		{name: "underscore and latin-1 alias", ctype: "text/plain; charset=latin_1", body: "\x80", text: "\u0080"},
		{name: "unknown name falls back to UTF-8", ctype: "text/plain; charset=bogus", body: "caf\xc3\xa9\xff", text: "café\uFFFD"},
		{name: "no Content-Type", ctype: "", body: "caf\xc3\xa9", text: "café"},
		{name: "quoted upper-case value", ctype: `text/plain; charset="ISO-8859-1"`, body: "\xe9", text: "é"},
		{name: "one replacement per maximal invalid subpart", ctype: "text/plain; charset=utf-8", body: "\xe2\x82\xff", text: "\uFFFD\uFFFD"},
		{name: "registered without decoder", ctype: "text/plain; charset=utf-7", body: "hi", text: "hi"},
		{name: "trailing part without equals", ctype: "text/plain; charset=iso-8859-1; foo", body: "\xe9", text: "é"},
		{name: "no media type", ctype: "charset=iso-8859-1", body: "\xe9", text: "é"},
		{name: "listed without decoder", ctype: "text/plain; charset=iso-2022-kr", body: "Not found", text: "Not found"},
		{name: "WHATWG-only label is unknown", ctype: "text/plain; charset=x-mac-cyrillic", body: "\x80", text: "\uFFFD"},
		{name: "utf-16 without mark is little-endian", ctype: "text/plain; charset=utf-16", body: "h\x00i\x00", text: "hi"},
		{name: "utf-16 little-endian mark", ctype: "text/plain; charset=utf-16", body: "\xff\xfeh\x00i\x00", text: "hi"},
		{name: "utf-16 big-endian mark", ctype: "text/plain; charset=utf-16", body: "\xfe\xff\x00h\x00i", text: "hi"},
		{name: "first charset parameter decides", ctype: "text/plain; charset=iso-8859-1; charset=utf-8", body: "\xe9", text: "é"},
		{name: "semicolon inside quotes", ctype: `text/plain; x="a;b"; charset=iso-8859-1`, body: "\xe9", text: "é"},
		{name: "unterminated quote runs to the end", ctype: `text/plain; x="a; charset=iso-8859-1`, body: "\xe9", text: "\uFFFD"},
		{name: "single-quoted name", ctype: "text/plain; charset='iso-8859-1'", body: "\xe9", text: "é"},
		{name: "iso8859-N rewrite", ctype: "text/plain; charset=iso8859-15", body: "\xa4", text: "€"},
		{name: "gb2312 read as GBK", ctype: "text/plain; charset=gb2312", body: "\xc4\xe3\xba\xc3", text: "你好"},
		{name: "angle-bracketed name", ctype: "text/plain; charset=<iso-8859-1>", body: "\xe9", text: "é"},
		{name: "interior punctuation run collapsed", ctype: "text/plain; charset=iso--8859-1", body: "\xe9", text: "é"},
		{name: "registered name with colon", ctype: "text/plain; charset=ISO_8859-1:1987", body: "\xe9", text: "é"},
		{name: "single-quoted registered name with colon", ctype: "text/plain; charset='ISO_8859-1:1987'", body: "\xe9", text: "é"},
		{name: "registered name with dot and dash", ctype: "text/plain; charset=ANSI_X3.4-1968", body: "caf\xc3\xa9", text: "caf\uFFFD\uFFFD"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := replyServer(t, http.StatusNotFound, tc.ctype, tc.body)
			got, err := opTool(t, srv.URL, "/r", "get", map[string]any{}).Run(toolContext(t), map[string]any{})
			wantResult(t, got, err, execErr("x", "Status Code: 404, "+tc.text))
		})
	}
}

// A charset value whose opening quote is never closed still names the charset:
// the value is read with the quote in it, and the lookup drops the quote.
func TestRun_ErrorBodyCharsetValueWithUnterminatedQuote(t *testing.T) {
	srv := replyServer(t, http.StatusNotFound, `text/plain; charset="iso-8859-1`, "\xe9")
	got, err := opTool(t, srv.URL, "/r", "get", map[string]any{}).Run(toolContext(t), map[string]any{})
	wantResult(t, got, err, execErr("x", "Status Code: 404, é"))
}

// A charset value that holds a non-ASCII character is not a charset name, so
// the body is read as UTF-8.
func TestRun_ErrorBodyCharsetValueWithNonASCIICharacter(t *testing.T) {
	for _, contentType := range []string{"text/plain; charset=iso-8859-1\u00e9", "text/plain; charset=iso-8859-\u00e91", "text/plain; charset=iso-8859-1\u0080"} {
		t.Run(contentType, func(t *testing.T) {
			srv := replyServer(t, http.StatusNotFound, contentType, "\xe9")
			got, err := opTool(t, srv.URL, "/r", "get", map[string]any{}).Run(toolContext(t), map[string]any{})
			wantResult(t, got, err, execErr("x", "Status Code: 404, \uFFFD"))
		})
	}
}

// A 2xx body that is not JSON returns {"text": ...} with the body decoded by
// its declared charset; a UTF-8 byte order mark stays in the text.
func TestRun_NonJSONSuccessBodyDecodedWithDeclaredCharset(t *testing.T) {
	tests := []struct {
		name  string
		ctype string
		body  string
		want  map[string]any
	}{
		{name: "latin-1", ctype: "text/plain; charset=iso-8859-1", body: "r\xe9ussi", want: map[string]any{"text": "réussi"}},
		{name: "utf-8 byte order mark kept", ctype: "text/plain; charset=utf-8", body: "\xef\xbb\xbfhi", want: map[string]any{"text": "\ufeffhi"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := replyServer(t, http.StatusOK, tc.ctype, tc.body)
			got, err := opTool(t, srv.URL, "/r", "get", map[string]any{}).Run(toolContext(t), map[string]any{})
			wantResult(t, got, err, tc.want)
		})
	}
}

// A 2xx body is parsed as JSON when its bytes are JSON text in UTF-8, UTF-16
// or UTF-32, told apart by the first bytes whatever the Content-Type says. A
// body with invalid bytes in its encoding is text.
func TestRun_SuccessBodyIsJSONOnlyWhenItIsJSONText(t *testing.T) {
	tests := []struct {
		name  string
		ctype string
		body  string
		want  map[string]any
	}{
		{name: "latin-1 byte is not UTF-8", ctype: "application/json; charset=iso-8859-1", body: "{\"a\":\"\xe9\"}", want: map[string]any{"text": "{\"a\":\"é\"}"}},
		{name: "invalid UTF-8", ctype: "application/json", body: "{\"a\":\"\xe9\"}", want: map[string]any{"text": "{\"a\":\"\uFFFD\"}"}},
		{name: "UTF-8 byte order mark", ctype: "application/json", body: "\xef\xbb\xbf{\"a\":1}", want: map[string]any{"a": 1.0}},
		{name: "declared charset not used for JSON", ctype: "application/json; charset=iso-8859-1", body: "{\"a\":\"\xc3\xa9\"}", want: map[string]any{"a": "é"}},
		{name: "UTF-16LE without mark", ctype: "application/json", body: "{\x00\"\x00a\x00\"\x00:\x00\"\x00\xe9\x00\"\x00}\x00", want: map[string]any{"a": "é"}},
		{name: "UTF-16 with mark", ctype: "application/json", body: "\xff\xfe{\x00\"\x00a\x00\"\x00:\x00\"\x00\xe9\x00\"\x00}\x00", want: map[string]any{"a": "é"}},
		{
			name: "UTF-32BE without mark", ctype: "application/json",
			body: "\x00\x00\x00{\x00\x00\x00\"\x00\x00\x00a\x00\x00\x00\"\x00\x00\x00:\x00\x00\x00\"\x00\x00\x00\xe9\x00\x00\x00\"\x00\x00\x00}",
			want: map[string]any{"a": "é"},
		},
		{
			name: "UTF-32LE mark before UTF-16 mark", ctype: "application/json",
			body: "\xff\xfe\x00\x00{\x00\x00\x00\"\x00\x00\x00a\x00\x00\x00\"\x00\x00\x00:\x00\x00\x00\"\x00\x00\x00\xe9\x00\x00\x00\"\x00\x00\x00}\x00\x00\x00",
			want: map[string]any{"a": "é"},
		},
		{
			name: "UTF-16 unpaired high surrogate", ctype: "application/json",
			body: "\xff\xfe{\x00\"\x00a\x00\"\x00:\x00\"\x00\x00\xd8\"\x00}\x00",
			want: map[string]any{"text": "\uFFFD\uFFFD{\x00\"\x00a\x00\"\x00:\x00\"\x00\x00\uFFFD\"\x00}\x00"},
		},
		{
			name: "UTF-16LE odd length", ctype: "application/json",
			body: "{\x00\"\x00a\x00\"\x00:\x001\x00}\x00 ",
			want: map[string]any{"text": "{\x00\"\x00a\x00\"\x00:\x001\x00}\x00 "},
		},
		{
			name: "UTF-32BE unit above U+10FFFF", ctype: "application/json",
			body: "\x00\x00\xfe\xff\x00\x00\x00{\x00\x00\x00\"\x00\x00\x00a\x00\x00\x00\"\x00\x00\x00:\x00\x00\x00\"\x00\x11\x00\x00\x00\x00\x00\"\x00\x00\x00}",
			want: map[string]any{"text": "\x00\x00\uFFFD\uFFFD\x00\x00\x00{\x00\x00\x00\"\x00\x00\x00a\x00\x00\x00\"\x00\x00\x00:\x00\x00\x00\"\x00\x11\x00\x00\x00\x00\x00\"\x00\x00\x00}"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := replyServer(t, http.StatusOK, tc.ctype, tc.body)
			got, err := opTool(t, srv.URL, "/r", "get", map[string]any{}).Run(toolContext(t), map[string]any{})
			wantResult(t, got, err, tc.want)
		})
	}
}

// cookieOp declares the cookie parameters names, each a string.
func cookieOp(names ...string) map[string]any {
	params := []any{}
	for _, n := range names {
		params = append(params, map[string]any{"name": n, "in": "cookie", "schema": map[string]any{"type": "string"}})
	}
	return map[string]any{"parameters": params}
}

// A cookie parameter's value is sent as given, unquoted, in one Cookie line.
func TestRun_CookieValuesSentUnmodified(t *testing.T) {
	tests := []struct {
		name string
		args map[string]any
		want []string
	}{
		{name: "comma", args: map[string]any{"c": "true,false"}, want: []string{"c=true,false"}},
		{name: "double quote", args: map[string]any{"c": `q"r`}, want: []string{`c=q"r`}},
		{name: "backslash", args: map[string]any{"c": `a\b`}, want: []string{`c=a\b`}},
		{name: "equals", args: map[string]any{"c": "a=b"}, want: []string{"c=a=b"}},
		{name: "lowest and highest printable bytes", args: map[string]any{"c": "!~"}, want: []string{"c=!~"}},
		{name: "empty", args: map[string]any{"c": ""}, want: []string{"c="}},
		{name: "absent", args: map[string]any{}, want: nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := opTool(t, srv.URL, "/p", "get", cookieOp("c")).Run(toolContext(t), tc.args)
			wantResult(t, got, err, okResult)
			if diff := cmp.Diff(tc.want, srv.only(t).header.Values("Cookie")); diff != "" {
				t.Errorf("Cookie header mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// cookieKeyTool builds tool "x" for GET /p on base with the cookie
// parameters of op and an apiKey credential key sent in cookie name.
func cookieKeyTool(t *testing.T, base string, op map[string]any, name, key string) *openapitoolset.RESTAPITool {
	t.Helper()
	return newTool(t, openapitoolset.ToolConfig{
		Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: base, Path: "/p", Method: "get"}, Operation: op,
		AuthScheme:                &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "cookie", Name: name},
		AuthCredential:            &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: key},
		AllowPrivateNetworkAccess: true,
	})
}

// The Cookie header lists the cookie parameters in declaration order and then
// the credential cookie, which takes the place and value of a parameter with
// its name. The credential's value is sent as configured.
func TestRun_CredentialCookieFollowsParameters(t *testing.T) {
	tests := []struct {
		name     string
		declared []string
		args     map[string]any
		key      string
		want     []string
	}{
		{name: "credential last", declared: []string{"pref"}, args: map[string]any{"pref": "1"}, key: "KEY", want: []string{"pref=1; session=KEY"}},
		{name: "same name keeps position", declared: []string{"session", "pref"}, args: map[string]any{"session": "mine", "pref": "p"}, key: "KEY", want: []string{"session=KEY; pref=p"}},
		{name: "declaration order", declared: []string{"pref", "zeta"}, args: map[string]any{"zeta": "z", "pref": "p"}, key: "KEY", want: []string{"pref=p; zeta=z; session=KEY"}},
		{name: "credential value sent as given", declared: []string{"pref"}, args: map[string]any{"pref": "1"}, key: "a=1; b=2", want: []string{"pref=1; session=a=1; b=2"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := cookieKeyTool(t, srv.URL, cookieOp(tc.declared...), "session", tc.key).Run(toolContext(t), tc.args)
			wantResult(t, got, err, okResult)
			if diff := cmp.Diff(tc.want, srv.only(t).header.Values("Cookie")); diff != "" {
				t.Errorf("Cookie header mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// A cookie parameter value holding ';', a space, a tab, another control
// character or a non-ASCII character returns the error map, without the value,
// and sends no request.
func TestRun_CookieValueRefused(t *testing.T) {
	tests := []struct {
		name  string
		value string
	}{
		{name: "semicolon adds a cookie", value: "x; session=evil"},
		{name: "trailing semicolon", value: "a;"},
		{name: "space adds a cookie", value: "x admin=1"},
		{name: "space shadows the credential cookie", value: "x session=evil"},
		{name: "leading space", value: " lead"},
		{name: "tab", value: "a\tb"},
		{name: "CR LF", value: "x\r\nX-Evil: 1"},
		{name: "NUL", value: "x\x00y"},
		{name: "other control character", value: "a\x01b"},
		{name: "DEL", value: "a\x7fb"},
		{name: "non-ASCII", value: "é"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := cookieKeyTool(t, srv.URL, cookieOp("c"), "session", "KEY").Run(toolContext(t), map[string]any{"c": tc.value})
			wantResult(t, got, err, execErr("x", "Cookie parameter 'c' must not contain ';', spaces, non-ASCII characters or control characters."))
			srv.wantNoRequests(t)
		})
	}
}

// cookieAndHeaderOp declares the string cookie parameter cookie and the
// string header parameter Cookie.
func cookieAndHeaderOp(cookie string) map[string]any {
	op := cookieOp(cookie)
	op["parameters"] = append(op["parameters"].([]any), map[string]any{"name": "Cookie", "in": "header", "schema": map[string]any{"type": "string"}})
	return op
}

// When another source sets a Cookie header and the call sends no credential
// cookie, that header is sent alone and no cookie parameter is sent.
func TestRun_CookieParametersSkippedWhenCookieHeaderSet(t *testing.T) {
	tests := []struct {
		name     string
		args     map[string]any
		cred     *toolauth.Credential
		defaults map[string]string
		provider openapitoolset.HeaderProvider
		want     []string
	}{
		{name: "header parameter", args: map[string]any{"a": "1", "cookie": "z=9"}, want: []string{"z=9"}},
		{
			name: "credential additional headers", args: map[string]any{"a": "1"},
			cred: &toolauth.Credential{AuthType: toolauth.CredentialTypeHTTP, HTTP: &toolauth.HTTPAuth{Scheme: "bearer", Credentials: toolauth.HTTPCredentials{Token: "unused"}, AdditionalHeaders: map[string]string{"Cookie": "z=9"}}},
			want: []string{"z=9"},
		},
		{name: "default headers", args: map[string]any{"a": "1"}, defaults: map[string]string{"Cookie": "z=9"}, want: []string{"z=9"}},
		{
			name: "header provider", args: map[string]any{"a": "1"},
			provider: func(agent.ReadonlyContext) (map[string]string, error) { return map[string]string{"Cookie": "z=9"}, nil },
			want:     []string{"z=9"},
		},
		{name: "empty header parameter", args: map[string]any{"a": "1", "cookie": ""}, want: []string{""}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{
				Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/p", Method: "get"}, Operation: cookieAndHeaderOp("a"),
				AuthCredential: tc.cred, DefaultHeaders: tc.defaults, HeaderProvider: tc.provider, AllowPrivateNetworkAccess: true,
			})
			got, err := rt.Run(toolContext(t), tc.args)
			wantResult(t, got, err, okResult)
			if diff := cmp.Diff(tc.want, srv.only(t).header.Values("Cookie")); diff != "" {
				t.Errorf("Cookie header mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// A cookie value the tool would refuse raises nothing when the cookie
// parameters are not sent.
func TestRun_CookieValueNotCheckedWhenCookieHeaderSet(t *testing.T) {
	for _, value := range []string{"é", "a;b"} {
		t.Run(value, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := opTool(t, srv.URL, "/p", "get", cookieAndHeaderOp("c")).Run(toolContext(t), map[string]any{"c": value, "cookie": "z=9"})
			wantResult(t, got, err, okResult)
			if diff := cmp.Diff([]string{"z=9"}, srv.only(t).header.Values("Cookie")); diff != "" {
				t.Errorf("Cookie header mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// A header parameter named Cookie, in any case, is not sent when the call
// sends a credential cookie; the cookie parameters and the credential are.
func TestRun_CookieHeaderParameterDoesNotReplaceCredentialCookie(t *testing.T) {
	for _, header := range []string{"Cookie", "cookie"} {
		t.Run(header, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			op := cookieOp("pref")
			op["parameters"] = append(op["parameters"].([]any), map[string]any{"name": header, "in": "header", "schema": map[string]any{"type": "string"}})
			got, err := cookieKeyTool(t, srv.URL, op, "sid", "secret-key").Run(toolContext(t), map[string]any{"pref": "x", "cookie": "sid=evil"})
			wantResult(t, got, err, okResult)
			if diff := cmp.Diff([]string{"pref=x; sid=secret-key"}, srv.only(t).header.Values("Cookie")); diff != "" {
				t.Errorf("Cookie header mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
