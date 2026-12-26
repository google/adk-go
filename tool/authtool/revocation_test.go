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

package authtool_test

import (
	"context"
	"errors"
	"io"
	"iter"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/authhandler"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/authtool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolauth"
)

type scriptedResponse struct {
	status  int
	body    string
	release chan struct{}
}

// sequenceTokenServer answers successive token requests from a scripted list,
// repeating the last entry once exhausted.
type sequenceTokenServer struct {
	*httptest.Server

	mu        sync.Mutex
	responses []scriptedResponse
	requests  []tokenRequest
	arrived   chan struct{}
}

func newSequenceTokenServer(t *testing.T, responses ...scriptedResponse) *sequenceTokenServer {
	t.Helper()
	s := &sequenceTokenServer{
		responses: responses,
		arrived:   make(chan struct{}, 100),
	}
	s.Server = httptest.NewServer(http.HandlerFunc(s.serve))
	t.Cleanup(s.Close)
	return s
}

func (s *sequenceTokenServer) serve(w http.ResponseWriter, r *http.Request) {
	if err := r.ParseForm(); err != nil {
		http.Error(w, "bad form", http.StatusBadRequest)
		return
	}
	s.mu.Lock()
	idx := len(s.requests)
	s.requests = append(s.requests, tokenRequest{form: r.PostForm, authorization: r.Header.Get("Authorization")})
	if idx >= len(s.responses) {
		idx = len(s.responses) - 1
	}
	resp := s.responses[idx]
	s.mu.Unlock()

	s.arrived <- struct{}{}
	if resp.release != nil {
		select {
		case <-resp.release:
		case <-r.Context().Done():
			return
		}
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(resp.status)
	_, _ = io.WriteString(w, resp.body)
}

func (s *sequenceTokenServer) seen() []tokenRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]tokenRequest(nil), s.requests...)
}

func oidcCodeConfig(tokenURL string) *toolauth.Config {
	return &toolauth.Config{
		AuthScheme: toolauth.Scheme{
			Type:                  toolauth.SchemeTypeOpenIDConnect,
			AuthorizationEndpoint: "https://idp.example/auth",
			TokenEndpoint:         tokenURL,
			GrantTypesSupported:   []string{"authorization_code"},
		},
		RawAuthCredential: &toolauth.Credential{
			AuthType: toolauth.CredentialTypeOpenIDConnect,
			OAuth2: &toolauth.OAuth2Auth{
				ClientID: "client-1", ClientSecret: "secret-1", RedirectURI: "https://app.example/cb",
			},
		},
		CredentialKey: "key-1",
	}
}

func oidcCCConfig(tokenURL string) *toolauth.Config {
	return &toolauth.Config{
		AuthScheme: toolauth.Scheme{
			Type:                  toolauth.SchemeTypeOpenIDConnect,
			AuthorizationEndpoint: "https://idp.example/auth",
			TokenEndpoint:         tokenURL,
			GrantTypesSupported:   []string{"client_credentials"},
		},
		RawAuthCredential: &toolauth.Credential{
			AuthType: toolauth.CredentialTypeOpenIDConnect,
			OAuth2: &toolauth.OAuth2Auth{
				ClientID: "client-1", ClientSecret: "secret-1",
			},
		},
		CredentialKey: "key-1",
	}
}

func oidcCred(o toolauth.OAuth2Auth) *toolauth.Credential {
	return &toolauth.Credential{AuthType: toolauth.CredentialTypeOpenIDConnect, OAuth2: &o}
}

type funcExchanger struct {
	fn func(ctx agent.Context, cfg *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error)
}

func (f funcExchanger) Exchange(ctx agent.Context, cfg *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
	return f.fn(ctx, cfg, cred)
}

type failingGetState struct {
	err error
}

func (s failingGetState) Get(string) (any, error)     { return nil, s.err }
func (s failingGetState) Set(string, any) error       { return nil }
func (s failingGetState) All() iter.Seq2[string, any] { return func(func(string, any) bool) {} }

// Fails if invalid_grant (HTTP 400 or 200, OAuth2 or OIDC) keeps the stale
// token, or if transient or non-revoking errors evict the stored credential.
func TestGetAuthCredential_RefreshErrorClassification(t *testing.T) {
	closedServer := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	closedURL := closedServer.URL
	closedServer.Close()

	tests := []struct {
		name        string
		oidc        bool
		closedURL   bool
		status      int
		body        string
		wantRevoked bool
	}{
		{
			name:        "oauth2 HTTP 400 invalid_grant",
			status:      http.StatusBadRequest,
			body:        invalidGrant,
			wantRevoked: true,
		},
		{
			name:        "oauth2 HTTP 200 invalid_grant",
			status:      http.StatusOK,
			body:        invalidGrant,
			wantRevoked: true,
		},
		{
			name:        "oidc HTTP 400 invalid_grant",
			oidc:        true,
			status:      http.StatusBadRequest,
			body:        invalidGrant,
			wantRevoked: true,
		},
		{
			name:   "oauth2 server_error keeps stale",
			status: http.StatusInternalServerError,
			body:   `{"error":"server_error"}`,
		},
		{
			name:   "oauth2 invalid_client keeps stale",
			status: http.StatusBadRequest,
			body:   invalidClient,
		},
		{
			name:      "oauth2 transport error keeps stale",
			closedURL: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var tokenURL string
			var ts *tokenServer
			if tt.closedURL {
				tokenURL = closedURL
			} else {
				ts = newTokenServer(t)
				ts.set(func(s *tokenServer) { s.status, s.body = tt.status, tt.body })
				tokenURL = ts.URL
			}

			var cfg *toolauth.Config
			var stored *toolauth.Credential
			auth := toolauth.OAuth2Auth{
				ClientID: "client-1", ClientSecret: "secret-1",
				AccessToken: "stale-access", RefreshToken: "r-old", ExpiresAt: fixedNow.Unix() - 3600,
			}
			if tt.oidc {
				cfg = oidcCodeConfig(tokenURL)
				stored = oidcCred(auth)
			} else {
				cfg = codeConfig(tokenURL)
				stored = oauthCred(auth)
			}

			svc := newFakeService()
			svc.put(t, cfg, stored)
			m := newManager(t, cfg)

			cred, err := m.GetAuthCredential(newToolContextWithClock(t, svc, func() time.Time { return fixedNow }))
			if tt.wantRevoked {
				if cred != nil || err != nil {
					t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
				}
				if got := svc.stored(t, cfg); got != nil {
					t.Errorf("service still holds %s, want evicted", accessToken(got))
				}
				if n := len(ts.seen()); n != 1 {
					t.Errorf("token requests = %d, want 1", n)
				}
				return
			}

			if err == nil || accessToken(cred) != "stale-access" {
				t.Fatalf("GetAuthCredential() = %s, %v, want stale-access and an error", accessToken(cred), err)
			}
			if _, saves := svc.counts(); saves != 1 {
				t.Errorf("service saves = %d, want 1", saves)
			}
			if got := svc.stored(t, cfg); accessToken(got) != "stale-access" {
				t.Errorf("service holds %s, want stale-access", accessToken(got))
			}
		})
	}
}

// Fails if a revoked auth response calls SaveCredential to save or evict.
func TestGetAuthCredential_RevokedAuthResponseSkipsSaveAndEviction(t *testing.T) {
	ts := newTokenServer(t)
	ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, invalidGrant })
	cfg := codeConfig(ts.URL)
	svc := newFakeService()
	ctx := newToolContext(t, svc)
	putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
		AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
	}))

	cred, err := newManager(t, cfg).GetAuthCredential(ctx)
	if cred != nil || err != nil {
		t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
	}
	loads, saves := svc.counts()
	if loads != 1 || saves != 0 {
		t.Errorf("service counts = (%d loads, %d saves), want (1, 0)", loads, saves)
	}
	if n := len(ts.seen()); n != 1 {
		t.Errorf("token requests = %d, want 1", n)
	}
}

// Fails if a revoked stored credential is not evicted, or if an eviction error
// blocks re-authorization.
func TestGetAuthCredential_RevokedStoredCredentialEviction(t *testing.T) {
	t.Run("evicts from service when no auth response exists", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, invalidGrant })
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		m := newManager(t, cfg)

		cred, err := m.GetAuthCredential(newToolContext(t, svc))
		if cred != nil || err != nil {
			t.Fatalf("first GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); got != nil {
			t.Errorf("service still holds %s, want nil", accessToken(got))
		}
		if _, saves := svc.counts(); saves != 1 {
			t.Errorf("service saves = %d, want 1", saves)
		}

		cred, err = m.GetAuthCredential(newToolContext(t, svc))
		if cred != nil || err != nil {
			t.Fatalf("second GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if n := len(ts.seen()); n != 1 {
			t.Errorf("token requests after second call = %d, want 1", n)
		}
	})

	t.Run("eviction failure still re-prompts", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, invalidGrant })
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		svc.saveErr = errors.New("delete refused")

		var calls int
		tl, err := authtool.New(authtool.Config{
			Config:     functiontool.Config{Name: "protected", Description: "protected tool"},
			AuthConfig: cfg,
		}, func(_ agent.Context, _ noArgs, _ *toolauth.Credential, _ error) (string, error) {
			calls++
			return "ok", nil
		})
		if err != nil {
			t.Fatalf("authtool.New() error = %v", err)
		}

		ctx := newToolContext(t, svc)
		out, err := toolRun(t, tl, ctx, map[string]any{})
		if err != nil {
			t.Fatalf("toolRun() error = %v, want nil", err)
		}
		if out["result"] != pending {
			t.Errorf("toolRun() result = %v, want %q", out["result"], pending)
		}
		if calls != 0 {
			t.Errorf("handler calls = %d, want 0", calls)
		}
		if _, ok := ctx.actions.RequestedAuthConfigs["call-1"]; !ok {
			t.Errorf("RequestedAuthConfigs missing call-1")
		}
		if _, saves := svc.counts(); saves != 1 {
			t.Errorf("service saves = %d, want 1", saves)
		}
	})
}

// Fails if revocation fallback skips exchange or unredeemed-code checks,
// forgets to save a non-expired fallback, fails to reject a matching refresh
// token, or carries the evicted credential's soft exchange error onto the
// fallback.
func TestGetAuthCredential_RevocationFallbackEdges(t *testing.T) {
	t.Run("fallback auth response with auth code exchanges and saves", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
			scriptedResponse{status: http.StatusOK, body: `{"access_token":"fresh-access","refresh_token":"r-fresh","expires_in":3600}`},
		)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{AuthCode: "fresh-code"}))

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if err != nil || accessToken(cred) != "fresh-access" {
			t.Fatalf("GetAuthCredential() = %s, %v, want fresh-access, nil", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "fresh-access" {
			t.Errorf("service holds %s, want fresh-access", accessToken(got))
		}
		reqs := ts.seen()
		if len(reqs) != 2 {
			t.Fatalf("token requests = %d, want 2", len(reqs))
		}
		if got := reqs[1].form.Get("grant_type"); got != "authorization_code" {
			t.Errorf("second request grant_type = %q, want authorization_code", got)
		}
		if got := reqs[1].form.Get("code"); got != "fresh-code" {
			t.Errorf("second request code = %q, want fresh-code", got)
		}
	})

	t.Run("fallback auth response with rejected auth code is discarded", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
			scriptedResponse{status: http.StatusBadRequest, body: `{"error":"invalid_request"}`},
		)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{AuthCode: "bad-code"}))

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); got != nil {
			t.Errorf("service holds %s, want nil", accessToken(got))
		}
		if n := len(ts.seen()); n != 2 {
			t.Errorf("token requests = %d, want 2", n)
		}
	})

	t.Run("fallback auth response with non-expired access token is adopted and saved", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
		)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: fixedNow.Unix() - 3600,
		}))
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
			AccessToken: "valid-access", ExpiresAt: fixedNow.Unix() + 3600,
		}))
		m := newManager(t, cfg)

		cred, err := m.GetAuthCredential(ctx.withClock(func() time.Time { return fixedNow }))
		if err != nil || accessToken(cred) != "valid-access" {
			t.Fatalf("GetAuthCredential() = %s, %v, want valid-access, nil", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "valid-access" {
			t.Errorf("service holds %s, want valid-access", accessToken(got))
		}
		if n := len(ts.seen()); n != 1 {
			t.Errorf("token requests = %d, want 1", n)
		}
	})

	t.Run("fallback auth response hitting transient refresh error keeps and saves fallback", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
			scriptedResponse{status: http.StatusInternalServerError, body: `{"error":"server_error"}`},
		)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
			AccessToken: "fallback-stale", RefreshToken: "r-other", ExpiresAt: 1,
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if err == nil || accessToken(cred) != "fallback-stale" {
			t.Fatalf("GetAuthCredential() = %s, %v, want fallback-stale and an error", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "fallback-stale" {
			t.Errorf("service holds %s, want fallback-stale", accessToken(got))
		}
		if n := len(ts.seen()); n != 2 {
			t.Errorf("token requests = %d, want 2", n)
		}
	})

	t.Run("fallback auth response also revoked returns nil without saving", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
		)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
			AccessToken: "fallback-stale", RefreshToken: "r-other", ExpiresAt: 1,
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); got != nil {
			t.Errorf("service holds %s, want nil", accessToken(got))
		}
		if n := len(ts.seen()); n != 2 {
			t.Errorf("token requests = %d, want 2", n)
		}
	})

	t.Run("same refresh token with different access token is rejected", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
			scriptedResponse{status: http.StatusOK, body: `{"access_token":"unexpected-token","expires_in":3600}`},
		)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "access-1", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
			AccessToken: "access-0", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); got != nil {
			t.Errorf("service holds %s, want nil", accessToken(got))
		}
		if n := len(ts.seen()); n != 1 {
			t.Errorf("token requests = %d, want 1", n)
		}
	})

	t.Run("evicted credential soft exchange error is not carried onto fallback", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
		)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: fixedNow.Unix() - 3600,
		}))
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
			AccessToken: "valid-fallback", ExpiresAt: fixedNow.Unix() + 3600,
		}))

		m := newManager(t, cfg)
		calls := 0
		m.RegisterCredentialExchanger(toolauth.CredentialTypeOAuth2, funcExchanger{
			fn: func(_ agent.Context, _ *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
				calls++
				if calls == 1 {
					return cred, false, errors.New("stale exchange warning")
				}
				return cred, false, nil
			},
		})

		cred, err := m.GetAuthCredential(ctx.withClock(func() time.Time { return fixedNow }))
		if err != nil || accessToken(cred) != "valid-fallback" {
			t.Fatalf("GetAuthCredential() = %s, %v, want valid-fallback, nil", accessToken(cred), err)
		}
	})

	t.Run("fallback loadAuthResponse decode error propagates", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, invalidGrant })
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		ctx := newToolContext(t, svc)
		if err := ctx.state.Set(session.KeyPrefixTemp+"key-1", map[string]any{"authType": 12345}); err != nil {
			t.Fatalf("State.Set(temp) error = %v", err)
		}

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err == nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil and a decode error", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 1 {
			t.Errorf("service saves = %d, want 1", saves)
		}
		if got := svc.stored(t, cfg); got != nil {
			t.Errorf("service holds %s, want evicted", accessToken(got))
		}
		if n := len(ts.seen()); n != 1 {
			t.Errorf("token requests = %d, want 1", n)
		}
	})

	t.Run("fallback exchanger nil credential fails call", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, invalidGrant })
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
			AccessToken: "valid-fallback", RefreshToken: "r-other", ExpiresAt: fixedNow.Unix() + 3600,
		}))
		errBoom := errors.New("fallback exchanger boom")
		m := newManager(t, cfg)
		calls := 0
		m.RegisterCredentialExchanger(toolauth.CredentialTypeOAuth2, funcExchanger{
			fn: func(_ agent.Context, _ *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
				calls++
				if calls == 1 {
					return cred, false, nil
				}
				return nil, false, errBoom
			},
		})

		cred, err := m.GetAuthCredential(ctx)
		if cred != nil || !errors.Is(err, errBoom) {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil and errBoom", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 1 {
			t.Errorf("service saves = %d, want 1", saves)
		}
		if got := svc.stored(t, cfg); got != nil {
			t.Errorf("service holds %s, want evicted", accessToken(got))
		}
		if calls != 2 {
			t.Errorf("exchanger calls = %d, want 2", calls)
		}
	})

	t.Run("exchanged short-lived fallback skips refresh and preserves soft error", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
			scriptedResponse{status: http.StatusOK, body: `{"access_token":"unexpected-refresh","expires_in":3600}`},
		)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: fixedNow.Unix() - 3600,
		}))
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
			AccessToken: "fallback-access", RefreshToken: "r-other", ExpiresAt: fixedNow.Unix() + 3600,
		}))
		errSoft := errors.New("fallback soft warning")
		m := newManager(t, cfg)
		calls := 0
		m.RegisterCredentialExchanger(toolauth.CredentialTypeOAuth2, funcExchanger{
			fn: func(_ agent.Context, _ *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
				calls++
				if calls == 1 {
					return cred, false, nil
				}
				return oauthCred(toolauth.OAuth2Auth{
					ClientID: "client-1", ClientSecret: "secret-1",
					AccessToken: "exchanged-short", RefreshToken: "r-2", ExpiresAt: fixedNow.Unix() + 20,
				}), true, errSoft
			},
		})

		cred, err := m.GetAuthCredential(ctx.withClock(func() time.Time { return fixedNow }))
		if !errors.Is(err, errSoft) || accessToken(cred) != "exchanged-short" {
			t.Fatalf("GetAuthCredential() = %s, %v, want exchanged-short and errSoft", accessToken(cred), err)
		}
		if n := len(ts.seen()); n != 1 {
			t.Errorf("token requests = %d, want 1", n)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "exchanged-short" {
			t.Errorf("service holds %s, want exchanged-short", accessToken(got))
		}
	})
}

// Fails if client-credentials flows propagate invalid_grant instead of
// re-exchanging a copy of RawAuthCredential, mutate RawAuthCredential, drop
// soft errors on successful re-exchange, or fail to evict when re-exchange
// fails.
func TestGetAuthCredential_ClientCredentialsRevocation(t *testing.T) {
	t.Run("oauth2 re-exchanges raw credential on invalid_grant", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
			scriptedResponse{status: http.StatusOK, body: `{"access_token":"cc-fresh","expires_in":3600}`},
		)
		cfg := ccConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(newToolContext(t, svc))
		if err != nil || accessToken(cred) != "cc-fresh" {
			t.Fatalf("GetAuthCredential() = %s, %v, want cc-fresh, nil", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "cc-fresh" {
			t.Errorf("service holds %s, want cc-fresh", accessToken(got))
		}
		if cfg.RawAuthCredential.OAuth2.AccessToken != "" {
			t.Errorf("RawAuthCredential.OAuth2.AccessToken mutated to %q", cfg.RawAuthCredential.OAuth2.AccessToken)
		}
		reqs := ts.seen()
		if len(reqs) != 2 {
			t.Fatalf("token requests = %d, want 2", len(reqs))
		}
		if got := reqs[0].form.Get("grant_type"); got != "refresh_token" {
			t.Errorf("first grant_type = %q, want refresh_token", got)
		}
		if got := reqs[1].form.Get("grant_type"); got != "client_credentials" {
			t.Errorf("second grant_type = %q, want client_credentials", got)
		}
	})

	t.Run("oidc client_credentials re-exchanges raw credential on invalid_grant", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
			scriptedResponse{status: http.StatusOK, body: `{"access_token":"cc-fresh","expires_in":3600}`},
		)
		cfg := oidcCCConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oidcCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(newToolContext(t, svc))
		if err != nil || accessToken(cred) != "cc-fresh" {
			t.Fatalf("GetAuthCredential() = %s, %v, want cc-fresh, nil", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "cc-fresh" {
			t.Errorf("service holds %s, want cc-fresh", accessToken(got))
		}
		if cfg.RawAuthCredential.OAuth2.AccessToken != "" {
			t.Errorf("RawAuthCredential.OAuth2.AccessToken mutated to %q", cfg.RawAuthCredential.OAuth2.AccessToken)
		}
		reqs := ts.seen()
		if len(reqs) != 2 || reqs[0].form.Get("grant_type") != "refresh_token" || reqs[1].form.Get("grant_type") != "client_credentials" {
			t.Errorf("token requests = %+v, want [refresh_token, client_credentials]", reqs)
		}
	})

	t.Run("failed re-exchange after invalid_grant evicts stored credential and returns nil", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
			scriptedResponse{status: http.StatusBadRequest, body: invalidClient},
		)
		cfg := ccConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(newToolContext(t, svc))
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); got != nil {
			t.Errorf("service holds %s, want nil", accessToken(got))
		}
		if n := len(ts.seen()); n != 2 {
			t.Errorf("token requests = %d, want 2", n)
		}
	})

	t.Run("re-exchange preserves soft error when didExchange is true", func(t *testing.T) {
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
		)
		cfg := ccConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		m := newManager(t, cfg)
		errSoft := errors.New("soft warning")
		m.RegisterCredentialExchanger(toolauth.CredentialTypeOAuth2, funcExchanger{
			fn: func(_ agent.Context, _ *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
				if cred.OAuth2 != nil && cred.OAuth2.AccessToken != "" {
					return cred, false, nil
				}
				cred.OAuth2.AccessToken = "cc-soft"
				return cred, true, errSoft
			},
		})

		cred, err := m.GetAuthCredential(newToolContext(t, svc))
		if !errors.Is(err, errSoft) || accessToken(cred) != "cc-soft" {
			t.Fatalf("GetAuthCredential() = %s, %v, want cc-soft and errSoft", accessToken(cred), err)
		}
		if cfg.RawAuthCredential.OAuth2.AccessToken != "" {
			t.Errorf("RawAuthCredential.OAuth2.AccessToken mutated to %q", cfg.RawAuthCredential.OAuth2.AccessToken)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "cc-soft" {
			t.Errorf("service holds %s, want cc-soft", accessToken(got))
		}
	})
}

// Fails if an expired client-credentials token without a refresh token is not
// refetched via client_credentials, if a refresh token is bypassed, or if a
// failed refetch re-saves the expired token.
func TestGetAuthCredential_ClientCredentialsExpiredWithoutRefreshToken(t *testing.T) {
	t.Run("oauth2 refetches expired token without refresh token", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.body = `{"access_token":"cc-refetched","expires_in":3600}` })
		cfg := ccConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "expired-access", ExpiresAt: 1,
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(newToolContext(t, svc))
		if err != nil || accessToken(cred) != "cc-refetched" {
			t.Fatalf("GetAuthCredential() = %s, %v, want cc-refetched, nil", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "cc-refetched" {
			t.Errorf("service holds %s, want cc-refetched", accessToken(got))
		}
		if cfg.RawAuthCredential.OAuth2.AccessToken != "" {
			t.Errorf("RawAuthCredential.OAuth2.AccessToken mutated to %q", cfg.RawAuthCredential.OAuth2.AccessToken)
		}
		reqs := ts.seen()
		if len(reqs) != 1 || reqs[0].form.Get("grant_type") != "client_credentials" {
			t.Errorf("token requests = %+v, want 1 client_credentials request", reqs)
		}
	})

	t.Run("oidc refetches expired token without refresh token", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.body = `{"access_token":"cc-refetched","expires_in":3600}` })
		cfg := oidcCCConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oidcCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "expired-access", ExpiresAt: 1,
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(newToolContext(t, svc))
		if err != nil || accessToken(cred) != "cc-refetched" {
			t.Fatalf("GetAuthCredential() = %s, %v, want cc-refetched, nil", accessToken(cred), err)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "cc-refetched" {
			t.Errorf("service holds %s, want cc-refetched", accessToken(got))
		}
		if cfg.RawAuthCredential.OAuth2.AccessToken != "" {
			t.Errorf("RawAuthCredential.OAuth2.AccessToken mutated to %q", cfg.RawAuthCredential.OAuth2.AccessToken)
		}
		reqs := ts.seen()
		if len(reqs) != 1 || reqs[0].form.Get("grant_type") != "client_credentials" {
			t.Errorf("token requests = %+v, want 1 client_credentials request", reqs)
		}
	})

	t.Run("expired token with refresh token uses refresh_token grant", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.body = refreshTokenBody })
		cfg := ccConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "expired-access", RefreshToken: "r-old", ExpiresAt: 1,
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(newToolContext(t, svc))
		if err != nil || accessToken(cred) != "cc-access" || cred.OAuth2.RefreshToken != "r-new" {
			t.Fatalf("GetAuthCredential() = %s, %v, want cc-access with r-new", accessToken(cred), err)
		}
		reqs := ts.seen()
		if len(reqs) != 1 || reqs[0].form.Get("grant_type") != "refresh_token" {
			t.Errorf("token requests = %+v, want 1 refresh_token request", reqs)
		}
	})

	t.Run("failed refetch keeps expired token without saving", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, invalidClient })
		cfg := ccConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "expired-access", ExpiresAt: 1,
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(newToolContext(t, svc))
		if err == nil || accessToken(cred) != "expired-access" {
			t.Fatalf("GetAuthCredential() = %s, %v, want expired-access and an error", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "expired-access" {
			t.Errorf("service holds %s, want expired-access", accessToken(got))
		}
		reqs := ts.seen()
		if len(reqs) != 1 || reqs[0].form.Get("grant_type") != "client_credentials" {
			t.Errorf("token requests = %+v, want 1 client_credentials request", reqs)
		}
	})

	t.Run("refetch preserves soft error when didExchange is true", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := ccConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "expired-access", ExpiresAt: 1,
		}))
		m := newManager(t, cfg)
		errSoft := errors.New("refetch warning")
		m.RegisterCredentialExchanger(toolauth.CredentialTypeOAuth2, funcExchanger{
			fn: func(_ agent.Context, _ *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
				if cred.OAuth2 != nil && cred.OAuth2.AccessToken != "" {
					return cred, false, nil
				}
				cred.OAuth2.AccessToken = "cc-soft"
				return cred, true, errSoft
			},
		})

		cred, err := m.GetAuthCredential(newToolContext(t, svc))
		if !errors.Is(err, errSoft) || accessToken(cred) != "cc-soft" {
			t.Fatalf("GetAuthCredential() = %s, %v, want cc-soft and errSoft", accessToken(cred), err)
		}
		if cfg.RawAuthCredential.OAuth2.AccessToken != "" {
			t.Errorf("RawAuthCredential.OAuth2.AccessToken mutated to %q", cfg.RawAuthCredential.OAuth2.AccessToken)
		}
	})
}

// Fails if a custom exchanger returning nil on a client-credentials refresh
// path saves nil (evicting the stored credential), or if caller context
// cancellation during client-credentials re-exchange evicts instead of
// returning the cancellation error.
func TestGetAuthCredential_ClientCredentialsRefreshNilExchangerAndCancel(t *testing.T) {
	errBoom := errors.New("exchanger boom")

	for _, path := range []struct {
		name         string
		refreshToken string
	}{
		{name: "missing refresh token", refreshToken: ""},
		{name: "revoked refresh token", refreshToken: "revoked-r"},
	} {
		for _, mode := range []struct {
			name        string
			didExchange bool
			err         error
		}{
			{name: "nil with error", didExchange: false, err: errBoom},
			{name: "nil without error", didExchange: true, err: nil},
		} {
			t.Run(path.name+"/"+mode.name, func(t *testing.T) {
				ts := newTokenServer(t)
				ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, invalidGrant })
				cfg := ccConfig(ts.URL)
				svc := newFakeService()
				svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
					ClientID: "client-1", ClientSecret: "secret-1",
					AccessToken: "stale-access", RefreshToken: path.refreshToken, ExpiresAt: 1,
				}))
				m := newManager(t, cfg)
				m.RegisterCredentialExchanger(toolauth.CredentialTypeOAuth2, funcExchanger{
					fn: func(_ agent.Context, _ *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
						if cred.OAuth2 != nil && cred.OAuth2.AccessToken != "" {
							return cred, false, nil
						}
						return nil, mode.didExchange, mode.err
					},
				})

				cred, err := m.GetAuthCredential(newToolContext(t, svc))
				if cred != nil || err == nil {
					t.Fatalf("GetAuthCredential() = %s, %v, want nil and an error", accessToken(cred), err)
				}
				if mode.err != nil && !errors.Is(err, mode.err) {
					t.Errorf("GetAuthCredential() error = %v, want wrapping %v", err, mode.err)
				}
				if _, saves := svc.counts(); saves != 0 {
					t.Errorf("service saves = %d, want 0", saves)
				}
				if got := svc.stored(t, cfg); accessToken(got) != "stale-access" {
					t.Errorf("service holds %s, want stale-access intact", accessToken(got))
				}
			})
		}
	}

	t.Run("cancelled during client-credentials revocation re-exchange", func(t *testing.T) {
		release := make(chan struct{})
		t.Cleanup(func() { close(release) })
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusBadRequest, body: invalidGrant},
			scriptedResponse{status: http.StatusOK, body: ccTokenBody, release: release},
		)
		cfg := ccConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		parent, cancel := context.WithCancel(t.Context())
		t.Cleanup(cancel)
		ctx := newToolContextFrom(t, parent, svc)
		m := newManager(t, cfg)

		type result struct {
			cred *toolauth.Credential
			err  error
		}
		done := make(chan result, 1)
		go func() {
			cred, err := m.GetAuthCredential(ctx)
			done <- result{cred: cred, err: err}
		}()

		waitReq := func(step string) {
			t.Helper()
			select {
			case <-ts.arrived:
			case res := <-done:
				t.Fatalf("GetAuthCredential() returned early before %s: %s, %v", step, accessToken(res.cred), res.err)
			case <-time.After(3 * time.Second):
				t.Fatalf("timed out waiting for %s", step)
			}
		}
		waitReq("refresh_token request")
		waitReq("client_credentials re-exchange request")
		cancel()

		select {
		case res := <-done:
			if res.cred != nil || !errors.Is(res.err, context.Canceled) {
				t.Fatalf("GetAuthCredential() = %s, %v, want nil and context.Canceled", accessToken(res.cred), res.err)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("GetAuthCredential() still waiting 3s after cancellation")
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "stale-access" {
			t.Errorf("service holds %s, want stale-access intact", accessToken(got))
		}
	})

	t.Run("cancelled during client-credentials refetch without refresh token", func(t *testing.T) {
		release := make(chan struct{})
		t.Cleanup(func() { close(release) })
		ts := newSequenceTokenServer(t,
			scriptedResponse{status: http.StatusOK, body: ccTokenBody, release: release},
		)
		cfg := ccConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", ExpiresAt: 1,
		}))
		parent, cancel := context.WithCancel(t.Context())
		t.Cleanup(cancel)
		ctx := newToolContextFrom(t, parent, svc)
		m := newManager(t, cfg)

		type result struct {
			cred *toolauth.Credential
			err  error
		}
		done := make(chan result, 1)
		go func() {
			cred, err := m.GetAuthCredential(ctx)
			done <- result{cred: cred, err: err}
		}()

		select {
		case <-ts.arrived:
		case res := <-done:
			t.Fatalf("GetAuthCredential() returned early before client_credentials refetch: %s, %v", accessToken(res.cred), res.err)
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for client_credentials refetch request")
		}
		cancel()

		select {
		case res := <-done:
			if res.cred != nil || !errors.Is(res.err, context.Canceled) {
				t.Fatalf("GetAuthCredential() = %s, %v, want nil and context.Canceled", accessToken(res.cred), res.err)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("GetAuthCredential() still waiting 3s after cancellation")
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "stale-access" {
			t.Errorf("service holds %s, want stale-access intact", accessToken(got))
		}
	})

	t.Run("missing refresh token from auth response with nil exchanger returns error without saving", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := ccConfig(ts.URL)
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
			AccessToken: "stale-access", ExpiresAt: 1,
		}))
		m := newManager(t, cfg)
		m.RegisterCredentialExchanger(toolauth.CredentialTypeOAuth2, funcExchanger{
			fn: func(_ agent.Context, _ *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
				if cred.OAuth2 != nil && cred.OAuth2.AccessToken != "" {
					return cred, false, nil
				}
				return nil, false, errBoom
			},
		})

		cred, err := m.GetAuthCredential(ctx)
		if cred != nil || !errors.Is(err, errBoom) {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil and errBoom", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
	})

	t.Run("fallback auth response with nil exchanger on client-credentials refresh returns error without saving", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, invalidGrant })
		cfg := ccConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
		}))
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
			AccessToken: "fallback-stale", ExpiresAt: 1,
		}))
		m := newManager(t, cfg)
		rawCalls := 0
		m.RegisterCredentialExchanger(toolauth.CredentialTypeOAuth2, funcExchanger{
			fn: func(_ agent.Context, _ *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
				if cred.OAuth2 != nil && cred.OAuth2.AccessToken != "" {
					return cred, false, nil
				}
				rawCalls++
				if rawCalls == 1 {
					return cred, false, errors.New("first re-exchange failed")
				}
				return nil, false, errBoom
			},
		})

		cred, err := m.GetAuthCredential(ctx)
		if cred != nil || !errors.Is(err, errBoom) {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil and errBoom", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 1 {
			t.Errorf("service saves = %d, want 1 (eviction only)", saves)
		}
		if got := svc.stored(t, cfg); got != nil {
			t.Errorf("service holds %s, want evicted", accessToken(got))
		}
	})
}

// Fails if unredeemed OAuth2/OIDC authorization codes are saved or returned,
// if redeemed credentials carrying a code are discarded, if mismatched state
// contacts the token endpoint, or if state-read/decode errors are masked as
// unredeemed codes.
func TestGetAuthCredential_UnredeemedAuthCodeEdges(t *testing.T) {
	t.Run("oidc unredeemed auth_code is discarded and not saved", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, `{"error":"invalid_request"}` })
		cfg := oidcCodeConfig(ts.URL)
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oidcCred(toolauth.OAuth2Auth{AuthCode: "spent"}))

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if n := len(ts.seen()); n != 1 {
			t.Errorf("token requests = %d, want 1", n)
		}
	})

	t.Run("post-exchange unredeemed credential is discarded without saving", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := codeConfig(ts.URL)
		cfg.RawAuthCredential.OAuth2.ClientID = ""
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{AuthCode: "unredeemed"}))
		m := newManager(t, cfg)
		m.RegisterCredentialExchanger(toolauth.CredentialTypeOAuth2, funcExchanger{
			fn: func(_ agent.Context, _ *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
				return cred, false, nil
			},
		})

		cred, err := m.GetAuthCredential(ctx)
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if n := len(ts.seen()); n != 0 {
			t.Errorf("token requests = %d, want 0", n)
		}
	})

	t.Run("post-exchange unredeemed credential propagates caller cancellation", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := codeConfig(ts.URL)
		cfg.RawAuthCredential.OAuth2.ClientID = ""
		svc := newFakeService()
		parent, cancel := context.WithCancel(t.Context())
		t.Cleanup(cancel)
		ctx := newToolContextFrom(t, parent, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{AuthCode: "unredeemed"}))
		m := newManager(t, cfg)
		m.RegisterCredentialExchanger(toolauth.CredentialTypeOAuth2, funcExchanger{
			fn: func(_ agent.Context, _ *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
				cancel()
				return cred, false, nil
			},
		})

		cred, err := m.GetAuthCredential(ctx)
		if cred != nil || !errors.Is(err, context.Canceled) {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil and context.Canceled", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
	})

	t.Run("redeemed credential keeping auth_code and auth_response_uri is saved", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
			AuthCode:        "c1",
			AuthResponseURI: "https://app.example/cb?code=c1",
			AccessToken:     "at-1",
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if err != nil || accessToken(cred) != "at-1" {
			t.Fatalf("GetAuthCredential() = %s, %v, want at-1, nil", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 1 {
			t.Errorf("service saves = %d, want 1", saves)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "at-1" {
			t.Errorf("service holds %s, want at-1", accessToken(got))
		}
	})

	t.Run("mismatched state in auth_response_uri discards with zero HTTP requests", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		reqCfg, err := authhandler.GenerateAuthRequest(cfg)
		if err != nil {
			t.Fatalf("GenerateAuthRequest() error = %v", err)
		}
		resp := map[string]any{
			"authType": "oauth2",
			"oauth2": map[string]any{
				"authResponseUri": "https://app.example/cb?code=spent&state=evil",
			},
		}
		if _, err := authhandler.StoreAuthResponse(ctx.State(), reqCfg, resp); err != nil {
			t.Fatalf("StoreAuthResponse() error = %v", err)
		}

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if n := len(ts.seen()); n != 0 {
			t.Errorf("token requests = %d, want 0", n)
		}
	})

	t.Run("malformed auth_response_uri discards with zero HTTP requests", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{
			AuthResponseURI: "http://[::1/bad",
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if n := len(ts.seen()); n != 0 {
			t.Errorf("token requests = %d, want 0", n)
		}
	})

	t.Run("failing session state Get returns error wrapping sentinel", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		errStateRead := errors.New("state backend down")
		ctx.state = failingGetState{err: errStateRead}

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || !errors.Is(err, errStateRead) {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil and errStateRead", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
	})

	t.Run("malformed map in temp key returns error even when persistent key has unredeemed code", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		if err := ctx.state.Set(session.KeyPrefixTemp+"key-1", map[string]any{"authType": 12345}); err != nil {
			t.Fatalf("State.Set(temp) error = %v", err)
		}
		if err := ctx.state.Set("key-1", *oauthCred(toolauth.OAuth2Auth{AuthCode: "spent"})); err != nil {
			t.Fatalf("State.Set(key-1) error = %v", err)
		}

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err == nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil and a decode error", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
	})

	t.Run("valid unredeemed map in temp key discards and returns nil", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, `{"error":"invalid_request"}` })
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		if err := ctx.state.Set(session.KeyPrefixTemp+"key-1", map[string]any{
			"authType": "oauth2",
			"oauth2":   map[string]any{"authCode": "spent-map-code"},
		}); err != nil {
			t.Fatalf("State.Set(temp) error = %v", err)
		}

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if n := len(ts.seen()); n != 1 {
			t.Errorf("token requests = %d, want 1", n)
		}
	})

	t.Run("non-empty string in temp key on HTTP basic scheme returns error", func(t *testing.T) {
		cfg := &toolauth.Config{
			AuthScheme:    toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "basic"},
			CredentialKey: "key-1",
		}
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		if err := ctx.state.Set(session.KeyPrefixTemp+"key-1", "bare-token"); err != nil {
			t.Fatalf("State.Set(temp) error = %v", err)
		}
		if err := ctx.state.Set("key-1", *oauthCred(toolauth.OAuth2Auth{AuthCode: "spent"})); err != nil {
			t.Fatalf("State.Set(key-1) error = %v", err)
		}

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err == nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil and an error", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
	})

	t.Run("unredeemed credential pointer in temp key discards and returns nil", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, `{"error":"invalid_request"}` })
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		if err := ctx.state.Set(session.KeyPrefixTemp+"key-1", oauthCred(toolauth.OAuth2Auth{AuthCode: "spent-ptr"})); err != nil {
			t.Fatalf("State.Set(temp) error = %v", err)
		}

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if n := len(ts.seen()); n != 1 {
			t.Errorf("token requests = %d, want 1", n)
		}
	})

	t.Run("empty string in temp key falls through to unredeemed code in persistent key", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, `{"error":"invalid_request"}` })
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		if err := ctx.state.Set(session.KeyPrefixTemp+"key-1", ""); err != nil {
			t.Fatalf("State.Set(temp) error = %v", err)
		}
		if err := ctx.state.Set("key-1", *oauthCred(toolauth.OAuth2Auth{AuthCode: "spent-persistent"})); err != nil {
			t.Fatalf("State.Set(key-1) error = %v", err)
		}

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if n := len(ts.seen()); n != 1 {
			t.Errorf("token requests = %d, want 1", n)
		}
	})

	t.Run("unredeemed code under bare state key discards and returns nil", func(t *testing.T) {
		ts := newTokenServer(t)
		ts.set(func(s *tokenServer) { s.status, s.body = http.StatusBadRequest, `{"error":"invalid_request"}` })
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		ctx := newToolContext(t, svc)
		if err := ctx.state.Set("key-1", *oauthCred(toolauth.OAuth2Auth{AuthCode: "spent-bare"})); err != nil {
			t.Fatalf("State.Set(key-1) error = %v", err)
		}

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if n := len(ts.seen()); n != 1 {
			t.Errorf("token requests = %d, want 1", n)
		}
	})
}

// Fails if a stored credential holding an unredeemed authorization code shadows
// a fresh auth response or prevents re-prompting, or if a stored credential
// that already has an access token is ignored.
func TestGetAuthCredential_StoredUnredeemedAuthCodeIgnored(t *testing.T) {
	t.Run("oauth2 stored auth_code ignored for fresh auth response", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1", AuthCode: "spent",
		}))
		ctx := newToolContext(t, svc)
		putAuthResponse(t, ctx, *oauthCred(toolauth.OAuth2Auth{AuthCode: "fresh"}))

		cred, err := newManager(t, cfg).GetAuthCredential(ctx)
		if err != nil || accessToken(cred) != "cc-access" {
			t.Fatalf("GetAuthCredential() = %s, %v, want cc-access, nil", accessToken(cred), err)
		}
		reqs := ts.seen()
		if len(reqs) != 1 || reqs[0].form.Get("code") != "fresh" {
			t.Errorf("token requests = %+v, want 1 request with code=fresh", reqs)
		}
		if got := svc.stored(t, cfg); accessToken(got) != "cc-access" {
			t.Errorf("service holds %s, want cc-access", accessToken(got))
		}
	})

	t.Run("oidc stored auth_response_uri ignored when no auth response returns nil", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := oidcCodeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oidcCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AuthResponseURI: "https://app.example/cb?code=spent",
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(newToolContext(t, svc))
		if cred != nil || err != nil {
			t.Fatalf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(cred), err)
		}
		if n := len(ts.seen()); n != 0 {
			t.Errorf("token requests = %d, want 0", n)
		}
	})

	t.Run("stored credential with access_token and auth_code is kept", func(t *testing.T) {
		ts := newTokenServer(t)
		cfg := codeConfig(ts.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID: "client-1", ClientSecret: "secret-1",
			AccessToken: "svc-access", AuthCode: "old-code",
		}))

		cred, err := newManager(t, cfg).GetAuthCredential(newToolContext(t, svc))
		if err != nil || accessToken(cred) != "svc-access" {
			t.Fatalf("GetAuthCredential() = %s, %v, want svc-access, nil", accessToken(cred), err)
		}
		if n := len(ts.seen()); n != 0 {
			t.Errorf("token requests = %d, want 0", n)
		}
	})
}

// Fails if concurrent callers for the same credential key do not serialize
// across revocation and eviction.
func TestGetAuthCredential_ConcurrentRevocationSerializesAndEvicts(t *testing.T) {
	ts := newTokenServer(t)
	release := make(chan struct{})
	ts.set(func(s *tokenServer) {
		s.status = http.StatusBadRequest
		s.body = invalidGrant
		s.release = release
	})
	cfg := codeConfig(ts.URL)
	svc := newFakeService()
	svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
		ClientID: "client-1", ClientSecret: "secret-1",
		AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
	}))
	m := newManager(t, cfg)

	type result struct {
		cred *toolauth.Credential
		err  error
	}
	results := make(chan result, 2)
	started := make(chan struct{})

	go func() {
		cred, err := m.GetAuthCredential(newToolContext(t, svc))
		results <- result{cred: cred, err: err}
	}()
	<-ts.arrived

	go func() {
		close(started)
		cred, err := m.GetAuthCredential(newToolContext(t, svc))
		results <- result{cred: cred, err: err}
	}()
	<-started
	time.Sleep(25 * time.Millisecond)
	close(release)

	for range 2 {
		res := <-results
		if res.cred != nil || res.err != nil {
			t.Errorf("GetAuthCredential() = %s, %v, want nil, nil", accessToken(res.cred), res.err)
		}
	}
	if n := len(ts.seen()); n != 1 {
		t.Errorf("token requests = %d, want 1", n)
	}
	if got := svc.stored(t, cfg); got != nil {
		t.Errorf("service holds %s, want nil", accessToken(got))
	}
	loads, saves := svc.counts()
	if loads != 2 || saves != 1 {
		t.Errorf("service counts = (%d loads, %d saves), want (2, 1)", loads, saves)
	}
}

// When the call's context is canceled while the refresh of the fallback auth
// response is in flight, GetAuthCredential returns the cancellation and no
// credential, and does not save the expired fallback.
func TestGetAuthCredential_CancelDuringFallbackRefresh(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	release := make(chan struct{})
	var tokenRequests atomic.Int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if tokenRequests.Add(1) == 1 {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"invalid_grant"}`))
			return
		}
		cancel()
		// Hold the answer until the test has its result, so the refresh is
		// still in flight when the cancellation lands.
		<-release
	}))
	t.Cleanup(ts.Close)
	t.Cleanup(func() { close(release) })
	cfg := codeConfig(ts.URL)
	svc := newFakeService()
	svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
		ClientID: "client-1", ClientSecret: "secret-1",
		AccessToken: "stale-access", RefreshToken: "revoked-r", ExpiresAt: 1,
	}))
	tctx := newToolContextFrom(t, ctx, svc)
	putAuthResponse(t, tctx, *oauthCred(toolauth.OAuth2Auth{
		AccessToken: "fallback-stale", RefreshToken: "r-other", ExpiresAt: 1,
	}))

	cred, err := newManager(t, cfg).GetAuthCredential(tctx)

	if cred != nil || !errors.Is(err, context.Canceled) {
		t.Errorf("GetAuthCredential() = %q, %v, want no credential and context.Canceled", accessToken(cred), err)
	}
	if got := accessToken(svc.stored(t, cfg)); got == "fallback-stale" {
		t.Errorf("stored access token = %q, want the expired fallback not saved", got)
	}
}
