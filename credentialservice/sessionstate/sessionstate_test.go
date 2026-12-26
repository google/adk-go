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

package sessionstate_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/credentialservice"
	"google.golang.org/adk/v2/credentialservice/sessionstate"
	icontext "google.golang.org/adk/v2/internal/context"
	icredentialservice "google.golang.org/adk/v2/internal/credentialservice"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

const testApp = "app"

// newSession creates session sessionID of userID in app testApp of svc.
func newSession(t *testing.T, svc session.Service, userID, sessionID string) session.Session {
	t.Helper()
	resp, err := svc.Create(t.Context(), &session.CreateRequest{AppName: testApp, UserID: userID, SessionID: sessionID})
	if err != nil {
		t.Fatalf("Create(%q, %q) error = %v", userID, sessionID, err)
	}
	return resp.Session
}

// getSession reads session sessionID of userID back from svc.
func getSession(t *testing.T, svc session.Service, userID, sessionID string) session.Session {
	t.Helper()
	resp, err := svc.Get(t.Context(), &session.GetRequest{AppName: testApp, UserID: userID, SessionID: sessionID})
	if err != nil {
		t.Fatalf("Get(%q, %q) error = %v", userID, sessionID, err)
	}
	return resp.Session
}

// freshSession returns a new session of a new in-memory session service.
func freshSession(t *testing.T) session.Session {
	t.Helper()
	return newSession(t, session.InMemoryService(), "user", "s1")
}

// callContext returns a context over sess of the kind agent.SaveCredential
// and agent.LoadCredential pass to the service, and the actions whose
// StateDelta records the writes made through it.
func callContext(t *testing.T, sess session.Session) (agent.Context, *session.EventActions) {
	t.Helper()
	actions := &session.EventActions{StateDelta: map[string]any{}}
	ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Session: sess})
	return agent.NewCallbackContext(ic, actions), actions
}

// oauthCredential returns an OAuth2 credential of clientID with an access token.
func oauthCredential(clientID, accessToken string) *toolauth.Credential {
	return &toolauth.Credential{
		AuthType: toolauth.CredentialTypeOAuth2,
		OAuth2:   &toolauth.OAuth2Auth{ClientID: clientID, ClientSecret: "exchanged-secret", AccessToken: accessToken},
	}
}

// keyConfig returns a config stored under key whose exchanged credential is
// exchanged and whose raw credential is raw.
func keyConfig(key string, exchanged, raw *toolauth.Credential) *toolauth.Config {
	return &toolauth.Config{
		AuthScheme:              toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2},
		CredentialKey:           key,
		RawAuthCredential:       raw,
		ExchangedAuthCredential: exchanged,
	}
}

// configuredSecret returns a raw OAuth2 credential with client secret secret.
func configuredSecret(secret string) *toolauth.Credential {
	return &toolauth.Credential{
		AuthType: toolauth.CredentialTypeOAuth2,
		OAuth2:   &toolauth.OAuth2Auth{ClientID: "configured-client", ClientSecret: secret},
	}
}

func save(t *testing.T, ctx context.Context, cfg *toolauth.Config) {
	t.Helper()
	if err := sessionstate.New().SaveCredential(ctx, testApp, "user", cfg); err != nil {
		t.Fatalf("SaveCredential() error = %v", err)
	}
}

func load(t *testing.T, ctx context.Context, cfg *toolauth.Config) *toolauth.Credential {
	t.Helper()
	got, err := sessionstate.New().LoadCredential(ctx, testApp, "user", cfg)
	if err != nil {
		t.Fatalf("LoadCredential() error = %v", err)
	}
	return got
}

// stateValue returns the value under key in the state of ctx.
func stateValue(t *testing.T, ctx agent.Context, key string) any {
	t.Helper()
	v, err := ctx.State().Get(key)
	if err != nil {
		t.Fatalf("State().Get(%q) error = %v", key, err)
	}
	return v
}

// jsonObject returns v encoded as JSON and decoded into a generic object.
func jsonObject(t *testing.T, v any) map[string]any {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("json.Marshal(%T) error = %v", v, err)
	}
	var out map[string]any
	if err := json.Unmarshal(data, &out); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}
	return out
}

// jsonText returns v encoded as JSON.
func jsonText(t *testing.T, v any) string {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("json.Marshal(%T) error = %v", v, err)
	}
	return string(data)
}

func TestSaveStoresCredentialWithoutClientSecret(t *testing.T) {
	ctx, actions := callContext(t, freshSession(t))
	cfg := keyConfig("k1", &toolauth.Credential{
		AuthType: toolauth.CredentialTypeOAuth2,
		OAuth2: &toolauth.OAuth2Auth{
			ClientID:     "exchanged-client",
			ClientSecret: "exchanged-secret",
			AccessToken:  "at-1",
			RefreshToken: "rt-1",
			RedirectURI:  "https://example.com/callback",
		},
	}, nil)

	save(t, ctx, cfg)

	want := map[string]any{
		"authType": "oauth2",
		"oauth2": map[string]any{
			"clientId":                "exchanged-client",
			"redirectUri":             "https://example.com/callback",
			"accessToken":             "at-1",
			"refreshToken":            "rt-1",
			"tokenEndpointAuthMethod": "client_secret_basic",
		},
	}
	if diff := cmp.Diff(want, jsonObject(t, stateValue(t, ctx, "k1"))); diff != "" {
		t.Errorf("state value under k1 as JSON mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(want, jsonObject(t, actions.StateDelta["k1"])); diff != "" {
		t.Errorf("StateDelta[k1] as JSON mismatch (-want +got):\n%s", diff)
	}
}

func TestSavePreservesNonOAuth2Credential(t *testing.T) {
	sess := freshSession(t)
	saveCtx, actions := callContext(t, sess)
	cfg := &toolauth.Config{
		AuthScheme:              toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"},
		CredentialKey:           "k1",
		ExchangedAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "key-1"},
	}

	save(t, saveCtx, cfg)

	wantJSON := map[string]any{
		"authType": "apiKey",
		"apiKey":   "key-1",
	}
	if diff := cmp.Diff(wantJSON, jsonObject(t, stateValue(t, saveCtx, "k1"))); diff != "" {
		t.Errorf("state value under k1 as JSON mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(wantJSON, jsonObject(t, actions.StateDelta["k1"])); diff != "" {
		t.Errorf("StateDelta[k1] as JSON mismatch (-want +got):\n%s", diff)
	}
	loadCtx, _ := callContext(t, sess)
	want := &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "key-1"}
	if diff := cmp.Diff(want, load(t, loadCtx, cfg)); diff != "" {
		t.Errorf("LoadCredential() mismatch (-want +got):\n%s", diff)
	}
}

func TestSaveLeavesCallerCredentialUnchanged(t *testing.T) {
	sess := freshSession(t)
	saveCtx, _ := callContext(t, sess)
	cfg := keyConfig("k1", oauthCredential("exchanged-client", "at-1"), nil)

	save(t, saveCtx, cfg)

	if got := cfg.ExchangedAuthCredential.OAuth2.ClientSecret; got != "exchanged-secret" {
		t.Errorf("caller's ClientSecret after save = %q, want %q", got, "exchanged-secret")
	}
	cfg.ExchangedAuthCredential.OAuth2.AccessToken = "changed"
	loadCtx, _ := callContext(t, sess)
	if got := load(t, loadCtx, cfg); got.OAuth2.AccessToken != "at-1" {
		t.Errorf("loaded AccessToken = %q, want %q", got.OAuth2.AccessToken, "at-1")
	}
}

func TestSaveReplacesOnlyItsKey(t *testing.T) {
	sess := freshSession(t)
	saveCtx, _ := callContext(t, sess)
	save(t, saveCtx, keyConfig("k1", oauthCredential("a1", "at-1"), nil))
	save(t, saveCtx, keyConfig("k2", oauthCredential("b1", "at-1"), nil))
	save(t, saveCtx, keyConfig("k1", oauthCredential("a2", "at-1"), nil))

	loadCtx, _ := callContext(t, sess)
	if got := load(t, loadCtx, keyConfig("k1", nil, nil)); got.OAuth2.ClientID != "a2" {
		t.Errorf("ClientID under k1 = %q, want %q", got.OAuth2.ClientID, "a2")
	}
	if got := load(t, loadCtx, keyConfig("k2", nil, nil)); got.OAuth2.ClientID != "b1" {
		t.Errorf("ClientID under k2 = %q, want %q", got.OAuth2.ClientID, "b1")
	}
}

func TestSaveNilExchangedCredentialWritesNil(t *testing.T) {
	t.Run("over a saved credential", func(t *testing.T) {
		sess := freshSession(t)
		firstCtx, _ := callContext(t, sess)
		save(t, firstCtx, keyConfig("k1", oauthCredential("a1", "at-1"), nil))

		nilCtx, nilActions := callContext(t, sess)
		save(t, nilCtx, keyConfig("k1", nil, nil))

		loadCtx, _ := callContext(t, sess)
		if got := load(t, loadCtx, keyConfig("k1", nil, nil)); got != nil {
			t.Errorf("LoadCredential() = %+v, want nil", got)
		}
		if v := stateValue(t, loadCtx, "k1"); v != nil {
			t.Errorf("state value under k1 = %#v, want untyped nil", v)
		}
		if v, ok := nilActions.StateDelta["k1"]; !ok || v != nil {
			t.Errorf("StateDelta[k1] = %#v, present %t; want untyped nil, present", v, ok)
		}
	})
	t.Run("key never set", func(t *testing.T) {
		ctx, actions := callContext(t, freshSession(t))

		save(t, ctx, keyConfig("k1", nil, nil))

		if diff := cmp.Diff(map[string]any{"k1": nil}, actions.StateDelta); diff != "" {
			t.Errorf("StateDelta mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestLoadReturnsPrivateCopy(t *testing.T) {
	stored := &toolauth.Credential{
		AuthType: toolauth.CredentialTypeOAuth2,
		OAuth2:   &toolauth.OAuth2Auth{ClientID: "c", AccessToken: "at-1"},
	}
	tests := []struct {
		name string
		raw  *toolauth.Credential
		// put writes the stored credential under key "k1" through ctx.
		put func(t *testing.T, ctx agent.Context)
	}{
		{
			name: "saved credential, no raw credential",
			put: func(t *testing.T, ctx agent.Context) {
				save(t, ctx, keyConfig("k1", oauthCredential("c", "at-1"), nil))
			},
		},
		{
			name: "saved credential, raw credential",
			raw:  configuredSecret("configured-secret"),
			put: func(t *testing.T, ctx agent.Context) {
				save(t, ctx, keyConfig("k1", oauthCredential("c", "at-1"), nil))
			},
		},
		{
			name: "pointer another writer stored, raw credential",
			raw:  configuredSecret("configured-secret"),
			put: func(t *testing.T, ctx agent.Context) {
				if err := ctx.State().Set("k1", stored); err != nil {
					t.Fatalf("State().Set() error = %v", err)
				}
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sess := freshSession(t)
			putCtx, _ := callContext(t, sess)
			tt.put(t, putCtx)
			wantJSON := jsonText(t, stateValue(t, putCtx, "k1"))
			cfg := keyConfig("k1", nil, tt.raw)

			firstCtx, _ := callContext(t, sess)
			first := load(t, firstCtx, cfg)
			first.OAuth2.AccessToken = "changed"
			first.OAuth2.ClientSecret = "leak"

			secondCtx, _ := callContext(t, sess)
			if got := load(t, secondCtx, cfg); got.OAuth2.AccessToken != "at-1" {
				t.Errorf("second load AccessToken = %q, want %q", got.OAuth2.AccessToken, "at-1")
			}
			if got := jsonText(t, stateValue(t, secondCtx, "k1")); got != wantJSON {
				t.Errorf("state value under k1 = %s, want %s", got, wantJSON)
			}
			if stored.OAuth2.AccessToken != "at-1" {
				t.Errorf("stored pointer AccessToken = %q, want %q", stored.OAuth2.AccessToken, "at-1")
			}
		})
	}
}

func TestLoadRestoresOnlyConfiguredSecret(t *testing.T) {
	storedOAuth2 := func() *toolauth.Credential {
		return &toolauth.Credential{
			AuthType: toolauth.CredentialTypeOAuth2,
			OAuth2: &toolauth.OAuth2Auth{
				ClientID:     "stored-client",
				ClientSecret: "stored-secret",
				RedirectURI:  "https://example.com/callback",
				AccessToken:  "at-1",
				RefreshToken: "rt-1",
			},
		}
	}
	withSecret := func(secret string) *toolauth.Credential {
		c := storedOAuth2()
		c.OAuth2.ClientSecret = secret
		return c
	}
	tests := []struct {
		name   string
		stored *toolauth.Credential
		raw    *toolauth.Credential
		want   *toolauth.Credential
	}{
		{
			name:   "configured secret replaces stored secret",
			stored: storedOAuth2(),
			raw:    configuredSecret("configured-secret"),
			want:   withSecret("configured-secret"),
		},
		{
			name:   "empty configured secret replaces stored secret",
			stored: storedOAuth2(),
			raw:    configuredSecret(""),
			want:   withSecret(""),
		},
		{
			name:   "no raw credential",
			stored: storedOAuth2(),
			want:   storedOAuth2(),
		},
		{
			name:   "raw credential without OAuth2 part",
			stored: storedOAuth2(),
			raw:    &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "raw-key"},
			want:   storedOAuth2(),
		},
		{
			name:   "stored credential without OAuth2 part",
			stored: &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "key-1"},
			raw:    configuredSecret("configured-secret"),
			want:   &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "key-1"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, _ := callContext(t, freshSession(t))
			if err := ctx.State().Set("k1", tt.stored); err != nil {
				t.Fatalf("State().Set() error = %v", err)
			}

			got := load(t, ctx, keyConfig("k1", nil, tt.raw))

			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("LoadCredential() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestLoadReadsJSONObjectForms(t *testing.T) {
	tests := []struct {
		name   string
		stored map[string]any
		want   *toolauth.Credential
	}{
		{
			name: "snake_case names",
			stored: map[string]any{
				"auth_type": "oauth2",
				"oauth2":    map[string]any{"client_id": "stored-client", "expires_at": float64(1893456000)},
			},
			want: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2:   &toolauth.OAuth2Auth{ClientID: "stored-client", ExpiresAt: 1893456000},
			},
		},
		{
			name: "camelCase names with a float64 number",
			stored: map[string]any{
				"authType": "oauth2",
				"oauth2":   map[string]any{"clientId": "stored-client", "expiresAt": float64(1893456000), "accessToken": "at-1"},
			},
			want: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2:   &toolauth.OAuth2Auth{ClientID: "stored-client", ExpiresAt: 1893456000, AccessToken: "at-1"},
			},
		},
		{
			name: "unknown key kept",
			stored: map[string]any{
				"authType":    "oauth2",
				"oauth2":      map[string]any{"clientId": "stored-client", "expiresAt": float64(1893456000), "accessToken": "at-1"},
				"vendorField": "v",
			},
			want: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2:   &toolauth.OAuth2Auth{ClientID: "stored-client", ExpiresAt: 1893456000, AccessToken: "at-1"},
				Extra:    map[string]any{"vendorField": "v"},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, _ := callContext(t, freshSession(t))
			if err := ctx.State().Set("k1", tt.stored); err != nil {
				t.Fatalf("State().Set() error = %v", err)
			}

			got := load(t, ctx, keyConfig("k1", nil, nil))

			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("LoadCredential() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestLoadInvalidObjectIsError(t *testing.T) {
	tests := []struct {
		name   string
		stored map[string]any
	}{
		{name: "no authType", stored: map[string]any{"oauth2": map[string]any{"clientId": "x"}}},
		{name: "unknown authType", stored: map[string]any{"authType": "nope", "oauth2": map[string]any{"clientSecret": "leak-me"}}},
		{name: "value JSON cannot encode", stored: map[string]any{"authType": "oauth2", "oauth2": map[string]any{"clientId": "x", "bad": make(chan int)}}},
		{name: "empty object", stored: map[string]any{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, _ := callContext(t, freshSession(t))
			if err := ctx.State().Set("k1", tt.stored); err != nil {
				t.Fatalf("State().Set() error = %v", err)
			}

			got, err := sessionstate.New().LoadCredential(ctx, testApp, "user", keyConfig("k1", nil, nil))

			if err == nil || got != nil {
				t.Fatalf("LoadCredential() = %+v, %v; want nil credential and an error", got, err)
			}
			if strings.Contains(err.Error(), "leak-me") {
				t.Errorf("LoadCredential() error %q quotes the stored value", err)
			}
			if diff := cmp.Diff(tt.stored, stateValue(t, ctx, "k1")); diff != "" {
				t.Errorf("state value under k1 changed (-want +got):\n%s", diff)
			}
		})
	}
}

func TestLoadFindsNothing(t *testing.T) {
	tests := []struct {
		name   string
		stored any
	}{
		{name: "untyped nil", stored: nil},
		{name: "nil credential pointer", stored: (*toolauth.Credential)(nil)},
		{name: "nil map", stored: (map[string]any)(nil)},
		{name: "number", stored: 42},
		{name: "list", stored: []any{"x"}},
		{name: "bool", stored: true},
		{name: "token string", stored: "opaque-access-token"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, _ := callContext(t, freshSession(t))
			if err := ctx.State().Set("k1", tt.stored); err != nil {
				t.Fatalf("State().Set() error = %v", err)
			}

			got, err := sessionstate.New().LoadCredential(ctx, testApp, "user", keyConfig("k1", nil, nil))

			if got != nil || err != nil {
				t.Errorf("LoadCredential() = %+v, %v; want nil, nil", got, err)
			}
			if diff := cmp.Diff(tt.stored, stateValue(t, ctx, "k1")); diff != "" {
				t.Errorf("state value under k1 changed (-want +got):\n%s", diff)
			}
		})
	}
	t.Run("key never written", func(t *testing.T) {
		ctx, _ := callContext(t, freshSession(t))

		got, err := sessionstate.New().LoadCredential(ctx, testApp, "user", keyConfig("k1", nil, nil))

		if got != nil || err != nil {
			t.Errorf("LoadCredential() = %+v, %v; want nil, nil", got, err)
		}
		if _, err := ctx.State().Get("k1"); !errors.Is(err, session.ErrStateKeyNotExist) {
			t.Errorf("State().Get(k1) error = %v, want %v", err, session.ErrStateKeyNotExist)
		}
	})
}

func TestScopeIsTheContextSession(t *testing.T) {
	svc := session.InMemoryService()
	s1 := newSession(t, svc, "u1", "s1")
	s2 := newSession(t, svc, "u1", "s2")
	s3 := newSession(t, svc, "u2", "s3")
	cfg := &toolauth.Config{
		AuthScheme:              toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2},
		RawAuthCredential:       configuredSecret("configured-secret"),
		ExchangedAuthCredential: oauthCredential("exchanged-client", "at-1"),
	}
	saveCtx, _ := callContext(t, s1)
	if err := sessionstate.New().SaveCredential(saveCtx, testApp, "u1", cfg); err != nil {
		t.Fatalf("SaveCredential() error = %v", err)
	}

	sameCtx, _ := callContext(t, s1)
	got, err := sessionstate.New().LoadCredential(sameCtx, "other-app", "other-user", cfg)
	if err != nil || got == nil || got.OAuth2.AccessToken != "at-1" {
		t.Errorf("load from the saving session = %+v, %v; want the saved credential", got, err)
	}
	for _, sess := range []session.Session{s2, s3} {
		ctx, _ := callContext(t, sess)
		got, err := sessionstate.New().LoadCredential(ctx, testApp, sess.UserID(), cfg)
		if got != nil || err != nil {
			t.Errorf("load from session %q of user %q = %+v, %v; want nil, nil", sess.ID(), sess.UserID(), got, err)
		}
	}
}

// nilStateContext is a context whose State method returns nil.
type nilStateContext struct{ context.Context }

func (nilStateContext) State() session.State { return nil }

type ctxKey struct{}

func TestNeedsSessionState(t *testing.T) {
	cfg := keyConfig("k1", oauthCredential("c", "at-1"), nil)
	noSessionContext := func(t *testing.T) agent.Context {
		ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
		return agent.NewCallbackContext(ic, nil)
	}
	tests := []struct {
		name string
		ctx  func(t *testing.T) context.Context
	}{
		{name: "bare context", ctx: func(t *testing.T) context.Context { return t.Context() }},
		{name: "value context over an agent context", ctx: func(t *testing.T) context.Context {
			ctx, _ := callContext(t, freshSession(t))
			return context.WithValue(ctx, ctxKey{}, "v")
		}},
		{name: "nil state", ctx: func(t *testing.T) context.Context { return nilStateContext{t.Context()} }},
		{name: "agent context without a session", ctx: func(t *testing.T) context.Context { return noSessionContext(t) }},
	}
	for _, tt := range tests {
		t.Run(tt.name+"/load", func(t *testing.T) {
			got, err := sessionstate.New().LoadCredential(tt.ctx(t), testApp, "user", cfg)
			if err == nil || got != nil {
				t.Errorf("LoadCredential() = %+v, %v; want nil credential and an error", got, err)
			}
		})
		t.Run(tt.name+"/save", func(t *testing.T) {
			if err := sessionstate.New().SaveCredential(tt.ctx(t), testApp, "user", cfg); err == nil {
				t.Errorf("SaveCredential() error = nil, want an error")
			}
		})
	}
	t.Run("save without a session wraps the state error", func(t *testing.T) {
		wantErr := noSessionContext(t).State().Set("k1", "v")

		err := sessionstate.New().SaveCredential(noSessionContext(t), testApp, "user", cfg)

		if err == nil || errors.Unwrap(err) == nil || errors.Unwrap(err).Error() != wantErr.Error() {
			t.Errorf("SaveCredential() error = %v, want one that wraps %q", err, wantErr)
		}
	})
	t.Run("a valid session finds nothing", func(t *testing.T) {
		ctx, _ := callContext(t, freshSession(t))
		got, err := sessionstate.New().LoadCredential(ctx, testApp, "user", cfg)
		if got != nil || err != nil {
			t.Errorf("LoadCredential() = %+v, %v; want nil, nil", got, err)
		}
	})
}

// failingSetSession is a session whose state fails every write with err.
type failingSetSession struct {
	session.Session
	err error
}

func (s failingSetSession) State() session.State {
	return failingSetState{State: s.Session.State(), err: s.err}
}

type failingSetState struct {
	session.State
	err error
}

func (s failingSetState) Set(string, any) error { return s.err }

func TestSaveReturnsStateError(t *testing.T) {
	cfg := keyConfig("k1", oauthCredential("c", "at-1"), nil)
	t.Run("session store fails", func(t *testing.T) {
		errStore := errors.New("store failed")
		ctx, _ := callContext(t, failingSetSession{Session: freshSession(t), err: errStore})

		err := sessionstate.New().SaveCredential(ctx, testApp, "user", cfg)

		if !errors.Is(err, errStore) {
			t.Errorf("SaveCredential() error = %v, want one that wraps %v", err, errStore)
		}
	})
}

// failingGetSession is a session whose state fails every read with err.
type failingGetSession struct {
	session.Session
	err error
}

func (s failingGetSession) State() session.State {
	return failingGetState{State: s.Session.State(), err: s.err}
}

type failingGetState struct {
	session.State
	err error
}

func (s failingGetState) Get(string) (any, error) { return nil, s.err }

func TestLoadReturnsStateReadError(t *testing.T) {
	errStore := errors.New("store failed")
	ctx, _ := callContext(t, failingGetSession{Session: freshSession(t), err: errStore})

	got, err := sessionstate.New().LoadCredential(ctx, testApp, "user", keyConfig("k1", nil, nil))

	if !errors.Is(err, errStore) || got != nil {
		t.Errorf("LoadCredential() = %+v, %v; want nil credential and an error that wraps %v", got, err, errStore)
	}
}

func TestRejectsBadConfig(t *testing.T) {
	badKey := keyConfig("", oauthCredential("c", "at-1"), &toolauth.Credential{
		AuthType: toolauth.CredentialTypeOAuth2,
		OAuth2:   &toolauth.OAuth2Auth{ClientID: "c", Extra: map[string]any{"bad": make(chan int)}},
	})
	if _, err := badKey.Key(); err == nil {
		t.Fatal("Key() of the bad config succeeded; the test needs a config whose Key fails")
	}
	tests := []struct {
		name string
		cfg  *toolauth.Config
	}{
		{name: "nil config"},
		{name: "Key fails", cfg: badKey},
	}
	for _, tt := range tests {
		t.Run(tt.name+"/load", func(t *testing.T) {
			ctx, _ := callContext(t, freshSession(t))
			got, err := sessionstate.New().LoadCredential(ctx, testApp, "user", tt.cfg)
			if err == nil || got != nil {
				t.Errorf("LoadCredential() = %+v, %v; want nil credential and an error", got, err)
			}
		})
		t.Run(tt.name+"/save", func(t *testing.T) {
			ctx, _ := callContext(t, freshSession(t))
			if err := sessionstate.New().SaveCredential(ctx, testApp, "user", tt.cfg); err == nil {
				t.Errorf("SaveCredential() error = nil, want an error")
			}
			for k := range ctx.State().All() {
				t.Errorf("state holds key %q after a failed save, want no keys", k)
			}
		})
	}
}

func TestConcurrentUse(t *testing.T) {
	sess := freshSession(t)
	putCtx, _ := callContext(t, sess)
	save(t, putCtx, keyConfig("k1", oauthCredential("c", "at-1"), nil))
	cfg := keyConfig("k1", nil, configuredSecret("configured-secret"))
	svc := sessionstate.New()

	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			ctx, _ := callContext(t, sess)
			for range 100 {
				got, err := svc.LoadCredential(ctx, testApp, "user", cfg)
				if err != nil || got == nil {
					t.Errorf("LoadCredential() = %+v, %v; want a credential", got, err)
					return
				}
				if got.OAuth2.ClientSecret != "configured-secret" || got.OAuth2.AccessToken != "at-1" {
					t.Errorf("loaded ClientSecret, AccessToken = %q, %q; want %q, %q", got.OAuth2.ClientSecret, got.OAuth2.AccessToken, "configured-secret", "at-1")
				}
			}
			own := keyConfig(fmt.Sprintf("k-%d", i), oauthCredential(fmt.Sprintf("client-%d", i), "at-1"), nil)
			if err := svc.SaveCredential(ctx, testApp, "user", own); err != nil {
				t.Errorf("SaveCredential(k-%d) error = %v", i, err)
			}
		})
	}
	wg.Wait()

	checkCtx, _ := callContext(t, sess)
	for i := range 8 {
		got := load(t, checkCtx, keyConfig(fmt.Sprintf("k-%d", i), nil, nil))
		if want := fmt.Sprintf("client-%d", i); got == nil || got.OAuth2.ClientID != want {
			t.Errorf("credential under k-%d = %+v, want client %q", i, got, want)
		}
	}
}

func TestExplicitScopedKeys(t *testing.T) {
	t.Run("rejects app and user prefixes", func(t *testing.T) {
		for _, key := range []string{"app:github", "user:github"} {
			t.Run(key, func(t *testing.T) {
				svc := session.InMemoryService()
				s1 := newSession(t, svc, "u1", "s1")
				cfg := keyConfig(key, oauthCredential("c", "at-1"), nil)
				ctx, actions := callContext(t, s1)
				cs := sessionstate.New()

				if err := cs.SaveCredential(ctx, "app", "u1", cfg); err == nil {
					t.Errorf("SaveCredential(%q) error = nil, want error", key)
				}
				if len(actions.StateDelta) != 0 {
					t.Errorf("SaveCredential(%q) wrote state delta %v, want empty", key, actions.StateDelta)
				}
				if got, err := cs.LoadCredential(ctx, "app", "u1", cfg); err == nil || got != nil {
					t.Errorf("LoadCredential(%q) = (%+v, %v), want (nil, error)", key, got, err)
				}
			})
		}
	})

	t.Run("allows temp and unprefixed keys within one session", func(t *testing.T) {
		for _, key := range []string{"temp:github", "github"} {
			t.Run(key, func(t *testing.T) {
				svc := session.InMemoryService()
				s1 := newSession(t, svc, "u1", "s1")
				newSession(t, svc, "u1", "s2")
				newSession(t, svc, "u2", "s3")
				cfg := keyConfig(key, oauthCredential("c", "at-1"), nil)
				ctx, actions := callContext(t, s1)
				save(t, ctx, cfg)
				ev := session.NewEvent(t.Context(), "inv")
				ev.Actions.StateDelta = actions.StateDelta
				if err := svc.AppendEvent(t.Context(), s1, ev); err != nil {
					t.Fatalf("AppendEvent() error = %v", err)
				}

				sameUserCtx, _ := callContext(t, getSession(t, svc, "u1", "s2"))
				otherUserCtx, _ := callContext(t, getSession(t, svc, "u2", "s3"))
				if got := load(t, sameUserCtx, cfg); got != nil {
					t.Errorf("found through another session of the same user = %+v, want nil", got)
				}
				if got := load(t, otherUserCtx, cfg); got != nil {
					t.Errorf("found through a session of another user = %+v, want nil", got)
				}
			})
		}
	})
}

// derivingService hands each call to inner through a context derived from the
// one it gets, as a service that adds a deadline or a trace span does.
type derivingService struct{ inner credentialservice.Service }

func (s derivingService) LoadCredential(ctx context.Context, appName, userID string, config *toolauth.Config) (*toolauth.Credential, error) {
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	return s.inner.LoadCredential(ctx, appName, userID, config)
}

func (s derivingService) SaveCredential(ctx context.Context, appName, userID string, config *toolauth.Config) error {
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	return s.inner.SaveCredential(ctx, appName, userID, config)
}

// A service that wraps the session-state service and derives the context it
// passes on still reaches the session state when a tool or callback uses it
// through agent.SaveCredential and agent.LoadCredential.
func TestWrappedServiceThatDerivesTheContext(t *testing.T) {
	actions := &session.EventActions{StateDelta: map[string]any{}}
	ic := icontext.NewInvocationContext(
		icredentialservice.WithService(t.Context(), derivingService{inner: sessionstate.New()}),
		icontext.InvocationContextParams{Session: freshSession(t)},
	)
	ctx := agent.NewCallbackContext(ic, actions)
	cfg := keyConfig("k1", nil, nil)

	if err := agent.SaveCredential(ctx, cfg, oauthCredential("client-1", "at-1")); err != nil {
		t.Fatalf("SaveCredential() error = %v", err)
	}
	got, err := agent.LoadCredential(ctx, cfg)
	if err != nil {
		t.Fatalf("LoadCredential() error = %v", err)
	}
	if got == nil || got.OAuth2 == nil || got.OAuth2.AccessToken != "at-1" {
		t.Errorf("LoadCredential() = %+v, want access token at-1", got)
	}
}
