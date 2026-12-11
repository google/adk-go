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
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool/openapitoolset"
	"google.golang.org/adk/v2/tool/toolauth"
)

// refreshRT1 is the token request refreshing rt1 for client cid:csecret.
const refreshRT1 = "token grant_type=refresh_token&refresh_token=rt1 basic=cid:csecret"

func TestRun_StoresAnswerUnderDerivedKey(t *testing.T) {
	tokenAnswer := map[string]any{"authType": "oauth2", "oauth2": map[string]any{"accessToken": "at1", "refreshToken": "rt1"}}
	wantTokens := toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid", AccessToken: "at1", RefreshToken: "rt1"}}
	tests := []struct {
		name      string
		scheme    toolauth.Scheme
		cred      *toolauth.Credential
		credKey   string
		answerKey string
		answer    any
		wantKey   string
		want      toolauth.Credential
		wantLog   []string
		wantAPI   string // X-API-Key header of the API request, when the scheme is apiKey
	}{
		{
			name: "token answer, CredentialKey my_key", scheme: oauth2Scheme, cred: secretCred("", "", 0), credKey: "my_key",
			answerKey: "temp:my_key", answer: tokenAnswer,
			wantKey: kSecret, want: wantTokens, wantLog: []string{"api Bearer at1"},
		},
		{
			name: "credential_key in the raw credential's Extra", scheme: oauth2Scheme,
			cred:      &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid", ClientSecret: "csecret"}, Extra: map[string]any{"credential_key": "x"}},
			answerKey: "temp:x", answer: tokenAnswer,
			wantKey: kSecret, want: wantTokens, wantLog: []string{"api Bearer at1"},
		},
		{
			name: "credential_key in the scheme's Extra", scheme: func() toolauth.Scheme {
				s := oauth2Scheme
				s.Extra = map[string]any{"credential_key": "x"}
				return s
			}(),
			cred: secretCred("", "", 0), answerKey: "temp:x", answer: tokenAnswer,
			wantKey: kSecret, want: wantTokens, wantLog: []string{"api Bearer at1"},
		},
		{
			name: "apiKey answer without a raw credential", scheme: apiKeyScheme, credKey: "custom",
			answerKey: "temp:custom", answer: map[string]any{"authType": "apiKey", "apiKey": "fromclient"},
			wantKey: kAPIKeyNoCred, want: toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "fromclient"},
			wantLog: []string{"api -"}, wantAPI: "fromclient",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var gotAPIKeys []string
			srv := newHookedCredServer(t, credScript{}, func(s *credServer, w http.ResponseWriter, r *http.Request) bool {
				if r.URL.Path != "/t" {
					gotAPIKeys = append(gotAPIKeys, r.Header.Get("X-API-Key"))
				}
				return false
			})
			rt := newTool(t, openapitoolset.ToolConfig{
				Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/x", Method: "get"}, Operation: map[string]any{},
				AuthScheme: &tc.scheme, AuthCredential: tc.cred, CredentialKey: tc.credKey, AllowPrivateNetworkAccess: true,
			})
			ctx := credCtx(t, srv, credCtxOptions{})
			if err := ctx.State().Set(tc.answerKey, tc.answer); err != nil {
				t.Fatalf("State().Set() error = %v", err)
			}
			got, err := rt.Run(ctx, map[string]any{})
			wantResult(t, got, err, okResult)
			srv.wantLog(t, tc.wantLog...)
			if tc.wantAPI != "" {
				if diff := cmp.Diff([]string{tc.wantAPI}, gotAPIKeys); diff != "" {
					t.Errorf("X-API-Key headers mismatch (-want +got):\n%s", diff)
				}
			}
			wantStored(t, ctx, tc.wantKey, tc.want)
			delta := ctx.Actions().StateDelta
			if _, ok := delta[tc.wantKey]; !ok {
				t.Errorf("StateDelta has no key %q; delta = %v", tc.wantKey, delta)
			}
			for _, k := range []string{"my_key", tc.credKey, "temp:" + tc.wantKey} {
				if k == "" {
					continue
				}
				if _, ok := delta[k]; ok {
					t.Errorf("StateDelta has key %q, want none", k)
				}
			}
			if tc.wantAPI != "" {
				turn2 := nextTurn(t, srv, ctx)
				got2, err2 := rt.Run(turn2, map[string]any{})
				wantResult(t, got2, err2, okResult)
				if diff := cmp.Diff([]string{tc.wantAPI, tc.wantAPI}, gotAPIKeys); diff != "" {
					t.Errorf("turn 2 X-API-Key headers mismatch (-want +got):\n%s", diff)
				}
				wantDelta(t, turn2, nil)
				wantRequested(t, turn2, 0)
			}
		})
	}

	t.Run("authorization code answer is redeemed", func(t *testing.T) {
		srv := newCredServer(t, credScript{token: []tokenReply{{status: http.StatusOK, body: `{"access_token":"at1","refresh_token":"rt1","expires_in":3600}`}}})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		ctx := credCtx(t, srv, credCtxOptions{})
		answer := map[string]any{"authType": "oauth2", "oauth2": map[string]any{"authCode": "code1", "redirectUri": "http://r"}}
		if err := ctx.State().Set(answerKeySecret, answer); err != nil {
			t.Fatalf("State().Set() error = %v", err)
		}
		before := time.Now().Unix()
		got, err := rt.Run(ctx, map[string]any{})
		after := time.Now().Unix()
		wantResult(t, got, err, okResult)
		srv.wantLog(t, "token code=code1&grant_type=authorization_code&redirect_uri=http%3A%2F%2Fr basic=cid:csecret", "api Bearer at1")
		stored, ok := stateValue(t, ctx, kSecret).(toolauth.Credential)
		if !ok || stored.OAuth2 == nil {
			t.Fatalf("State().Get(kSecret) = %v, want a toolauth.Credential with OAuth2", stateValue(t, ctx, kSecret))
		}
		if e := stored.OAuth2.ExpiresAt; e < before+3600 || e > after+3600 {
			t.Errorf("stored ExpiresAt = %d, want between %d and %d", e, before+3600, after+3600)
		}
		stored.OAuth2.ExpiresAt = 0
		wantCred := toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{
			ClientID: "cid", AuthCode: "code1", RedirectURI: "http://r", AccessToken: "at1", RefreshToken: "rt1", ExpiresIn: 3600,
		}}
		if diff := cmp.Diff(wantCred, stored); diff != "" {
			t.Errorf("stored credential mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestRun_ReadsStoredCredentialFirst(t *testing.T) {
	stored := storedCred("at1", "rt1", farFuture)
	snakeCaseMap := map[string]any{"auth_type": "oauth2", "oauth2": map[string]any{
		"client_id": "cid", "client_secret": "csecret", "access_token": "at1", "refresh_token": "rt1",
		"expires_at": float64(farFuture), "token_endpoint_auth_method": "client_secret_basic",
	}}
	planted := map[string]any{"authType": "oauth2", "oauth2": map[string]any{"accessToken": "answer"}}

	t.Run("present", func(t *testing.T) {
		for _, tc := range []struct {
			name  string
			value any
		}{
			{name: "toolauth.Credential value", value: stored},
			{name: "*toolauth.Credential", value: &stored},
			{name: "snake_case credential map", value: snakeCaseMap},
		} {
			t.Run(tc.name, func(t *testing.T) {
				srv := newCredServer(t, credScript{})
				rt := srv.tool(t, oauth2Scheme, secretCred("cfg_at", "", 0))
				ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: tc.value}})
				if err := ctx.State().Set(answerKeySecret, planted); err != nil {
					t.Fatalf("State().Set() error = %v", err)
				}
				got, err := rt.Run(ctx, map[string]any{})
				wantResult(t, got, err, okResult)
				srv.wantLog(t, "api Bearer at1")
				wantDelta(t, ctx, map[string]any{answerKeySecret: planted})
				if n := len(ctx.Actions().RequestedAuthConfigs); n != 0 {
					t.Errorf("RequestedAuthConfigs has %d entries, want 0", n)
				}
			})
		}
	})

	t.Run("read as absent", func(t *testing.T) {
		for _, tc := range []struct {
			name  string
			value any
		}{
			{name: "evicted nil", value: nil},
			{name: "nil *toolauth.Credential", value: (*toolauth.Credential)(nil)},
			{name: "empty map", value: map[string]any{}},
			{name: "empty string", value: ""},
			{name: "zero toolauth.Credential", value: toolauth.Credential{}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				srv := newCredServer(t, credScript{})
				rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
				ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: tc.value}})
				got, err := rt.Run(ctx, map[string]any{})
				wantResult(t, got, err, pendingResult)
				srv.wantLog(t)
				if _, ok := ctx.Actions().RequestedAuthConfigs["call-1"]; !ok || len(ctx.Actions().RequestedAuthConfigs) != 1 {
					t.Errorf("RequestedAuthConfigs = %v, want one entry for call-1", ctx.Actions().RequestedAuthConfigs)
				}
			})
		}
	})

	t.Run("invalid", func(t *testing.T) {
		for _, tc := range []struct {
			name  string
			value any
		}{
			{name: "a string", value: "oops"},
			{name: "credential without authType", value: toolauth.Credential{HTTP: &toolauth.HTTPAuth{Scheme: "bearer", Credentials: toolauth.HTTPCredentials{Token: "oops"}}}},
			{name: "credential with unknown authType", value: &toolauth.Credential{AuthType: "bogus", APIKey: "oops"}},
			{name: "map without authType", value: map[string]any{"oauth2": map[string]any{"access_token": "oops"}}},
			{name: "a number", value: 42},
		} {
			t.Run(tc.name, func(t *testing.T) {
				srv := newCredServer(t, credScript{})
				rt := srv.tool(t, oauth2Scheme, secretCred("cfg_at", "", 0))
				ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: tc.value}})
				got, err := rt.Run(ctx, map[string]any{})
				if !errors.Is(err, openapitoolset.ErrInvalidAuthConfig) {
					t.Fatalf("Run() = %v, %v, want error %v", got, err, openapitoolset.ErrInvalidAuthConfig)
				}
				if strings.Contains(err.Error(), "oops") {
					t.Errorf("Run() error %q quotes the stored value", err)
				}
				srv.wantLog(t)
				wantDelta(t, ctx, nil)
			})
		}
	})

	t.Run("apiKey credential stored without a raw credential", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		rt := newTool(t, openapitoolset.ToolConfig{
			Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/x", Method: "get"}, Operation: map[string]any{},
			AuthScheme: &apiKeyScheme, AllowPrivateNetworkAccess: true,
		})
		ctx := credCtx(t, nil, credCtxOptions{state: map[string]any{kAPIKeyNoCred: toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "k_stored"}}})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, okResult)
		if got := srv.only(t).header.Get("X-API-Key"); got != "k_stored" {
			t.Errorf("header X-API-Key = %q, want %q", got, "k_stored")
		}
		wantDelta(t, ctx, nil)
		if n := len(ctx.Actions().RequestedAuthConfigs); n != 0 {
			t.Errorf("RequestedAuthConfigs has %d entries, want 0", n)
		}
	})
}

func TestRun_RefreshesExpiredStoredCredential(t *testing.T) {
	expired := t0 - 100
	public := &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid"}}
	postRaw := &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid", ClientSecret: "csecret", TokenEndpointAuthMethod: "client_secret_post"}}
	postStored := storedCred("at1", "rt1", expired)
	postStored.OAuth2.TokenEndpointAuthMethod = "client_secret_post"
	tests := []struct {
		name    string
		raw     *toolauth.Credential
		key     string
		seed    toolauth.Credential
		token   string
		wantLog []string
		// want is the credential stored afterwards with ExpiresAt left out;
		// nil when the seed must be left untouched and the delta empty.
		want *toolauth.Credential
	}{
		{
			name: "provider omits the refresh token", raw: secretCred("", "", 0), key: kSecret, seed: storedCred("at1", "rt1", expired),
			token:   `{"access_token":"at2","token_type":"Bearer","expires_in":3600}`,
			wantLog: []string{refreshRT1, "api Bearer at2"},
			want:    &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid", AccessToken: "at2", RefreshToken: "rt1", ExpiresIn: 3600}},
		},
		{
			name: "rotated refresh token", raw: secretCred("", "", 0), key: kSecret, seed: storedCred("at1", "rt1", expired),
			token:   `{"access_token":"at2","refresh_token":"rt2","expires_in":3600}`,
			wantLog: []string{refreshRT1, "api Bearer at2"},
			want:    &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid", AccessToken: "at2", RefreshToken: "rt2", ExpiresIn: 3600}},
		},
		{
			name: "rotation, access token unchanged", raw: secretCred("", "", 0), key: kSecret, seed: storedCred("at1", "rt1", expired),
			token:   `{"access_token":"at1","refresh_token":"rt2","expires_in":3600}`,
			wantLog: []string{refreshRT1, "api Bearer at1"},
			want:    &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid", AccessToken: "at1", RefreshToken: "rt2", ExpiresIn: 3600}},
		},
		{
			name: "neither token moved", raw: secretCred("", "", 0), key: kSecret, seed: storedCred("at1", "rt1", expired),
			token:   `{"access_token":"at1","refresh_token":"rt1","expires_in":3600}`,
			wantLog: []string{refreshRT1, "api Bearer at1"},
		},
		{
			name: "public client", raw: public, key: kPublic, seed: storedCred("at1", "rt1", expired),
			wantLog: []string{"token client_id=cid&grant_type=refresh_token&refresh_token=rt1 auth=none", "api Bearer at2"},
			want:    &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid", AccessToken: "at2", RefreshToken: "rt1", ExpiresIn: 3600}},
		},
		{
			name: "client_secret_post", raw: postRaw, key: kPost, seed: postStored,
			wantLog: []string{"token client_id=cid&client_secret=csecret&grant_type=refresh_token&refresh_token=rt1 auth=none", "api Bearer at2"},
			want:    &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid", AccessToken: "at2", RefreshToken: "rt1", ExpiresIn: 3600, TokenEndpointAuthMethod: "client_secret_post"}},
		},
		{
			name: "no refresh token", raw: secretCred("", "", 0), key: kSecret, seed: storedCred("at1", "", expired),
			wantLog: []string{"api Bearer at1"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var script credScript
			if tc.token != "" {
				script.token = []tokenReply{{status: http.StatusOK, body: tc.token}}
			}
			srv := newCredServer(t, script)
			rt := srv.tool(t, oauth2Scheme, tc.raw)
			ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{tc.key: tc.seed}, now: atT0()})
			before := time.Now().Unix()
			got, err := rt.Run(ctx, map[string]any{})
			after := time.Now().Unix()
			wantResult(t, got, err, okResult)
			srv.wantLog(t, tc.wantLog...)
			if tc.want == nil {
				wantStored(t, ctx, tc.key, tc.seed)
				wantDelta(t, ctx, nil)
				return
			}
			stored, ok := stateValue(t, ctx, tc.key).(toolauth.Credential)
			if !ok || stored.OAuth2 == nil {
				t.Fatalf("State().Get(%q) = %v, want a toolauth.Credential with OAuth2", tc.key, stateValue(t, ctx, tc.key))
			}
			if e := stored.OAuth2.ExpiresAt; e < before+3600 || e > after+3600 {
				t.Errorf("stored ExpiresAt = %d, want between %d and %d", e, before+3600, after+3600)
			}
			o := *stored.OAuth2
			o.ExpiresAt = 0
			stored.OAuth2 = &o
			if diff := cmp.Diff(*tc.want, stored); diff != "" {
				t.Errorf("stored credential mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// leewayRow is one expiry of TestRun_RefreshExpiryLeeway.
type leewayRow struct {
	name                 string
	expiresAt, expiresIn int64
	noRefreshToken       bool
	halfSecond           bool
	wantRefresh          bool
}

func TestRun_RefreshExpiryLeeway(t *testing.T) {
	rows := []leewayRow{
		{name: "ExpiresAt T0-1", expiresAt: t0 - 1, wantRefresh: true},
		{name: "ExpiresAt T0+59", expiresAt: t0 + 59, wantRefresh: true},
		{name: "ExpiresAt T0+60", expiresAt: t0 + 60},
		{name: "ExpiresAt T0+61", expiresAt: t0 + 61},
		{name: "ExpiresAt 1, the forced value", expiresAt: 1, wantRefresh: true},
		{name: "ExpiresIn 30", expiresIn: 30, halfSecond: true, wantRefresh: true},
		{name: "ExpiresIn 60", expiresIn: 60, halfSecond: true, wantRefresh: true},
		{name: "ExpiresIn 61", expiresIn: 61, halfSecond: true},
		{name: "ExpiresIn 3600", expiresIn: 3600, halfSecond: true},
		{name: "neither field set"},
		{name: "expired, no refresh token", expiresAt: t0 - 100, noRefreshToken: true},
	}
	for _, mode := range []string{"stored", "configured"} {
		for _, row := range rows {
			t.Run(mode+"/"+row.name, func(t *testing.T) {
				srv := newCredServer(t, credScript{})
				now := atT0()
				if row.halfSecond {
					now = now.Add(500 * time.Millisecond)
				}
				refreshToken := "rt1"
				if row.noRefreshToken {
					refreshToken = ""
				}
				staleToken := "at1"
				var rt *openapitoolset.RESTAPITool
				var state map[string]any
				if mode == "stored" {
					seed := storedCred("at1", refreshToken, row.expiresAt)
					seed.OAuth2.ExpiresIn = row.expiresIn
					state = map[string]any{kSecret: seed}
					rt = srv.tool(t, oauth2Scheme, secretCred("", "", 0))
				} else {
					staleToken = "cfg_at"
					raw := secretCred("cfg_at", refreshToken, row.expiresAt)
					raw.OAuth2.ExpiresIn = row.expiresIn
					rt = srv.tool(t, oauth2Scheme, raw)
				}
				ctx := credCtx(t, srv, credCtxOptions{state: state, now: now})
				got, err := rt.Run(ctx, map[string]any{})
				wantResult(t, got, err, okResult)
				if row.wantRefresh {
					srv.wantLog(t, "token grant_type=refresh_token&refresh_token=rt1 basic=cid:csecret", "api Bearer at2")
				} else {
					srv.wantLog(t, "api Bearer "+staleToken)
				}
			})
		}
	}
}

func TestRun_FailedRefreshSendsStaleTokenOnce(t *testing.T) {
	replies := []struct {
		name  string
		reply tokenReply
	}{
		{name: "HTTP 400", reply: tokenReply{status: http.StatusBadRequest, body: `{"error":"invalid_grant"}`}},
		{name: "HTTP 500 with an empty body", reply: tokenReply{status: http.StatusInternalServerError}},
		{name: "HTTP 200 HTML", reply: tokenReply{status: http.StatusOK, contentType: "text/html", body: "<html>sorry</html>"}},
		{name: "HTTP 200 without access_token", reply: tokenReply{status: http.StatusOK, body: `{"note":"no token"}`}},
		{name: "connection closed", reply: tokenReply{hangup: true}},
	}
	for _, mode := range []string{"stored", "configured"} {
		for _, r := range replies {
			t.Run(mode+"/"+r.name, func(t *testing.T) {
				srv := newCredServer(t, credScript{token: []tokenReply{r.reply}})
				seed := storedCred("at1", "rt1", t0-100)
				var rt *openapitoolset.RESTAPITool
				var state map[string]any
				staleToken := "at1"
				if mode == "stored" {
					state = map[string]any{kSecret: seed}
					rt = srv.tool(t, oauth2Scheme, secretCred("", "", 0))
				} else {
					staleToken = "cfg_at"
					rt = srv.tool(t, oauth2Scheme, secretCred("cfg_at", "rt1", t0-100))
				}
				ctx := credCtx(t, srv, credCtxOptions{state: state, now: atT0()})
				got, err := rt.Run(ctx, map[string]any{})
				wantResult(t, got, err, okResult)
				srv.wantLog(t, refreshRT1, "api Bearer "+staleToken)
				wantDelta(t, ctx, nil)
				if mode == "stored" {
					wantStored(t, ctx, kSecret, seed)
				} else {
					wantAbsent(t, ctx, kSecret)
				}
			})
		}
	}
}

func TestRun_RefreshCancelled(t *testing.T) {
	seed := storedCred("at1", "rt1", t0-100)

	t.Run("proactive refresh of the stored credential", func(t *testing.T) {
		srv := newCredServer(t, credScript{blockToken: true})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		base, cancel := context.WithCancel(t.Context())
		defer cancel()
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: seed}, now: atT0(), base: base})
		type result struct {
			got map[string]any
			err error
		}
		done := make(chan result, 1)
		go func() {
			got, err := rt.Run(ctx, map[string]any{})
			done <- result{got, err}
		}()
		select {
		case <-srv.tokenArrived:
		case res := <-done:
			t.Fatalf("Run() = %v, %v before any token request", res.got, res.err)
		}
		cancel()
		res := <-done
		if !errors.Is(res.err, context.Canceled) {
			t.Fatalf("Run() = %v, %v, want error %v", res.got, res.err, context.Canceled)
		}
		srv.wantLog(t, refreshRT1)
		wantStored(t, ctx, kSecret, seed)
		wantDelta(t, ctx, nil)
	})

	t.Run("deadline already passed", func(t *testing.T) {
		srv := newCredServer(t, credScript{})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		base, cancel := context.WithDeadline(t.Context(), time.Now().Add(-time.Second))
		defer cancel()
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: seed}, now: atT0(), base: base})
		got, err := rt.Run(ctx, map[string]any{})
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("Run() = %v, %v, want error %v", got, err, context.DeadlineExceeded)
		}
		for _, line := range srv.log() {
			if strings.HasPrefix(line, "api ") {
				t.Errorf("server saw %q, want no API request", line)
			}
		}
		wantStored(t, ctx, kSecret, seed)
	})
}

func TestRun_RefreshTimeoutFallsBack(t *testing.T) {
	if testing.Short() {
		t.Skip("waits for the 10 s bound of a token request")
	}
	seed := storedCred("at1", "rt1", t0-100)
	srv := newCredServer(t, credScript{blockToken: true})
	rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
	base, cancel := context.WithTimeout(t.Context(), 60*time.Second)
	defer cancel()
	ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: seed}, now: atT0(), base: base})
	start := time.Now()
	got, err := rt.Run(ctx, map[string]any{})
	wantResult(t, got, err, okResult)
	if d := time.Since(start); d > 30*time.Second {
		t.Errorf("Run() took %v, want the 10 s bound of the token request", d)
	}
	srv.wantLog(t, refreshRT1, "api Bearer at1")
	wantStored(t, ctx, kSecret, seed)
}

func TestRun_ExpiredConfiguredCredentialRefreshesEveryCall(t *testing.T) {
	t.Run("two calls refresh twice", func(t *testing.T) {
		srv := newCredServer(t, credScript{})
		rt := srv.tool(t, oauth2Scheme, secretCred("cfg_at", "rt1", t0-100))
		ctx := credCtx(t, srv, credCtxOptions{now: atT0()})
		for range 2 {
			got, err := rt.Run(ctx, map[string]any{})
			wantResult(t, got, err, okResult)
		}
		srv.wantLog(t, refreshRT1, "api Bearer at2", refreshRT1, "api Bearer at2")
		wantDelta(t, ctx, nil)
		wantAbsent(t, ctx, kSecret)
	})

	implicitOnly := toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2, Flows: &toolauth.OAuthFlows{Implicit: &toolauth.OAuthFlow{
		AuthorizationURL: "https://e/a", Scopes: map[string]string{"read": "Read"},
	}}}
	noClientID := &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{
		ClientSecret: "s", AccessToken: "cfg_at", RefreshToken: "rt1", ExpiresAt: t0 - 100,
	}}
	for _, tc := range []struct {
		name   string
		scheme toolauth.Scheme
		cred   *toolauth.Credential
	}{
		{name: "not expired", scheme: oauth2Scheme, cred: secretCred("cfg_at", "rt1", farFuture)},
		{name: "no refresh token", scheme: oauth2Scheme, cred: secretCred("cfg_at", "", t0-100)},
		{name: "scheme declares no token URL", scheme: implicitOnly, cred: secretCred("cfg_at", "rt1", t0-100)},
		{name: "raw credential has no client ID", scheme: oauth2Scheme, cred: noClientID},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := newCredServer(t, credScript{})
			rt := srv.tool(t, tc.scheme, tc.cred)
			ctx := credCtx(t, srv, credCtxOptions{now: atT0()})
			got, err := rt.Run(ctx, map[string]any{})
			wantResult(t, got, err, okResult)
			srv.wantLog(t, "api Bearer cfg_at")
			wantDelta(t, ctx, nil)
		})
	}
}

func TestRun_NilContextRefreshesConfiguredCredential(t *testing.T) {
	srv := newCredServer(t, credScript{})
	scheme := toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2, Flows: &toolauth.OAuthFlows{AuthorizationCode: &toolauth.OAuthFlow{
		AuthorizationURL: "https://e/a", TokenURL: srv.URL + "/t", Scopes: map[string]string{"read": "Read"},
	}}}
	// Expired by the wall clock: a nil context carries no test clock.
	rt := srv.tool(t, scheme, secretCred("cfg_at", "rt1", time.Now().Add(-time.Hour).Unix()))
	var ctx agent.Context
	got, err := rt.Run(ctx, map[string]any{})
	wantResult(t, got, err, okResult)
	srv.wantLog(t, refreshRT1, "api Bearer at2")
}
