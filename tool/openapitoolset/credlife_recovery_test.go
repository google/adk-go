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
	"maps"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/openapitoolset"
	"google.golang.org/adk/v2/tool/toolauth"
)

// statusErr is the error map of a response the tool reports as it is.
func statusErr(toolName string, code int, body string) map[string]any {
	return execErr(toolName, fmt.Sprintf("Status Code: %d, %s", code, body))
}

// reauthLimitErr is the error map of a 401 after the user already
// re-authorized the credential.
func reauthLimitErr(toolName string, code int, body string) map[string]any {
	return map[string]any{"error": fmt.Sprintf("Tool %s execution failed. The user already re-authorized this connection and the API still rejected the credential, so retrying will not help. Report this to the user and suggest checking the application's access or permission settings. Status Code: %d, %s", toolName, code, body)}
}

// unauthorized is a 401 reply without a challenge.
func unauthorized(body string) apiReply { return apiReply{status: http.StatusUnauthorized, body: body} }

// tokenBody is a token endpoint answer with the given tokens; an empty
// refresh token is left out.
func tokenBody(at, rt string) tokenReply {
	body := `{"access_token":"` + at + `","token_type":"Bearer","expires_in":3600`
	if rt != "" {
		body += `,"refresh_token":"` + rt + `"`
	}
	return tokenReply{status: http.StatusOK, body: body + "}"}
}

// userAnswer is the client's answer to a credential request carrying
// access token at.
func userAnswer(at string) map[string]any {
	return map[string]any{"authType": "oauth2", "oauth2": map[string]any{"accessToken": at}}
}

// wantRequested fails t unless the call requested n credentials.
func wantRequested(t *testing.T, ctx agent.Context, n int) {
	t.Helper()
	if got := len(ctx.Actions().RequestedAuthConfigs); got != n {
		t.Errorf("RequestedAuthConfigs has %d entries, want %d: %v", got, n, ctx.Actions().RequestedAuthConfigs)
	}
}

// wantBudget fails t unless key holds want; want -1 means not set.
func wantBudget(t *testing.T, ctx agent.Context, key string, want int) {
	t.Helper()
	got, ok := budget(t, ctx, key)
	if want < 0 {
		if ok {
			t.Errorf("State().Get(%q) = %d, want not set", key, got)
		}
		return
	}
	if !ok || got != want {
		t.Errorf("State().Get(%q) = %d (set %t), want %d", key, got, ok, want)
	}
}

// wantClaim fails t unless the claim key of storeKey holds want.
func wantClaim(t *testing.T, ctx agent.Context, storeKey string, want bool) {
	t.Helper()
	if got := stateValue(t, ctx, claimKey(storeKey)); got != want {
		t.Errorf("State().Get(%q) = %v, want %v", claimKey(storeKey), got, want)
	}
}

// wantAccessToken fails t unless the credential stored under key holds
// access token at and refresh token rt.
func wantAccessToken(t *testing.T, ctx agent.Context, key, at, rt string) {
	t.Helper()
	c, ok := stateValue(t, ctx, key).(toolauth.Credential)
	if !ok || c.OAuth2 == nil {
		t.Fatalf("State().Get(%q) = %v, want a toolauth.Credential with OAuth2", key, stateValue(t, ctx, key))
	}
	if c.OAuth2.AccessToken != at || c.OAuth2.RefreshToken != rt {
		t.Errorf("stored tokens = %q, %q, want %q, %q", c.OAuth2.AccessToken, c.OAuth2.RefreshToken, at, rt)
	}
}

// nextTurn returns the context of call-1 in a new invocation of a session
// whose state is prev's session state without its "temp:" keys, as the next
// turn of a conversation sees it.
func nextTurn(t *testing.T, s *credServer, prev agent.Context) agent.Context {
	t.Helper()
	state := map[string]any{}
	for k, v := range prev.State().All() {
		if !strings.HasPrefix(k, "temp:") {
			state[k] = v
		}
	}
	return credCtx(t, s, credCtxOptions{state: state})
}

// newHookedCredServer is newCredServer whose requests go to hook first; hook
// answers a request itself by returning true.
func newHookedCredServer(t *testing.T, script credScript, hook func(s *credServer, w http.ResponseWriter, r *http.Request) bool) *credServer {
	t.Helper()
	s := &credServer{script: script, tokenArrived: make(chan struct{}, 64), release: make(chan struct{})}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if hook(s, w, r) {
			return
		}
		s.serve(w, r)
	}))
	t.Cleanup(func() {
		s.releaseTokens()
		s.Close()
	})
	return s
}

// note appends line to s's request log.
func (s *credServer) note(line string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.events = append(s.events, line)
}

// counts returns how many API and token requests s logged.
func (s *credServer) counts() (api, token int) {
	for _, e := range s.log() {
		if strings.HasPrefix(e, "api ") {
			api++
		} else {
			token++
		}
	}
	return api, token
}

func TestRun_401Challenge(t *testing.T) {
	tests := []struct {
		name      string
		status    int
		challenge []string
		recovers  bool
	}{
		{name: "401 without a challenge", status: 401, recovers: true},
		{name: "invalid_token", status: 401, challenge: []string{`Bearer error="invalid_token"`}, recovers: true},
		{name: "invalid_token in another case", status: 401, challenge: []string{`Bearer ERROR="Invalid_Token"`}, recovers: true},
		{name: "invalid_token in the second header value", status: 401, challenge: []string{`Bearer realm="a"`, `Bearer error="invalid_token"`}, recovers: true},
		{name: "insufficient_scope", status: 401, challenge: []string{`Bearer error="insufficient_scope"`}},
		{name: "Basic challenge", status: 401, challenge: []string{`Basic realm="x"`}},
		{name: "403 without a challenge", status: 403},
		{name: "403 with invalid_token", status: 403, challenge: []string{`Bearer error="invalid_token"`}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			first := true
			srv := newHookedCredServer(t, credScript{}, func(s *credServer, w http.ResponseWriter, r *http.Request) bool {
				if r.URL.Path == "/t" || !first {
					return false
				}
				first = false
				s.note("api " + r.Header.Get("Authorization"))
				for _, c := range tc.challenge {
					w.Header().Add("WWW-Authenticate", c)
				}
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, "no")
				return true
			})
			rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
			ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: storedCred("at1", "rt1", farFuture)}})
			got, err := rt.Run(ctx, map[string]any{})
			if tc.recovers {
				wantResult(t, got, err, okResult)
				srv.wantLog(t, "api Bearer at1", refreshRT1, "api Bearer at2")
				return
			}
			wantResult(t, got, err, statusErr("x", tc.status, "no"))
			srv.wantLog(t, "api Bearer at1")
			wantDelta(t, ctx, nil)
		})
	}
}

func TestRun_Non401RefillsBudgets(t *testing.T) {
	spent := map[string]any{kSecret: storedCred("at1", "rt1", farFuture), reauthBudgetKey(kSecret): 1, refreshBudgetKey(kSecret): 1}
	for _, tc := range []struct {
		name  string
		reply apiReply
		want  map[string]any
	}{
		{name: "200 JSON", reply: apiReply{status: 200, body: `{"ok":true}`}, want: okResult},
		{name: "200 not JSON", reply: apiReply{status: 200, body: "hello"}, want: map[string]any{"text": "hello"}},
		{name: "204", reply: apiReply{status: 204}, want: map[string]any{"text": ""}},
		{name: "302", reply: apiReply{status: 302, body: "moved"}, want: statusErr("x", 302, "moved")},
		{name: "400", reply: apiReply{status: 400, body: "bad"}, want: statusErr("x", 400, "bad")},
		{name: "403", reply: apiReply{status: 403, body: "bad"}, want: statusErr("x", 403, "bad")},
		{name: "404", reply: apiReply{status: 404, body: "bad"}, want: statusErr("x", 404, "bad")},
		{name: "500", reply: apiReply{status: 500, body: "bad"}, want: statusErr("x", 500, "bad")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := newCredServer(t, credScript{api: []apiReply{tc.reply}})
			rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
			ctx := credCtx(t, srv, credCtxOptions{state: spent})
			got, err := rt.Run(ctx, map[string]any{})
			wantResult(t, got, err, tc.want)
			wantDelta(t, ctx, map[string]any{reauthBudgetKey(kSecret): 0, refreshBudgetKey(kSecret): 0})
		})
	}

	t.Run("budgets as float64 from a JSON-backed store", func(t *testing.T) {
		srv := newCredServer(t, credScript{})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{
			kSecret: storedCred("at1", "rt1", farFuture), reauthBudgetKey(kSecret): float64(1), refreshBudgetKey(kSecret): float64(1),
		}})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, okResult)
		wantDelta(t, ctx, map[string]any{reauthBudgetKey(kSecret): 0, refreshBudgetKey(kSecret): 0})
	})

	for _, tc := range []struct {
		name  string
		state map[string]any
	}{
		{name: "budgets not set", state: map[string]any{kSecret: storedCred("at1", "rt1", farFuture)}},
		{name: "budgets at 0", state: map[string]any{kSecret: storedCred("at1", "rt1", farFuture), reauthBudgetKey(kSecret): 0, refreshBudgetKey(kSecret): 0}},
	} {
		t.Run(tc.name+" are not written", func(t *testing.T) {
			srv := newCredServer(t, credScript{})
			rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
			ctx := credCtx(t, srv, credCtxOptions{state: tc.state})
			got, err := rt.Run(ctx, map[string]any{})
			wantResult(t, got, err, okResult)
			wantDelta(t, ctx, nil)
		})
	}

	t.Run("a 401 does not refill", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{
			kSecret: storedCred("at1", "", farFuture), reauthBudgetKey(kSecret): 1, refreshBudgetKey(kSecret): 1,
		}})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, reauthLimitErr("x", 401, "no"))
		wantBudget(t, ctx, reauthBudgetKey(kSecret), 1)
		wantBudget(t, ctx, refreshBudgetKey(kSecret), 1)
	})

	t.Run("a client timeout does not refill", func(t *testing.T) {
		srv := newHookedCredServer(t, credScript{}, func(_ *credServer, _ http.ResponseWriter, r *http.Request) bool {
			<-r.Context().Done()
			return true
		})
		rt := newTool(t, openapitoolset.ToolConfig{
			Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/x", Method: "get"}, Operation: map[string]any{},
			AuthScheme: &oauth2Scheme, AuthCredential: secretCred("", "", 0), HTTPClient: &http.Client{Timeout: 50 * time.Millisecond},
			AllowPrivateNetworkAccess: true,
		})
		ctx := credCtx(t, srv, credCtxOptions{state: spent})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, execErr("x", "Request timed out (ReadTimeout)."))
		wantDelta(t, ctx, nil)
	})
}

func TestRun_ReactiveRefreshOn401(t *testing.T) {
	tests := []struct {
		name        string
		stored      toolauth.Credential
		state       map[string]any
		api         []apiReply
		token       []tokenReply
		wantLog     []string
		want        map[string]any
		wantAT      string // access token stored under kSecret; "" means nil (evicted)
		wantRT      string
		wantRefresh int
		wantReauth  int
		wantAsked   int
	}{
		{
			name: "refresh, retry succeeds", stored: storedCred("at1", "rt1", farFuture),
			api: []apiReply{unauthorized("no")}, token: []tokenReply{tokenBody("at3", "")},
			wantLog: []string{"api Bearer at1", refreshRT1, "api Bearer at3"}, want: okResult,
			wantAT: "at3", wantRT: "rt1", wantRefresh: 0, wantReauth: -1,
		},
		{
			name: "retry gets 401 too", stored: storedCred("at1", "rt1", farFuture),
			api: []apiReply{unauthorized("no"), unauthorized("no")}, token: []tokenReply{tokenBody("at3", "")},
			wantLog: []string{"api Bearer at1", refreshRT1, "api Bearer at3"}, want: statusErr("x", 401, "no"),
			wantAT: "at3", wantRT: "rt1", wantRefresh: 1, wantReauth: -1,
		},
		{
			name: "refresh budget spent", stored: storedCred("at1", "rt1", farFuture), state: map[string]any{refreshBudgetKey(kSecret): 1},
			api:     []apiReply{unauthorized("no")},
			wantLog: []string{"api Bearer at1"}, want: statusErr("x", 401, "no"),
			wantAT: "at1", wantRT: "rt1", wantRefresh: 1, wantReauth: -1,
		},
		{
			name: "refresh returns the same access token", stored: storedCred("at1", "rt1", farFuture),
			api: []apiReply{unauthorized("no")}, token: []tokenReply{tokenBody("at1", "rt1")},
			wantLog: []string{"api Bearer at1", refreshRT1}, want: pendingResult,
			wantRefresh: -1, wantReauth: 1, wantAsked: 1,
		},
		{
			name: "refresh rotates only the refresh token", stored: storedCred("at1", "rt1", farFuture),
			api: []apiReply{unauthorized("no")}, token: []tokenReply{tokenBody("at1", "rt2")},
			wantLog: []string{"api Bearer at1", refreshRT1}, want: pendingResult,
			wantRefresh: 1, wantReauth: 1, wantAsked: 1,
		},
		{
			name: "refresh fails", stored: storedCred("at1", "rt1", farFuture),
			api: []apiReply{unauthorized("no")}, token: []tokenReply{{status: 400, body: `{"error":"invalid_grant"}`}},
			wantLog: []string{"api Bearer at1", refreshRT1}, want: pendingResult,
			wantRefresh: -1, wantReauth: 1, wantAsked: 1,
		},
		{
			name: "spent refresh budget, stored credential has no refresh token", stored: storedCred("at1", "", farFuture),
			state:   map[string]any{refreshBudgetKey(kSecret): 1},
			api:     []apiReply{unauthorized("no")},
			wantLog: []string{"api Bearer at1"}, want: pendingResult,
			wantRefresh: 1, wantReauth: 1, wantAsked: 1,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newCredServer(t, credScript{api: tc.api, token: tc.token})
			rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
			state := map[string]any{kSecret: tc.stored}
			maps.Copy(state, tc.state)
			ctx := credCtx(t, srv, credCtxOptions{state: state})
			got, err := rt.Run(ctx, map[string]any{})
			wantResult(t, got, err, tc.want)
			srv.wantLog(t, tc.wantLog...)
			if tc.wantAT == "" {
				if v := stateValue(t, ctx, kSecret); v != nil {
					t.Errorf("State().Get(kSecret) = %v, want nil", v)
				}
			} else {
				wantAccessToken(t, ctx, kSecret, tc.wantAT, tc.wantRT)
			}
			wantBudget(t, ctx, refreshBudgetKey(kSecret), tc.wantRefresh)
			wantBudget(t, ctx, reauthBudgetKey(kSecret), tc.wantReauth)
			wantRequested(t, ctx, tc.wantAsked)
			wantClaim(t, ctx, kSecret, false)
		})
	}
}

func TestRun_ReactiveRefreshCancelled(t *testing.T) {
	srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}, blockToken: true})
	rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
	base, cancel := context.WithCancel(t.Context())
	defer cancel()
	go func() {
		<-srv.tokenArrived
		cancel()
	}()
	ctx := credCtx(t, srv, credCtxOptions{base: base, state: map[string]any{kSecret: storedCred("at1", "rt1", farFuture)}})
	got, err := rt.Run(ctx, map[string]any{})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Run() = %v, %v, want error %v", got, err, context.Canceled)
	}
	srv.wantLog(t, "api Bearer at1", refreshRT1)
	wantClaim(t, ctx, kSecret, false)
	wantBudget(t, ctx, refreshBudgetKey(kSecret), -1)
	wantBudget(t, ctx, reauthBudgetKey(kSecret), -1)
	wantRequested(t, ctx, 0)
	wantAccessToken(t, ctx, kSecret, "at1", "rt1")
}

func TestRun_Reauthorization(t *testing.T) {
	t.Run("stored credential absent, configured token", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, secretCred("cfg_at", "", 0))
		ctx := credCtx(t, srv, credCtxOptions{})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, pendingResult)
		srv.wantLog(t, "api Bearer cfg_at")
		req, ok := ctx.Actions().RequestedAuthConfigs["call-1"]
		if !ok {
			t.Fatalf("RequestedAuthConfigs = %v, want an entry for call-1", ctx.Actions().RequestedAuthConfigs)
		}
		if diff := cmp.Diff(oauth2Scheme, req.AuthScheme); diff != "" {
			t.Errorf("requested AuthScheme mismatch (-want +got):\n%s", diff)
		}
		if req.RawAuthCredential == nil || req.RawAuthCredential.OAuth2 == nil || req.RawAuthCredential.OAuth2.ClientID != "cid" {
			t.Errorf("requested RawAuthCredential = %+v, want client cid", req.RawAuthCredential)
		}
		wantBudget(t, ctx, reauthBudgetKey(kSecret), 1)
		wantAbsent(t, ctx, kSecret)
		wantClaim(t, ctx, kSecret, false)
	})

	t.Run("stored credential has no refresh token", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: storedCred("at1", "", farFuture)}})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, pendingResult)
		if v := stateValue(t, ctx, kSecret); v != nil {
			t.Errorf("State().Get(kSecret) = %v, want nil", v)
		}
		wantBudget(t, ctx, reauthBudgetKey(kSecret), 1)
		wantRequested(t, ctx, 1)
	})

	t.Run("stored credential absent, configured credential has a refresh token", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, secretCred("cfg_at", "rt1", 0))
		ctx := credCtx(t, srv, credCtxOptions{})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, pendingResult)
		srv.wantLog(t, "api Bearer cfg_at")
		wantBudget(t, ctx, reauthBudgetKey(kSecret), 1)
	})

	t.Run("no configured credential", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, nil)
		stored := toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{AccessToken: "at1"}}
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kNoCred: stored}})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, statusErr("x", 401, "no"))
		srv.wantLog(t, "api Bearer at1")
		wantStored(t, ctx, kNoCred, stored)
		wantBudget(t, ctx, reauthBudgetKey(kNoCred), -1)
		wantRequested(t, ctx, 0)
	})

	t.Run("raw credential has no client ID", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientSecret: "s"}})
		stored := toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{AccessToken: "at1"}}
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kNoClientID: stored}})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, statusErr("x", 401, "no"))
		srv.wantLog(t, "api Bearer at1")
		wantStored(t, ctx, kNoClientID, stored)
		wantBudget(t, ctx, reauthBudgetKey(kNoClientID), -1)
		wantRequested(t, ctx, 0)
		wantClaim(t, ctx, kNoClientID, false)
	})
}

func TestRun_ReauthorizationBudget(t *testing.T) {
	t.Run("budget spent", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized(`{"error":"denied"}`)}})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		stored := storedCred("at1", "", farFuture)
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: stored, reauthBudgetKey(kSecret): 1}})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, map[string]any{"error": `Tool x execution failed. The user already re-authorized this connection and the API still rejected the credential, so retrying will not help. Report this to the user and suggest checking the application's access or permission settings. Status Code: 401, {"error":"denied"}`})
		wantRequested(t, ctx, 0)
		wantStored(t, ctx, kSecret, stored)
		wantBudget(t, ctx, reauthBudgetKey(kSecret), 1)
	})

	t.Run("a hopeless endpoint asks once", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no"), unauthorized("no"), unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, secretCred("cfg_at", "", 0))
		turn1 := credCtx(t, srv, credCtxOptions{})
		got, err := rt.Run(turn1, map[string]any{})
		wantResult(t, got, err, pendingResult)

		turn2 := nextTurn(t, srv, turn1)
		if err := turn2.State().Set(answerKeySecret, userAnswer("at_user")); err != nil {
			t.Fatalf("State().Set() error = %v", err)
		}
		got, err = rt.Run(turn2, map[string]any{})
		wantResult(t, got, err, reauthLimitErr("x", 401, "no"))
		wantRequested(t, turn2, 0)

		turn3 := nextTurn(t, srv, turn2)
		got, err = rt.Run(turn3, map[string]any{})
		wantResult(t, got, err, reauthLimitErr("x", 401, "no"))
		wantRequested(t, turn3, 0)
		srv.wantLog(t, "api Bearer cfg_at", "api Bearer at_user", "api Bearer at_user")
	})

	t.Run("a working call lets a later turn ask again", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no"), {status: 200, body: `{"ok":true}`}, unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, secretCred("cfg_at", "", 0))
		turn1 := credCtx(t, srv, credCtxOptions{})
		got, err := rt.Run(turn1, map[string]any{})
		wantResult(t, got, err, pendingResult)

		turn2 := nextTurn(t, srv, turn1)
		if err := turn2.State().Set(answerKeySecret, userAnswer("at_user")); err != nil {
			t.Fatalf("State().Set() error = %v", err)
		}
		got, err = rt.Run(turn2, map[string]any{})
		wantResult(t, got, err, okResult)
		wantBudget(t, turn2, reauthBudgetKey(kSecret), 0)

		turn3 := nextTurn(t, srv, turn2)
		got, err = rt.Run(turn3, map[string]any{})
		wantResult(t, got, err, pendingResult)
		wantRequested(t, turn3, 1)
	})
}

// The re-authorization-limit error holds the body decoded with the charset its
// Content-Type declares.
func TestRun_ReauthorizationLimitMessageDecodesBody(t *testing.T) {
	// credServer always answers application/json, so the API is a server
	// that sends the charset. The spent budget means no token request.
	api := replyServer(t, http.StatusUnauthorized, "text/plain; charset=iso-8859-1", "acc\xe8s refus\xe9")
	scheme := oauth2Scheme
	rt := newTool(t, openapitoolset.ToolConfig{
		Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: api.URL, Path: "/x", Method: "get"}, Operation: map[string]any{},
		AuthScheme: &scheme, AuthCredential: secretCred("", "", 0), AllowPrivateNetworkAccess: true,
	})
	stored := storedCred("at1", "", farFuture)
	ctx := credCtx(t, nil, credCtxOptions{state: map[string]any{kSecret: stored, reauthBudgetKey(kSecret): 1}})
	got, err := rt.Run(ctx, map[string]any{})
	wantResult(t, got, err, reauthLimitErr("x", 401, "accès refusé"))
	wantRequested(t, ctx, 0)
}

func TestRun_Unrecoverable401(t *testing.T) {
	t.Run("apiKey scheme", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := srv.tool(t, apiKeyScheme, &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "k1"})
		ctx := credCtx(t, srv, credCtxOptions{})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, statusErr("x", 401, "no"))
		srv.wantLog(t, "api -")
		wantDelta(t, ctx, map[string]any{claimKey(kAPIKey): false})
		wantRequested(t, ctx, 0)
	})

	t.Run("http bearer scheme", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := srv.tool(t, toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, &toolauth.Credential{
			AuthType: toolauth.CredentialTypeHTTP, HTTP: &toolauth.HTTPAuth{Scheme: "bearer", Credentials: toolauth.HTTPCredentials{Token: "tok"}},
		})
		ctx := credCtx(t, srv, credCtxOptions{})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, statusErr("x", 401, "no"))
		srv.wantLog(t, "api Bearer tok")
		for k := range ctx.Actions().StateDelta {
			if strings.HasPrefix(k, "_adk_") {
				t.Errorf("StateDelta has budget key %q", k)
			}
		}
		wantRequested(t, ctx, 0)
	})

	t.Run("no scheme", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := newTool(t, openapitoolset.ToolConfig{Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/x", Method: "get"}, Operation: map[string]any{}, AllowPrivateNetworkAccess: true})
		ctx := credCtx(t, srv, credCtxOptions{})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, statusErr("x", 401, "no"))
		srv.wantLog(t, "api -")
		wantDelta(t, ctx, nil)
	})

	t.Run("nil context with a configured OAuth2 token", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, secretCred("cfg_at", "", 0))
		got, err := rt.Run(nil, map[string]any{})
		wantResult(t, got, err, statusErr("x", 401, "no"))
		srv.wantLog(t, "api Bearer cfg_at")
	})
}

func TestRun_ReauthorizationAnswerReplacesConfiguredToken(t *testing.T) {
	t.Run("answer after a re-authorization request", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no"), {status: 200, body: `{"ok":true}`}}})
		rt := srv.tool(t, oauth2Scheme, secretCred("cfg_at", "", 0))
		turn1 := credCtx(t, srv, credCtxOptions{})
		got, err := rt.Run(turn1, map[string]any{})
		wantResult(t, got, err, pendingResult)
		wantBudget(t, turn1, reauthBudgetKey(kSecret), 1)

		turn2 := nextTurn(t, srv, turn1)
		if err := turn2.State().Set(answerKeySecret, userAnswer("at_user")); err != nil {
			t.Fatalf("State().Set() error = %v", err)
		}
		got, err = rt.Run(turn2, map[string]any{})
		wantResult(t, got, err, okResult)
		srv.wantLog(t, "api Bearer cfg_at", "api Bearer at_user")
		wantStored(t, turn2, kSecret, toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid", AccessToken: "at_user"}})
	})

	t.Run("no answer yet", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no"), unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, secretCred("cfg_at", "", 0))
		turn1 := credCtx(t, srv, credCtxOptions{})
		got, err := rt.Run(turn1, map[string]any{})
		wantResult(t, got, err, pendingResult)

		got, err = rt.Run(nextTurn(t, srv, turn1), map[string]any{})
		wantResult(t, got, err, reauthLimitErr("x", 401, "no"))
		srv.wantLog(t, "api Bearer cfg_at", "api Bearer cfg_at")
	})

	t.Run("answer present but nothing was requested", func(t *testing.T) {
		srv := newCredServer(t, credScript{})
		rt := srv.tool(t, oauth2Scheme, secretCred("cfg_at", "", 0))
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{reauthBudgetKey(kSecret): 0}})
		if err := ctx.State().Set(answerKeySecret, userAnswer("at_user")); err != nil {
			t.Fatalf("State().Set() error = %v", err)
		}
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, okResult)
		srv.wantLog(t, "api Bearer cfg_at")
	})
}

func TestRun_RecoveryClaim(t *testing.T) {
	t.Run("claim held", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: storedCred("at1", "rt1", farFuture)}})
		if err := ctx.State().Set(claimKey(kSecret), true); err != nil {
			t.Fatalf("State().Set() error = %v", err)
		}
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, statusErr("x", 401, "no"))
		srv.wantLog(t, "api Bearer at1")
		wantClaim(t, ctx, kSecret, true)
	})

	t.Run("released when the retry errors", func(t *testing.T) {
		nAPI := 0
		srv := newHookedCredServer(t, credScript{
			api:   []apiReply{unauthorized("no"), {}, unauthorized("no")},
			token: []tokenReply{tokenBody("at2", ""), tokenBody("at3", "")},
		}, func(s *credServer, w http.ResponseWriter, r *http.Request) bool {
			if r.URL.Path == "/t" {
				return false
			}
			s.mu.Lock()
			nAPI++
			n := nAPI
			s.mu.Unlock()
			if n != 2 {
				return false
			}
			s.note("api " + r.Header.Get("Authorization") + " cut")
			s.mu.Lock()
			s.nAPI++
			s.mu.Unlock()
			// A body cut short is a read error the client does not retry.
			w.Header().Set("Content-Length", "100")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, "{")
			_ = http.NewResponseController(w).Flush()
			panic(http.ErrAbortHandler)
		})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: storedCred("at1", "rt1", farFuture)}})
		if got, err := rt.Run(ctx, map[string]any{}); err == nil {
			t.Fatalf("Run() = %v, nil, want a transport error", got)
		}
		wantClaim(t, ctx, kSecret, false)

		// With the refresh budget refilled, a later 401 recovers only if the
		// claim was freed.
		if err := ctx.State().Set(refreshBudgetKey(kSecret), 0); err != nil {
			t.Fatalf("State().Set() error = %v", err)
		}
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, okResult)
		srv.wantLog(t,
			"api Bearer at1", refreshRT1, "api Bearer at2 cut",
			"api Bearer at2", "token grant_type=refresh_token&refresh_token=rt1 basic=cid:csecret", "api Bearer at3")
	})

	t.Run("other credential", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}})
		rt := srv.tool(t, oauth2Scheme, &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid2", ClientSecret: "csecret"}})
		other := toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid2", AccessToken: "at1", RefreshToken: "rt1", ExpiresAt: farFuture}}
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kOther: other}})
		if err := ctx.State().Set(claimKey(kSecret), true); err != nil {
			t.Fatalf("State().Set() error = %v", err)
		}
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, okResult)
		srv.wantLog(t, "api Bearer at1", "token grant_type=refresh_token&refresh_token=rt1 basic=cid2:csecret", "api Bearer at2")
	})

	t.Run("claim held during retry", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}, token: []tokenReply{tokenBody("at2", "")}})
		var seen []bool
		rt := newTool(t, openapitoolset.ToolConfig{
			Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/x", Method: "get"}, Operation: map[string]any{},
			AuthScheme: &oauth2Scheme, AuthCredential: secretCred("", "", 0), AllowPrivateNetworkAccess: true,
			HeaderProvider: func(ctx agent.ReadonlyContext) (map[string]string, error) {
				v, err := ctx.ReadonlyState().Get(claimKey(kSecret))
				held := err == nil && v == true
				seen = append(seen, held)
				return nil, nil
			},
		})
		ctx := credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: storedCred("at1", "rt1", farFuture)}})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, okResult)
		if diff := cmp.Diff([]bool{false, true}, seen); diff != "" {
			t.Errorf("claim held during requests mismatch (-want +got):\n%s", diff)
		}
		wantClaim(t, ctx, kSecret, false)
	})
}

// gatedServer answers API requests with Bearer at1 with 401 "no" and others
// with 200 {"ok":true}, and holds every token request until release is
// closed, then answers it with access token at2.
func gatedServer(t *testing.T) *credServer {
	t.Helper()
	return newHookedCredServer(t, credScript{}, func(s *credServer, w http.ResponseWriter, r *http.Request) bool {
		if r.URL.Path == "/t" {
			body, _ := io.ReadAll(r.Body)
			form, _ := url.ParseQuery(string(body))
			s.note("token " + form.Encode())
			s.tokenArrived <- struct{}{}
			select {
			case <-r.Context().Done():
				return true
			case <-s.release:
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, defaultTokenBody)
			return true
		}
		if r.Header.Get("Authorization") != "Bearer at1" {
			return false
		}
		s.note("api Bearer at1")
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, "no")
		return true
	})
}

// fourOpSpec is a specification of four GET operations a to d on baseURL.
func fourOpSpec(baseURL string) map[string]any {
	paths := map[string]any{}
	for _, id := range []string{"a", "b", "c", "d"} {
		paths["/"+id] = map[string]any{"get": map[string]any{"operationId": id, "responses": map[string]any{"200": map[string]any{"description": "ok"}}}}
	}
	return map[string]any{"openapi": "3.0.0", "info": map[string]any{"title": "t", "version": "1"}, "servers": []any{map[string]any{"url": baseURL}}, "paths": paths}
}

// recoveryCall is one concurrent call of a recovery race.
type recoveryCall struct {
	tool *openapitoolset.RESTAPITool
	ctx  agent.Context
}

// raceRecovery runs calls at once against srv. While srv holds the token
// requests, it waits until all but winners of the calls have returned, which
// only callers refused the claim do, and until winners token requests have
// arrived; then it releases the token requests and returns every result by
// call index.
func raceRecovery(t *testing.T, srv *credServer, calls []recoveryCall, winners int) []map[string]any {
	t.Helper()
	type result struct {
		i   int
		got map[string]any
		err error
	}
	done := make(chan result, len(calls))
	var wg sync.WaitGroup
	for i, c := range calls {
		wg.Go(func() {
			got, err := c.tool.Run(c.ctx, map[string]any{})
			done <- result{i, got, err}
		})
	}
	defer wg.Wait()
	defer srv.releaseTokens()
	out := make([]map[string]any, len(calls))
	timeout := time.After(10 * time.Second)
	receive := func(n int) {
		select {
		case r := <-done:
			if r.err != nil {
				t.Fatalf("call %d: Run() error = %v", r.i, r.err)
			}
			out[r.i] = r.got
		case <-timeout:
			t.Fatalf("%d of %d calls returned within 10 s; callers refused the claim must not wait", n, len(calls))
		}
	}
	for n := range len(calls) - winners {
		receive(n)
	}
	for n := range winners {
		select {
		case <-srv.tokenArrived:
		case <-timeout:
			t.Fatalf("%d of %d token requests arrived within 10 s", n, winners)
		}
	}
	srv.releaseTokens()
	for n := len(calls) - winners; n < len(calls); n++ {
		receive(n)
	}
	return out
}

// countResults returns how many results equal okResult and fails t unless
// every other one is the 401 error map naming its call's tool.
func countResults(t *testing.T, calls []recoveryCall, got []map[string]any) int {
	t.Helper()
	ok := 0
	for i, g := range got {
		if cmp.Equal(g, okResult) {
			ok++
			continue
		}
		if diff := cmp.Diff(statusErr(calls[i].tool.Name(), 401, "no"), g); diff != "" {
			t.Errorf("call %d result mismatch (-want +got):\n%s", i, diff)
		}
	}
	return ok
}

func TestRun_ConcurrentRecovery(t *testing.T) {
	stored := map[string]any{kSecret: storedCred("at1", "rt1", farFuture)}
	newSpecToolset := func(t *testing.T, srv *credServer, prefix string) *openapitoolset.Toolset {
		return newToolset(t, openapitoolset.Config{Spec: fourOpSpec(srv.URL), AuthScheme: &oauth2Scheme, AuthCredential: secretCred("", "", 0), ToolNamePrefix: prefix, AllowPrivateNetworkAccess: true})
	}

	t.Run("one winner among sibling tools", func(t *testing.T) {
		srv := gatedServer(t)
		ts := newSpecToolset(t, srv, "p")
		var tools []*openapitoolset.RESTAPITool
		for _, name := range []string{"a", "b", "c", "d"} {
			tools = append(tools, mustTool(t, ts, name))
		}
		listed, err := ts.Tools(nil)
		if err != nil {
			t.Fatalf("Tools() error = %v", err)
		}
		for _, tl := range listed {
			tools = append(tools, tl.(*openapitoolset.RESTAPITool))
		}
		ctxs := sharedSession(t, srv, credCtxOptions{state: stored}, "app", "user", "", 8)
		calls := make([]recoveryCall, 8)
		for i := range calls {
			calls[i] = recoveryCall{tool: tools[i], ctx: ctxs[i]}
		}
		got := raceRecovery(t, srv, calls, 1)
		if n := countResults(t, calls, got); n != 1 {
			t.Errorf("%d calls succeeded, want 1", n)
		}
		if api, token := srv.counts(); api != 9 || token != 1 {
			t.Errorf("server saw %d API and %d token requests, want 9 and 1", api, token)
		}
		wantClaim(t, ctxs[0], kSecret, false)
		wantAccessToken(t, ctxs[0], kSecret, "at2", "rt1")
		wantBudget(t, ctxs[0], refreshBudgetKey(kSecret), 0)
	})

	t.Run("two sessions of one toolset", func(t *testing.T) {
		srv := gatedServer(t)
		ts := newSpecToolset(t, srv, "")
		var calls []recoveryCall
		for range 2 {
			for i, ctx := range sharedSession(t, srv, credCtxOptions{state: stored}, "app", "user", "", 4) {
				calls = append(calls, recoveryCall{tool: mustTool(t, ts, []string{"a", "b", "c", "d"}[i]), ctx: ctx})
			}
		}
		got := raceRecovery(t, srv, calls, 2)
		if n := countResults(t, calls, got); n != 2 {
			t.Errorf("%d calls succeeded, want 2", n)
		}
		if _, token := srv.counts(); token != 2 {
			t.Errorf("server saw %d token requests, want 2", token)
		}
	})

	t.Run("same session ID, different users", func(t *testing.T) {
		srv := gatedServer(t)
		rt := mustTool(t, newSpecToolset(t, srv, ""), "a")
		calls := []recoveryCall{
			{tool: rt, ctx: sharedSession(t, srv, credCtxOptions{state: stored}, "app", "u1", "s1", 1)[0]},
			{tool: rt, ctx: sharedSession(t, srv, credCtxOptions{state: stored}, "app", "u2", "s1", 1)[0]},
		}
		got := raceRecovery(t, srv, calls, 2)
		if n := countResults(t, calls, got); n != 2 {
			t.Errorf("%d calls succeeded, want 2", n)
		}
		if _, token := srv.counts(); token != 2 {
			t.Errorf("server saw %d token requests, want 2", token)
		}
	})

	t.Run("same user and session ID, different apps", func(t *testing.T) {
		srv := gatedServer(t)
		rt := mustTool(t, newSpecToolset(t, srv, ""), "a")
		calls := []recoveryCall{
			{tool: rt, ctx: sharedSession(t, srv, credCtxOptions{state: stored}, "app1", "u1", "s1", 1)[0]},
			{tool: rt, ctx: sharedSession(t, srv, credCtxOptions{state: stored}, "app2", "u1", "s1", 1)[0]},
		}
		got := raceRecovery(t, srv, calls, 2)
		if n := countResults(t, calls, got); n != 2 {
			t.Errorf("%d calls succeeded, want 2", n)
		}
		if _, token := srv.counts(); token != 2 {
			t.Errorf("server saw %d token requests, want 2", token)
		}
	})

	t.Run("two toolsets built with New from the same spec and config", func(t *testing.T) {
		srv := gatedServer(t)
		ctxs := sharedSession(t, srv, credCtxOptions{state: stored}, "app", "user", "", 2)
		calls := []recoveryCall{
			{tool: mustTool(t, newSpecToolset(t, srv, ""), "a"), ctx: ctxs[0]},
			{tool: mustTool(t, newSpecToolset(t, srv, ""), "a"), ctx: ctxs[1]},
		}
		got := raceRecovery(t, srv, calls, 1)
		if n := countResults(t, calls, got); n != 1 {
			t.Errorf("%d calls succeeded, want 1", n)
		}
		if _, token := srv.counts(); token != 1 {
			t.Errorf("server saw %d token requests, want 1", token)
		}
		wantAccessToken(t, ctxs[0], kSecret, "at2", "rt1")
	})
}

func TestRun_BudgetsAreKeyedByCredential(t *testing.T) {
	twoTools := func(t *testing.T, srv *credServer, cred *toolauth.Credential) (*openapitoolset.RESTAPITool, *openapitoolset.RESTAPITool) {
		spec := fourOpSpec(srv.URL)
		spec["paths"] = map[string]any{"/x": spec["paths"].(map[string]any)["/a"], "/y": spec["paths"].(map[string]any)["/b"]}
		ts := newToolset(t, openapitoolset.Config{Spec: spec, AuthScheme: &oauth2Scheme, AuthCredential: cred, AllowPrivateNetworkAccess: true})
		return mustTool(t, ts, "a"), mustTool(t, ts, "b")
	}

	t.Run("sibling tools share the refresh budget", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no"), unauthorized("no"), unauthorized("no")}})
		a, b := twoTools(t, srv, secretCred("", "", 0))
		ctxs := sharedSession(t, srv, credCtxOptions{state: map[string]any{kSecret: storedCred("at1", "rt1", farFuture)}}, "app", "user", "", 2)
		got, err := a.Run(ctxs[0], map[string]any{})
		wantResult(t, got, err, statusErr("a", 401, "no"))
		got, err = b.Run(ctxs[1], map[string]any{})
		wantResult(t, got, err, statusErr("b", 401, "no"))
		srv.wantLog(t, "api Bearer at1", refreshRT1, "api Bearer at2", "api Bearer at2")
	})

	t.Run("sibling tools share the re-authorization budget", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no"), unauthorized("no")}})
		a, b := twoTools(t, srv, secretCred("cfg_at", "", 0))
		ctxs := sharedSession(t, srv, credCtxOptions{state: map[string]any{kSecret: storedCred("at1", "", farFuture)}}, "app", "user", "", 2)
		got, err := a.Run(ctxs[0], map[string]any{})
		wantResult(t, got, err, pendingResult)
		got, err = b.Run(ctxs[1], map[string]any{})
		wantResult(t, got, err, reauthLimitErr("b", 401, "no"))
		wantRequested(t, ctxs[1], 0)
		srv.wantLog(t, "api Bearer at1", "api Bearer cfg_at")
	})

	t.Run("other credential, own budget", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no"), unauthorized("no"), unauthorized("no")}})
		mine := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		other := srv.tool(t, oauth2Scheme, &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid2", ClientSecret: "csecret"}})
		ctxs := sharedSession(t, srv, credCtxOptions{state: map[string]any{
			kSecret: storedCred("at1", "rt1", farFuture),
			kOther:  toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid2", AccessToken: "at1", RefreshToken: "rt1", ExpiresAt: farFuture}},
		}}, "app", "user", "", 2)
		got, err := mine.Run(ctxs[0], map[string]any{})
		wantResult(t, got, err, statusErr("x", 401, "no"))
		got, err = other.Run(ctxs[1], map[string]any{})
		wantResult(t, got, err, okResult)
		srv.wantLog(t,
			"api Bearer at1", refreshRT1, "api Bearer at2",
			"api Bearer at1", "token grant_type=refresh_token&refresh_token=rt1 basic=cid2:csecret", "api Bearer at2")
	})
}

// errRefused is the refusal of colonValidator.
var errRefused = errors.New("key refused")

// colonValidator refuses every state key without a ':' and records the keys
// it lets through.
type colonValidator struct {
	mu       sync.Mutex
	accepted []string
}

func (v *colonValidator) ValidateStateEntry(key string, _ any) error {
	if !strings.Contains(key, ":") {
		return errRefused
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	v.accepted = append(v.accepted, key)
	return nil
}

type validatingCtx struct {
	agent.Context
	state session.State
}

func (c validatingCtx) State() session.State { return c.state }

type validatingState struct {
	session.State
	v *colonValidator
}

func (s validatingState) Set(key string, val any) error {
	if err := s.v.ValidateStateEntry(key, val); err != nil {
		return err
	}
	return s.State.Set(key, val)
}

func TestRun_StateSetRefusesCredentialKey(t *testing.T) {
	withValidator := func(ctx agent.Context, v *colonValidator) agent.Context {
		return validatingCtx{Context: ctx, state: validatingState{State: ctx.State(), v: v}}
	}

	t.Run("reactive refresh", func(t *testing.T) {
		srv := newCredServer(t, credScript{api: []apiReply{unauthorized("no")}, token: []tokenReply{tokenBody("at3", "")}})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		v := &colonValidator{}
		ctx := withValidator(credCtx(t, srv, credCtxOptions{state: map[string]any{kSecret: storedCred("at1", "rt1", farFuture)}}), v)
		got, err := rt.Run(ctx, map[string]any{})
		if got != nil || !errors.Is(err, errRefused) {
			t.Fatalf("Run() = %v, %v, want nil, error %v", got, err, errRefused)
		}
		srv.wantLog(t, "api Bearer at1", refreshRT1)
		wantRequested(t, ctx, 0)
		wantAccessToken(t, ctx, kSecret, "at1", "rt1")
		wantBudget(t, ctx, refreshBudgetKey(kSecret), -1)
		wantClaim(t, ctx, kSecret, false)
		if !cmp.Equal(v.accepted, []string{claimKey(kSecret), claimKey(kSecret)}) {
			t.Errorf("validator accepted %v, want the claim key twice", v.accepted)
		}
	})

	t.Run("proactive refresh", func(t *testing.T) {
		srv := newCredServer(t, credScript{})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		ctx := withValidator(credCtx(t, srv, credCtxOptions{now: atT0(), state: map[string]any{kSecret: storedCred("at1", "rt1", t0-100)}}), &colonValidator{})
		got, err := rt.Run(ctx, map[string]any{})
		if got != nil || !errors.Is(err, errRefused) {
			t.Fatalf("Run() = %v, %v, want nil, error %v", got, err, errRefused)
		}
		srv.wantLog(t, refreshRT1)
	})

	t.Run("first write of an answer", func(t *testing.T) {
		srv := newCredServer(t, credScript{})
		rt := srv.tool(t, oauth2Scheme, secretCred("", "", 0))
		base := credCtx(t, srv, credCtxOptions{})
		if err := base.State().Set(answerKeySecret, userAnswer("at1")); err != nil {
			t.Fatalf("State().Set() error = %v", err)
		}
		ctx := withValidator(base, &colonValidator{})
		got, err := rt.Run(ctx, map[string]any{})
		if got != nil || !errors.Is(err, errRefused) {
			t.Fatalf("Run() = %v, %v, want nil, error %v", got, err, errRefused)
		}
		srv.wantLog(t)
		wantAbsent(t, ctx, kSecret)
	})
}
