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
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"golang.org/x/oauth2"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/openapitoolset"
	"google.golang.org/adk/v2/tool/toolauth"
)

// The session-state keys a credential is stored under, derived from
// oauth2Scheme (or the apiKey scheme) and the named raw credential, in the
// form the package documentation gives under "Credential lifecycle".
const (
	// kSecret: raw credential OAuth2{ClientID: "cid", ClientSecret: "csecret"}.
	kSecret = "oauth2_aeb2fe0d5bab08d0_oauth2_d68fb08e8f715153_existing_exchanged_credential"
	// kPublic: raw credential OAuth2{ClientID: "cid"}.
	kPublic = "oauth2_aeb2fe0d5bab08d0_oauth2_015a05355fd9ed48_existing_exchanged_credential"
	// kNoCred: no raw credential.
	kNoCred = "oauth2_aeb2fe0d5bab08d0__existing_exchanged_credential"
	// kNoClientID: raw credential OAuth2{ClientSecret: "s"}.
	kNoClientID = "oauth2_aeb2fe0d5bab08d0_oauth2_ad51cdf65e60a224_existing_exchanged_credential"
	// kOther: raw credential OAuth2{ClientID: "cid2", ClientSecret: "csecret"}.
	kOther = "oauth2_aeb2fe0d5bab08d0_oauth2_660e0dd8105ce96f_existing_exchanged_credential"
	// kAPIKey: apiKeyScheme with raw credential APIKey "k1".
	kAPIKey = "apiKey_ab718306e1907ce2_apiKey_703c552297d9e5b0_existing_exchanged_credential"
	// kPost: raw credential OAuth2{ClientID: "cid", ClientSecret: "csecret",
	// TokenEndpointAuthMethod: "client_secret_post"}.
	kPost = "oauth2_aeb2fe0d5bab08d0_oauth2_944374f4ebc74334_existing_exchanged_credential"
	// kAPIKeyNoCred: apiKeyScheme without a raw credential.
	kAPIKeyNoCred = "apiKey_ab718306e1907ce2__existing_exchanged_credential"
)

// The keys of the 401 recovery bookkeeping for a credential stored under k.
func reauthBudgetKey(k string) string  { return "_adk_reauth_requests:" + k }
func refreshBudgetKey(k string) string { return "_adk_recovery_refreshes:" + k }
func claimKey(k string) string         { return "temp:_adk_reauth_attempted_" + k }

// answerKeySecret is where the client's answer for oauth2Scheme and the
// kSecret raw credential is kept: "temp:" plus toolauth.Config.Key.
const answerKeySecret = "temp:adk_oauth2_aeb2fe0d5bab08d0_oauth2_d68fb08e8f715153"

// apiKeyScheme is the apiKey scheme of kAPIKey and kAPIKeyNoCred.
var apiKeyScheme = toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"}

// t0 is the test clock's reading, 2026-11-23T12:00:00Z.
const t0 int64 = 1795435200

// farFuture is an expiry that no refresh treats as expired (year 2100).
const farFuture int64 = 4102444800

// secretCred returns the raw credential of kSecret with the given access
// token, refresh token and expiry.
func secretCred(at, rt string, expiresAt int64) *toolauth.Credential {
	return &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{
		ClientID: "cid", ClientSecret: "csecret", AccessToken: at, RefreshToken: rt, ExpiresAt: expiresAt,
	}}
}

// storedCred is a credential as stored under a derived key: no client secret.
func storedCred(at, rt string, expiresAt int64) toolauth.Credential {
	return toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{
		ClientID: "cid", AccessToken: at, RefreshToken: rt, ExpiresAt: expiresAt,
	}}
}

// apiReply is one scripted answer of the API endpoint.
type apiReply struct {
	status int
	header map[string]string
	body   string
}

// tokenReply is one scripted answer of the token endpoint. hangup closes the
// connection without an answer.
type tokenReply struct {
	status      int
	contentType string
	body        string
	hangup      bool
}

// defaultTokenBody is the token endpoint's answer when no reply is scripted.
const defaultTokenBody = `{"access_token":"at2","token_type":"Bearer","expires_in":3600}`

// credScript configures a credServer.
type credScript struct {
	api   []apiReply
	token []tokenReply
	// blockToken makes the token endpoint wait until its request is canceled
	// or release is closed.
	blockToken bool
}

// credServer plays an API (any path but /t) and an OAuth2 token endpoint
// (POST /t). It logs one line per request, in order: "api <Authorization>"
// ("api -" without one), and "token <sorted form> basic=<id>:<secret>" or
// "token <sorted form> auth=none".
type credServer struct {
	*httptest.Server
	script credScript
	// tokenArrived receives a value as each token request arrives.
	tokenArrived chan struct{}
	release      chan struct{}

	mu     sync.Mutex
	events []string
	nAPI   int
	nToken int
}

// newCredServer starts a credServer that answers with script's replies in
// order: 200 {"ok":true} from the API and defaultTokenBody from the token
// endpoint once a queue is used up.
func newCredServer(t *testing.T, script credScript) *credServer {
	t.Helper()
	s := &credServer{script: script, tokenArrived: make(chan struct{}, 64), release: make(chan struct{})}
	s.Server = httptest.NewServer(http.HandlerFunc(s.serve))
	t.Cleanup(func() {
		s.releaseTokens()
		s.Close()
	})
	return s
}

func (s *credServer) releaseTokens() {
	s.mu.Lock()
	defer s.mu.Unlock()
	select {
	case <-s.release:
	default:
		close(s.release)
	}
}

func (s *credServer) serve(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path == "/t" {
		s.serveToken(w, r)
		return
	}
	auth := r.Header.Get("Authorization")
	if auth == "" {
		auth = "-"
	}
	s.mu.Lock()
	s.events = append(s.events, "api "+auth)
	reply := apiReply{status: http.StatusOK, body: `{"ok":true}`}
	if s.nAPI < len(s.script.api) {
		reply = s.script.api[s.nAPI]
	}
	s.nAPI++
	s.mu.Unlock()
	for k, v := range reply.header {
		w.Header().Set(k, v)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(reply.status)
	_, _ = io.WriteString(w, reply.body)
}

func (s *credServer) serveToken(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	form, _ := url.ParseQuery(string(body))
	client := "auth=none"
	if id, secret, ok := r.BasicAuth(); ok {
		client = "basic=" + id + ":" + secret
	}
	s.mu.Lock()
	s.events = append(s.events, "token "+form.Encode()+" "+client)
	reply := tokenReply{status: http.StatusOK, body: defaultTokenBody}
	if s.nToken < len(s.script.token) {
		reply = s.script.token[s.nToken]
	}
	s.nToken++
	s.mu.Unlock()
	s.tokenArrived <- struct{}{}
	if s.script.blockToken {
		select {
		case <-r.Context().Done():
		case <-s.release:
		}
		return
	}
	if reply.hangup {
		conn, _, err := http.NewResponseController(w).Hijack()
		if err == nil {
			_ = conn.Close()
		}
		return
	}
	contentType := reply.contentType
	if contentType == "" {
		contentType = "application/json"
	}
	w.Header().Set("Content-Type", contentType)
	w.WriteHeader(reply.status)
	_, _ = io.WriteString(w, reply.body)
}

// log returns the requests seen so far.
func (s *credServer) log() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.events)
}

// wantLog fails t unless the server saw exactly want, in order.
func (s *credServer) wantLog(t *testing.T, want ...string) {
	t.Helper()
	if diff := cmp.Diff(want, s.log(), cmpEmptyAsNil()); diff != "" {
		t.Errorf("server requests mismatch (-want +got):\n%s", diff)
	}
}

func cmpEmptyAsNil() cmp.Option {
	return cmp.FilterValues(func(a, b []string) bool { return len(a) == 0 && len(b) == 0 }, cmp.Comparer(func(_, _ []string) bool { return true }))
}

// redirectClient sends requests for host "e" (oauth2Scheme's token URL) to
// the server instead.
func (s *credServer) redirectClient() *http.Client {
	target, _ := url.Parse(s.URL)
	base := s.Client().Transport
	return &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host == "e" {
			r = r.Clone(r.Context())
			r.URL.Scheme, r.URL.Host = target.Scheme, target.Host
		}
		return base.RoundTrip(r)
	})}
}

// tool returns a standalone tool calling GET /x on s under scheme and cred.
func (s *credServer) tool(t *testing.T, scheme toolauth.Scheme, cred *toolauth.Credential) *openapitoolset.RESTAPITool {
	t.Helper()
	return newTool(t, openapitoolset.ToolConfig{
		Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: s.URL, Path: "/x", Method: "get"}, Operation: map[string]any{},
		AuthScheme: &scheme, AuthCredential: cred, AllowPrivateNetworkAccess: true,
	})
}

// credCtxOptions configures a call context of credCtx.
type credCtxOptions struct {
	// state is the session's initial state. "temp:" keys are not kept there.
	state map[string]any
	// now, when non-zero, is the clock reading the call sees.
	now time.Time
	// base, when set, replaces t.Context() as the parent context.
	base context.Context
}

// credCtx returns the context of tool call "call-1" in a new session of its
// own (an autogenerated session ID, so package-level bookkeeping never
// collides across tests). Token requests to host "e" reach s.
func credCtx(t *testing.T, s *credServer, opts credCtxOptions) agent.Context {
	t.Helper()
	return sharedSession(t, s, opts, "app", "user", "", 1)[0]
}

// sharedSession creates one session (appName, userID, sessionID; an empty
// sessionID is generated) and returns n tool contexts "call-1" to "call-<n>"
// over one invocation of it, each with its own state delta, as the tool calls
// of one model response have.
func sharedSession(t *testing.T, s *credServer, opts credCtxOptions, appName, userID, sessionID string, n int) []agent.Context {
	t.Helper()
	created, err := session.InMemoryService().Create(t.Context(), &session.CreateRequest{
		AppName: appName, UserID: userID, SessionID: sessionID, State: opts.state,
	})
	if err != nil {
		t.Fatalf("Create session: %v", err)
	}
	base := opts.base
	if base == nil {
		base = t.Context()
	}
	if s != nil {
		base = context.WithValue(base, oauth2.HTTPClient, s.redirectClient())
	}
	if !opts.now.IsZero() {
		now := opts.now
		base = platform.WithTimeProvider(base, func() time.Time { return now })
	}
	ic := icontext.NewInvocationContext(base, icontext.InvocationContextParams{Session: created.Session})
	out := make([]agent.Context, n)
	for i := range n {
		out[i] = agent.NewToolContext(ic, "call-"+strconv.Itoa(i+1), nil, nil)
	}
	return out
}

// atT0 is the test clock T0.
func atT0() time.Time { return time.Unix(t0, 0) }

// budget returns the recovery budget stored under key as an int, normalizing
// the numeric types a session store can hand back, and whether it is set.
func budget(t *testing.T, ctx agent.Context, key string) (int, bool) {
	t.Helper()
	v, err := ctx.State().Get(key)
	if errors.Is(err, session.ErrStateKeyNotExist) {
		return 0, false
	}
	if err != nil {
		t.Fatalf("State().Get(%q) error = %v", key, err)
	}
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case float64:
		return int(n), true
	case json.Number:
		i, err := n.Int64()
		if err != nil {
			t.Fatalf("State().Get(%q) = %v, not an integer", key, v)
		}
		return int(i), true
	}
	t.Fatalf("State().Get(%q) = %v (%T), not a number", key, v, v)
	return 0, false
}

// stateValue returns the value under key, failing t when it is not set.
func stateValue(t *testing.T, ctx agent.Context, key string) any {
	t.Helper()
	v, err := ctx.State().Get(key)
	if err != nil {
		t.Fatalf("State().Get(%q) error = %v", key, err)
	}
	return v
}

// wantAbsent fails t when key is set in ctx's state.
func wantAbsent(t *testing.T, ctx agent.Context, key string) {
	t.Helper()
	if v, err := ctx.State().Get(key); !errors.Is(err, session.ErrStateKeyNotExist) {
		t.Errorf("State().Get(%q) = %v, %v, want error %v", key, v, err, session.ErrStateKeyNotExist)
	}
}

// wantDelta fails t unless the call's state delta holds exactly want.
func wantDelta(t *testing.T, ctx agent.Context, want map[string]any) {
	t.Helper()
	if diff := cmp.Diff(want, ctx.Actions().StateDelta, cmpEmptyMapAsNil()); diff != "" {
		t.Errorf("StateDelta mismatch (-want +got):\n%s", diff)
	}
}

func cmpEmptyMapAsNil() cmp.Option {
	return cmp.FilterValues(func(a, b map[string]any) bool { return len(a) == 0 && len(b) == 0 }, cmp.Comparer(func(_, _ map[string]any) bool { return true }))
}

// wantStored fails t unless ctx's state holds want under key as a
// toolauth.Credential value.
func wantStored(t *testing.T, ctx agent.Context, key string, want toolauth.Credential) {
	t.Helper()
	got, ok := stateValue(t, ctx, key).(toolauth.Credential)
	if !ok {
		t.Fatalf("State().Get(%q) = %T, want toolauth.Credential", key, stateValue(t, ctx, key))
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("State().Get(%q) mismatch (-want +got):\n%s", key, diff)
	}
}
