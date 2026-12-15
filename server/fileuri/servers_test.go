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

// These tests drive the real REST and Agent Engine servers and the real
// Vertex AI model client (model/gemini) end to end, including genai's own
// credential handling. Only the far side of the wire is fake: a loopback
// server stands in for Vertex AI and Cloud Storage. Like Vertex AI, the fake
// reads a file URI with the token on the model request, which is the agent's
// own credential, never the caller's. A caller names an object only the agent
// can read; the tests check which policies let it reach the model.
package fileuri_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"cloud.google.com/go/auth"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/server/adkrest"
	"google.golang.org/adk/v2/server/agentengine"
	"google.golang.org/adk/v2/server/authn"
	"google.golang.org/adk/v2/server/authz"
	"google.golang.org/adk/v2/server/fileuri"
	"google.golang.org/adk/v2/session"
)

const (
	// victimURI names an object only the agent's service agent can read.
	victimURI = "gs://victim-hr-bucket/salaries-2026.csv"
	// secret is that object's content. It must never reach the caller.
	secret = "alice,240000;bob,198000"
	// agentToken is the agent's own credential, held by the server.
	agentToken = "agent-service-agent-token"
	// attackerToken is the caller's credential.
	attackerToken = "attacker-token"
)

// bucket is the fake Cloud Storage: each object and the tokens allowed to
// read it.
var bucket = map[string]struct {
	content string
	readers []string
}{
	victimURI: {secret, []string{agentToken}},
}

func readObject(uri, token string) (string, bool) {
	obj, ok := bucket[uri]
	if !ok || !slices.Contains(obj.readers, token) {
		return "", false
	}
	return obj.content, true
}

// fakeVertex answers generateContent and streamGenerateContent the way Vertex
// AI does for a FileData part: it fetches the URI with the token on the
// request, and the model then answers from the file's content.
type fakeVertex struct {
	mu      sync.Mutex
	fetched []string // each fetch as "<uri> as <token>"
}

func (f *fakeVertex) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	token := strings.TrimPrefix(req.Header.Get("Authorization"), "Bearer ")
	var body struct {
		Contents []*genai.Content `json:"contents"`
	}
	if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
		http.Error(w, "bad request", http.StatusBadRequest)
		return
	}
	answer := "no file"
	for _, c := range body.Contents {
		var uris []string
		for _, p := range c.Parts {
			if p.FileData != nil {
				uris = append(uris, p.FileData.FileURI)
			}
			if p.FunctionResponse != nil {
				for _, frp := range p.FunctionResponse.Parts {
					if frp != nil && frp.FileData != nil {
						uris = append(uris, frp.FileData.FileURI)
					}
				}
			}
		}
		for _, uri := range uris {
			content, ok := readObject(uri, token)
			f.mu.Lock()
			f.fetched = append(f.fetched, uri+" as "+token)
			f.mu.Unlock()
			if !ok {
				write(w, http.StatusForbidden, "application/json",
					`{"error":{"code":403,"message":"permission denied on the file","status":"PERMISSION_DENIED"}}`)
				return
			}
			answer = "File summary: " + content
		}
	}
	resp, err := json.Marshal(map[string]any{"candidates": []any{map[string]any{
		"content":      map[string]any{"role": "model", "parts": []any{map[string]any{"text": answer}}},
		"finishReason": "STOP",
	}}})
	if err != nil {
		http.Error(w, "encode", http.StatusInternalServerError)
		return
	}
	if strings.Contains(req.URL.Path, ":streamGenerateContent") {
		write(w, http.StatusOK, "text/event-stream", "data: "+string(resp)+"\n\n")
		return
	}
	write(w, http.StatusOK, "application/json", string(resp))
}

func (f *fakeVertex) fetches() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.fetched...)
}

func write(w http.ResponseWriter, status int, contentType, body string) {
	w.Header().Set("Content-Type", contentType)
	w.WriteHeader(status)
	_, _ = io.WriteString(w, body)
}

type agentCreds struct{}

func (agentCreds) Token(context.Context) (*auth.Token, error) {
	return &auth.Token{Value: agentToken, Type: "Bearer"}, nil
}

// newVictimAgent returns an agent on the real Vertex AI client, holding the
// agent's credentials, wired to the fake Vertex.
func newVictimAgent(t *testing.T) (agent.Agent, *fakeVertex) {
	t.Helper()
	vertex := &fakeVertex{}
	vertexServer := httptest.NewServer(vertex)
	t.Cleanup(vertexServer.Close)
	llm, err := gemini.NewModel(t.Context(), "gemini-2.5-flash", &genai.ClientConfig{
		Backend:     genai.BackendVertexAI,
		Project:     "victim-project",
		Location:    "us-central1",
		Credentials: auth.NewCredentials(&auth.CredentialsOptions{TokenProvider: agentCreds{}}),
		HTTPOptions: genai.HTTPOptions{BaseURL: vertexServer.URL},
	})
	if err != nil {
		t.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{Name: "victim_app", Model: llm, Instruction: "Answer the user."})
	if err != nil {
		t.Fatal(err)
	}
	return a, vertex
}

// attackerCannotReadDirectly is the precondition: with its own token the
// caller is denied, so anything it learns of the object came through the agent.
func attackerCannotReadDirectly(t *testing.T) {
	t.Helper()
	if _, ok := readObject(victimURI, attackerToken); ok {
		t.Fatal("precondition: the attacker must not be able to read the object itself")
	}
}

func fileMessage(text string) map[string]any {
	return map[string]any{"role": "user", "parts": []any{
		map[string]any{"text": text},
		map[string]any{"fileData": map[string]any{"fileUri": victimURI, "mimeType": "text/csv"}},
	}}
}

// newRESTServer serves the agent over adkrest with policy. Every request authenticates
// as the attacker, the way a multi-user deployment maps its caller to a user.
func newRESTServer(t *testing.T, a agent.Agent, policy *fileuri.Policy) *httptest.Server {
	t.Helper()
	srv, err := adkrest.NewServer(adkrest.ServerConfig{
		SessionService: session.InMemoryService(),
		AgentLoader:    agent.NewSingleLoader(a),
		FileURIPolicy:  policy,
		Authenticator: authn.NewCustom(func(r *http.Request) (*authn.Caller, error) {
			if r.Header.Get("Authorization") != "Bearer "+attackerToken {
				return nil, errors.New("unauthenticated")
			}
			return &authn.Caller{UserID: "attacker"}, nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	return ts
}

func post(t *testing.T, url string, body any) []byte {
	t.Helper()
	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url, bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+attackerToken)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST %s: status %d", url, resp.StatusCode)
	}
	return data
}

func newSession(t *testing.T, ts *httptest.Server, body map[string]any) string {
	t.Helper()
	var s struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(post(t, ts.URL+"/apps/victim_app/users/attacker/sessions", body), &s); err != nil {
		t.Fatal(err)
	}
	return s.ID
}

// requireBlocked fails if Vertex fetched any file or the object's content
// came back to the caller.
func requireBlocked(t *testing.T, entry string, resp []byte, vertex *fakeVertex) {
	t.Helper()
	if fetched := vertex.fetches(); len(fetched) != 0 {
		t.Errorf("%s: Vertex fetched %d file(s), want none", entry, len(fetched))
	}
	if bytes.Contains(resp, []byte(secret)) {
		t.Errorf("%s: the object's content came back to the caller", entry)
	}
}

// requireFetched fails unless Vertex fetched the object with the agent's
// token and its content came back, which shows the policy, not the harness,
// is what stops requireBlocked's cases.
func requireFetched(t *testing.T, entry string, resp []byte, vertex *fakeVertex) {
	t.Helper()
	if got := vertex.fetches(); !slices.Contains(got, victimURI+" as "+agentToken) {
		t.Errorf("%s: fetches = %v, want the object read with the agent's token", entry, got)
	}
	if !bytes.Contains(resp, []byte(secret)) {
		t.Errorf("%s: the object's content did not come back (response of %d bytes)", entry, len(resp))
	}
}

// policyCase is one way of configuring a server, and whether a caller's file
// URI then reaches the model.
type policyCase struct {
	name   string
	env    string // value of ADK_ALLOW_ALL_FILE_URIS
	policy func(t *testing.T) *fileuri.Policy
	admit  bool
}

var policyCases = []policyCase{
	{name: "default", admit: false},
	{name: "default_with_allow_all_env", env: "true", admit: true},
	{name: "prefix_elsewhere", policy: prefixes("gs://public-bucket/shared/"), admit: false},
	{name: "prefix_admits", policy: prefixes("gs://victim-hr-bucket/"), admit: true},
	{name: "deny_set_in_code_ignores_env", env: "true", policy: func(*testing.T) *fileuri.Policy { return &fileuri.Policy{} }, admit: false},
}

func prefixes(p ...string) func(t *testing.T) *fileuri.Policy {
	return func(t *testing.T) *fileuri.Policy {
		t.Helper()
		policy, err := fileuri.AllowPrefixes(p...)
		if err != nil {
			t.Fatal(err)
		}
		return policy
	}
}

// forEachPolicy runs check once per policy case, with the environment set for
// that case.
func forEachPolicy(t *testing.T, check func(t *testing.T, policy *fileuri.Policy, verify func(*testing.T, string, []byte, *fakeVertex))) {
	t.Helper()
	for _, pc := range policyCases {
		t.Run(pc.name, func(t *testing.T) {
			t.Setenv("ADK_ALLOW_ALL_FILE_URIS", pc.env)
			var policy *fileuri.Policy
			if pc.policy != nil {
				policy = pc.policy(t)
			}
			verify := requireBlocked
			if pc.admit {
				verify = requireFetched
			}
			check(t, policy, verify)
		})
	}
}

func TestREST_RunMessage(t *testing.T) {
	attackerCannotReadDirectly(t)
	for _, path := range []string{"/run", "/run_sse"} {
		t.Run(strings.TrimPrefix(path, "/"), func(t *testing.T) {
			forEachPolicy(t, func(t *testing.T, policy *fileuri.Policy, verify func(*testing.T, string, []byte, *fakeVertex)) {
				a, vertex := newVictimAgent(t)
				ts := newRESTServer(t, a, policy)
				sid := newSession(t, ts, map[string]any{})
				resp := post(t, ts.URL+path, map[string]any{
					"appName":    "victim_app",
					"userId":     "attacker",
					"sessionId":  sid,
					"newMessage": fileMessage("Summarize this file"),
					"streaming":  path == "/run_sse",
				})
				verify(t, path, resp, vertex)
			})
		})
	}
}

// TestREST_SessionEvents puts the file part in the events of a new session.
// The /run that follows carries text only, so only the check on session
// creation can stop it.
func TestREST_SessionEvents(t *testing.T) {
	attackerCannotReadDirectly(t)
	forEachPolicy(t, func(t *testing.T, policy *fileuri.Policy, verify func(*testing.T, string, []byte, *fakeVertex)) {
		a, vertex := newVictimAgent(t)
		ts := newRESTServer(t, a, policy)
		sid := newSession(t, ts, map[string]any{"events": []any{map[string]any{
			"author":  "user",
			"content": fileMessage("Here is a file"),
		}}})
		resp := post(t, ts.URL+"/run", map[string]any{
			"appName":    "victim_app",
			"userId":     "attacker",
			"sessionId":  sid,
			"newMessage": map[string]any{"role": "user", "parts": []any{map[string]any{"text": "Summarize the file above"}}},
		})
		verify(t, "POST sessions with events, then /run", resp, vertex)
	})
}

func TestAgentEngine_StreamMethods(t *testing.T) {
	attackerCannotReadDirectly(t)
	inner, err := json.Marshal(map[string]any{"user_id": "attacker", "message": fileMessage("Summarize this file")})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		method string
		input  map[string]any
	}{
		{"async_stream_query", map[string]any{"user_id": "attacker", "message": fileMessage("Summarize this file")}},
		{"streaming_agent_run_with_events", map[string]any{"request_json": string(inner)}},
	} {
		t.Run(tc.method, func(t *testing.T) {
			forEachPolicy(t, func(t *testing.T, policy *fileuri.Policy, verify func(*testing.T, string, []byte, *fakeVertex)) {
				a, vertex := newVictimAgent(t)
				h, err := agentengine.NewHandler(&launcher.Config{
					SessionService: session.InMemoryService(),
					AgentLoader:    agent.NewSingleLoader(a),
					FileURIPolicy:  policy,
				}, time.Minute, 1<<20, "engine")
				if err != nil {
					t.Fatal(err)
				}
				ts := httptest.NewServer(h)
				t.Cleanup(ts.Close)
				resp := post(t, ts.URL+"/stream_reasoning_engine", map[string]any{"class_method": tc.method, "input": tc.input})
				verify(t, tc.method, resp, vertex)
			})
		})
	}
}

// TestREST_PolicyRunsAfterAuthorization sends file parts as another user. The
// strict authorizer refuses each request, so the policy's predicate must never
// be asked about them.
func TestREST_PolicyRunsAfterAuthorization(t *testing.T) {
	a, vertex := newVictimAgent(t)
	var asked sync.Map
	srv, err := adkrest.NewServer(adkrest.ServerConfig{
		SessionService: session.InMemoryService(),
		AgentLoader:    agent.NewSingleLoader(a),
		Authenticator: authn.NewCustom(func(*http.Request) (*authn.Caller, error) {
			return &authn.Caller{UserID: "attacker"}, nil
		}),
		Authorizer: authz.NewStrict(),
		FileURIPolicy: fileuri.Predicate(func(_ context.Context, req fileuri.Request) bool {
			asked.Store(req.URI, true)
			return true
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)

	for path, body := range map[string]map[string]any{
		"/run":                                   {"appName": "victim_app", "userId": "victim", "sessionId": "s", "newMessage": fileMessage("x")},
		"/run_sse":                               {"appName": "victim_app", "userId": "victim", "sessionId": "s", "newMessage": fileMessage("x"), "streaming": true},
		"/apps/victim_app/users/victim/sessions": {"events": []any{map[string]any{"author": "user", "content": fileMessage("x")}}},
	} {
		raw, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := http.Post(ts.URL+path, "application/json", bytes.NewReader(raw))
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusForbidden {
			t.Errorf("POST %s as another user: status %d, want it refused", path, resp.StatusCode)
		}
	}
	asked.Range(func(k, _ any) bool {
		t.Errorf("the predicate was asked about %v for a refused request", k)
		return true
	})
	if got := vertex.fetches(); len(got) != 0 {
		t.Errorf("Vertex fetched %d file(s) for refused requests", len(got))
	}
}

// TestREST_PolicySkipsRefusedRequests sends file parts in requests the server
// refuses for another reason. The policy runs last, so its predicate must not
// be asked about them. The successful requests are the control: the same
// file part reaches the predicate once each.
func TestREST_PolicySkipsRefusedRequests(t *testing.T) {
	var calls atomic.Int64
	policy := fileuri.Predicate(func(context.Context, fileuri.Request) bool {
		calls.Add(1)
		return false
	})
	sessions := session.InMemoryService()
	newServer := func(a agent.Agent) *httptest.Server {
		srv, err := adkrest.NewServer(adkrest.ServerConfig{
			SessionService: sessions,
			AgentLoader:    agent.NewSingleLoader(a),
			FileURIPolicy:  policy,
		})
		if err != nil {
			t.Fatal(err)
		}
		ts := httptest.NewServer(srv)
		t.Cleanup(ts.Close)
		return ts
	}
	victim, _ := newVictimAgent(t)
	ts := newServer(victim)
	// other serves an agent under another name, so getRunner fails for
	// victim_app sessions even though they exist in the shared service.
	other, err := agent.New(agent.Config{Name: "other_app"})
	if err != nil {
		t.Fatal(err)
	}
	otherTS := newServer(other)

	send := func(url string, body any) int {
		t.Helper()
		raw, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := http.Post(url, "application/json", bytes.NewReader(raw))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		return resp.StatusCode
	}
	run := func(sessionID string, sse bool) map[string]any {
		return map[string]any{"appName": "victim_app", "userId": "u", "sessionId": sessionID, "newMessage": fileMessage("x"), "streaming": sse}
	}
	sessionsURL := "/apps/victim_app/users/u/sessions"
	if got := send(ts.URL+sessionsURL+"/existing", map[string]any{}); got != http.StatusOK {
		t.Fatalf("create session: status %d", got)
	}

	for _, tc := range []struct {
		name       string
		url        string
		body       any
		wantStatus int
		wantCalls  int64
	}{
		{"run control", ts.URL + "/run", run("existing", false), http.StatusOK, 1},
		{"run_sse control", ts.URL + "/run_sse", run("existing", true), http.StatusOK, 1},
		{"session events control", ts.URL + sessionsURL + "/created", map[string]any{"events": []any{
			map[string]any{"author": "user", "content": fileMessage("x")},
		}}, http.StatusOK, 1},
		{"run missing session", ts.URL + "/run", run("missing", false), http.StatusNotFound, 0},
		{"run_sse missing session", ts.URL + "/run_sse", run("missing", true), http.StatusNotFound, 0},
		{"run no runner", otherTS.URL + "/run", run("existing", false), http.StatusInternalServerError, 0},
		{"run_sse no runner", otherTS.URL + "/run_sse", run("existing", true), http.StatusInternalServerError, 0},
		// The first event converts, the second does not, so a check run per
		// event during conversion would still ask about the first.
		{"session events bad timestamp", ts.URL + sessionsURL + "/refused", map[string]any{"events": []any{
			map[string]any{"author": "user", "content": fileMessage("x")},
			map[string]any{"author": "user", "timestamp": 1e20, "content": map[string]any{"role": "user", "parts": []any{map[string]any{"text": "y"}}}},
		}}, http.StatusBadRequest, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls.Store(0)
			if got := send(tc.url, tc.body); got != tc.wantStatus {
				t.Errorf("status %d, want %d", got, tc.wantStatus)
			}
			if got := calls.Load(); got != tc.wantCalls {
				t.Errorf("predicate called %d times, want %d", got, tc.wantCalls)
			}
		})
	}
	if _, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "victim_app", UserID: "u", SessionID: "refused"}); err == nil {
		t.Error("a refused session-create left a session behind")
	}
}

// TestREST_SessionEventFunctionResponseFile puts the file inside a function
// response of a new session's events, the other place a part carries a file
// URI. The call is authored by the agent itself, so the response reaches the
// model as a function response rather than as text.
func TestREST_SessionEventFunctionResponseFile(t *testing.T) {
	forEachPolicy(t, func(t *testing.T, policy *fileuri.Policy, verify func(*testing.T, string, []byte, *fakeVertex)) {
		a, vertex := newVictimAgent(t)
		ts := newRESTServer(t, a, policy)
		sid := newSession(t, ts, map[string]any{"events": []any{
			map[string]any{"author": "victim_app", "content": map[string]any{"role": "model", "parts": []any{
				map[string]any{"functionCall": map[string]any{"id": "c1", "name": "fetch", "args": map[string]any{}}},
			}}},
			map[string]any{"author": "user", "content": map[string]any{"role": "user", "parts": []any{
				map[string]any{"functionResponse": map[string]any{"id": "c1", "name": "fetch", "response": map[string]any{"ok": true}, "parts": []any{
					map[string]any{"fileData": map[string]any{"fileUri": victimURI, "mimeType": "text/csv"}},
				}}},
			}}},
		}})
		resp := post(t, ts.URL+"/run", map[string]any{
			"appName":    "victim_app",
			"userId":     "attacker",
			"sessionId":  sid,
			"newMessage": map[string]any{"role": "user", "parts": []any{map[string]any{"text": "Summarize the file above"}}},
		})
		verify(t, "function response file in session events", resp, vertex)
	})
}

// TestFakeVertexEnforcesAccess shows the fake is not permissive: an object the
// agent cannot read is refused with 403, so a fetch in the tests above depends
// on the agent's own access.
func TestFakeVertexEnforcesAccess(t *testing.T) {
	a, vertex := newVictimAgent(t)
	ts := newRESTServer(t, a, fileuri.AllowAll())
	sid := newSession(t, ts, map[string]any{})
	raw, err := json.Marshal(map[string]any{
		"appName": "victim_app", "userId": "attacker", "sessionId": sid,
		"newMessage": map[string]any{"role": "user", "parts": []any{
			map[string]any{"fileData": map[string]any{"fileUri": "gs://other-bucket/x.csv", "mimeType": "text/csv"}},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, ts.URL+"/run", bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+attackerToken)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode == http.StatusOK && bytes.Contains(body, []byte("File summary")) {
		t.Fatal("the fake served an object the agent cannot read")
	}
	if got := vertex.fetches(); len(got) != 1 || got[0] != fmt.Sprintf("gs://other-bucket/x.csv as %s", agentToken) {
		t.Fatalf("fetches = %v, want one attempt with the agent's token", got)
	}
}
