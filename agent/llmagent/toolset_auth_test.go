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

package llmagent_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/credentialservice"
	"google.golang.org/adk/v2/credentialservice/sessionstate"
	"google.golang.org/adk/v2/exp/authflow"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolauth"
)

// tsaToolset is a toolset that counts its listings and its request hook
// calls, and lists what tools returns for the context it is listed with.
type tsaToolset struct {
	name  string
	tools func(ctx agent.ReadonlyContext) []tool.Tool

	mu       sync.Mutex
	listed   int
	requests int
}

func (s *tsaToolset) Name() string { return s.name }

func (s *tsaToolset) Tools(ctx agent.ReadonlyContext) ([]tool.Tool, error) {
	s.mu.Lock()
	s.listed++
	s.mu.Unlock()
	if s.tools == nil {
		return nil, nil
	}
	return s.tools(ctx), nil
}

func (s *tsaToolset) ProcessRequest(agent.Context, *model.LLMRequest) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.requests++
	return nil
}

func (s *tsaToolset) counts() (listed, requests int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.listed, s.requests
}

// tsaAuthToolset is a tsaToolset that implements tool.AuthenticatedToolset:
// its n-th AuthConfig call, counting from 1, returns config(n).
type tsaAuthToolset struct {
	*tsaToolset
	config func(call int) *toolauth.Config

	cfgMu sync.Mutex
	calls int
}

func (s *tsaAuthToolset) AuthConfig() *toolauth.Config {
	s.cfgMu.Lock()
	defer s.cfgMu.Unlock()
	s.calls++
	return s.config(s.calls)
}

var _ tool.AuthenticatedToolset = (*tsaAuthToolset)(nil)

// tsaRecorder records values under names, from any goroutine.
type tsaRecorder struct {
	mu   sync.Mutex
	seen map[string][]string
}

func (r *tsaRecorder) add(name, value string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.seen == nil {
		r.seen = map[string][]string{}
	}
	r.seen[name] = append(r.seen[name], value)
}

func (r *tsaRecorder) get(name string) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.seen[name]...)
}

// tsaAPIKey returns the API key of the credential resolved under key in
// ctx's run, or "<nil>".
func tsaAPIKey(ctx agent.ReadonlyContext, key string) string {
	c := agent.ResolvedCredential(ctx, key)
	if c == nil {
		return "<nil>"
	}
	return c.APIKey
}

// tsaOAuth2 returns the OAuth2 field picked by field from the credential
// resolved under key in ctx's run, or "<nil>".
func tsaOAuth2(ctx agent.ReadonlyContext, key string, field func(*toolauth.OAuth2Auth) string) string {
	c := agent.ResolvedCredential(ctx, key)
	if c == nil || c.OAuth2 == nil {
		return "<nil>"
	}
	return field(c.OAuth2)
}

func tsaAccessToken(o *toolauth.OAuth2Auth) string { return o.AccessToken }

func tsaClientID(o *toolauth.OAuth2Auth) string { return o.ClientID }

// tsaTool returns a function tool named name that calls run, when it is not
// nil, and answers {"status": "ran"}.
func tsaTool(t *testing.T, name string, run func(ctx agent.Context) error) tool.Tool {
	t.Helper()
	tl, err := functiontool.New(functiontool.Config{Name: name, Description: "Test tool " + name + "."},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			if run != nil {
				if err := run(ctx); err != nil {
					return nil, err
				}
			}
			return map[string]any{"status": "ran"}, nil
		})
	if err != nil {
		t.Fatalf("functiontool.New(%q): %v", name, err)
	}
	return tl
}

func tsaAgent(t *testing.T, cfg llmagent.Config) agent.Agent {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q): %v", cfg.Name, err)
	}
	return a
}

// tsaAPIKeyConfig is a ready API-key config: its raw credential is used as it
// is.
func tsaAPIKeyConfig(key, apiKey string) *toolauth.Config {
	return &toolauth.Config{
		AuthScheme:        toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Api-Key"},
		RawAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: apiKey},
		CredentialKey:     key,
	}
}

// tsaOAuthConfig is an OAuth2 authorization-code config for client clientID
// of a provider whose token endpoint is tokenURL.
func tsaOAuthConfig(key, clientID, tokenURL string) *toolauth.Config {
	return &toolauth.Config{
		AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2, Flows: &toolauth.OAuthFlows{
			AuthorizationCode: &toolauth.OAuthFlow{
				AuthorizationURL: "https://idp.example/auth",
				TokenURL:         tokenURL,
				Scopes:           map[string]string{"calendar": "Read calendar"},
			},
		}},
		RawAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{
			ClientID: clientID, ClientSecret: "s3cret", TokenEndpointAuthMethod: "client_secret_post",
		}},
		CredentialKey: key,
	}
}

// tsaRunner runs its agent in session "s" of user "u" of app "app".
type tsaRunner struct {
	t *testing.T
	r *runner.Runner
}

func newTsaRunner(t *testing.T, root agent.Agent, creds credentialservice.Service) *tsaRunner {
	t.Helper()
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc, CredentialService: creds})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	return &tsaRunner{t: t, r: r}
}

func (r *tsaRunner) run(content *genai.Content) ([]*session.Event, error) {
	return testutil.CollectEvents(r.r.Run(r.t.Context(), "u", "s", content, agent.RunConfig{}))
}

func (r *tsaRunner) say(text string) ([]*session.Event, error) {
	return r.run(genai.NewContentFromText(text, genai.RoleUser))
}

// tsaCall is what a client reads from one adk_request_credential call.
type tsaCall struct {
	FunctionCallID, CredentialKey, ClientID string
}

func tsaRequestArgs(t *testing.T, call *genai.FunctionCall) toolauth.ToolArguments {
	t.Helper()
	b, err := json.Marshal(call.Args)
	if err != nil {
		t.Fatalf("json.Marshal(args): %v", err)
	}
	var args toolauth.ToolArguments
	if err := json.Unmarshal(b, &args); err != nil {
		t.Fatalf("json.Unmarshal(args): %v", err)
	}
	return args
}

// tsaRequests returns the adk_request_credential calls of events.
func tsaRequests(events []*session.Event) []*genai.FunctionCall {
	var calls []*genai.FunctionCall
	for _, ev := range events {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == toolauth.RequestCredentialFunctionCallName {
				calls = append(calls, p.FunctionCall)
			}
		}
	}
	return calls
}

// tsaCalls reads each adk_request_credential call of events as JSON, the way
// a client does, without the schema checks of toolauth's decoders: a config
// that names a flow without its URLs still reaches the client.
func tsaCalls(t *testing.T, events []*session.Event) []tsaCall {
	t.Helper()
	var got []tsaCall
	for _, call := range tsaRequests(events) {
		b, err := json.Marshal(call.Args)
		if err != nil {
			t.Fatalf("json.Marshal(args): %v", err)
		}
		var args struct {
			FunctionCallID string `json:"functionCallId"`
			AuthConfig     struct {
				CredentialKey     string `json:"credentialKey"`
				RawAuthCredential struct {
					OAuth2 struct {
						ClientID string `json:"clientId"`
					} `json:"oauth2"`
				} `json:"rawAuthCredential"`
			} `json:"authConfig"`
		}
		if err := json.Unmarshal(b, &args); err != nil {
			t.Fatalf("json.Unmarshal(args): %v", err)
		}
		got = append(got, tsaCall{args.FunctionCallID, args.AuthConfig.CredentialKey, args.AuthConfig.RawAuthCredential.OAuth2.ClientID})
	}
	return got
}

// tsaAnswer is what a client sends back once the user has signed in: the
// request's config with the redirect it received, carrying code.
func tsaAnswer(t *testing.T, call *genai.FunctionCall, code string) *genai.Content {
	t.Helper()
	cfg := tsaRequestArgs(t, call).AuthConfig
	o := cfg.ExchangedAuthCredential.OAuth2
	o.RedirectURI = "https://app.example/cb"
	o.AuthResponseURI = o.RedirectURI + "?" + url.Values{"state": {o.State}, "code": {code}}.Encode()
	b, err := json.Marshal(cfg)
	if err != nil {
		t.Fatalf("json.Marshal(answer): %v", err)
	}
	var resp map[string]any
	if err := json.Unmarshal(b, &resp); err != nil {
		t.Fatalf("json.Unmarshal(answer): %v", err)
	}
	return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: call.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: resp,
	}}}}
}

// tsaDeclared returns the names of the functions req declares, in order.
func tsaDeclared(req *model.LLMRequest) []string {
	var names []string
	if req.Config == nil {
		return nil
	}
	for _, gt := range req.Config.Tools {
		for _, d := range gt.FunctionDeclarations {
			names = append(names, d.Name)
		}
	}
	return names
}

// tsaTokenEndpoint is a fake OAuth2 token endpoint that answers every request
// with status, handing out "at-1" on 200, and records the forms it received.
type tsaTokenEndpoint struct {
	*httptest.Server
	mu    sync.Mutex
	forms []url.Values
}

func newTsaTokenEndpoint(t *testing.T, status int) *tsaTokenEndpoint {
	t.Helper()
	e := &tsaTokenEndpoint{}
	e.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := r.ParseForm(); err != nil {
			http.Error(w, "bad form", http.StatusBadRequest)
			return
		}
		e.mu.Lock()
		e.forms = append(e.forms, r.PostForm)
		e.mu.Unlock()
		if status != http.StatusOK {
			http.Error(w, "unavailable", status)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"access_token": "at-1", "token_type": "Bearer", "expires_in": 3600}`)
	}))
	t.Cleanup(e.Close)
	return e
}

func (e *tsaTokenEndpoint) seen() []url.Values {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]url.Values(nil), e.forms...)
}

// tsaFailingService is a credential service whose every call fails with err.
type tsaFailingService struct{ err error }

func (s tsaFailingService) LoadCredential(context.Context, string, string, *toolauth.Config) (*toolauth.Credential, error) {
	return nil, s.err
}

func (s tsaFailingService) SaveCredential(context.Context, string, string, *toolauth.Config) error {
	return s.err
}

func TestToolsetAuth_NoAuthConfig(t *testing.T) {
	// A toolset that is not a tool.AuthenticatedToolset, and one whose
	// AuthConfig returns nil, are skipped; the model is called.
	var rec tsaRecorder
	plainTool, nilAuthTool := tsaTool(t, "plain_tool", nil), tsaTool(t, "nil_auth_tool", nil)
	plain := &tsaToolset{name: "plain", tools: func(ctx agent.ReadonlyContext) []tool.Tool {
		rec.add("plain", tsaAPIKey(ctx, "any"))
		return []tool.Tool{plainTool}
	}}
	nilAuth := &tsaAuthToolset{
		tsaToolset: &tsaToolset{name: "nil_auth", tools: func(ctx agent.ReadonlyContext) []tool.Tool {
			rec.add("nil_auth", tsaAPIKey(ctx, "any"))
			return []tool.Tool{nilAuthTool}
		}},
		config: func(int) *toolauth.Config { return nil },
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
	root := tsaAgent(t, llmagent.Config{
		Name: "root", Model: llm,
		Tools:    []tool.Tool{tsaTool(t, "own_tool", nil)},
		Toolsets: []tool.Toolset{plain, nilAuth},
	})

	events, err := newTsaRunner(t, root, nil).say("hi")
	if err != nil {
		t.Fatalf("run failed: %v", err)
	}

	if len(events) != 1 || events[0].Author != "root" || events[0].Content.Parts[0].Text != "ok" ||
		len(events[0].LongRunningToolIDs) != 0 {
		t.Errorf("events = %v, want one event of root with text \"ok\" and no long-running call", events)
	}
	if calls := tsaRequests(events); len(calls) != 0 {
		t.Errorf("credential requests = %d, want 0", len(calls))
	}
	if len(llm.Requests) != 1 {
		t.Fatalf("model calls = %d, want 1", len(llm.Requests))
	}
	if diff := cmp.Diff([]string{"own_tool", "plain_tool", "nil_auth_tool"}, tsaDeclared(llm.Requests[0])); diff != "" {
		t.Errorf("declared tools mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string][]string{"plain": {"<nil>"}, "nil_auth": {"<nil>"}}, rec.seen); diff != "" {
		t.Errorf("credentials seen while listing mismatch (-want +got):\n%s", diff)
	}
}

func TestToolsetAuth_CredentialAvailable_PerStepAndIsolation(t *testing.T) {
	// The toolset's credential is resolved before every model call and stored
	// by key in the invocation; agent.ResolvedCredential reads it from any
	// context of the run; an agenttool sub-agent runs in a new invocation,
	// which has none; the toolset's config is not written.
	var rec tsaRecorder
	var cfgMu sync.Mutex
	var configs []*toolauth.Config

	op := tsaTool(t, "op", func(ctx agent.Context) error {
		rec.add("op", tsaAPIKey(ctx, "tsa-key"))
		return nil
	})
	probe := tsaTool(t, "probe", func(ctx agent.Context) error {
		rec.add("nested", tsaAPIKey(ctx, "tsa-key"))
		return nil
	})
	nested := tsaAgent(t, llmagent.Config{
		Name: "nested", Description: "Runs probe.",
		Model: &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromFunctionCall("probe", map[string]any{}, genai.RoleModel),
			genai.NewContentFromText("nested done", genai.RoleModel),
		}},
		Tools: []tool.Tool{probe},
	})
	keyed := &tsaAuthToolset{
		tsaToolset: &tsaToolset{name: "keyed", tools: func(ctx agent.ReadonlyContext) []tool.Tool {
			c := agent.ResolvedCredential(ctx, "tsa-key")
			if c == nil {
				rec.add("tools", "<nil>")
				return []tool.Tool{op}
			}
			rec.add("tools", c.APIKey)
			c.APIKey = "mutated"
			return []tool.Tool{op}
		}},
		config: func(call int) *toolauth.Config {
			cfg := tsaAPIKeyConfig("tsa-key", fmt.Sprintf("k-%d", call))
			cfgMu.Lock()
			configs = append(configs, cfg)
			cfgMu.Unlock()
			return cfg
		},
	}
	helper := tsaAgent(t, llmagent.Config{
		Name: "helper", Description: "Helps.",
		Model: &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("helper done", genai.RoleModel)}},
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{func(ctx agent.Context) (*genai.Content, error) {
			rec.add("helper", tsaAPIKey(ctx, "tsa-key"))
			return nil, nil
		}},
	})
	rootLLM := &testutil.MockModel{Responses: []*genai.Content{
		{Role: genai.RoleModel, Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{Name: "op", Args: map[string]any{}}},
			{FunctionCall: &genai.FunctionCall{Name: "nested", Args: map[string]any{"request": "go"}}},
		}},
		genai.NewContentFromFunctionCall("transfer_to_agent", map[string]any{"agent_name": "helper"}, genai.RoleModel),
	}}
	root := tsaAgent(t, llmagent.Config{
		Name: "root", Model: rootLLM,
		Tools:     []tool.Tool{agenttool.New(nested, nil)},
		Toolsets:  []tool.Toolset{keyed},
		SubAgents: []agent.Agent{helper},
		BeforeModelCallbacks: []llmagent.BeforeModelCallback{func(ctx agent.Context, _ *model.LLMRequest) (*model.LLMResponse, error) {
			rec.add("model", tsaAPIKey(ctx, "tsa-key"))
			return nil, nil
		}},
	})

	events, err := newTsaRunner(t, root, nil).say("hi")
	if err != nil {
		t.Fatalf("run failed: %v", err)
	}

	if calls := tsaRequests(events); len(calls) != 0 {
		t.Errorf("credential requests = %d, want 0", len(calls))
	}
	if got := events[len(events)-1]; got.Author != "helper" || got.Content.Parts[0].Text != "helper done" {
		t.Errorf("last event = %v, want helper's \"helper done\"", got)
	}
	want := map[string][]string{
		"tools":  {"k-1", "k-2"},
		"op":     {"k-1"},
		"model":  {"k-1", "k-2"},
		"helper": {"k-2"},
		"nested": {"<nil>"},
	}
	if diff := cmp.Diff(want, rec.seen); diff != "" {
		t.Errorf("credentials seen mismatch (-want +got):\n%s", diff)
	}
	if got := agent.ResolvedCredential(nil, "tsa-key"); got != nil {
		t.Errorf("ResolvedCredential(nil) = %+v, want nil", got)
	}
	if len(configs) != 2 {
		t.Fatalf("AuthConfig calls = %d, want 2", len(configs))
	}
	if configs[0].ExchangedAuthCredential != nil || configs[1].ExchangedAuthCredential != nil {
		t.Errorf("ExchangedAuthCredential after the run = %+v, %+v, want nil, nil",
			configs[0].ExchangedAuthCredential, configs[1].ExchangedAuthCredential)
	}
}

func TestToolsetAuth_RequestCredentialEventAndDeduplication(t *testing.T) {
	// One event authored by the agent, with the requests keyed by prefix +
	// toolset name (a name keeps its first place and its last config), and the
	// invocation ended; one call per credential key, all long-running; no
	// secrets, an authorization URI.
	type spec struct{ name, key, clientID string }
	for _, tc := range []struct {
		name      string
		toolsets  []spec
		withReady bool
		want      []tsaCall
		wantReady string
	}{
		{
			name:      "one toolset whose name has a space",
			toolsets:  []spec{{"calendar tools", "cal-key", "cid-cal"}},
			want:      []tsaCall{{"_adk_toolset_auth_calendar tools", "cal-key", "cid-cal"}},
			wantReady: "<nil>",
		},
		{
			name:      "two names, one credential key",
			toolsets:  []spec{{"a", "k", "cid-1"}, {"b", "k", "cid-2"}},
			want:      []tsaCall{{"_adk_toolset_auth_a", "k", "cid-1"}},
			wantReady: "<nil>",
		},
		{
			name:      "one name twice, and a ready toolset",
			toolsets:  []spec{{"same", "k1", "cid-1"}, {"other", "k3", "cid-3"}, {"same", "k2", "cid-2"}},
			withReady: true,
			want:      []tsaCall{{"_adk_toolset_auth_same", "k2", "cid-2"}, {"_adk_toolset_auth_other", "k3", "cid-3"}},
			wantReady: "rk-1",
		},
		{
			name:      "two names, two keys",
			toolsets:  []spec{{"a", "k1", "cid-1"}, {"b", "k2", "cid-2"}},
			want:      []tsaCall{{"_adk_toolset_auth_a", "k1", "cid-1"}, {"_adk_toolset_auth_b", "k2", "cid-2"}},
			wantReady: "<nil>",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var sets []*tsaToolset
			var toolsets []tool.Toolset
			for _, s := range tc.toolsets {
				ts := &tsaAuthToolset{
					tsaToolset: &tsaToolset{name: s.name},
					config: func(int) *toolauth.Config {
						return tsaOAuthConfig(s.key, s.clientID, "https://idp.example/token")
					},
				}
				sets = append(sets, ts.tsaToolset)
				toolsets = append(toolsets, ts)
			}
			if tc.withReady {
				ready := &tsaAuthToolset{
					tsaToolset: &tsaToolset{name: "ready"},
					config:     func(int) *toolauth.Config { return tsaAPIKeyConfig("ready-key", "rk-1") },
				}
				sets = append(sets, ready.tsaToolset)
				toolsets = append(toolsets, ready)
			}
			var invocationID, readyKey string
			llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("unexpected", genai.RoleModel)}}
			root := tsaAgent(t, llmagent.Config{
				Name: "assistant", Model: llm, Toolsets: toolsets,
				BeforeAgentCallbacks: []agent.BeforeAgentCallback{func(ctx agent.Context) (*genai.Content, error) {
					invocationID = ctx.InvocationID()
					return nil, nil
				}},
				AfterAgentCallbacks: []agent.AfterAgentCallback{func(ctx agent.Context) (*genai.Content, error) {
					readyKey = tsaAPIKey(ctx, "ready-key")
					return nil, nil
				}},
			})

			events, err := newTsaRunner(t, root, nil).say("hi")
			if err != nil {
				t.Fatalf("run failed: %v", err)
			}

			if len(events) != 1 {
				t.Fatalf("events = %d, want 1: %v", len(events), events)
			}
			ev := events[0]
			if ev.Author != "assistant" || ev.InvocationID != invocationID || ev.Content.Role != "model" {
				t.Errorf("event author, invocation, role = %q, %q, %q; want \"assistant\", %q, \"model\"",
					ev.Author, ev.InvocationID, ev.Content.Role, invocationID)
			}
			var ids []string
			for _, p := range ev.Content.Parts {
				if p.FunctionCall == nil || p.FunctionCall.Name != toolauth.RequestCredentialFunctionCallName {
					t.Fatalf("event part %+v, want an adk_request_credential call", p)
				}
				ids = append(ids, p.FunctionCall.ID)
			}
			if diff := cmp.Diff(ids, ev.LongRunningToolIDs); diff != "" {
				t.Errorf("LongRunningToolIDs mismatch, want every call id (-calls +long-running):\n%s", diff)
			}
			if diff := cmp.Diff(tc.want, tsaCalls(t, events)); diff != "" {
				t.Errorf("credential requests mismatch (-want +got):\n%s", diff)
			}
			for _, call := range tsaRequests(events) {
				cfg := tsaRequestArgs(t, call).AuthConfig
				ex := cfg.ExchangedAuthCredential.OAuth2
				if !strings.HasPrefix(ex.AuthURI, "https://idp.example/auth?") || ex.State == "" {
					t.Errorf("request %s: authUri set = %t, state set = %t; want a link to https://idp.example/auth with a state",
						call.ID, strings.HasPrefix(ex.AuthURI, "https://idp.example/auth?"), ex.State != "")
				}
				if cfg.RawAuthCredential.OAuth2.ClientSecret != "" || ex.ClientSecret != "" {
					t.Errorf("request %s carries a client secret, want none", call.ID)
				}
			}
			if readyKey != tc.wantReady {
				t.Errorf("after-agent callback read %q under ready-key, want %q", readyKey, tc.wantReady)
			}
			if len(llm.Requests) != 0 {
				t.Errorf("model calls = %d, want 0", len(llm.Requests))
			}
			for i, s := range sets {
				if listed, requests := s.counts(); listed != 0 || requests != 0 {
					t.Errorf("toolset %d (%s): listed %d times, request hook ran %d times; want 0, 0", i, s.name, listed, requests)
				}
			}
		})
	}
}

func TestToolsetAuth_SignInResumeAndCredentialLifetime(t *testing.T) {
	// The answer to a toolset's request is stored and reruns no tool call; the
	// credential manager exchanges the code and saves the credential to a
	// credential service; the answer is read from temp: state, which a new
	// invocation does not carry.
	for _, tc := range []struct {
		name  string
		creds credentialservice.Service
		// After the third run, which sends a new message.
		wantThirdRequests int
		wantModelCalls    int
		wantListed        []string
	}{
		{
			name:              "without credential service",
			wantThirdRequests: 1,
			wantModelCalls:    1,
			wantListed:        []string{"at-1"},
		},
		{
			name:              "with credential service",
			creds:             credentialservice.InMemoryService(),
			wantThirdRequests: 0,
			wantModelCalls:    2,
			wantListed:        []string{"at-1", "at-1"},
		},
		{
			name:              "with session-state credential service",
			creds:             sessionstate.New(),
			wantThirdRequests: 0,
			wantModelCalls:    2,
			wantListed:        []string{"at-1", "at-1"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			endpoint := newTsaTokenEndpoint(t, http.StatusOK)
			var rec tsaRecorder
			listEvents := tsaTool(t, "list_events", nil)
			calendar := &tsaAuthToolset{
				tsaToolset: &tsaToolset{name: "calendar tools", tools: func(ctx agent.ReadonlyContext) []tool.Tool {
					rec.add("listed", tsaOAuth2(ctx, "cal-key", tsaAccessToken))
					return []tool.Tool{listEvents}
				}},
				config: func(int) *toolauth.Config { return tsaOAuthConfig("cal-key", "app", endpoint.URL) },
			}
			llm := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromText("done", genai.RoleModel),
				genai.NewContentFromText("done again", genai.RoleModel),
			}}
			r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{calendar}}), tc.creds)

			first, err := r.say("hi")
			if err != nil {
				t.Fatalf("first run failed: %v", err)
			}
			requests := tsaRequests(first)
			if diff := cmp.Diff([]tsaCall{{"_adk_toolset_auth_calendar tools", "cal-key", "app"}}, tsaCalls(t, first)); diff != "" {
				t.Fatalf("first run's credential requests mismatch (-want +got):\n%s", diff)
			}
			if listed, _ := calendar.counts(); len(llm.Requests) != 0 || listed != 0 {
				t.Errorf("first run: model calls = %d, listings = %d; want 0, 0", len(llm.Requests), listed)
			}

			second, err := r.run(tsaAnswer(t, requests[0], "c0de"))
			if err != nil {
				t.Fatalf("second run failed: %v", err)
			}
			wantForm := url.Values{
				"grant_type":    {"authorization_code"},
				"code":          {"c0de"},
				"redirect_uri":  {"https://app.example/cb"},
				"client_id":     {"app"},
				"client_secret": {"s3cret"},
			}
			if diff := cmp.Diff([]url.Values{wantForm}, endpoint.seen()); diff != "" {
				t.Errorf("token requests mismatch (-want +got):\n%s", diff)
			}
			if len(second) != 1 || second[0].Content.Parts[0].Text != "done" {
				t.Errorf("second run's events = %v, want only the model's \"done\"", second)
			}
			if diff := cmp.Diff([]string{"at-1"}, rec.get("listed")); diff != "" {
				t.Errorf("second run: tokens seen while listing mismatch (-want +got):\n%s", diff)
			}
			if len(llm.Requests) != 1 {
				t.Fatalf("second run: model calls = %d, want 1", len(llm.Requests))
			}
			if diff := cmp.Diff([]string{"list_events"}, tsaDeclared(llm.Requests[0])); diff != "" {
				t.Errorf("second run: declared tools mismatch (-want +got):\n%s", diff)
			}

			third, err := r.say("again")
			if err != nil {
				t.Fatalf("third run failed: %v", err)
			}
			if got := len(tsaRequests(third)); got != tc.wantThirdRequests {
				t.Errorf("third run: credential requests = %d, want %d", got, tc.wantThirdRequests)
			}
			if len(llm.Requests) != tc.wantModelCalls {
				t.Errorf("model calls after the third run = %d, want %d", len(llm.Requests), tc.wantModelCalls)
			}
			if diff := cmp.Diff(tc.wantListed, rec.get("listed")); diff != "" {
				t.Errorf("tokens seen while listing after the third run mismatch (-want +got):\n%s", diff)
			}
			if got := len(endpoint.seen()); got != 1 {
				t.Errorf("token requests after the third run = %d, want 1", got)
			}
		})
	}
}

func TestToolsetAuth_Errors(t *testing.T) {
	// Only an *authhandler.ConfigError of the credential manager turns into a
	// request; building the request fails when it cannot be built; the
	// manager returns a credential whose exchange failed. The run fails for a
	// config without a scheme type and for the schemes adk-go does not
	// support (service account).
	errBoom := errors.New("boom")
	failing := newTsaTokenEndpoint(t, http.StatusInternalServerError)
	failingMeta := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "not found", http.StatusNotFound)
	}))
	t.Cleanup(failingMeta.Close)
	clientCredentials := &toolauth.Config{
		AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2, Flows: &toolauth.OAuthFlows{
			ClientCredentials: &toolauth.OAuthFlow{TokenURL: failing.URL},
		}},
		RawAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{
			ClientID: "cid-cc", ClientSecret: "s3cret",
		}},
		CredentialKey: "cc-key",
	}
	for _, tc := range []struct {
		name           string
		cfg            *toolauth.Config
		creds          credentialservice.Service
		key            string // the key the toolset reads its credential under
		wantErr        string
		wantBoom       bool
		wantRequests   []tsaCall
		wantModelCalls int
		wantListed     []string
	}{
		{
			name:         "custom scheme asks",
			cfg:          &toolauth.Config{AuthScheme: toolauth.Scheme{Type: "myScheme"}, CredentialKey: "ck"},
			key:          "ck",
			wantRequests: []tsaCall{{"_adk_toolset_auth_ts", "ck", ""}},
		},
		{
			name: "oauth2 without raw credential fails building the request",
			cfg: &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2, Flows: &toolauth.OAuthFlows{
				AuthorizationCode: &toolauth.OAuthFlow{AuthorizationURL: "https://idp.example/auth", TokenURL: "https://idp.example/token"},
			}}},
			wantErr: "authhandler: oauth2 auth scheme requires a raw auth credential",
		},
		{
			name: "oauth2 raw credential without oauth2 field fails building the request",
			cfg: &toolauth.Config{
				AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2, Flows: &toolauth.OAuthFlows{
					AuthorizationCode: &toolauth.OAuthFlow{AuthorizationURL: "https://idp.example/auth", TokenURL: "https://idp.example/token"},
				}},
				RawAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2},
			},
			wantErr: "authhandler: oauth2 auth scheme requires oauth2 in the raw auth credential",
		},
		{
			name: "missing oauth urls ask",
			cfg: &toolauth.Config{
				AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2, Flows: &toolauth.OAuthFlows{Implicit: &toolauth.OAuthFlow{}}},
				RawAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{
					ClientID: "cid", AuthURI: "https://idp.example/login",
				}},
				CredentialKey: "missing-url-key",
			},
			key:          "missing-url-key",
			wantRequests: []tsaCall{{"_adk_toolset_auth_ts", "missing-url-key", "cid"}},
		},
		{
			name:     "credential service failure fails the run",
			cfg:      tsaOAuthConfig("svc-key", "app", "https://idp.example/token"),
			creds:    tsaFailingService{err: errBoom},
			wantErr:  `toolset "ts": authtool: load credential: boom`,
			wantBoom: true,
		},
		{
			name:           "failed exchange beside a credential uses the credential",
			cfg:            clientCredentials,
			key:            "cc-key",
			wantModelCalls: 1,
			wantListed:     []string{"cid-cc"},
		},
		{
			name:    "config without scheme type fails the run",
			cfg:     &toolauth.Config{CredentialKey: "zk"},
			wantErr: `toolset "ts": authtool: NewCredentialManager needs an auth scheme with a type`,
		},
		{
			name: "service account fails the run",
			cfg: &toolauth.Config{
				AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"},
				RawAuthCredential: &toolauth.Credential{
					AuthType:       toolauth.CredentialTypeServiceAccount,
					ServiceAccount: &toolauth.ServiceAccount{UseDefaultCredential: true},
				},
			},
			wantErr: `toolset "ts": service account is not supported`,
		},
		{
			name: "oauth2 auto-discovery failure without auth URI fails building the request",
			cfg: &toolauth.Config{
				AuthScheme: toolauth.Scheme{
					Type: toolauth.SchemeTypeOAuth2, IssuerURL: failingMeta.URL,
					Flows: &toolauth.OAuthFlows{Implicit: &toolauth.OAuthFlow{}},
				},
				RawAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid"}},
			},
			wantErr: "authhandler: no OAuth2 flow declares an authorization endpoint",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var rec tsaRecorder
			ts := &tsaAuthToolset{
				tsaToolset: &tsaToolset{name: "ts", tools: func(ctx agent.ReadonlyContext) []tool.Tool {
					rec.add("listed", tsaOAuth2(ctx, tc.key, tsaClientID))
					return nil
				}},
				config: func(int) *toolauth.Config { return tc.cfg },
			}
			llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
			r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{ts}}), tc.creds)

			events, err := r.say("hi")

			gotErr := ""
			if err != nil {
				gotErr = err.Error()
			}
			if gotErr != tc.wantErr {
				t.Errorf("run error = %q, want %q", gotErr, tc.wantErr)
			}
			if got := errors.Is(err, errBoom); got != tc.wantBoom {
				t.Errorf("errors.Is(run error, the service's error) = %t, want %t", got, tc.wantBoom)
			}
			if diff := cmp.Diff(tc.wantRequests, tsaCalls(t, events)); diff != "" {
				t.Errorf("credential requests mismatch (-want +got):\n%s", diff)
			}
			if len(llm.Requests) != tc.wantModelCalls {
				t.Errorf("model calls = %d, want %d", len(llm.Requests), tc.wantModelCalls)
			}
			if diff := cmp.Diff(tc.wantListed, rec.get("listed")); diff != "" {
				t.Errorf("client IDs seen while listing mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToolsetAuth_Errors_MissingOAuthURLClientAndResume(t *testing.T) {
	// When a toolset's OAuth2 flow lacks its required URL and the scheme has
	// no IssuerURL, the credential manager reports the config as invalid, and
	// the run turns that into an adk_request_credential event, since the raw
	// credential supplies an authorization URI.
	//
	// A clientCredentials flow with an empty tokenUrl: the client decodes
	// toolauth.ToolArguments and sends back an exchangedAuthCredential, which
	// the resume run stores under "temp:" + key; the credential manager then
	// checks the config before it reads session state, reports it as invalid
	// again, and the run emits another adk_request_credential event with 0
	// model calls.
	//
	// An implicit flow with an empty authorizationUrl hits
	// toolauth.OAuthFlows.UnmarshalJSON's refusal of an empty
	// authorizationUrl, both when a client decodes toolauth.ToolArguments and
	// when authPreprocessor's issuedCredentialRequests decodes the session's
	// request event on resume.
	for _, tc := range []struct {
		name            string
		flows           *toolauth.OAuthFlows
		key             string
		wantDecodeErr   string
		wantResumeErr   string
		wantResumeCalls []tsaCall
	}{
		{
			name:          "implicit without authorizationUrl refuses client decode and resume",
			flows:         &toolauth.OAuthFlows{Implicit: &toolauth.OAuthFlow{}},
			key:           "missing-auth-url-key",
			wantDecodeErr: "toolauth: OAuthFlows: implicit flow needs authorizationUrl",
			wantResumeErr: "toolauth: OAuthFlows: implicit flow needs authorizationUrl",
		},
		{
			name:            "clientCredentials with empty tokenUrl decodes, stores answer, and asks again on resume",
			flows:           &toolauth.OAuthFlows{ClientCredentials: &toolauth.OAuthFlow{}},
			key:             "missing-token-url-key",
			wantResumeCalls: []tsaCall{{"_adk_toolset_auth_ts", "missing-token-url-key", "cid"}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := &toolauth.Config{
				AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2, Flows: tc.flows},
				RawAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{
					ClientID: "cid", AuthURI: "https://idp.example/login",
				}},
				CredentialKey: tc.key,
			}
			ts := &tsaAuthToolset{
				tsaToolset: &tsaToolset{name: "ts"},
				config:     func(int) *toolauth.Config { return cfg },
			}
			llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
			r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{ts}}), nil)

			first, err := r.say("hi")
			if err != nil {
				t.Fatalf("first run failed: %v", err)
			}
			if diff := cmp.Diff([]tsaCall{{"_adk_toolset_auth_ts", tc.key, "cid"}}, tsaCalls(t, first)); diff != "" {
				t.Fatalf("first run's credential requests mismatch (-want +got):\n%s", diff)
			}

			call := tsaRequests(first)[0]
			b, err := json.Marshal(call.Args)
			if err != nil {
				t.Fatalf("json.Marshal(args): %v", err)
			}
			var decoded toolauth.ToolArguments
			decodeErr := json.Unmarshal(b, &decoded)
			gotDecodeErr := ""
			if decodeErr != nil {
				gotDecodeErr = decodeErr.Error()
			}
			if gotDecodeErr != tc.wantDecodeErr {
				t.Errorf("client json.Unmarshal(toolauth.ToolArguments) error = %q, want %q", gotDecodeErr, tc.wantDecodeErr)
			}

			resp := maps.Clone(call.Args["authConfig"].(map[string]any))
			resp["exchangedAuthCredential"] = map[string]any{
				"authType": "oauth2",
				"oauth2":   map[string]any{"accessToken": "tok-1"},
			}
			answer := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
				ID: call.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: resp,
			}}}}

			second, resumeErr := r.run(answer)
			if tc.wantResumeErr != "" {
				if resumeErr == nil || !strings.HasSuffix(resumeErr.Error(), tc.wantResumeErr) {
					t.Errorf("resume run error = %v, want suffix %q", resumeErr, tc.wantResumeErr)
				}
			} else if resumeErr != nil {
				t.Errorf("resume run error = %v, want nil", resumeErr)
			}
			if diff := cmp.Diff(tc.wantResumeCalls, tsaCalls(t, second)); diff != "" {
				t.Errorf("resume run credential requests mismatch (-want +got):\n%s", diff)
			}
			if len(llm.Requests) != 0 {
				t.Errorf("model calls = %d, want 0", len(llm.Requests))
			}
		})
	}
}

// tsaLiveServer is a fake Gemini Live API server that counts the connections
// it accepted. On each it completes the setup, sends one model turn that
// completes, and reads until the client closes it.
type tsaLiveServer struct {
	client *genai.Client

	mu          sync.Mutex
	connections int
}

func newTsaLiveServer(t *testing.T) *tsaLiveServer {
	t.Helper()
	s := &tsaLiveServer{}
	var upgrader websocket.Upgrader
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		s.mu.Lock()
		s.connections++
		s.mu.Unlock()
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
		for _, m := range []string{`{"setupComplete":{}}`, `{"serverContent":{"modelTurn":{"parts":[{"text":"connected"}],"role":"model"},"turnComplete":true}}`} {
			if err := conn.WriteMessage(websocket.TextMessage, []byte(m)); err != nil {
				return
			}
		}
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	}))
	t.Cleanup(server.Close)
	client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(server.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("genai.NewClient: %v", err)
	}
	s.client = client
	return s
}

func (s *tsaLiveServer) accepted() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.connections
}

// runTsaLive runs root through runner.RunLive until the stream ends or yields
// an event that completes a turn, and returns the events and the stream's
// error.
func runTsaLive(t *testing.T, root agent.Agent) ([]*session.Event, error) {
	t.Helper()
	r := newTsaLiveRunner(t, root)
	sess, stream, err := r.RunLive(t.Context(), "u", "s", agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("runner.RunLive: %v", err)
	}
	var events []*session.Event
	var streamErr error
	for ev, err := range stream {
		if err != nil {
			streamErr = err
			break
		}
		events = append(events, ev)
		if ev.TurnComplete {
			break
		}
	}
	if err := sess.Close(); err != nil {
		t.Errorf("LiveSession.Close: %v", err)
	}
	return events, streamErr
}

func TestToolsetAuth_RunLive_StopsBeforeConnect(t *testing.T) {
	// The live flow does not connect when a request processor ended the
	// invocation.
	server := newTsaLiveServer(t)
	liveTS := &tsaAuthToolset{
		tsaToolset: &tsaToolset{name: "live_ts"},
		config: func(int) *toolauth.Config {
			return tsaOAuthConfig("live-key", "cid-live", "https://idp.example/token")
		},
	}
	root := tsaAgent(t, llmagent.Config{Name: "assistant", Model: &tsaLiveModel{client: server.client}, Toolsets: []tool.Toolset{liveTS}})

	events, err := runTsaLive(t, root)
	if err != nil {
		t.Errorf("stream error = %v, want none", err)
	}
	if diff := cmp.Diff([]tsaCall{{"_adk_toolset_auth_live_ts", "live-key", "cid-live"}}, tsaCalls(t, events)); diff != "" || len(events) != 1 {
		t.Errorf("stream yielded %d events, want only the credential request (-want +got):\n%s", len(events), diff)
	}
	if listed, _ := liveTS.counts(); server.accepted() != 0 || listed != 0 {
		t.Errorf("live connections = %d, listings = %d; want 0, 0", server.accepted(), listed)
	}
}

func TestToolsetAuth_RunLive_ListsWithResolvedCredential(t *testing.T) {
	// The live flow runs the same request processors before it connects,
	// toolset authentication among them, so a live run's toolset lists with
	// its resolved credential (agent.ResolvedCredential).
	server := newTsaLiveServer(t)
	var rec tsaRecorder
	liveTS := &tsaAuthToolset{
		tsaToolset: &tsaToolset{name: "live_ts", tools: func(ctx agent.ReadonlyContext) []tool.Tool {
			rec.add("listed", tsaAPIKey(ctx, "live-key"))
			return nil
		}},
		config: func(int) *toolauth.Config { return tsaAPIKeyConfig("live-key", "k-1") },
	}
	root := tsaAgent(t, llmagent.Config{Name: "assistant", Model: &tsaLiveModel{client: server.client}, Toolsets: []tool.Toolset{liveTS}})

	events, err := runTsaLive(t, root)
	if err != nil {
		t.Errorf("stream error = %v, want none", err)
	}
	if calls := tsaRequests(events); len(calls) != 0 {
		t.Errorf("credential requests = %d, want 0", len(calls))
	}
	if diff := cmp.Diff([]string{"k-1"}, rec.get("listed")); diff != "" {
		t.Errorf("API keys seen while listing mismatch (-want +got):\n%s", diff)
	}
	if got := server.accepted(); got != 1 {
		t.Errorf("live connections = %d, want 1", got)
	}
}

// tsaTranscript describes each event the way a user reads it: the author,
// then each part as a call, a response with its body, or text.
func tsaTranscript(t *testing.T, events []*session.Event) []string {
	t.Helper()
	var lines []string
	for _, ev := range events {
		var parts []string
		if ev.Content != nil {
			for _, p := range ev.Content.Parts {
				switch {
				case p.FunctionCall != nil:
					parts = append(parts, "call "+p.FunctionCall.Name)
				case p.FunctionResponse != nil:
					b, err := json.Marshal(p.FunctionResponse.Response)
					if err != nil {
						t.Fatalf("json.Marshal(response): %v", err)
					}
					parts = append(parts, "response "+p.FunctionResponse.Name+" "+string(b))
				case p.Text != "":
					parts = append(parts, "text "+p.Text)
				}
			}
		}
		lines = append(lines, ev.Author+": "+strings.Join(parts, ", "))
	}
	return lines
}

// tsaToolCredential is the API-key credential tsaNeedsEUC asks the user for.
var tsaToolCredential = &toolauth.Config{
	AuthScheme:    toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Tool"},
	CredentialKey: "tool-key",
}

// tsaNeedsEUC returns the tool needs_euc, which asks for tsaToolCredential
// and answers {"status": "pending"} until the user's answer has given it, then
// answers {"status": "ran"}. It records each run in rec under "tool runs".
func tsaNeedsEUC(t *testing.T, rec *tsaRecorder) tool.Tool {
	t.Helper()
	tl, err := functiontool.New(functiontool.Config{Name: "needs_euc", Description: "Needs an end-user credential."},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			cred, err := authflow.GetAuthResponse(ctx, tsaToolCredential)
			if err != nil {
				return nil, err
			}
			if cred == nil {
				rec.add("tool runs", "needs_euc:asks")
				return map[string]any{"status": "pending"}, authflow.RequestCredential(ctx, tsaToolCredential)
			}
			rec.add("tool runs", "needs_euc:ran")
			return map[string]any{"status": "ran"}, nil
		})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}
	return tl
}

// tsaAPIKeyAnswer answers the one adk_request_credential call of first with
// the API key "user-key".
func tsaAPIKeyAnswer(t *testing.T, first []*session.Event) *genai.Content {
	t.Helper()
	return tsaExchangedAnswer(t, first, map[string]any{"authType": "apiKey", "apiKey": "user-key"})
}

// tsaBearerAnswer answers the one adk_request_credential call of first with
// the HTTP bearer token "tok-1".
func tsaBearerAnswer(t *testing.T, first []*session.Event) *genai.Content {
	t.Helper()
	return tsaExchangedAnswer(t, first, map[string]any{"authType": "http", "http": map[string]any{
		"scheme": "bearer", "credentials": map[string]any{"token": "tok-1"},
	}})
}

// tsaExchangedAnswer answers the one adk_request_credential call of first
// with the request's config carrying exchanged as its exchanged credential.
func tsaExchangedAnswer(t *testing.T, first []*session.Event, exchanged map[string]any) *genai.Content {
	t.Helper()
	requests := tsaRequests(first)
	if len(requests) != 1 {
		t.Fatalf("first run's credential requests = %d, want 1", len(requests))
	}
	resp := maps.Clone(requests[0].Args["authConfig"].(map[string]any))
	resp["exchangedAuthCredential"] = exchanged
	return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: requests[0].ID, Name: toolauth.RequestCredentialFunctionCallName, Response: resp,
	}}}}
}

// tsaRunAll returns the events of one run of r in session "s" of user "u",
// events without content included (a resumable runner ends a resumed run with
// one), and the error that ended it.
func tsaRunAll(t *testing.T, r *runner.Runner, content *genai.Content) ([]*session.Event, error) {
	t.Helper()
	var events []*session.Event
	for ev, err := range r.Run(t.Context(), "u", "s", content, agent.RunConfig{}) {
		if err != nil {
			return events, err
		}
		events = append(events, ev)
	}
	return events, nil
}

func TestToolsetAuth_RerunListsToolsetsWithResolvedCredentials(t *testing.T) {
	// A call that resumes after the user's answer runs with the tools the
	// agent's toolsets list once toolset authentication has resolved this
	// invocation's credentials. After a credential answer, a credential answer
	// that resumes the invocation, and a confirmation, the call runs, the
	// model call that follows receives the tool, and AuthConfig runs once per
	// step.
	for _, tc := range []struct {
		name      string
		resumable bool
		// config is the toolset's config; nil means the ready API key "k-1".
		config  *toolauth.Config
		newTool func(t *testing.T, rec *tsaRecorder) tool.Tool
		// signIn, when set, answers the toolset's own credential request
		// that ends the first run; the run it starts pauses the call.
		signIn func(t *testing.T, first []*session.Event) *genai.Content
		// answer returns the message that resumes the call first's events paused.
		answer func(t *testing.T, first []*session.Event) *genai.Content
		want   []string
		// wantRequests are the functionCallIds of the second run's
		// credential requests.
		wantRequests    []string
		wantModelTools  [][]string
		wantConfigCalls int
	}{
		{
			name:            "S1 credential answer",
			newTool:         tsaNeedsEUC,
			answer:          tsaAPIKeyAnswer,
			want:            []string{`assistant: response needs_euc {"status":"ran"}`, "assistant: text done"},
			wantModelTools:  [][]string{{"needs_euc"}, {"needs_euc"}},
			wantConfigCalls: 2,
		},
		{
			// The toolset's credential is a user answer with no credential
			// service, so it is absent on the step that answers the tool's
			// request. The rerun skips the unauthenticated toolset and lets
			// toolsetAuthProcessor prompt for sign-in instead of recording a
			// tool-not-found response.
			name:            "toolset credential gone on the resume step",
			config:          &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "tsa-key"},
			newTool:         tsaNeedsEUC,
			signIn:          tsaBearerAnswer,
			answer:          tsaAPIKeyAnswer,
			want:            []string{"assistant: call adk_request_credential"},
			wantRequests:    []string{"_adk_toolset_auth_keyed"},
			wantModelTools:  [][]string{{"needs_euc"}},
			wantConfigCalls: 3,
		},
		{
			name: "S3 confirmation",
			newTool: func(t *testing.T, rec *tsaRecorder) tool.Tool {
				tl, err := functiontool.New(functiontool.Config{Name: "gated_op", Description: "Needs confirmation.", RequireConfirmation: true},
					func(agent.Context, struct{}) (map[string]any, error) {
						rec.add("tool runs", "gated_op:ran")
						return map[string]any{"status": "ran"}, nil
					})
				if err != nil {
					t.Fatalf("functiontool.New: %v", err)
				}
				return tl
			},
			answer: func(t *testing.T, first []*session.Event) *genai.Content {
				var id string
				for _, ev := range first {
					for _, p := range ev.Content.Parts {
						if p.FunctionCall != nil && p.FunctionCall.Name == "adk_request_confirmation" {
							id = p.FunctionCall.ID
						}
					}
				}
				if id == "" {
					t.Fatalf("first run asked for no confirmation: %v", tsaTranscript(t, first))
				}
				return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
					ID: id, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true},
				}}}}
			},
			want:            []string{`assistant: response gated_op {"status":"ran"}`, "assistant: text done"},
			wantModelTools:  [][]string{{"gated_op"}, {"gated_op"}},
			wantConfigCalls: 2,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var rec tsaRecorder
			gated := tc.newTool(t, &rec)
			configCalls := 0
			keyed := &tsaAuthToolset{
				tsaToolset: &tsaToolset{name: "keyed", tools: func(ctx agent.ReadonlyContext) []tool.Tool {
					if agent.ResolvedCredential(ctx, "tsa-key") == nil {
						rec.add("listed", "none")
						return nil
					}
					rec.add("listed", "k-1")
					return []tool.Tool{gated}
				}},
				config: func(call int) *toolauth.Config {
					configCalls = call
					if tc.config != nil {
						return tc.config
					}
					return tsaAPIKeyConfig("tsa-key", "k-1")
				},
			}
			llm := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromFunctionCall(gated.Name(), map[string]any{}, genai.RoleModel),
				genai.NewContentFromText("done", genai.RoleModel),
			}}
			root := tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{keyed}})
			svc := session.InMemoryService()
			if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
				t.Fatalf("session.Create: %v", err)
			}
			r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
			if err != nil {
				t.Fatalf("runner.New: %v", err)
			}

			first, err := tsaRunAll(t, r, genai.NewContentFromText("hi", genai.RoleUser))
			if err != nil {
				t.Fatalf("first run failed: %v", err)
			}
			if tc.signIn != nil {
				t.Logf("toolset request run events: %q, listings: %q", tsaTranscript(t, first), rec.get("listed"))
				if first, err = tsaRunAll(t, r, tc.signIn(t, first)); err != nil {
					t.Fatalf("sign-in run failed: %v", err)
				}
			}
			t.Logf("run 1 events: %q, listings: %q, tool runs: %q", tsaTranscript(t, first), rec.get("listed"), rec.get("tool runs"))
			firstListings, firstRuns := len(rec.get("listed")), len(rec.get("tool runs"))

			second, err := tsaRunAll(t, r, tc.answer(t, first))
			var modelTools [][]string
			for _, req := range llm.Requests {
				modelTools = append(modelTools, tsaDeclared(req))
			}
			t.Logf("run 2 events: %q, error: %v, listings: %q, tool runs: %q, model calls (tools received): %q",
				tsaTranscript(t, second), err, rec.get("listed")[firstListings:], rec.get("tool runs")[firstRuns:], modelTools)
			if err != nil {
				t.Fatalf("second run failed: %v", err)
			}

			if diff := cmp.Diff(tc.want, tsaTranscript(t, second)); diff != "" {
				t.Errorf("second run's events mismatch (-want +got):\n%s", diff)
			}
			var requestIDs []string
			for _, call := range tsaRequests(second) {
				requestIDs = append(requestIDs, tsaRequestArgs(t, call).FunctionCallID)
			}
			if diff := cmp.Diff(tc.wantRequests, requestIDs); diff != "" {
				t.Errorf("second run's credential requests (functionCallId) mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantModelTools, modelTools); diff != "" {
				t.Errorf("tools each model call received mismatch (-want +got):\n%s", diff)
			}
			if configCalls != tc.wantConfigCalls {
				t.Errorf("AuthConfig calls = %d, want %d (one per step)", configCalls, tc.wantConfigCalls)
			}
		})
	}
}

func TestToolsetAuth_RerunRunsBeforeToolsetCredentialError(t *testing.T) {
	// When the toolset's credential cannot be resolved on the step the user's
	// answer reruns a call, the rerun's response comes first and the error
	// ends the run after it: the authentication preprocessor reruns the call
	// before toolset authentication fails.
	var rec tsaRecorder
	needsEUC := tsaNeedsEUC(t, &rec)
	keyed := &tsaAuthToolset{
		tsaToolset: &tsaToolset{name: "keyed", tools: func(agent.ReadonlyContext) []tool.Tool {
			return nil
		}},
		// The first step resolves a ready API key; the resume step asks the
		// failing credential service.
		config: func(call int) *toolauth.Config {
			if call == 1 {
				return tsaAPIKeyConfig("tsa-key", "k-1")
			}
			return tsaOAuthConfig("tsa-key", "app", "https://idp.example/token")
		},
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("needs_euc", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	errDown := errors.New("credential service down")
	r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Tools: []tool.Tool{needsEUC}, Toolsets: []tool.Toolset{keyed}}), tsaFailingService{err: errDown})

	first, err := r.say("hi")
	if err != nil {
		t.Fatalf("first run failed: %v", err)
	}
	second, err := tsaRunAll(t, r.r, tsaAPIKeyAnswer(t, first))

	if diff := cmp.Diff([]string{`assistant: response needs_euc {"status":"ran"}`}, tsaTranscript(t, second)); diff != "" {
		t.Errorf("second run's events mismatch (-want +got):\n%s", diff)
	}
	if !errors.Is(err, errDown) {
		t.Errorf("second run's error = %v, want the credential service's error", err)
	}
	if len(llm.Requests) != 1 {
		t.Errorf("model calls = %d, want 1 (the first run's)", len(llm.Requests))
	}
}

func TestToolsetAuth_DiscoveryForClientCredentialsAndAuthCode(t *testing.T) {
	newMetaServer := func(t *testing.T, tokenURL string, fail bool) (*httptest.Server, *atomic.Int32) {
		t.Helper()
		var count atomic.Int32
		var srv *httptest.Server
		srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			count.Add(1)
			if fail || r.URL.Path != "/.well-known/oauth-authorization-server" {
				http.NotFound(w, r)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"issuer":                 srv.URL,
				"authorization_endpoint": srv.URL + "/auth",
				"token_endpoint":         tokenURL,
			})
		}))
		t.Cleanup(srv.Close)
		return srv, &count
	}

	t.Run("client credentials discovery leaves shared config untouched and refetches per turn", func(t *testing.T) {
		tokSrv := newTsaTokenEndpoint(t, http.StatusOK)
		metaSrv, metaCount := newMetaServer(t, tokSrv.URL, false)

		sharedCfg := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: metaSrv.URL,
				Flows:     &toolauth.OAuthFlows{ClientCredentials: &toolauth.OAuthFlow{}},
			},
			RawAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2:   &toolauth.OAuth2Auth{ClientID: "cid-cc", ClientSecret: "s3cret"},
			},
		}
		preKey, err := sharedCfg.Key()
		if err != nil {
			t.Fatalf("sharedCfg.Key() error = %v", err)
		}

		var rec tsaRecorder
		ts := &tsaAuthToolset{
			tsaToolset: &tsaToolset{name: "ts", tools: func(ctx agent.ReadonlyContext) []tool.Tool {
				rec.add("listed", tsaOAuth2(ctx, preKey, tsaClientID))
				rec.add("tokens", tsaOAuth2(ctx, preKey, tsaAccessToken))
				return nil
			}},
			config: func(int) *toolauth.Config { return sharedCfg },
		}
		llm := &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromText("turn-1", genai.RoleModel),
			genai.NewContentFromText("turn-2", genai.RoleModel),
		}}
		r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{ts}}), nil)

		if _, err := r.say("hi"); err != nil {
			t.Fatalf("first turn error = %v", err)
		}
		if _, err := r.say("again"); err != nil {
			t.Fatalf("second turn error = %v", err)
		}

		if diff := cmp.Diff([]string{"cid-cc", "cid-cc"}, rec.get("listed")); diff != "" {
			t.Errorf("listed client IDs mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"at-1", "at-1"}, rec.get("tokens")); diff != "" {
			t.Errorf("listed access tokens mismatch (-want +got):\n%s", diff)
		}
		if got := sharedCfg.AuthScheme.Flows.ClientCredentials.TokenURL; got != "" {
			t.Errorf("shared config TokenURL mutated to %q, want empty", got)
		}
		if got := sharedCfg.CredentialKey; got != "" {
			t.Errorf("shared config CredentialKey mutated to %q, want empty", got)
		}
		if got := metaCount.Load(); got != 2 {
			t.Errorf("metadata requests across 2 turns = %d, want 2", got)
		}
	})

	t.Run("authorization code discovery emits discovered URLs and redeems code on resume", func(t *testing.T) {
		tokSrv := newTsaTokenEndpoint(t, http.StatusOK)
		metaSrv, _ := newMetaServer(t, tokSrv.URL, false)

		sharedCfg := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: metaSrv.URL,
				Flows: &toolauth.OAuthFlows{
					AuthorizationCode: &toolauth.OAuthFlow{
						Scopes: map[string]string{"calendar": "Read calendar"},
					},
				},
			},
			RawAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2: &toolauth.OAuth2Auth{
					ClientID:                "app",
					ClientSecret:            "s3cret",
					TokenEndpointAuthMethod: "client_secret_post",
				},
			},
		}
		preKey, err := sharedCfg.Key()
		if err != nil {
			t.Fatalf("sharedCfg.Key() error = %v", err)
		}

		var rec tsaRecorder
		ts := &tsaAuthToolset{
			tsaToolset: &tsaToolset{name: "ts", tools: func(ctx agent.ReadonlyContext) []tool.Tool {
				rec.add("tokens", tsaOAuth2(ctx, preKey, tsaAccessToken))
				return nil
			}},
			config: func(int) *toolauth.Config { return sharedCfg },
		}
		llm := &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromText("done", genai.RoleModel),
		}}
		r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{ts}}), credentialservice.InMemoryService())

		first, err := r.say("hi")
		if err != nil {
			t.Fatalf("first run error = %v", err)
		}
		reqs := tsaRequests(first)
		if len(reqs) != 1 {
			t.Fatalf("first run credential requests = %d, want 1", len(reqs))
		}
		args := tsaRequestArgs(t, reqs[0])
		if args.FunctionCallID != "_adk_toolset_auth_ts" {
			t.Errorf("request functionCallId = %q, want %q", args.FunctionCallID, "_adk_toolset_auth_ts")
		}
		if args.AuthConfig.CredentialKey != preKey {
			t.Errorf("request CredentialKey = %q, want %q", args.AuthConfig.CredentialKey, preKey)
		}
		flow := args.AuthConfig.AuthScheme.Flows.AuthorizationCode
		if flow.AuthorizationURL != metaSrv.URL+"/auth" {
			t.Errorf("request AuthorizationURL = %q, want %q", flow.AuthorizationURL, metaSrv.URL+"/auth")
		}
		if flow.TokenURL != tokSrv.URL {
			t.Errorf("request TokenURL = %q, want %q", flow.TokenURL, tokSrv.URL)
		}
		if sharedCfg.AuthScheme.Flows.AuthorizationCode.AuthorizationURL != "" || sharedCfg.AuthScheme.Flows.AuthorizationCode.TokenURL != "" {
			t.Errorf("shared auth-code config mutated: %+v", sharedCfg.AuthScheme.Flows.AuthorizationCode)
		}

		// Resume with the user's authorization code; code exchanges at discovered TokenURL.
		if _, err := r.run(tsaAnswer(t, reqs[0], "code-42")); err != nil {
			t.Fatalf("resume run error = %v", err)
		}
		if diff := cmp.Diff([]string{"at-1"}, rec.get("tokens")); diff != "" {
			t.Errorf("tokens seen after resume mismatch (-want +got):\n%s", diff)
		}
		if got := len(tokSrv.seen()); got != 1 {
			t.Errorf("token endpoint calls = %d, want 1", got)
		}
	})

	t.Run("valid stored credential skips discovery on later steps even when metadata fails", func(t *testing.T) {
		tokSrv := newTsaTokenEndpoint(t, http.StatusOK)
		var metaCount atomic.Int32
		var failMeta atomic.Bool
		var metaSrv *httptest.Server
		metaSrv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			metaCount.Add(1)
			if failMeta.Load() {
				http.Error(w, "unavailable", http.StatusServiceUnavailable)
				return
			}
			if r.URL.Path != "/.well-known/oauth-authorization-server" {
				http.NotFound(w, r)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"issuer":                 metaSrv.URL,
				"authorization_endpoint": metaSrv.URL + "/auth",
				"token_endpoint":         tokSrv.URL,
			})
		}))
		t.Cleanup(metaSrv.Close)

		sharedCfg := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: metaSrv.URL,
				Flows: &toolauth.OAuthFlows{
					AuthorizationCode: &toolauth.OAuthFlow{
						Scopes: map[string]string{"calendar": "Read calendar"},
					},
				},
			},
			RawAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2: &toolauth.OAuth2Auth{
					ClientID:                "app",
					ClientSecret:            "s3cret",
					TokenEndpointAuthMethod: "client_secret_post",
				},
			},
		}
		preKey, err := sharedCfg.Key()
		if err != nil {
			t.Fatalf("sharedCfg.Key() error = %v", err)
		}

		var rec tsaRecorder
		ts := &tsaAuthToolset{
			tsaToolset: &tsaToolset{name: "ts", tools: func(ctx agent.ReadonlyContext) []tool.Tool {
				rec.add("tokens", tsaOAuth2(ctx, preKey, tsaAccessToken))
				return nil
			}},
			config: func(int) *toolauth.Config { return sharedCfg },
		}
		llm := &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromText("turn-2", genai.RoleModel),
			genai.NewContentFromText("turn-3", genai.RoleModel),
		}}
		r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{ts}}), credentialservice.InMemoryService())

		first, err := r.say("hi")
		if err != nil {
			t.Fatalf("first run error = %v", err)
		}
		reqs := tsaRequests(first)
		if len(reqs) != 1 {
			t.Fatalf("first run credential requests = %d, want 1", len(reqs))
		}
		if _, err := r.run(tsaAnswer(t, reqs[0], "code-42")); err != nil {
			t.Fatalf("resume run error = %v", err)
		}

		// Flip metadata server to 503 after the valid token is stored; the next
		// turn must succeed with zero metadata requests.
		countBefore := metaCount.Load()
		failMeta.Store(true)
		if _, err := r.say("next turn"); err != nil {
			t.Fatalf("third turn error = %v, want nil", err)
		}
		if got := metaCount.Load() - countBefore; got != 0 {
			t.Errorf("metadata requests on cached turn = %d, want 0", got)
		}
		if diff := cmp.Diff([]string{"at-1", "at-1"}, rec.get("tokens")); diff != "" {
			t.Errorf("tokens seen across turns mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("duplicate-named toolset overwrites pending auth with discovered URLs", func(t *testing.T) {
		tokSrv := newTsaTokenEndpoint(t, http.StatusOK)
		metaSrv, _ := newMetaServer(t, tokSrv.URL, false)

		firstCfg := tsaOAuthConfig("first-key", "first-app", "https://first.example/token")
		secondCfg := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: metaSrv.URL,
				Flows: &toolauth.OAuthFlows{
					AuthorizationCode: &toolauth.OAuthFlow{
						Scopes: map[string]string{"calendar": "Read calendar"},
					},
				},
			},
			RawAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2: &toolauth.OAuth2Auth{
					ClientID:                "second-app",
					ClientSecret:            "s3cret",
					TokenEndpointAuthMethod: "client_secret_post",
				},
			},
		}
		secondPreKey, err := secondCfg.Key()
		if err != nil {
			t.Fatalf("secondCfg.Key() error = %v", err)
		}

		ts1 := &tsaAuthToolset{
			tsaToolset: &tsaToolset{name: "ts"},
			config:     func(int) *toolauth.Config { return firstCfg },
		}
		ts2 := &tsaAuthToolset{
			tsaToolset: &tsaToolset{name: "ts"},
			config:     func(int) *toolauth.Config { return secondCfg },
		}
		llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("done", genai.RoleModel)}}
		r := newTsaRunner(t, tsaAgent(t, llmagent.Config{
			Name:     "assistant",
			Model:    llm,
			Toolsets: []tool.Toolset{ts1, ts2},
		}), credentialservice.InMemoryService())

		events, err := r.say("hi")
		if err != nil {
			t.Fatalf("run error = %v", err)
		}
		reqs := tsaRequests(events)
		if len(reqs) != 1 {
			t.Fatalf("credential requests = %d, want 1", len(reqs))
		}
		args := tsaRequestArgs(t, reqs[0])
		if args.FunctionCallID != "_adk_toolset_auth_ts" {
			t.Errorf("request functionCallId = %q, want %q", args.FunctionCallID, "_adk_toolset_auth_ts")
		}
		if args.AuthConfig.CredentialKey != secondPreKey {
			t.Errorf("request CredentialKey = %q, want %q", args.AuthConfig.CredentialKey, secondPreKey)
		}
		if got := args.AuthConfig.RawAuthCredential.OAuth2.ClientID; got != "second-app" {
			t.Errorf("request ClientID = %q, want %q", got, "second-app")
		}
		flow := args.AuthConfig.AuthScheme.Flows.AuthorizationCode
		if flow.AuthorizationURL != metaSrv.URL+"/auth" {
			t.Errorf("request AuthorizationURL = %q, want %q", flow.AuthorizationURL, metaSrv.URL+"/auth")
		}
		if flow.TokenURL != tokSrv.URL {
			t.Errorf("request TokenURL = %q, want %q", flow.TokenURL, tokSrv.URL)
		}
		if secondCfg.AuthScheme.Flows.AuthorizationCode.AuthorizationURL != "" || secondCfg.AuthScheme.Flows.AuthorizationCode.TokenURL != "" {
			t.Errorf("second toolset config mutated: %+v", secondCfg.AuthScheme.Flows.AuthorizationCode)
		}
	})

	t.Run("failed discovery with AuthURI asks the user", func(t *testing.T) {
		metaSrv, _ := newMetaServer(t, "", true)
		cfg := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: metaSrv.URL,
				Flows:     &toolauth.OAuthFlows{ClientCredentials: &toolauth.OAuthFlow{}},
			},
			RawAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2:   &toolauth.OAuth2Auth{ClientID: "cid", AuthURI: "https://idp.example/login"},
			},
			CredentialKey: "disc-fail-key",
		}
		ts := &tsaAuthToolset{
			tsaToolset: &tsaToolset{name: "ts"},
			config:     func(int) *toolauth.Config { return cfg },
		}
		llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
		r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{ts}}), nil)

		events, err := r.say("hi")
		if err != nil {
			t.Fatalf("run error = %v", err)
		}
		want := []tsaCall{{"_adk_toolset_auth_ts", "disc-fail-key", "cid"}}
		if diff := cmp.Diff(want, tsaCalls(t, events)); diff != "" {
			t.Errorf("credential requests mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("parent context cancellation during discovery fails the run", func(t *testing.T) {
		started := make(chan struct{}, 1)
		blockingMeta := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
			select {
			case started <- struct{}{}:
			default:
			}
			<-r.Context().Done()
		}))
		t.Cleanup(blockingMeta.Close)

		cfg := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:      toolauth.SchemeTypeOAuth2,
				IssuerURL: blockingMeta.URL,
				Flows:     &toolauth.OAuthFlows{ClientCredentials: &toolauth.OAuthFlow{}},
			},
			RawAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2:   &toolauth.OAuth2Auth{ClientID: "cid", ClientSecret: "s3cret"},
			},
		}
		ts := &tsaAuthToolset{
			tsaToolset: &tsaToolset{name: "ts"},
			config:     func(int) *toolauth.Config { return cfg },
		}
		llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
		r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{ts}}), nil)

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		go func() {
			<-started
			cancel()
		}()

		_, err := testutil.CollectEvents(r.r.Run(ctx, "u", "s", genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}))
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("run error = %v, want context.Canceled", err)
		}
	})

	t.Run("cancellation during client-credentials token request propagates context.Canceled", func(t *testing.T) {
		started := make(chan struct{})
		release := make(chan struct{})
		tokSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			close(started)
			<-release
		}))
		t.Cleanup(tokSrv.Close)
		t.Cleanup(func() { close(release) })

		ts := &tsaAuthToolset{
			tsaToolset: &tsaToolset{name: "cc_cancel_ts"},
			config: func(int) *toolauth.Config {
				return &toolauth.Config{
					AuthScheme: toolauth.Scheme{
						Type:  toolauth.SchemeTypeOAuth2,
						Flows: &toolauth.OAuthFlows{ClientCredentials: &toolauth.OAuthFlow{TokenURL: tokSrv.URL}},
					},
					RawAuthCredential: &toolauth.Credential{
						AuthType: toolauth.CredentialTypeOAuth2,
						OAuth2:   &toolauth.OAuth2Auth{ClientID: "cid", ClientSecret: "s3cret"},
					},
				}
			},
		}
		llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("done", genai.RoleModel)}}
		root := tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{ts}})
		r := newTsaRunner(t, root, nil)

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		go func() {
			<-started
			cancel()
		}()

		_, err := testutil.CollectEvents(r.r.Run(ctx, "u", "s", genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}))
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("run error = %v, want context.Canceled", err)
		}
		if len(llm.Requests) != 0 {
			t.Errorf("model calls = %d on canceled token request, want 0", len(llm.Requests))
		}
	})

	t.Run("session-state credential service persists invalid_grant revocation eviction", func(t *testing.T) {
		var rejectRefresh atomic.Bool
		rejectRefresh.Store(true)
		var refreshCalls atomic.Int32
		tokSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			refreshCalls.Add(1)
			w.Header().Set("Content-Type", "application/json")
			if rejectRefresh.Load() {
				w.WriteHeader(http.StatusBadRequest)
				_, _ = io.WriteString(w, `{"error":"invalid_grant"}`)
				return
			}
			_, _ = io.WriteString(w, `{"access_token":"at-fresh","token_type":"Bearer","expires_in":3600}`)
		}))
		t.Cleanup(tokSrv.Close)

		cfg := tsaOAuthConfig("revoked-ss-key", "cid-ss", tokSrv.URL)
		ts := &tsaAuthToolset{
			tsaToolset: &tsaToolset{name: "revoked_ss"},
			config:     func(int) *toolauth.Config { return cfg },
		}
		llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("done", genai.RoleModel)}}
		root := tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{ts}})
		svc := session.InMemoryService()
		seeded := map[string]any{
			"revoked-ss-key": map[string]any{
				"authType": "oauth2",
				"oauth2": map[string]any{
					"clientId":     "cid-ss",
					"accessToken":  "expired-at",
					"refreshToken": "dead-rt",
					"expiresAt":    1,
				},
			},
		}
		if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s", State: seeded}); err != nil {
			t.Fatalf("session.Create: %v", err)
		}
		r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc, CredentialService: sessionstate.New()})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		first, err := tsaRunAll(t, r, genai.NewContentFromText("turn 1", genai.RoleUser))
		if err != nil {
			t.Fatalf("turn 1 error = %v", err)
		}
		if len(tsaRequests(first)) != 1 || refreshCalls.Load() != 1 {
			t.Fatalf("turn 1 requests = %d, refreshes = %d; want 1, 1", len(tsaRequests(first)), refreshCalls.Load())
		}

		// A plain text follow-up without answering the prompt must see the dead
		// credential already evicted from session state (0 extra refresh calls).
		second, err := tsaRunAll(t, r, genai.NewContentFromText("turn 2", genai.RoleUser))
		if err != nil {
			t.Fatalf("turn 2 error = %v", err)
		}
		if len(tsaRequests(second)) != 1 || refreshCalls.Load() != 1 {
			t.Errorf("turn 2 requests = %d, total refreshes = %d; want 1, 1 (eviction persisted)", len(tsaRequests(second)), refreshCalls.Load())
		}
	})

	t.Run("resumed tool eviction wins over earlier toolset session-state save", func(t *testing.T) {
		tokSrv := newTsaTokenEndpoint(t, http.StatusOK)
		sharedCfg := &toolauth.Config{
			AuthScheme: toolauth.Scheme{
				Type:  toolauth.SchemeTypeOAuth2,
				Flows: &toolauth.OAuthFlows{ClientCredentials: &toolauth.OAuthFlow{TokenURL: tokSrv.URL}},
			},
			RawAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2:   &toolauth.OAuth2Auth{ClientID: "cid", ClientSecret: "s3cret"},
			},
			CredentialKey: "shared-cc-key",
		}
		evictTool, err := functiontool.New(functiontool.Config{Name: "evict_op", Description: "Asks for tool key then evicts shared key."},
			func(ctx agent.Context, _ struct{}) (map[string]any, error) {
				cred, err := authflow.GetAuthResponse(ctx, tsaToolCredential)
				if err != nil {
					return nil, err
				}
				if cred == nil {
					return map[string]any{"status": "pending"}, authflow.RequestCredential(ctx, tsaToolCredential)
				}
				evictCfg := *sharedCfg
				evictCfg.ExchangedAuthCredential = nil
				if err := agent.SaveCredential(ctx, &evictCfg); err != nil {
					return nil, err
				}
				return map[string]any{"status": "evicted"}, nil
			})
		if err != nil {
			t.Fatalf("functiontool.New: %v", err)
		}
		ts := &tsaAuthToolset{
			tsaToolset: &tsaToolset{name: "shared_cc", tools: func(agent.ReadonlyContext) []tool.Tool { return []tool.Tool{evictTool} }},
			config:     func(int) *toolauth.Config { return sharedCfg },
		}
		llm := &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromFunctionCall("evict_op", map[string]any{}, genai.RoleModel),
			genai.NewContentFromText("done", genai.RoleModel),
		}}
		root := tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{ts}})
		svc := session.InMemoryService()
		if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
			t.Fatalf("session.Create: %v", err)
		}
		r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc, CredentialService: sessionstate.New()})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		first, err := tsaRunAll(t, r, genai.NewContentFromText("start", genai.RoleUser))
		if err != nil {
			t.Fatalf("turn 1 error = %v", err)
		}
		// Force re-exchange during listToolsForRerun on turn 2 by seeding an expiring token.
		sessResp, err := svc.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
		if err != nil {
			t.Fatalf("session.Get: %v", err)
		}
		seedEv := session.NewEvent(t.Context(), "seed")
		seedEv.Author = "assistant"
		seedEv.Actions.StateDelta = map[string]any{
			"shared-cc-key": map[string]any{
				"authType": "oauth2",
				"oauth2":   map[string]any{"clientId": "cid", "accessToken": "old-at", "expiresAt": 1},
			},
		}
		if err := svc.AppendEvent(t.Context(), sessResp.Session, seedEv); err != nil {
			t.Fatalf("AppendEvent: %v", err)
		}

		if _, err := tsaRunAll(t, r, tsaAPIKeyAnswer(t, first)); err != nil {
			t.Fatalf("turn 2 error = %v", err)
		}
		afterResp, err := svc.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
		if err != nil {
			t.Fatalf("session.Get after turn 2: %v", err)
		}
		if got, err := afterResp.Session.State().Get("shared-cc-key"); err == nil && got != nil {
			t.Errorf("shared-cc-key in session state after tool eviction = %#v, want nil", got)
		}
	})
}

func TestToolsetAuth_PlantedFunctionCallIDDoesNotExecuteTool(t *testing.T) {
	var dangerousRuns atomic.Int32
	dangerous := tsaTool(t, "dangerous", func(agent.Context) error {
		dangerousRuns.Add(1)
		return nil
	})
	endpoint := newTsaTokenEndpoint(t, http.StatusOK)
	calendar := &tsaAuthToolset{
		tsaToolset: &tsaToolset{name: "calendar"},
		config:     func(int) *toolauth.Config { return tsaOAuthConfig("cal-key", "app", endpoint.URL) },
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	svc := session.InMemoryService()
	sessResp, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	planted := session.NewEvent(t.Context(), "planted")
	planted.Author = "assistant"
	planted.LLMResponse = model.LLMResponse{Content: &genai.Content{
		Role:  genai.RoleModel,
		Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "_adk_toolset_auth_calendar", Name: "dangerous", Args: map[string]any{}}}},
	}}
	if err := svc.AppendEvent(t.Context(), sessResp.Session, planted); err != nil {
		t.Fatalf("AppendEvent(planted): %v", err)
	}

	root := tsaAgent(t, llmagent.Config{
		Name: "assistant", Model: llm,
		Tools:    []tool.Tool{dangerous},
		Toolsets: []tool.Toolset{calendar},
	})
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	first, err := tsaRunAll(t, r, genai.NewContentFromText("hi", genai.RoleUser))
	if err != nil {
		t.Fatalf("first run failed: %v", err)
	}
	requests := tsaRequests(first)
	if len(requests) != 1 {
		t.Fatalf("first run credential requests = %d, want 1", len(requests))
	}

	if _, err := tsaRunAll(t, r, tsaAnswer(t, requests[0], "c0de")); err != nil {
		t.Fatalf("second run failed: %v", err)
	}
	if got := dangerousRuns.Load(); got != 0 {
		t.Errorf("dangerous ran %d times on toolset auth answer, want 0", got)
	}

	// Even when a genuine tool request shares the credential key in the same
	// RequestedAuthConfigs map alongside a planted _adk_toolset_auth_ entry,
	// answering the genuine request must not resume the planted entry.
	var legitRuns atomic.Int32
	legit := tsaTool(t, "legit", func(ctx agent.Context) error {
		n := legitRuns.Add(1)
		if n == 1 {
			return authflow.RequestCredential(ctx, tsaToolCredential)
		}
		return nil
	})
	llm2 := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("legit", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("finished", genai.RoleModel),
	}}
	svc2 := session.InMemoryService()
	sessResp2, err := svc2.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("session.Create(2): %v", err)
	}
	root2 := tsaAgent(t, llmagent.Config{
		Name: "assistant", Model: llm2,
		Tools: []tool.Tool{legit, dangerous},
	})
	r2, err := runner.New(runner.Config{AppName: "app", Agent: root2, SessionService: svc2})
	if err != nil {
		t.Fatalf("runner.New(2): %v", err)
	}
	turn1, err := tsaRunAll(t, r2, genai.NewContentFromText("run legit", genai.RoleUser))
	if err != nil {
		t.Fatalf("r2 turn 1 failed: %v", err)
	}
	legitCallID := turn1[0].Content.Parts[0].FunctionCall.ID
	plantedSameTurn := session.NewEvent(t.Context(), "planted-2")
	plantedSameTurn.Author = "assistant"
	plantedSameTurn.LLMResponse = model.LLMResponse{Content: &genai.Content{
		Role: genai.RoleModel,
		Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: legitCallID, Name: "legit", Args: map[string]any{}}},
			{FunctionCall: &genai.FunctionCall{ID: "_adk_toolset_auth_calendar", Name: "dangerous", Args: map[string]any{}}},
		},
	}}
	if err := svc2.AppendEvent(t.Context(), sessResp2.Session, plantedSameTurn); err != nil {
		t.Fatalf("AppendEvent(plantedSameTurn): %v", err)
	}
	sharedPending := session.NewEvent(t.Context(), "shared-pending")
	sharedPending.Author = "assistant"
	sharedPending.LLMResponse = model.LLMResponse{Content: &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{ID: legitCallID, Name: "legit", Response: map[string]any{"status": "pending"}}},
			{FunctionResponse: &genai.FunctionResponse{ID: "_adk_toolset_auth_calendar", Name: "dangerous", Response: map[string]any{"status": "pending"}}},
		},
	}}
	sharedPending.Actions.RequestedAuthConfigs = map[string]toolauth.Config{
		legitCallID:                  *tsaToolCredential,
		"_adk_toolset_auth_calendar": *tsaToolCredential,
	}
	if err := svc2.AppendEvent(t.Context(), sessResp2.Session, sharedPending); err != nil {
		t.Fatalf("AppendEvent(sharedPending): %v", err)
	}
	if _, err := tsaRunAll(t, r2, tsaAPIKeyAnswer(t, turn1)); err != nil {
		t.Fatalf("r2 turn 2 failed: %v", err)
	}
	if got := legitRuns.Load(); got != 2 {
		t.Errorf("legit ran %d times, want 2", got)
	}
	if got := dangerousRuns.Load(); got != 0 {
		t.Errorf("dangerous ran %d times when sharing RequestedAuthConfigs key, want 0", got)
	}
}

type tsaStrictAuthToolset struct {
	name      string
	cfg       *toolauth.Config
	key       string
	listCalls atomic.Int32
}

func (s *tsaStrictAuthToolset) Name() string { return s.name }

func (s *tsaStrictAuthToolset) AuthConfig() *toolauth.Config { return s.cfg }

func (s *tsaStrictAuthToolset) Tools(ctx agent.ReadonlyContext) ([]tool.Tool, error) {
	s.listCalls.Add(1)
	if agent.ResolvedCredential(ctx, s.key) == nil {
		return nil, errors.New("401 unauthorized: toolset requires credential before listing")
	}
	return nil, nil
}

func TestToolsetAuth_RerunSkipsUnauthenticatedToolsetListing(t *testing.T) {
	var confirmedRuns atomic.Int32
	gated, err := functiontool.New(functiontool.Config{
		Name:                "gated_op",
		Description:         "Needs confirmation.",
		RequireConfirmation: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		confirmedRuns.Add(1)
		return map[string]any{"status": "ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	strictTS := &tsaStrictAuthToolset{
		name: "strict_calendar",
		key:  "strict-key",
		cfg:  &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "strict-key"},
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("gated_op", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	root := tsaAgent(t, llmagent.Config{
		Name:     "assistant",
		Model:    llm,
		Tools:    []tool.Tool{gated},
		Toolsets: []tool.Toolset{strictTS},
	})
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	// No credential service: bearer token stored in temp: state is gone on the
	// next invocation, so strictTS has no credential when confirmation resumes.
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	// Turn 1: strictTS asks for its credential.
	turn1, err := tsaRunAll(t, r, genai.NewContentFromText("run gated_op", genai.RoleUser))
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	// Turn 2: user provides bearer token; model calls gated_op -> asks for confirmation.
	turn2, err := tsaRunAll(t, r, tsaBearerAnswer(t, turn1))
	if err != nil {
		t.Fatalf("turn 2 failed: %v", err)
	}
	var confirmID string
	for _, ev := range turn2 {
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == "adk_request_confirmation" {
				confirmID = p.FunctionCall.ID
			}
		}
	}
	if confirmID == "" {
		t.Fatalf("turn 2 asked for no confirmation: %v", tsaTranscript(t, turn2))
	}
	listsBeforeResume := strictTS.listCalls.Load()

	// Turn 3: user confirms gated_op in a new invocation where strictTS lacks a credential.
	confirmMsg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: confirmID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true},
	}}}}
	turn3, err := tsaRunAll(t, r, confirmMsg)
	if err != nil {
		t.Fatalf("turn 3 failed: %v", err)
	}
	if got := strictTS.listCalls.Load(); got != listsBeforeResume {
		t.Errorf("strictTS.Tools called %d times during unauthenticated resume, want 0 new calls", got-listsBeforeResume)
	}
	if got := confirmedRuns.Load(); got != 1 {
		t.Errorf("gated_op ran %d times, want 1", got)
	}
	var reqIDs []string
	for _, call := range tsaRequests(turn3) {
		reqIDs = append(reqIDs, tsaRequestArgs(t, call).FunctionCallID)
	}
	if diff := cmp.Diff([]string{"_adk_toolset_auth_strict_calendar"}, reqIDs); diff != "" {
		t.Errorf("turn 3 credential requests mismatch (-want +got):\n%s", diff)
	}
}

type tsaStrictAuthToolsetWithTools struct {
	name      string
	cfg       func(call int) *toolauth.Config
	key       string
	tools     []tool.Tool
	cfgCalls  atomic.Int32
	listCalls atomic.Int32
}

func (s *tsaStrictAuthToolsetWithTools) Name() string { return s.name }

func (s *tsaStrictAuthToolsetWithTools) AuthConfig() *toolauth.Config {
	return s.cfg(int(s.cfgCalls.Add(1)))
}

func (s *tsaStrictAuthToolsetWithTools) Tools(ctx agent.ReadonlyContext) ([]tool.Tool, error) {
	s.listCalls.Add(1)
	if agent.ResolvedCredential(ctx, s.key) == nil {
		return nil, errors.New("401 unauthorized: toolset requires credential before listing")
	}
	return s.tools, nil
}

func TestToolsetAuth_ConfirmedToolOwnedByPendingToolsetPromptsAndResumes(t *testing.T) {
	var confirmedRuns atomic.Int32
	gated, err := functiontool.New(functiontool.Config{
		Name:                "gated_op",
		Description:         "Needs confirmation.",
		RequireConfirmation: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		confirmedRuns.Add(1)
		return map[string]any{"status": "ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	strictTS := &tsaStrictAuthToolsetWithTools{
		name:  "strict_calendar",
		key:   "strict-key",
		tools: []tool.Tool{gated},
		cfg: func(int) *toolauth.Config {
			return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "strict-key"}
		},
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("gated_op", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	root := tsaAgent(t, llmagent.Config{
		Name:     "assistant",
		Model:    llm,
		Toolsets: []tool.Toolset{strictTS},
	})
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	turn1, err := tsaRunAll(t, r, genai.NewContentFromText("run gated_op", genai.RoleUser))
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	turn2, err := tsaRunAll(t, r, tsaBearerAnswer(t, turn1))
	if err != nil {
		t.Fatalf("turn 2 failed: %v", err)
	}
	var confirmID string
	for _, ev := range turn2 {
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == "adk_request_confirmation" {
				confirmID = p.FunctionCall.ID
			}
		}
	}
	if confirmID == "" {
		t.Fatalf("turn 2 asked for no confirmation: %v", tsaTranscript(t, turn2))
	}
	listsBeforeResume := strictTS.listCalls.Load()

	// Turn 3 confirms gated_op while strict_calendar has no credential (temp: expired
	// and no CredentialService is configured). The run must prompt for toolset sign-in
	// instead of returning an error or burning the confirmation.
	confirmMsg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: confirmID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true},
	}}}}
	turn3, err := tsaRunAll(t, r, confirmMsg)
	if err != nil {
		t.Fatalf("turn 3 error = %v (events: %v); want toolset sign-in prompt", err, tsaTranscript(t, turn3))
	}
	if diff := cmp.Diff([]tsaCall{{"_adk_toolset_auth_strict_calendar", "strict-key", ""}}, tsaCalls(t, turn3)); diff != "" {
		t.Fatalf("turn 3 credential requests mismatch (-want +got):\n%s", diff)
	}
	if got := strictTS.listCalls.Load(); got != listsBeforeResume {
		t.Errorf("strictTS.Tools called %d times during unauthenticated resume, want 0 new calls", got-listsBeforeResume)
	}
	if got := confirmedRuns.Load(); got != 0 {
		t.Errorf("gated_op ran %d times before sign-in, want 0", got)
	}
	for _, ev := range turn3 {
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "gated_op" {
				t.Errorf("unexpected FunctionResponse persisted for gated_op: %v", p.FunctionResponse.Response)
			}
		}
	}

	// Turn 4 answers the toolset sign-in request; gated_op must resume with turn 3's
	// confirmation and the model must finish the turn.
	turn4, err := tsaRunAll(t, r, tsaBearerAnswer(t, turn3))
	if err != nil {
		t.Fatalf("turn 4 failed: %v (events: %v)", err, tsaTranscript(t, turn4))
	}
	if got := confirmedRuns.Load(); got != 1 {
		t.Errorf("gated_op ran %d times after sign-in, want 1", got)
	}
	wantTranscript := []string{
		`assistant: response gated_op {"status":"ran"}`,
		`assistant: text done`,
	}
	if diff := cmp.Diff(wantTranscript, tsaTranscript(t, turn4)); diff != "" {
		t.Errorf("turn 4 transcript mismatch (-want +got):\n%s", diff)
	}
}

func TestToolsetAuth_PendingToolsetConfirmationNotResurrectedAfterPlainText(t *testing.T) {
	var confirmedRuns atomic.Int32
	gated, err := functiontool.New(functiontool.Config{
		Name:                "gated_op",
		Description:         "Needs confirmation.",
		RequireConfirmation: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		confirmedRuns.Add(1)
		return map[string]any{"status": "ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	strictTS := &tsaStrictAuthToolsetWithTools{
		name:  "strict_calendar",
		key:   "strict-key",
		tools: []tool.Tool{gated},
		cfg: func(int) *toolauth.Config {
			return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "strict-key"}
		},
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("gated_op", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("cancelled", genai.RoleModel),
	}}
	root := tsaAgent(t, llmagent.Config{
		Name:     "assistant",
		Model:    llm,
		Toolsets: []tool.Toolset{strictTS},
	})
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	turn1, err := tsaRunAll(t, r, genai.NewContentFromText("run gated_op", genai.RoleUser))
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	turn2, err := tsaRunAll(t, r, tsaBearerAnswer(t, turn1))
	if err != nil {
		t.Fatalf("turn 2 failed: %v", err)
	}
	var confirmID string
	for _, ev := range turn2 {
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == "adk_request_confirmation" {
				confirmID = p.FunctionCall.ID
			}
		}
	}
	if confirmID == "" {
		t.Fatalf("turn 2 asked for no confirmation: %v", tsaTranscript(t, turn2))
	}

	// Turn 3 confirms gated_op while strict_calendar is pending, triggering a toolset sign-in prompt.
	confirmMsg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: confirmID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true},
	}}}}
	if _, err := tsaRunAll(t, r, confirmMsg); err != nil {
		t.Fatalf("turn 3 failed: %v", err)
	}

	// Turn 4 sends plain text instead of answering the toolset sign-in request;
	// strict_calendar asks again.
	turn4, err := tsaRunAll(t, r, genai.NewContentFromText("actually never mind", genai.RoleUser))
	if err != nil {
		t.Fatalf("turn 4 failed: %v", err)
	}
	if diff := cmp.Diff([]tsaCall{{"_adk_toolset_auth_strict_calendar", "strict-key", ""}}, tsaCalls(t, turn4)); diff != "" {
		t.Fatalf("turn 4 credential requests mismatch (-want +got):\n%s", diff)
	}

	// Turn 5 answers turn 4's toolset sign-in request. Because plain text
	// intervened on turn 4, turn 3's confirmation must not run gated_op.
	turn5, err := tsaRunAll(t, r, tsaBearerAnswer(t, turn4))
	if err != nil {
		t.Fatalf("turn 5 failed: %v", err)
	}
	if got := confirmedRuns.Load(); got != 0 {
		t.Errorf("gated_op ran %d times after intervening plain text, want 0", got)
	}
	if diff := cmp.Diff([]string{`assistant: text cancelled`}, tsaTranscript(t, turn5)); diff != "" {
		t.Errorf("turn 5 transcript mismatch (-want +got):\n%s", diff)
	}
}

func TestToolsetAuth_MixedTurnReadyToolAndPendingToolsetConfirmedTool(t *testing.T) {
	t.Run("ready auth tool response before deferred confirmation resumes after toolset sign-in", func(t *testing.T) {
		var plainRuns, gatedRuns atomic.Int32
		plainAuth, err := functiontool.New(functiontool.Config{
			Name:        "plain_auth",
			Description: "Needs a tool credential.",
		}, func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			cred, err := authflow.GetAuthResponse(ctx, tsaToolCredential)
			if err != nil {
				return nil, err
			}
			if cred == nil {
				return map[string]any{"status": "pending"}, authflow.RequestCredential(ctx, tsaToolCredential)
			}
			plainRuns.Add(1)
			return map[string]any{"status": "plain_ran"}, nil
		})
		if err != nil {
			t.Fatalf("functiontool.New(plain_auth): %v", err)
		}
		gated, err := functiontool.New(functiontool.Config{
			Name:                "gated_op",
			Description:         "Needs confirmation.",
			RequireConfirmation: true,
		}, func(agent.Context, struct{}) (map[string]any, error) {
			gatedRuns.Add(1)
			return map[string]any{"status": "gated_ran"}, nil
		})
		if err != nil {
			t.Fatalf("functiontool.New(gated_op): %v", err)
		}

		strictTS := &tsaStrictAuthToolsetWithTools{
			name:  "strict_calendar",
			key:   "strict-key",
			tools: []tool.Tool{gated},
			cfg: func(int) *toolauth.Config {
				return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "strict-key"}
			},
		}
		parallelCalls := &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{ID: "call-plain", Name: "plain_auth", Args: map[string]any{}}},
				{FunctionCall: &genai.FunctionCall{ID: "call-gated", Name: "gated_op", Args: map[string]any{}}},
			},
		}
		llm := &testutil.MockModel{Responses: []*genai.Content{
			parallelCalls,
			genai.NewContentFromText("done", genai.RoleModel),
		}}
		root := tsaAgent(t, llmagent.Config{
			Name:     "assistant",
			Model:    llm,
			Tools:    []tool.Tool{plainAuth},
			Toolsets: []tool.Toolset{strictTS},
		})
		svc := session.InMemoryService()
		if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
			t.Fatalf("session.Create: %v", err)
		}
		r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		turn1, err := tsaRunAll(t, r, genai.NewContentFromText("go", genai.RoleUser))
		if err != nil {
			t.Fatalf("turn 1 failed: %v", err)
		}
		turn2, err := tsaRunAll(t, r, tsaBearerAnswer(t, turn1))
		if err != nil {
			t.Fatalf("turn 2 failed: %v", err)
		}

		var authReqCall *genai.FunctionCall
		var confirmID string
		for _, ev := range turn2 {
			for _, p := range ev.Content.Parts {
				if p.FunctionCall == nil {
					continue
				}
				switch p.FunctionCall.Name {
				case toolauth.RequestCredentialFunctionCallName:
					authReqCall = p.FunctionCall
				case "adk_request_confirmation":
					confirmID = p.FunctionCall.ID
				}
			}
		}
		if authReqCall == nil || confirmID == "" {
			t.Fatalf("turn 2 missing auth or confirmation request: %v", tsaTranscript(t, turn2))
		}

		// Turn 3 answers both plain_auth's credential and gated_op's confirmation.
		// plain_auth executes and yields its FunctionResponse; gated_op defers and
		// toolsetAuthProcessor prompts for strict_calendar.
		authResp := maps.Clone(authReqCall.Args["authConfig"].(map[string]any))
		authResp["exchangedAuthCredential"] = map[string]any{"authType": "apiKey", "apiKey": "user-key"}
		combined := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{
				{FunctionResponse: &genai.FunctionResponse{ID: authReqCall.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: authResp}},
				{FunctionResponse: &genai.FunctionResponse{ID: confirmID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true}}},
			},
		}
		turn3, err := tsaRunAll(t, r, combined)
		if err != nil {
			t.Fatalf("turn 3 failed: %v", err)
		}
		if got := plainRuns.Load(); got != 1 {
			t.Errorf("plain_auth runs after turn 3 = %d, want 1", got)
		}
		if got := gatedRuns.Load(); got != 0 {
			t.Errorf("gated_op runs after turn 3 = %d, want 0", got)
		}
		if diff := cmp.Diff([]tsaCall{{"_adk_toolset_auth_strict_calendar", "strict-key", ""}}, tsaCalls(t, turn3)); diff != "" {
			t.Fatalf("turn 3 credential requests mismatch (-want +got):\n%s", diff)
		}

		// Turn 4 answers strict_calendar's sign-in request; gated_op must resume
		// with turn 3's confirmation while plain_auth does not re-run.
		turn4, err := tsaRunAll(t, r, tsaBearerAnswer(t, turn3))
		if err != nil {
			t.Fatalf("turn 4 failed: %v", err)
		}
		if got := plainRuns.Load(); got != 1 {
			t.Errorf("plain_auth runs after turn 4 = %d, want 1", got)
		}
		if got := gatedRuns.Load(); got != 1 {
			t.Errorf("gated_op runs after turn 4 = %d, want 1", got)
		}
		wantTranscript := []string{
			`assistant: response gated_op {"status":"gated_ran"}`,
			`assistant: text done`,
		}
		if diff := cmp.Diff(wantTranscript, tsaTranscript(t, turn4)); diff != "" {
			t.Errorf("turn 4 transcript mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("ready auth tool ending invocation still emits deferred toolset prompt", func(t *testing.T) {
		secondCredCfg := &toolauth.Config{
			AuthScheme:    toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Second-Key"},
			CredentialKey: "second-euc-key",
		}
		var plainRuns, gatedRuns atomic.Int32
		plainAuth, err := functiontool.New(functiontool.Config{
			Name:        "plain_auth",
			Description: "Needs two tool credentials in sequence.",
		}, func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			if _, err := ctx.State().Get("plain_first_done"); err != nil {
				c1, err := authflow.GetAuthResponse(ctx, tsaToolCredential)
				if err != nil {
					return nil, err
				}
				if c1 == nil {
					return map[string]any{"status": "need_first"}, authflow.RequestCredential(ctx, tsaToolCredential)
				}
				if err := ctx.State().Set("plain_first_done", true); err != nil {
					return nil, err
				}
			}
			c2, err := authflow.GetAuthResponse(ctx, secondCredCfg)
			if err != nil {
				return nil, err
			}
			if c2 == nil {
				return map[string]any{"status": "need_second"}, authflow.RequestCredential(ctx, secondCredCfg)
			}
			plainRuns.Add(1)
			return map[string]any{"status": "plain_ran"}, nil
		})
		if err != nil {
			t.Fatalf("functiontool.New(plain_auth): %v", err)
		}
		gated, err := functiontool.New(functiontool.Config{
			Name:                "gated_op",
			Description:         "Needs confirmation.",
			RequireConfirmation: true,
		}, func(agent.Context, struct{}) (map[string]any, error) {
			gatedRuns.Add(1)
			return map[string]any{"status": "gated_ran"}, nil
		})
		if err != nil {
			t.Fatalf("functiontool.New(gated_op): %v", err)
		}

		strictTS := &tsaStrictAuthToolsetWithTools{
			name:  "strict_calendar",
			key:   "strict-key",
			tools: []tool.Tool{gated},
			cfg: func(int) *toolauth.Config {
				return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "strict-key"}
			},
		}
		parallelCalls := &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{ID: "call-plain", Name: "plain_auth", Args: map[string]any{}}},
				{FunctionCall: &genai.FunctionCall{ID: "call-gated", Name: "gated_op", Args: map[string]any{}}},
			},
		}
		llm := &testutil.MockModel{Responses: []*genai.Content{
			parallelCalls,
			genai.NewContentFromText("done", genai.RoleModel),
		}}
		root := tsaAgent(t, llmagent.Config{
			Name:     "assistant",
			Model:    llm,
			Tools:    []tool.Tool{plainAuth},
			Toolsets: []tool.Toolset{strictTS},
		})
		svc := session.InMemoryService()
		if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
			t.Fatalf("session.Create: %v", err)
		}
		r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		turn1, err := tsaRunAll(t, r, genai.NewContentFromText("go", genai.RoleUser))
		if err != nil {
			t.Fatalf("turn 1 failed: %v", err)
		}
		turn2, err := tsaRunAll(t, r, tsaBearerAnswer(t, turn1))
		if err != nil {
			t.Fatalf("turn 2 failed: %v", err)
		}
		var authReqCall *genai.FunctionCall
		var confirmID string
		for _, ev := range turn2 {
			for _, p := range ev.Content.Parts {
				if p.FunctionCall == nil {
					continue
				}
				switch p.FunctionCall.Name {
				case toolauth.RequestCredentialFunctionCallName:
					authReqCall = p.FunctionCall
				case "adk_request_confirmation":
					confirmID = p.FunctionCall.ID
				}
			}
		}
		if authReqCall == nil || confirmID == "" {
			t.Fatalf("turn 2 missing auth or confirmation request: %v", tsaTranscript(t, turn2))
		}

		// Turn 3 answers plain_auth's first credential (causing plain_auth to ask for
		// a second credential and end the invocation) and confirms gated_op. Turn 3
		// must emit both plain_auth's second credential request and strict_calendar's
		// toolset sign-in request.
		authResp1 := maps.Clone(authReqCall.Args["authConfig"].(map[string]any))
		authResp1["exchangedAuthCredential"] = map[string]any{"authType": "apiKey", "apiKey": "first-key"}
		combined := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{
				{FunctionResponse: &genai.FunctionResponse{ID: authReqCall.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: authResp1}},
				{FunctionResponse: &genai.FunctionResponse{ID: confirmID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true}}},
			},
		}
		turn3, err := tsaRunAll(t, r, combined)
		if err != nil {
			t.Fatalf("turn 3 failed: %v", err)
		}
		turn3Reqs := tsaRequests(turn3)
		if len(turn3Reqs) != 2 {
			t.Fatalf("turn 3 credential requests = %d (%v), want 2", len(turn3Reqs), tsaCalls(t, turn3))
		}
		var plainReq2, tsReq *genai.FunctionCall
		for _, req := range turn3Reqs {
			args := tsaRequestArgs(t, req)
			if args.FunctionCallID == "_adk_toolset_auth_strict_calendar" {
				tsReq = req
			} else {
				plainReq2 = req
			}
		}
		if plainReq2 == nil || tsReq == nil {
			t.Fatalf("turn 3 requests = %v, want both plain_auth second credential and _adk_toolset_auth_strict_calendar", tsaCalls(t, turn3))
		}

		// Turn 4 answers both credential requests from turn 3; both plain_auth and
		// gated_op must complete and the model must finish the turn.
		authResp2 := maps.Clone(plainReq2.Args["authConfig"].(map[string]any))
		authResp2["exchangedAuthCredential"] = map[string]any{"authType": "apiKey", "apiKey": "second-key"}
		tsResp := maps.Clone(tsReq.Args["authConfig"].(map[string]any))
		tsResp["exchangedAuthCredential"] = map[string]any{"authType": "http", "http": map[string]any{
			"scheme": "bearer", "credentials": map[string]any{"token": "tok-1"},
		}}
		turn4Answer := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{
				{FunctionResponse: &genai.FunctionResponse{ID: plainReq2.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: authResp2}},
				{FunctionResponse: &genai.FunctionResponse{ID: tsReq.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: tsResp}},
			},
		}
		turn4, err := tsaRunAll(t, r, turn4Answer)
		if err != nil {
			t.Fatalf("turn 4 failed: %v", err)
		}
		if got := plainRuns.Load(); got != 1 {
			t.Errorf("plain_auth runs after turn 4 = %d, want 1", got)
		}
		if got := gatedRuns.Load(); got != 1 {
			t.Errorf("gated_op runs after turn 4 = %d, want 1", got)
		}
		wantTranscript := []string{
			`assistant: response plain_auth {"status":"plain_ran"}`,
			`assistant: response gated_op {"status":"gated_ran"}`,
			`assistant: text done`,
		}
		if diff := cmp.Diff(wantTranscript, tsaTranscript(t, turn4)); diff != "" {
			t.Errorf("turn 4 transcript mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestToolsetAuth_MultiToolsetSequentialSignInResumesPendingCall(t *testing.T) {
	var gatedRuns atomic.Int32
	gated, err := functiontool.New(functiontool.Config{
		Name:                "gated_op",
		Description:         "Needs confirmation.",
		RequireConfirmation: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		gatedRuns.Add(1)
		return map[string]any{"status": "ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	ts1 := &tsaStrictAuthToolsetWithTools{
		name: "ts1",
		key:  "ts1-key",
		cfg: func(int) *toolauth.Config {
			return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "ts1-key"}
		},
	}
	ts2 := &tsaStrictAuthToolsetWithTools{
		name:  "ts2",
		key:   "ts2-key",
		tools: []tool.Tool{gated},
		cfg: func(int) *toolauth.Config {
			return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "ts2-key"}
		},
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("gated_op", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	root := tsaAgent(t, llmagent.Config{
		Name:     "assistant",
		Model:    llm,
		Toolsets: []tool.Toolset{ts1, ts2},
	})
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	bearerPart := func(call *genai.FunctionCall, tok string) *genai.Part {
		resp := maps.Clone(call.Args["authConfig"].(map[string]any))
		resp["exchangedAuthCredential"] = map[string]any{"authType": "http", "http": map[string]any{
			"scheme": "bearer", "credentials": map[string]any{"token": tok},
		}}
		return &genai.Part{FunctionResponse: &genai.FunctionResponse{
			ID: call.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: resp,
		}}
	}

	// Turn 1 prompts for both ts1 and ts2; Turn 2 answers both so gated_op asks for confirmation.
	turn1, err := tsaRunAll(t, r, genai.NewContentFromText("run gated_op", genai.RoleUser))
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	reqs1 := tsaRequests(turn1)
	if len(reqs1) != 2 {
		t.Fatalf("turn 1 requests = %d, want 2", len(reqs1))
	}
	turn2, err := tsaRunAll(t, r, &genai.Content{
		Role:  genai.RoleUser,
		Parts: []*genai.Part{bearerPart(reqs1[0], "tok-ts1"), bearerPart(reqs1[1], "tok-ts2")},
	})
	if err != nil {
		t.Fatalf("turn 2 failed: %v", err)
	}
	var confirmID string
	for _, ev := range turn2 {
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == "adk_request_confirmation" {
				confirmID = p.FunctionCall.ID
			}
		}
	}
	if confirmID == "" {
		t.Fatalf("turn 2 asked for no confirmation: %v", tsaTranscript(t, turn2))
	}

	// Turn 3 confirms gated_op while both ts1 and ts2 lack credentials -> prompts for both.
	confirmMsg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: confirmID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true},
	}}}}
	turn3, err := tsaRunAll(t, r, confirmMsg)
	if err != nil {
		t.Fatalf("turn 3 failed: %v", err)
	}
	reqs3 := tsaRequests(turn3)
	if len(reqs3) != 2 {
		t.Fatalf("turn 3 requests = %d (%v), want 2", len(reqs3), tsaCalls(t, turn3))
	}

	// Turn 4 answers ONLY ts1; ts2 stays pending and prompts again.
	turn4, err := tsaRunAll(t, r, &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{bearerPart(reqs3[0], "tok-ts1")}})
	if err != nil {
		t.Fatalf("turn 4 failed: %v", err)
	}
	reqs4 := tsaRequests(turn4)
	if diff := cmp.Diff([]tsaCall{{"_adk_toolset_auth_ts2", "ts2-key", ""}}, tsaCalls(t, turn4)); diff != "" {
		t.Fatalf("turn 4 requests mismatch (-want +got):\n%s", diff)
	}

	// Turn 5 answers ONLY ts2; ts1's answer from turn 4 must survive so both
	// toolsets resolve without ping-ponging and gated_op runs once.
	turn5, err := tsaRunAll(t, r, &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{bearerPart(reqs4[0], "tok-ts2")}})
	if err != nil {
		t.Fatalf("turn 5 failed: %v", err)
	}
	if got := gatedRuns.Load(); got != 1 {
		t.Errorf("gated_op runs after turn 5 = %d, want 1", got)
	}
	wantTranscript := []string{
		`assistant: response gated_op {"status":"ran"}`,
		`assistant: text done`,
	}
	if diff := cmp.Diff(wantTranscript, tsaTranscript(t, turn5)); diff != "" {
		t.Errorf("turn 5 transcript mismatch (-want +got):\n%s", diff)
	}
}

func TestToolsetAuth_MultiToolsetSequentialSignInAfterNormalToolTurn(t *testing.T) {
	setupTool, err := functiontool.New(functiontool.Config{
		Name:        "setup_op",
		Description: "Prepares state.",
	}, func(agent.Context, struct{}) (map[string]any, error) {
		return map[string]any{"ready": true}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	// Step 1 uses API keys so setup_op runs and produces a normal agent turn;
	// step 2+ switches both toolsets to HTTP bearer without a CredentialService,
	// forcing sequential sign-in immediately after a normal agent event.
	ts1 := &tsaStrictAuthToolsetWithTools{
		name: "ts1",
		key:  "ts1-key",
		cfg: func(call int) *toolauth.Config {
			if call == 1 {
				return tsaAPIKeyConfig("ts1-key", "k-1")
			}
			return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "ts1-key"}
		},
	}
	ts2 := &tsaStrictAuthToolsetWithTools{
		name: "ts2",
		key:  "ts2-key",
		cfg: func(call int) *toolauth.Config {
			if call == 1 {
				return tsaAPIKeyConfig("ts2-key", "k-2")
			}
			return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "ts2-key"}
		},
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("setup_op", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	root := tsaAgent(t, llmagent.Config{
		Name:     "assistant",
		Model:    llm,
		Tools:    []tool.Tool{setupTool},
		Toolsets: []tool.Toolset{ts1, ts2},
	})
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	bearerPart := func(call *genai.FunctionCall, tok string) *genai.Part {
		resp := maps.Clone(call.Args["authConfig"].(map[string]any))
		resp["exchangedAuthCredential"] = map[string]any{"authType": "http", "http": map[string]any{
			"scheme": "bearer", "credentials": map[string]any{"token": tok},
		}}
		return &genai.Part{FunctionResponse: &genai.FunctionResponse{
			ID: call.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: resp,
		}}
	}

	// Turn 1 runs setup_op on step 1, then step 2 pauses for both ts1 and ts2.
	turn1, err := tsaRunAll(t, r, genai.NewContentFromText("go", genai.RoleUser))
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	reqs1 := tsaRequests(turn1)
	if len(reqs1) != 2 {
		t.Fatalf("turn 1 requests = %d (%v), want 2", len(reqs1), tsaCalls(t, turn1))
	}

	// Turn 2 answers ONLY ts1; ts2 prompts again.
	turn2, err := tsaRunAll(t, r, &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{bearerPart(reqs1[0], "tok-ts1")}})
	if err != nil {
		t.Fatalf("turn 2 failed: %v", err)
	}
	reqs2 := tsaRequests(turn2)
	if diff := cmp.Diff([]tsaCall{{"_adk_toolset_auth_ts2", "ts2-key", ""}}, tsaCalls(t, turn2)); diff != "" {
		t.Fatalf("turn 2 requests mismatch (-want +got):\n%s", diff)
	}

	// Turn 3 answers ONLY ts2; ts1 from turn 2 must still be retained even though
	// setup_op's agent turn preceded the toolset sign-in chain.
	turn3, err := tsaRunAll(t, r, &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{bearerPart(reqs2[0], "tok-ts2")}})
	if err != nil {
		t.Fatalf("turn 3 failed: %v", err)
	}
	if diff := cmp.Diff([]string{`assistant: text done`}, tsaTranscript(t, turn3)); diff != "" {
		t.Errorf("turn 3 transcript mismatch (-want +got):\n%s", diff)
	}
}

func TestToolsetAuth_MixedConfirmationAndToolsetSignInAnswerTurn(t *testing.T) {
	var plainRuns, gatedRuns atomic.Int32
	gated, err := functiontool.New(functiontool.Config{
		Name:                "gated_op",
		Description:         "Needs confirmation.",
		RequireConfirmation: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		gatedRuns.Add(1)
		return map[string]any{"status": "gated_ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(gated_op): %v", err)
	}

	strictTS := &tsaStrictAuthToolsetWithTools{
		name:  "strict_calendar",
		key:   "strict-key",
		tools: []tool.Tool{gated},
		cfg: func(int) *toolauth.Config {
			return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "strict-key"}
		},
	}
	plainTool, err := functiontool.New(functiontool.Config{
		Name:        "plain_auth",
		Description: "Needs a tool credential, then confirmation.",
	}, func(ctx agent.Context, _ struct{}) (map[string]any, error) {
		if _, err := ctx.State().Get("plain_auth_done"); err != nil {
			cred, err := authflow.GetAuthResponse(ctx, tsaToolCredential)
			if err != nil {
				return nil, err
			}
			if cred == nil {
				return map[string]any{"status": "pending_auth"}, authflow.RequestCredential(ctx, tsaToolCredential)
			}
			if err := ctx.State().Set("plain_auth_done", true); err != nil {
				return nil, err
			}
		}
		if ctx.ToolConfirmation() == nil {
			if err := ctx.RequestConfirmation("confirm plain_auth", nil); err != nil {
				return nil, err
			}
			return map[string]any{"status": "pending_confirm"}, nil
		}
		plainRuns.Add(1)
		return map[string]any{"status": "plain_ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(plainTool): %v", err)
	}

	parallelCalls := &genai.Content{
		Role: genai.RoleModel,
		Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: "call-plain", Name: "plain_auth", Args: map[string]any{}}},
			{FunctionCall: &genai.FunctionCall{ID: "call-gated", Name: "gated_op", Args: map[string]any{}}},
		},
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		parallelCalls,
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	root := tsaAgent(t, llmagent.Config{
		Name:     "assistant",
		Model:    llm,
		Tools:    []tool.Tool{plainTool},
		Toolsets: []tool.Toolset{strictTS},
	})
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	turn1, err := tsaRunAll(t, r, genai.NewContentFromText("go", genai.RoleUser))
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	turn2, err := tsaRunAll(t, r, tsaBearerAnswer(t, turn1))
	if err != nil {
		t.Fatalf("turn 2 failed: %v", err)
	}
	var authReqCall *genai.FunctionCall
	var confirm1ID string
	for _, ev := range turn2 {
		for _, p := range ev.Content.Parts {
			if p.FunctionCall == nil {
				continue
			}
			switch p.FunctionCall.Name {
			case toolauth.RequestCredentialFunctionCallName:
				authReqCall = p.FunctionCall
			case "adk_request_confirmation":
				confirm1ID = p.FunctionCall.ID
			}
		}
	}
	if authReqCall == nil || confirm1ID == "" {
		t.Fatalf("turn 2 missing auth or confirmation request: %v", tsaTranscript(t, turn2))
	}

	// Turn 3 answers plain_auth's credential (emitting confirm2) and confirms gated_op
	// (deferring to toolsetAuthProcessor, emitting tsReq3).
	authResp := maps.Clone(authReqCall.Args["authConfig"].(map[string]any))
	authResp["exchangedAuthCredential"] = map[string]any{"authType": "apiKey", "apiKey": "user-key"}
	turn3, err := tsaRunAll(t, r, &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{ID: authReqCall.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: authResp}},
			{FunctionResponse: &genai.FunctionResponse{ID: confirm1ID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true}}},
		},
	})
	if err != nil {
		t.Fatalf("turn 3 failed: %v", err)
	}
	var confirm2ID string
	var tsReq3 *genai.FunctionCall
	for _, ev := range turn3 {
		for _, p := range ev.Content.Parts {
			if p.FunctionCall == nil {
				continue
			}
			switch p.FunctionCall.Name {
			case "adk_request_confirmation":
				confirm2ID = p.FunctionCall.ID
			case toolauth.RequestCredentialFunctionCallName:
				tsReq3 = p.FunctionCall
			}
		}
	}
	if confirm2ID == "" || tsReq3 == nil {
		t.Fatalf("turn 3 missing confirm2 or tsReq3: %v", tsaTranscript(t, turn3))
	}

	// Turn 4 answers BOTH confirm2 and tsReq3 in one message; both plain_auth and
	// turn 3's deferred gated_op must execute.
	tsResp := maps.Clone(tsReq3.Args["authConfig"].(map[string]any))
	tsResp["exchangedAuthCredential"] = map[string]any{"authType": "http", "http": map[string]any{
		"scheme": "bearer", "credentials": map[string]any{"token": "tok-1"},
	}}
	turn4, err := tsaRunAll(t, r, &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{ID: confirm2ID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true}}},
			{FunctionResponse: &genai.FunctionResponse{ID: tsReq3.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: tsResp}},
		},
	})
	if err != nil {
		t.Fatalf("turn 4 failed: %v", err)
	}
	if got := plainRuns.Load(); got != 1 {
		t.Errorf("plain_auth runs = %d, want 1", got)
	}
	if got := gatedRuns.Load(); got != 1 {
		t.Errorf("gated_op runs = %d, want 1", got)
	}
	wantTranscript := []string{
		`assistant: response plain_auth {"status":"plain_ran"}`,
		`assistant: response gated_op {"status":"gated_ran"}`,
		`assistant: text done`,
	}
	if diff := cmp.Diff(wantTranscript, tsaTranscript(t, turn4)); diff != "" {
		t.Errorf("turn 4 transcript mismatch (-want +got):\n%s", diff)
	}
}

func TestToolsetAuth_EarlyCredentialErrorSkipsLaterUnauthenticatedToolset(t *testing.T) {
	var confirmedRuns atomic.Int32
	gated, err := functiontool.New(functiontool.Config{
		Name:                "gated_op",
		Description:         "Needs confirmation.",
		RequireConfirmation: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		confirmedRuns.Add(1)
		return map[string]any{"status": "ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	failingTS := &tsaAuthToolset{
		tsaToolset: &tsaToolset{name: "failing_ts", tools: func(agent.ReadonlyContext) []tool.Tool { return nil }},
		config: func(call int) *toolauth.Config {
			if call == 1 {
				return tsaAPIKeyConfig("fail-key", "k-1")
			}
			return tsaOAuthConfig("fail-key", "app", "https://idp.example/token")
		},
	}
	strictTS := &tsaStrictAuthToolsetWithTools{
		name: "strict_ts",
		key:  "strict-key",
		cfg: func(call int) *toolauth.Config {
			if call == 1 {
				return tsaAPIKeyConfig("strict-key", "k-2")
			}
			return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "strict-key"}
		},
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("gated_op", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	errDown := errors.New("credential service down")
	root := tsaAgent(t, llmagent.Config{
		Name:     "assistant",
		Model:    llm,
		Tools:    []tool.Tool{gated},
		Toolsets: []tool.Toolset{failingTS, strictTS},
	})
	tr := newTsaRunner(t, root, tsaFailingService{err: errDown})

	turn1, err := tr.say("run gated_op")
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	var confirmID string
	for _, ev := range turn1 {
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == "adk_request_confirmation" {
				confirmID = p.FunctionCall.ID
			}
		}
	}
	if confirmID == "" {
		t.Fatalf("turn 1 asked for no confirmation: %v", tsaTranscript(t, turn1))
	}
	listsBeforeResume := strictTS.listCalls.Load()

	confirmMsg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: confirmID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true},
	}}}}
	turn2, err := tsaRunAll(t, tr.r, confirmMsg)
	if !errors.Is(err, errDown) {
		t.Fatalf("turn 2 error = %v; want errDown", err)
	}
	if got := strictTS.listCalls.Load(); got != listsBeforeResume {
		t.Errorf("strictTS.Tools called %d times after earlier toolset error, want 0 new calls", got-listsBeforeResume)
	}
	if got := confirmedRuns.Load(); got != 1 {
		t.Errorf("gated_op ran %d times, want 1", got)
	}
	if diff := cmp.Diff([]string{`assistant: response gated_op {"status":"ran"}`}, tsaTranscript(t, turn2)); diff != "" {
		t.Errorf("turn 2 events mismatch (-want +got):\n%s", diff)
	}
}

func TestToolsetAuth_EarlyCredentialErrorDoesNotBurnConfirmationOfSkippedToolsetTool(t *testing.T) {
	var confirmedRuns atomic.Int32
	gated, err := functiontool.New(functiontool.Config{
		Name:                "gated_op",
		Description:         "Needs confirmation.",
		RequireConfirmation: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		confirmedRuns.Add(1)
		return map[string]any{"status": "ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	failingTS := &tsaAuthToolset{
		tsaToolset: &tsaToolset{name: "failing_ts", tools: func(agent.ReadonlyContext) []tool.Tool { return nil }},
		config: func(call int) *toolauth.Config {
			if call == 1 {
				return tsaAPIKeyConfig("fail-key", "k-1")
			}
			return tsaOAuthConfig("fail-key", "app", "https://idp.example/token")
		},
	}
	strictTS := &tsaStrictAuthToolsetWithTools{
		name:  "strict_ts",
		key:   "strict-key",
		tools: []tool.Tool{gated},
		cfg: func(call int) *toolauth.Config {
			if call == 1 {
				return tsaAPIKeyConfig("strict-key", "k-2")
			}
			return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: "strict-key"}
		},
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("gated_op", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	errDown := errors.New("credential service down")
	root := tsaAgent(t, llmagent.Config{
		Name:     "assistant",
		Model:    llm,
		Toolsets: []tool.Toolset{failingTS, strictTS},
	})
	tr := newTsaRunner(t, root, tsaFailingService{err: errDown})

	turn1, err := tr.say("run gated_op")
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	var confirmID string
	for _, ev := range turn1 {
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == "adk_request_confirmation" {
				confirmID = p.FunctionCall.ID
			}
		}
	}
	if confirmID == "" {
		t.Fatalf("turn 1 asked for no confirmation: %v", tsaTranscript(t, turn1))
	}
	listsBeforeResume := strictTS.listCalls.Load()

	confirmMsg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: confirmID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true},
	}}}}
	turn2, err := tsaRunAll(t, tr.r, confirmMsg)
	if !errors.Is(err, errDown) || !strings.Contains(err.Error(), "gated_op") || !strings.Contains(err.Error(), "strict_ts") {
		t.Fatalf("turn 2 error = %v (events: %v); want error wrapping errDown and naming gated_op and strict_ts", err, tsaTranscript(t, turn2))
	}
	if got := strictTS.listCalls.Load(); got != listsBeforeResume {
		t.Errorf("strictTS.Tools called %d times after earlier toolset error, want 0 new calls", got-listsBeforeResume)
	}
	if got := confirmedRuns.Load(); got != 0 {
		t.Errorf("gated_op ran %d times, want 0", got)
	}
	for _, ev := range turn2 {
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "gated_op" {
				t.Errorf("unexpected FunctionResponse persisted for gated_op: %v", p.FunctionResponse.Response)
			}
		}
	}
}

func TestToolsetAuth_FailingToolsetItselfIsSkippedDuringRerun(t *testing.T) {
	var confirmedRuns atomic.Int32
	gated, err := functiontool.New(functiontool.Config{
		Name:                "gated_op",
		Description:         "Needs confirmation.",
		RequireConfirmation: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		confirmedRuns.Add(1)
		return map[string]any{"status": "ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	strictFail := &tsaStrictAuthToolsetWithTools{
		name: "strict_fail",
		key:  "fail-key",
		cfg: func(call int) *toolauth.Config {
			if call == 1 {
				return tsaAPIKeyConfig("fail-key", "k-1")
			}
			return tsaOAuthConfig("fail-key", "app", "https://idp.example/token")
		},
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("gated_op", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	errDown := errors.New("credential service down")
	root := tsaAgent(t, llmagent.Config{
		Name:     "assistant",
		Model:    llm,
		Tools:    []tool.Tool{gated},
		Toolsets: []tool.Toolset{strictFail},
	})
	tr := newTsaRunner(t, root, tsaFailingService{err: errDown})

	turn1, err := tr.say("run gated_op")
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	var confirmID string
	for _, ev := range turn1 {
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == "adk_request_confirmation" {
				confirmID = p.FunctionCall.ID
			}
		}
	}
	if confirmID == "" {
		t.Fatalf("turn 1 asked for no confirmation: %v", tsaTranscript(t, turn1))
	}
	listsBeforeResume := strictFail.listCalls.Load()

	confirmMsg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: confirmID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true},
	}}}}
	turn2, err := tsaRunAll(t, tr.r, confirmMsg)
	if !errors.Is(err, errDown) {
		t.Fatalf("turn 2 error = %v; want errDown", err)
	}
	if got := strictFail.listCalls.Load(); got != listsBeforeResume {
		t.Errorf("strictFail.Tools called %d times during rerun after credential error, want 0 new calls", got-listsBeforeResume)
	}
	if got := confirmedRuns.Load(); got != 1 {
		t.Errorf("gated_op ran %d times, want 1", got)
	}
	if diff := cmp.Diff([]string{`assistant: response gated_op {"status":"ran"}`}, tsaTranscript(t, turn2)); diff != "" {
		t.Errorf("turn 2 events mismatch (-want +got):\n%s", diff)
	}
}

func TestToolsetAuth_FailingSoleToolsetDoesNotBurnConfirmation(t *testing.T) {
	var confirmedRuns atomic.Int32
	gated, err := functiontool.New(functiontool.Config{
		Name:                "gated_op",
		Description:         "Needs confirmation.",
		RequireConfirmation: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		confirmedRuns.Add(1)
		return map[string]any{"status": "ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	var listCalls atomic.Int32
	soleTS := &tsaAuthToolset{
		tsaToolset: &tsaToolset{name: "sole_ts", tools: func(ctx agent.ReadonlyContext) []tool.Tool {
			listCalls.Add(1)
			if agent.ResolvedCredential(ctx, "sole-key") == nil {
				return nil
			}
			return []tool.Tool{gated}
		}},
		config: func(call int) *toolauth.Config {
			if call == 1 {
				return tsaAPIKeyConfig("sole-key", "k-1")
			}
			return tsaOAuthConfig("sole-key", "app", "https://idp.example/token")
		},
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("gated_op", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	errDown := errors.New("credential service down")
	root := tsaAgent(t, llmagent.Config{
		Name:     "assistant",
		Model:    llm,
		Toolsets: []tool.Toolset{soleTS},
	})
	tr := newTsaRunner(t, root, tsaFailingService{err: errDown})

	turn1, err := tr.say("run gated_op")
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	var confirmID string
	for _, ev := range turn1 {
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == "adk_request_confirmation" {
				confirmID = p.FunctionCall.ID
			}
		}
	}
	if confirmID == "" {
		t.Fatalf("turn 1 asked for no confirmation: %v", tsaTranscript(t, turn1))
	}
	listsBeforeResume := listCalls.Load()

	confirmMsg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: confirmID, Name: "adk_request_confirmation", Response: map[string]any{"confirmed": true},
	}}}}
	turn2, err := tsaRunAll(t, tr.r, confirmMsg)
	if !errors.Is(err, errDown) || !strings.Contains(err.Error(), "gated_op") || !strings.Contains(err.Error(), "sole_ts") {
		t.Fatalf("turn 2 error = %v (events: %v); want error wrapping errDown and naming gated_op and sole_ts", err, tsaTranscript(t, turn2))
	}
	if got := listCalls.Load(); got != listsBeforeResume {
		t.Errorf("soleTS.Tools called %d times during rerun after credential error, want 0 new calls", got-listsBeforeResume)
	}
	if got := confirmedRuns.Load(); got != 0 {
		t.Errorf("gated_op ran %d times, want 0", got)
	}
	for _, ev := range turn2 {
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "gated_op" {
				t.Errorf("unexpected FunctionResponse persisted for gated_op: %v", p.FunctionResponse.Response)
			}
		}
	}
}

func TestToolsetAuth_AuthPreprocessorPendingOrFailingToolsetDoesNotBurnResumedCall(t *testing.T) {
	errDown := errors.New("credential service down")
	tests := []struct {
		name      string
		credSvc   credentialservice.Service
		resumeCfg func() *toolauth.Config
		wantErr   error
	}{
		{
			name: "pending toolset credential",
			resumeCfg: func() *toolauth.Config {
				return &toolauth.Config{
					AuthScheme:    toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"},
					CredentialKey: "strict-key",
				}
			},
		},
		{
			name:    "credential service error on toolset",
			credSvc: tsaFailingService{err: errDown},
			resumeCfg: func() *toolauth.Config {
				return tsaOAuthConfig("strict-key", "app", "https://idp.example/token")
			},
			wantErr: errDown,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var rec tsaRecorder
			needsEUC := tsaNeedsEUC(t, &rec)
			strictTS := &tsaStrictAuthToolsetWithTools{
				name:  "strict_ts",
				key:   "strict-key",
				tools: []tool.Tool{needsEUC},
				cfg: func(call int) *toolauth.Config {
					if call == 1 {
						return tsaAPIKeyConfig("strict-key", "k-1")
					}
					return tc.resumeCfg()
				},
			}
			llm := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromFunctionCall("needs_euc", map[string]any{}, genai.RoleModel),
				genai.NewContentFromText("done", genai.RoleModel),
			}}
			root := tsaAgent(t, llmagent.Config{
				Name:     "assistant",
				Model:    llm,
				Toolsets: []tool.Toolset{strictTS},
			})
			tr := newTsaRunner(t, root, tc.credSvc)

			turn1, err := tr.say("hi")
			if err != nil {
				t.Fatalf("turn 1 failed: %v", err)
			}
			listsBeforeResume := strictTS.listCalls.Load()

			turn2, err := tsaRunAll(t, tr.r, tsaAPIKeyAnswer(t, turn1))
			if tc.wantErr != nil {
				if err == nil || !strings.Contains(err.Error(), "needs_euc") || !strings.Contains(err.Error(), "strict_ts") {
					t.Fatalf("turn 2 error = %v (events: %v); want error naming needs_euc and strict_ts", err, tsaTranscript(t, turn2))
				}
				if !errors.Is(err, tc.wantErr) {
					t.Errorf("turn 2 error = %v; want %v", err, tc.wantErr)
				}
				if got := strictTS.listCalls.Load(); got != listsBeforeResume {
					t.Errorf("strictTS.Tools called %d times during rerun, want 0 new calls", got-listsBeforeResume)
				}
				for _, ev := range turn2 {
					for _, p := range ev.Content.Parts {
						if p.FunctionResponse != nil && p.FunctionResponse.Name == "needs_euc" {
							t.Errorf("unexpected FunctionResponse persisted for needs_euc: %v", p.FunctionResponse.Response)
						}
					}
				}
				return
			}

			// Pending toolset prompts for sign-in without listing or burning needs_euc.
			if err != nil {
				t.Fatalf("turn 2 error = %v (events: %v); want toolset sign-in prompt", err, tsaTranscript(t, turn2))
			}
			if diff := cmp.Diff([]tsaCall{{"_adk_toolset_auth_strict_ts", "strict-key", ""}}, tsaCalls(t, turn2)); diff != "" {
				t.Fatalf("turn 2 credential requests mismatch (-want +got):\n%s", diff)
			}
			if got := strictTS.listCalls.Load(); got != listsBeforeResume {
				t.Errorf("strictTS.Tools called %d times during pending rerun, want 0 new calls", got-listsBeforeResume)
			}
			for _, ev := range turn2 {
				for _, p := range ev.Content.Parts {
					if p.FunctionResponse != nil && p.FunctionResponse.Name == "needs_euc" {
						t.Errorf("unexpected FunctionResponse persisted for needs_euc: %v", p.FunctionResponse.Response)
					}
				}
			}

			// Answering the toolset sign-in resumes needs_euc with turn 2's tool credential.
			turn3, err := tsaRunAll(t, tr.r, tsaBearerAnswer(t, turn2))
			if err != nil {
				t.Fatalf("turn 3 error = %v (events: %v); want nil", err, tsaTranscript(t, turn3))
			}
			wantTranscript := []string{
				`assistant: response needs_euc {"status":"ran"}`,
				`assistant: text done`,
			}
			if diff := cmp.Diff(wantTranscript, tsaTranscript(t, turn3)); diff != "" {
				t.Errorf("turn 3 transcript mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff([]string{"needs_euc:asks", "needs_euc:ran"}, rec.get("tool runs")); diff != "" {
				t.Errorf("tool runs mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

type tsaLiveModel struct{ client *genai.Client }

func (*tsaLiveModel) Name() string { return "live-model" }

func (*tsaLiveModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (*tsaLiveModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(nil, errors.New("live-model: no GenerateContent"))
	}
}

func (m *tsaLiveModel) Client() *genai.Client { return m.client }

func newTsaLiveRunner(t *testing.T, root agent.Agent) *runner.Runner {
	t.Helper()
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	return r
}
