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

package a2aserve_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"iter"
	"log/slog"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/a2asrv/push"
	"github.com/a2aproject/a2a-go/v2/a2asrv/taskstore"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/exp/a2aserve"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/workflow"
)

// Fixtures.

// newAgent returns a custom agent named name that does nothing when run.
func newAgent(t *testing.T, name string) agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{Name: name})
	if err != nil {
		t.Fatalf("agent.New(%q) error = %v", name, err)
	}
	return a
}

// replyAgent returns a custom agent named name whose every turn yields one
// model event with the text reply(ctx).
func replyAgent(t *testing.T, name string, reply func(agent.InvocationContext) string) agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{
		Name: name,
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = name
				ev.Content = genaiText(reply(ctx))
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New(%q) error = %v", name, err)
	}
	return a
}

// factorySpy is an ExecutorFactory that counts its calls and records the
// config it receives.
type factorySpy struct {
	calls int
	rc    runner.Config
	exec  a2asrv.AgentExecutor
	err   error
}

func (f *factorySpy) factory(rc runner.Config) (a2asrv.AgentExecutor, error) {
	f.calls++
	f.rc = rc
	return f.exec, f.err
}

// stubExecutor returns an executor that completes every task with the text
// reply.
func stubExecutor(reply string) a2asrv.AgentExecutor {
	return a2asrv.AgentExecutorFunc(func(ctx context.Context, execCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
		return func(yield func(a2a.Event, error) bool) {
			if !yield(a2a.NewSubmittedTask(execCtx, execCtx.Message), nil) {
				return
			}
			msg := a2a.NewMessageForTask(a2a.MessageRoleAgent, execCtx, a2a.NewTextPart(reply))
			yield(a2a.NewStatusUpdateEvent(execCtx, a2a.TaskStateCompleted, msg), nil)
		}
	})
}

// echoAgent replies with the text of the user message.
func echoAgent(t *testing.T) agent.Agent {
	t.Helper()
	return replyAgent(t, "echo", func(ctx agent.InvocationContext) string {
		return ctx.UserContent().Parts[0].Text
	})
}

type searchArgs struct{}

// searchTool returns a function tool named search.
func searchTool(t *testing.T) tool.Tool {
	t.Helper()
	ft, err := functiontool.New(functiontool.Config{Name: "search", Description: "Searches."}, func(agent.Context, searchArgs) (map[string]any, error) {
		return nil, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	return ft
}

// newHandler calls NewHandler and fails the test on an error.
func newHandler(t *testing.T, cfg a2aserve.Config) http.Handler {
	t.Helper()
	h, err := a2aserve.NewHandler(t.Context(), cfg)
	if err != nil {
		t.Fatalf("NewHandler() error = %v", err)
	}
	if h == nil {
		t.Fatal("NewHandler() handler = nil, want non-nil")
	}
	return h
}

// serve sends one request to h and returns the recorded response.
func serve(h http.Handler, method, target, body string, header http.Header) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, target, strings.NewReader(body))
	maps.Copy(req.Header, header)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

const probeBody = `{"jsonrpc":"2.0","id":1,"method":"adkck/probe","params":{}}`

// sendV03 is the body of a v0.3 message/send with text and contextID (none
// when empty).
func sendV03(text, contextID string) string {
	ctxField := ""
	if contextID != "" {
		ctxField = fmt.Sprintf(`,"contextId":%q`, contextID)
	}
	return fmt.Sprintf(`{"jsonrpc":"2.0","id":1,"method":"message/send","params":{"message":{"kind":"message","messageId":%q,"role":"user","parts":[{"kind":"text","text":%q}]%s}}}`,
		"m-"+text, text, ctxField)
}

// sendV10 is the body of a v1.0 SendMessage with text.
func sendV10(text string) string {
	return fmt.Sprintf(`{"jsonrpc":"2.0","id":1,"method":"SendMessage","params":{"message":{"messageId":%q,"role":"ROLE_USER","parts":[{"text":%q}]}}}`, "m-"+text, text)
}

// rpcResponse is a JSON-RPC response with a generic result.
type rpcResponse struct {
	Result map[string]any `json:"result"`
	Error  *struct {
		Code int `json:"code"`
	} `json:"error"`
}

func decodeRPC(t *testing.T, rec *httptest.ResponseRecorder) rpcResponse {
	t.Helper()
	var r rpcResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &r); err != nil {
		t.Fatalf("response body is not JSON-RPC: %v; status %d, %d bytes", err, rec.Code, rec.Body.Len())
	}
	return r
}

// texts returns every "text" value in v, depth first.
func texts(v any) []string {
	var out []string
	switch v := v.(type) {
	case map[string]any:
		keys := make([]string, 0, len(v))
		for k := range v {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		for _, k := range keys {
			if s, ok := v[k].(string); ok && k == "text" {
				out = append(out, s)
				continue
			}
			out = append(out, texts(v[k])...)
		}
	case []any:
		for _, e := range v {
			out = append(out, texts(e)...)
		}
	}
	return out
}

// field returns the value at the path of keys in m, or nil.
func field(m map[string]any, keys ...string) any {
	var v any = m
	for _, k := range keys {
		mm, ok := v.(map[string]any)
		if !ok {
			return nil
		}
		v = mm[k]
	}
	return v
}

// getCard GETs the card at path and returns its raw top-level url and the
// card parsed with a2a-go's v0.3 parser.
func getCard(t *testing.T, h http.Handler, path string) (string, *a2a.AgentCard) {
	t.Helper()
	rec := serve(h, http.MethodGet, path, "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET %s status = %d, want 200", path, rec.Code)
	}
	var raw struct {
		URL string `json:"url"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &raw); err != nil {
		t.Fatalf("GET %s body is not JSON: %v", path, err)
	}
	card, err := a2av0.NewAgentCardParser()(rec.Body.Bytes())
	if err != nil {
		t.Fatalf("GET %s body does not parse as a card: %v", path, err)
	}
	return raw.URL, card
}

func genaiText(s string) *genai.Content { return genai.NewContentFromText(s, genai.RoleModel) }

func TestNewHandler_ValidationErrors(t *testing.T) {
	ag := newAgent(t, "a")
	tests := []struct {
		name    string
		cfg     a2aserve.Config
		wantErr []string
	}{
		{
			name:    "nil agent",
			cfg:     a2aserve.Config{},
			wantErr: []string{"a2aserve: Agent must not be nil"},
		},
		{
			name:    "card and card file",
			cfg:     a2aserve.Config{Agent: ag, AgentCard: &a2a.AgentCard{Name: "c"}, AgentCardFile: "card.json"},
			wantErr: []string{"AgentCard", "AgentCardFile"},
		},
		{
			name:    "runner config without agent",
			cfg:     a2aserve.Config{Agent: ag, RunnerConfig: &runner.Config{SessionService: session.InMemoryService()}},
			wantErr: []string{"RunnerConfig.Agent"},
		},
		{
			name:    "runner config without session service",
			cfg:     a2aserve.Config{Agent: ag, RunnerConfig: &runner.Config{Agent: ag}},
			wantErr: []string{"RunnerConfig.SessionService"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spy := &factorySpy{exec: stubExecutor("")}
			tc.cfg.ExecutorFactory = spy.factory
			h, err := a2aserve.NewHandler(t.Context(), tc.cfg)
			if h != nil {
				t.Errorf("NewHandler() handler = %v, want nil", h)
			}
			if err == nil {
				t.Fatalf("NewHandler() error = nil, want one containing %q", tc.wantErr)
			}
			for _, w := range tc.wantErr {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("NewHandler() error = %q, want it to contain %q", err, w)
				}
			}
			if spy.calls != 0 {
				t.Errorf("ExecutorFactory calls = %d, want 0", spy.calls)
			}
		})
	}
}

func TestNewHandler_AdvertisedURLAndCompatInterfaces(t *testing.T) {
	ag, err := llmagent.New(llmagent.Config{Name: "my_agent", Description: "My desc", Tools: []tool.Tool{searchTool(t)}})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	tests := []struct {
		name     string
		cfg      a2aserve.Config
		cardPath string
		wantURL  string
	}{
		{name: "defaults", cardPath: "/.well-known/agent-card.json", wantURL: "http://localhost:8000"},
		{
			name:     "all set",
			cfg:      a2aserve.Config{Host: new("example.com"), Port: new(9000), Protocol: new("https"), RPCPath: "analysis-agent"},
			cardPath: "/analysis-agent/.well-known/agent-card.json",
			wantURL:  "https://example.com:9000/analysis-agent",
		},
		{name: "outer slashes", cfg: a2aserve.Config{RPCPath: "/analysis-agent/"}, cardPath: "/analysis-agent/.well-known/agent-card.json", wantURL: "http://localhost:8000/analysis-agent"},
		{name: "interior slashes", cfg: a2aserve.Config{RPCPath: "/team/sub/agent/"}, cardPath: "/team/sub/agent/.well-known/agent-card.json", wantURL: "http://localhost:8000/team/sub/agent"},
		{name: "only slashes", cfg: a2aserve.Config{RPCPath: "///"}, cardPath: "/.well-known/agent-card.json", wantURL: "http://localhost:8000"},
		{name: "explicit zero values", cfg: a2aserve.Config{Host: new(""), Port: new(0), Protocol: new("")}, cardPath: "/.well-known/agent-card.json", wantURL: "://:0"},
		{name: "negative port", cfg: a2aserve.Config{Port: new(-1)}, cardPath: "/.well-known/agent-card.json", wantURL: "http://localhost:-1"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tc.cfg.Agent = ag
			h := newHandler(t, tc.cfg)
			rawURL, card := getCard(t, h, tc.cardPath)
			if rawURL != tc.wantURL {
				t.Errorf("card JSON url = %q, want %q", rawURL, tc.wantURL)
			}
			wantIfaces := []*a2a.AgentInterface{
				{URL: tc.wantURL, ProtocolBinding: a2a.TransportProtocolJSONRPC, ProtocolVersion: "1.0"},
				{URL: tc.wantURL, ProtocolBinding: a2a.TransportProtocolJSONRPC, ProtocolVersion: "0.3"},
			}
			if diff := cmp.Diff(wantIfaces, card.SupportedInterfaces); diff != "" {
				t.Errorf("card SupportedInterfaces mismatch (-want +got):\n%s", diff)
			}
		})
	}
	t.Run("card fields", func(t *testing.T) {
		h := newHandler(t, a2aserve.Config{Agent: ag})
		_, card := getCard(t, h, "/.well-known/agent-card.json")
		var skillIDs []string
		for _, s := range card.Skills {
			skillIDs = append(skillIDs, s.ID)
		}
		got := []any{card.Name, card.Description, card.Version, card.Capabilities.Streaming, len(card.SecuritySchemes), skillIDs}
		want := []any{"my_agent", "My desc", "0.0.1", true, 0, []string{"my_agent", "my_agent-search"}}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("card (name, description, version, streaming, scheme count, skill IDs) mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestNewHandler_RouteMatchingAnd404(t *testing.T) {
	type call struct {
		method, target, body string
		wantStatus           int
		wantLocation         string
		wantRPCCode          int
	}
	tests := []struct {
		name    string
		rpcPath string
		calls   []call
	}{
		{
			name: "A root mount",
			calls: []call{
				{method: http.MethodGet, target: "/.well-known/agent-card.json", wantStatus: 200},
				{method: http.MethodGet, target: "/other", wantStatus: 404},
				{method: http.MethodPost, target: "/other", body: probeBody, wantStatus: 404},
			},
		},
		{
			name:    "B prefix",
			rpcPath: "/analysis-agent/",
			calls: []call{
				{method: http.MethodGet, target: "/analysis-agent/.well-known/agent-card.json", wantStatus: 200},
				{method: http.MethodPost, target: "/analysis-agent", body: probeBody, wantStatus: 200, wantRPCCode: -32601},
				{method: http.MethodPost, target: "/analysis-agent/", body: probeBody, wantStatus: 307, wantLocation: "http://example.com/analysis-agent"},
				{method: http.MethodPost, target: "/Analysis-Agent", body: probeBody, wantStatus: 404},
				{method: http.MethodPost, target: "/", body: probeBody, wantStatus: 404},
				{method: http.MethodGet, target: "/.well-known/agent-card.json", wantStatus: 404},
			},
		},
		{
			name:    "C braces",
			rpcPath: "a/{b}",
			calls: []call{
				{method: http.MethodGet, target: "/a/{b}/.well-known/agent-card.json", wantStatus: 200},
				{method: http.MethodPost, target: "/a/{b}", body: probeBody, wantStatus: 200, wantRPCCode: -32601},
				{method: http.MethodPost, target: "/a/{b}/", body: probeBody, wantStatus: 307, wantLocation: "http://example.com/a/%7Bb%7D"},
				{method: http.MethodGet, target: "/a/other/.well-known/agent-card.json", wantStatus: 404},
			},
		},
		{
			name:    "D literal match of a braced segment",
			rpcPath: "team/{id}",
			calls: []call{
				{method: http.MethodPost, target: "/team/%7Bid%7D", body: probeBody, wantStatus: 200, wantRPCCode: -32601},
				{method: http.MethodPost, target: "/team/x", body: probeBody, wantStatus: 404},
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			h := newHandler(t, a2aserve.Config{Agent: newAgent(t, "a"), RPCPath: tc.rpcPath})
			for _, c := range tc.calls {
				rec := serve(h, c.method, c.target, c.body, nil)
				if rec.Code != c.wantStatus {
					t.Errorf("%s %s status = %d, want %d", c.method, c.target, rec.Code, c.wantStatus)
					continue
				}
				if got := rec.Header().Get("Location"); got != c.wantLocation {
					t.Errorf("%s %s Location = %q, want %q", c.method, c.target, got, c.wantLocation)
				}
				if c.wantStatus == http.StatusNotFound {
					if got := []string{rec.Header().Get("Content-Type"), rec.Body.String()}; !slices.Equal(got, []string{"text/plain; charset=utf-8", "Not Found"}) {
						t.Errorf("%s %s (Content-Type, body) = %q, want (text/plain; charset=utf-8, Not Found)", c.method, c.target, got)
					}
				}
				if c.wantRPCCode != 0 {
					r := decodeRPC(t, rec)
					if r.Error == nil || r.Error.Code != c.wantRPCCode {
						t.Errorf("%s %s JSON-RPC error = %+v, want code %d", c.method, c.target, r.Error, c.wantRPCCode)
					}
				}
			}
		})
	}
}

func TestNewHandler_DefaultRunnerConfigAndServices(t *testing.T) {
	t.Run("named agent", func(t *testing.T) {
		ag := newAgent(t, "weather_bot")
		spy := &factorySpy{exec: stubExecutor("")}
		newHandler(t, a2aserve.Config{Agent: ag, ExecutorFactory: spy.factory})
		rc := spy.rc
		if rc.AppName != "weather_bot" {
			t.Errorf("runner config AppName = %q, want %q", rc.AppName, "weather_bot")
		}
		if rc.Agent != ag {
			t.Errorf("runner config Agent = %v, want the configured agent", rc.Agent)
		}
		if rc.SessionService == nil || rc.ArtifactService == nil || rc.MemoryService == nil {
			t.Errorf("runner config services (session, artifact, memory) nil = (%t, %t, %t), want all non-nil",
				rc.SessionService == nil, rc.ArtifactService == nil, rc.MemoryService == nil)
		}
	})
	t.Run("nameless agent", func(t *testing.T) {
		spy := &factorySpy{exec: stubExecutor("")}
		newHandler(t, a2aserve.Config{Agent: namelessAgent{newAgent(t, "inner")}, ExecutorFactory: spy.factory})
		if spy.rc.AppName != "adk_agent" {
			t.Errorf("runner config AppName = %q, want %q", spy.rc.AppName, "adk_agent")
		}
	})
	t.Run("services shared across requests", func(t *testing.T) {
		ag, err := agent.New(agent.Config{
			Name: "counter",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "counter"
					v, err := ctx.Session().State().Get("turn")
					if err != nil {
						ev.Content = genaiText("first")
						ev.Actions.StateDelta = map[string]any{"turn": 1}
					} else {
						ev.Content = genaiText(fmt.Sprintf("turn=%v", v))
					}
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}
		h := newHandler(t, a2aserve.Config{Agent: ag})
		serve(h, http.MethodPost, "/", sendV03("one", "ctx-shared"), nil)
		rec := serve(h, http.MethodPost, "/", sendV03("two", "ctx-shared"), nil)
		got := texts(field(decodeRPC(t, rec).Result, "artifacts"))
		if diff := cmp.Diff([]string{"turn=1"}, got); diff != "" {
			t.Errorf("second reply artifact texts mismatch (-want +got):\n%s", diff)
		}
	})
}

// namelessAgent is an agent whose Name is empty.
type namelessAgent struct{ agent.Agent }

func (namelessAgent) Name() string { return "" }

func TestNewHandler_ExecutorFactory(t *testing.T) {
	t.Run("factory executor serves requests", func(t *testing.T) {
		spy := &factorySpy{exec: stubExecutor("from custom executor")}
		h := newHandler(t, a2aserve.Config{Agent: newAgent(t, "a"), ExecutorFactory: spy.factory})
		rec := serve(h, http.MethodPost, "/", sendV03("hi", ""), nil)
		got := texts(field(decodeRPC(t, rec).Result, "status"))
		if diff := cmp.Diff([]string{"from custom executor"}, got); diff != "" {
			t.Errorf("status message texts mismatch (-want +got):\n%s", diff)
		}
		if spy.calls != 1 {
			t.Errorf("ExecutorFactory calls = %d, want 1", spy.calls)
		}
	})
	t.Run("factory error", func(t *testing.T) {
		sentinel := errors.New("factory down")
		spy := &factorySpy{err: sentinel}
		h, err := a2aserve.NewHandler(t.Context(), a2aserve.Config{Agent: newAgent(t, "a"), ExecutorFactory: spy.factory})
		if h != nil || !errors.Is(err, sentinel) {
			t.Errorf("NewHandler() = (%v, %v), want (nil, an error wrapping %v)", h, err, sentinel)
		}
	})
	t.Run("nil executor without error", func(t *testing.T) {
		spy := &factorySpy{}
		h, err := a2aserve.NewHandler(t.Context(), a2aserve.Config{Agent: newAgent(t, "a"), ExecutorFactory: spy.factory})
		if h != nil || err == nil {
			t.Errorf("NewHandler() = (%v, %v), want (nil, non-nil error)", h, err)
		}
	})
}

func TestNewHandler_VersionRouteDispatchesV1AndV03AndConcurrent(t *testing.T) {
	h := newHandler(t, a2aserve.Config{Agent: echoAgent(t)})
	v1 := http.Header{"A2A-Version": {"1.0"}}
	tests := []struct {
		name      string
		target    string
		body      string
		header    http.Header
		statePath []string
		wantState string
	}{
		{name: "v0.3 without version", target: "/", body: sendV03("v03", ""), statePath: []string{"status", "state"}, wantState: "completed"},
		{name: "v0.3 header", target: "/", body: sendV03("v03", ""), header: http.Header{"A2A-Version": {"0.3"}}, statePath: []string{"status", "state"}, wantState: "completed"},
		{name: "v1.0 header", target: "/", body: sendV10("v10"), header: v1, statePath: []string{"task", "status", "state"}, wantState: "TASK_STATE_COMPLETED"},
		{name: "v1.0 query", target: "/?A2A-Version=1.0", body: sendV10("v10"), statePath: []string{"task", "status", "state"}, wantState: "TASK_STATE_COMPLETED"},
		{name: "empty header outranks query", target: "/?A2A-Version=1.0", body: sendV03("v03", ""), header: http.Header{"A2A-Version": {""}}, statePath: []string{"status", "state"}, wantState: "completed"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rec := serve(h, http.MethodPost, tc.target, tc.body, tc.header)
			if rec.Code != http.StatusOK {
				t.Fatalf("POST status = %d, want 200", rec.Code)
			}
			r := decodeRPC(t, rec)
			if r.Error != nil {
				t.Fatalf("JSON-RPC error code %d, want a result", r.Error.Code)
			}
			if got := field(r.Result, tc.statePath...); got != tc.wantState {
				t.Errorf("result %s = %v, want %q", strings.Join(tc.statePath, "."), got, tc.wantState)
			}
		})
	}
	t.Run("concurrent", func(t *testing.T) {
		var wg sync.WaitGroup
		errs := make(chan string, 24)
		for i := range 8 {
			wg.Go(func() {
				text := fmt.Sprintf("v03-%d", i)
				rec := serve(h, http.MethodPost, "/", sendV03(text, ""), nil)
				if got := texts(field(decodeRPC(t, rec).Result, "artifacts")); !slices.Equal(got, []string{text}) {
					errs <- fmt.Sprintf("v0.3 request %d: artifact texts %q, want [%q]", i, got, text)
				}
			})
			wg.Go(func() {
				text := fmt.Sprintf("v10-%d", i)
				rec := serve(h, http.MethodPost, "/", sendV10(text), v1)
				if got := texts(field(decodeRPC(t, rec).Result, "task", "artifacts")); !slices.Equal(got, []string{text}) {
					errs <- fmt.Sprintf("v1.0 request %d: artifact texts %q, want [%q]", i, got, text)
				}
			})
			wg.Go(func() {
				if rec := serve(h, http.MethodGet, "/.well-known/agent-card.json", "", nil); rec.Code != http.StatusOK {
					errs <- fmt.Sprintf("card GET %d: status %d, want 200", i, rec.Code)
				}
			})
		}
		wg.Wait()
		close(errs)
		for e := range errs {
			t.Error(e)
		}
	})
}

func TestNewHandler_ServesDeprecatedCardPath(t *testing.T) {
	t.Run("root mount", func(t *testing.T) {
		h := newHandler(t, a2aserve.Config{Agent: newAgent(t, "a")})
		current := serve(h, http.MethodGet, "/.well-known/agent-card.json", "", nil)
		deprecated := serve(h, http.MethodGet, "/.well-known/agent.json", "", nil)
		if deprecated.Code != http.StatusOK || current.Body.String() != deprecated.Body.String() {
			t.Errorf("GET /.well-known/agent.json = (%d, %d bytes), want (200, the %d bytes of the card path)", deprecated.Code, deprecated.Body.Len(), current.Body.Len())
		}
		rec := serve(h, http.MethodPost, "/.well-known/agent.json", "", nil)
		if got := []any{rec.Code, rec.Header().Get("Allow"), rec.Body.String()}; !cmp.Equal(got, []any{405, "GET, HEAD", "Method Not Allowed"}) {
			t.Errorf("POST /.well-known/agent.json (status, Allow, body) = %q, want (405, GET, HEAD, Method Not Allowed)", got)
		}
	})
	t.Run("prefix", func(t *testing.T) {
		h := newHandler(t, a2aserve.Config{Agent: newAgent(t, "a"), RPCPath: "/a"})
		for _, path := range []string{"/a/.well-known/agent.json", "/.well-known/agent.json"} {
			if rec := serve(h, http.MethodGet, path, "", nil); rec.Code != http.StatusNotFound {
				t.Errorf("GET %s status = %d, want 404", path, rec.Code)
			}
		}
		rec := serve(h, http.MethodGet, "/a/.well-known/agent-card.json/", "", nil)
		if got := []any{rec.Code, rec.Header().Get("Location"), rec.Body.Len()}; !cmp.Equal(got, []any{307, "http://example.com/a/.well-known/agent-card.json", 0}) {
			t.Errorf("GET /a/.well-known/agent-card.json/ (status, Location, body length) = %v, want (307, http://example.com/a/.well-known/agent-card.json, 0)", got)
		}
		if rec := serve(h, http.MethodGet, "/a/.well-known/agent-card.json", "", nil); rec.Code != http.StatusOK {
			t.Errorf("GET /a/.well-known/agent-card.json status = %d, want 200", rec.Code)
		}
	})
}

func TestNewHandler_MethodsAndTrailingSlash(t *testing.T) {
	root := newHandler(t, a2aserve.Config{Agent: newAgent(t, "a")})
	t.Run("GET on the RPC path", func(t *testing.T) {
		rec := serve(root, http.MethodGet, "/", "", nil)
		if got := []any{rec.Code, rec.Header().Get("Allow"), rec.Header().Get("Content-Type"), rec.Body.String()}; !cmp.Equal(got, []any{405, "POST", "text/plain; charset=utf-8", "Method Not Allowed"}) {
			t.Errorf("GET / (status, Allow, Content-Type, body) = %q, want (405, POST, text/plain; charset=utf-8, Method Not Allowed)", got)
		}
	})
	for _, method := range []string{http.MethodPost, http.MethodOptions} {
		t.Run(method+" on the card path", func(t *testing.T) {
			rec := serve(root, method, "/.well-known/agent-card.json", "", nil)
			if got := []any{rec.Code, rec.Header().Get("Allow"), rec.Header().Get("Content-Type"), rec.Body.String()}; !cmp.Equal(got, []any{405, "GET, HEAD", "text/plain; charset=utf-8", "Method Not Allowed"}) {
				t.Errorf("%s /.well-known/agent-card.json (status, Allow, Content-Type, body) = %q, want (405, GET, HEAD, text/plain; charset=utf-8, Method Not Allowed)", method, got)
			}
		})
	}
	t.Run("HEAD on the card path", func(t *testing.T) {
		get := serve(root, http.MethodGet, "/.well-known/agent-card.json", "", nil)
		head := serve(root, http.MethodHead, "/.well-known/agent-card.json", "", nil)
		if head.Code != http.StatusOK || head.Body.Len() != 0 {
			t.Errorf("HEAD /.well-known/agent-card.json (status, body length) = (%d, %d), want (200, 0)", head.Code, head.Body.Len())
		}
		if diff := cmp.Diff(get.Header(), head.Header()); diff != "" {
			t.Errorf("HEAD headers differ from GET headers (-GET +HEAD):\n%s", diff)
		}
	})
	t.Run("unknown slash path", func(t *testing.T) {
		if rec := serve(root, http.MethodGet, "/other/", "", nil); rec.Code != http.StatusNotFound {
			t.Errorf("GET /other/ status = %d, want 404", rec.Code)
		}
	})
	prefixed := newHandler(t, a2aserve.Config{Agent: newAgent(t, "a"), RPCPath: "x"})
	for _, tc := range []struct{ target, wantLocation string }{
		{"/x/", "http://example.com/x"},
		{"/x//", "http://example.com/x"},
		{"/x/?k=v", "http://example.com/x?k=v"},
		{"/x%2F", "http://example.com/x"},
		{"https://example.com/x/", "https://example.com/x"},
	} {
		t.Run("POST "+tc.target, func(t *testing.T) {
			rec := serve(prefixed, http.MethodPost, tc.target, probeBody, nil)
			if got := []any{rec.Code, rec.Header().Get("Location"), rec.Body.Len()}; !cmp.Equal(got, []any{307, tc.wantLocation, 0}) {
				t.Errorf("POST %s (status, Location, body length) = %v, want (307, %s, 0)", tc.target, got, tc.wantLocation)
			}
		})
	}
}

// countingToolset counts its Tools calls and returns tools and err.
type countingToolset struct {
	calls atomic.Int32
	tools []tool.Tool
	err   error
}

func (*countingToolset) Name() string { return "counting" }

func (c *countingToolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) {
	c.calls.Add(1)
	return c.tools, c.err
}

// panickingToolset fails the test by panicking when it is listed.
type panickingToolset struct{}

func (panickingToolset) Name() string { return "panicking" }

func (panickingToolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) {
	panic("toolset listed for a supplied card")
}

func toolsetAgent(t *testing.T, name string, ts tool.Toolset) agent.Agent {
	t.Helper()
	a, err := llmagent.New(llmagent.Config{Name: name, Toolsets: []tool.Toolset{ts}})
	if err != nil {
		t.Fatalf("llmagent.New(%q) error = %v", name, err)
	}
	return a
}

// recordingHandler is a slog.Handler that keeps every record.
type recordingHandler struct {
	mu      sync.Mutex
	records []slog.Record
}

func (*recordingHandler) Enabled(context.Context, slog.Level) bool { return true }

func (h *recordingHandler) Handle(_ context.Context, r slog.Record) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.records = append(h.records, r)
	return nil
}

func (h *recordingHandler) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *recordingHandler) WithGroup(string) slog.Handler      { return h }

const (
	file03 = `{"name":"n","description":"d","version":"1","url":"https://f.example/a2a","capabilities":{},"defaultInputModes":["text/plain"],"defaultOutputModes":["text/plain"],"skills":[]}`
	file10 = `{"name":"n","description":"d","version":"1","supportedInterfaces":[{"url":"https://f.example/a2a","protocolBinding":"JSONRPC","protocolVersion":"1.0"}],"capabilities":{},"defaultInputModes":["text/plain"],"defaultOutputModes":["text/plain"],"skills":[]}`
)

// writeFile writes content to a new file in a temporary directory and
// returns its path.
func writeFile(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "card.json")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("os.WriteFile() error = %v", err)
	}
	return path
}

// editJSON returns doc with the top-level key set to value, or removed when
// value is nil; value "null" sets JSON null.
func editJSON(t *testing.T, doc, key string, value any) string {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal([]byte(doc), &m); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}
	switch value {
	case nil:
		delete(m, key)
	case "null":
		m[key] = nil
	default:
		m[key] = value
	}
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}
	return string(b)
}

func TestNewHandler_ExecutesWorkflowAndAgentEndToEnd(t *testing.T) {
	writer, err := workflow.NewAgentNode(replyAgent(t, "writer", func(agent.InvocationContext) string { return "from workflow" }), workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("workflow.NewAgentNode() error = %v", err)
	}
	wf, err := workflowagent.New(workflowagent.Config{Name: "pipe", Edges: []workflow.Edge{{From: workflow.Start, To: writer}}})
	if err != nil {
		t.Fatalf("workflowagent.New() error = %v", err)
	}
	h := newHandler(t, a2aserve.Config{Agent: wf})
	rec := serve(h, http.MethodPost, "/", sendV03("hello", ""), nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST / status = %d, want 200", rec.Code)
	}
	r := decodeRPC(t, rec)
	if r.Error != nil {
		t.Fatalf("JSON-RPC error code %d, want a result", r.Error.Code)
	}
	got := []any{field(r.Result, "status", "state"), texts(field(r.Result, "artifacts")), field(r.Result, "metadata", "adk_app_name")}
	want := []any{"completed", []string{"from workflow"}, "pipe"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("result (state, artifact texts, adk_app_name) mismatch (-want +got):\n%s", diff)
	}
}

func TestNewHandler_SecurityMetadataNotEnforcedAndBuiltOnce(t *testing.T) {
	ts := &countingToolset{}
	h := newHandler(t, a2aserve.Config{
		Agent:                toolsetAgent(t, "secured", ts),
		SecuritySchemes:      a2a.NamedSecuritySchemes{"api": a2a.APIKeySecurityScheme{Name: "X-Api-Key", Location: a2a.APIKeySecuritySchemeLocationHeader}},
		DefaultSkillSecurity: a2a.SecurityRequirementsOptions{{"api": {}}},
	})
	if got := ts.calls.Load(); got != 1 {
		t.Errorf("toolset Tools calls after NewHandler = %d, want 1", got)
	}
	_, card := getCard(t, h, "/.well-known/agent-card.json")
	getCard(t, h, "/.well-known/agent-card.json")
	rec := serve(h, http.MethodPost, "/", probeBody, nil)
	if got := ts.calls.Load(); got != 1 {
		t.Errorf("toolset Tools calls after two card GETs and a POST = %d, want 1", got)
	}
	var schemes []string
	for name := range card.SecuritySchemes {
		schemes = append(schemes, string(name))
	}
	if diff := cmp.Diff([]string{"api"}, schemes); diff != "" {
		t.Errorf("card security schemes mismatch (-want +got):\n%s", diff)
	}
	for _, s := range card.Skills {
		if diff := cmp.Diff(a2a.SecurityRequirementsOptions{{"api": {}}}, s.SecurityRequirements); diff != "" {
			t.Errorf("skill %q security mismatch (-want +got):\n%s", s.ID, diff)
		}
	}
	if rec.Code != http.StatusOK {
		t.Fatalf("POST / without X-Api-Key status = %d, want 200", rec.Code)
	}
	if r := decodeRPC(t, rec); r.Error == nil || r.Error.Code != -32601 {
		t.Errorf("POST / without X-Api-Key JSON-RPC error = %+v, want code -32601", r.Error)
	}
}

func TestNewHandler_SuppliedAgentCardAndFile(t *testing.T) {
	ag := toolsetAgent(t, "a", panickingToolset{})
	t.Run("supplied card", func(t *testing.T) {
		h := newHandler(t, a2aserve.Config{Agent: ag, AgentCard: &a2a.AgentCard{
			Name: "supplied-struct", Description: "d", Version: "9.9.9",
			SupportedInterfaces: []*a2a.AgentInterface{{URL: "https://custom.example/rpc", ProtocolBinding: a2a.TransportProtocolJSONRPC, ProtocolVersion: a2a.Version}},
		}})
		_, card := getCard(t, h, "/.well-known/agent-card.json")
		var urls []string
		for _, i := range card.SupportedInterfaces {
			urls = append(urls, i.URL)
		}
		got := []any{card.Name, card.Version, urls}
		want := []any{"supplied-struct", "9.9.9", []string{"https://custom.example/rpc"}}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("card (name, version, interface URLs) mismatch (-want +got):\n%s", diff)
		}
	})
	t.Run("card file read once", func(t *testing.T) {
		doc := editJSON(t, editJSON(t, editJSON(t, file03, "name", "from-v03-file"), "version", "1.2.3"), "url", "https://file.example/a2a")
		path := writeFile(t, doc)
		h := newHandler(t, a2aserve.Config{Agent: ag, AgentCardFile: path})
		if err := os.Remove(path); err != nil {
			t.Fatalf("os.Remove() error = %v", err)
		}
		rawURL, card := getCard(t, h, "/.well-known/agent-card.json")
		if got := []string{card.Name, rawURL}; !slices.Equal(got, []string{"from-v03-file", "https://file.example/a2a"}) {
			t.Errorf("card (name, url) = %q, want [from-v03-file https://file.example/a2a]", got)
		}
	})
	t.Run("missing file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "missing.json")
		_, err := a2aserve.NewHandler(t.Context(), a2aserve.Config{Agent: ag, AgentCardFile: path})
		if err == nil || !strings.HasPrefix(err.Error(), "Failed to load agent card from ") || !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("NewHandler() error = %v, want one starting %q that wraps fs.ErrNotExist", err, "Failed to load agent card from ")
		}
	})
	t.Run("invalid JSON", func(t *testing.T) {
		_, err := a2aserve.NewHandler(t.Context(), a2aserve.Config{Agent: ag, AgentCardFile: writeFile(t, "{not json")})
		if err == nil || !strings.HasPrefix(err.Error(), "Failed to load agent card from ") {
			t.Errorf("NewHandler() error = %v, want one starting %q", err, "Failed to load agent card from ")
		}
	})
	t.Run("card that cannot be marshaled", func(t *testing.T) {
		spy := &factorySpy{exec: stubExecutor("")}
		h, err := a2aserve.NewHandler(t.Context(), a2aserve.Config{
			Agent:           ag,
			ExecutorFactory: spy.factory,
			AgentCard: &a2a.AgentCard{Name: "bad", Capabilities: a2a.AgentCapabilities{
				Extensions: []a2a.AgentExtension{{URI: "u", Params: map[string]any{"c": make(chan int)}}},
			}},
		})
		if h != nil || err == nil || !strings.HasPrefix(err.Error(), "a2aserve: marshal AgentCard: ") || !errors.As(err, new(*json.UnsupportedTypeError)) {
			t.Errorf("NewHandler() = (%v, %v), want (nil, an error starting %q that wraps *json.UnsupportedTypeError)", h, err, "a2aserve: marshal AgentCard: ")
		}
		if spy.calls != 0 {
			t.Errorf("ExecutorFactory calls = %d, want 0", spy.calls)
		}
	})
}

func TestNewHandler_SuppliedCardWarnings(t *testing.T) {
	ag := newAgent(t, "a")
	original := func() *a2a.AgentCard {
		return &a2a.AgentCard{Name: "c", SupportedInterfaces: []*a2a.AgentInterface{{URL: "http://original.example:8000", ProtocolBinding: a2a.TransportProtocolJSONRPC, ProtocolVersion: a2av0.Version}}}
	}
	const securityWarning = "security_schemes/default_skill_security"
	tests := []struct {
		name        string
		cfg         a2aserve.Config
		wantRecords []string
		cardPath    string
		wantErr     string
	}{
		{name: "card and prefix", cfg: a2aserve.Config{AgentCard: original(), RPCPath: "/analysis-agent/"}, wantRecords: []string{"agent_card and rpc_path"}, cardPath: "/analysis-agent/.well-known/agent-card.json"},
		{name: "card file and slashes only", cfg: a2aserve.Config{AgentCardFile: writeFile(t, file03), RPCPath: "//"}, cardPath: "/.well-known/agent-card.json"},
		{name: "card and schemes", cfg: a2aserve.Config{AgentCard: original(), SecuritySchemes: a2a.NamedSecuritySchemes{"api": a2a.APIKeySecurityScheme{Name: "X-Api-Key", Location: a2a.APIKeySecuritySchemeLocationHeader}}}, wantRecords: []string{securityWarning}, cardPath: "/.well-known/agent-card.json"},
		{name: "card and undeclared skill security", cfg: a2aserve.Config{AgentCard: original(), DefaultSkillSecurity: a2a.SecurityRequirementsOptions{{"undeclared": {}}}}, wantRecords: []string{securityWarning}, cardPath: "/.well-known/agent-card.json"},
		{name: "card and empty schemes", cfg: a2aserve.Config{AgentCard: original(), SecuritySchemes: a2a.NamedSecuritySchemes{}}, wantRecords: []string{securityWarning}, cardPath: "/.well-known/agent-card.json"},
		{name: "card and empty skill security", cfg: a2aserve.Config{AgentCard: original(), DefaultSkillSecurity: a2a.SecurityRequirementsOptions{}}, wantRecords: []string{securityWarning}, cardPath: "/.well-known/agent-card.json"},
		{name: "unreadable card file warns nothing", cfg: a2aserve.Config{AgentCardFile: "/nonexistent/card.json", RPCPath: "x", SecuritySchemes: a2a.NamedSecuritySchemes{}}, wantErr: "Failed to load agent card from /nonexistent/card.json"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rh := &recordingHandler{}
			tc.cfg.Agent = ag
			tc.cfg.Logger = slog.New(rh)
			if tc.wantErr != "" {
				_, err := a2aserve.NewHandler(t.Context(), tc.cfg)
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Errorf("NewHandler() error = %v, want one containing %q", err, tc.wantErr)
				}
				if len(rh.records) != 0 {
					t.Errorf("got %d log records, want 0", len(rh.records))
				}
				return
			}
			h := newHandler(t, tc.cfg)
			if len(rh.records) != len(tc.wantRecords) {
				t.Fatalf("got %d log records, want %d containing %q", len(rh.records), len(tc.wantRecords), tc.wantRecords)
			}
			for i, w := range tc.wantRecords {
				if r := rh.records[i]; r.Level != slog.LevelWarn || !strings.Contains(r.Message, w) {
					t.Errorf("record %d = (%v, %q), want (WARN, a message containing %q)", i, r.Level, r.Message, w)
				}
			}
			_, card := getCard(t, h, tc.cardPath)
			if len(card.SecuritySchemes) != 0 {
				t.Errorf("card security schemes = %v, want none", card.SecuritySchemes)
			}
			if tc.cfg.AgentCard != nil && card.SupportedInterfaces[0].URL != "http://original.example:8000" {
				t.Errorf("card URL = %q, want %q", card.SupportedInterfaces[0].URL, "http://original.example:8000")
			}
		})
	}
	t.Run("prefix attribute", func(t *testing.T) {
		rh := &recordingHandler{}
		newHandler(t, a2aserve.Config{Agent: ag, AgentCard: original(), RPCPath: "/analysis-agent/", Logger: slog.New(rh)})
		var prefix any
		rh.records[0].Attrs(func(a slog.Attr) bool {
			if a.Key == "prefix" {
				prefix = a.Value.Any()
			}
			return true
		})
		if prefix != "/analysis-agent" {
			t.Errorf("record attribute prefix = %v, want %q", prefix, "/analysis-agent")
		}
	})
}

func TestNewHandler_PropagatesCardBuildError(t *testing.T) {
	sentinel := errors.New("toolset down")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	spy := &factorySpy{exec: stubExecutor("")}
	_, err := a2aserve.NewHandler(ctx, a2aserve.Config{Agent: toolsetAgent(t, "broken", &countingToolset{err: sentinel}), ExecutorFactory: spy.factory})
	if err == nil || !strings.Contains(err.Error(), "failed to build agent card for broken") || !errors.Is(err, context.Canceled) || !errors.Is(err, sentinel) {
		t.Errorf("NewHandler() error = %v, want one containing %q that wraps context.Canceled and %v", err, "failed to build agent card for broken", sentinel)
	}
	if spy.calls != 0 {
		t.Errorf("ExecutorFactory calls = %d, want 0", spy.calls)
	}
}

// countingTaskStore counts the tasks created and updated in an in-memory
// store.
type countingTaskStore struct {
	*taskstore.InMemory
	saves atomic.Int32
}

func (s *countingTaskStore) Create(ctx context.Context, task *a2a.Task) (taskstore.TaskVersion, error) {
	s.saves.Add(1)
	return s.InMemory.Create(ctx, task)
}

func (s *countingTaskStore) Update(ctx context.Context, req *taskstore.UpdateRequest) (taskstore.TaskVersion, error) {
	s.saves.Add(1)
	return s.InMemory.Update(ctx, req)
}

func TestNewHandler_SuppliedRunnerConfigAndStores(t *testing.T) {
	var closes atomic.Int32
	pl, err := plugin.New(plugin.Config{Name: "counting", CloseFunc: func() error { closes.Add(1); return nil }})
	if err != nil {
		t.Fatalf("plugin.New() error = %v", err)
	}
	ag := echoAgent(t)
	sessions := session.InMemoryService()
	store := &countingTaskStore{InMemory: taskstore.NewInMemory(nil)}
	h := newHandler(t, a2aserve.Config{
		Agent:        ag,
		TaskStore:    store,
		RunnerConfig: &runner.Config{AppName: "custom_app", Agent: ag, SessionService: sessions, PluginConfig: runner.PluginConfig{Plugins: []*plugin.Plugin{pl}}},
	})
	rec := serve(h, http.MethodPost, "/", sendV03("hi", "ctx-custom"), nil)
	if r := decodeRPC(t, rec); r.Error != nil {
		t.Fatalf("message/send JSON-RPC error code %d, want a result", r.Error.Code)
	}
	if got := store.saves.Load(); got < 1 {
		t.Errorf("task store saves = %d, want at least 1", got)
	}
	if _, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "custom_app", UserID: "A2A_USER_ctx-custom", SessionID: "ctx-custom"}); err != nil {
		t.Errorf("supplied session service Get(custom_app, A2A_USER_ctx-custom, ctx-custom) error = %v, want the session", err)
	}
	if got := closes.Load(); got != 0 {
		t.Errorf("plugin CloseFunc calls = %d, want 0", got)
	}
}

// savingPushStore counts the configs saved in an in-memory push store.
type savingPushStore struct {
	*push.InMemoryPushConfigStore
	saves atomic.Int32
}

func (s *savingPushStore) Save(ctx context.Context, taskID a2a.TaskID, cfg *a2a.PushConfig) (*a2a.PushConfig, error) {
	s.saves.Add(1)
	return s.InMemoryPushConfigStore.Save(ctx, taskID, cfg)
}

func TestNewHandler_PushNotificationConfigRPCsWorkWithoutSending(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { hits.Add(1) }))
	defer srv.Close()
	spy := &savingPushStore{InMemoryPushConfigStore: push.NewInMemoryStore()}
	for _, tc := range []struct {
		name  string
		store push.ConfigStore
	}{{"default store", nil}, {"supplied store", spy}} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHandler(t, a2aserve.Config{Agent: echoAgent(t), PushConfigStore: tc.store})
			send := fmt.Sprintf(`{"jsonrpc":"2.0","id":1,"method":"message/send","params":{"message":{"kind":"message","messageId":"m-push","role":"user","parts":[{"kind":"text","text":"hi"}]},"configuration":{"pushNotificationConfig":{"url":%q}}}}`, srv.URL)
			r := decodeRPC(t, serve(h, http.MethodPost, "/", send, nil))
			taskID, _ := field(r.Result, "id").(string)
			if r.Error != nil || taskID == "" {
				t.Fatalf("message/send = (error %+v, task id %q), want a task", r.Error, taskID)
			}
			set := fmt.Sprintf(`{"jsonrpc":"2.0","id":2,"method":"tasks/pushNotificationConfig/set","params":{"taskId":%q,"pushNotificationConfig":{"id":"cfg-1","url":%q}}}`, taskID, srv.URL)
			get := fmt.Sprintf(`{"jsonrpc":"2.0","id":3,"method":"tasks/pushNotificationConfig/get","params":{"id":%q,"pushNotificationConfigId":"cfg-1"}}`, taskID)
			for _, body := range []string{set, get} {
				rec := serve(h, http.MethodPost, "/", body, nil)
				r := decodeRPC(t, rec)
				if rec.Code != http.StatusOK || r.Error != nil || field(r.Result, "pushNotificationConfig", "url") != srv.URL {
					t.Errorf("push config call: status %d, error %+v, result url %v; want 200, no error, %q", rec.Code, r.Error, field(r.Result, "pushNotificationConfig", "url"), srv.URL)
				}
			}
			if got := hits.Load(); got != 0 {
				t.Errorf("push endpoint hits = %d, want 0", got)
			}
		})
	}
	if got := spy.saves.Load(); got < 1 {
		t.Errorf("supplied push store saves = %d, want at least 1", got)
	}
}

func TestNewHandler_LeavesDefaultLoggerUntouched(t *testing.T) {
	prev := slog.Default()
	t.Cleanup(func() { slog.SetDefault(prev) })
	level := &slog.LevelVar{}
	level.Set(slog.LevelError)
	custom := slog.New(slog.NewTextHandler(io.Discard, &slog.HandlerOptions{Level: level}))
	slog.SetDefault(custom)
	newHandler(t, a2aserve.Config{Agent: newAgent(t, "a")})
	if slog.Default() != custom || level.Level() != slog.LevelError {
		t.Errorf("after NewHandler: default logger replaced = %t, level = %v; want false, ERROR", slog.Default() != custom, level.Level())
	}
}

func TestNewHandler_DiagnosticsGoOnlyToConfigLogger(t *testing.T) {
	t.Run("card builder diagnostics reach Logger", func(t *testing.T) {
		rh := &recordingHandler{}
		newHandler(t, a2aserve.Config{
			Agent:                newAgent(t, "a"),
			DefaultSkillSecurity: a2a.SecurityRequirementsOptions{{"undeclared": {}}},
			Logger:               slog.New(rh),
		})
		var got []string
		for _, r := range rh.records {
			got = append(got, r.Level.String()+" "+r.Message)
		}
		if diff := cmp.Diff([]string{"WARN skill security names an undeclared scheme"}, got); diff != "" {
			t.Errorf("Logger records mismatch (-want +got):\n%s", diff)
		}
	})
	t.Run("nil Logger writes nothing to the default logger", func(t *testing.T) {
		prev := slog.Default()
		t.Cleanup(func() { slog.SetDefault(prev) })
		rh := &recordingHandler{}
		slog.SetDefault(slog.New(rh))
		newHandler(t, a2aserve.Config{Agent: newAgent(t, "a"), AgentCard: &a2a.AgentCard{Name: "c"}, RPCPath: "x", SecuritySchemes: a2a.NamedSecuritySchemes{}})
		if len(rh.records) != 0 {
			t.Errorf("default logger records = %d (first %q), want 0", len(rh.records), rh.records[0].Message)
		}
	})
}

func TestNewHandler_AgentCardFileRequiredFields(t *testing.T) {
	ag := newAgent(t, "a")
	for _, doc := range []struct{ name, content string }{{"file03", file03}, {"file10", file10}} {
		t.Run(doc.name+" loads", func(t *testing.T) {
			newHandler(t, a2aserve.Config{Agent: ag, AgentCardFile: writeFile(t, doc.content)})
		})
	}
	type row struct {
		name, content, wantText string
	}
	var rows []row
	for _, k := range []string{"name", "description", "version", "capabilities", "defaultInputModes", "defaultOutputModes", "skills"} {
		rows = append(rows,
			row{"file03 without " + k, editJSON(t, file03, k, nil), k},
			row{"file03 with null " + k, editJSON(t, file03, k, "null"), k})
	}
	rows = append(rows,
		row{"file03 without url", editJSON(t, file03, "url", nil), "url or supportedInterfaces"},
		row{"file03 with null url", editJSON(t, file03, "url", "null"), "url or supportedInterfaces"},
		row{"file10 without supportedInterfaces", editJSON(t, file10, "supportedInterfaces", nil), "url or supportedInterfaces"},
		row{"file10 with null supportedInterfaces", editJSON(t, file10, "supportedInterfaces", "null"), "url or supportedInterfaces"},
		row{"array", "[]", ""},
		row{"null", "null", ""},
	)
	for _, tc := range rows {
		t.Run(tc.name, func(t *testing.T) {
			path := writeFile(t, tc.content)
			_, err := a2aserve.NewHandler(t.Context(), a2aserve.Config{Agent: ag, AgentCardFile: path})
			prefix := "Failed to load agent card from " + path + ": "
			if err == nil || !strings.HasPrefix(err.Error(), prefix) || !strings.Contains(strings.TrimPrefix(err.Error(), prefix), tc.wantText) {
				t.Errorf("NewHandler() error = %v, want one starting %q and naming %q", err, prefix, tc.wantText)
			}
		})
	}
	t.Run("empty object", func(t *testing.T) {
		path := writeFile(t, "{}")
		_, err := a2aserve.NewHandler(t.Context(), a2aserve.Config{Agent: ag, AgentCardFile: path})
		want := "Failed to load agent card from " + path + ": missing required fields: name, description, url or supportedInterfaces, version, capabilities, defaultInputModes, defaultOutputModes, skills"
		if err == nil || err.Error() != want {
			t.Errorf("NewHandler() error = %v, want %q", err, want)
		}
	})
}

func TestNewHandler_AgentCardFileKeepsItsURL(t *testing.T) {
	ag := newAgent(t, "a")
	for _, tc := range []struct{ name, content string }{
		{"0.3 form without preferredTransport or protocolVersion", file03},
		{"0.3 form with protocolVersion 0.3.0", editJSON(t, editJSON(t, file03, "protocolVersion", "0.3.0"), "preferredTransport", "JSONRPC")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHandler(t, a2aserve.Config{Agent: ag, AgentCardFile: writeFile(t, tc.content)})
			if rawURL, _ := getCard(t, h, "/.well-known/agent-card.json"); rawURL != "https://f.example/a2a" {
				t.Errorf("card JSON url = %q, want %q", rawURL, "https://f.example/a2a")
			}
		})
	}
	for _, tc := range []struct {
		name, content string
		want          []*a2a.AgentInterface
	}{
		{
			name:    "1.0 form",
			content: file10,
			want:    []*a2a.AgentInterface{{URL: "https://f.example/a2a", ProtocolBinding: a2a.TransportProtocolJSONRPC, ProtocolVersion: "1.0"}},
		},
		{
			name:    "1.0 form with a 0.3.0 interface",
			content: editJSON(t, file10, "supportedInterfaces", []any{map[string]any{"url": "https://f.example/a2a", "protocolBinding": "JSONRPC", "protocolVersion": "0.3.0"}}),
			want:    []*a2a.AgentInterface{{URL: "https://f.example/a2a", ProtocolBinding: a2a.TransportProtocolJSONRPC, ProtocolVersion: "0.3.0"}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHandler(t, a2aserve.Config{Agent: ag, AgentCardFile: writeFile(t, tc.content)})
			_, card := getCard(t, h, "/.well-known/agent-card.json")
			if diff := cmp.Diff(tc.want, card.SupportedInterfaces); diff != "" {
				t.Errorf("card SupportedInterfaces mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
