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
	"iter"
	"maps"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// streamModel answers its n-th request with the responses of turns[n], in
// order, and fails once the turns run out. Safe for concurrent use.
type streamModel struct {
	mu    sync.Mutex
	turns [][]*model.LLMResponse
}

func (*streamModel) Name() string { return "stream-model" }

func (*streamModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *streamModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	m.mu.Lock()
	var turn []*model.LLMResponse
	if len(m.turns) > 0 {
		turn, m.turns = m.turns[0], m.turns[1:]
	}
	m.mu.Unlock()
	return func(yield func(*model.LLMResponse, error) bool) {
		if turn == nil {
			yield(nil, errors.New("stream-model: script exhausted"))
			return
		}
		for _, resp := range turn {
			if !yield(resp, nil) {
				return
			}
		}
	}
}

func partialText(text string) *model.LLMResponse {
	return &model.LLMResponse{Content: genai.NewContentFromText(text, genai.RoleModel), Partial: true}
}

func finalParts(parts ...*genai.Part) *model.LLMResponse {
	return &model.LLMResponse{
		Content:      &genai.Content{Role: genai.RoleModel, Parts: parts},
		FinishReason: genai.FinishReasonStop,
	}
}

func callPart(id, name string, args map[string]any) *genai.Part {
	return &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: name, Args: args}}
}

// toolT is the tool "t" the scripted models call; it answers {"ok": true}.
func toolT(t *testing.T) tool.Tool {
	t.Helper()
	ft, err := functiontool.New(functiontool.Config{Name: "t", Description: "Does nothing."},
		func(agent.Context, struct{}) (map[string]any, error) { return map[string]any{"ok": true}, nil })
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}
	return ft
}

func newOutputKeyAgent(t *testing.T, cfg llmagent.Config) agent.Agent {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q): %v", cfg.Name, err)
	}
	return a
}

// outputKeyRun is what one run of a root agent left behind.
type outputKeyRun struct {
	events  []*session.Event // yielded by the runner, up to the first error and any event that came with it
	state   map[string]any   // session state after the run
	history []*session.Event // the session's events after the run
}

func newOutputKeySession(t *testing.T, root agent.Agent) (*runner.Runner, session.Service) {
	t.Helper()
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	return r, svc
}

func readOutputKeySession(t *testing.T, svc session.Service, run *outputKeyRun) {
	t.Helper()
	resp, err := svc.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("session.Get: %v", err)
	}
	run.state = maps.Collect(resp.Session.State().All())
	for ev := range resp.Session.Events().All() {
		run.history = append(run.history, ev)
	}
}

// runSSE runs root once through a runner in SSE mode, and returns what the run
// left behind and the first error the runner yielded.
func runSSE(t *testing.T, root agent.Agent) (outputKeyRun, error) {
	t.Helper()
	r, svc := newOutputKeySession(t, root)
	var run outputKeyRun
	var runErr error
	for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser),
		agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
		if ev != nil {
			run.events = append(run.events, ev)
		}
		if err != nil {
			runErr = err
			break
		}
	}
	readOutputKeySession(t, svc, &run)
	return run, runErr
}

// liveModel is a Gemini model whose live connection goes to the client's
// server. It has no non-live path.
type liveModel struct{ client *genai.Client }

func (*liveModel) Name() string { return "live-model" }

func (*liveModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (*liveModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(nil, errors.New("live-model: no GenerateContent"))
	}
}

func (m *liveModel) Client() *genai.Client { return m.client }

// startOutputKeyLiveServer starts a fake Gemini Live API server, and returns a
// client for it. After the setup exchange the server sends messages on the
// connection and then reads until the client closes it.
func startOutputKeyLiveServer(t *testing.T, messages ...string) *genai.Client {
	t.Helper()
	var upgrader websocket.Upgrader
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		for _, m := range messages {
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
	t.Cleanup(ts.Close)
	client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("genai.NewClient: %v", err)
	}
	return client
}

// runLive runs root through runner.RunLive until the first event that
// completes a model turn, and returns what the run left behind and the first
// error the runner yielded.
func runLive(t *testing.T, root agent.Agent) (outputKeyRun, error) {
	t.Helper()
	r, svc := newOutputKeySession(t, root)
	sess, events, err := r.RunLive(t.Context(), "u", "s", agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("runner.RunLive: %v", err)
	}
	var run outputKeyRun
	var runErr error
	for ev, err := range events {
		if ev != nil {
			run.events = append(run.events, ev)
		}
		if err != nil {
			runErr = err
			break
		}
		if ev.TurnComplete {
			break
		}
	}
	if err := sess.Close(); err != nil {
		t.Errorf("LiveSession.Close: %v", err)
	}
	readOutputKeySession(t, svc, &run)
	return run, runErr
}

func liveText(text string, turnComplete bool) string {
	content := `{"modelTurn":{"parts":[{"text":` + jsonString(text) + `}],"role":"model"}`
	if turnComplete {
		content += `,"turnComplete":true`
	}
	return `{"serverContent":` + content + `}}`
}

func jsonString(s string) string {
	b, _ := json.Marshal(s) // A string always marshals.
	return string(b)
}

// OutputKey holds all the text the agent streamed in its run, including the
// text of model turns that end in a tool call.
// Fails when only the final response is stored, or when partial events are
// counted too.
func TestOutputKey_AccumulatesTextAroundToolCalls(t *testing.T) {
	m := &streamModel{turns: [][]*model.LLMResponse{
		{
			partialText("Intro one. "),
			partialText("Intro two."),
			finalParts(genai.NewPartFromText("Intro one. Intro two."), callPart("c1", "t", nil)),
		},
		{
			partialText("Progress."),
			finalParts(genai.NewPartFromText("Progress."), callPart("c2", "t", nil)),
		},
		{
			partialText("Conclusion one. "),
			partialText("Conclusion two."),
			finalParts(genai.NewPartFromText("Conclusion one. Conclusion two.")),
		},
	}}
	a := newOutputKeyAgent(t, llmagent.Config{
		Name:      "agent",
		Model:     m,
		OutputKey: "final_output",
		Tools:     []tool.Tool{toolT(t)},
	})

	run, err := runSSE(t, a)
	if err != nil {
		t.Fatalf("run error = %v, want none", err)
	}
	want := "Intro one. Intro two.Progress.Conclusion one. Conclusion two."
	if got := run.state["final_output"]; got != want {
		t.Errorf("state[final_output] = %#v, want %q", got, want)
	}
}

// In live mode the text of every non-partial event of the run accumulates
// too. The Live API connection gives each text chunk as its own non-partial
// event.
// Fails when RunLive does not accumulate, which stores only the last chunk.
func TestOutputKey_AccumulatesTextLive(t *testing.T) {
	a := newOutputKeyAgent(t, llmagent.Config{
		Name:      "a",
		Model:     &liveModel{client: startOutputKeyLiveServer(t, liveText("Hello ", false), liveText("world.", true))},
		OutputKey: "out",
	})

	run, err := runLive(t, a)
	if err != nil {
		t.Fatalf("run error = %v, want none", err)
	}
	if got, want := run.state["out"], "Hello world."; got != want {
		t.Errorf("state[out] = %#v, want %q", got, want)
	}
}

// Text does not accumulate for an agent with an output schema, for thought
// parts, for an agent without OutputKey, for a task agent, or for the events
// of an agent this one transferred to. An event without text adds nothing,
// not even an empty value.
// Fails when any of those guards is missing.
func TestOutputKey_AccumulationSkips(t *testing.T) {
	tests := []struct {
		name      string
		root      func(t *testing.T) agent.Agent
		wantState map[string]any
	}{
		{
			name: "genai output schema",
			root: func(t *testing.T) agent.Agent {
				return newOutputKeyAgent(t, llmagent.Config{
					Name: "a",
					Model: &streamModel{turns: [][]*model.LLMResponse{
						{finalParts(genai.NewPartFromText("Checking."), callPart("c1", "t", nil))},
						{finalParts(genai.NewPartFromText(`{"a": 1}`))},
					}},
					OutputKey:    "out",
					OutputSchema: &genai.Schema{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"a": {Type: genai.TypeInteger}}},
					Tools:        []tool.Tool{toolT(t)},
				})
			},
			wantState: map[string]any{"out": `{"a": 1}`},
		},
		{
			name: "thought parts",
			root: func(t *testing.T) agent.Agent {
				return newOutputKeyAgent(t, llmagent.Config{
					Name: "a",
					Model: &streamModel{turns: [][]*model.LLMResponse{
						{finalParts(&genai.Part{Text: "Plan.", Thought: true}, callPart("c1", "t", nil))},
						{finalParts(genai.NewPartFromText("Answer."))},
					}},
					OutputKey: "out",
					Tools:     []tool.Tool{toolT(t)},
				})
			},
			wantState: map[string]any{"out": "Answer."},
		},
		{
			name: "no output key",
			root: func(t *testing.T) agent.Agent {
				return newOutputKeyAgent(t, llmagent.Config{
					Name: "a",
					Model: &streamModel{turns: [][]*model.LLMResponse{
						{finalParts(genai.NewPartFromText("Intro."), callPart("c1", "t", nil))},
						{finalParts(genai.NewPartFromText("Done."))},
					}},
					Tools: []tool.Tool{toolT(t)},
				})
			},
			wantState: map[string]any{},
		},
		{
			name: "task agent",
			root: func(t *testing.T) agent.Agent {
				task := newOutputKeyAgent(t, llmagent.Config{
					Name:        "a",
					Description: "test agent",
					Model: &streamModel{turns: [][]*model.LLMResponse{
						{finalParts(genai.NewPartFromText("Working."), callPart("c1", "t", nil))},
						{finalParts(genai.NewPartFromText("Done."))},
					}},
					Mode:      llmagent.ModeTask,
					OutputKey: "out",
					Tools:     []tool.Tool{toolT(t)},
				})
				seq, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "seq", SubAgents: []agent.Agent{task}}})
				if err != nil {
					t.Fatalf("sequentialagent.New: %v", err)
				}
				return seq
			},
			wantState: map[string]any{},
		},
		{
			name: "transfer target's events",
			root: func(t *testing.T) agent.Agent {
				child := newOutputKeyAgent(t, llmagent.Config{
					Name:        "b",
					Description: "test agent",
					Model:       &streamModel{turns: [][]*model.LLMResponse{{finalParts(genai.NewPartFromText("Child answer."))}}},
				})
				return newOutputKeyAgent(t, llmagent.Config{
					Name: "a",
					Model: &streamModel{turns: [][]*model.LLMResponse{
						{finalParts(callPart("c1", "transfer_to_agent", map[string]any{"agent_name": "b"}))},
					}},
					OutputKey: "out",
					SubAgents: []agent.Agent{child},
				})
			},
			wantState: map[string]any{},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			run, err := runSSE(t, tc.root(t))
			if err != nil {
				t.Fatalf("run error = %v, want none", err)
			}
			if diff := cmp.Diff(tc.wantState, run.state); diff != "" {
				t.Errorf("session state mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// A model error reaches the caller as it is.
// Fails when the OutputKey handling replaces the error or fails on the nil
// event that comes with it.
func TestOutputKey_ModelErrorPassesThrough(t *testing.T) {
	tests := []struct {
		name string
		cfg  llmagent.Config
	}{
		{name: "no schema", cfg: llmagent.Config{OutputKey: "out"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := tc.cfg
			cfg.Name = "a"
			cfg.Model = &streamModel{}

			_, err := runSSE(t, newOutputKeyAgent(t, cfg))

			const want = "stream-model: script exhausted"
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("run error = %v, want one that contains %q", err, want)
			}
		})
	}
}
