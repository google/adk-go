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

package sequentialagent_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

const completionInstructionMarker = "call the task_completed function to exit"

type liveRunnerForTest interface {
	RunLive(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error)
}

// liveSetupFrame captures the tool declarations and system instruction sent on
// the wire in a Gemini Live setup message.
type liveSetupFrame struct {
	Setup struct {
		SystemInstruction *struct {
			Parts []struct {
				Text string `json:"text"`
			} `json:"parts"`
		} `json:"systemInstruction"`
		Tools []struct {
			FunctionDeclarations []struct {
				Name string `json:"name"`
			} `json:"functionDeclarations"`
		} `json:"tools"`
	} `json:"setup"`
}

func (f liveSetupFrame) toolNames() []string {
	var names []string
	for _, gt := range f.Setup.Tools {
		for _, fd := range gt.FunctionDeclarations {
			names = append(names, fd.Name)
		}
	}
	return names
}

func (f liveSetupFrame) systemInstruction() string {
	if f.Setup.SystemInstruction == nil {
		return ""
	}
	var sb strings.Builder
	for _, p := range f.Setup.SystemInstruction.Parts {
		sb.WriteString(p.Text)
	}
	return sb.String()
}

// recordingDualModel supports both normal GenerateContent (recording each
// LLMRequest) and live connections (backed by a fake Gemini Live websocket
// server that records each setup frame and immediately closes cleanly).
type recordingDualModel struct {
	client *genai.Client

	mu        sync.Mutex
	runReqs   []*model.LLMRequest
	liveSetup []liveSetupFrame
}

func newRecordingDualModel(t *testing.T) *recordingDualModel {
	t.Helper()
	m := &recordingDualModel{}
	upgrader := websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		_, msg, err := conn.ReadMessage()
		if err != nil {
			return
		}
		var frame liveSetupFrame
		if err := json.Unmarshal(msg, &frame); err == nil {
			m.mu.Lock()
			m.liveSetup = append(m.liveSetup, frame)
			m.mu.Unlock()
		}
		_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`))
		_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"toolCall":{"functionCalls":[{"id":"fc-done","name":"task_completed","args":{}}]}}`))
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	}))
	t.Cleanup(srv.Close)

	client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		APIKey:  "test-key",
		Backend: genai.BackendGeminiAPI,
		HTTPOptions: genai.HTTPOptions{
			BaseURL: strings.Replace(srv.URL, "http", "ws", 1),
		},
	})
	if err != nil {
		t.Fatalf("genai.NewClient: %v", err)
	}
	m.client = client
	return m
}

func (*recordingDualModel) Name() string { return "gemini-2.5-flash" }
func (*recordingDualModel) Capabilities() model.Capabilities {
	return model.Capabilities{}
}
func (m *recordingDualModel) Client() *genai.Client { return m.client }

func (m *recordingDualModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	m.mu.Lock()
	m.runReqs = append(m.runReqs, req)
	m.mu.Unlock()
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{
			Content:      genai.NewContentFromText("hi", genai.RoleModel),
			TurnComplete: true,
		}, nil)
	}
}

func (m *recordingDualModel) snapshotLiveSetups() []liveSetupFrame {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]liveSetupFrame, len(m.liveSetup))
	copy(out, m.liveSetup)
	return out
}

func (m *recordingDualModel) snapshotRunReqs() []*model.LLMRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]*model.LLMRequest, len(m.runReqs))
	copy(out, m.runReqs)
	return out
}

func drainLive(r *runner.Runner, ctx context.Context, userID, sessionID string) error {
	sess, events, err := r.RunLive(ctx, userID, sessionID, agent.LiveRunConfig{})
	if err != nil {
		return err
	}
	if sess != nil {
		defer func() { _ = sess.Close() }()
	}
	for _, evErr := range events {
		if evErr != nil {
			return evErr
		}
	}
	return nil
}

func countNamed(names []string, target string) int {
	n := 0
	for _, name := range names {
		if name == target {
			n++
		}
	}
	return n
}

// TestSequentialAgent_RunLive_DoesNotRaceWithConcurrentRun reproduces issue
// #2294: concurrent Run and RunLive invocations on the same SequentialAgent
// tree must not race on sub-agent State.Tools or State.Instruction, and Run
// must never observe live-only task_completed additions.
func TestSequentialAgent_RunLive_DoesNotRaceWithConcurrentRun(t *testing.T) {
	for _, tc := range []struct {
		name     string
		provider bool
	}{
		{name: "static_instruction", provider: false},
		{name: "instruction_provider", provider: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dualModel := newRecordingDualModel(t)
			cfg := llmagent.Config{
				Name:  "child",
				Model: dualModel,
				OutputSchema: &genai.Schema{
					Type:       genai.TypeObject,
					Properties: map[string]*genai.Schema{"answer": {Type: genai.TypeString}},
				},
			}
			if tc.provider {
				cfg.InstructionProvider = func(agent.ReadonlyContext) (string, error) {
					return "Answer.", nil
				}
			} else {
				cfg.Instruction = "Answer."
			}
			child, err := llmagent.New(cfg)
			if err != nil {
				t.Fatal(err)
			}
			seq, err := sequentialagent.New(sequentialagent.Config{
				AgentConfig: agent.Config{Name: "seq", SubAgents: []agent.Agent{child}},
			})
			if err != nil {
				t.Fatal(err)
			}
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             seq,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			start := make(chan struct{})
			var wg sync.WaitGroup
			for i := range 10 {
				wg.Go(func() {
					<-start
					for _, err := range r.Run(t.Context(), "u", fmt.Sprintf("s-run-%d", i), genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
						if err != nil {
							t.Errorf("Run() error = %v", err)
						}
					}
				})
				wg.Go(func() {
					<-start
					if err := drainLive(r, t.Context(), "u", fmt.Sprintf("s-live-%d", i)); err != nil {
						t.Errorf("RunLive() error = %v", err)
					}
				})
			}
			close(start)
			wg.Wait()

			liveSetups := dualModel.snapshotLiveSetups()
			if len(liveSetups) != 10 {
				t.Fatalf("got %d live setups, want 10", len(liveSetups))
			}
			for i, setup := range liveSetups {
				if got := countNamed(setup.toolNames(), "task_completed"); got != 1 {
					t.Errorf("live setup %d has %d task_completed tools, want 1", i, got)
				}
				if got := strings.Count(setup.systemInstruction(), completionInstructionMarker); got != 1 {
					t.Errorf("live setup %d has %d completion instructions, want 1: %q", i, got, setup.systemInstruction())
				}
			}

			runReqs := dualModel.snapshotRunReqs()
			if len(runReqs) != 10 {
				t.Fatalf("got %d Run requests, want 10", len(runReqs))
			}
			for i, req := range runReqs {
				if _, ok := req.Tools["task_completed"]; ok {
					t.Errorf("non-live Run request %d leaked task_completed tool", i)
				}
				if req.Config != nil && req.Config.SystemInstruction != nil {
					for _, p := range req.Config.SystemInstruction.Parts {
						if strings.Contains(p.Text, completionInstructionMarker) {
							t.Errorf("non-live Run request %d leaked live completion instruction: %q", i, p.Text)
						}
					}
				}
			}
		})
	}
}

func TestSequentialAgent_RunAfterRunLiveDoesNotLeakLiveAdditions(t *testing.T) {
	dualModel := newRecordingDualModel(t)
	child, err := llmagent.New(llmagent.Config{
		Name:        "child",
		Model:       dualModel,
		Instruction: "Answer concisely.",
	})
	if err != nil {
		t.Fatal(err)
	}
	seq := newSequentialAgent(t, []agent.Agent{child}, "seq")
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             seq,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}

	if err := drainLive(r, t.Context(), "u", "s-live"); err != nil {
		t.Fatalf("RunLive() error = %v", err)
	}
	for _, err := range r.Run(t.Context(), "u", "s-run", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}

	liveSetups := dualModel.snapshotLiveSetups()
	if len(liveSetups) != 1 || countNamed(liveSetups[0].toolNames(), "task_completed") != 1 {
		t.Fatalf("live setup did not carry task_completed: %+v", liveSetups)
	}

	runReqs := dualModel.snapshotRunReqs()
	if len(runReqs) != 1 {
		t.Fatalf("got %d Run requests, want 1", len(runReqs))
	}
	if _, ok := runReqs[0].Tools["task_completed"]; ok {
		t.Error("Run after RunLive received leaked task_completed tool")
	}
	if runReqs[0].Config != nil && runReqs[0].Config.SystemInstruction != nil {
		for _, p := range runReqs[0].Config.SystemInstruction.Parts {
			if strings.Contains(p.Text, completionInstructionMarker) {
				t.Errorf("Run after RunLive received leaked completion instruction: %q", p.Text)
			}
		}
	}
}

func TestSequentialAgent_RunLive_ConcurrentInjectionIsVisibleToEveryCaller(t *testing.T) {
	for _, tt := range []struct {
		name    string
		parents int
	}{
		{name: "same_parent", parents: 1},
		{name: "shared_children_between_parents", parents: 2},
	} {
		t.Run(tt.name, func(t *testing.T) {
			for range 3 {
				models := make([]*recordingDualModel, 3)
				children := make([]agent.Agent, 3)
				for i := range children {
					models[i] = newRecordingDualModel(t)
					ch, err := llmagent.New(llmagent.Config{
						Name:        fmt.Sprintf("child_%d", i),
						Model:       models[i],
						Instruction: fmt.Sprintf("Work %d.", i),
					})
					if err != nil {
						t.Fatal(err)
					}
					children[i] = ch
				}
				runners := make([]*runner.Runner, tt.parents)
				for i := range runners {
					seq := newSequentialAgent(t, children, fmt.Sprintf("sequential_%d", i))
					r, err := runner.New(runner.Config{
						AppName:           fmt.Sprintf("app_%d", i),
						Agent:             seq,
						SessionService:    session.InMemoryService(),
						AutoCreateSession: true,
					})
					if err != nil {
						t.Fatal(err)
					}
					runners[i] = r
				}

				const callers = 12
				start := make(chan struct{})
				var wg sync.WaitGroup
				for caller := range callers {
					wg.Go(func() {
						<-start
						r := runners[caller%len(runners)]
						if err := drainLive(r, t.Context(), "u", fmt.Sprintf("s-%d", caller)); err != nil {
							t.Errorf("RunLive() error = %v", err)
						}
					})
				}
				close(start)
				wg.Wait()

				for i, m := range models {
					setups := m.snapshotLiveSetups()
					if len(setups) != callers {
						t.Fatalf("child %d saw %d live setups, want %d", i, len(setups), callers)
					}
					for j, setup := range setups {
						if got := countNamed(setup.toolNames(), "task_completed"); got != 1 {
							t.Errorf("child %d setup %d has %d task_completed tools, want 1", i, j, got)
						}
						if got := strings.Count(setup.systemInstruction(), completionInstructionMarker); got != 1 {
							t.Errorf("child %d setup %d has %d completion instructions, want 1", i, j, got)
						}
					}
					state := llminternal.Reveal(children[i].(llminternal.Agent))
					if len(state.Tools) != 0 {
						t.Errorf("child %d shared State.Tools was mutated: %v", i, state.Tools)
					}
					if strings.Contains(state.Instruction, completionInstructionMarker) {
						t.Errorf("child %d shared State.Instruction was mutated: %q", i, state.Instruction)
					}
				}
			}
		})
	}
}

func TestSequentialAgent_RunLive_PreservesExistingCompletionTool(t *testing.T) {
	type args struct{}
	type res struct {
		Done bool `json:"done"`
	}
	existing, err := functiontool.New(functiontool.Config{
		Name:        "task_completed",
		Description: "caller-provided completion tool",
	}, func(agent.Context, args) (res, error) {
		return res{Done: true}, nil
	})
	if err != nil {
		t.Fatal(err)
	}

	dualModel := newRecordingDualModel(t)
	child, err := llmagent.New(llmagent.Config{
		Name:        "child",
		Model:       dualModel,
		Tools:       []tool.Tool{existing},
		Instruction: "original instruction",
	})
	if err != nil {
		t.Fatal(err)
	}
	seq := newSequentialAgent(t, []agent.Agent{child}, "sequential")
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             seq,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}

	for i := range 2 {
		if err := drainLive(r, t.Context(), "u", fmt.Sprintf("s-%d", i)); err != nil {
			t.Fatalf("RunLive() #%d error = %v", i, err)
		}
	}

	setups := dualModel.snapshotLiveSetups()
	if len(setups) != 2 {
		t.Fatalf("got %d live setups, want 2", len(setups))
	}
	for i, setup := range setups {
		if got := countNamed(setup.toolNames(), "task_completed"); got != 1 {
			t.Errorf("setup %d has %d task_completed tools, want 1", i, got)
		}
		if strings.Contains(setup.systemInstruction(), completionInstructionMarker) {
			t.Errorf("setup %d appended completion instruction despite caller-provided task_completed: %q", i, setup.systemInstruction())
		}
	}

	state := llminternal.Reveal(child.(llminternal.Agent))
	if len(state.Tools) != 1 || state.Tools[0] != existing {
		t.Error("RunLive changed the caller's completion tool")
	}
	if state.Instruction != "original instruction" {
		t.Error("RunLive changed the instruction for a caller-provided completion tool")
	}
}

func TestSequentialAgent_RunLive_AppendsCompletionInstructionToProvider(t *testing.T) {
	errProvider := errors.New("provider failed")
	for _, tt := range []struct {
		name    string
		result  string
		err     error
		wantErr error
		want    string
	}{
		{
			name:   "appends_to_provider_result",
			result: "dynamic instruction",
			want:   "dynamic instruction",
		},
		{
			name:    "passes_provider_error_through",
			result:  "partial",
			err:     errProvider,
			wantErr: errProvider,
			want:    "partial",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dualModel := newRecordingDualModel(t)
			child, err := llmagent.New(llmagent.Config{
				Name:  "child",
				Model: dualModel,
				InstructionProvider: func(agent.ReadonlyContext) (string, error) {
					return tt.result, tt.err
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			seq := newSequentialAgent(t, []agent.Agent{child}, "sequential")
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             seq,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			for i := range 2 {
				err := drainLive(r, t.Context(), "u", fmt.Sprintf("s-%d", i))
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("RunLive() #%d error = %v, want %v", i, err, tt.wantErr)
				}
			}

			if tt.wantErr != nil {
				if len(dualModel.snapshotLiveSetups()) != 0 {
					t.Error("model should not be dialed when InstructionProvider fails")
				}
				return
			}

			setups := dualModel.snapshotLiveSetups()
			if len(setups) != 2 {
				t.Fatalf("got %d live setups, want 2", len(setups))
			}
			for i, setup := range setups {
				got := setup.systemInstruction()
				if !strings.HasPrefix(got, tt.want) {
					t.Errorf("setup %d instruction = %q, want prefix %q", i, got, tt.want)
				}
				if count := strings.Count(got, completionInstructionMarker); count != 1 {
					t.Errorf("setup %d has %d completion instructions, want 1: %q", i, count, got)
				}
				if gotTools := countNamed(setup.toolNames(), "task_completed"); gotTools != 1 {
					t.Errorf("setup %d has %d task_completed tools, want 1", i, gotTools)
				}
			}
		})
	}
}

// TestSequentialAgent_RunLive_ExternalCompositeLiveRunnerGetsOverlay ensures an
// external composite agent that implements RunLive and wraps an LLMAgent still
// receives the per-invocation task_completed overlay for its child.
func TestSequentialAgent_RunLive_ExternalCompositeLiveRunnerGetsOverlay(t *testing.T) {
	dualModel := newRecordingDualModel(t)
	child, err := llmagent.New(llmagent.Config{
		Name:        "child",
		Model:       dualModel,
		Instruction: "Delegate work.",
	})
	if err != nil {
		t.Fatal(err)
	}
	composite := &mockLiveAgent{
		Agent: mustAgent(agent.New(agent.Config{
			Name:      "external_live_composite",
			SubAgents: []agent.Agent{child},
		})),
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			sub := child
			return child.(liveRunnerForTest).RunLive(ctx.WithICDelta(&agent.InvocationContextDelta{Agent: &sub}))
		},
	}

	seq := newSequentialAgent(t, []agent.Agent{composite}, "outer")
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             seq,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}

	if err := drainLive(r, t.Context(), "u", "s-live"); err != nil {
		t.Fatalf("RunLive() error = %v", err)
	}

	setups := dualModel.snapshotLiveSetups()
	if len(setups) != 1 {
		t.Fatalf("got %d live setups, want 1", len(setups))
	}
	if got := countNamed(setups[0].toolNames(), "task_completed"); got != 1 {
		t.Errorf("external composite child has %d task_completed tools, want 1", got)
	}
	if got := strings.Count(setups[0].systemInstruction(), completionInstructionMarker); got != 1 {
		t.Errorf("external composite child has %d completion instructions, want 1: %q", got, setups[0].systemInstruction())
	}

	state := llminternal.Reveal(child.(llminternal.Agent))
	if len(state.Tools) != 0 || strings.Contains(state.Instruction, completionInstructionMarker) {
		t.Errorf("external composite child shared State was mutated: tools=%v inst=%q", state.Tools, state.Instruction)
	}
}

// TestSequentialAgent_RunLive_OutputArtifactChildNotOverlaid verifies the #1688
// guard: a sub-agent with OutputArtifact is never overlaid and still fails
// RunLive cleanly.
func TestSequentialAgent_RunLive_OutputArtifactChildNotOverlaid(t *testing.T) {
	dualModel := newRecordingDualModel(t)
	child, err := llmagent.New(llmagent.Config{
		Name:           "writer",
		Model:          dualModel,
		OutputArtifact: "report.md",
	})
	if err != nil {
		t.Fatal(err)
	}
	var gotOverlay bool
	state := llminternal.Reveal(child.(llminternal.Agent))
	probe := &mockLiveAgent{
		Agent: mustAgent(agent.New(agent.Config{Name: "probe"})),
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			_, gotOverlay = llminternal.LiveOverlayFor(ctx, state)
			return &dummyLiveSession{sendChan: make(chan agent.LiveRequest, 1)}, func(func(*session.Event, error) bool) {}, nil
		},
	}

	seq := newSequentialAgent(t, []agent.Agent{probe, child}, "seq")
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             seq,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}

	err = drainLive(r, t.Context(), "u", "s-live")
	if err == nil || !strings.Contains(err.Error(), "OutputArtifact") {
		t.Fatalf("RunLive() error = %v, want OutputArtifact error", err)
	}
	if gotOverlay {
		t.Error("OutputArtifact child unexpectedly received a LiveOverlay")
	}
}
