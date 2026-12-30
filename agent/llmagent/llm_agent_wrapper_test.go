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
	"iter"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/workflowinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/workflow"
)

// TestDispatchTaskFC_IsolationScope exercises the full
// chat-coordinator → task-delegation pipeline: a chat-mode root
// LlmAgent calls the TaskAgentTool that wraps a task-mode sub-agent,
// and we assert the sub-agent's emitted events carry the FC id as
// their IsolationScope.
func TestDispatchTaskFC_IsolationScope(t *testing.T) {
	t.Parallel()

	const (
		coordName = "coordinator"
		taskName  = "doer"
		fcID      = "fc-delegation-1"
	)

	// Task sub-agent: a task-mode LlmAgent driven by a scripted LLM
	// that immediately calls finish_task("done") and exits.
	taskLLM := &scriptedLLM{
		turns: []*model.LLMResponse{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							ID:   "finish-1",
							Name: "finish_task",
							Args: map[string]any{"result": "done"},
						},
					}},
				},
			},
		},
	}
	taskAgent, err := llmagent.New(llmagent.Config{
		Name:        taskName,
		Description: "Solves a delegated task.",
		Model:       taskLLM,
		Mode:        llmagent.ModeTask,
	})
	if err != nil {
		t.Fatalf("llmagent.New(task): %v", err)
	}

	// Coordinator: a chat-mode LlmAgent that on its first turn emits
	// a TaskAgentTool FC to delegate to the task sub-agent, then on
	// its second turn (after the wrapper synthesizes the task's FR)
	// emits a final text "delegation complete" and exits.
	coordLLM := &scriptedLLM{
		turns: []*model.LLMResponse{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							ID:   fcID,
							Name: taskName,
							Args: map[string]any{"request": "do the thing"},
						},
					}},
				},
			},
			{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{genai.NewPartFromText("delegation complete")},
				},
			},
		},
	}
	coord, err := llmagent.New(llmagent.Config{
		Name:      coordName,
		Model:     coordLLM,
		Mode:      llmagent.ModeChat,
		SubAgents: []agent.Agent{taskAgent},
	})
	if err != nil {
		t.Fatalf("llmagent.New(coord): %v", err)
	}

	// Runner setup.
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{
		AppName: "app", UserID: "u", SessionID: "s",
	}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	r, err := runner.New(runner.Config{Agent: coord, SessionService: svc, AppName: "app"})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	// Drive one user turn.
	events := []*session.Event{}
	for ev, err := range r.Run(t.Context(), "u", "s",
		&genai.Content{Parts: []*genai.Part{genai.NewPartFromText("go")}, Role: "user"},
		agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
		if err != nil {
			t.Fatalf("runner.Run: %v", err)
		}
		events = append(events, ev)
	}

	// We require that AT LEAST ONE event authored by the task agent
	// carries IsolationScope == fcID. Without the wiring in
	// dispatchTaskFC, the task agent would inherit the coordinator's
	// scope (empty), so this assertion would fail.
	//
	// We do NOT pin the exact event count or shape — the test is
	// scoped to the IsolationScope invariant; the wider chat-loop
	// behavior is covered by other tests.
	var seenTaskEventInScope bool
	var taskEventScopes []string // for failure diagnostics
	for _, ev := range events {
		if ev == nil || ev.Author != taskName {
			continue
		}
		taskEventScopes = append(taskEventScopes, ev.IsolationScope)
		if ev.IsolationScope == fcID {
			seenTaskEventInScope = true
		}
	}
	if !seenTaskEventInScope {
		t.Errorf("expected at least one event authored by task agent %q to carry "+
			"IsolationScope == %q (i.e. dispatchTaskFC passes WithIsolationScope(fc.ID)); "+
			"observed task-event scopes: %v",
			taskName, fcID, taskEventScopes)
	}
}

// scriptedLLM is a model.LLM that yields a fixed sequence of
// LLMResponses, one per call to GenerateContent. After exhausting the
// script, subsequent calls yield a terminal "done" text — this lets
// the runner's outer turn loop exit cleanly without hanging.
type scriptedLLM struct {
	turns    []*model.LLMResponse
	callIdx  int
	doneText string // override for the post-script fallback
}

func (s *scriptedLLM) Name() string { return "scripted-mock" }

func (*scriptedLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (s *scriptedLLM) GenerateContent(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	idx := s.callIdx
	s.callIdx++
	return func(yield func(*model.LLMResponse, error) bool) {
		if idx < len(s.turns) {
			yield(s.turns[idx], nil)
			return
		}
		// Post-script terminal turn so the runner exits cleanly even
		// if more LLM calls happen than scripted.
		text := s.doneText
		if text == "" {
			text = "done"
		}
		yield(&model.LLMResponse{
			Content: &genai.Content{
				Role:  "model",
				Parts: []*genai.Part{genai.NewPartFromText(text)},
			},
		}, nil)
	}
}

var _ model.LLM = (*scriptedLLM)(nil)

func newStubNodeContext(t *testing.T, a agent.Agent, isolationScope string) agent.Context {
	t.Helper()
	ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:          a,
		IsolationScope: isolationScope,
		InvocationID:   "inv-test",
	})
	return agent.NewContext(ic)
}

func makeLLMAgent(t *testing.T, name string, opts ...func(*llmagent.Config)) agent.Agent {
	t.Helper()
	cfg := llmagent.Config{
		Name:        name,
		Description: "test agent",
		Model:       &scriptedLLM{},
	}
	for _, opt := range opts {
		opt(&cfg)
	}
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q): %v", name, err)
	}
	return a
}

func withMode(m llmagent.Mode) func(*llmagent.Config) {
	return func(c *llmagent.Config) { c.Mode = m }
}

func withOutputSchema(s *genai.Schema) func(*llmagent.Config) {
	return func(c *llmagent.Config) { c.OutputSchema = s }
}

func withOutputKey(k string) func(*llmagent.Config) {
	return func(c *llmagent.Config) { c.OutputKey = k }
}

// =============================================================================
// llmagent.PrepareLLMAgentInput
// =============================================================================

// TestPrepareLLMAgentInput pins the seeded-input contract: only
// single_turn agents with a non-nil nodeInput produce a seed event;
// everything else returns nil.
func TestPrepareLLMAgentInput(t *testing.T) {
	t.Parallel()

	t.Run("nil nodeInput returns nil", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "x", withMode(llmagent.ModeSingleTurn))
		ctx := newStubNodeContext(t, a, "")
		if got := llmagent.PrepareLLMAgentInput(a, ctx, nil); got != nil {
			t.Errorf("llmagent.PrepareLLMAgentInput(nil) = %v, want nil", got)
		}
	})

	// The function is exported, and both things it does with ctx — resolving the
	// mode, and reading InvocationID for the event — dereference it. Every other
	// subtest supplies a real context, so without this one the guard never runs.
	t.Run("nil ctx returns nil instead of panicking", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "x", withMode(llmagent.ModeSingleTurn))
		if got := llmagent.PrepareLLMAgentInput(a, nil, "some input"); got != nil {
			t.Errorf("llmagent.PrepareLLMAgentInput with a nil ctx = %v, want nil", got)
		}
	})

	t.Run("non-LlmAgent returns nil", func(t *testing.T) {
		t.Parallel()
		a, err := agent.New(agent.Config{Name: "plain"})
		if err != nil {
			t.Fatal(err)
		}
		ctx := newStubNodeContext(t, a, "")
		if got := llmagent.PrepareLLMAgentInput(a, ctx, "ignored"); got != nil {
			t.Errorf("llmagent.PrepareLLMAgentInput on non-LlmAgent = %v, want nil", got)
		}
	})

	t.Run("chat mode returns nil (no seeding)", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "chat", withMode(llmagent.ModeChat))
		ctx := newStubNodeContext(t, a, "")
		if got := llmagent.PrepareLLMAgentInput(a, ctx, "input"); got != nil {
			t.Errorf("llmagent.PrepareLLMAgentInput on chat-mode = %v, want nil", got)
		}
	})

	t.Run("task mode returns nil (FC-driven, no seeding)", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "task", withMode(llmagent.ModeTask))
		ctx := newStubNodeContext(t, a, "")
		if got := llmagent.PrepareLLMAgentInput(a, ctx, "input"); got != nil {
			t.Errorf("llmagent.PrepareLLMAgentInput on task-mode = %v, want nil", got)
		}
	})

	t.Run("single_turn + string input yields user-role text part", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "st", withMode(llmagent.ModeSingleTurn))
		ctx := newStubNodeContext(t, a, "")
		got := llmagent.PrepareLLMAgentInput(a, ctx, "hello there")
		if got == nil {
			t.Fatal("llmagent.PrepareLLMAgentInput returned nil; want non-nil event")
			return
		}
		if got.Author != "user" {
			t.Errorf("Author = %q, want %q", got.Author, "user")
		}
		if got.Content == nil || got.Content.Role != genai.RoleUser {
			t.Fatalf("Content/Role mismatch: %+v", got.Content)
			return
		}
		if len(got.Content.Parts) != 1 || got.Content.Parts[0].Text != "hello there" {
			t.Errorf("Parts = %+v, want one text part 'hello there'", got.Content.Parts)
		}
	})

	t.Run("single_turn + *genai.Content reuses parts and forces role=user", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "st", withMode(llmagent.ModeSingleTurn))
		ctx := newStubNodeContext(t, a, "")
		input := &genai.Content{
			Role:  "model", // deliberately wrong; must be forced to user
			Parts: []*genai.Part{{Text: "part one"}, {Text: "part two"}},
		}
		got := llmagent.PrepareLLMAgentInput(a, ctx, input)
		if got == nil {
			t.Fatal("expected non-nil event")
			return
		}
		if got.Content.Role != genai.RoleUser {
			t.Errorf("Role = %q, want %q (must be forced to user)", got.Content.Role, genai.RoleUser)
		}
		if diff := cmp.Diff(input.Parts, got.Content.Parts); diff != "" {
			t.Errorf("Parts mismatch (-input +got):\n%s", diff)
		}
	})

	t.Run("single_turn + struct input is JSON-marshaled", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "st", withMode(llmagent.ModeSingleTurn))
		ctx := newStubNodeContext(t, a, "")
		input := map[string]any{"task": "summarize", "limit": 5}
		got := llmagent.PrepareLLMAgentInput(a, ctx, input)
		if got == nil {
			t.Fatal("expected non-nil event")
			return
		}
		if len(got.Content.Parts) != 1 {
			t.Fatalf("Parts count = %d, want 1", len(got.Content.Parts))
			return
		}
		text := got.Content.Parts[0].Text
		// JSON map iteration order is non-deterministic; check both keys present.
		if !strings.Contains(text, `"task":"summarize"`) ||
			!strings.Contains(text, `"limit":5`) {
			t.Errorf("text %q does not look like marshaled %+v", text, input)
		}
	})

	t.Run("single_turn + IsolationScope on ctx propagates to event", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "st", withMode(llmagent.ModeSingleTurn))
		const scope = "iso-scope-xyz"
		ctx := newStubNodeContext(t, a, scope)
		got := llmagent.PrepareLLMAgentInput(a, ctx, "hello")
		if got == nil {
			t.Fatal("expected non-nil event")
			return
		}
		if got.IsolationScope != scope {
			t.Errorf("IsolationScope = %q, want %q", got.IsolationScope, scope)
		}
	})

	t.Run("single_turn + empty IsolationScope leaves event scope empty", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "st", withMode(llmagent.ModeSingleTurn))
		ctx := newStubNodeContext(t, a, "")
		got := llmagent.PrepareLLMAgentInput(a, ctx, "hello")
		if got == nil {
			t.Fatal("expected non-nil event")
			return
		}
		if got.IsolationScope != "" {
			t.Errorf("IsolationScope = %q, want empty", got.IsolationScope)
		}
	})

	// What this function's change actually did: it reads the resolved mode
	// rather than the declaration, so an UNDECLARED agent seeds when a
	// placement bound it single_turn and does not otherwise. Every row above
	// declares a mode, so none of them can tell the two apart.
	//
	// Only the second row discriminates — the first passes on the merge base
	// too, where an undeclared agent simply failed the declaration test. It is
	// the control, and it is here because there was no unset-mode row at all.
	t.Run("undeclared with no binding returns nil", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "u")
		ctx := newStubNodeContext(t, a, "")
		if got := llmagent.PrepareLLMAgentInput(a, ctx, "hello"); got != nil {
			t.Errorf("PrepareLLMAgentInput for an unplaced undeclared agent = %v, want nil", got)
		}
	})

	t.Run("undeclared bound single_turn by a placement seeds", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "u")
		internalAgent, ok := a.(llminternal.Agent)
		if !ok {
			t.Fatal("agent is not an llminternal.Agent")
		}
		state := llminternal.Reveal(internalAgent)
		bound := llminternal.WithBoundMode(t.Context(), a.Name(), state, llminternal.ModeSingleTurn)
		ic := icontext.NewInvocationContext(bound, icontext.InvocationContextParams{
			Agent:        a,
			InvocationID: "inv-bound",
		})
		got := llmagent.PrepareLLMAgentInput(a, agent.NewContext(ic), "hello")
		if got == nil {
			t.Fatal("expected a seed event for an agent a placement bound single_turn; got nil")
		}
	})
}

func TestProcessLLMAgentOutput(t *testing.T) {
	t.Parallel()

	t.Run("nil event is no-op", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "x")
		if err := llmagent.ProcessLLMAgentOutput(a, nil); err != nil {
			t.Errorf("err = %v, want nil", err)
		}
	})

	t.Run("event with FunctionCall is skipped", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "x")
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{ID: "fc-1", Name: "f"},
					}},
				},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatal(err)
			return
		}
		if ev.Output != nil {
			t.Errorf("Output = %v on FC event, want nil (skipped)", ev.Output)
		}
		if ev.NodeInfo != nil && ev.NodeInfo.MessageAsOutput {
			t.Errorf("MessageAsOutput = true on FC event, want unset")
		}
	})

	t.Run("partial event is skipped", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "x")
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Partial: true,
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: "partial"}},
				},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatal(err)
		}
		if ev.Output != nil {
			t.Errorf("Output = %v on partial event, want nil", ev.Output)
		}
	})

	t.Run("non-model role is skipped", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "x")
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  genai.RoleUser,
					Parts: []*genai.Part{{Text: "from user"}},
				},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatal(err)
		}
		if ev.Output != nil {
			t.Errorf("Output = %v on non-model event, want nil", ev.Output)
		}
	})

	t.Run("non-LlmAgent is skipped", func(t *testing.T) {
		t.Parallel()
		a, err := agent.New(agent.Config{Name: "plain"})
		if err != nil {
			t.Fatal(err)
		}
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "hi"}}},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatal(err)
		}
		if ev.Output != nil {
			t.Errorf("Output = %v on non-LlmAgent event, want nil", ev.Output)
		}
	})

	t.Run("plain text reply: Output=text, MessageAsOutput=true, no state_delta", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "x")
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "the answer"}}},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatal(err)
		}
		if got, want := ev.Output, any("the answer"); got != want {
			t.Errorf("Output = %v, want %v", got, want)
		}
		if ev.NodeInfo == nil || !ev.NodeInfo.MessageAsOutput {
			t.Errorf("MessageAsOutput not set; got NodeInfo = %+v", ev.NodeInfo)
		}
		if len(ev.Actions.StateDelta) != 0 {
			t.Errorf("StateDelta = %v, want empty (no OutputKey configured)", ev.Actions.StateDelta)
		}
	})

	t.Run("multi-part text concatenation skips Thought parts", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "x")
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{Text: "thinking out loud", Thought: true},
						{Text: "real answer "},
						{Text: "continued"},
					},
				},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatal(err)
		}
		if got, want := ev.Output, any("real answer continued"); got != want {
			t.Errorf("Output = %v, want %v (thought parts must be excluded)", got, want)
		}
	})

	t.Run("OutputKey populates Actions.StateDelta", func(t *testing.T) {
		t.Parallel()
		const key = "my_key"
		a := makeLLMAgent(t, "x", withOutputKey(key))
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "value"}}},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatal(err)
		}
		if got, want := ev.Actions.StateDelta[key], any("value"); got != want {
			t.Errorf("StateDelta[%q] = %v, want %v", key, got, want)
		}
	})

	t.Run("OutputSchema valid JSON: Output is parsed", func(t *testing.T) {
		t.Parallel()
		schema := &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"name": {Type: genai.TypeString},
			},
		}
		a := makeLLMAgent(t, "x", withOutputSchema(schema))
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: `{"name":"alice"}`}},
				},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatalf("err = %v, want nil", err)
		}
		got, ok := ev.Output.(map[string]any)
		if !ok {
			t.Fatalf("Output type = %T, want map[string]any (parsed object)", ev.Output)
		}
		if got["name"] != "alice" {
			t.Errorf("Output[\"name\"] = %v, want \"alice\"", got["name"])
		}
	})

	t.Run("OutputSchema valid JSON: parsed Output is not marked MessageAsOutput", func(t *testing.T) {
		t.Parallel()
		schema := &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"title": {Type: genai.TypeString},
			},
		}
		const key = "story"
		a := makeLLMAgent(t, "x", withOutputSchema(schema), withOutputKey(key))
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: `{"title":"T"}`}},
				},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatalf("err = %v, want nil", err)
		}
		want := map[string]any{"title": "T"}
		if diff := cmp.Diff(want, ev.Output); diff != "" {
			t.Errorf("Output mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(want, ev.Actions.StateDelta[key]); diff != "" {
			t.Errorf("StateDelta[%q] mismatch (-want +got):\n%s", key, diff)
		}
		if ev.NodeInfo != nil && ev.NodeInfo.MessageAsOutput {
			t.Errorf("MessageAsOutput = true, want unset (the parsed Output is the node output)")
		}
	})

	t.Run("OutputSchema empty object reply: Output is the empty map, not marked MessageAsOutput", func(t *testing.T) {
		t.Parallel()
		schema := &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"title": {Type: genai.TypeString},
			},
		}
		a := makeLLMAgent(t, "x", withOutputSchema(schema))
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: "{}"}},
				},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatalf("err = %v, want nil", err)
		}
		if diff := cmp.Diff(map[string]any{}, ev.Output); diff != "" {
			t.Errorf("Output mismatch (-want +got):\n%s", diff)
		}
		if ev.NodeInfo != nil && ev.NodeInfo.MessageAsOutput {
			t.Errorf("MessageAsOutput = true, want unset (the empty map is the node output)")
		}
	})

	t.Run("OutputSchema null reply: marked MessageAsOutput", func(t *testing.T) {
		t.Parallel()
		schema := &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"title": {Type: genai.TypeString},
			},
		}
		a := makeLLMAgent(t, "x", withOutputSchema(schema))
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: "null"}},
				},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatalf("err = %v, want nil", err)
		}
		if ev.NodeInfo == nil || !ev.NodeInfo.MessageAsOutput {
			t.Errorf("MessageAsOutput is unset, want true (a null reply has no parsed value to keep)")
		}
	})

	t.Run("OutputSchema invalid JSON: returns validation error", func(t *testing.T) {
		t.Parallel()
		schema := &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"age": {Type: genai.TypeInteger},
			},
			Required: []string{"age"},
		}
		a := makeLLMAgent(t, "x", withOutputSchema(schema))
		const raw = `{"wrong":"shape"}`
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: raw}},
				},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err == nil {
			t.Fatalf("err = nil, want a schema-validation error for raw=%q", raw)
		}
	})

	t.Run("OutputSchema + whitespace-only text: Output stays nil, no error", func(t *testing.T) {
		t.Parallel()
		schema := &genai.Schema{Type: genai.TypeObject}
		a := makeLLMAgent(t, "x", withOutputSchema(schema))
		const raw = "   " // whitespace-only
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: raw}},
				},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatalf("err = %v, want nil (whitespace short-circuits to nil)", err)
		}
		if ev.Output != nil {
			t.Errorf("Output = %v, want nil (whitespace text must NOT be returned as the output)", ev.Output)
		}
		if ev.NodeInfo == nil || !ev.NodeInfo.MessageAsOutput {
			t.Errorf("MessageAsOutput should still be set")
		}
	})

	t.Run("pre-existing NodeInfo is preserved", func(t *testing.T) {
		t.Parallel()
		a := makeLLMAgent(t, "x")
		ev := &session.Event{
			NodeInfo: &session.NodeInfo{Path: "outer/inner"},
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "ok"}}},
			},
		}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatal(err)
		}
		if ev.NodeInfo.Path != "outer/inner" {
			t.Errorf("NodeInfo.Path = %q, want preserved %q", ev.NodeInfo.Path, "outer/inner")
		}
		if !ev.NodeInfo.MessageAsOutput {
			t.Errorf("MessageAsOutput not set after preserving Path")
		}
	})
}

// TestRunLLMAgentAsNode_NonLLMAgent_Errors covers the early-out:
// passing a non-LlmAgent yields a single error event and terminates.
func TestRunLLMAgentAsNode_NonLLMAgent_Errors(t *testing.T) {
	t.Parallel()
	a, err := agent.New(agent.Config{Name: "plain"})
	if err != nil {
		t.Fatal(err)
	}
	ctx := newStubNodeContext(t, a, "")

	var gotErr error
	var gotEvents int
	for ev, err := range llmagent.RunLLMAgentAsNode(a, ctx, nil) {
		if err != nil {
			gotErr = err
		}
		if ev != nil {
			gotEvents++
		}
	}
	if gotErr == nil {
		t.Fatal("expected an error for non-LlmAgent; got nil")
	}
	if !strings.Contains(gotErr.Error(), "not an LlmAgent") {
		t.Errorf("err = %q, want it to mention 'not an LlmAgent'", gotErr.Error())
	}
	if gotEvents != 0 {
		t.Errorf("got %d events, want 0 (only an error)", gotEvents)
	}
}

// TestRunLLMAgentAsNode_UnsupportedMode_Errors covers mode value validation.
func TestRunLLMAgentAsNode_UnsupportedMode_Errors(t *testing.T) {
	t.Parallel()
	a := makeLLMAgent(t, "x", withMode(llmagent.Mode("bogus")))
	ctx := newStubNodeContext(t, a, "")

	var gotErr error
	for _, err := range llmagent.RunLLMAgentAsNode(a, ctx, nil) {
		if err != nil {
			gotErr = err
		}
	}
	if gotErr == nil {
		t.Fatal("expected an error for unsupported mode; got nil")
	}
	if !strings.Contains(gotErr.Error(), "task, single_turn, and chat") {
		t.Errorf("err = %q, want it to enumerate the supported modes", gotErr.Error())
	}
}

// Resolving the mode reads ctx, so an exported entry point has to reject a nil
// one rather than dereference it. This agent declares single_turn, so on the
// merge base it passed the mode check and then panicked at ctx.UserContent().
// Erroring before any of that is better. (The bogus-mode test above is the case
// where the base did error at the check.)
func TestRunLLMAgentAsNode_NilContext_Errors(t *testing.T) {
	t.Parallel()
	a := makeLLMAgent(t, "x", withMode(llmagent.ModeSingleTurn))

	var gotErr error
	for _, err := range llmagent.RunLLMAgentAsNode(a, nil, nil) {
		if err != nil {
			gotErr = err
		}
	}
	if gotErr == nil {
		t.Fatal("expected an error for a nil context; got nil")
	}
	if !strings.Contains(gotErr.Error(), "nil context") {
		t.Errorf("err = %q, want it to mention a nil context", gotErr.Error())
	}
}

// A declared single_turn agent can reach the wrapper with nothing bound for
// it: runner.findAgentToRun picks such a sub-agent to handle the next turn,
// and no graph node is involved. The wrapper binds the mode it resolved before
// running the agent, so the request processors take the same branch it did.
// Without that, the wrapper drives one turn while the contents processor still
// assembles the whole conversation.
func TestRunLLMAgentAsNode_DeclaredSingleTurn_BindsForTheRequestProcessors(t *testing.T) {
	t.Parallel()

	llm := &recordingLLM{}
	a, err := llmagent.New(llmagent.Config{
		Name:  "worker",
		Model: llm,
		Mode:  llmagent.ModeSingleTurn,
	})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}

	svc := session.InMemoryService()
	resp, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u"})
	if err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	// The current user turn has to be in the session, as the runner puts it
	// there before running the agent: the backward scan that isolates the
	// current turn skips this agent's own events, so a history ending on one
	// pivots at index 0 and returns everything either way.
	prior := []*session.Event{
		{Author: "user", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("EARLIER_TURN", "user")}},
		{Author: "worker", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("earlier answer", "model")}},
		{Author: "user", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("current question", "user")}},
	}
	for _, ev := range prior {
		if err := svc.AppendEvent(t.Context(), resp.Session, ev); err != nil {
			t.Fatalf("AppendEvent: %v", err)
		}
	}

	ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:        a,
		Session:      resp.Session,
		UserContent:  genai.NewContentFromText("current question", "user"),
		InvocationID: "inv-declared-single-turn",
	})
	// nodeInput is nil, which is the resume shape of the runner path rather than
	// every turn of it — a fresh turn passes the user text down. Nil is what
	// this test wants either way: with nothing to seed, hiding history rests on
	// the binding alone.
	for _, err := range llmagent.RunLLMAgentAsNode(a, agent.NewContext(ic), nil) {
		if err != nil {
			t.Fatalf("RunLLMAgentAsNode: %v", err)
		}
	}

	if llm.got == nil {
		t.Fatal("model was never called")
	}
	for _, c := range llm.got.Contents {
		for _, p := range c.Parts {
			if p != nil && strings.Contains(p.Text, "EARLIER_TURN") {
				t.Errorf("declared single_turn agent saw conversation history; contents = %v", llm.got.Contents)
			}
		}
	}
}

// recordingLLM keeps the first request it serves and always answers with text.
type recordingLLM struct{ got *model.LLMRequest }

func (*recordingLLM) Name() string { return "recording" }

func (*recordingLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *recordingLLM) GenerateContent(_ context.Context, r *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	if m.got == nil {
		m.got = r
	}
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{Content: &genai.Content{
			Role:  "model",
			Parts: []*genai.Part{{Text: "answer"}},
		}}, nil)
	}
}

var _ model.LLM = (*recordingLLM)(nil)

// TestRunLLMAgentAsNode_Task_HappyPath drives a task-mode agent
// end-to-end via the runner. The scripted LLM emits finish_task
// immediately; the wrapper must promote the args under the wrapper
// key as the task's terminal Output. The task agent's events are
// scoped (see TestDispatchTaskFC_IsolationScope) so we verify the
// FC and the success FR appear in the per-task event stream.
func TestRunLLMAgentAsNode_Task_HappyPath(t *testing.T) {
	t.Parallel()
	const (
		coordName    = "coord"
		taskName     = "doer"
		fcID         = "fc-happy-task"
		expectedTask = "summarize"
	)
	taskLLM := &scriptedLLM{
		turns: []*model.LLMResponse{{
			Content: &genai.Content{
				Role: "model",
				Parts: []*genai.Part{{
					FunctionCall: &genai.FunctionCall{
						ID:   "finish-1",
						Name: "finish_task",
						Args: map[string]any{"result": expectedTask},
					},
				}},
			},
		}},
	}
	taskAgent := makeLLMAgent(t, taskName,
		withMode(llmagent.ModeTask),
		func(c *llmagent.Config) { c.Model = taskLLM },
	)
	coordLLM := &scriptedLLM{
		turns: []*model.LLMResponse{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							ID:   fcID,
							Name: taskName,
							Args: map[string]any{"request": "summarize the corpus"},
						},
					}},
				},
			},
			{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{genai.NewPartFromText("delegation complete")},
				},
			},
		},
	}
	coord, err := llmagent.New(llmagent.Config{
		Name:      coordName,
		Model:     coordLLM,
		Mode:      llmagent.ModeChat,
		SubAgents: []agent.Agent{taskAgent},
	})
	if err != nil {
		t.Fatalf("llmagent.New(coord): %v", err)
	}

	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{
		AppName: "app", UserID: "u", SessionID: "s",
	}); err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{Agent: coord, SessionService: svc, AppName: "app"})
	if err != nil {
		t.Fatal(err)
	}

	var sawFinishFC bool
	var sawSuccessFR bool
	for ev, err := range r.Run(t.Context(), "u", "s",
		&genai.Content{Parts: []*genai.Part{genai.NewPartFromText("go")}, Role: "user"},
		agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
		if err != nil {
			t.Fatalf("runner.Run: %v", err)
		}
		if ev == nil || ev.Author != taskName {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p == nil {
				continue
			}
			if p.FunctionCall != nil && p.FunctionCall.Name == "finish_task" {
				sawFinishFC = true
			}
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "finish_task" {
				sawSuccessFR = true
			}
		}
	}
	if !sawFinishFC {
		t.Error("expected the task agent to emit a finish_task FunctionCall event")
	}
	if !sawSuccessFR {
		t.Error("expected the task agent to receive a finish_task FunctionResponse event")
	}
}

func runChatCoordinatorOneTurn(t *testing.T, coord agent.Agent, userText string) []*session.Event {
	t.Helper()
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{
		AppName: "app", UserID: "u", SessionID: "s",
	}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	r, err := runner.New(runner.Config{Agent: coord, SessionService: svc, AppName: "app"})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	events := []*session.Event{}
	for ev, err := range r.Run(t.Context(), "u", "s",
		&genai.Content{Parts: []*genai.Part{genai.NewPartFromText(userText)}, Role: "user"},
		agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
		if err != nil {
			t.Fatalf("runner.Run: %v", err)
		}
		if ev != nil {
			events = append(events, ev)
		}
	}
	return events
}

// TestChatRoot_TwoTaskSubAgents_Sequential verifies that
// a chat coordinator emits two task-delegation FCs sequentially: one
// to sub_a, then (after sub_a's FR arrives) one to sub_b. Both task
// agents must run to completion (finish_task → success FR), and
// the coordinator must see both FRs before producing its final reply.
//
// Note on chat-loop semantics: the coordinator's first LLM turn emits
// ONE task FC (to sub_a); the wrapper dispatches it and synthesizes
// the FR; the loop re-enters Agent.Run; the second LLM turn emits the
// FC for sub_b; same dispatch; loop re-enters once more; the third
// LLM turn emits the final coordinator reply. So this test pins
// runChat's sequential dispatch-and-re-enter behavior.
func TestChatRoot_TwoTaskSubAgents_Sequential(t *testing.T) {
	t.Parallel()
	const (
		coordName = "coord"
		nameA     = "sub_a"
		nameB     = "sub_b"
		fcIDA     = "fc-a"
		fcIDB     = "fc-b"
	)

	makeTaskAgent := func(name string) agent.Agent {
		llm := &scriptedLLM{
			turns: []*model.LLMResponse{{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							ID:   "finish-" + name,
							Name: "finish_task",
							Args: map[string]any{"result": "done-" + name},
						},
					}},
				},
			}},
		}
		return makeLLMAgent(t, name,
			withMode(llmagent.ModeTask),
			func(c *llmagent.Config) { c.Model = llm },
		)
	}
	subA := makeTaskAgent(nameA)
	subB := makeTaskAgent(nameB)

	// Coordinator emits FC-A first, then FC-B (after seeing FR-A
	// synthesized into session), then a final "all done" reply.
	coordLLM := &scriptedLLM{
		turns: []*model.LLMResponse{
			{Content: fcContent(fcIDA, nameA, map[string]any{"q": "first"})},
			{Content: fcContent(fcIDB, nameB, map[string]any{"q": "second"})},
			{Content: &genai.Content{
				Role:  "model",
				Parts: []*genai.Part{genai.NewPartFromText("all done")},
			}},
		},
	}
	coord, err := llmagent.New(llmagent.Config{
		Name:      coordName,
		Model:     coordLLM,
		Mode:      llmagent.ModeChat,
		SubAgents: []agent.Agent{subA, subB},
	})
	if err != nil {
		t.Fatal(err)
	}

	events := runChatCoordinatorOneTurn(t, coord, "go")

	// Both task agents must have completed: each should have emitted
	// a finish_task FC AND received the success FR.
	sawFinishFC := map[string]bool{}
	sawSuccessFR := map[string]bool{}
	for _, ev := range events {
		if ev.Author != nameA && ev.Author != nameB {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p == nil {
				continue
			}
			if p.FunctionCall != nil && p.FunctionCall.Name == "finish_task" {
				sawFinishFC[ev.Author] = true
			}
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "finish_task" {
				sawSuccessFR[ev.Author] = true
			}
		}
	}
	for _, name := range []string{nameA, nameB} {
		if !sawFinishFC[name] {
			t.Errorf("task agent %q did not emit finish_task FC", name)
		}
		if !sawSuccessFR[name] {
			t.Errorf("task agent %q did not receive finish_task FR", name)
		}
	}
}

// TestChatTask_ValidationErrorDrivesRetry verifies that
// a task agent's first finish_task call has invalid args (missing
// required field per the output schema). The FinishTaskTool returns
// an error-dict FR which the LLM sees on the next round; the LLM
// then retries finish_task with valid args. The test asserts both
// attempts were issued and the second succeeded.
func TestChatTask_ValidationErrorDrivesRetry(t *testing.T) {
	t.Parallel()
	const (
		coordName = "coord"
		taskName  = "doer"
		fcID      = "fc-retry-task"
	)
	schema := &genai.Schema{
		Type:       genai.TypeObject,
		Properties: map[string]*genai.Schema{"answer": {Type: genai.TypeString}},
		Required:   []string{"answer"},
	}

	// Task LLM: first turn issues a finish_task with the wrong field
	// (`wrong_field` instead of `answer`). After the FinishTaskTool's
	// error FR appears in session, the second turn issues a corrected
	// finish_task with `answer`. A safety third turn emits text "done"
	// in case the script is over-consumed.
	taskLLM := &scriptedLLM{
		turns: []*model.LLMResponse{
			{Content: fcContent("ft-bad", "finish_task",
				map[string]any{"wrong_field": "oops"})},
			{Content: fcContent("ft-good", "finish_task",
				map[string]any{"answer": "42"})},
		},
		doneText: "should not be reached",
	}
	taskAgent := makeLLMAgent(t, taskName,
		withMode(llmagent.ModeTask),
		withOutputSchema(schema),
		func(c *llmagent.Config) { c.Model = taskLLM },
	)

	coordLLM := &scriptedLLM{
		turns: []*model.LLMResponse{
			{Content: fcContent(fcID, taskName, map[string]any{"request": "what is x?"})},
			{Content: &genai.Content{
				Role:  "model",
				Parts: []*genai.Part{genai.NewPartFromText("delegation complete")},
			}},
		},
	}
	coord, err := llmagent.New(llmagent.Config{
		Name:      coordName,
		Model:     coordLLM,
		Mode:      llmagent.ModeChat,
		SubAgents: []agent.Agent{taskAgent},
	})
	if err != nil {
		t.Fatal(err)
	}

	events := runChatCoordinatorOneTurn(t, coord, "go")

	// We expect two finish_task FCs from the task agent (the bad one,
	// then the corrected one), and the second-attempt FR should be
	// the success message.
	var finishFCs int
	var sawErrorFR bool
	var sawSuccessFR bool
	for _, ev := range events {
		if ev.Author != taskName {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p == nil {
				continue
			}
			if p.FunctionCall != nil && p.FunctionCall.Name == "finish_task" {
				finishFCs++
			}
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "finish_task" {
				if _, hasErr := p.FunctionResponse.Response["error"]; hasErr {
					sawErrorFR = true
				}
				if v, ok := p.FunctionResponse.Response["result"].(string); ok &&
					v == workflowinternal.FinishTaskSuccessResult {
					sawSuccessFR = true
				}
			}
		}
	}
	if finishFCs != 2 {
		t.Errorf("expected 2 finish_task FCs (bad then good), got %d", finishFCs)
	}
	if !sawErrorFR {
		t.Error("expected the FinishTaskTool to return an error FR for the bad finish_task args")
	}
	if !sawSuccessFR {
		t.Error("expected the FinishTaskTool to return a success FR for the corrected finish_task args")
	}
}

// TestChatCoordinator_ResumesUnresolvedTaskFC verifies that on
// the first user turn, the coordinator emits a task FC but no
// matching FR is produced (we simulate this by stopping the runner
// before the FR can be synthesized — in this Go variant we instead
// rely on the fact that a fresh runner.Run on a SECOND user turn
// triggers the wrapper's findUnresolvedTaskDelegations pre-LLM
// scan, which re-dispatches the still-pending FC before letting the
// coordinator's LLM run again).
//
// The minimal pre-condition the test asserts: when a second user
// turn fires and the session already contains an unresolved task FC
// from the coordinator, the task agent runs (its events appear in
// the second turn's stream) BEFORE the coordinator's LLM produces
// any new output.
func TestChatCoordinator_ResumesUnresolvedTaskFC(t *testing.T) {
	t.Parallel()
	const (
		coordName = "coord"
		taskName  = "doer"
		fcID      = "fc-resume-1"
	)

	// Task LLM: when finally invoked (on the second user turn's
	// pre-LLM scan), immediately finishes with "answered".
	taskLLM := &scriptedLLM{
		turns: []*model.LLMResponse{{
			Content: fcContent("finish-1", "finish_task",
				map[string]any{"result": "answered"}),
		}},
	}
	taskAgent := makeLLMAgent(t, taskName,
		withMode(llmagent.ModeTask),
		func(c *llmagent.Config) { c.Model = taskLLM },
	)

	// Coordinator LLM:
	//   turn 0 (user "go") → emit task FC; the scripted LLM stops
	//     here. The runner's chat wrapper would normally dispatch the
	//     FC and re-enter, but to simulate "the session has an
	//     unresolved FC from a prior turn" we have the coordinator's
	//     second-turn script emit a terminal text "first done" — this
	//     happens AFTER the wrapper synthesizes the FR on its first
	//     re-entry, so by the time the second user turn fires below,
	//     the FC is resolved already.
	//
	// To genuinely test resume-on-pending-FC we would need to inject
	// a pending FC into session BEFORE the runner starts. That
	// requires either (a) raw session.AppendEvent before runner.Run,
	// or (b) two runner.Run calls with the script crafted so the
	// first leaves a pending FC.
	//
	// (a) is the cleanest. Let's do that.
	coordLLM := &scriptedLLM{
		// First user turn's LLM call: coordinator emits final text.
		// The pending FC injected into session below is what should
		// be re-dispatched BEFORE this LLM call.
		turns: []*model.LLMResponse{
			{Content: &genai.Content{
				Role:  "model",
				Parts: []*genai.Part{genai.NewPartFromText("post-resume reply")},
			}},
		},
	}
	coord, err := llmagent.New(llmagent.Config{
		Name:      coordName,
		Model:     coordLLM,
		Mode:      llmagent.ModeChat,
		SubAgents: []agent.Agent{taskAgent},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Pre-seed the session with an unresolved task FC authored by
	// the coordinator.
	svc := session.InMemoryService()
	createResp, err := svc.Create(t.Context(), &session.CreateRequest{
		AppName: "app", UserID: "u", SessionID: "s",
	})
	if err != nil {
		t.Fatal(err)
	}
	pendingFCEvent := session.NewEvent(t.Context(), "inv-prior")
	pendingFCEvent.Author = coordName
	pendingFCEvent.LLMResponse = model.LLMResponse{
		Content: fcContent(fcID, taskName, map[string]any{"q": "leftover"}),
	}
	if err := svc.AppendEvent(t.Context(), createResp.Session, pendingFCEvent); err != nil {
		t.Fatalf("AppendEvent(pending FC): %v", err)
	}

	r, err := runner.New(runner.Config{Agent: coord, SessionService: svc, AppName: "app"})
	if err != nil {
		t.Fatal(err)
	}

	// Now drive a user turn. The wrapper's pre-LLM scan must find
	// the pending FC, dispatch it, and synthesize an FR — all
	// BEFORE the coordinator's LLM is called.
	events := []*session.Event{}
	for ev, err := range r.Run(t.Context(), "u", "s",
		&genai.Content{Parts: []*genai.Part{genai.NewPartFromText("now resume")}, Role: "user"},
		agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
		if err != nil {
			t.Fatalf("runner.Run: %v", err)
		}
		if ev != nil {
			events = append(events, ev)
		}
	}

	// The task agent's events must appear in this turn's stream
	// (it must have actually run during pre-LLM scan).
	var sawTaskFinishFC bool
	var sawTaskSuccessFR bool
	for _, ev := range events {
		if ev.Author != taskName {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p == nil {
				continue
			}
			if p.FunctionCall != nil && p.FunctionCall.Name == "finish_task" {
				sawTaskFinishFC = true
			}
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "finish_task" {
				sawTaskSuccessFR = true
			}
		}
	}
	if !sawTaskFinishFC {
		t.Error("expected the task agent's finish_task FC to appear during the resume turn")
	}
	if !sawTaskSuccessFR {
		t.Error("expected the task agent's finish_task success FR to appear during the resume turn")
	}
}

func fcContent(id, name string, args map[string]any) *genai.Content {
	return &genai.Content{
		Role: "model",
		Parts: []*genai.Part{{
			FunctionCall: &genai.FunctionCall{ID: id, Name: name, Args: args},
		}},
	}
}

// RunLLMAgentAsNode is exported, and agent.Context.WithAgentContext returns nil
// for the tool and callback wrappers rather than erroring, so routing the mode
// binding back through it nils the context out. This pins that the single_turn
// branch does not do that: it panics if the binding is routed back unguarded.
//
// It does not pin the binding itself — the agent declares single_turn, so
// deleting the bind selects the same branch. Another test in this file covers
// that.
func TestRunLLMAgentAsNode_SingleTurnAcceptsAToolContext(t *testing.T) {
	t.Parallel()

	llm := &recordingLLM{}
	a := makeLLMAgent(t, "worker", withMode(llmagent.ModeSingleTurn),
		func(c *llmagent.Config) { c.Model = llm })

	svc := session.InMemoryService()
	resp, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u"})
	if err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:        a,
		Session:      resp.Session,
		UserContent:  genai.NewContentFromText("hi", "user"),
		InvocationID: "inv-tool-ctx",
	})
	toolCtx := agent.NewToolContext(ic, "fc-1", &session.EventActions{}, nil)

	for _, err := range llmagent.RunLLMAgentAsNode(a, toolCtx, nil) {
		if err != nil {
			t.Fatalf("RunLLMAgentAsNode: %v", err)
		}
	}
	// Not panicking is most of the point, but a branch that quietly stopped
	// running the agent would satisfy that too. A tool context reports no
	// session and no run config, so an early bail on either is the plausible
	// regression, and only reaching the model rules it out.
	if llm.got == nil {
		t.Error("the model was never called; the single_turn branch did not run the agent")
	}
}

// The regression this change came closest to shipping, and the one case where
// the chat fallback is not free.
//
// An UNDECLARED agent driven from a tool or callback context worked on the merge
// base: the wrapper stamped it single_turn, and that branch builds its own
// InvocationContext, which a tool context survives. Resolving to chat instead
// sends it to runChat, which hands the tool context to agent.Run, whose
// ctx.WithContext returns nil for that wrapper — a nil dereference several
// frames down. Measured both ways: the same call completes on the merge base
// and panicked here until the chat branch started reporting it.
//
// So the mode flip is kept, deliberately and documented, and the failure it
// exposes is made legible instead of fatal. A caller that needs this agent to
// run over a tool context must declare single_turn or place it at a node.
func TestRunLLMAgentAsNode_UndeclaredOverAToolContext_ErrorsRatherThanPanics(t *testing.T) {
	t.Parallel()

	a := makeLLMAgent(t, "worker") // undeclared: resolves to chat with nothing bound

	svc := session.InMemoryService()
	resp, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u"})
	if err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:        a,
		Session:      resp.Session,
		UserContent:  genai.NewContentFromText("hi", "user"),
		InvocationID: "inv-undeclared-tool-ctx",
	})
	toolCtx := agent.NewToolContext(ic, "fc-1", &session.EventActions{}, nil)

	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("panicked instead of reporting the unusable context: %v", r)
		}
	}()

	var gotErr error
	for _, err := range llmagent.RunLLMAgentAsNode(a, toolCtx, nil) {
		if err != nil {
			gotErr = err
		}
	}
	if gotErr == nil {
		t.Fatal("expected an error for a chat run over a tool context; got nil")
	}
	if !strings.Contains(gotErr.Error(), "tool or callback context") {
		t.Errorf("err = %q, want it to name the unusable context", gotErr.Error())
	}
}

// The wrapper's two removed writes are pinned from workflow_test, which leaves
// `go test ./agent/llmagent/` — the loop someone editing this file runs — unable
// to see one of them come back. The mode write needs no pin of its own:
// restoring it fails TestCompactionE2E, TestAgentTransfer and
// TestToolCallbacksAgent right here, because each drives an undeclared agent
// whose system instruction changes once it is stamped single_turn. Restoring
// the IncludeContents write in its guarded form fails nothing in this package
// at all, hence this test.
func TestRunLLMAgentAsNode_DoesNotMutateTheAgentsIncludeContents(t *testing.T) {
	t.Parallel()

	llm := &recordingLLM{}
	a := makeLLMAgent(t, "worker", withMode(llmagent.ModeSingleTurn),
		func(c *llmagent.Config) { c.Model = llm })

	internalAgent, ok := a.(llminternal.Agent)
	if !ok {
		t.Fatal("agent is not an llminternal.Agent")
	}
	if got := llminternal.Reveal(internalAgent).IncludeContents; got != "" {
		t.Fatalf("precondition: IncludeContents = %q, want empty", got)
	}

	svc := session.InMemoryService()
	resp, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u"})
	if err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:        a,
		Session:      resp.Session,
		UserContent:  genai.NewContentFromText("hi", "user"),
		InvocationID: "inv-ic",
	})
	for _, err := range llmagent.RunLLMAgentAsNode(a, agent.NewContext(ic), "go") {
		if err != nil {
			t.Fatalf("RunLLMAgentAsNode: %v", err)
		}
	}
	if llm.got == nil {
		t.Fatal("the model was never called, so the single_turn path was not exercised")
	}

	if got := llminternal.Reveal(internalAgent).IncludeContents; got != "" {
		t.Errorf("IncludeContents after a single_turn run = %q, want empty (a run must not mutate the agent)", got)
	}
}

// The third write this PR removes that lives in this package, and the third
// pinned only from workflow_test. installTaskTools used to stamp chat onto an
// undeclared sub-agent while building a coordinator's tool list, which is what
// made a coordinator's view of a shared sub-agent depend on construction order.
// `go test ./agent/llmagent/` was green with that write restored — the whole
// suite catches it, but not from the package that owns it.
func TestLlmAgent_New_DoesNotMutateASubAgentsMode(t *testing.T) {
	t.Parallel()

	sub, err := llmagent.New(llmagent.Config{Name: "worker"})
	if err != nil {
		t.Fatalf("llmagent.New(worker): %v", err)
	}
	internalSub, ok := sub.(llminternal.Agent)
	if !ok {
		t.Fatal("sub-agent is not an llminternal.Agent")
	}
	if got := llminternal.Reveal(internalSub).Mode; got != llminternal.ModeUnset {
		t.Fatalf("precondition: declared mode = %q, want unset", got)
	}

	// A declared task sibling, so installTaskTools has something to install and
	// the loop that used to carry the write actually runs over the undeclared one.
	task, err := llmagent.New(llmagent.Config{Name: "tasker", Mode: llmagent.ModeTask})
	if err != nil {
		t.Fatalf("llmagent.New(tasker): %v", err)
	}
	coord, err := llmagent.New(llmagent.Config{
		Name:      "coordinator",
		Mode:      llmagent.ModeChat,
		SubAgents: []agent.Agent{sub, task},
	})
	if err != nil {
		t.Fatalf("llmagent.New(coordinator): %v", err)
	}
	if len(llminternal.Reveal(coord.(llminternal.Agent)).Tools) == 0 {
		t.Fatal("the coordinator installed no tools, so installTaskTools did not run")
	}

	if got := llminternal.Reveal(internalSub).Mode; got != llminternal.ModeUnset {
		t.Errorf("the undeclared sub-agent's mode after building a coordinator = %q, want unset", got)
	}
}

type recordingStaticModel struct {
	replies  []string
	requests []*model.LLMRequest
}

func (m *recordingStaticModel) Name() string { return "recording-static" }

func (m *recordingStaticModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *recordingStaticModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		cloned := *req
		cloned.Contents = append([]*genai.Content(nil), req.Contents...)
		m.requests = append(m.requests, &cloned)
		idx := len(m.requests) - 1
		reply := "default"
		if idx < len(m.replies) {
			reply = m.replies[idx]
		}
		yield(&model.LLMResponse{
			Content: genai.NewContentFromText(reply, genai.RoleModel),
		}, nil)
	}
}

func TestLlmAgent_OutputArtifact_MultiTurnDoesNotReplayBody(t *testing.T) {
	t.Parallel()

	const (
		rev1Body = "REVISION_ONE_UNIQUE_BODY_MARKER"
		rev2Body = "REVISION_TWO_UNIQUE_BODY_MARKER"
	)
	mockLLM := &recordingStaticModel{replies: []string{rev1Body, rev2Body}}
	a, err := llmagent.New(llmagent.Config{
		Name:           "designer",
		Model:          mockLLM,
		OutputArtifact: "design.md",
	})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}

	sessionSvc := session.InMemoryService()
	artifactSvc := artifact.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    sessionSvc,
		ArtifactService:   artifactSvc,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	for _, prompt := range []string{"draft v1", "draft v2"} {
		for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText(prompt, genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("r.Run(%q): %v", prompt, err)
			}
		}
	}

	if len(mockLLM.requests) != 2 {
		t.Fatalf("len(mockLLM.requests) = %d, want 2", len(mockLLM.requests))
	}
	for _, content := range mockLLM.requests[1].Contents {
		for _, part := range content.Parts {
			if part != nil && strings.Contains(part.Text, rev1Body) {
				t.Fatalf("second turn prompt replayed revision 1 body: %q", part.Text)
			}
		}
	}

	sessResp, err := sessionSvc.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("sessionSvc.Get: %v", err)
	}
	for ev := range sessResp.Session.Events().All() {
		if ev.Content == nil {
			continue
		}
		for _, part := range ev.Content.Parts {
			if part != nil && (strings.Contains(part.Text, rev1Body) || strings.Contains(part.Text, rev2Body)) {
				t.Fatalf("persisted session event retained artifact body: %q", part.Text)
			}
		}
	}

	for wantVer, wantBody := range map[int64]string{0: rev1Body, 1: rev2Body} {
		loaded, err := artifactSvc.Load(t.Context(), &artifact.LoadRequest{
			AppName: "app", UserID: "u", SessionID: "s", FileName: "design.md", Version: new(wantVer),
		})
		if err != nil {
			t.Fatalf("artifactSvc.Load(version=%d): %v", wantVer, err)
		}
		if loaded.Part.Text != wantBody {
			t.Errorf("version %d text = %q, want %q", wantVer, loaded.Part.Text, wantBody)
		}
	}
}

func TestLlmAgent_OutputArtifact_SingleTurnSchemaBodyNotPersisted(t *testing.T) {
	t.Parallel()

	writer, err := llmagent.New(llmagent.Config{
		Name: "spec_writer",
		Mode: llmagent.ModeSingleTurn,
		Model: &scriptedLLM{
			turns: []*model.LLMResponse{
				{Content: genai.NewContentFromText(`{"title":"BODY"}`, genai.RoleModel)},
			},
		},
		OutputSchema: &genai.Schema{
			Type:       genai.TypeObject,
			Properties: map[string]*genai.Schema{"title": {Type: genai.TypeString}},
		},
		OutputArtifact: "spec.json",
	})
	if err != nil {
		t.Fatalf("llmagent.New(writer): %v", err)
	}
	coord, err := llmagent.New(llmagent.Config{
		Name:      "coord",
		SubAgents: []agent.Agent{writer},
		Model: &scriptedLLM{
			turns: []*model.LLMResponse{
				{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{{
							FunctionCall: &genai.FunctionCall{
								ID:   "1",
								Name: "spec_writer",
								Args: map[string]any{"request": "go"},
							},
						}},
					},
				},
				{Content: genai.NewContentFromText("done", genai.RoleModel)},
			},
		},
	})
	if err != nil {
		t.Fatalf("llmagent.New(coord): %v", err)
	}
	sessions := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             coord,
		SessionService:    sessions,
		ArtifactService:   artifact.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r.Run: %v", err)
		}
	}
	got, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("sessions.Get: %v", err)
	}
	for ev := range got.Session.Events().All() {
		if b, err := json.Marshal(ev.Content); err == nil && strings.Contains(string(b), "BODY") {
			t.Errorf("persisted event by %s carries the artifact body: %s", ev.Author, b)
		}
	}
}

func TestLlmAgent_OutputArtifact_ModelCallbackSaveOfSameName(t *testing.T) {
	t.Parallel()

	writer, err := llmagent.New(llmagent.Config{
		Name: "writer",
		Model: &scriptedLLM{turns: []*model.LLMResponse{
			{Content: genai.NewContentFromText("final reply", genai.RoleModel)},
		}},
		BeforeModelCallbacks: []llmagent.BeforeModelCallback{
			func(cctx agent.Context, _ *model.LLMRequest) (*model.LLMResponse, error) {
				_, err := cctx.Artifacts().Save(cctx, "design.md", genai.NewPartFromText("callback draft"))
				return nil, err
			},
		},
		OutputArtifact: "design.md",
		OutputKey:      "latest_design",
	})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}
	arts := artifact.InMemoryService()
	sessions := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             writer,
		SessionService:    sessions,
		ArtifactService:   arts,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r.Run: %v", err)
		}
	}

	loaded, err := arts.Load(t.Context(), &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "design.md"})
	if err != nil {
		t.Fatalf("arts.Load: %v", err)
	}
	if got, want := loaded.Part.Text, "final reply"; got != want {
		t.Errorf("latest design.md = %q, want %q", got, want)
	}
	got, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("sessions.Get: %v", err)
	}
	state, err := got.Session.State().Get("latest_design")
	if err != nil {
		t.Fatalf("State.Get(latest_design): %v", err)
	}
	if state != "final reply" {
		t.Errorf("latest_design = %v, want %q", state, "final reply")
	}
	for ev := range got.Session.Events().All() {
		if b, err := json.Marshal(ev.Content); err == nil && strings.Contains(string(b), "final reply") {
			t.Errorf("persisted event by %s carries the reply body: %s", ev.Author, b)
		}
	}
}

func TestLlmAgent_OutputArtifact_TransferBackReentry(t *testing.T) {
	t.Parallel()

	for _, withSchema := range []bool{false, true} {
		final := "# Final Design"
		if withSchema {
			final = `{"title":"BODY"}`
		}
		helper, err := llmagent.New(llmagent.Config{
			Name: "helper",
			Model: &scriptedLLM{
				turns: []*model.LLMResponse{
					{
						Content: &genai.Content{
							Role: genai.RoleModel,
							Parts: []*genai.Part{{
								FunctionCall: &genai.FunctionCall{
									ID:   "h1",
									Name: "transfer_to_agent",
									Args: map[string]any{"agent_name": "writer"},
								},
							}},
						},
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("llmagent.New(helper): %v", err)
		}
		cfg := llmagent.Config{
			Name:      "writer",
			SubAgents: []agent.Agent{helper},
			Model: &scriptedLLM{
				turns: []*model.LLMResponse{
					{
						Content: &genai.Content{
							Role: genai.RoleModel,
							Parts: []*genai.Part{{
								FunctionCall: &genai.FunctionCall{
									ID:   "w1",
									Name: "transfer_to_agent",
									Args: map[string]any{"agent_name": "helper"},
								},
							}},
						},
					},
					{Content: genai.NewContentFromText(final, genai.RoleModel)},
				},
			},
			OutputArtifact: "design.md",
			OutputKey:      "latest_design",
		}
		if withSchema {
			cfg.OutputSchema = &genai.Schema{
				Type:       genai.TypeObject,
				Properties: map[string]*genai.Schema{"title": {Type: genai.TypeString}},
				Required:   []string{"title"},
			}
		}
		writer, err := llmagent.New(cfg)
		if err != nil {
			t.Fatalf("llmagent.New(writer): %v", err)
		}
		arts := artifact.InMemoryService()
		sessions := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             writer,
			SessionService:    sessions,
			ArtifactService:   arts,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}
		for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("schema=%v: r.Run failed: %v", withSchema, err)
			}
		}
		vers, err := arts.Versions(t.Context(), &artifact.VersionsRequest{
			AppName: "app", UserID: "u", SessionID: "s", FileName: "design.md",
		})
		if err != nil {
			t.Fatalf("schema=%v: arts.Versions: %v", withSchema, err)
		}
		if len(vers.Versions) != 1 {
			t.Fatalf("schema=%v: got %d revisions, want 1", withSchema, len(vers.Versions))
		}
		loaded, err := arts.Load(t.Context(), &artifact.LoadRequest{
			AppName: "app", UserID: "u", SessionID: "s", FileName: "design.md", Version: new(int64(0)),
		})
		if err != nil {
			t.Fatalf("schema=%v: arts.Load: %v", withSchema, err)
		}
		if loaded.Part.Text != final {
			t.Errorf("schema=%v: version 0 text = %q, want %q", withSchema, loaded.Part.Text, final)
		}
		gotSess, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
		if err != nil {
			t.Fatalf("schema=%v: sessions.Get: %v", withSchema, err)
		}
		gotState, err := gotSess.Session.State().Get("latest_design")
		if err != nil {
			t.Fatalf("schema=%v: State.Get(latest_design): %v", withSchema, err)
		}
		wantState := any(final)
		if withSchema {
			wantState = map[string]any{"title": "BODY"}
		}
		if diff := cmp.Diff(wantState, gotState); diff != "" {
			t.Errorf("schema=%v: latest_design state mismatch (-want +got):\n%s", withSchema, diff)
		}
	}
}

type liveTestModel struct {
	client *genai.Client
}

func (m *liveTestModel) Name() string { return "live-test-model" }

func (m *liveTestModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *liveTestModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(func(*model.LLMResponse, error) bool) {}
}

func (m *liveTestModel) Client() *genai.Client { return m.client }

func TestRunLiveWithOutputSchemaKeepsRawOutputKey(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	const reply = "A plain-text live reply."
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
		for _, text := range []string{reply, " "} {
			if err := conn.WriteJSON(&genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{
				ModelTurn:    genai.NewContentFromText(text, genai.RoleModel),
				TurnComplete: true,
			}}); err != nil {
				return
			}
		}
		// Keep the fake backend connected until the runner consumes the turn.
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	}))
	t.Cleanup(ts.Close)

	client, err := genai.NewClient(ctx, &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("genai.NewClient: %v", err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name:         "writer",
		Model:        &liveTestModel{client: client},
		OutputSchema: &genai.Schema{Type: genai.TypeObject},
		OutputKey:    "out",
	})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    svc,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	live, events, err := r.RunLive(ctx, "u", "s", agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive: %v", err)
	}
	defer func() { _ = live.Close() }()
	completedTurns := 0
	for ev, err := range events {
		if err != nil {
			t.Fatalf("live event: %v", err)
		}
		if ev != nil && ev.TurnComplete {
			completedTurns++
			if completedTurns == 2 {
				break
			}
		}
	}
	if completedTurns != 2 {
		t.Fatalf("RunLive completed %d turns, want 2", completedTurns)
	}
	if got, ok := outputState(t, svc, "s", "out"); !ok || got != reply {
		t.Errorf("state[out] has type %T, present = %v; want the original live reply", got, ok)
	}
}

func TestLlmAgent_OutputArtifact_RunLiveRejected(t *testing.T) {
	t.Parallel()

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
		_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`))
		_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"serverContent":{"modelTurn":{"parts":[{"text":"LIVE_BODY"}],"role":"model"},"turnComplete":true}}`))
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

	writer, err := llmagent.New(llmagent.Config{
		Name:           "writer",
		Model:          &liveTestModel{client: client},
		OutputArtifact: "reply.md",
	})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}
	sessions := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             writer,
		SessionService:    sessions,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	liveSess, events, err := r.RunLive(t.Context(), "u", "s", agent.LiveRunConfig{})
	if err == nil {
		defer func() { _ = liveSess.Close() }()
		for ev, iterErr := range events {
			if iterErr != nil {
				err = iterErr
				break
			}
			if ev != nil && ev.TurnComplete {
				break
			}
		}
	}
	if err == nil {
		t.Fatal("r.RunLive succeeded with OutputArtifact set and no ArtifactService, want error")
	}
	if !strings.Contains(err.Error(), "OutputArtifact") {
		t.Errorf("r.RunLive error = %v, want mention of OutputArtifact", err)
	}
	got, getErr := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if getErr != nil {
		t.Fatalf("sessions.Get: %v", getErr)
	}
	for ev := range got.Session.Events().All() {
		if b, mErr := json.Marshal(ev.Content); mErr == nil && strings.Contains(string(b), "LIVE_BODY") {
			t.Errorf("persisted live event by %s carries the artifact body: %s", ev.Author, b)
		}
	}
}

func TestLlmAgent_OutputArtifact_SequentialSingleTurnSchemaBodyNotPersisted(t *testing.T) {
	t.Parallel()

	w, err := llmagent.New(llmagent.Config{
		Name: "writer",
		Mode: llmagent.ModeSingleTurn,
		Model: &scriptedLLM{
			turns: []*model.LLMResponse{
				{Content: genai.NewContentFromText(`{"title":"BODY"}`, genai.RoleModel)},
			},
		},
		OutputSchema: &genai.Schema{
			Type:       genai.TypeObject,
			Properties: map[string]*genai.Schema{"title": {Type: genai.TypeString}},
		},
		OutputArtifact: "spec.json",
	})
	if err != nil {
		t.Fatalf("llmagent.New(writer): %v", err)
	}
	seq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{Name: "seq", SubAgents: []agent.Agent{w}},
	})
	if err != nil {
		t.Fatalf("sequentialagent.New: %v", err)
	}
	sessions := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             seq,
		SessionService:    sessions,
		ArtifactService:   artifact.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r.Run: %v", err)
		}
	}
	got, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("sessions.Get: %v", err)
	}
	for ev := range got.Session.Events().All() {
		c, _ := json.Marshal(ev.Content)
		o, _ := json.Marshal(ev.Output)
		if strings.Contains(string(c), "BODY") || strings.Contains(string(o), "BODY") {
			t.Errorf("persisted event by %s carries BODY: content=%s output=%s", ev.Author, c, o)
		}
	}
}

type namedToolset struct{ name string }

func (s namedToolset) Name() string { return s.name }

func (s namedToolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) { return nil, nil }

type namedVariantLLM struct {
	*scriptedLLM
	name                string
	caps                model.Capabilities
	sawSetModelResponse bool
}

func (m *namedVariantLLM) Name() string { return m.name }

func (m *namedVariantLLM) Capabilities() model.Capabilities { return m.caps }

func (m *namedVariantLLM) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	if _, ok := req.Tools["set_model_response"]; ok {
		m.sawSetModelResponse = true
	}
	return m.scriptedLLM.GenerateContent(ctx, req, stream)
}

func TestLlmAgent_OutputArtifact_SetModelResponseWorkaroundRejected(t *testing.T) {
	t.Parallel()

	type noopArgs struct{}
	noopTool, err := functiontool.New(functiontool.Config{
		Name:        "noop",
		Description: "no-op tool",
	}, func(_ agent.Context, _ noopArgs) (map[string]any, error) {
		return map[string]any{"ok": true}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}
	schema := &genai.Schema{
		Type:       genai.TypeObject,
		Properties: map[string]*genai.Schema{"title": {Type: genai.TypeString}},
		Required:   []string{"title"},
	}

	_, err = llmagent.New(llmagent.Config{
		Name: "writer",
		Model: &namedVariantLLM{
			scriptedLLM: &scriptedLLM{},
			name:        "gemini-1.5-flash",
		},
		Tools:          []tool.Tool{noopTool},
		OutputSchema:   schema,
		OutputArtifact: "design.md",
	})
	if err == nil {
		t.Fatal("llmagent.New succeeded when set_model_response workaround would be injected with OutputArtifact, want error")
	}
	wantErr := `agent "writer" cannot combine OutputArtifact "design.md" with OutputSchema: model "gemini-1.5-flash" cannot use OutputSchema together with tools [noop] without the set_model_response tool, which OutputArtifact does not support; remove OutputSchema or OutputArtifact, or use a model that supports OutputSchema with tools, such as Gemini 2.0 or later on Vertex AI`
	if got := err.Error(); got != wantErr {
		t.Errorf("llmagent.New error = %q, want %q", got, wantErr)
	}

	helper, err := llmagent.New(llmagent.Config{
		Name:  "helper",
		Mode:  llmagent.ModeSingleTurn,
		Model: &scriptedLLM{},
	})
	if err != nil {
		t.Fatalf("llmagent.New(helper): %v", err)
	}
	_, err = llmagent.New(llmagent.Config{
		Name: "coordinator",
		Model: &namedVariantLLM{
			scriptedLLM: &scriptedLLM{},
			name:        "gemini-1.5-flash",
		},
		SubAgents:      []agent.Agent{helper},
		Toolsets:       []tool.Toolset{namedToolset{name: "search"}},
		OutputSchema:   schema,
		OutputArtifact: "design.md",
	})
	wantErr = `agent "coordinator" cannot combine OutputArtifact "design.md" with OutputSchema: model "gemini-1.5-flash" cannot use OutputSchema together with tools [helper (single-turn sub-agent)] and toolsets [search] without the set_model_response tool, which OutputArtifact does not support; remove OutputSchema or OutputArtifact, or use a model that supports OutputSchema with tools, such as Gemini 2.0 or later on Vertex AI`
	if got := fmt.Sprint(err); got != wantErr {
		t.Errorf("llmagent.New(coordinator) error = %q, want %q", got, wantErr)
	}

	// A model that supports OutputSchema + tools natively (Vertex AI Gemini 2.0+) must still succeed.
	nativeWriter, err := llmagent.New(llmagent.Config{
		Name: "native_writer",
		Model: &namedVariantLLM{
			scriptedLLM: &scriptedLLM{
				turns: []*model.LLMResponse{
					{Content: genai.NewContentFromText(`{"title":"NATIVE_BODY"}`, genai.RoleModel)},
				},
			},
			name: "gemini-2.5-flash",
			caps: model.Capabilities{AcceptsOutputSchemaAndTools: true},
		},
		Tools:          []tool.Tool{noopTool},
		OutputSchema:   schema,
		OutputArtifact: "design.md",
	})
	if err != nil {
		t.Fatalf("llmagent.New(native_writer) failed: %v", err)
	}
	sessions := session.InMemoryService()
	arts := artifact.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             nativeWriter,
		SessionService:    sessions,
		ArtifactService:   arts,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r.Run: %v", err)
		}
	}
	got, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("sessions.Get: %v", err)
	}
	for ev := range got.Session.Events().All() {
		if b, err := json.Marshal(ev.Content); err == nil && strings.Contains(string(b), "NATIVE_BODY") {
			t.Errorf("persisted event by %s carries NATIVE_BODY: %s", ev.Author, b)
		}
	}
}

func runSequentialWithOptionalLive(t *testing.T, doLive bool, turn *model.LLMResponse) (*namedVariantLLM, int, error) {
	t.Helper()

	m := &namedVariantLLM{
		scriptedLLM: &scriptedLLM{turns: []*model.LLMResponse{turn}},
		name:        "gemini-2.5-flash",
	}
	writer, err := llmagent.New(llmagent.Config{
		Name:  "writer",
		Model: m,
		OutputSchema: &genai.Schema{
			Type:       genai.TypeObject,
			Properties: map[string]*genai.Schema{"title": {Type: genai.TypeString}},
			Required:   []string{"title"},
		},
		OutputArtifact: "design.md",
	})
	if err != nil {
		t.Fatalf("llmagent.New(writer): %v", err)
	}
	seq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{Name: "seq", SubAgents: []agent.Agent{writer}},
	})
	if err != nil {
		t.Fatalf("sequentialagent.New: %v", err)
	}
	sessions := session.InMemoryService()
	arts := artifact.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             seq,
		SessionService:    sessions,
		ArtifactService:   arts,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	if doLive {
		ls, evs, liveErr := r.RunLive(t.Context(), "u", "live", agent.LiveRunConfig{})
		if liveErr == nil {
			for _, iterErr := range evs {
				if iterErr != nil {
					liveErr = iterErr
					break
				}
			}
			if ls != nil {
				_ = ls.Close()
			}
		}
		if liveErr == nil {
			t.Fatal("r.RunLive succeeded on sequential parent with OutputArtifact child, want error")
		}
	}
	var runErr error
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			runErr = err
			break
		}
	}
	got, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("sessions.Get: %v", err)
	}
	persistedWithBody := 0
	for ev := range got.Session.Events().All() {
		if b, err := json.Marshal(ev.Content); err == nil && strings.Contains(string(b), "BODY") {
			persistedWithBody++
		}
	}
	if runErr == nil {
		loaded, err := arts.Load(t.Context(), &artifact.LoadRequest{
			AppName: "app", UserID: "u", SessionID: "s", FileName: "design.md", Version: new(int64(0)),
		})
		if err != nil {
			t.Fatalf("arts.Load(design.md): %v", err)
		}
		if got, want := loaded.Part.Text, `{"title":"BODY_TXT"}`; got != want {
			t.Errorf("saved design.md = %q, want %q", got, want)
		}
	}
	return m, persistedWithBody, runErr
}

func TestLlmAgent_OutputArtifact_SequentialRunLiveThenRunNoSetModelResponse(t *testing.T) {
	t.Parallel()

	t.Run("control_no_live", func(t *testing.T) {
		t.Parallel()
		m, n, runErr := runSequentialWithOptionalLive(t, false, &model.LLMResponse{
			Content: genai.NewContentFromText(`{"title":"BODY_TXT"}`, genai.RoleModel),
		})
		if m.sawSetModelResponse || n != 0 || runErr != nil {
			t.Errorf("control: sawSetModelResponse=%v persistedWithBody=%d err=%v; want false, 0, nil", m.sawSetModelResponse, n, runErr)
		}
	})

	t.Run("after_failed_live", func(t *testing.T) {
		t.Parallel()
		m, n, runErr := runSequentialWithOptionalLive(t, true, &model.LLMResponse{
			Content: genai.NewContentFromText(`{"title":"BODY_TXT"}`, genai.RoleModel),
		})
		if m.sawSetModelResponse || n != 0 || runErr != nil {
			t.Errorf("after_failed_live: sawSetModelResponse=%v persistedWithBody=%d err=%v; want false, 0, nil", m.sawSetModelResponse, n, runErr)
		}
	})
}

// A task agent whose OutputSchema is a nullable non-object type must not
// finish with a null result: a nil Output reads as "the task did not finish",
// so the coordinator would never get a function response. finish_task rejects
// the null and the model retries with a value, which closes the delegation.
func TestTaskAgent_NullableResultClosesDelegation(t *testing.T) {
	fcTurn := func(id, name string, args map[string]any) *model.LLMResponse {
		return &model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
			FunctionCall: &genai.FunctionCall{ID: id, Name: name, Args: args},
		}}}}
	}
	taskLLM := &scriptedLLM{turns: []*model.LLMResponse{
		fcTurn("finish-1", "finish_task", map[string]any{"result": nil}),
		fcTurn("finish-2", "finish_task", map[string]any{"result": "retry-value"}),
	}}
	task, err := llmagent.New(llmagent.Config{
		Name: "doer", Description: "d", Model: taskLLM, Mode: llmagent.ModeTask,
		OutputSchema: &genai.Schema{Type: genai.TypeString, Nullable: new(true)},
	})
	if err != nil {
		t.Fatal(err)
	}
	coordLLM := &scriptedLLM{turns: []*model.LLMResponse{
		fcTurn("fc-1", "doer", map[string]any{"request": "x"}),
	}}
	coord, err := llmagent.New(llmagent.Config{Name: "coord", Model: coordLLM, Mode: llmagent.ModeChat, SubAgents: []agent.Agent{task}})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{Agent: coord, SessionService: session.InMemoryService(), AppName: "app", AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}

	var delegationFR *genai.FunctionResponse
	for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("run: %v", err)
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "doer" {
				delegationFR = p.FunctionResponse
			}
		}
	}

	if delegationFR == nil {
		t.Fatal("no function response closed the delegation to doer")
	}
	if diff := cmp.Diff(map[string]any{"output": "retry-value"}, delegationFR.Response); diff != "" {
		t.Errorf("delegation response mismatch (-want +got):\n%s", diff)
	}
	if taskLLM.callIdx != 2 {
		t.Errorf("task model called %d times, want 2: the null result should be rejected and retried", taskLLM.callIdx)
	}
}

// fixedToolset serves tools the agent's own tool list does not hold.
type fixedToolset []tool.Tool

func (fixedToolset) Name() string { return "fixed" }

func (s fixedToolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) { return s, nil }

// mixedTurnRunner returns a runner for a chat coordinator with the task agent
// "doer", which finishes on its first turn. Unless cfg has a model, the
// coordinator's makes the given calls in one turn and then replies with text.
func mixedTurnRunner(t *testing.T, cfg llmagent.Config, calls ...*genai.FunctionCall) (*runner.Runner, *testutil.MockModel) {
	t.Helper()
	parts := make([]*genai.Part, len(calls))
	for i, fc := range calls {
		parts[i] = &genai.Part{FunctionCall: fc}
	}
	coordLLM := &testutil.MockModel{Responses: []*genai.Content{
		{Role: genai.RoleModel, Parts: parts},
		genai.NewContentFromText("all done", genai.RoleModel),
	}}
	doer := makeLLMAgent(t, "doer", withMode(llmagent.ModeTask), func(c *llmagent.Config) {
		finish := &model.LLMResponse{Content: fcContent("finish-1", "finish_task", map[string]any{"result": "done"})}
		c.Model = &scriptedLLM{turns: []*model.LLMResponse{finish, finish}}
	})
	cfg.Name, cfg.SubAgents = "coord", append(cfg.SubAgents, doer)
	if cfg.Model == nil {
		cfg.Model = coordLLM
	}
	coord, err := llmagent.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{Agent: coord, SessionService: session.InMemoryService(), AppName: "app", AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}
	return r, coordLLM
}

// coordinatorTurn runs one user turn. It returns the ids of the coordinator's
// calls that got a response, in order, the calls it makes to the client, and
// whether the last response is final, which tells clients that the turn is over.
func coordinatorTurn(t *testing.T, r *runner.Runner, msg *genai.Content) (answered []string, asked []*genai.FunctionCall, final bool) {
	t.Helper()
	for ev, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if ev.Content == nil || ev.Author == "doer" {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil {
				answered = append(answered, p.FunctionResponse.ID)
				final = ev.IsFinalResponse()
			}
			if p.FunctionCall != nil && strings.HasPrefix(p.FunctionCall.Name, "adk_") {
				asked = append(asked, p.FunctionCall)
			}
		}
	}
	return answered, asked, final
}

// A model can call ordinary tools in the same turn as it delegates to a task
// agent. Every call must be answered once, and the model must not be called
// again while the turn waits for the user.
func TestChatCoordinator_ToolCallsNextToATaskDelegation(t *testing.T) {
	t.Parallel()
	saveCall := &genai.FunctionCall{ID: "fc-save", Name: "save", Args: map[string]any{}}
	doerCall := &genai.FunctionCall{ID: "fc-doer", Name: "doer", Args: map[string]any{"request": "x"}}
	saved := map[string]any{"saved": true}

	for _, tc := range []struct {
		name string
		tool functiontool.Config
		// run is what the tool "save" does.
		run       func(agent.Context) map[string]any
		inToolset bool
		callback  llmagent.BeforeToolCallback
		calls     []*genai.FunctionCall
		// wantAnswered are the calls answered in this turn, in order.
		wantAnswered []string
		wantAsked    string
		// wantModelCalls is 1 when the turn ends without another model call.
		wantModelCalls int
	}{
		{
			name:           "tool first",
			calls:          []*genai.FunctionCall{saveCall, doerCall},
			wantAnswered:   []string{"fc-save", "fc-doer"},
			wantModelCalls: 2,
		},
		{
			name:           "delegation first",
			calls:          []*genai.FunctionCall{doerCall, saveCall},
			wantAnswered:   []string{"fc-save", "fc-doer"},
			wantModelCalls: 2,
		},
		{
			name:           "tool of a toolset",
			inToolset:      true,
			calls:          []*genai.FunctionCall{saveCall, doerCall},
			wantAnswered:   []string{"fc-save", "fc-doer"},
			wantModelCalls: 2,
		},
		{
			name:           "unknown tool",
			calls:          []*genai.FunctionCall{{ID: "fc-unknown", Name: "unknown", Args: map[string]any{}}, doerCall},
			wantAnswered:   []string{"fc-unknown", "fc-doer"},
			wantModelCalls: 2,
		},
		{
			name:           "long-running tool without a result",
			tool:           functiontool.Config{IsLongRunning: true},
			run:            func(agent.Context) map[string]any { return nil },
			calls:          []*genai.FunctionCall{saveCall, doerCall},
			wantAnswered:   []string{"fc-doer"},
			wantModelCalls: 1,
		},
		{
			name:           "tool that needs a confirmation",
			tool:           functiontool.Config{RequireConfirmation: true},
			calls:          []*genai.FunctionCall{saveCall, doerCall},
			wantAnswered:   []string{"fc-save", "fc-doer"},
			wantAsked:      "adk_request_confirmation",
			wantModelCalls: 1,
		},
		{
			name: "tool that needs a credential",
			run: func(ctx agent.Context) map[string]any {
				ctx.Actions().RequestedAuthConfigs = map[string]toolauth.Config{ctx.FunctionCallID(): {
					AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"},
				}}
				return map[string]any{"pending": true}
			},
			calls:          []*genai.FunctionCall{saveCall, doerCall},
			wantAnswered:   []string{"fc-save", "fc-doer"},
			wantAsked:      "adk_request_credential",
			wantModelCalls: 1,
		},
		{
			// The tool's result is not for the model, but the task's is.
			name: "tool that skips summarization",
			run: func(ctx agent.Context) map[string]any {
				ctx.Actions().SkipSummarization = true
				return saved
			},
			calls:          []*genai.FunctionCall{saveCall, doerCall},
			wantAnswered:   []string{"fc-save", "fc-doer"},
			wantModelCalls: 2,
		},
		{
			name: "callback answers the delegation",
			callback: func(_ agent.Context, tl tool.Tool, _ map[string]any) (map[string]any, error) {
				if tl.Name() == "doer" {
					return map[string]any{"error": "not allowed"}, nil
				}
				return nil, nil
			},
			calls:          []*genai.FunctionCall{saveCall, doerCall},
			wantAnswered:   []string{"fc-save", "fc-doer"},
			wantModelCalls: 2,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			tc.tool.Name, tc.tool.Description = "save", "saves"
			save, err := functiontool.New(tc.tool, func(ctx agent.Context, _ struct{}) (map[string]any, error) {
				if tc.run != nil {
					return tc.run(ctx), nil
				}
				return saved, nil
			})
			if err != nil {
				t.Fatal(err)
			}
			cfg := llmagent.Config{Tools: []tool.Tool{save}}
			if tc.inToolset {
				cfg = llmagent.Config{Toolsets: []tool.Toolset{fixedToolset{save}}}
			}
			if tc.callback != nil {
				cfg.BeforeToolCallbacks = []llmagent.BeforeToolCallback{tc.callback}
			}
			r, coordLLM := mixedTurnRunner(t, cfg, tc.calls...)

			answered, asked, final := coordinatorTurn(t, r, genai.NewContentFromText("go", genai.RoleUser))

			if diff := cmp.Diff(tc.wantAnswered, answered); diff != "" {
				t.Errorf("answered calls mismatch (-want +got):\n%s", diff)
			}
			var gotAsked string
			if len(asked) > 0 {
				gotAsked = asked[0].Name
			}
			if len(asked) > 1 || gotAsked != tc.wantAsked {
				t.Errorf("got %d calls to the client, the first is %q; want only %q", len(asked), gotAsked, tc.wantAsked)
			}
			if want := tc.wantModelCalls == 1; final != want {
				t.Errorf("last response is final = %v, want %v", final, want)
			}
			if got := len(coordLLM.Requests); got != tc.wantModelCalls {
				t.Errorf("coordinator model called %d times, want %d", got, tc.wantModelCalls)
			}
		})
	}
}

// The confirmation asked for in a turn that also delegates is answered in the
// next user turn. The tool runs then, and the model gets both results.
func TestChatCoordinator_ConfirmsAToolCalledNextToATaskDelegation(t *testing.T) {
	t.Parallel()
	var runs int
	save, err := functiontool.New(functiontool.Config{Name: "save", Description: "saves", RequireConfirmation: true},
		func(agent.Context, struct{}) (map[string]any, error) {
			runs++
			return map[string]any{"saved": true}, nil
		})
	if err != nil {
		t.Fatal(err)
	}
	r, coordLLM := mixedTurnRunner(t, llmagent.Config{Tools: []tool.Tool{save}},
		&genai.FunctionCall{ID: "fc-save", Name: "save", Args: map[string]any{}},
		&genai.FunctionCall{ID: "fc-doer", Name: "doer", Args: map[string]any{"request": "x"}},
	)

	_, asked, _ := coordinatorTurn(t, r, genai.NewContentFromText("go", genai.RoleUser))
	if len(asked) != 1 {
		t.Fatalf("got %d calls to the client, want 1 confirmation request", len(asked))
	}
	if runs != 0 {
		t.Fatalf("the tool ran %d times before the user confirmed", runs)
	}
	coordinatorTurn(t, r, &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{
		FunctionResponse: &genai.FunctionResponse{ID: asked[0].ID, Name: asked[0].Name, Response: map[string]any{"confirmed": true}},
	}}})

	if runs != 1 {
		t.Errorf("the tool ran %d times after the user confirmed, want 1", runs)
	}
	if got := len(coordLLM.Requests); got != 2 {
		t.Fatalf("coordinator model called %d times, want 2", got)
	}
	got := map[string]map[string]any{}
	for _, c := range coordLLM.Requests[1].Contents {
		for _, p := range c.Parts {
			if p.FunctionResponse != nil {
				got[p.FunctionResponse.ID] = p.FunctionResponse.Response
			}
		}
	}
	want := map[string]map[string]any{"fc-save": {"saved": true}, "fc-doer": {"result": "done"}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("responses in the second model request mismatch (-want +got):\n%s", diff)
	}
}

// A transfer in the same turn as a delegation still happens, and the task does
// not cut off the agent that takes over.
func TestChatCoordinator_TransfersNextToATaskDelegation(t *testing.T) {
	t.Parallel()
	transferCall := &genai.FunctionCall{ID: "fc-transfer", Name: "transfer_to_agent", Args: map[string]any{"agent_name": "peer"}}
	doerCall := &genai.FunctionCall{ID: "fc-doer", Name: "doer", Args: map[string]any{"request": "x"}}
	guardCall := &genai.FunctionCall{ID: "fc-guard", Name: "guard", Args: map[string]any{}}
	lookCall := fcContent("fc-look", "look", map[string]any{})
	noop := func(agent.Context, struct{}) (map[string]any, error) { return map[string]any{"ok": true}, nil }

	for _, tc := range []struct {
		name  string
		calls []*genai.FunctionCall
		// peerCall is what the peer calls first.
		peerCall *genai.Content
		want     []string
	}{
		{
			name:     "transfer",
			calls:    []*genai.FunctionCall{transferCall, doerCall},
			peerCall: lookCall,
			want:     []string{"response fc-transfer", "response fc-doer", "response fc-look", "peer: peer here"},
		},
		{
			name:     "transfer and a tool that needs a confirmation",
			calls:    []*genai.FunctionCall{guardCall, transferCall, doerCall},
			peerCall: lookCall,
			want:     []string{"response fc-guard", "response fc-transfer", "response fc-look", "peer: peer here", "response fc-doer"},
		},
		{
			name:     "transfer there and back",
			calls:    []*genai.FunctionCall{guardCall, transferCall, doerCall},
			peerCall: fcContent("fc-back", "transfer_to_agent", map[string]any{"agent_name": "coord"}),
			want:     []string{"response fc-guard", "response fc-transfer", "response fc-back", "response fc-doer", "coord: all done"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			guard, err := functiontool.New(functiontool.Config{Name: "guard", RequireConfirmation: true}, noop)
			if err != nil {
				t.Fatal(err)
			}
			look, err := functiontool.New(functiontool.Config{Name: "look"}, noop)
			if err != nil {
				t.Fatal(err)
			}
			peer := makeLLMAgent(t, "peer", func(c *llmagent.Config) {
				c.Tools = []tool.Tool{look}
				c.Model = &scriptedLLM{doneText: "peer here", turns: []*model.LLMResponse{{Content: tc.peerCall}}}
			})
			r, _ := mixedTurnRunner(t, llmagent.Config{Tools: []tool.Tool{guard}, SubAgents: []agent.Agent{peer}}, tc.calls...)

			var got []string
			for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("Run() error = %v", err)
				}
				if ev.Content == nil || ev.Author == "doer" {
					continue
				}
				for _, p := range ev.Content.Parts {
					if p.FunctionResponse != nil {
						got = append(got, "response "+p.FunctionResponse.ID)
					}
					if p.Text != "" {
						got = append(got, ev.Author+": "+p.Text)
					}
				}
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("responses and texts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// severalResponsesLLM gives all its responses in the first call, then text.
type severalResponsesLLM struct {
	scriptedLLM
	first []*genai.Content
}

func (m *severalResponsesLLM) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	if m.callIdx > 0 {
		return m.scriptedLLM.GenerateContent(ctx, req, stream)
	}
	m.callIdx++
	return func(yield func(*model.LLMResponse, error) bool) {
		for _, c := range m.first {
			if !yield(&model.LLMResponse{Content: c}, nil) {
				return
			}
		}
	}
}

// A model may give several complete responses in one call. A delegation of an
// earlier one, held back for a tool without a result, must not get lost.
func TestChatCoordinator_DelegationsInSeveralResponses(t *testing.T) {
	t.Parallel()
	waitCall := &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-wait", Name: "wait", Args: map[string]any{}}}
	saveCall := &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-save", Name: "save", Args: map[string]any{}}}
	doer := func(id string) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: "doer", Args: map[string]any{"request": "x"}}}
	}
	for _, tc := range []struct {
		name   string
		second []*genai.Part
		want   []string
	}{
		{name: "then with another tool", second: []*genai.Part{saveCall, doer("fc-2")}, want: []string{"fc-save", "fc-1", "fc-2"}},
		{name: "then alone", second: []*genai.Part{doer("fc-2")}, want: []string{"fc-2", "fc-1"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			wait, err := functiontool.New(functiontool.Config{Name: "wait", IsLongRunning: true},
				func(agent.Context, struct{}) (map[string]any, error) { return nil, nil })
			if err != nil {
				t.Fatal(err)
			}
			save, err := functiontool.New(functiontool.Config{Name: "save"},
				func(agent.Context, struct{}) (map[string]any, error) { return map[string]any{"saved": true}, nil })
			if err != nil {
				t.Fatal(err)
			}
			llm := &severalResponsesLLM{first: []*genai.Content{
				{Role: genai.RoleModel, Parts: []*genai.Part{waitCall, doer("fc-1")}},
				{Role: genai.RoleModel, Parts: tc.second},
			}}
			r, _ := mixedTurnRunner(t, llmagent.Config{Model: llm, Tools: []tool.Tool{wait, save}})

			answered, _, final := coordinatorTurn(t, r, genai.NewContentFromText("go", genai.RoleUser))

			if diff := cmp.Diff(tc.want, answered); diff != "" {
				t.Errorf("answered calls mismatch (-want +got):\n%s", diff)
			}
			if final {
				t.Error("last response is final, but the model is called again")
			}
			if llm.callIdx != 2 {
				t.Errorf("coordinator model called %d times, want 2", llm.callIdx)
			}
		})
	}
}

// When a coordinator that another agent transferred to waits for the user, the
// other agent's model must not be called either.
func TestChatCoordinator_NestedTurnWaitsForTheUser(t *testing.T) {
	t.Parallel()
	for _, cfg := range []functiontool.Config{
		{Name: "needs_confirmation", RequireConfirmation: true},
		{Name: "long_running", IsLongRunning: true},
	} {
		t.Run(cfg.Name, func(t *testing.T) {
			t.Parallel()
			tl, err := functiontool.New(cfg, func(agent.Context, struct{}) (map[string]any, error) { return nil, nil })
			if err != nil {
				t.Fatal(err)
			}
			doer := makeLLMAgent(t, "doer", withMode(llmagent.ModeTask), func(c *llmagent.Config) {
				c.Model = &scriptedLLM{turns: []*model.LLMResponse{
					{Content: fcContent("finish-1", "finish_task", map[string]any{"result": "done"})},
				}}
			})
			coord := makeLLMAgent(t, "coord", func(c *llmagent.Config) {
				c.Tools, c.SubAgents = []tool.Tool{tl}, []agent.Agent{doer}
				c.Model = &scriptedLLM{turns: []*model.LLMResponse{{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
					{FunctionCall: &genai.FunctionCall{ID: "fc-tool", Name: cfg.Name, Args: map[string]any{}}},
					{FunctionCall: &genai.FunctionCall{ID: "fc-doer", Name: "doer", Args: map[string]any{"request": "x"}}},
				}}}}}
			})
			rootLLM := &scriptedLLM{turns: []*model.LLMResponse{
				{Content: fcContent("fc-transfer", "transfer_to_agent", map[string]any{"agent_name": "coord"})},
			}}
			root := makeLLMAgent(t, "root", func(c *llmagent.Config) { c.Model, c.SubAgents = rootLLM, []agent.Agent{coord} })

			runChatCoordinatorOneTurn(t, root, "go")

			if rootLLM.callIdx != 1 {
				t.Errorf("root model called %d times, want 1", rootLLM.callIdx)
			}
		})
	}
}

func call(id, name string, args map[string]any) *genai.FunctionCall {
	return &genai.FunctionCall{ID: id, Name: name, Args: args}
}

// callsContent is a model turn that makes several calls.
func callsContent(calls ...*genai.FunctionCall) *genai.Content {
	c := &genai.Content{Role: genai.RoleModel}
	for _, fc := range calls {
		c.Parts = append(c.Parts, &genai.Part{FunctionCall: fc})
	}
	return c
}

// transcript runs one user turn and describes it, one line per event part. It
// also returns the last call made to the client.
func transcript(t *testing.T, r *runner.Runner, msg *genai.Content) (lines []string, asked *genai.FunctionCall) {
	t.Helper()
	for ev, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			switch {
			case p.FunctionCall != nil:
				lines = append(lines, ev.Author+" calls "+p.FunctionCall.Name)
				if strings.HasPrefix(p.FunctionCall.Name, "adk_") {
					asked = p.FunctionCall
				}
			case p.FunctionResponse != nil:
				lines = append(lines, fmt.Sprintf("%s returns %v", p.FunctionResponse.Name, p.FunctionResponse.Response))
			default:
				lines = append(lines, ev.Author+" says "+p.Text)
			}
		}
	}
	return lines, asked
}

// A delegated agent can delegate to an agent of its own. That agent runs, and its
// result goes to the agent that delegated to it, however many turns it takes and
// whatever else the model calls next to the delegation.
func TestTaskAgent_NestedTask(t *testing.T) {
	t.Parallel()
	request := map[string]any{"request": "x"}
	lookUp := call("fc-worker", "worker", request)
	finish := func(id, result string) *genai.FunctionCall {
		return call(id, "finish_task", map[string]any{"result": result})
	}
	const (
		finished          = "finish_task returns map[result:Task completed.]"
		needsConfirmation = `save returns map[error:error tool "save" requires confirmation, please approve or reject]`
	)

	for _, tc := range []struct {
		name string
		// calls are those of the coordinator, by default one delegation to
		// planner.
		calls                   []*genai.FunctionCall
		planner, worker         []*genai.Content
		plannerMode, workerMode llmagent.Mode
		// replies are the user's messages after the first. A nil one confirms
		// the tool call that worker or planner asked about.
		replies []*genai.Content
		want    [][]string
	}{
		{
			name:    "finishes in the same turn",
			planner: []*genai.Content{callsContent(lookUp), callsContent(finish("fp", "umbrella"))},
			worker:  []*genai.Content{callsContent(finish("fw", "rain"))},
			want: [][]string{{
				"coord calls planner",
				"planner calls worker", "worker calls finish_task", finished, "worker returns map[result:rain]",
				"planner calls finish_task", finished, "planner returns map[result:umbrella]",
				"coord says all done",
			}},
		},
		{
			name:    "asks the user",
			planner: []*genai.Content{callsContent(lookUp), callsContent(finish("fp", "umbrella"))},
			worker:  []*genai.Content{genai.NewContentFromText("which city?", genai.RoleModel), callsContent(finish("fw", "rain"))},
			replies: []*genai.Content{genai.NewContentFromText("Paris", genai.RoleUser)},
			want: [][]string{
				{"coord calls planner", "planner calls worker", "worker says which city?"},
				{
					"worker calls finish_task", finished, "worker returns map[result:rain]",
					"planner calls finish_task", finished, "planner returns map[result:umbrella]",
					"coord says all done",
				},
			},
		},
		{
			name:    "asks for a confirmation",
			planner: []*genai.Content{callsContent(lookUp), callsContent(finish("fp", "umbrella"))},
			worker:  []*genai.Content{callsContent(call("fc-save", "save", nil)), callsContent(finish("fw", "rain"))},
			replies: []*genai.Content{nil},
			want: [][]string{
				{
					"coord calls planner", "planner calls worker", "worker calls save",
					needsConfirmation, "worker calls adk_request_confirmation",
				},
				{
					"save returns map[saved:true]", "worker calls finish_task", finished, "worker returns map[result:rain]",
					"planner calls finish_task", finished, "planner returns map[result:umbrella]",
					"coord says all done",
				},
			},
		},
		{
			name:  "in two tasks of the same agent",
			calls: []*genai.FunctionCall{call("fc-1", "planner", request), call("fc-2", "planner", request)},
			planner: []*genai.Content{
				callsContent(call("fc-w1", "worker", request)), callsContent(finish("fp1", "umbrella")),
				callsContent(call("fc-w2", "worker", request)), callsContent(finish("fp2", "hat")),
			},
			worker: []*genai.Content{
				genai.NewContentFromText("which city?", genai.RoleModel), callsContent(finish("fw1", "rain")),
				genai.NewContentFromText("which day?", genai.RoleModel), callsContent(finish("fw2", "sun")),
			},
			replies: []*genai.Content{genai.NewContentFromText("Paris", genai.RoleUser), genai.NewContentFromText("today", genai.RoleUser)},
			want: [][]string{
				{"coord calls planner", "coord calls planner", "planner calls worker", "worker says which city?"},
				{
					"worker calls finish_task", finished, "worker returns map[result:rain]",
					"planner calls finish_task", finished, "planner returns map[result:umbrella]",
					"planner calls worker", "worker says which day?",
				},
				{
					"worker calls finish_task", finished, "worker returns map[result:sun]",
					"planner calls finish_task", finished, "planner returns map[result:hat]",
					"coord says all done",
				},
			},
		},
		{
			// The second task must not get worker's answer to the first.
			name:       "in two tasks of the same agent, to a single_turn agent",
			workerMode: llmagent.ModeSingleTurn,
			calls:      []*genai.FunctionCall{call("fc-1", "planner", request), call("fc-2", "planner", request)},
			planner: []*genai.Content{
				callsContent(call("fc-w1", "worker", request)), callsContent(call("fc-save", "save", nil)), callsContent(finish("fp1", "umbrella")),
				callsContent(call("fc-w2", "worker", request)), callsContent(finish("fp2", "hat")),
			},
			worker:  []*genai.Content{genai.NewContentFromText("rain", genai.RoleModel), genai.NewContentFromText("sun", genai.RoleModel)},
			replies: []*genai.Content{nil},
			want: [][]string{
				{
					"coord calls planner", "coord calls planner",
					"planner calls worker", "worker says rain", "worker returns map[result:rain]",
					"planner calls save", needsConfirmation, "planner calls adk_request_confirmation",
				},
				{
					"save returns map[saved:true]", "planner calls finish_task", finished, "planner returns map[result:umbrella]",
					"planner calls worker", "worker says sun", "worker returns map[result:sun]",
					"planner calls finish_task", finished, "planner returns map[result:hat]",
					"coord says all done",
				},
			},
		},
		{
			name:    "answered by the client",
			planner: []*genai.Content{callsContent(lookUp), callsContent(finish("fp", "umbrella"))},
			worker:  []*genai.Content{genai.NewContentFromText("which city?", genai.RoleModel)},
			replies: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{ID: "fc-worker", Name: "worker", Response: map[string]any{"result": "rain"}},
			}}}},
			want: [][]string{
				{"coord calls planner", "planner calls worker", "worker says which city?"},
				{
					"planner calls finish_task", finished, "planner returns map[result:umbrella]",
					"coord says all done",
				},
			},
		},
		{
			name:    "next to a tool call",
			planner: []*genai.Content{callsContent(call("fc-note", "note", nil), lookUp), callsContent(finish("fp", "umbrella"))},
			worker:  []*genai.Content{callsContent(finish("fw", "rain"))},
			want: [][]string{{
				"coord calls planner",
				"planner calls note", "planner calls worker", "note returns map[noted:true]",
				"worker calls finish_task", finished, "worker returns map[result:rain]",
				"planner calls finish_task", finished, "planner returns map[result:umbrella]",
				"coord says all done",
			}},
		},
		{
			// The agent has not seen the result of the nested task yet.
			name:    "next to finish_task",
			planner: []*genai.Content{callsContent(finish("early", "nothing"), lookUp), callsContent(finish("fp", "umbrella"))},
			worker:  []*genai.Content{callsContent(finish("fw", "rain"))},
			want: [][]string{{
				"coord calls planner",
				"planner calls finish_task", "planner calls worker",
				"finish_task returns map[error:finish_task was ignored because a task delegation was sent in the same turn. Call finish_task by itself once the delegated result is available.]",
				"worker calls finish_task", finished, "worker returns map[result:rain]",
				"planner calls finish_task", finished, "planner returns map[result:umbrella]",
				"coord says all done",
			}},
		},
		{
			name:       "to a single_turn agent",
			workerMode: llmagent.ModeSingleTurn,
			planner:    []*genai.Content{callsContent(lookUp), callsContent(finish("fp", "umbrella"))},
			worker:     []*genai.Content{genai.NewContentFromText("rain", genai.RoleModel)},
			want: [][]string{{
				"coord calls planner",
				"planner calls worker", "worker says rain", "worker returns map[result:rain]",
				"planner calls finish_task", finished, "planner returns map[result:umbrella]",
				"coord says all done",
			}},
		},
		{
			name:        "between single_turn agents",
			plannerMode: llmagent.ModeSingleTurn,
			workerMode:  llmagent.ModeSingleTurn,
			planner:     []*genai.Content{callsContent(lookUp), genai.NewContentFromText("umbrella", genai.RoleModel)},
			worker:      []*genai.Content{genai.NewContentFromText("rain", genai.RoleModel)},
			want: [][]string{{
				"coord calls planner",
				"planner calls worker", "worker says rain", "worker returns map[result:rain]",
				"planner says umbrella", "planner returns map[result:umbrella]",
				"coord says all done",
			}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			save, err := functiontool.New(functiontool.Config{Name: "save", RequireConfirmation: true},
				func(agent.Context, struct{}) (map[string]any, error) { return map[string]any{"saved": true}, nil })
			if err != nil {
				t.Fatal(err)
			}
			note, err := functiontool.New(functiontool.Config{Name: "note"},
				func(agent.Context, struct{}) (map[string]any, error) { return map[string]any{"noted": true}, nil })
			if err != nil {
				t.Fatal(err)
			}
			if tc.plannerMode == "" {
				tc.plannerMode = llmagent.ModeTask
			}
			if tc.workerMode == "" {
				tc.workerMode = llmagent.ModeTask
			}
			if tc.calls == nil {
				tc.calls = []*genai.FunctionCall{call("fc-planner", "planner", request)}
			}
			// MockModel fails when it is called more often than it has responses.
			worker := makeLLMAgent(t, "worker", withMode(tc.workerMode), func(c *llmagent.Config) {
				c.Model, c.Tools = &testutil.MockModel{Responses: tc.worker}, []tool.Tool{save}
			})
			planner := makeLLMAgent(t, "planner", withMode(tc.plannerMode), func(c *llmagent.Config) {
				c.Model, c.Tools, c.SubAgents = &testutil.MockModel{Responses: tc.planner}, []tool.Tool{note, save}, []agent.Agent{worker}
			})
			coord := makeLLMAgent(t, "coord", func(c *llmagent.Config) {
				c.Model = &testutil.MockModel{Responses: []*genai.Content{callsContent(tc.calls...), genai.NewContentFromText("all done", genai.RoleModel)}}
				c.SubAgents = []agent.Agent{planner}
			})
			r := newTestRunner(t, coord)

			lines, asked := transcript(t, r, genai.NewContentFromText("go", genai.RoleUser))
			got := [][]string{lines}
			for _, msg := range tc.replies {
				if msg == nil {
					if asked == nil {
						t.Fatalf("no confirmation was asked for in %q", got)
					}
					msg = genai.NewContentFromFunctionResponse(asked.Name, map[string]any{"confirmed": true}, genai.RoleUser)
					msg.Parts[0].FunctionResponse.ID = asked.ID
				}
				lines, asked = transcript(t, r, msg)
				got = append(got, lines)
			}

			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("transcript mismatch, by user turn (-want +got):\n%s", diff)
			}
		})
	}
}

// A node that runs a task agent with RunNode learns that a nested task waits
// for the user, and gets the output once the task is done.
func TestTaskAgent_NestedTaskPausesTheCaller(t *testing.T) {
	t.Parallel()
	save, err := functiontool.New(functiontool.Config{Name: "save", RequireConfirmation: true},
		func(agent.Context, struct{}) (map[string]any, error) { return map[string]any{"saved": true}, nil })
	if err != nil {
		t.Fatal(err)
	}
	worker := makeLLMAgent(t, "worker", withMode(llmagent.ModeTask), func(c *llmagent.Config) {
		c.Tools = []tool.Tool{save}
		c.Model = &testutil.MockModel{Responses: []*genai.Content{
			callsContent(call("fc-save", "save", nil)),
			callsContent(call("fw", "finish_task", map[string]any{"result": "rain"})),
		}}
	})
	planner := makeLLMAgent(t, "planner", withMode(llmagent.ModeTask), func(c *llmagent.Config) {
		c.SubAgents = []agent.Agent{worker}
		c.Model = &testutil.MockModel{Responses: []*genai.Content{
			callsContent(call("fc-worker", "worker", map[string]any{"request": "x"})),
			callsContent(call("fp", "finish_task", map[string]any{"result": "umbrella"})),
		}}
	})
	plannerNode, err := workflow.NewAgentNode(planner, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	var outputs []any
	var errs []error
	caller := workflow.NewDynamicNode("caller", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
		out, err := workflow.RunNode[any](ctx, plannerNode, "go",
			workflow.WithRunID("r1"), workflow.WithIsolationScopeFromNodePath(), workflow.WithRaiseOnWait())
		outputs, errs = append(outputs, out), append(errs, err)
		return "", err
	}, workflow.NodeConfig{})
	wf, err := workflowagent.New(workflowagent.Config{Name: "wf", SubAgents: []agent.Agent{planner}, Edges: workflow.Chain(workflow.Start, caller)})
	if err != nil {
		t.Fatal(err)
	}
	r := newTestRunner(t, wf)

	_, asked := transcript(t, r, genai.NewContentFromText("go", genai.RoleUser))
	if len(errs) != 1 || !errors.Is(errs[0], workflow.ErrNodeInterrupted) || errors.Is(errs[0], workflow.ErrNodeFailed) {
		t.Fatalf("RunNode() errors = %v, want one ErrNodeInterrupted that is no ErrNodeFailed", errs)
	}
	if asked == nil {
		t.Fatal("no confirmation was asked for")
	}
	msg := genai.NewContentFromFunctionResponse(asked.Name, map[string]any{"confirmed": true}, genai.RoleUser)
	msg.Parts[0].FunctionResponse.ID = asked.ID
	transcript(t, r, msg)

	want := []any{nil, map[string]any{"result": "umbrella"}}
	if diff := cmp.Diff(want, outputs); diff != "" || errs[len(errs)-1] != nil {
		t.Errorf("RunNode() errors = %v, outputs mismatch (-want +got):\n%s", errs, diff)
	}
}

func TestTaskAgent_NestedTextQuestionPausesTheCaller(t *testing.T) {
	t.Parallel()
	worker := makeLLMAgent(t, "worker", withMode(llmagent.ModeTask), func(c *llmagent.Config) {
		c.Model = &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromText("which city?", genai.RoleModel),
			callsContent(call("fw", "finish_task", map[string]any{"result": "rain"})),
		}}
	})
	planner := makeLLMAgent(t, "planner", withMode(llmagent.ModeTask), func(c *llmagent.Config) {
		c.SubAgents = []agent.Agent{worker}
		c.Model = &testutil.MockModel{Responses: []*genai.Content{
			callsContent(call("fc-worker", "worker", map[string]any{"request": "x"})),
			callsContent(call("fp", "finish_task", map[string]any{"result": "umbrella"})),
		}}
	})
	plannerNode, err := workflow.NewAgentNode(planner, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	var outputs []any
	var errs []error
	caller := workflow.NewDynamicNode("caller", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
		out, err := workflow.RunNode[any](ctx, plannerNode, "go",
			workflow.WithRunID("r1"), workflow.WithIsolationScopeFromNodePath(), workflow.WithRaiseOnWait())
		outputs, errs = append(outputs, out), append(errs, err)
		return "", err
	}, workflow.NodeConfig{})
	predecessorRuns := 0
	predecessor := workflow.NewDynamicNode("predecessor", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
		predecessorRuns++
		return "start", nil
	}, workflow.NodeConfig{})
	successorRuns := 0
	successor := workflow.NewDynamicNode("successor", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
		successorRuns++
		return "done", nil
	}, workflow.NodeConfig{})
	wf, err := workflowagent.New(workflowagent.Config{Name: "wf", SubAgents: []agent.Agent{planner}, Edges: workflow.Chain(workflow.Start, predecessor, caller, successor)})
	if err != nil {
		t.Fatal(err)
	}
	r := newTestRunner(t, wf)

	transcript(t, r, genai.NewContentFromText("go", genai.RoleUser))
	if len(errs) != 1 || !errors.Is(errs[0], workflow.ErrNodeWaitingForOutput) || errors.Is(errs[0], workflow.ErrNodeFailed) {
		t.Fatalf("RunNode() errors = %v, want one ErrNodeWaitingForOutput that is no ErrNodeFailed", errs)
	}
	if successorRuns != 0 {
		t.Fatalf("successor ran %d times while task awaited input", successorRuns)
	}
	transcript(t, r, genai.NewContentFromText("Paris", genai.RoleUser))
	if predecessorRuns != 1 {
		t.Errorf("predecessor ran %d times, want once across pause and resumption", predecessorRuns)
	}
	if successorRuns != 1 {
		t.Errorf("successor ran %d times after resumption, want 1", successorRuns)
	}

	want := []any{nil, map[string]any{"result": "umbrella"}}
	if diff := cmp.Diff(want, outputs); diff != "" || errs[len(errs)-1] != nil {
		t.Errorf("RunNode() errors = %v, outputs mismatch (-want +got):\n%s", errs, diff)
	}
}

// The same task agent can be live more than once. Each instance resumes only the
// nested tasks it delegated itself.
func TestTaskAgent_LeavesNestedTasksOfOtherInstances(t *testing.T) {
	t.Parallel()
	request := map[string]any{"request": "x"}
	worker := makeLLMAgent(t, "worker", withMode(llmagent.ModeTask), func(c *llmagent.Config) {
		c.Model = &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromText("which city?", genai.RoleModel),
			genai.NewContentFromText("which day?", genai.RoleModel),
		}}
	})
	planner := makeLLMAgent(t, "planner", withMode(llmagent.ModeTask), func(c *llmagent.Config) {
		c.SubAgents = []agent.Agent{worker}
		c.Model = &testutil.MockModel{Responses: []*genai.Content{
			callsContent(call("fc-1", "worker", request)),
			callsContent(call("fc-2", "worker", request)),
		}}
	})
	plannerNode, err := workflow.NewAgentNode(planner, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	caller := workflow.NewDynamicNode("caller", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
		for _, id := range []string{"r1", "r2"} {
			if _, err := workflow.RunNode[any](ctx, plannerNode, "go", workflow.WithRunID(id), workflow.WithIsolationScopeFromNodePath()); !errors.Is(err, workflow.ErrNodeWaitingForOutput) {
				return "", fmt.Errorf("RunNode: got %v, want ErrNodeWaitingForOutput", err)
			}
		}
		return "", nil
	}, workflow.NodeConfig{})
	wf, err := workflowagent.New(workflowagent.Config{Name: "wf", SubAgents: []agent.Agent{planner}, Edges: workflow.Chain(workflow.Start, caller)})
	if err != nil {
		t.Fatal(err)
	}

	got, _ := transcript(t, newTestRunner(t, wf), genai.NewContentFromText("go", genai.RoleUser))

	want := []string{"planner calls worker", "worker says which city?", "planner calls worker", "worker says which day?"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("transcript mismatch (-want +got):\n%s", diff)
	}
}

func newTestRunner(t *testing.T, root agent.Agent) *runner.Runner {
	t.Helper()
	r, err := runner.New(runner.Config{Agent: root, SessionService: session.InMemoryService(), AppName: "app", AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}
	return r
}
