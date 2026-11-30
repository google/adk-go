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

package runner_test

import (
	"context"
	"iter"
	"sync"
	"sync/atomic"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/workflow"
)

// cannedModel answers each call with the next of its responses and with
// text once they run out.
type cannedModel struct {
	mu        sync.Mutex
	responses []*genai.Content
}

func (*cannedModel) Name() string { return "canned" }

func (*cannedModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *cannedModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.mu.Lock()
		if len(m.responses) == 0 {
			m.mu.Unlock()
			yield(&model.LLMResponse{Content: genai.NewContentFromText("(no response left)", genai.RoleModel)}, nil)
			return
		}
		content := m.responses[0]
		m.responses = m.responses[1:]
		m.mu.Unlock()
		yield(&model.LLMResponse{Content: content}, nil)
	}
}

func exampleCall(id, name string) *genai.Content {
	return &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{ID: id, Name: name, Args: map[string]any{}}},
	}}
}

// newCountingBookTool returns a "book" tool that adds one to bookings each
// time it runs.
func newCountingBookTool(t *testing.T, bookings *atomic.Int32) tool.Tool {
	t.Helper()
	book, err := functiontool.New(functiontool.Config{Name: "book", Description: "Books a table."},
		func(agent.Context, struct{}) (map[string]any, error) {
			bookings.Add(1)
			return map[string]any{"table": 7}, nil
		})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	return book
}

func newBookingAssistant(t *testing.T, bookings *atomic.Int32) agent.Agent {
	t.Helper()
	a, err := llmagent.New(llmagent.Config{
		Name: "assistant",
		Model: &cannedModel{responses: []*genai.Content{
			exampleCall("call-1", "book"),
			genai.NewContentFromText("You have table 7.", genai.RoleModel),
		}},
		Tools: []tool.Tool{newCountingBookTool(t, bookings)},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	return a
}

func hasFunctionCall(ev *session.Event) bool {
	if ev.Partial || ev.Content == nil {
		return false
	}
	for _, p := range ev.Content.Parts {
		if p.FunctionCall != nil {
			return true
		}
	}
	return false
}

// A caller that breaks from the range loop at the event that carries a
// function call leaves the call stored and unanswered, and the tool does not
// run. The node only sees the stop when the scheduler checks its context after
// the handshake, which races with the node, so the run repeats.
func TestRun_BreakAtFunctionCall_ToolDoesNotRun(t *testing.T) {
	const iterations = 200
	for i := range iterations {
		var bookings atomic.Int32
		svc := session.InMemoryService()
		newNodeTestSession(t, t.Context(), svc)
		r, err := runner.New(runner.Config{
			AppName:        nodeTestApp,
			Agent:          newBookingAssistant(t, &bookings),
			SessionService: svc,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}

		sawCall := false
		for ev, err := range r.Run(t.Context(), nodeTestUser, nodeTestSession, userText("Book a table"), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("iteration %d: Run() error = %v", i, err)
			}
			if hasFunctionCall(ev) {
				sawCall = true
				break
			}
		}
		if !sawCall {
			t.Fatalf("iteration %d: Run() yielded no function call event", i)
		}

		if got := bookings.Load(); got != 0 {
			t.Fatalf("iteration %d: book ran %d times after the caller stopped at its call, want 0", i, got)
		}
		if got, want := storedCallCount(t, svc), 1; got != want {
			t.Fatalf("iteration %d: stored function call events = %d, want %d", i, got, want)
		}
	}
}

// storedCallCount returns how many stored events of the node test session
// carry a function call.
func storedCallCount(t *testing.T, svc session.Service) int {
	t.Helper()
	resp, err := svc.Get(t.Context(), &session.GetRequest{AppName: nodeTestApp, UserID: nodeTestUser, SessionID: nodeTestSession})
	if err != nil {
		t.Fatalf("session.Get() error = %v", err)
	}
	n := 0
	for ev := range resp.Session.Events().All() {
		if hasFunctionCall(ev) {
			n++
		}
	}
	return n
}

// waitingModel's first call reports that it started, waits until its
// context is done and then returns a call to "book" anyway, as a model that
// ignores cancellation would. Later calls return text.
type waitingModel struct {
	started   chan struct{}
	startOnce sync.Once
	calls     atomic.Int32
}

func (*waitingModel) Name() string { return "waiting" }

func (*waitingModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *waitingModel) GenerateContent(ctx context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if m.calls.Add(1) > 1 {
			yield(&model.LLMResponse{Content: genai.NewContentFromText("Booked.", genai.RoleModel)}, nil)
			return
		}
		m.startOnce.Do(func() { close(m.started) })
		<-ctx.Done()
		yield(&model.LLMResponse{Content: exampleCall("call-1", "book")}, nil)
	}
}

// An LlmAgent run by a ParallelWorker item does not start a tool after the
// caller stopped reading, even when its model answers with a function call
// after the stop. The caller breaks at a sibling node's event, which the
// sibling emits only once the item's model call started; the model returns
// its call only once the stop canceled the item's context.
func TestRun_ParallelWorkerItem_CallerStop_ToolDoesNotRun(t *testing.T) {
	var bookings atomic.Int32
	m := &waitingModel{started: make(chan struct{})}
	booker, err := llmagent.New(llmagent.Config{
		Name:  "booker",
		Model: m,
		Tools: []tool.Tool{newCountingBookTool(t, &bookings)},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	item, err := workflow.NewAgentNode(booker, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("workflow.NewAgentNode() error = %v", err)
	}
	pw, err := workflow.NewParallelWorker("pw", item, 0, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("workflow.NewParallelWorker() error = %v", err)
	}
	mk := workflow.NewFunctionNode("mk", func(agent.Context, any) ([]any, error) {
		return []any{"Book a table"}, nil
	}, workflow.NodeConfig{})
	const sibOutput = "sibling done"
	sib := workflow.NewFunctionNode("sib", func(ctx agent.Context, _ any) (string, error) {
		select {
		case <-m.started:
			return sibOutput, nil
		case <-ctx.Done():
			return "", ctx.Err()
		}
	}, workflow.NodeConfig{})
	wf, err := workflowagent.New(workflowagent.Config{
		Name: "wf",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: sib},
			{From: workflow.Start, To: mk},
			{From: mk, To: pw},
		},
		SubAgents: []agent.Agent{booker},
	})
	if err != nil {
		t.Fatalf("workflowagent.New() error = %v", err)
	}
	svc := session.InMemoryService()
	newNodeTestSession(t, t.Context(), svc)
	r, err := runner.New(runner.Config{AppName: nodeTestApp, Agent: wf, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	stopped := false
	for ev, err := range r.Run(t.Context(), nodeTestUser, nodeTestSession, userText("Book tables"), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if ev.Output == sibOutput {
			stopped = true
			break
		}
	}

	if !stopped {
		t.Fatal("Run() ended without yielding the sibling's event")
	}
	if got := bookings.Load(); got != 0 {
		t.Errorf("book ran %d times after the caller stopped reading, want 0", got)
	}
}
