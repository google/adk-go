// Copyright 2025 Google LLC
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
	"errors"
	"fmt"
	"iter"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/exp/authflow"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

func TestNewSequentialAgent(t *testing.T) {
	type args struct {
		maxIterations uint
		subAgents     []agent.Agent
	}

	sameAgent := newSequentialAgent(t, []agent.Agent{newCustomAgent(t, 1), newCustomAgent(t, 2)}, "same_agent")

	tests := []struct {
		name           string
		args           args
		wantEvents     []*session.Event
		wantErr        bool
		wantErrMessage string
	}{
		{
			name: "ok",
			args: args{
				maxIterations: 0,
				subAgents:     []agent.Agent{newCustomAgent(t, 0), newCustomAgent(t, 1)},
			},
			wantEvents: []*session.Event{
				{
					Author: "custom_agent_0",
					LLMResponse: model.LLMResponse{
						Content: &genai.Content{
							Parts: []*genai.Part{
								genai.NewPartFromText("hello 0"),
							},
							Role: genai.RoleModel,
						},
					},
					Actions: session.EventActions{
						StateDelta:    map[string]any{},
						ArtifactDelta: map[string]int64{},
					},
				},
				{
					Author: "custom_agent_1",
					LLMResponse: model.LLMResponse{
						Content: &genai.Content{
							Parts: []*genai.Part{
								genai.NewPartFromText("hello 1"),
							},
							Role: genai.RoleModel,
						},
					},
					Actions: session.EventActions{
						StateDelta:    map[string]any{},
						ArtifactDelta: map[string]int64{},
					},
				},
			},
		},
		{
			name: "ok with inner sequential",
			args: args{
				maxIterations: 0,
				subAgents:     []agent.Agent{newCustomAgent(t, 0), newSequentialAgent(t, []agent.Agent{newCustomAgent(t, 1), newCustomAgent(t, 2)}, "test_agent1"), newCustomAgent(t, 3)},
			},
			wantEvents: []*session.Event{
				{
					Author: "custom_agent_0",
					LLMResponse: model.LLMResponse{
						Content: &genai.Content{
							Parts: []*genai.Part{
								genai.NewPartFromText("hello 0"),
							},
							Role: genai.RoleModel,
						},
					},
					Actions: session.EventActions{
						StateDelta:    map[string]any{},
						ArtifactDelta: map[string]int64{},
					},
				},
				{
					Author: "custom_agent_1",
					LLMResponse: model.LLMResponse{
						Content: &genai.Content{
							Parts: []*genai.Part{
								genai.NewPartFromText("hello 1"),
							},
							Role: genai.RoleModel,
						},
					},
					Actions: session.EventActions{
						StateDelta:    map[string]any{},
						ArtifactDelta: map[string]int64{},
					},
				},
				{
					Author: "custom_agent_2",
					LLMResponse: model.LLMResponse{
						Content: &genai.Content{
							Parts: []*genai.Part{
								genai.NewPartFromText("hello 2"),
							},
							Role: genai.RoleModel,
						},
					},
					Actions: session.EventActions{
						StateDelta:    map[string]any{},
						ArtifactDelta: map[string]int64{},
					},
				},
				{
					Author: "custom_agent_3",
					LLMResponse: model.LLMResponse{
						Content: &genai.Content{
							Parts: []*genai.Part{
								genai.NewPartFromText("hello 3"),
							},
							Role: genai.RoleModel,
						},
					},
					Actions: session.EventActions{
						StateDelta:    map[string]any{},
						ArtifactDelta: map[string]int64{},
					},
				},
			},
		},
		{
			name: "err with inner sequential with same name as root",
			args: args{
				maxIterations: 0,
				subAgents:     []agent.Agent{newCustomAgent(t, 0), newSequentialAgent(t, []agent.Agent{newCustomAgent(t, 1), newCustomAgent(t, 2)}, "test_agent1"), newCustomAgent(t, 3)},
			},
			wantErr:        true,
			wantErrMessage: `failed to create agent tree: agent names must be unique in the agent tree, found duplicate: "test_agent"`,
		},
		{
			name: "err with 2 levels of inner sequential with same name as root ",
			args: args{
				maxIterations: 0,
				subAgents: []agent.Agent{newCustomAgent(t, 0), newSequentialAgent(t, []agent.Agent{
					newSequentialAgent(t, []agent.Agent{newCustomAgent(t, 1), newCustomAgent(t, 2)}, "test_agent1"),
				}, "test_agent"), newCustomAgent(t, 3)},
			},
			wantErr:        true,
			wantErrMessage: `failed to create agent tree: agent names must be unique in the agent tree, found duplicate: "test_agent"`,
		},
		{
			name: "err with 2 levels of inner sequential with same name as parent ",
			args: args{
				maxIterations: 0,
				subAgents: []agent.Agent{newCustomAgent(t, 0), newSequentialAgent(t, []agent.Agent{
					newSequentialAgent(t, []agent.Agent{newCustomAgent(t, 1), newCustomAgent(t, 2)}, "test_agent1"),
				}, "test_agent1"), newCustomAgent(t, 3)},
			},
			wantErr:        true,
			wantErrMessage: `failed to create agent tree: agent names must be unique in the agent tree, found duplicate: "test_agent1"`,
		},
		{
			name: "err with repeated inner sequential",
			args: args{
				maxIterations: 0,
				subAgents:     []agent.Agent{newCustomAgent(t, 0), sameAgent, sameAgent, newCustomAgent(t, 3)},
			},
			wantErr:        true,
			wantErrMessage: `failed to create base agent: error creating agent: subagent "same_agent" appears multiple times in subAgents`,
		},
		{
			name: "err with repeated inner sequential in two levels",
			args: args{
				maxIterations: 0,
				subAgents: []agent.Agent{
					newCustomAgent(t, 0), newSequentialAgent(t, []agent.Agent{sameAgent}, "test_agent1"),
					sameAgent, newCustomAgent(t, 3),
				},
			},
			wantErr:        true,
			wantErrMessage: `failed to create agent tree: "same_agent" agent cannot have >1 parents, found: "test_agent1", "test_agent"`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()

			sequentialAgent, err := sequentialagent.New(sequentialagent.Config{
				AgentConfig: agent.Config{
					Name:      "test_agent",
					SubAgents: tt.args.subAgents,
				},
			})
			if err != nil {
				if !tt.wantErr {
					t.Errorf("NewSequentialAgent() error = %v, wantErr %v", err, tt.wantErr)
				}
				if diff := cmp.Diff(tt.wantErrMessage, err.Error()); diff != "" {
					t.Errorf("err message mismatch (-want +got):\n%s", diff)
				}
				return
			}

			var gotEvents []*session.Event

			sessionService := session.InMemoryService()

			agentRunner, err := runner.New(runner.Config{
				AppName:        "test_app",
				Agent:          sequentialAgent,
				SessionService: sessionService,
			})
			if err != nil {
				if !tt.wantErr {
					t.Fatalf("NewSequentialAgent() error = %v, wantErr %v", err, tt.wantErr)
				}
				if diff := cmp.Diff(tt.wantErrMessage, err.Error()); diff != "" {
					t.Fatalf("err message mismatch (-want +got):\n%s", diff)
				}
				return
			}

			_, err = sessionService.Create(ctx, &session.CreateRequest{
				AppName:   "test_app",
				UserID:    "user_id",
				SessionID: "session_id",
			})
			if err != nil {
				t.Fatal(err)
			}

			// run twice, the second time it will need to determine which agent to use, and we want to get the same result
			gotEvents = make([]*session.Event, 0)
			for range 2 {
				for event, err := range agentRunner.Run(ctx, "user_id", "session_id", genai.NewContentFromText("user input", genai.RoleUser), agent.RunConfig{}) {
					if err != nil {
						t.Errorf("got unexpected error: %v", err)
					}

					if tt.args.maxIterations == 0 && len(gotEvents) == len(tt.wantEvents) {
						break
					}

					gotEvents = append(gotEvents, event)
				}

				if len(tt.wantEvents) != len(gotEvents) {
					t.Fatalf("Unexpected event length, got: %v, want: %v", len(gotEvents), len(tt.wantEvents))
				}

				for i, gotEvent := range gotEvents {
					tt.wantEvents[i].Timestamp = gotEvent.Timestamp
					if diff := cmp.Diff(tt.wantEvents[i], gotEvent, cmpopts.IgnoreFields(session.Event{}, "ID", "Timestamp", "InvocationID")); diff != "" {
						t.Errorf("event[i] mismatch (-want +got):\n%s", diff)
					}
				}
			}
		})
	}
}

func newCustomAgent(t *testing.T, id int) agent.Agent {
	t.Helper()

	a, err := llmagent.New(llmagent.Config{
		Name:  fmt.Sprintf("custom_agent_%v", id),
		Model: &FakeLLM{id: id, callCounter: 0},
	})
	if err != nil {
		t.Fatal(err)
	}

	return a
}

func newSequentialAgent(t *testing.T, subAgents []agent.Agent, name string) agent.Agent {
	t.Helper()

	sequentialAgent, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      name,
			SubAgents: subAgents,
		},
	})
	if err != nil {
		t.Fatalf("NewSequentialAgent() error = %v", err)
	}

	return sequentialAgent
}

// FakeLLM is a mock implementation of model.LLM for testing.
type FakeLLM struct {
	id          int
	callCounter int
}

func (f *FakeLLM) Name() string {
	return "fake-llm"
}

func (*FakeLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (f *FakeLLM) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		f.callCounter++

		yield(&model.LLMResponse{
			Content: genai.NewContentFromText(fmt.Sprintf("hello %v", f.id), genai.RoleModel),
		}, nil)
	}
}

type mockLiveAgent struct {
	agent.Agent
	runLiveFn func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error)
}

func (m *mockLiveAgent) RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
	return m.runLiveFn(ctx)
}

type dummyLiveSession struct {
	sendChan chan agent.LiveRequest
	closed   bool
}

func (d *dummyLiveSession) Send(req agent.LiveRequest) error {
	d.sendChan <- req
	return nil
}

func (d *dummyLiveSession) Close() error {
	d.closed = true
	return nil
}

func mustAgent(a agent.Agent, err error) agent.Agent {
	if err != nil {
		panic(err)
	}
	return a
}

type mockInvocationContext struct {
	agent.InvocationContext
	agent        agent.Agent
	invocationID string
	ctx          context.Context
}

func (m *mockInvocationContext) Agent() agent.Agent {
	return m.agent
}

func (m *mockInvocationContext) InvocationID() string {
	return m.invocationID
}

func (m *mockInvocationContext) Context() context.Context {
	return m.ctx
}

func (m *mockInvocationContext) Deadline() (time.Time, bool) { return m.ctx.Deadline() }
func (m *mockInvocationContext) Done() <-chan struct{}       { return m.ctx.Done() }
func (m *mockInvocationContext) Err() error                  { return m.ctx.Err() }
func (m *mockInvocationContext) Value(key any) any           { return m.ctx.Value(key) }

func (m *mockInvocationContext) WithICDelta(d *agent.InvocationContextDelta) agent.InvocationContext {
	cp := *m
	if d != nil {
		if d.Agent != nil {
			cp.agent = *d.Agent
		}
		if d.Context != nil {
			cp.ctx = *d.Context
		}
	}
	return &cp
}

func TestSequentialAgent_RunLive_Injection(t *testing.T) {
	subAgent1 := newCustomAgent(t, 1)
	subAgent2 := newCustomAgent(t, 2)

	sequentialAgent, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "seq_agent",
			SubAgents: []agent.Agent{subAgent1, subAgent2},
		},
	})
	if err != nil {
		t.Fatalf("failed to create sequential agent: %v", err)
	}

	// Before RunLive, sub-agents do not have the task_completed tool
	if llmAgent1, ok := subAgent1.(llminternal.Agent); ok {
		state := llminternal.Reveal(llmAgent1)
		for _, tool := range state.Tools {
			if tool.Name() == "task_completed" {
				t.Errorf("sub-agent 1 already has task_completed tool before RunLive")
			}
		}
	}

	// Call RunLive (it will prepare/inject but will fail/return error when executing due to nil/mock context,
	// which is perfectly fine since the injection happens beforehand).
	// Let's pass a mock context that returns seqAgent as the Agent.
	invCtx := &mockInvocationContext{
		agent:        sequentialAgent,
		invocationID: "test_id",
		ctx:          t.Context(),
	}

	liveAgent, ok := sequentialAgent.(interface {
		RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error)
	})
	if !ok {
		t.Fatalf("sequential agent does not implement RunLive")
	}

	_, _, _ = liveAgent.RunLive(invCtx)

	// After RunLive initiation, the sub-agents MUST have the task_completed tool injected!
	if llmAgent1, ok := subAgent1.(llminternal.Agent); ok {
		state := llminternal.Reveal(llmAgent1)
		hasTaskCompleted := false
		for _, tool := range state.Tools {
			if tool.Name() == "task_completed" {
				hasTaskCompleted = true
				break
			}
		}
		if !hasTaskCompleted {
			t.Errorf("sub-agent 1 does not have task_completed tool injected after RunLive")
		}
	} else {
		t.Fatalf("subAgent1 is not an llminternal.Agent")
	}
}

func TestSequentialAgent_RunLive_NestedSequentialInjection(t *testing.T) {
	subAgentA := newCustomAgent(t, 1)
	subAgentB := newCustomAgent(t, 2)

	innerSeq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "inner_seq",
			SubAgents: []agent.Agent{subAgentB},
		},
	})
	if err != nil {
		t.Fatalf("failed to create inner sequential agent: %v", err)
	}

	outerSeq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "outer_seq",
			SubAgents: []agent.Agent{subAgentA, innerSeq},
		},
	})
	if err != nil {
		t.Fatalf("failed to create outer sequential agent: %v", err)
	}

	invCtx := &mockInvocationContext{
		agent:        outerSeq,
		invocationID: "test_id",
		ctx:          t.Context(),
	}

	liveAgent, ok := outerSeq.(interface {
		RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error)
	})
	if !ok {
		t.Fatalf("sequential agent does not implement RunLive")
	}

	_, _, _ = liveAgent.RunLive(invCtx)

	// subAgentB inside innerSeq must have task_completed injected!
	if llmAgentB, ok := subAgentB.(llminternal.Agent); ok {
		state := llminternal.Reveal(llmAgentB)
		hasTaskCompleted := false
		for _, tool := range state.Tools {
			if tool.Name() == "task_completed" {
				hasTaskCompleted = true
				break
			}
		}
		if !hasTaskCompleted {
			t.Errorf("nested sub-agent B does not have task_completed tool injected after RunLive")
		}
	} else {
		t.Fatalf("subAgentB is not an llminternal.Agent")
	}
}

func TestSequentialAgent_RunLive_NonLiveCompositeNotMutated(t *testing.T) {
	subAgentA := newCustomAgent(t, 1)
	subAgentB := newCustomAgent(t, 2)

	// A composite agent that does not implement liveRunner (standard agent without RunLive)
	nonLiveComposite, err := agent.New(agent.Config{
		Name:      "non_live_composite",
		SubAgents: []agent.Agent{subAgentB},
	})
	if err != nil {
		t.Fatalf("failed to create non_live_composite agent: %v", err)
	}

	outerSeq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "outer_seq",
			SubAgents: []agent.Agent{subAgentA, nonLiveComposite},
		},
	})
	if err != nil {
		t.Fatalf("failed to create outer sequential agent: %v", err)
	}

	invCtx := &mockInvocationContext{
		agent:        outerSeq,
		invocationID: "test_id",
		ctx:          t.Context(),
	}

	liveAgent, ok := outerSeq.(interface {
		RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error)
	})
	if !ok {
		t.Fatalf("sequential agent does not implement RunLive")
	}

	_, _, _ = liveAgent.RunLive(invCtx)

	// subAgentB inside nonLiveComposite must NOT have task_completed injected!
	if llmAgentB, ok := subAgentB.(llminternal.Agent); ok {
		state := llminternal.Reveal(llmAgentB)
		for _, tool := range state.Tools {
			if tool.Name() == "task_completed" {
				t.Errorf("nested sub-agent B inside non-live composite must not have task_completed tool injected")
			}
		}
	} else {
		t.Fatalf("subAgentB is not an llminternal.Agent")
	}
}

func TestSequentialAgent_RunLive_SequentialOrchestration(t *testing.T) {
	ctx := t.Context()

	sendChan1 := make(chan agent.LiveRequest, 10)
	sendChan2 := make(chan agent.LiveRequest, 10)

	subSess1 := &dummyLiveSession{sendChan: sendChan1}
	subSess2 := &dummyLiveSession{sendChan: sendChan2}

	agent1 := mustAgent(agent.New(agent.Config{Name: "sub_agent_1"}))
	liveAgent1 := &mockLiveAgent{
		Agent: agent1,
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			iterFn := func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = "sub_agent_1"
				yield(ev, nil)
			}
			return subSess1, iterFn, nil
		},
	}

	agent2 := mustAgent(agent.New(agent.Config{Name: "sub_agent_2"}))
	liveAgent2 := &mockLiveAgent{
		Agent: agent2,
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			iterFn := func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = "sub_agent_2"
				yield(ev, nil)
			}
			return subSess2, iterFn, nil
		},
	}

	seqAgent, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "seq_agent",
			SubAgents: []agent.Agent{liveAgent1, liveAgent2},
		},
	})
	if err != nil {
		t.Fatalf("failed to create sequential agent: %v", err)
	}

	invCtx := &mockInvocationContext{
		agent:        seqAgent,
		invocationID: "test_inv_id",
		ctx:          ctx,
	}

	liveAgent, ok := seqAgent.(interface {
		RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error)
	})
	if !ok {
		t.Fatalf("sequential agent does not implement RunLive")
	}

	sess, seqIter, err := liveAgent.RunLive(invCtx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}

	next, stop := iter.Pull2(seqIter)
	defer stop()

	// Consume first sub-agent event
	ev1, err1, ok := next()
	if !ok || err1 != nil {
		t.Fatalf("expected first event, got ok=%v, err=%v", ok, err1)
	}
	if ev1.Author != "sub_agent_1" {
		t.Errorf("expected event from sub_agent_1, got %s", ev1.Author)
	}

	// Now seqSess should route to subSess1
	req1 := agent.LiveRequest{Content: genai.NewContentFromText("to agent 1", "")}
	if err := sess.Send(req1); err != nil {
		t.Fatalf("failed to Send to sess: %v", err)
	}
	var gotReq1 agent.LiveRequest
	select {
	case gotReq1 = <-sendChan1:
	case <-ctx.Done():
		t.Fatalf("timeout waiting for request to subSess1: %v", ctx.Err())
	}
	if gotReq1.Content.Parts[0].Text != "to agent 1" {
		t.Errorf("expected request to subSess1, got: %v", gotReq1)
	}

	// The subSess1 completes, transitioning to agent2
	ev2, err2, ok := next()
	if !ok || err2 != nil {
		t.Fatalf("expected second event, got ok=%v, err=%v", ok, err2)
	}
	if ev2.Author != "sub_agent_2" {
		t.Fatalf("expected event from sub_agent_2, got %s", ev2.Author)
	}

	// Now seqSess should route to subSess2
	req2 := agent.LiveRequest{Content: genai.NewContentFromText("to agent 2", "")}
	if err := sess.Send(req2); err != nil {
		t.Fatalf("failed to Send to sess: %v", err)
	}
	var gotReq2 agent.LiveRequest
	select {
	case gotReq2 = <-sendChan2:
	case <-ctx.Done():
		t.Fatalf("timeout waiting for request to subSess2: %v", ctx.Err())
	}
	if gotReq2.Content.Parts[0].Text != "to agent 2" {
		t.Errorf("expected request to subSess2, got: %v", gotReq2)
	}

	// Verify that subSess1 is closed
	if !subSess1.closed {
		t.Errorf("expected sub_agent_1 session to be closed after transition")
	}

	// The subSess2 completes
	_, _, ok = next()
	if ok {
		t.Errorf("expected iterator to be exhausted")
	}

	// Verify subSess2 is closed
	if !subSess2.closed {
		t.Errorf("expected sub_agent_2 session to be closed at the end")
	}
}

func TestSequentialAgent_RunLive_NestedSequentialOrchestration(t *testing.T) {
	ctx := t.Context()

	sendChan1 := make(chan agent.LiveRequest, 10)
	sendChan2 := make(chan agent.LiveRequest, 10)

	subSess1 := &dummyLiveSession{sendChan: sendChan1}
	subSess2 := &dummyLiveSession{sendChan: sendChan2}

	agent1 := mustAgent(agent.New(agent.Config{Name: "sub_agent_1"}))
	liveAgent1 := &mockLiveAgent{
		Agent: agent1,
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			iterFn := func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = "sub_agent_1"
				yield(ev, nil)
			}
			return subSess1, iterFn, nil
		},
	}

	agent2 := mustAgent(agent.New(agent.Config{Name: "sub_agent_2"}))
	liveAgent2 := &mockLiveAgent{
		Agent: agent2,
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			iterFn := func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = "sub_agent_2"
				yield(ev, nil)
			}
			return subSess2, iterFn, nil
		},
	}

	innerSeq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "inner_seq",
			SubAgents: []agent.Agent{liveAgent2},
		},
	})
	if err != nil {
		t.Fatalf("failed to create inner sequential agent: %v", err)
	}

	outerSeq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "outer_seq",
			SubAgents: []agent.Agent{liveAgent1, innerSeq},
		},
	})
	if err != nil {
		t.Fatalf("failed to create outer sequential agent: %v", err)
	}

	invCtx := &mockInvocationContext{
		agent:        outerSeq,
		invocationID: "test_inv_id",
		ctx:          ctx,
	}

	liveAgent, ok := outerSeq.(interface {
		RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error)
	})
	if !ok {
		t.Fatalf("sequential agent does not implement RunLive")
	}

	sess, seqIter, err := liveAgent.RunLive(invCtx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}

	next, stop := iter.Pull2(seqIter)
	defer stop()

	// Consume first sub-agent event
	ev1, err1, ok := next()
	if !ok || err1 != nil {
		t.Fatalf("expected first event, got ok=%v, err=%v", ok, err1)
	}
	if ev1.Author != "sub_agent_1" {
		t.Errorf("expected event from sub_agent_1, got %s", ev1.Author)
	}

	// Route to subSess1
	req1 := agent.LiveRequest{Content: genai.NewContentFromText("to agent 1", "")}
	if err := sess.Send(req1); err != nil {
		t.Fatalf("failed to Send to sess: %v", err)
	}
	var gotReq1 agent.LiveRequest
	select {
	case gotReq1 = <-sendChan1:
	case <-ctx.Done():
		t.Fatalf("timeout waiting for request to subSess1: %v", ctx.Err())
	}
	if gotReq1.Content.Parts[0].Text != "to agent 1" {
		t.Errorf("expected request to subSess1, got: %v", gotReq1)
	}

	// The subSess1 completes, transitioning to nested innerSeq -> agent2
	ev2, err2, ok := next()
	if !ok || err2 != nil {
		t.Fatalf("expected second event, got ok=%v, err=%v", ok, err2)
	}
	if ev2.Author != "sub_agent_2" {
		t.Fatalf("expected event from sub_agent_2, got %s", ev2.Author)
	}

	// Route to subSess2
	req2 := agent.LiveRequest{Content: genai.NewContentFromText("to agent 2", "")}
	if err := sess.Send(req2); err != nil {
		t.Fatalf("failed to Send to sess: %v", err)
	}
	var gotReq2 agent.LiveRequest
	select {
	case gotReq2 = <-sendChan2:
	case <-ctx.Done():
		t.Fatalf("timeout waiting for request to subSess2: %v", ctx.Err())
	}
	if gotReq2.Content.Parts[0].Text != "to agent 2" {
		t.Errorf("expected request to subSess2, got: %v", gotReq2)
	}

	// Verify that subSess1 is closed
	if !subSess1.closed {
		t.Errorf("expected sub_agent_1 session to be closed after transition")
	}

	// Sequence completes
	_, _, ok = next()
	if ok {
		t.Errorf("expected iterator to be exhausted")
	}

	// Verify subSess2 is closed
	if !subSess2.closed {
		t.Errorf("expected sub_agent_2 session to be closed at the end")
	}
}

// closeSignalingLiveSession unblocks the paired event stream when Close is called.
type closeSignalingLiveSession struct {
	closed    chan struct{}
	closeOnce sync.Once
}

func (s *closeSignalingLiveSession) Send(agent.LiveRequest) error { return nil }

func (s *closeSignalingLiveSession) Close() error {
	s.closeOnce.Do(func() { close(s.closed) })
	return nil
}

func TestSequentialAgent_RunLive_CloseDuringSubAgentRunLive(t *testing.T) {
	subSess := &closeSignalingLiveSession{closed: make(chan struct{})}
	t.Cleanup(func() { _ = subSess.Close() })
	runLiveStarted := make(chan struct{})
	releaseRunLive := make(chan struct{})
	subEventsStarted := make(chan struct{})
	subAgent := &mockLiveAgent{
		Agent: mustAgent(agent.New(agent.Config{Name: "sub_agent"})),
		runLiveFn: func(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			close(runLiveStarted)
			<-releaseRunLive
			return subSess, func(func(*session.Event, error) bool) {
				close(subEventsStarted)
				<-subSess.closed
			}, nil
		},
	}
	r, err := runner.New(runner.Config{
		AppName:           "test_app",
		Agent:             newSequentialAgent(t, []agent.Agent{subAgent}, "pipeline"),
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	liveSess, events, err := r.RunLive(t.Context(), "user_id", "session_id", agent.LiveRunConfig{})
	if err != nil {
		t.Fatal(err)
	}
	eventsDone := make(chan struct{})
	go func() {
		defer close(eventsDone)
		for _, err := range events {
			_ = err
		}
	}()

	select {
	case <-runLiveStarted:
	case <-time.After(time.Second):
		t.Fatal("sub-agent RunLive did not start")
	}
	// The sub-agent has no session yet, so this Close has nothing to close.
	if err := liveSess.Close(); err != nil {
		t.Fatalf("Close() failed: %v", err)
	}
	close(releaseRunLive)

	select {
	case <-eventsDone:
	case <-subEventsStarted:
		t.Fatal("closed sequence started reading the sub-agent session returned after Close")
	case <-time.After(time.Second):
		t.Fatal("live events did not end after Close")
	}
	select {
	case <-subSess.closed:
	default:
		t.Error("sub-agent session returned after Close was left open")
	}
}

// failingLLM fails every call, as a model does on a quota or auth error.
type failingLLM struct {
	calls int
}

func (f *failingLLM) Name() string {
	return "failing-llm"
}

func (*failingLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (f *failingLLM) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		f.calls++
		yield(nil, fmt.Errorf("model unavailable"))
	}
}

func TestSequentialAgentStopsOnSubAgentError(t *testing.T) {
	firstLLM := &failingLLM{}
	first, err := llmagent.New(llmagent.Config{Name: "first", Model: firstLLM})
	if err != nil {
		t.Fatal(err)
	}
	secondLLM := &FakeLLM{id: 1}
	second, err := llmagent.New(llmagent.Config{Name: "second", Model: secondLLM})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "test_app",
		Agent:             newSequentialAgent(t, []agent.Agent{first, second}, "pipeline"),
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}

	// Keep reading after an error, as the run_sse handler and the console
	// launcher do.
	var errs []error
	for _, err := range r.Run(t.Context(), "user_id", "session_id", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			errs = append(errs, err)
		}
	}

	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "model unavailable") {
		t.Errorf("got errors %v, want exactly one from the first agent's model", errs)
	}
	if firstLLM.calls != 1 {
		t.Errorf("first agent's model called %d times, want 1", firstLLM.calls)
	}
	if secondLLM.callCounter != 0 {
		t.Errorf("second agent's model called %d times after the first agent failed, want 0", secondLLM.callCounter)
	}
}

// TestSequentialAgent_RunLive_StopsOnSubAgentError is the live counterpart of
// TestSequentialAgentStopsOnSubAgentError: a sub-agent whose live stream yields
// an error ends the sequence, and the next sub-agent is never started.
func TestSequentialAgent_RunLive_StopsOnSubAgentError(t *testing.T) {
	firstSess := &dummyLiveSession{sendChan: make(chan agent.LiveRequest, 1)}
	first := &mockLiveAgent{
		Agent: mustAgent(agent.New(agent.Config{Name: "first"})),
		runLiveFn: func(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			return firstSess, func(yield func(*session.Event, error) bool) {
				yield(nil, fmt.Errorf("live connection failed"))
			}, nil
		},
	}
	secondStarted := false
	second := &mockLiveAgent{
		Agent: mustAgent(agent.New(agent.Config{Name: "second"})),
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			secondStarted = true
			return &dummyLiveSession{sendChan: make(chan agent.LiveRequest, 1)}, func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = "second"
				yield(ev, nil)
			}, nil
		},
	}

	seqAgent, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{Name: "pipeline", SubAgents: []agent.Agent{first, second}},
	})
	if err != nil {
		t.Fatal(err)
	}
	liveAgent, ok := seqAgent.(interface {
		RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error)
	})
	if !ok {
		t.Fatal("sequential agent does not implement RunLive")
	}
	_, seqIter, err := liveAgent.RunLive(&mockInvocationContext{agent: seqAgent, invocationID: "inv", ctx: t.Context()})
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}

	// Keep reading after an error, as the runner does.
	var errs []error
	var authors []string
	for ev, err := range seqIter {
		if err != nil {
			errs = append(errs, err)
			continue
		}
		authors = append(authors, ev.Author)
	}

	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "live connection failed") {
		t.Errorf("got errors %v, want exactly one from the first sub-agent", errs)
	}
	if secondStarted {
		t.Errorf("second sub-agent was started after the first one failed; events from: %v", authors)
	}
	if !firstSess.closed {
		t.Error("first sub-agent's live session was not closed after its error")
	}
}

// TestSequentialAgent_RunWithoutSessionOrFunctionResponse checks that an
// ordinary turn does not read the session to look for a resume target.
func TestSequentialAgent_RunWithoutSessionOrFunctionResponse(t *testing.T) {
	ran := false
	sub, err := agent.New(agent.Config{Name: "sub", Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
		return func(func(*session.Event, error) bool) { ran = true }
	}})
	if err != nil {
		t.Fatal(err)
	}
	root, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{sub}}})
	if err != nil {
		t.Fatal(err)
	}
	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: root})
	for _, err := range root.Run(ctx) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if !ran {
		t.Error("sub-agent did not run")
	}
}

func TestSequentialAgent_FindAgentReturnsSequentialAgent(t *testing.T) {
	child := newCustomAgent(t, 0)
	seq := newSequentialAgent(t, []agent.Agent{child}, "seq")
	llmParent, err := llmagent.New(llmagent.Config{Name: "llm_parent", SubAgents: []agent.Agent{seq}})
	if err != nil {
		t.Fatal(err)
	}
	baseParent, err := agent.New(agent.Config{Name: "base_parent", SubAgents: []agent.Agent{seq}})
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name       string
		root       agent.Agent
		targetName string
		want       agent.Agent
	}{
		{name: "own name", root: seq, targetName: "seq", want: seq},
		{name: "through llm agent parent", root: llmParent, targetName: "seq", want: seq},
		{name: "through base agent parent", root: baseParent, targetName: "seq", want: seq},
		{name: "sub-agent", root: seq, targetName: "custom_agent_0", want: child},
		{name: "unknown name", root: seq, targetName: "unknown", want: nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.root.FindAgent(tc.targetName); got != tc.want {
				t.Errorf("FindAgent(%q) = %T(%p), want %T(%p)", tc.targetName, got, got, tc.want, tc.want)
			}
		})
	}
}

type singleCallLLM struct {
	model.LLM
	call  *genai.FunctionCall
	calls int
}

func (m *singleCallLLM) Name() string { return "single-call-llm" }

func (m *singleCallLLM) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.calls++
		if m.calls == 1 {
			yield(&model.LLMResponse{
				Content: &genai.Content{
					Role:  genai.RoleModel,
					Parts: []*genai.Part{{FunctionCall: m.call}},
				},
			}, nil)
			return
		}
		yield(&model.LLMResponse{
			Content: genai.NewContentFromText("first done", genai.RoleModel),
		}, nil)
	}
}

type streamingStep struct {
	resp *model.LLMResponse
	err  error
}

type streamingLLM struct {
	model.LLM
	steps []streamingStep
}

func (m *streamingLLM) Name() string { return "streaming-llm" }

func (m *streamingLLM) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		for _, step := range m.steps {
			if !yield(step.resp, step.err) {
				return
			}
		}
	}
}

func TestSequentialAgentStopsOnSubAgentPause(t *testing.T) {
	t.Run("tool confirmation pauses sequence and answer goes only to caller", func(t *testing.T) {
		askTool, err := functiontool.New(functiontool.Config{
			Name:                "ask_approval",
			Description:         "requires approval",
			RequireConfirmation: true,
		}, func(agent.Context, struct{}) (map[string]any, error) {
			return map[string]any{"ok": true}, nil
		})
		if err != nil {
			t.Fatal(err)
		}
		firstLLM := &singleCallLLM{call: &genai.FunctionCall{ID: "call-1", Name: "ask_approval", Args: map[string]any{}}}
		first, err := llmagent.New(llmagent.Config{
			Name:  "first",
			Model: firstLLM,
			Tools: []tool.Tool{askTool},
		})
		if err != nil {
			t.Fatal(err)
		}
		secondLLM := &FakeLLM{id: 1}
		second, err := llmagent.New(llmagent.Config{Name: "second", Model: secondLLM})
		if err != nil {
			t.Fatal(err)
		}
		r, err := runner.New(runner.Config{
			AppName:           "test_app",
			Agent:             newSequentialAgent(t, []agent.Agent{first, second}, "pipeline"),
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatal(err)
		}

		var confID string
		for ev, err := range r.Run(t.Context(), "user_id", "session_id", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run() unexpected error: %v", err)
			}
			if ev != nil && ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p.FunctionCall != nil && p.FunctionCall.Name == toolconfirmation.FunctionCallName {
						confID = p.FunctionCall.ID
					}
				}
			}
		}
		if confID == "" {
			t.Fatal("first turn did not emit adk_request_confirmation")
		}
		if firstLLM.calls != 1 {
			t.Errorf("first agent's model called %d times, want 1", firstLLM.calls)
		}
		if secondLLM.callCounter != 0 {
			t.Fatalf("second agent's model called %d times before approval, want 0", secondLLM.callCounter)
		}

		approval := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
				ID:       confID,
				Name:     toolconfirmation.FunctionCallName,
				Response: map[string]any{"confirmed": true},
			}}},
		}
		for _, err := range r.Run(t.Context(), "user_id", "session_id", approval, agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("resume Run() unexpected error: %v", err)
			}
		}
		if firstLLM.calls != 2 {
			t.Errorf("first agent's model called %d times after approval, want 2", firstLLM.calls)
		}
		if secondLLM.callCounter != 0 {
			t.Errorf("second agent's model called %d times after approval, want 0", secondLLM.callCounter)
		}
	})

	t.Run("credential request stops sequence and skips after-agent callbacks", func(t *testing.T) {
		authCfg := &toolauth.Config{
			AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"},
		}
		authTool, err := functiontool.New(functiontool.Config{
			Name:        "need_auth",
			Description: "requests a credential",
		}, func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			cred, err := authflow.GetAuthResponse(ctx, authCfg)
			if err != nil {
				return nil, err
			}
			if cred == nil {
				if err := authflow.RequestCredential(ctx, authCfg); err != nil {
					return nil, err
				}
				return map[string]any{"status": "pending"}, nil
			}
			return map[string]any{"status": "authenticated"}, nil
		})
		if err != nil {
			t.Fatal(err)
		}
		afterAgentRan := false
		firstLLM := &singleCallLLM{call: &genai.FunctionCall{ID: "call-auth", Name: "need_auth", Args: map[string]any{}}}
		first, err := llmagent.New(llmagent.Config{
			Name:  "first",
			Model: firstLLM,
			Tools: []tool.Tool{authTool},
			AfterAgentCallbacks: []agent.AfterAgentCallback{
				func(agent.Context) (*genai.Content, error) {
					afterAgentRan = true
					return nil, nil
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		secondLLM := &FakeLLM{id: 1}
		second, err := llmagent.New(llmagent.Config{Name: "second", Model: secondLLM})
		if err != nil {
			t.Fatal(err)
		}
		r, err := runner.New(runner.Config{
			AppName:           "test_app",
			Agent:             newSequentialAgent(t, []agent.Agent{first, second}, "pipeline"),
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatal(err)
		}

		var credCallID string
		var credResp map[string]any
		for ev, err := range r.Run(t.Context(), "user_id", "session_id", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run() unexpected error: %v", err)
			}
			if ev != nil && ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p.FunctionCall != nil && p.FunctionCall.Name == toolauth.RequestCredentialFunctionCallName {
						credCallID = p.FunctionCall.ID
						cfgArg, _ := p.FunctionCall.Args["authConfig"].(map[string]any)
						credResp = map[string]any{
							"authScheme": cfgArg["authScheme"],
							"exchangedAuthCredential": map[string]any{
								"authType": toolauth.CredentialTypeHTTP,
								"http": map[string]any{
									"scheme":      "bearer",
									"credentials": map[string]any{"token": "tok-1"},
								},
							},
						}
					}
				}
			}
		}
		if credCallID == "" {
			t.Fatal("first turn did not emit adk_request_credential")
		}
		if afterAgentRan {
			t.Error("first agent's AfterAgentCallback ran after EndInvocation")
		}
		if secondLLM.callCounter != 0 {
			t.Fatalf("second agent's model called %d times before sign-in, want 0", secondLLM.callCounter)
		}

		credAnswer := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
				ID:       credCallID,
				Name:     toolauth.RequestCredentialFunctionCallName,
				Response: credResp,
			}}},
		}
		for _, err := range r.Run(t.Context(), "user_id", "session_id", credAnswer, agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("resume Run() unexpected error: %v", err)
			}
		}
		if !afterAgentRan {
			t.Error("first agent's AfterAgentCallback did not run after sign-in completed first")
		}
		if secondLLM.callCounter != 0 {
			t.Errorf("second agent's model called %d times after sign-in, want 0", secondLLM.callCounter)
		}
	})

	longRunningCall := func() *genai.Content {
		return &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{{
				FunctionCall: &genai.FunctionCall{
					ID:   "call-1",
					Name: "wait_for_user",
					Args: map[string]any{},
				},
			}},
		}
	}

	streamingTests := []struct {
		name              string
		steps             []streamingStep
		afterModel        []llmagent.AfterModelCallback
		onModelError      []llmagent.OnModelErrorCallback
		wantSecondCalls   int
		wantToolCalls     int
		wantNoPersistedLR bool
	}{
		{
			name: "partial streaming long-running chunk replaced by AfterModelCallback does not pause",
			steps: []streamingStep{
				{resp: &model.LLMResponse{Partial: true, Content: longRunningCall()}},
				{resp: &model.LLMResponse{Partial: false, Content: longRunningCall()}},
			},
			afterModel: []llmagent.AfterModelCallback{
				func(_ agent.Context, resp *model.LLMResponse, _ error) (*model.LLMResponse, error) {
					if resp != nil && !resp.Partial {
						return &model.LLMResponse{
							Content: genai.NewContentFromText("replaced", genai.RoleModel),
						}, nil
					}
					return nil, nil
				},
			},
			wantSecondCalls:   1,
			wantNoPersistedLR: true,
		},
		{
			name: "partial streaming long-running chunk recovered by OnModelErrorCallback does not pause",
			steps: []streamingStep{
				{resp: &model.LLMResponse{Partial: true, Content: longRunningCall()}},
				{err: errors.New("stream interrupted")},
			},
			onModelError: []llmagent.OnModelErrorCallback{
				func(agent.Context, *model.LLMRequest, error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("fallback", genai.RoleModel),
					}, nil
				},
			},
			wantSecondCalls:   1,
			wantNoPersistedLR: true,
		},
		{
			name: "streaming long-running call without replacement still pauses",
			steps: []streamingStep{
				{resp: &model.LLMResponse{Partial: true, Content: longRunningCall()}},
				{resp: &model.LLMResponse{Partial: false, Content: longRunningCall()}},
			},
			wantSecondCalls: 0,
			wantToolCalls:   1,
		},
	}

	for _, tc := range streamingTests {
		t.Run(tc.name, func(t *testing.T) {
			toolCalls := 0
			waitTool, err := functiontool.New(functiontool.Config{
				Name:          "wait_for_user",
				Description:   "long-running tool",
				IsLongRunning: true,
			}, func(agent.Context, struct{}) (map[string]any, error) {
				toolCalls++
				return nil, nil
			})
			if err != nil {
				t.Fatal(err)
			}
			first, err := llmagent.New(llmagent.Config{
				Name:                  "first",
				Model:                 &streamingLLM{steps: tc.steps},
				Tools:                 []tool.Tool{waitTool},
				AfterModelCallbacks:   tc.afterModel,
				OnModelErrorCallbacks: tc.onModelError,
			})
			if err != nil {
				t.Fatal(err)
			}
			secondLLM := &FakeLLM{id: 1}
			second, err := llmagent.New(llmagent.Config{Name: "second", Model: secondLLM})
			if err != nil {
				t.Fatal(err)
			}
			sessSvc := session.InMemoryService()
			r, err := runner.New(runner.Config{
				AppName:           "test_app",
				Agent:             newSequentialAgent(t, []agent.Agent{first, second}, "pipeline"),
				SessionService:    sessSvc,
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			sawPartialLongRunning := false
			for ev, err := range r.Run(t.Context(), "user_id", "session_id", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{
				StreamingMode: agent.StreamingModeSSE,
			}) {
				if err != nil {
					t.Fatalf("Run() unexpected error: %v", err)
				}
				if ev != nil && ev.Partial && slices.Contains(ev.LongRunningToolIDs, "call-1") {
					sawPartialLongRunning = true
				}
			}
			if !sawPartialLongRunning {
				t.Fatal("expected streaming partial event with LongRunningToolIDs")
			}
			if toolCalls != tc.wantToolCalls {
				t.Errorf("wait_for_user tool called %d times, want %d", toolCalls, tc.wantToolCalls)
			}
			if secondLLM.callCounter != tc.wantSecondCalls {
				t.Errorf("second agent's model called %d times, want %d", secondLLM.callCounter, tc.wantSecondCalls)
			}
			if tc.wantNoPersistedLR {
				gotSess, err := sessSvc.Get(t.Context(), &session.GetRequest{
					AppName:   "test_app",
					UserID:    "user_id",
					SessionID: "session_id",
				})
				if err != nil {
					t.Fatal(err)
				}
				for ev := range gotSess.Session.Events().All() {
					if len(ev.LongRunningToolIDs) > 0 {
						t.Errorf("persisted session event has unexpected LongRunningToolIDs: %v", ev.LongRunningToolIDs)
					}
				}
			}
		})
	}
}
