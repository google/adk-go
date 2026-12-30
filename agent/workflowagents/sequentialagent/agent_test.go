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
	"fmt"
	"iter"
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
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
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

func (m *mockInvocationContext) WithContext(ctx context.Context) agent.InvocationContext {
	cp := *m
	cp.ctx = ctx
	return &cp
}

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

	var seenOverlay1, seenOverlay2 llminternal.LiveOverlay
	var hasOverlay1, hasOverlay2 bool
	wrapCapture := func(inner agent.Agent, dst *llminternal.LiveOverlay, has *bool) agent.Agent {
		state := llminternal.Reveal(inner.(llminternal.Agent))
		return &mockLiveAgent{
			Agent: mustAgent(agent.New(agent.Config{Name: inner.Name() + "_wrap", SubAgents: []agent.Agent{inner}})),
			runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				*dst, *has = llminternal.LiveOverlayFor(ctx, state)
				return &dummyLiveSession{sendChan: make(chan agent.LiveRequest, 1)}, func(func(*session.Event, error) bool) {}, nil
			},
		}
	}

	seqAgent, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name: "seq_agent",
			SubAgents: []agent.Agent{
				wrapCapture(subAgent1, &seenOverlay1, &hasOverlay1),
				wrapCapture(subAgent2, &seenOverlay2, &hasOverlay2),
			},
		},
	})
	if err != nil {
		t.Fatalf("failed to create sequential agent: %v", err)
	}

	invCtx := &mockInvocationContext{
		agent:        seqAgent,
		invocationID: "test_id",
		ctx:          t.Context(),
	}

	liveAgent, ok := seqAgent.(interface {
		RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error)
	})
	if !ok {
		t.Fatalf("sequential agent does not implement RunLive")
	}

	_, seqIter, err := liveAgent.RunLive(invCtx)
	if err != nil {
		t.Fatalf("RunLive() error = %v", err)
	}
	for _, err := range seqIter {
		if err != nil {
			t.Fatalf("RunLive iter error = %v", err)
		}
	}

	// Both sub-agents must receive the task_completed overlay on their invocation context.
	for i, tc := range []struct {
		has bool
		ov  llminternal.LiveOverlay
	}{
		{has: hasOverlay1, ov: seenOverlay1},
		{has: hasOverlay2, ov: seenOverlay2},
	} {
		if !tc.has {
			t.Errorf("sub-agent %d did not receive a LiveOverlay", i+1)
			continue
		}
		if len(tc.ov.Tools) != 1 || tc.ov.Tools[0].Name() != "task_completed" {
			t.Errorf("sub-agent %d overlay tools = %v, want [task_completed]", i+1, tc.ov.Tools)
		}
		if !strings.Contains(tc.ov.InstructionSuffix, "task_completed") {
			t.Errorf("sub-agent %d overlay InstructionSuffix = %q, want task_completed guidance", i+1, tc.ov.InstructionSuffix)
		}
	}

	// Shared sub-agent State must NOT be mutated by RunLive.
	for i, sub := range []agent.Agent{subAgent1, subAgent2} {
		state := llminternal.Reveal(sub.(llminternal.Agent))
		for _, tl := range state.Tools {
			if tl.Name() == "task_completed" {
				t.Errorf("sub-agent %d shared State.Tools was mutated with task_completed", i+1)
			}
		}
	}
}

func TestSequentialAgent_RunLive_NestedSequentialInjection(t *testing.T) {
	subAgentA := newCustomAgent(t, 1)
	subAgentB := newCustomAgent(t, 2)

	var seenOverlayB llminternal.LiveOverlay
	var hasOverlayB bool
	stateB := llminternal.Reveal(subAgentB.(llminternal.Agent))
	wrappedB := &mockLiveAgent{
		Agent: mustAgent(agent.New(agent.Config{Name: "wrap_b", SubAgents: []agent.Agent{subAgentB}})),
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			seenOverlayB, hasOverlayB = llminternal.LiveOverlayFor(ctx, stateB)
			return &dummyLiveSession{sendChan: make(chan agent.LiveRequest, 1)}, func(func(*session.Event, error) bool) {}, nil
		},
	}

	innerSeq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "inner_seq",
			SubAgents: []agent.Agent{wrappedB},
		},
	})
	if err != nil {
		t.Fatalf("failed to create inner sequential agent: %v", err)
	}

	wrappedA := &mockLiveAgent{
		Agent: mustAgent(agent.New(agent.Config{Name: "wrap_a", SubAgents: []agent.Agent{subAgentA}})),
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			return &dummyLiveSession{sendChan: make(chan agent.LiveRequest, 1)}, func(func(*session.Event, error) bool) {}, nil
		},
	}

	outerSeq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "outer_seq",
			SubAgents: []agent.Agent{wrappedA, innerSeq},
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

	_, seqIter, err := liveAgent.RunLive(invCtx)
	if err != nil {
		t.Fatalf("RunLive() error = %v", err)
	}
	for _, err := range seqIter {
		if err != nil {
			t.Fatalf("RunLive iter error = %v", err)
		}
	}

	if !hasOverlayB || len(seenOverlayB.Tools) != 1 || seenOverlayB.Tools[0].Name() != "task_completed" {
		t.Errorf("nested sub-agent B overlay = (%v, %+v), want task_completed overlay", hasOverlayB, seenOverlayB)
	}
	for _, tl := range stateB.Tools {
		if tl.Name() == "task_completed" {
			t.Errorf("nested sub-agent B shared State.Tools was mutated with task_completed")
		}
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

	var hasOverlayB bool
	stateB := llminternal.Reveal(subAgentB.(llminternal.Agent))
	wrappedA := &mockLiveAgent{
		Agent: mustAgent(agent.New(agent.Config{Name: "wrap_a", SubAgents: []agent.Agent{subAgentA}})),
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			_, hasOverlayB = llminternal.LiveOverlayFor(ctx, stateB)
			return &dummyLiveSession{sendChan: make(chan agent.LiveRequest, 1)}, func(func(*session.Event, error) bool) {}, nil
		},
	}

	outerSeq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "outer_seq",
			SubAgents: []agent.Agent{wrappedA, nonLiveComposite},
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

	_, seqIter, err := liveAgent.RunLive(invCtx)
	if err != nil {
		t.Fatalf("RunLive() error = %v", err)
	}
	var nonLiveErr error
	for _, iterErr := range seqIter {
		if iterErr != nil {
			nonLiveErr = iterErr
		}
	}
	if nonLiveErr == nil {
		t.Error("RunLive() with non-live composite yielded no error, want error")
	}

	if hasOverlayB {
		t.Errorf("nested sub-agent B inside non-live composite must not receive a LiveOverlay")
	}
	for _, tl := range stateB.Tools {
		if tl.Name() == "task_completed" {
			t.Errorf("nested sub-agent B inside non-live composite must not have task_completed tool injected")
		}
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
