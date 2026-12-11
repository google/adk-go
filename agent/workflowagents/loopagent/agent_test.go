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

package loopagent_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/loopagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

func TestNewLoopAgent(t *testing.T) {
	type args struct {
		maxIterations uint
		subAgents     []agent.Agent
	}

	tests := []struct {
		name       string
		args       args
		wantEvents []*session.Event
		wantErr    bool
	}{
		{
			name: "infinite loop",
			args: args{
				maxIterations: 0,
				subAgents:     []agent.Agent{newCustomAgent(t, 0)},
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
					Actions: session.EventActions{},
				},
			},
		},
		{
			name: "loop agent with max iterations",
			args: args{
				maxIterations: 1,
				subAgents:     []agent.Agent{newCustomAgent(t, 0)},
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
					Actions: session.EventActions{},
				},
			},
		},
		{
			name: "loop agent with max iterations and 2 sub agents",
			args: args{
				maxIterations: 1,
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
					Actions: session.EventActions{},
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
					Actions: session.EventActions{},
				},
			},
		},
		{
			name: "loop with escalate function returns summarization",
			args: args{
				maxIterations: 2,
				subAgents:     []agent.Agent{newLmmAgentWithFunctionCall(t, 0, false), newCustomAgent(t, 1)},
			},
			wantEvents: []*session.Event{
				{
					Author: "custom_agent_0",
					LLMResponse: model.LLMResponse{
						Content: genai.NewContentFromFunctionCall("exampleFunction", make(map[string]any), genai.RoleModel),
					},
					Actions: session.EventActions{
						StateDelta:    map[string]any{},
						ArtifactDelta: map[string]int64{},
					},
				},
				{
					Author: "custom_agent_0",
					LLMResponse: model.LLMResponse{
						Content: genai.NewContentFromFunctionResponse("exampleFunction", make(map[string]any), genai.RoleUser),
					},
					Actions: session.EventActions{
						Escalate:      true,
						StateDelta:    map[string]any{},
						ArtifactDelta: map[string]int64{},
					},
				},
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
			},
		},
		{
			name: "loop with escalate function returns summarization",
			args: args{
				maxIterations: 2,
				subAgents:     []agent.Agent{newLmmAgentWithFunctionCall(t, 0, true), newCustomAgent(t, 1)},
			},
			wantEvents: []*session.Event{
				{
					Author: "custom_agent_0",
					LLMResponse: model.LLMResponse{
						Content: genai.NewContentFromFunctionCall("exampleFunction", make(map[string]any), genai.RoleModel),
					},
					Actions: session.EventActions{
						StateDelta:    map[string]any{},
						ArtifactDelta: map[string]int64{},
					},
				},
				{
					Author: "custom_agent_0",
					LLMResponse: model.LLMResponse{
						Content: genai.NewContentFromFunctionResponse("exampleFunction", make(map[string]any), genai.RoleUser),
					},
					Actions: session.EventActions{
						Escalate:          true,
						SkipSummarization: true,
						StateDelta:        map[string]any{},
						ArtifactDelta:     map[string]int64{},
					},
				},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()

			loopAgent, err := loopagent.New(loopagent.Config{
				MaxIterations: tt.args.maxIterations,
				AgentConfig: agent.Config{
					Name:      "test_agent",
					SubAgents: tt.args.subAgents,
				},
			})
			if (err != nil) != tt.wantErr {
				t.Errorf("NewLoopAgent() error = %v, wantErr %v", err, tt.wantErr)
				return
			}

			var gotEvents []*session.Event

			sessionService := session.InMemoryService()

			agentRunner, err := runner.New(runner.Config{
				AppName:        "test_app",
				Agent:          loopAgent,
				SessionService: sessionService,
			})
			if err != nil {
				t.Fatal(err)
			}

			_, err = sessionService.Create(ctx, &session.CreateRequest{
				AppName:   "test_app",
				UserID:    "user_id",
				SessionID: "session_id",
			})
			if err != nil {
				t.Fatal(err)
			}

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

			ignoreFields := []cmp.Option{
				cmpopts.IgnoreFields(session.Event{}, "ID", "InvocationID", "Timestamp"),
				cmpopts.IgnoreFields(genai.FunctionCall{}, "ID"),
				cmpopts.IgnoreFields(genai.FunctionResponse{}, "ID"),
			}

			for i, gotEvent := range gotEvents {
				tt.wantEvents[i].Timestamp = gotEvent.Timestamp
				if diff := cmp.Diff(tt.wantEvents[i], gotEvent, ignoreFields...); diff != "" {
					t.Errorf("event[%v] mismatch (-want +got):\n%s", i, diff)
				}
			}
		})
	}
}

func newCustomAgent(t *testing.T, id int) agent.Agent {
	t.Helper()

	customAgent := &customAgent{
		id: id,
	}

	a, err := agent.New(agent.Config{
		Name: fmt.Sprintf("custom_agent_%v", id),
		Run:  customAgent.Run,
	})
	if err != nil {
		t.Fatal(err)
	}

	return a
}

// TODO: create test util allowing to create custom agents, agent trees for
type customAgent struct {
	id          int
	callCounter int
}

func (a *customAgent) Run(agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		a.callCounter++

		yield(&session.Event{
			LLMResponse: model.LLMResponse{
				Content: genai.NewContentFromText(fmt.Sprintf("hello %v", a.id), genai.RoleModel),
			},
		}, nil)
	}
}

type EmptyArgs struct{}

func exampleFunctionThatEscalates(ctx agent.Context, myArgs EmptyArgs) (map[string]string, error) {
	ctx.Actions().Escalate = true
	ctx.Actions().SkipSummarization = false
	return map[string]string{}, nil
}

func exampleFunctionThatEscalatesAndSkips(ctx agent.Context, myArgs EmptyArgs) (map[string]string, error) {
	ctx.Actions().Escalate = true
	ctx.Actions().SkipSummarization = true
	return map[string]string{}, nil
}

func newLmmAgentWithFunctionCall(t *testing.T, id int, skipSummarization bool) agent.Agent {
	t.Helper()

	exampleFunction := exampleFunctionThatEscalates
	if skipSummarization {
		exampleFunction = exampleFunctionThatEscalatesAndSkips
	}

	exampleFunctionThatEscalatesTool, err := functiontool.New(functiontool.Config{
		Name:        "exampleFunction",
		Description: "Call this function to escalate\n",
	}, exampleFunction)
	if err != nil {
		t.Fatalf("error creating exampleFunction tool: %s", err)
	}

	customAgent, err := llmagent.New(llmagent.Config{
		Name:  fmt.Sprintf("custom_agent_%v", id),
		Model: &FakeLLM{id: id, callCounter: 0, skipSummarization: skipSummarization},
		Tools: []tool.Tool{exampleFunctionThatEscalatesTool},
	})
	if err != nil {
		t.Fatal(err)
	}

	return customAgent
}

// FakeLLM is a mock implementation of model.LLM for testing.
type FakeLLM struct {
	id                int
	callCounter       int
	skipSummarization bool
}

func (f *FakeLLM) Name() string {
	return "fake-llm"
}

func (*FakeLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (f *FakeLLM) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		f.callCounter++

		if len(req.Contents) == 1 {
			if !yield(&model.LLMResponse{
				Content: genai.NewContentFromFunctionCall("exampleFunction", make(map[string]any), genai.RoleModel),
			}, nil) {
				return
			}
		} else {
			if !yield(&model.LLMResponse{
				Content: genai.NewContentFromText(fmt.Sprintf("hello %v", f.id), genai.RoleModel),
			}, nil) {
				return
			}
		}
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

func TestLoopAgentStopsOnSubAgentError(t *testing.T) {
	llm := &failingLLM{}
	worker, err := llmagent.New(llmagent.Config{Name: "worker", Model: llm})
	if err != nil {
		t.Fatal(err)
	}
	// A sub-agent after the failing one tells "stop now" apart from "finish
	// this pass over the sub-agents, then stop".
	nextLLM := &FakeLLM{id: 1}
	next, err := llmagent.New(llmagent.Config{Name: "next", Model: nextLLM})
	if err != nil {
		t.Fatal(err)
	}
	// No MaxIterations: the loop is meant to end when a sub-agent escalates.
	loopAgent, err := loopagent.New(loopagent.Config{
		AgentConfig: agent.Config{Name: "loop", SubAgents: []agent.Agent{worker, next}},
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{AppName: "test_app", Agent: loopAgent, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}

	// Keep reading after an error, as the run_sse handler and the console
	// launcher do, and stop the test well before an unbounded loop would.
	const maxErrors = 10
	errCount := 0
	for _, err := range r.Run(t.Context(), "user_id", "session_id", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			errCount++
			if errCount == maxErrors {
				break
			}
		}
	}

	if errCount != 1 {
		t.Errorf("got %d errors, want 1: the loop should end on the first sub-agent error", errCount)
	}
	if llm.calls != 1 {
		t.Errorf("model called %d times, want 1", llm.calls)
	}
	if nextLLM.callCounter != 0 {
		t.Errorf("next agent's model called %d times after worker failed, want 0", nextLLM.callCounter)
	}
}

// adk-python's LoopAgent returns immediately when it has no sub-agents
// (loop_agent.py: `if not self.sub_agents: return`). Without MaxIterations the
// Go loop had nothing to escalate, error or count down, so it spun forever.
func TestLoopAgentWithoutSubAgentsEnds(t *testing.T) {
	loopAgent, err := loopagent.New(loopagent.Config{
		AgentConfig: agent.Config{Name: "loop"},
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{AppName: "test_app", Agent: loopAgent, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var (
		events   []*session.Event
		firstErr error
	)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for ev, err := range r.Run(ctx, "user_id", "session_id", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				if firstErr == nil {
					firstErr = err
				}
				continue
			}
			events = append(events, ev)
		}
	}()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		cancel()
		t.Fatal("LoopAgent with no sub-agents and no MaxIterations did not end")
	}
	if firstErr != nil {
		t.Errorf("LoopAgent with no sub-agents returned error %v, want none", firstErr)
	}
	if len(events) != 0 {
		t.Errorf("LoopAgent with no sub-agents yielded %d events, want none", len(events))
	}
}

func TestLoopAgentStopsOnContextCancellation(t *testing.T) {
	// An empty SequentialAgent yields no events, so nothing in the loop body
	// returns control to the consumer. Only the context can end the run.
	empty, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{Name: "empty"},
	})
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name          string
		maxIterations uint
		newContext    func(t *testing.T) context.Context
		wantErr       error
	}{
		{
			name:          "deadline with unlimited iterations",
			maxIterations: 0,
			newContext:    withDeadline,
			wantErr:       context.DeadlineExceeded,
		},
		{
			name:          "deadline with MaxIterations set",
			maxIterations: math.MaxUint,
			newContext:    withDeadline,
			wantErr:       context.DeadlineExceeded,
		},
		{
			name:          "cancel with unlimited iterations",
			maxIterations: 0,
			newContext:    withCancelAfterDelay,
			wantErr:       context.Canceled,
		},
		{
			name:          "cancel with MaxIterations set",
			maxIterations: math.MaxUint,
			newContext:    withCancelAfterDelay,
			wantErr:       context.Canceled,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			loopAgent, err := loopagent.New(loopagent.Config{
				AgentConfig:   agent.Config{Name: "loop", SubAgents: []agent.Agent{empty}},
				MaxIterations: tt.maxIterations,
			})
			if err != nil {
				t.Fatal(err)
			}
			r, err := runner.New(runner.Config{AppName: "test_app", Agent: loopAgent, SessionService: session.InMemoryService(), AutoCreateSession: true})
			if err != nil {
				t.Fatal(err)
			}

			ctx := tt.newContext(t)

			type result struct {
				event *session.Event
				err   error
			}
			done := make(chan []result, 1)
			go func() {
				var got []result
				for event, err := range r.Run(ctx, "user_id", "session_id", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
					got = append(got, result{event, err})
				}
				done <- got
			}()

			select {
			case got := <-done:
				if len(got) == 0 {
					t.Fatal("got no results, want a final context error")
				}
				for i, res := range got[:len(got)-1] {
					if res.err != nil {
						t.Errorf("result %d has error %v before the end, want the context error last", i, res.err)
					}
				}
				if last := got[len(got)-1]; !errors.Is(last.err, tt.wantErr) {
					t.Errorf("last error = %v, want %v", last.err, tt.wantErr)
				}
			case <-time.After(5 * time.Second):
				t.Fatal("loop agent did not stop after its context was canceled")
			}
		})
	}
}

func withDeadline(t *testing.T) context.Context {
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	t.Cleanup(cancel)
	return ctx
}

func withCancelAfterDelay(t *testing.T) context.Context {
	ctx, cancel := context.WithCancel(t.Context())
	timer := time.AfterFunc(50*time.Millisecond, cancel)
	t.Cleanup(func() {
		timer.Stop()
		cancel()
	})
	return ctx
}

type pauseCallLLM struct {
	model.LLM
	calls int
}

func (m *pauseCallLLM) Name() string { return "pause-call-llm" }

func (m *pauseCallLLM) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.calls++
		if m.calls == 1 {
			yield(&model.LLMResponse{
				Content: &genai.Content{
					Role: genai.RoleModel,
					Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							ID:   "call-1",
							Name: "wait_for_user",
							Args: map[string]any{},
						},
					}},
				},
			}, nil)
			return
		}
		yield(&model.LLMResponse{
			Content: genai.NewContentFromText("first done", genai.RoleModel),
		}, nil)
	}
}

func TestLoopAgentStopsOnSubAgentPause(t *testing.T) {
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
	firstLLM := &pauseCallLLM{}
	first, err := llmagent.New(llmagent.Config{
		Name:  "first",
		Model: firstLLM,
		Tools: []tool.Tool{waitTool},
	})
	if err != nil {
		t.Fatal(err)
	}
	secondLLM := &FakeLLM{id: 1}
	second, err := llmagent.New(llmagent.Config{Name: "second", Model: secondLLM})
	if err != nil {
		t.Fatal(err)
	}
	loop, err := loopagent.New(loopagent.Config{
		AgentConfig:   agent.Config{Name: "loop", SubAgents: []agent.Agent{first, second}},
		MaxIterations: 3,
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "test_app",
		Agent:             loop,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}

	for _, err := range r.Run(t.Context(), "user_id", "session_id", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() unexpected error: %v", err)
		}
	}
	if toolCalls != 1 {
		t.Errorf("wait_for_user tool called %d times before pausing, want 1", toolCalls)
	}

	if firstLLM.calls != 1 {
		t.Errorf("first agent's model called %d times, want 1", firstLLM.calls)
	}
	if secondLLM.callCounter != 0 {
		t.Fatalf("second agent's model called %d times before answer, want 0", secondLLM.callCounter)
	}

	answer := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
			ID:       "call-1",
			Name:     "wait_for_user",
			Response: map[string]any{"ok": true},
		}}},
	}
	for _, err := range r.Run(t.Context(), "user_id", "session_id", answer, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("resume Run() unexpected error: %v", err)
		}
	}

	if firstLLM.calls != 2 {
		t.Errorf("first agent's model called %d times after answer, want 2", firstLLM.calls)
	}
	if secondLLM.callCounter != 0 {
		t.Errorf("second agent's model called %d times after answer, want 0", secondLLM.callCounter)
	}
}

type streamingPauseLLM struct {
	model.LLM
	responses []*model.LLMResponse
}

func (m *streamingPauseLLM) Name() string { return "streaming-pause-llm" }

func (m *streamingPauseLLM) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		for _, resp := range m.responses {
			if !yield(resp, nil) {
				return
			}
		}
	}
}

func TestLoopAgentDoesNotPauseOnReplacedPartialChunk(t *testing.T) {
	waitTool, err := functiontool.New(functiontool.Config{
		Name:          "wait_for_user",
		Description:   "long-running tool",
		IsLongRunning: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		return nil, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	callContent := func() *genai.Content {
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
	firstLLM := &streamingPauseLLM{
		responses: []*model.LLMResponse{
			{Partial: true, Content: callContent()},
			{Partial: false, Content: callContent()},
		},
	}
	first, err := llmagent.New(llmagent.Config{
		Name:  "first",
		Model: firstLLM,
		Tools: []tool.Tool{waitTool},
		AfterModelCallbacks: []llmagent.AfterModelCallback{
			func(_ agent.Context, resp *model.LLMResponse, _ error) (*model.LLMResponse, error) {
				if resp != nil && !resp.Partial {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("replaced", genai.RoleModel),
					}, nil
				}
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
	loop, err := loopagent.New(loopagent.Config{
		AgentConfig:   agent.Config{Name: "loop", SubAgents: []agent.Agent{first, second}},
		MaxIterations: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "test_app",
		Agent:             loop,
		SessionService:    session.InMemoryService(),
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
	if secondLLM.callCounter != 1 {
		t.Errorf("second agent's model called %d times, want 1", secondLLM.callCounter)
	}
}
