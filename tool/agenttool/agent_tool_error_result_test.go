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

package agenttool_test

import (
	"errors"
	"iter"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

func newErrorTestAgent(t *testing.T, cfg llmagent.Config) agent.Agent {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q) error = %v", cfg.Name, err)
	}
	return a
}

func TestAgentTool_SubAgentErrorEventResultThroughRunner(t *testing.T) {
	newCustomChild := func(t *testing.T, build func(ctx agent.InvocationContext) []*session.Event) agent.Agent {
		t.Helper()
		child, err := agent.New(agent.Config{
			Name:        "inner_agent",
			Description: "delegated sub-agent",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					for _, ev := range build(ctx) {
						if !yield(ev, nil) {
							return
						}
					}
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}
		return child
	}

	tests := []struct {
		name      string
		makeChild func(t *testing.T) agent.Agent
		wantResp  map[string]any
	}{
		{
			name: "error_only_event",
			makeChild: func(t *testing.T) agent.Agent {
				return newCustomChild(t, func(ctx agent.InvocationContext) []*session.Event {
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "inner_agent"
					ev.ErrorMessage = "A2A request failed: 503"
					return []*session.Event{ev}
				})
			},
			wantResp: map[string]any{"result": "A2A request failed: 503"},
		},
		{
			name: "thought_only_then_error_event",
			makeChild: func(t *testing.T) agent.Agent {
				return newCustomChild(t, func(ctx agent.InvocationContext) []*session.Event {
					ev1 := session.NewEvent(ctx, ctx.InvocationID())
					ev1.Author = "inner_agent"
					ev1.Content = &genai.Content{
						Role:  genai.RoleModel,
						Parts: []*genai.Part{{Text: "thinking", Thought: true}},
					}
					ev2 := session.NewEvent(ctx, ctx.InvocationID())
					ev2.Author = "inner_agent"
					ev2.ErrorMessage = "A2A request failed: 503"
					return []*session.Event{ev1, ev2}
				})
			},
			wantResp: map[string]any{"result": "A2A request failed: 503"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var toolErrorCalls atomic.Int32
			child := tc.makeChild(t)
			parent := newErrorTestAgent(t, llmagent.Config{
				Name:        "root_agent",
				Description: "calling agent",
				Model: &scriptedTurnModel{turns: []*genai.Content{
					callTurn("call_1", "inner_agent", map[string]any{"request": "run"}),
					genai.NewContentFromText("done", genai.RoleModel),
				}},
				Tools: []tool.Tool{agenttool.New(child, nil)},
				OnToolErrorCallbacks: []llmagent.OnToolErrorCallback{
					func(agent.Context, tool.Tool, map[string]any, error) (map[string]any, error) {
						toolErrorCalls.Add(1)
						return nil, nil
					},
				},
			})

			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             parent,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatalf("runner.New() error = %v", err)
			}

			var funcResponses []map[string]any
			for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("Runner.Run() error = %v", err)
				}
				if ev.Content == nil {
					continue
				}
				for _, p := range ev.Content.Parts {
					if p.FunctionResponse != nil && p.FunctionResponse.Name == "inner_agent" {
						funcResponses = append(funcResponses, p.FunctionResponse.Response)
					}
				}
			}

			if got := toolErrorCalls.Load(); got != 0 {
				t.Errorf("OnToolErrorCallbacks count = %d, want 0", got)
			}
			if diff := cmp.Diff([]map[string]any{tc.wantResp}, funcResponses); diff != "" {
				t.Errorf("FunctionResponse payload diff (-want +got):\n%s", diff)
			}
		})
	}
}

func TestAgentTool_SubAgentErrorEventDirectRun(t *testing.T) {
	t.Run("event_sequences", func(t *testing.T) {
		tests := []struct {
			name    string
			events  func(ctx agent.InvocationContext) []*session.Event
			wantRes map[string]any
		}{
			{
				name: "error_only_event",
				events: func(ctx agent.InvocationContext) []*session.Event {
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "child"
					ev.ErrorMessage = "A2A request failed: 503"
					return []*session.Event{ev}
				},
				wantRes: map[string]any{"result": "A2A request failed: 503"},
			},
			{
				name: "multiple_error_events_keeps_latest",
				events: func(ctx agent.InvocationContext) []*session.Event {
					ev1 := session.NewEvent(ctx, ctx.InvocationID())
					ev1.Author = "child"
					ev1.ErrorMessage = "err 1"
					ev2 := session.NewEvent(ctx, ctx.InvocationID())
					ev2.Author = "child"
					ev2.ErrorMessage = "err 2"
					return []*session.Event{ev1, ev2}
				},
				wantRes: map[string]any{"result": "err 2"},
			},
			{
				name: "error_code_only_preserves_earlier_error_message",
				events: func(ctx agent.InvocationContext) []*session.Event {
					ev1 := session.NewEvent(ctx, ctx.InvocationID())
					ev1.Author = "child"
					ev1.ErrorMessage = "first error"
					ev2 := session.NewEvent(ctx, ctx.InvocationID())
					ev2.Author = "child"
					ev2.ErrorCode = "SAFETY"
					return []*session.Event{ev1, ev2}
				},
				wantRes: map[string]any{"result": "first error"},
			},
			{
				name: "error_code_only_then_content_returns_content",
				events: func(ctx agent.InvocationContext) []*session.Event {
					ev1 := session.NewEvent(ctx, ctx.InvocationID())
					ev1.Author = "child"
					ev1.ErrorCode = "UNEXPECTED_TOOL_CALL"
					ev2 := session.NewEvent(ctx, ctx.InvocationID())
					ev2.Author = "child"
					ev2.Content = genai.NewContentFromText("recovered from code", genai.RoleModel)
					return []*session.Event{ev1, ev2}
				},
				wantRes: map[string]any{"result": "recovered from code"},
			},
			{
				name: "transient_error_then_content_returns_content",
				events: func(ctx agent.InvocationContext) []*session.Event {
					ev1 := session.NewEvent(ctx, ctx.InvocationID())
					ev1.Author = "child"
					ev1.ErrorCode = "UNAVAILABLE"
					ev1.ErrorMessage = "transient 503"
					ev2 := session.NewEvent(ctx, ctx.InvocationID())
					ev2.Author = "child"
					ev2.Content = genai.NewContentFromText("recovered answer", genai.RoleModel)
					return []*session.Event{ev1, ev2}
				},
				wantRes: map[string]any{"result": "recovered answer"},
			},
			{
				name: "content_then_contentless_error_returns_content",
				events: func(ctx agent.InvocationContext) []*session.Event {
					ev1 := session.NewEvent(ctx, ctx.InvocationID())
					ev1.Author = "child"
					ev1.Content = genai.NewContentFromText("step1", genai.RoleModel)
					ev2 := session.NewEvent(ctx, ctx.InvocationID())
					ev2.Author = "child"
					ev2.ErrorCode = "BAD_STATE"
					ev2.ErrorMessage = "halted"
					return []*session.Event{ev1, ev2}
				},
				wantRes: map[string]any{"result": "step1"},
			},
			{
				name: "error_message_followed_by_thought_only_content_preserves_error_message",
				events: func(ctx agent.InvocationContext) []*session.Event {
					ev1 := session.NewEvent(ctx, ctx.InvocationID())
					ev1.Author = "child"
					ev1.ErrorMessage = "A2A request failed: 503"
					ev2 := session.NewEvent(ctx, ctx.InvocationID())
					ev2.Author = "child"
					ev2.Content = &genai.Content{
						Role:  genai.RoleModel,
						Parts: []*genai.Part{{Text: "post-error thought", Thought: true}},
					}
					return []*session.Event{ev1, ev2}
				},
				wantRes: map[string]any{"result": "A2A request failed: 503"},
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				child, err := agent.New(agent.Config{
					Name: "child",
					Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return func(yield func(*session.Event, error) bool) {
							for _, ev := range tc.events(ctx) {
								if !yield(ev, nil) {
									return
								}
							}
						}
					},
				})
				if err != nil {
					t.Fatalf("agent.New() error = %v", err)
				}

				tl := agenttool.New(child, nil).(runnableAgentTool)
				res, _, _, runErr := runToolInParentRunner(t, tl)
				if runErr != nil {
					t.Fatalf("Run() error = %v, want nil", runErr)
				}
				if diff := cmp.Diff(tc.wantRes, res); diff != "" {
					t.Errorf("Run() result diff (-want +got):\n%s", diff)
				}
			})
		}
	})

	t.Run("error_code_without_message_and_no_text_returns_latest_code_error", func(t *testing.T) {
		for _, withThought := range []bool{false, true} {
			name := "no_content"
			if withThought {
				name = "thought_only"
			}
			t.Run(name, func(t *testing.T) {
				child, err := agent.New(agent.Config{
					Name: "calculator",
					Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return func(yield func(*session.Event, error) bool) {
							ev1 := session.NewEvent(ctx, ctx.InvocationID())
							ev1.Author = "calculator"
							ev1.ErrorCode = "FIRST_CODE"
							if withThought {
								ev1.Content = &genai.Content{
									Role:  genai.RoleModel,
									Parts: []*genai.Part{{Text: "thinking", Thought: true}},
								}
							}
							if !yield(ev1, nil) {
								return
							}
							ev2 := session.NewEvent(ctx, ctx.InvocationID())
							ev2.Author = "calculator"
							ev2.ErrorCode = "UNEXPECTED_TOOL_CALL"
							yield(ev2, nil)
						}
					},
				})
				if err != nil {
					t.Fatalf("agent.New() error = %v", err)
				}

				tl := agenttool.New(child, nil).(runnableAgentTool)
				res, _, _, runErr := runToolInParentRunner(t, tl)
				if res != nil {
					t.Errorf("Run() result = %v, want nil", res)
				}
				const wantErr = `error from sub-agent "calculator" (code: "UNEXPECTED_TOOL_CALL", message: "")`
				if runErr == nil || runErr.Error() != wantErr {
					t.Fatalf("Run() error = %v, want %q", runErr, wantErr)
				}
			})
		}
	})

	t.Run("iterator_error_aborts_immediately_and_wraps_cause", func(t *testing.T) {
		sentinel := errors.New("nested iterator failed")
		child, err := agent.New(agent.Config{
			Name: "child",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "child"
					ev.ErrorMessage = "earlier event message"
					if !yield(ev, nil) {
						return
					}
					yield(nil, sentinel)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}

		tl := agenttool.New(child, nil).(runnableAgentTool)
		res, _, _, runErr := runToolInParentRunner(t, tl)
		if res != nil {
			t.Errorf("Run() result = %v, want nil", res)
		}
		if !errors.Is(runErr, sentinel) {
			t.Fatalf("Run() error = %v, want errors.Is(..., sentinel)", runErr)
		}
	})
}
