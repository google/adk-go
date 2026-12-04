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
	"iter"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/agenttool"
	"google.golang.org/adk/v2/workflow"
)

func TestAgentTool_RequestedInputPendingAndAnswered(t *testing.T) {
	t.Run("workflow_request_input_unanswered_resets_skip_summarization", func(t *testing.T) {
		askNode := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
			return workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{
				InterruptID: "ask_1",
				Message:     "Approve?",
			})
		}, workflow.NodeConfig{})
		wf, err := workflowagent.New(workflowagent.Config{
			Name:  "approval_workflow",
			Edges: []workflow.Edge{{From: workflow.Start, To: askNode}},
		})
		if err != nil {
			t.Fatalf("workflowagent.New() error = %v", err)
		}

		tl := agenttool.New(wf, &agenttool.Config{SkipSummarization: true}).(runnableAgentTool)
		res, actions, _, runErr := runToolInParentRunner(t, tl)
		if actions.SkipSummarization {
			t.Error("SkipSummarization = true, want false on unresolved RequestInput")
		}
		if res != nil {
			t.Errorf("Run() result = %v, want nil", res)
		}
		const wantSub = "unresolved long-running tool calls [ask_1]"
		if runErr == nil || !strings.Contains(runErr.Error(), wantSub) {
			t.Fatalf("Run() error = %v, want substring %q", runErr, wantSub)
		}
	})

	t.Run("bare_requested_input_unanswered_resets_skip_summarization", func(t *testing.T) {
		child, err := agent.New(agent.Config{
			Name: "custom_asker",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "custom_asker"
					ev.RequestedInput = &session.RequestInput{
						InterruptID: "ask_1",
						Message:     "Approve?",
					}
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}

		tl := agenttool.New(child, &agenttool.Config{SkipSummarization: true}).(runnableAgentTool)
		res, actions, _, runErr := runToolInParentRunner(t, tl)
		if actions.SkipSummarization {
			t.Error("SkipSummarization = true, want false on unresolved bare RequestedInput")
		}
		if res != nil {
			t.Errorf("Run() result = %v, want nil", res)
		}
		const wantSub = "unresolved long-running tool calls [ask_1]"
		if runErr == nil || !strings.Contains(runErr.Error(), wantSub) {
			t.Fatalf("Run() error = %v, want substring %q", runErr, wantSub)
		}
	})

	t.Run("bare_requested_input_answered_by_subsequent_function_response", func(t *testing.T) {
		child, err := agent.New(agent.Config{
			Name: "custom_asker",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					ev1 := session.NewEvent(ctx, ctx.InvocationID())
					ev1.Author = "custom_asker"
					ev1.RequestedInput = &session.RequestInput{
						InterruptID: "ask_1",
						Message:     "Approve?",
					}
					if !yield(ev1, nil) {
						return
					}

					ev2 := session.NewEvent(ctx, ctx.InvocationID())
					ev2.Author = "custom_asker"
					ev2.Content = &genai.Content{
						Role: genai.RoleUser,
						Parts: []*genai.Part{{
							FunctionResponse: &genai.FunctionResponse{
								ID:       "ask_1",
								Name:     workflow.WorkflowInputFunctionCallName,
								Response: map[string]any{"approved": true},
							},
						}},
					}
					if !yield(ev2, nil) {
						return
					}

					ev3 := session.NewEvent(ctx, ctx.InvocationID())
					ev3.Author = "custom_asker"
					ev3.Content = genai.NewContentFromText("approved and done", genai.RoleModel)
					yield(ev3, nil)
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
		if diff := cmp.Diff(map[string]any{"result": "approved and done"}, res); diff != "" {
			t.Errorf("Run() result diff (-want +got):\n%s", diff)
		}
	})

	t.Run("bare_requested_input_answered_in_same_event", func(t *testing.T) {
		child, err := agent.New(agent.Config{
			Name: "custom_asker",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "custom_asker"
					ev.RequestedInput = &session.RequestInput{InterruptID: "ask_1"}
					ev.Content = &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{
							{
								FunctionResponse: &genai.FunctionResponse{
									ID:       "ask_1",
									Name:     workflow.WorkflowInputFunctionCallName,
									Response: map[string]any{"approved": true},
								},
							},
							{Text: "inline approved"},
						},
					}
					yield(ev, nil)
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
		if diff := cmp.Diff(map[string]any{"result": "inline approved"}, res); diff != "" {
			t.Errorf("Run() result diff (-want +got):\n%s", diff)
		}
	})

	t.Run("partial_or_empty_interrupt_id_ignored", func(t *testing.T) {
		child, err := agent.New(agent.Config{
			Name: "custom_asker",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					partialEv := session.NewEvent(ctx, ctx.InvocationID())
					partialEv.Author = "custom_asker"
					partialEv.Partial = true
					partialEv.RequestedInput = &session.RequestInput{InterruptID: "partial_ask"}
					if !yield(partialEv, nil) {
						return
					}

					finalEv := session.NewEvent(ctx, ctx.InvocationID())
					finalEv.Author = "custom_asker"
					finalEv.RequestedInput = &session.RequestInput{InterruptID: "", Message: "note"}
					finalEv.Content = genai.NewContentFromText("clean finish", genai.RoleModel)
					yield(finalEv, nil)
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
		if diff := cmp.Diff(map[string]any{"result": "clean finish"}, res); diff != "" {
			t.Errorf("Run() result diff (-want +got):\n%s", diff)
		}
	})
}
