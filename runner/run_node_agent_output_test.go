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
	"errors"
	"fmt"
	"iter"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/agent/workflowagents/loopagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/workflowinternal"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// taggedAgent embeds agent.Agent alongside a non-comparable field so interface
// equality cannot compare it directly and promoted Run rebinds ctx.Agent() to
// the underlying agent.
type taggedAgent struct {
	agent.Agent
	tags []string
}

// foreignICDecorator is an out-of-module InvocationContext wrapper used to
// verify owner propagation works through a decorated context.
type foreignICDecorator struct {
	agent.InvocationContext
}

func newLeafWorkflowAgent(t *testing.T, name, value string) agent.Agent {
	t.Helper()
	leaf := workflow.NewFunctionNode("leaf", func(_ agent.Context, _ any) (string, error) {
		return value, nil
	}, workflow.NodeConfig{})
	wf, err := workflowagent.New(workflowagent.Config{
		Name:  name,
		Edges: workflow.Chain(workflow.Start, leaf),
	})
	if err != nil {
		t.Fatalf("workflowagent.New(%q): %v", name, err)
	}
	return wf
}

func newAskerNode(interruptID string) workflow.Node {
	return workflow.NewDynamicNode("asker",
		func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
			ev := workflow.NewRequestInputEvent(ctx, session.RequestInput{
				InterruptID: interruptID,
				Message:     "confirm?",
			})
			if err := emit(ev); err != nil {
				return nil, err
			}
			return nil, workflow.ErrNodeInterrupted
		}, workflow.NodeConfig{RerunOnResume: new(false)})
}

func newAskerLeafWorkflowAgent(t *testing.T, name string) agent.Agent {
	t.Helper()
	leaf := workflow.NewFunctionNode("leaf", func(_ agent.Context, in any) (string, error) {
		return fmt.Sprintf("LEAF(%v)", in), nil
	}, workflow.NodeConfig{})
	wf, err := workflowagent.New(workflowagent.Config{
		Name:  name,
		Edges: workflow.Chain(workflow.Start, newAskerNode("ask-1"), leaf),
	})
	if err != nil {
		t.Fatalf("workflowagent.New(%q): %v", name, err)
	}
	return wf
}

func newOutputEmittingAgent(t *testing.T, name, output string) agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{
		Name: name,
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = name
				ev.Output = output
				ev.Content = genai.NewContentFromText(output, genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New(%q): %v", name, err)
	}
	return a
}

func newTopDispatchingRunner(t *testing.T, childNode workflow.Node) (*runner.Runner, *any) {
	t.Helper()
	var got any
	dispatch := workflow.NewDynamicNode("dispatch",
		func(ctx agent.Context, _ any, _ func(*session.Event) error) (any, error) {
			out, err := workflow.RunNode[any](ctx, childNode, ctx.UserContent())
			if err != nil {
				return nil, err
			}
			got = out
			return out, nil
		}, workflow.NodeConfig{})
	top, err := workflowagent.New(workflowagent.Config{
		Name:  "top",
		Edges: workflow.Chain(workflow.Start, dispatch),
	})
	if err != nil {
		t.Fatalf("workflowagent.New(top): %v", err)
	}
	r, err := runner.New(runner.Config{
		Agent:             top,
		SessionService:    session.InMemoryService(),
		AppName:           "app",
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	return r, &got
}

func runTopDispatchingNode(t *testing.T, childNode workflow.Node) any {
	t.Helper()
	r, got := newTopDispatchingRunner(t, childNode)
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("runner.Run: %v", err)
		}
	}
	return *got
}

func runTopDispatchingAgent(t *testing.T, child agent.Agent) any {
	t.Helper()
	childNode, err := workflow.NewAgentNode(child, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("NewAgentNode(%q): %v", child.Name(), err)
	}
	return runTopDispatchingNode(t, childNode)
}

func TestRunNode_AgentNodeChildOutput(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		build func(t *testing.T) agent.Agent
		want  any
	}{
		{
			name: "workflow_agent_fresh_run",
			build: func(t *testing.T) agent.Agent {
				return newLeafWorkflowAgent(t, "sub", "LEAF")
			},
			want: "LEAF",
		},
		{
			name: "workflow_agent_direct_Workflow_RunNode",
			build: func(t *testing.T) agent.Agent {
				leaf := workflow.NewFunctionNode("leaf", func(_ agent.Context, _ any) (string, error) {
					return "LEAF", nil
				}, workflow.NodeConfig{})
				w, err := workflow.New("sub", workflow.Chain(workflow.Start, leaf))
				if err != nil {
					t.Fatalf("workflow.New: %v", err)
				}
				custom, err := agent.New(agent.Config{
					Name: "sub",
					Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return w.RunNode(agent.Promote(ctx), nil)
					},
				})
				if err != nil {
					t.Fatalf("agent.New: %v", err)
				}
				return custom
			},
			want: "LEAF",
		},
		{
			name: "workflow_agent_embedded_wrapper",
			build: func(t *testing.T) agent.Agent {
				return taggedAgent{Agent: newLeafWorkflowAgent(t, "sub", "LEAF"), tags: []string{"wrapped"}}
			},
			want: "LEAF",
		},
		{
			name: "nested_workflow_agent_as_terminal_node",
			build: func(t *testing.T) agent.Agent {
				inner := newLeafWorkflowAgent(t, "inner", "LEAF")
				innerNode, err := workflow.NewAgentNode(inner, workflow.NodeConfig{})
				if err != nil {
					t.Fatalf("NewAgentNode(inner): %v", err)
				}
				sub, err := workflowagent.New(workflowagent.Config{
					Name:  "sub",
					Edges: workflow.Chain(workflow.Start, innerNode),
				})
				if err != nil {
					t.Fatalf("workflowagent.New(sub): %v", err)
				}
				return sub
			},
			want: "LEAF",
		},
		{
			name: "delegated_WithUseAsOutput_workflow_agent",
			build: func(t *testing.T) agent.Agent {
				inner := newLeafWorkflowAgent(t, "inner", "LEAF")
				innerNode, err := workflow.NewAgentNode(inner, workflow.NodeConfig{})
				if err != nil {
					t.Fatalf("NewAgentNode(inner): %v", err)
				}
				relay := workflow.NewDynamicNode("relay",
					func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
						return workflow.RunNode[any](ctx, innerNode, in, workflow.WithUseAsOutput())
					}, workflow.NodeConfig{})
				sub, err := workflowagent.New(workflowagent.Config{
					Name:  "sub",
					Edges: workflow.Chain(workflow.Start, relay),
				})
				if err != nil {
					t.Fatalf("workflowagent.New(sub): %v", err)
				}
				return sub
			},
			want: "LEAF",
		},
		{
			name: "cached_WithUseAsOutput_dynamic_terminal_node",
			build: func(t *testing.T) agent.Agent {
				step := workflow.NewFunctionNode("step", func(_ agent.Context, _ any) (string, error) {
					return "DELEGATED", nil
				}, workflow.NodeConfig{})
				relay := workflow.NewDynamicNode("relay",
					func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
						if _, err := workflow.RunNode[any](ctx, step, in, workflow.WithRunID("k1")); err != nil {
							return nil, err
						}
						return workflow.RunNode[any](ctx, step, in, workflow.WithRunID("k1"), workflow.WithUseAsOutput())
					}, workflow.NodeConfig{})
				sub, err := workflowagent.New(workflowagent.Config{
					Name:  "sub",
					Edges: workflow.Chain(workflow.Start, relay),
				})
				if err != nil {
					t.Fatalf("workflowagent.New(sub): %v", err)
				}
				return sub
			},
			want: "DELEGATED",
		},
		{
			name: "custom_workflow_agent_with_ic_decorator_returns_output",
			build: func(t *testing.T) agent.Agent {
				leaf := workflow.NewFunctionNode("leaf", func(_ agent.Context, _ any) (string, error) {
					return "LEAF", nil
				}, workflow.NodeConfig{})
				w, err := workflow.New("sub", workflow.Chain(workflow.Start, leaf))
				if err != nil {
					t.Fatalf("workflow.New: %v", err)
				}
				custom, err := agent.New(agent.Config{
					Name: "sub",
					Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return w.Run(&foreignICDecorator{InvocationContext: ctx})
					},
				})
				if err != nil {
					t.Fatalf("agent.New: %v", err)
				}
				return custom
			},
			want: "LEAF",
		},
		{
			name: "negative_same_name_inner_workflow_discarded",
			build: func(t *testing.T) agent.Agent {
				inner := newLeafWorkflowAgent(t, "sub", "INNER")
				innerNode, err := workflow.NewAgentNode(inner, workflow.NodeConfig{})
				if err != nil {
					t.Fatalf("NewAgentNode(inner): %v", err)
				}
				body := workflow.NewDynamicNode("body",
					func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
						if _, err := workflow.RunNode[any](ctx, innerNode, in); err != nil {
							return nil, err
						}
						return nil, nil
					}, workflow.NodeConfig{})
				sub, err := workflowagent.New(workflowagent.Config{
					Name:  "sub",
					Edges: workflow.Chain(workflow.Start, body),
				})
				if err != nil {
					t.Fatalf("workflowagent.New(sub): %v", err)
				}
				return sub
			},
			want: nil,
		},
		{
			name: "negative_direct_inner_workflow_run_discarded",
			build: func(t *testing.T) agent.Agent {
				inner := newLeafWorkflowAgent(t, "sub", "INNER")
				body := workflow.NewDynamicNode("body",
					func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
						for ev, err := range inner.Run(ctx) {
							if err != nil {
								return nil, err
							}
							if err := emit(ev); err != nil {
								return nil, err
							}
						}
						return nil, nil
					}, workflow.NodeConfig{})
				sub, err := workflowagent.New(workflowagent.Config{
					Name:  "sub",
					Edges: workflow.Chain(workflow.Start, body),
				})
				if err != nil {
					t.Fatalf("workflowagent.New(sub): %v", err)
				}
				return sub
			},
			want: nil,
		},
		{
			name: "negative_inner_raw_workflow_discarded",
			build: func(t *testing.T) agent.Agent {
				innerLeaf := workflow.NewFunctionNode("inner_leaf", func(_ agent.Context, _ any) (string, error) {
					return "INNER_RAW", nil
				}, workflow.NodeConfig{})
				innerW, err := workflow.New("inner_raw", workflow.Chain(workflow.Start, innerLeaf))
				if err != nil {
					t.Fatalf("workflow.New(inner_raw): %v", err)
				}
				body := workflow.NewDynamicNode("body",
					func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
						// ctx.Agent() is still sub here; clearing agentNodeOwnerKey on
						// first take keeps this inner workflow from claiming sub's owner.
						for ev, err := range innerW.Run(ctx) {
							if err != nil {
								return nil, err
							}
							if err := emit(ev); err != nil {
								return nil, err
							}
						}
						return nil, nil
					}, workflow.NodeConfig{})
				sub, err := workflowagent.New(workflowagent.Config{
					Name:  "sub",
					Edges: workflow.Chain(workflow.Start, body),
				})
				if err != nil {
					t.Fatalf("workflowagent.New(sub): %v", err)
				}
				return sub
			},
			want: nil,
		},
		{
			name: "negative_direct_unnamed_workflow_run_discarded",
			build: func(t *testing.T) agent.Agent {
				innerLeaf := workflow.NewFunctionNode("inner_leaf", func(_ agent.Context, _ any) (string, error) {
					return "INNER_UNNAMED", nil
				}, workflow.NodeConfig{})
				innerW, err := workflow.New("", workflow.Chain(workflow.Start, innerLeaf))
				if err != nil {
					t.Fatalf("workflow.New(unnamed): %v", err)
				}
				body := workflow.NewDynamicNode("body",
					func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
						for ev, err := range innerW.Run(ctx) {
							if err != nil {
								return nil, err
							}
							if err := emit(ev); err != nil {
								return nil, err
							}
						}
						return nil, nil
					}, workflow.NodeConfig{})
				sub, err := workflowagent.New(workflowagent.Config{
					Name:  "sub",
					Edges: workflow.Chain(workflow.Start, body),
				})
				if err != nil {
					t.Fatalf("workflowagent.New(sub): %v", err)
				}
				return sub
			},
			want: nil,
		},
		{
			name: "negative_stale_owner_does_not_leak_through_non_matching_workflow_and_non_terminal_reentry",
			build: func(t *testing.T) agent.Agent {
				leaf := workflow.NewFunctionNode("leaf", func(_ agent.Context, _ any) (string, error) {
					return "LEAKED", nil
				}, workflow.NodeConfig{})
				reentryW, err := workflow.New("reentry", workflow.Chain(workflow.Start, leaf))
				if err != nil {
					t.Fatalf("workflow.New(reentry): %v", err)
				}
				var innerWF agent.Agent
				entered := false
				customOuter, err := agent.New(agent.Config{
					Name: "custom_outer",
					Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
						if !entered {
							entered = true
							return innerWF.Run(ctx)
						}
						return reentryW.Run(ctx)
					},
				})
				if err != nil {
					t.Fatalf("agent.New(custom_outer): %v", err)
				}
				reentryNode, err := workflow.NewAgentNode(customOuter, workflow.NodeConfig{})
				if err != nil {
					t.Fatalf("NewAgentNode(customOuter): %v", err)
				}
				tail := workflow.NewDynamicNode("tail",
					func(_ agent.Context, _ any, _ func(*session.Event) error) (any, error) {
						return nil, nil
					}, workflow.NodeConfig{})
				innerWF, err = workflowagent.New(workflowagent.Config{
					Name:  "inner_wf",
					Edges: workflow.Chain(workflow.Start, reentryNode, tail),
				})
				if err != nil {
					t.Fatalf("workflowagent.New(inner_wf): %v", err)
				}
				return customOuter
			},
			want: nil,
		},
		{
			name: "composite_sequential_wrapping_workflow_returns_nil",
			build: func(t *testing.T) agent.Agent {
				wf := newLeafWorkflowAgent(t, "wf", "LEAF")
				seq, err := sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{Name: "seq", SubAgents: []agent.Agent{wf}},
				})
				if err != nil {
					t.Fatalf("sequentialagent.New: %v", err)
				}
				return seq
			},
			want: nil,
		},
		{
			name: "composite_sequential_wrapping_custom_output_agent_returns_nil",
			build: func(t *testing.T) agent.Agent {
				child := newOutputEmittingAgent(t, "foreign", "FOREIGN")
				seq, err := sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{Name: "seq", SubAgents: []agent.Agent{child}},
				})
				if err != nil {
					t.Fatalf("sequentialagent.New: %v", err)
				}
				return seq
			},
			want: nil,
		},
		{
			name: "composite_loop_wrapping_workflow_returns_nil",
			build: func(t *testing.T) agent.Agent {
				wf := newLeafWorkflowAgent(t, "wf", "LEAF")
				loop, err := loopagent.New(loopagent.Config{
					AgentConfig:   agent.Config{Name: "loop", SubAgents: []agent.Agent{wf}},
					MaxIterations: 1,
				})
				if err != nil {
					t.Fatalf("loopagent.New: %v", err)
				}
				return loop
			},
			want: nil,
		},
		{
			name: "composite_parallel_wrapping_workflow_returns_nil",
			build: func(t *testing.T) agent.Agent {
				wf := newLeafWorkflowAgent(t, "wf", "LEAF")
				par, err := parallelagent.New(parallelagent.Config{
					AgentConfig: agent.Config{Name: "par", SubAgents: []agent.Agent{wf}},
				})
				if err != nil {
					t.Fatalf("parallelagent.New: %v", err)
				}
				return par
			},
			want: nil,
		},
		{
			name: "chat_agent_transfer_to_workflow_returns_nil",
			build: func(t *testing.T) agent.Agent {
				wf := newLeafWorkflowAgent(t, "wf", "LEAF")
				transferFC := &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{
					FunctionCall: &genai.FunctionCall{
						ID:   "tr-wf",
						Name: "transfer_to_agent",
						Args: map[string]any{"agent_name": "wf"},
					},
				}}}
				chat, err := llmagent.New(llmagent.Config{
					Name:      "chat",
					Model:     &scriptedModel{responses: []*genai.Content{transferFC, genai.NewContentFromText("done", genai.RoleModel)}},
					Mode:      llmagent.ModeChat,
					SubAgents: []agent.Agent{wf},
				})
				if err != nil {
					t.Fatalf("llmagent.New: %v", err)
				}
				return chat
			},
			want: nil,
		},
		{
			name: "task_agent_transfer_to_custom_output_agent_returns_nil",
			build: func(t *testing.T) agent.Agent {
				foreign := newOutputEmittingAgent(t, "foreign", "FOREIGN")
				transferFC := &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{
					FunctionCall: &genai.FunctionCall{
						ID:   "tr-foreign",
						Name: "transfer_to_agent",
						Args: map[string]any{"agent_name": "foreign"},
					},
				}}}
				task, err := llmagent.New(llmagent.Config{
					Name:      "outer",
					Model:     &scriptedModel{responses: []*genai.Content{transferFC}},
					Mode:      llmagent.ModeTask,
					SubAgents: []agent.Agent{foreign},
				})
				if err != nil {
					t.Fatalf("llmagent.New: %v", err)
				}
				return task
			},
			want: nil,
		},
		{
			name: "static_terminal_composite_agent_node_in_workflow_returns_nil",
			build: func(t *testing.T) agent.Agent {
				foreign := newOutputEmittingAgent(t, "foreign", "FOREIGN")
				seq, err := sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{Name: "seq", SubAgents: []agent.Agent{foreign}},
				})
				if err != nil {
					t.Fatalf("sequentialagent.New: %v", err)
				}
				seqNode, err := workflow.NewAgentNode(seq, workflow.NodeConfig{})
				if err != nil {
					t.Fatalf("NewAgentNode(seq): %v", err)
				}
				sub, err := workflowagent.New(workflowagent.Config{
					Name:  "sub",
					Edges: workflow.Chain(workflow.Start, seqNode),
				})
				if err != nil {
					t.Fatalf("workflowagent.New(sub): %v", err)
				}
				return sub
			},
			want: nil,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := runTopDispatchingAgent(t, tc.build(t)); got != tc.want {
				t.Errorf("RunNode(AgentNode(...)) = %v, want %v", got, tc.want)
			}
		})
	}

	t.Run("negative_direct_unnamed_workflow_inside_dynamic_run_node_discarded", func(t *testing.T) {
		t.Parallel()
		innerLeaf := workflow.NewFunctionNode("inner_leaf", func(_ agent.Context, _ any) (string, error) {
			return "INNER_UNNAMED", nil
		}, workflow.NodeConfig{})
		innerW, err := workflow.New("", workflow.Chain(workflow.Start, innerLeaf))
		if err != nil {
			t.Fatalf("workflow.New(unnamed): %v", err)
		}
		body := workflow.NewDynamicNode("body",
			func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
				for ev, err := range innerW.Run(ctx) {
					if err != nil {
						return nil, err
					}
					if err := emit(ev); err != nil {
						return nil, err
					}
				}
				return nil, nil
			}, workflow.NodeConfig{})
		if got := runTopDispatchingNode(t, body); got != nil {
			t.Errorf("RunNode(body calling unnamed workflow.Run) = %v, want nil", got)
		}
	})
}

func TestRunNode_AgentNodeChildOutput_AfterResume(t *testing.T) {
	t.Parallel()

	sub := newAskerLeafWorkflowAgent(t, "sub")
	runResumeAndCheck(t, sub, "LEAF(yes)")
}

func TestRunNode_AgentNodeChildOutput_AfterNestedResume(t *testing.T) {
	t.Parallel()

	t.Run("asker_before_terminal_workflow_agent_node", func(t *testing.T) {
		t.Parallel()
		innerLeaf := workflow.NewFunctionNode("leaf", func(_ agent.Context, in any) (string, error) {
			return fmt.Sprintf("LEAF(%v)", in), nil
		}, workflow.NodeConfig{})
		innerWF, err := workflowagent.New(workflowagent.Config{
			Name:  "inner",
			Edges: workflow.Chain(workflow.Start, innerLeaf),
		})
		if err != nil {
			t.Fatalf("workflowagent.New(inner): %v", err)
		}
		innerNode, err := workflow.NewAgentNode(innerWF, workflow.NodeConfig{})
		if err != nil {
			t.Fatalf("NewAgentNode(inner): %v", err)
		}
		outer, err := workflowagent.New(workflowagent.Config{
			Name:  "outer",
			Edges: workflow.Chain(workflow.Start, newAskerNode("ask-1"), innerNode),
		})
		if err != nil {
			t.Fatalf("workflowagent.New(outer): %v", err)
		}
		runResumeAndCheck(t, outer, "LEAF(yes)")
	})

	t.Run("terminal_agent_node_asks_and_reruns_workflow_on_resume", func(t *testing.T) {
		t.Parallel()
		var answered any
		innerLeaf := workflow.NewFunctionNode("leaf", func(_ agent.Context, _ any) (string, error) {
			return fmt.Sprintf("LEAF(%v)", answered), nil
		}, workflow.NodeConfig{})
		innerW, err := workflow.New("inner", workflow.Chain(workflow.Start, innerLeaf))
		if err != nil {
			t.Fatalf("workflow.New(inner): %v", err)
		}
		askerAgent, err := agent.New(agent.Config{
			Name: "inner_asker",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				for ev := range ctx.Session().Events().All() {
					if ev == nil || ev.Content == nil {
						continue
					}
					for _, p := range ev.Content.Parts {
						if p != nil && p.FunctionResponse != nil && p.FunctionResponse.ID == "ask-1" {
							answered = p.FunctionResponse.Response["response"]
						}
					}
				}
				if answered == nil {
					return func(yield func(*session.Event, error) bool) {
						yield(workflow.NewRequestInputEvent(ctx, session.RequestInput{
							InterruptID: "ask-1",
							Message:     "confirm?",
						}), nil)
					}
				}
				return innerW.Run(ctx)
			},
		})
		if err != nil {
			t.Fatalf("agent.New(inner_asker): %v", err)
		}
		askerNode, err := workflow.NewAgentNode(askerAgent, workflow.NodeConfig{RerunOnResume: new(true)})
		if err != nil {
			t.Fatalf("NewAgentNode(inner_asker): %v", err)
		}
		outer, err := workflowagent.New(workflowagent.Config{
			Name:  "outer",
			Edges: workflow.Chain(workflow.Start, askerNode),
		})
		if err != nil {
			t.Fatalf("workflowagent.New(outer): %v", err)
		}
		runResumeAndCheck(t, outer, "LEAF(yes)")
	})

	t.Run("negative_direct_inner_workflow_run_discarded_after_resume", func(t *testing.T) {
		t.Parallel()
		inner := newAskerLeafWorkflowAgent(t, "inner")
		body := workflow.NewDynamicNode("body",
			func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
				interrupted := false
				for ev, err := range inner.Run(ctx) {
					if err != nil {
						return nil, err
					}
					if ev != nil && ev.RequestedInput != nil {
						interrupted = true
					}
					if err := emit(ev); err != nil {
						return nil, err
					}
				}
				if interrupted {
					return nil, workflow.ErrNodeInterrupted
				}
				return nil, nil
			}, workflow.NodeConfig{RerunOnResume: new(true)})
		runResumeAndCheckNode(t, body, nil)
	})

	t.Run("negative_direct_inner_raw_workflow_resume_discarded", func(t *testing.T) {
		t.Parallel()
		innerLeaf := workflow.NewFunctionNode("leaf", func(_ agent.Context, in any) (string, error) {
			return fmt.Sprintf("LEAF(%v)", in), nil
		}, workflow.NodeConfig{})
		innerW, err := workflow.New("inner_raw", workflow.Chain(workflow.Start, newAskerNode("ask-1"), innerLeaf))
		if err != nil {
			t.Fatalf("workflow.New(inner_raw): %v", err)
		}
		body := workflow.NewDynamicNode("body",
			func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
				state, err := innerW.ReconstructRunState(ctx.Session(), ctx.InvocationID())
				if err != nil {
					return nil, err
				}
				var events iter.Seq2[*session.Event, error]
				if state != nil {
					events = innerW.Resume(ctx, state, map[string]any{"ask-1": "yes"})
				} else {
					events = innerW.Run(ctx)
				}
				interrupted := false
				for ev, err := range events {
					if err != nil {
						return nil, err
					}
					if ev != nil && ev.RequestedInput != nil {
						interrupted = true
					}
					if err := emit(ev); err != nil {
						return nil, err
					}
				}
				if interrupted {
					return nil, workflow.ErrNodeInterrupted
				}
				return nil, nil
			}, workflow.NodeConfig{RerunOnResume: new(true)})
		sub, err := workflowagent.New(workflowagent.Config{
			Name:  "sub",
			Edges: workflow.Chain(workflow.Start, body),
		})
		if err != nil {
			t.Fatalf("workflowagent.New(sub): %v", err)
		}
		runResumeAndCheck(t, sub, nil)
	})

	t.Run("foreign_unattributed_output_does_not_poison_retry_cache", func(t *testing.T) {
		t.Parallel()
		runs := 0
		foreign, err := agent.New(agent.Config{
			Name: "foreign",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					runs++
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "foreign"
					ev.Output = "FOREIGN"
					ev.Content = genai.NewContentFromText("FOREIGN", genai.RoleModel)
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New(foreign): %v", err)
		}
		seq, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{Name: "seq", SubAgents: []agent.Agent{foreign}},
		})
		if err != nil {
			t.Fatalf("sequentialagent.New: %v", err)
		}
		seqNode, err := workflow.NewAgentNode(seq, workflow.NodeConfig{})
		if err != nil {
			t.Fatalf("NewAgentNode(seq): %v", err)
		}

		attempts := 0
		var attempt2Out any
		dispatch := workflow.NewDynamicNode("dispatch",
			func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
				attempts++
				out, err := workflow.RunNode[any](ctx, seqNode, in, workflow.WithRunID("stable"))
				if err != nil {
					return nil, err
				}
				if attempts == 1 {
					return nil, errors.New("retry dispatch")
				}
				attempt2Out = out
				return out, nil
			}, workflow.NodeConfig{RetryConfig: &workflow.RetryConfig{MaxAttempts: 2}})
		top, err := workflowagent.New(workflowagent.Config{
			Name:  "top",
			Edges: workflow.Chain(workflow.Start, dispatch),
		})
		if err != nil {
			t.Fatalf("workflowagent.New(top): %v", err)
		}
		r, err := runner.New(runner.Config{
			Agent:             top,
			SessionService:    session.InMemoryService(),
			AppName:           "app",
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("runner.Run: %v", err)
			}
		}
		if attempt2Out != nil {
			t.Errorf("attempt 2 RunNode(WithRunID(stable)) = %v, want nil (foreign output poisoned rehydration cache)", attempt2Out)
		}
		if runs != 2 {
			t.Errorf("foreign agent runs = %d, want 2 (cached foreign output skipped re-run)", runs)
		}
	})

	t.Run("negative_direct_inner_raw_workflow_resume_inside_dynamic_run_node_discarded", func(t *testing.T) {
		t.Parallel()
		innerLeaf := workflow.NewFunctionNode("leaf", func(_ agent.Context, in any) (string, error) {
			return fmt.Sprintf("LEAF(%v)", in), nil
		}, workflow.NodeConfig{})
		innerW, err := workflow.New("inner_raw", workflow.Chain(workflow.Start, newAskerNode("ask-1"), innerLeaf))
		if err != nil {
			t.Fatalf("workflow.New(inner_raw): %v", err)
		}
		body := workflow.NewDynamicNode("body",
			func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
				state, err := innerW.ReconstructRunState(ctx.Session(), ctx.InvocationID())
				if err != nil {
					return nil, err
				}
				var events iter.Seq2[*session.Event, error]
				if state != nil {
					events = innerW.Resume(ctx, state, map[string]any{"ask-1": "yes"})
				} else {
					events = innerW.Run(ctx)
				}
				interrupted := false
				for ev, err := range events {
					if err != nil {
						return nil, err
					}
					if ev != nil && ev.RequestedInput != nil {
						interrupted = true
					}
					if err := emit(ev); err != nil {
						return nil, err
					}
				}
				if interrupted {
					return nil, workflow.ErrNodeInterrupted
				}
				return nil, nil
			}, workflow.NodeConfig{RerunOnResume: new(true)})
		runResumeAndCheckNode(t, body, nil)
	})

	t.Run("foreign_output_on_pause_event_invalidates_retry_cache", func(t *testing.T) {
		t.Parallel()
		runs := 0
		outer, err := agent.New(agent.Config{
			Name: "outer",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					runs++
					if runs == 1 {
						partial := session.NewEvent(ctx, ctx.InvocationID())
						partial.Author = "outer"
						partial.Output = "PARTIAL"
						partial.Content = genai.NewContentFromText("PARTIAL", genai.RoleModel)
						if !yield(partial, nil) {
							return
						}
						pause := session.NewEvent(ctx, ctx.InvocationID())
						pause.Author = "sub"
						pause.Output = "SUB_OUT"
						pause.RequestedInput = &session.RequestInput{
							InterruptID: "ask-1",
							Message:     "confirm?",
						}
						pause.Content = genai.NewContentFromText("SUB_OUT", genai.RoleModel)
						yield(pause, nil)
						return
					}
					finalEv := session.NewEvent(ctx, ctx.InvocationID())
					finalEv.Author = "outer"
					finalEv.Output = "FINAL"
					finalEv.Content = genai.NewContentFromText("FINAL", genai.RoleModel)
					yield(finalEv, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New(outer): %v", err)
		}
		outerNode, err := workflow.NewAgentNode(outer, workflow.NodeConfig{})
		if err != nil {
			t.Fatalf("NewAgentNode(outer): %v", err)
		}

		attempts := 0
		var attempt2Out any
		dispatch := workflow.NewDynamicNode("dispatch",
			func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
				attempts++
				out, err := workflow.RunNode[any](ctx, outerNode, in, workflow.WithRunID("stable"))
				if err != nil {
					if attempts == 1 && errors.Is(err, workflow.ErrNodeInterrupted) {
						return nil, errors.New("retry after foreign pause")
					}
					return nil, err
				}
				attempt2Out = out
				return out, nil
			}, workflow.NodeConfig{RetryConfig: &workflow.RetryConfig{MaxAttempts: 2}})
		top, err := workflowagent.New(workflowagent.Config{
			Name:  "top",
			Edges: workflow.Chain(workflow.Start, dispatch),
		})
		if err != nil {
			t.Fatalf("workflowagent.New(top): %v", err)
		}
		r, err := runner.New(runner.Config{
			Agent:             top,
			SessionService:    session.InMemoryService(),
			AppName:           "app",
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("runner.Run: %v", err)
			}
		}
		if attempt2Out != "FINAL" {
			t.Errorf("attempt 2 RunNode(WithRunID(stable)) = %v, want %q (foreign pause event failed to invalidate partial cache)", attempt2Out, "FINAL")
		}
		if runs != 2 {
			t.Errorf("outer agent runs = %d, want 2 (stale partial output served from cache)", runs)
		}
	})
}

func TestStaticAgentNode_ForeignOutputDoesNotTriggerMultipleOutputs(t *testing.T) {
	t.Parallel()

	inner, err := agent.New(agent.Config{
		Name: "inner",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				// Non-final event with Output (mirroring a nested task agent's
				// finish_task success FR forwarded through transfer_to_agent).
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = "inner"
				ev.Output = map[string]any{"result": "FROM INNER"}
				ev.Content = &genai.Content{
					Role: genai.RoleUser,
					Parts: []*genai.Part{{
						FunctionResponse: &genai.FunctionResponse{
							ID:       "ft-inner",
							Name:     workflowinternal.FinishTaskToolName,
							Response: map[string]any{"result": workflowinternal.FinishTaskSuccessResult},
						},
					}},
				}
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New(inner): %v", err)
	}

	transferFC := &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{
		FunctionCall: &genai.FunctionCall{
			ID:   "tr-inner",
			Name: "transfer_to_agent",
			Args: map[string]any{"agent_name": "inner"},
		},
	}}}

	outer, err := llmagent.New(llmagent.Config{
		Name:      "outer",
		Model:     &scriptedModel{responses: []*genai.Content{transferFC, genai.NewContentFromText("FROM OUTER", genai.RoleModel)}},
		Mode:      llmagent.ModeSingleTurn,
		SubAgents: []agent.Agent{inner},
	})
	if err != nil {
		t.Fatalf("llmagent.New(outer): %v", err)
	}
	outerNode, err := workflow.NewAgentNode(outer, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("NewAgentNode(outer): %v", err)
	}
	var consumerInput any
	consumer := workflow.NewFunctionNode("consumer", func(_ agent.Context, in any) (string, error) {
		consumerInput = in
		return "DONE", nil
	}, workflow.NodeConfig{})
	wf, err := workflowagent.New(workflowagent.Config{
		Name:  "wf",
		Edges: workflow.Chain(workflow.Start, outerNode, consumer),
	})
	if err != nil {
		t.Fatalf("workflowagent.New(wf): %v", err)
	}
	r, err := runner.New(runner.Config{
		Agent:             wf,
		SessionService:    session.InMemoryService(),
		AppName:           "app",
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("runner.Run: %v", err)
		}
	}
	if consumerInput != "FROM OUTER" {
		t.Errorf("consumer input = %#v, want %q", consumerInput, "FROM OUTER")
	}
}

func runResumeAndCheck(t *testing.T, child agent.Agent, want any) {
	t.Helper()
	childNode, err := workflow.NewAgentNode(child, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("NewAgentNode(%q): %v", child.Name(), err)
	}
	runResumeAndCheckNode(t, childNode, want)
}

func runResumeAndCheckNode(t *testing.T, childNode workflow.Node, want any) {
	t.Helper()
	r, got := newTopDispatchingRunner(t, childNode)

	// Turn 1: pauses on RequestInput.
	sawInterrupt := false
	for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("turn 1 runner.Run: %v", err)
		}
		if ev != nil && len(ev.LongRunningToolIDs) > 0 {
			sawInterrupt = true
		}
	}
	if !sawInterrupt {
		t.Fatal("turn 1 did not pause on RequestInput")
	}

	// Turn 2: answer the interrupt and verify RunNode returns the expected output.
	reply := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{{
			FunctionResponse: &genai.FunctionResponse{
				ID:       "ask-1",
				Name:     workflow.WorkflowInputFunctionCallName,
				Response: map[string]any{"response": "yes"},
			},
		}},
	}
	for _, err := range r.Run(t.Context(), "u", "s", reply, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("turn 2 runner.Run: %v", err)
		}
	}
	if *got != want {
		t.Errorf("after resume RunNode(%q) = %v, want %v", childNode.Name(), *got, want)
	}
}
