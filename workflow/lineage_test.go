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

package workflow_test

import (
	"context"
	"errors"
	"iter"
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/internal/adkcontext"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

type routedLineageContext struct{ agent.Context }

func (routedLineageContext) Path() string { return "outer@1" }

type decoratedTool struct{ agent.Context }

func (d decoratedTool) WithAgentCancel() (agent.Context, context.CancelFunc) {
	ctx, cancel := d.Context.WithAgentCancel()
	return agent.NewToolContext(ctx, d.FunctionCallID(), d.Actions(), d.ToolConfirmation()), cancel
}

type decoratedCallback struct{ agent.Context }

func (d decoratedCallback) WithAgentCancel() (agent.Context, context.CancelFunc) {
	ctx, cancel := d.Context.WithAgentCancel()
	return agent.NewCallbackContext(ctx, d.Actions()), cancel
}

func TestWorkflowRunLineage(t *testing.T) {
	base := newRunnableNodeContext(t, newWalkAgent(t, "outer"))
	bound, _ := adkcontext.WithNewRunLineage(base)
	ctx := base.WithAgentContext(bound)
	path := "outer@1"
	toolCtx := agent.NewToolContext(ctx.WithDelta(&agent.CommonContextDelta{Path: &path}), "call", nil, nil)
	callbackCtx := agent.NewCallbackContext(ctx, nil)
	outer, ok := agent.RunLineageFromContext(ctx)
	if !ok {
		t.Fatal("missing enclosing lineage")
	}
	for _, tc := range []struct {
		name        string
		ctx         agent.Context
		resume      bool
		rootWrapper bool
		wantTool    bool
		wantPath    string
	}{
		{name: "run_node", ctx: ctx},
		{name: "tool", ctx: toolCtx, wantTool: true, wantPath: path + "/probe@1"},
		{name: "decorated_tool", ctx: decoratedTool{toolCtx}, wantTool: true, wantPath: path + "/probe@1"},
		{name: "resume_decorated_tool", ctx: decoratedTool{toolCtx}, resume: true, wantTool: true, wantPath: path + "/probe@1"},
		{name: "decorator", ctx: routedLineageContext{ctx}, wantPath: path + "/probe@1"},
		{name: "resume", ctx: ctx, resume: true},
		{name: "resume_callback", ctx: callbackCtx, resume: true},
		{name: "decorated_callback", ctx: decoratedCallback{callbackCtx}},
		{name: "resume_decorated_callback", ctx: decoratedCallback{callbackCtx}, resume: true},
		{name: "root_wrapper", ctx: ctx, rootWrapper: true},
		{name: "resume_root_wrapper", ctx: ctx, resume: true, rootWrapper: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got agent.RunLineage
			node := workflow.NewFunctionNode("probe", func(c agent.Context, _ any) (string, error) {
				got, _ = agent.RunLineageFromContext(c)
				if tc.wantPath != "" && c.Path() != tc.wantPath {
					t.Error("binding lineage dropped the caller's workflow path")
				}
				if tc.wantTool && (c.Actions() != toolCtx.Actions() || c.FunctionCallID() != toolCtx.FunctionCallID()) {
					t.Error("binding lineage dropped the tool call or its actions")
				}
				return "done", nil
			}, workflow.NodeConfig{})
			var opts []workflow.Option
			if tc.rootWrapper {
				opts = append(opts, workflow.WithRootWrapper())
			}
			w, err := workflow.New("flow", workflow.Chain(workflow.Start, node), opts...)
			if err != nil {
				t.Fatal(err)
			}
			state := workflow.NewRunState()
			seq := w.RunNode(tc.ctx, nil)
			if tc.resume {
				seq = w.Resume(tc.ctx, state, map[string]any{"request": "answer"})
			}
			var previous agent.RunLineage
			for range 2 {
				// Resume consumes the pending activation on each iteration.
				if tc.resume {
					ns := state.EnsureNode(node.Name())
					ns.Status = workflow.NodePending
					ns.Interrupts = []string{"request"}
				}
				got = agent.RunLineage{}
				for _, err := range seq {
					if err != nil {
						t.Fatal(err)
					}
				}
				if tc.rootWrapper {
					if got != outer {
						t.Fatal("synthetic workflow changed the enclosing lineage")
					}
					continue
				}
				if parent, ok := got.Parent(); !ok || parent != outer || got == previous {
					t.Fatal("each iteration must be a distinct child of the enclosing run")
				}
				previous = got
			}
		})
	}
}

func TestWorkflowRunLineageStaleResume(t *testing.T) {
	node := newWalkAgentNode(t, newWalkAgent(t, "child"))
	w, err := workflow.New("flow", workflow.Chain(workflow.Start, node))
	if err != nil {
		t.Fatal(err)
	}
	// No node is scheduled, so Resume must not ask for a node context.
	ctx := &agent.StrictContextMock{Ctx: t.Context()}
	var got error
	for _, err := range w.Resume(ctx, workflow.NewRunState(), map[string]any{"stale": "answer"}) {
		got = err
	}
	if !errors.Is(got, workflow.ErrNothingToResume) {
		t.Error("stale response did not report ErrNothingToResume")
	}
}

func TestWorkflowAgentRunLineage(t *testing.T) {
	var outer, flow, child agent.RunLineage
	probe := workflow.NewFunctionNode("probe", func(ctx agent.Context, _ any) (string, error) {
		flow, _ = agent.RunLineageFromContext(ctx)
		return "next", nil
	}, workflow.NodeConfig{})
	a, err := agent.New(agent.Config{
		Name: "child",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			child, _ = agent.RunLineageFromContext(ctx)
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	wa, err := workflowagent.New(workflowagent.Config{
		Name:  "flow",
		Edges: workflow.Chain(workflow.Start, probe, newWalkAgentNode(t, a)),
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{func(ctx agent.Context) (*genai.Content, error) {
			outer, _ = agent.RunLineageFromContext(ctx)
			return nil, nil
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range wa.Run(newRunnableNodeContext(t, wa)) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if parent, ok := child.Parent(); !ok || parent != flow {
		t.Error("child agent did not inherit the workflow run")
	}
	if parent, ok := flow.Parent(); !ok || parent != outer {
		t.Error("workflow did not inherit the workflow agent run")
	}
	if _, ok := outer.Parent(); ok || outer == (agent.RunLineage{}) {
		t.Error("workflow agent must be the root")
	}
}

func TestRunNodeLineageConcurrentCallers(t *testing.T) {
	newAgent := func(name string, run func(agent.InvocationContext)) agent.Agent {
		t.Helper()
		a, err := agent.New(agent.Config{
			Name: name,
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				run(ctx)
				return func(func(*session.Event, error) bool) {}
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		return a
	}

	var flow agent.RunLineage
	var workers [2]agent.Agent
	var callers, leaves [2]agent.RunLineage
	var ready sync.WaitGroup
	ready.Add(len(workers))
	for i := range workers {
		leaf := newWalkAgentNode(t, newAgent("leaf", func(ctx agent.InvocationContext) {
			leaves[i], _ = agent.RunLineageFromContext(ctx)
		}))
		workers[i] = newAgent("worker", func(ctx agent.InvocationContext) {
			callers[i], _ = agent.RunLineageFromContext(ctx)
			// Keep both same-named activations open before either dispatches.
			ready.Done()
			ready.Wait()
			if _, err := workflow.RunNode[any](agent.Promote(ctx), leaf, nil); err != nil {
				t.Error(err)
			}
		})
	}
	node := workflow.NewDynamicNode("dispatch", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
		flow, _ = agent.RunLineageFromContext(ctx)
		var wg sync.WaitGroup
		for _, worker := range workers {
			wg.Go(func() {
				for _, err := range worker.Run(ctx) {
					if err != nil {
						t.Error(err)
					}
				}
			})
		}
		wg.Wait()
		return "done", nil
	}, workflow.NodeConfig{})
	wa, err := workflowagent.New(workflowagent.Config{
		Name:  "flow",
		Edges: workflow.Chain(workflow.Start, node),
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range wa.Run(newRunnableNodeContext(t, wa)) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if callers[0] == callers[1] {
		t.Fatal("same-named workers must have distinct lineages")
	}
	for i, leaf := range leaves {
		parent, ok := leaf.Parent()
		if !ok || parent != callers[i] {
			t.Errorf("leaf %d did not inherit its launching worker", i)
		}
		if grandparent, ok := parent.Parent(); !ok || grandparent != flow {
			t.Errorf("leaf %d did not inherit the workflow through its worker", i)
		}
	}
}

type lineageInvocation struct {
	agent.InvocationContext
	t *testing.T
}

func (lineageInvocation) InvocationID() string { return "decorated" }

func (d lineageInvocation) WithICDelta(delta *agent.InvocationContextDelta) agent.InvocationContext {
	if delta != nil && delta.Branch != nil && delta.Context != nil {
		d.t.Error("branch delta rebound the context without a new caller lineage")
	}
	d.InvocationContext = d.InvocationContext.WithICDelta(delta)
	return d
}

func TestWorkflowRunLineageInvocationDecorator(t *testing.T) {
	ctx := lineageInvocation{newRunnableNodeContext(t, newWalkAgent(t, "outer")), t}
	var flow agent.RunLineage
	var calls int
	probe := workflow.NewFunctionNode("probe", func(c agent.Context, _ any) (string, error) {
		calls++
		if child, ok := agent.RunLineageFromContext(c); !ok || child != flow {
			t.Error("the dynamic node and its child must share the workflow lineage")
		}
		if c.InvocationID() != ctx.InvocationID() {
			t.Error("RunNode dropped the invocation decorator")
		}
		return "done", nil
	}, workflow.NodeConfig{})
	node := workflow.NewDynamicNode("dispatch", func(c agent.Context, _ any, _ func(*session.Event) error) (string, error) {
		flow, _ = agent.RunLineageFromContext(c)
		if c.InvocationID() != ctx.InvocationID() {
			t.Error("binding the workflow lineage dropped the invocation decorator")
		}
		// Neither a matching lineage nor an absent one needs a new binding.
		if _, err := workflow.RunNode[string](c, probe, nil); err != nil {
			return "", err
		}
		return workflow.RunNode[string](c.WithAgentContext(t.Context()), probe, nil)
	}, workflow.NodeConfig{})
	w, err := workflow.New("flow", workflow.Chain(workflow.Start, node))
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range w.Run(ctx) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if calls != 2 {
		t.Errorf("probe ran %d times, want 2", calls)
	}
}
