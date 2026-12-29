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
	"iter"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// emit returns a node that ignores its input and outputs v.
func emit(name string, v any) workflow.Node {
	return workflow.NewFunctionNode(name, func(agent.Context, any) (any, error) { return v, nil }, workflow.NodeConfig{})
}

// times10 is the child that the dynamic nodes below run.
func times10() workflow.Node {
	return workflow.NewFunctionNode("times10", func(_ agent.Context, in int) (int, error) { return in * 10, nil }, workflow.NodeConfig{})
}

// twoStepAgent is a workflow agent whose steps "a" and "b" each output their name.
func twoStepAgent(t *testing.T) workflow.Node {
	t.Helper()
	a, b := emit("a", "a"), emit("b", "b")
	inner, err := workflowagent.New(workflowagent.Config{Name: "inner", Edges: []workflow.Edge{{From: workflow.Start, To: a}, {From: a, To: b}}})
	if err != nil {
		t.Fatalf("workflowagent.New: %v", err)
	}
	node, err := workflow.NewAgentNode(inner, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("NewAgentNode: %v", err)
	}
	return node
}

// customNode yields its events as they are.
type customNode struct {
	workflow.BaseNode
	events []*session.Event
}

func (n *customNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for _, ev := range n.events {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

// runAfter runs a workflow that hands input to node, and returns node's output.
func runAfter(t *testing.T, input any, node workflow.Node) any {
	t.Helper()
	var got any
	src := emit("src", input)
	sink := workflow.NewFunctionNode("sink", func(_ agent.Context, in any) (string, error) {
		got = in
		return "done", nil
	}, workflow.NodeConfig{})
	wf, err := workflowagent.New(workflowagent.Config{
		Name:  "wf",
		Edges: []workflow.Edge{{From: workflow.Start, To: src}, {From: src, To: node}, {From: node, To: sink}},
	})
	if err != nil {
		t.Fatalf("workflowagent.New: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: wf, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
	}
	return got
}

// Each item's output is what the wrapped node hands on when the workflow runs
// it directly, without the outputs of the nodes it ran itself.
func TestParallelWorker_ItemOutputMatchesDirectRun(t *testing.T) {
	tests := []struct {
		name string
		node func(*testing.T) workflow.Node
		item any
		want any
	}{
		{
			name: "node that runs a child",
			node: func(*testing.T) workflow.Node {
				return workflow.NewDynamicNode("plus1", func(ctx agent.Context, in int, _ func(*session.Event) error) (int, error) {
					v, err := workflow.RunNode[int](ctx, times10(), in)
					return v + 1, err
				}, workflow.NodeConfig{})
			},
			item: 1,
			want: 11,
		},
		{
			name: "node that hands on the output of its child",
			node: func(*testing.T) workflow.Node {
				return workflow.NewDynamicNode("handOn", func(ctx agent.Context, in int, _ func(*session.Event) error) (any, error) {
					_, err := workflow.RunNode[int](ctx, times10(), in, workflow.WithUseAsOutput())
					return nil, err
				}, workflow.NodeConfig{})
			},
			item: 1,
			want: 10,
		},
		{
			name: "node that runs a child and returns nothing",
			node: func(*testing.T) workflow.Node {
				return workflow.NewDynamicNode("skip", func(ctx agent.Context, in int, _ func(*session.Event) error) (any, error) {
					_, err := workflow.RunNode[int](ctx, times10(), in)
					return nil, err
				}, workflow.NodeConfig{})
			},
			item: 1,
			want: nil,
		},
		{
			name: "node that runs a workflow agent",
			node: func(t *testing.T) workflow.Node {
				inner := twoStepAgent(t)
				return workflow.NewDynamicNode("nested", func(ctx agent.Context, in string, _ func(*session.Event) error) (string, error) {
					return workflow.RunNode[string](ctx, inner, in)
				}, workflow.NodeConfig{})
			},
			item: "go",
			want: "b",
		},
		{
			name: "node that sets its name as the path",
			node: func(*testing.T) workflow.Node {
				return &customNode{
					BaseNode: workflow.NewBaseNode("custom", "", workflow.NodeConfig{}),
					events:   []*session.Event{{Output: "v", NodeInfo: &session.NodeInfo{Path: "custom"}}},
				}
			},
			item: 1,
			want: "v",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if diff := cmp.Diff(tc.want, runAfter(t, tc.item, tc.node(t))); diff != "" {
				t.Errorf("direct run: output mismatch (-want +got):\n%s", diff)
			}
			worker, err := workflow.NewParallelWorker("each", tc.node(t), 0, workflow.NodeConfig{})
			if err != nil {
				t.Fatalf("NewParallelWorker: %v", err)
			}
			if diff := cmp.Diff([]any{tc.want}, runAfter(t, []any{tc.item}, worker)); diff != "" {
				t.Errorf("parallel worker: output mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// What a ParallelWorker takes from these nodes does not change: the outputs of
// the nodes inside a workflow agent, and every output event of a custom node.
func TestParallelWorker_KeepsSeveralOutputs(t *testing.T) {
	custom := &customNode{
		BaseNode: workflow.NewBaseNode("custom", "", workflow.NodeConfig{}),
		events:   []*session.Event{nil, {Output: "a"}, {Output: "b", NodeInfo: &session.NodeInfo{}}},
	}
	for name, node := range map[string]workflow.Node{"workflow agent": twoStepAgent(t), "custom node": custom} {
		t.Run(name, func(t *testing.T) {
			worker, err := workflow.NewParallelWorker("each", node, 0, workflow.NodeConfig{})
			if err != nil {
				t.Fatalf("NewParallelWorker: %v", err)
			}
			if diff := cmp.Diff([]any{[]any{"a", "b"}}, runAfter(t, []any{"x"}, worker)); diff != "" {
				t.Errorf("output mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// The output of a child is not the item's result either when the wrapped node
// asks for input after the child has run. A ParallelWorker does not pass the
// question on, so the item has no result.
func TestParallelWorker_ChildOutputOfAnAskingNode(t *testing.T) {
	asks := workflow.NewDynamicNode("asks", func(ctx agent.Context, in int, emit func(*session.Event) error) (any, error) {
		if _, err := workflow.RunNode[int](ctx, times10(), in); err != nil {
			return nil, err
		}
		return workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "ok", Message: "OK?"})
	}, workflow.NodeConfig{})
	worker, err := workflow.NewParallelWorker("each", asks, 0, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("NewParallelWorker: %v", err)
	}
	if diff := cmp.Diff([]any{nil}, runAfter(t, []any{1}, worker)); diff != "" {
		t.Errorf("output mismatch (-want +got):\n%s", diff)
	}
}
