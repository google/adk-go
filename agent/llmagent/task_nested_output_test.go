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
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/internal/workflowinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// TestTaskDelegation_NestedTaskAgentDoesNotResolveDelegation reproduces the
// nested task-agent topology through a real workflowagent graph:
//
//	coord (ModeChat) delegates to outer (ModeTask)
//	outer transfers to wf (workflowagent)
//	wf's dynamic node "router" dispatches inner (ModeTask) via workflow.RunNode
//	inner calls finish_task({"result": "FROM INNER"})
//
// Neither inner's finish_task nor router's own output may resolve coord's
// delegation to outer, because outer never called finish_task.
func TestTaskDelegation_NestedTaskAgentDoesNotResolveDelegation(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name         string
		routerOutput any
	}{
		{name: "router_returns_no_output", routerOutput: nil},
		{name: "router_returns_its_own_output", routerOutput: "routed"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			innerLLM := &scriptedLLM{turns: []*model.LLMResponse{
				{Content: fcContent("ft-inner", workflowinternal.FinishTaskToolName, map[string]any{"result": "FROM INNER"})},
			}}
			inner := makeLLMAgent(t, "inner",
				withMode(llmagent.ModeTask),
				func(c *llmagent.Config) { c.Model = innerLLM },
			)
			innerNode, err := workflow.NewAgentNode(inner, workflow.NodeConfig{})
			if err != nil {
				t.Fatalf("NewAgentNode(inner): %v", err)
			}

			var innerOut any
			router := workflow.NewDynamicNode("router",
				func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
					out, err := workflow.RunNode[any](ctx, innerNode, in)
					if err != nil {
						return nil, err
					}
					innerOut = out
					return tc.routerOutput, nil
				}, workflow.NodeConfig{})
			wf, err := workflowagent.New(workflowagent.Config{
				Name:  "wf",
				Edges: workflow.Chain(workflow.Start, router),
			})
			if err != nil {
				t.Fatalf("workflowagent.New: %v", err)
			}

			outerLLM := &scriptedLLM{turns: []*model.LLMResponse{
				{Content: fcContent("tr-wf", "transfer_to_agent", map[string]any{"agent_name": "wf"})},
			}}
			outer := makeLLMAgent(t, "outer",
				withMode(llmagent.ModeTask),
				withOutputKey("outer_out"),
				func(c *llmagent.Config) {
					c.Model = outerLLM
					c.SubAgents = []agent.Agent{wf}
				},
			)

			coordLLM := &scriptedLLM{turns: []*model.LLMResponse{
				{Content: fcContent("fc-task", "outer", map[string]any{"request": "do work"})},
				{Content: genai.NewContentFromText("coord done", genai.RoleModel)},
			}}
			coord := makeLLMAgent(t, "coord",
				withMode(llmagent.ModeChat),
				func(c *llmagent.Config) {
					c.Model = coordLLM
					c.SubAgents = []agent.Agent{outer}
				},
			)

			svc := session.InMemoryService()
			r, err := runner.New(runner.Config{
				Agent:             coord,
				SessionService:    svc,
				AppName:           "app",
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatalf("runner.New: %v", err)
			}

			for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("runner.Run: %v", err)
				}
				if ev == nil || ev.Content == nil {
					continue
				}
				for _, p := range ev.Content.Parts {
					if p.FunctionResponse != nil && p.FunctionResponse.ID == "fc-task" {
						t.Fatalf("coordinator's delegation to outer resolved with %v (event authored %q), although outer never called finish_task", p.FunctionResponse.Response, ev.Author)
					}
				}
			}

			if diff := cmp.Diff(map[string]any{"result": "FROM INNER"}, innerOut); diff != "" {
				t.Errorf("inner task RunNode output mismatch (-want +got):\n%s", diff)
			}
			if outerLLM.callIdx != 1 {
				t.Errorf("outer model calls = %d, want 1", outerLLM.callIdx)
			}
			if coordLLM.callIdx != 1 {
				t.Errorf("coord model calls = %d, want 1 (delegation must stay unresolved)", coordLLM.callIdx)
			}
			sessResp, err := svc.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
			if err != nil {
				t.Fatalf("session.Get: %v", err)
			}
			if v, err := sessResp.Session.State().Get("outer_out"); err == nil {
				t.Errorf("outer OutputKey state[outer_out] = %v, want unset", v)
			}
		})
	}
}
