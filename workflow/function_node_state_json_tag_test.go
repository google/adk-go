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
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"

	"google.golang.org/genai"
)

// The state key of a field comes from its state tag, or its Go name. A json
// tag, which the struct may carry for other reasons, does not change that.
func TestNewFunctionNodeFromState_JSONTags(t *testing.T) {
	type order struct {
		ID string `json:"id"`
	}
	type params struct {
		UserID     string `json:"user_id" state:"user_id"`
		OrderCount int    `json:"order_count"`
		Secret     string `json:"-" state:"secret"`
		Token      string `json:"Secret"`
		Dash       string `json:"-,"`   //nolint:staticcheck // names the field "-"
		Quoted     string `json:"it's"` //nolint:staticcheck // encoding/json ignores this name
		Buyer      string `json:"Seller"`
		Seller     string `json:"Buyer"`
		NodeInput  order  `json:"node_input"`
	}
	var got params
	bound, err := workflow.NewFunctionNodeFromState("bound",
		func(_ agent.InvocationContext, p params) (string, error) {
			got = p
			return "ok", nil
		}, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("NewFunctionNodeFromState: %v", err)
	}
	src := workflow.NewFunctionNode("src",
		func(agent.Context, any) (order, error) { return order{ID: "o1"}, nil }, workflow.NodeConfig{})
	wf, err := workflowagent.New(workflowagent.Config{
		Name:  "wf",
		Edges: []workflow.Edge{{From: workflow.Start, To: src}, {From: src, To: bound}},
	})
	if err != nil {
		t.Fatalf("workflowagent.New: %v", err)
	}
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{
		AppName: "app", UserID: "u", SessionID: "s",
		State: map[string]any{"user_id": "u1", "OrderCount": 3, "secret": "x", "Token": "t", "Dash": "d", "Quoted": "q", "Buyer": "b", "Seller": "s"},
	}); err != nil {
		t.Fatalf("create session: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: wf, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
	}

	want := params{UserID: "u1", OrderCount: 3, Secret: "x", Token: "t", Dash: "d", Quoted: "q", Buyer: "b", Seller: "s", NodeInput: order{ID: "o1"}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("params mismatch (-want +got):\n%s", diff)
	}
}
