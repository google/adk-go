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
	"fmt"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// TestRunner_ParallelNodesTriggerSameHITLNode exercises the full production
// runner -> workflowagent -> Workflow.Run / ReconstructRunState / Resume path
// when two parallel predecessors both route to the same HITL node.
func TestRunner_ParallelNodesTriggerSameHITLNode(t *testing.T) {
	aPaused := make(chan struct{})
	var closeOnce sync.Once

	a := workflow.NewDynamicNode("a", func(_ agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		if err := emit(&session.Event{Routes: []string{"go"}}); err != nil {
			return nil, err
		}
		return "A", nil
	}, workflow.NodeConfig{})
	b := workflow.NewDynamicNode("b", func(_ agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		<-aPaused
		if err := emit(&session.Event{Routes: []string{"go"}}); err != nil {
			return nil, err
		}
		return "B", nil
	}, workflow.NodeConfig{})
	c := workflow.NewDynamicNode("c", func(ctx agent.Context, in any, emit func(*session.Event) error) (any, error) {
		s := fmt.Sprintf("%v", in)
		if s == "A" {
			defer closeOnce.Do(func() { close(aPaused) })
		}
		ans, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{
			InterruptID: "confirm-" + s,
			Message:     "confirm " + s,
		})
		if err != nil {
			return nil, err
		}
		return fmt.Sprintf("done:%s:%v", s, ans), nil
	}, workflow.NodeConfig{})

	ag, err := workflowagent.New(workflowagent.Config{
		Name: "hitl_parallel",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: a},
			{From: workflow.Start, To: b},
			{From: a, To: c, Route: workflow.StringRoute("go")},
			{From: b, To: c, Route: workflow.StringRoute("go")},
		},
	})
	if err != nil {
		t.Fatalf("workflowagent.New: %v", err)
	}

	sessSvc := session.InMemoryService()
	if _, err := sessSvc.Create(context.Background(), &session.CreateRequest{
		AppName:   "app",
		UserID:    "u",
		SessionID: "s",
	}); err != nil {
		t.Fatalf("Create session: %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:        "app",
		Agent:          ag,
		SessionService: sessSvc,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	runTurn := func(msg *genai.Content) ([]string, []any) {
		t.Helper()
		var interrupts []string
		var outputs []any
		for ev, err := range r.Run(context.Background(), "u", "s", msg, agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("runner.Run error: %v", err)
			}
			if ev == nil {
				continue
			}
			for _, id := range ev.LongRunningToolIDs {
				if id != "" {
					interrupts = append(interrupts, id)
				}
			}
			if ev.Output != nil {
				outputs = append(outputs, ev.Output)
			}
		}
		return interrupts, outputs
	}

	answerMsg := func(id, val string) *genai.Content {
		return &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{
				{
					FunctionResponse: &genai.FunctionResponse{
						ID:       id,
						Name:     workflow.WorkflowInputFunctionCallName,
						Response: map[string]any{"result": val},
					},
				},
			},
		}
	}

	// Turn 1: only confirm-A is asked; B's trigger is held.
	turn1Interrupts, _ := runTurn(genai.NewContentFromText("start", genai.RoleUser))
	if diff := cmp.Diff([]string{"confirm-A"}, turn1Interrupts); diff != "" {
		t.Fatalf("turn 1 interrupts mismatch (-want +got):\n%s", diff)
	}

	// Turn 2: answer confirm-A -> c("A") outputs "done:A:yes-A", and held B triggers c("B") asking confirm-B.
	turn2Interrupts, turn2Outputs := runTurn(answerMsg("confirm-A", "yes-A"))
	if diff := cmp.Diff([]string{"confirm-B"}, turn2Interrupts); diff != "" {
		t.Fatalf("turn 2 interrupts mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]any{"done:A:yes-A"}, turn2Outputs); diff != "" {
		t.Fatalf("turn 2 outputs mismatch (-want +got):\n%s", diff)
	}

	// Turn 3: answer confirm-B -> c("B") outputs "done:B:yes-B" and completes cleanly.
	turn3Interrupts, turn3Outputs := runTurn(answerMsg("confirm-B", "yes-B"))
	if len(turn3Interrupts) != 0 {
		t.Fatalf("turn 3 unexpected interrupts: %v", turn3Interrupts)
	}
	if diff := cmp.Diff([]any{"done:B:yes-B"}, turn3Outputs); diff != "" {
		t.Fatalf("turn 3 outputs mismatch (-want +got):\n%s", diff)
	}
}
