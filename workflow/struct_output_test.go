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
	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// Every node with an output schema can return the Go struct that the schema
// describes, and the next node receives it.
func TestStructOutputWithSchema(t *testing.T) {
	type weather struct {
		City string `json:"city"`
		Temp int    `json:"temp"`
	}
	want := weather{City: "Paris", Temp: 20}
	schema, err := jsonschema.For[weather](nil)
	if err != nil {
		t.Fatalf("jsonschema.For: %v", err)
	}

	tests := []struct {
		name string
		node func() (workflow.Node, error)
	}{
		{"NewFunctionNodeFromState", func() (workflow.Node, error) {
			return workflow.NewFunctionNodeFromState("source", func(agent.InvocationContext, struct{}) (weather, error) {
				return want, nil
			}, workflow.NodeConfig{})
		}},
		{"NewFunctionNodeWithSchema", func() (workflow.Node, error) {
			return workflow.NewFunctionNodeWithSchema("source", func(agent.Context, any) (weather, error) {
				return want, nil
			}, nil, schema, workflow.NodeConfig{})
		}},
		{"NewEmittingFunctionNodeWithSchema", func() (workflow.Node, error) {
			return workflow.NewEmittingFunctionNodeWithSchema("source", func(agent.Context, any, func(*session.Event) error) (weather, error) {
				return want, nil
			}, nil, schema, workflow.NodeConfig{})
		}},
		{"NewDynamicNodeWithSchema", func() (workflow.Node, error) {
			return workflow.NewDynamicNodeWithSchema("source", func(agent.Context, any, func(*session.Event) error) (weather, error) {
				return want, nil
			}, nil, schema, workflow.NodeConfig{})
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			source, err := tc.node()
			if err != nil {
				t.Fatalf("create node: %v", err)
			}
			var got weather
			sink := workflow.NewFunctionNode("sink", func(_ agent.Context, in weather) (string, error) {
				got = in
				return "done", nil
			}, workflow.NodeConfig{})
			wf, err := workflowagent.New(workflowagent.Config{
				Name:  "wf",
				Edges: []workflow.Edge{{From: workflow.Start, To: source}, {From: source, To: sink}},
			})
			if err != nil {
				t.Fatalf("workflowagent.New: %v", err)
			}
			r, err := runner.New(runner.Config{
				AppName: "app", Agent: wf, SessionService: session.InMemoryService(), AutoCreateSession: true,
			})
			if err != nil {
				t.Fatalf("runner.New: %v", err)
			}
			for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("Run: %v", err)
				}
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("sink input mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
