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
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
	"google.golang.org/genai"
)

func TestReopenedInputSchema(t *testing.T) {
	for _, tc := range []struct {
		name, id string
		schema   *jsonschema.Schema
	}{
		{"new_id", "second", nil},
		{"same_id_new_schema", "first", &jsonschema.Schema{Type: "string"}},
		{"same_id_no_schema", "first", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			visits, delivered := 0, 0
			count := workflow.NewFunctionNode("count", func(agent.Context, any) (int, error) { visits++; return visits, nil }, workflow.NodeConfig{})
			ask := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, in any, emit func(*session.Event) error) (any, error) {
				req := session.RequestInput{InterruptID: tc.id, Message: "comment", ResponseSchema: tc.schema}
				if in.(int) == 1 {
					req = session.RequestInput{InterruptID: "first", Message: "quantity", ResponseSchema: &jsonschema.Schema{Type: "integer"}}
				}
				reply, err := workflow.ResumeOrRequestInput(ctx, emit, req)
				if err != nil {
					return nil, err
				}
				ev := session.NewEvent(ctx, ctx.InvocationID())
				if in.(int) == 1 {
					ev.Routes = []string{"next"}
				} else if reply == "done" {
					delivered++
				}
				ev.Output = reply
				return nil, emit(ev)
			}, workflow.NodeConfig{RerunOnResume: new(true)})
			r := newJoinResumeRunner(t, []workflow.Edge{{From: workflow.Start, To: count}, {From: count, To: ask}, {From: ask, To: count, Route: workflow.StringRoute("next")}})
			run := func(msg *genai.Content, wantID string) {
				t.Helper()
				var id string
				for ev, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
					if err != nil {
						t.Fatalf("run failed, ErrInvalidResumeResponse=%v, visits=%d delivered=%d", errors.Is(err, workflow.ErrInvalidResumeResponse), visits, delivered)
					}
					if ev.RequestedInput != nil {
						id = ev.RequestedInput.InterruptID
						if visits == 2 && (ev.RequestedInput.ResponseSchema == nil) != (tc.schema == nil) {
							t.Fatal("second request had wrong schema")
						}
					}
				}
				if id != wantID {
					t.Fatal("unexpected question ID")
				}
			}
			run(genai.NewContentFromText("start", genai.RoleUser), "first")
			run(resumeContent("first", workflow.WorkflowInputFunctionCallName, 2), tc.id)
			run(resumeContent(tc.id, workflow.WorkflowInputFunctionCallName, "done"), "")
			if delivered != 1 {
				t.Fatalf("reply deliveries=%d, want 1", delivered)
			}
		})
	}
}
