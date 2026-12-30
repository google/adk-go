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
	"path/filepath"
	"testing"

	"github.com/glebarez/sqlite"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"
	"gorm.io/gorm"
	"gorm.io/gorm/logger"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/database"
	"google.golang.org/adk/v2/workflow"
)

type refund struct {
	Order  string `json:"order"`
	Amount int    `json:"amount"`
}

func sessionServices(t *testing.T) map[string]session.Service {
	t.Helper()
	db, err := database.NewSessionService(sqlite.Open(filepath.Join(t.TempDir(), "sessions.db")),
		&gorm.Config{Logger: logger.Default.LogMode(logger.Silent)})
	if err != nil {
		t.Fatal(err)
	}
	if err := database.AutoMigrate(db); err != nil {
		t.Fatal(err)
	}
	return map[string]session.Service{"in memory": session.InMemoryService(), "database": db}
}

func typedRefundNode(t *testing.T) workflow.Node {
	t.Helper()
	a, err := llmagent.New(llmagent.Config{Name: "draft", Model: &scriptedModel{responses: []*genai.Content{
		genai.NewContentFromText(`{"order":"A1","amount":30}`, genai.RoleModel),
	}}})
	if err != nil {
		t.Fatal(err)
	}
	node, err := workflow.NewAgentNodeTyped[string, refund](a, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	return node
}

// runAndResume runs edges until they pause on the interrupt "ok", answers it,
// and returns the outputs of the resumed turn.
func runAndResume(t *testing.T, svc session.Service, edges []workflow.Edge) []any {
	t.Helper()
	root, err := workflowagent.New(workflowagent.Config{Name: "root", Edges: edges})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc, AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("refund A1", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("first turn failed: %v", err)
		}
	}
	var outputs []any
	for ev, err := range r.Run(t.Context(), "u", "s", resumeContent("ok", workflow.WorkflowInputFunctionCallName, "yes"), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("resumed turn failed: %v", err)
		}
		if ev.Output != nil {
			outputs = append(outputs, ev.Output)
		}
	}
	return outputs
}

// A node that asks a person to approve a typed agent's answer gets the same
// typed answer again when the reply arrives and it runs a second time.
func TestTypedAgentOutputSurvivesReview(t *testing.T) {
	for name, svc := range sessionServices(t) {
		t.Run(name, func(t *testing.T) {
			var seen []refund
			review := workflow.NewEmittingFunctionNode("review",
				func(ctx agent.Context, in refund, emit func(*session.Event) error) (string, error) {
					seen = append(seen, in)
					reply, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "ok", Message: "approve?"})
					if err != nil {
						return "", err
					}
					return "approved: " + reply.(string), nil
				}, workflow.NodeConfig{RerunOnResume: new(true)})

			got := runAndResume(t, svc, workflow.Chain(workflow.Start, typedRefundNode(t), review))

			if diff := cmp.Diff([]any{"approved: yes"}, got); diff != "" {
				t.Errorf("resumed outputs mismatch (-want +got):\n%s", diff)
			}
			want := refund{Order: "A1", Amount: 30}
			if diff := cmp.Diff([]refund{want, want}, seen); diff != "" {
				t.Errorf("review inputs mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// A join that waits for a paused sibling hands on the typed agent's parsed
// answer, as it does when nothing pauses.
func TestTypedAgentOutputSurvivesJoinResume(t *testing.T) {
	for name, svc := range sessionServices(t) {
		t.Run(name, func(t *testing.T) {
			draft := typedRefundNode(t)
			ask := joinResumeAgentNode(t, joinResumeAgent(t, "ok", "unused", true))
			join := workflow.NewJoinNode("join")

			got := runAndResume(t, svc, []workflow.Edge{
				{From: workflow.Start, To: draft},
				{From: workflow.Start, To: ask},
				{From: draft, To: join},
				{From: ask, To: join},
			})

			want := []any{map[string]any{
				"draft": map[string]any{"order": "A1", "amount": float64(30)},
				"ok":    "yes",
			}}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("join output mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
