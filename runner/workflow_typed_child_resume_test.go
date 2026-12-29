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
	"reflect"
	"testing"

	"github.com/glebarez/sqlite"
	"google.golang.org/genai"
	"gorm.io/gorm"
	"gorm.io/gorm/logger"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/database"
	"google.golang.org/adk/v2/workflow"
)

// A dynamic node that asks two questions replays its completed child on the
// second resume. The stored output is JSON, and RunNode must hand it back in
// the type the first run returned.
func TestRunner_WorkflowHITL_ReplayedChildKeepsType(t *testing.T) {
	type quote struct {
		Vendor string `json:"vendor"`
		Cents  int    `json:"cents"`
	}
	type status string
	t.Run("struct", func(t *testing.T) { testReplayedChildKeepsType(t, quote{Vendor: "acme", Cents: 250}) })
	t.Run("struct_pointer", func(t *testing.T) { testReplayedChildKeepsType(t, &quote{Vendor: "acme", Cents: 250}) })
	t.Run("struct_slice", func(t *testing.T) { testReplayedChildKeepsType(t, []quote{{Vendor: "acme", Cents: 250}}) })
	t.Run("int", func(t *testing.T) { testReplayedChildKeepsType(t, 7) })
	t.Run("named_string", func(t *testing.T) { testReplayedChildKeepsType(t, status("open")) })
}

func testReplayedChildKeepsType[T any](t *testing.T, output T) {
	t.Helper()
	svc, err := database.NewSessionService(sqlite.Open(filepath.Join(t.TempDir(), "sessions.db")),
		&gorm.Config{Logger: logger.Default.LogMode(logger.Silent)})
	if err != nil {
		t.Fatal(err)
	}
	if err := database.AutoMigrate(svc); err != nil {
		t.Fatal(err)
	}
	child := workflow.NewFunctionNode("child", func(agent.Context, any) (T, error) { return output, nil }, workflow.NodeConfig{})
	var got []T
	order := workflow.NewDynamicNode("order", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		out, err := workflow.RunNode[T](ctx, child, nil)
		if err != nil {
			return nil, err
		}
		for _, id := range []string{"budget", "vendor"} {
			if _, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: id, Message: "approve"}); err != nil {
				return nil, err
			}
		}
		got = append(got, out)
		return nil, nil
	}, workflow.NodeConfig{})
	root, err := workflowagent.New(workflowagent.Config{Name: "root", Edges: workflow.Chain(workflow.Start, order)})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{AppName: "repro", Agent: root, SessionService: svc, AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}
	for i, msg := range []*genai.Content{
		genai.NewContentFromText("start", genai.RoleUser),
		resumeContent("budget", workflow.WorkflowInputFunctionCallName, "yes"),
		resumeContent("vendor", workflow.WorkflowInputFunctionCallName, "yes"),
	} {
		for _, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("turn %d: %v", i+1, err)
			}
		}
	}
	if want := []T{output}; !reflect.DeepEqual(got, want) {
		t.Errorf("order received %v, want %v", got, want)
	}
}
