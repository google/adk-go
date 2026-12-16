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

package agenttool_test

import (
	"iter"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

// runnableAgentTool is the Run method of the tool agenttool.New returns.
type runnableAgentTool interface {
	Run(ctx agent.Context, args any) (map[string]any, error)
}

// runToolInParentRunner calls tl once, with {"request": "go"}, from a custom
// agent run by a runner, and returns the tool's result and error, the
// actions of its tool context and that context's state.
func runToolInParentRunner(t *testing.T, tl runnableAgentTool) (map[string]any, *session.EventActions, session.State, error) {
	t.Helper()
	var (
		res       map[string]any
		runErr    error
		actions   = &session.EventActions{StateDelta: map[string]any{}}
		toolState session.State
	)
	parent, err := agent.New(agent.Config{
		Name: "parent_host",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				toolCtx := agent.NewToolContext(ctx, "call_1", actions, nil)
				toolState = toolCtx.State()
				res, runErr = tl.Run(toolCtx, map[string]any{"request": "go"})
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = "parent_host"
				ev.Content = genai.NewContentFromText("done", genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             parent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("parent runner Run() error = %v", err)
		}
	}
	return res, actions, toolState, runErr
}
