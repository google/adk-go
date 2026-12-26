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

package adka2a

import (
	"context"
	"errors"
	"testing"

	"github.com/a2aproject/a2a-go/a2a"
	"github.com/a2aproject/a2a-go/a2asrv"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

func TestExecutor_Cleanup(t *testing.T) {
	a, err := agent.New(agent.Config{Name: "test_agent"})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}

	wantCause := errors.New("execution failed")

	tests := []struct {
		name       string
		result     a2a.SendMessageResult
		storedTask *a2a.Task
		msg        *a2a.Message
		cause      error
		wantNilRes bool
	}{
		{
			name:       "nil result forwards nil and original cause",
			result:     nil,
			msg:        a2a.NewMessage(a2a.MessageRoleUser, a2a.TextPart{Text: "hi"}),
			cause:      wantCause,
			wantNilRes: true,
		},
		{
			name:       "typed nil task with input-required stored task forwards nil without panicking",
			result:     (*a2a.Task)(nil),
			storedTask: &a2a.Task{ID: "task-1", ContextID: "ctx-1", Status: a2a.TaskStatus{State: a2a.TaskStateInputRequired}},
			msg:        nil,
			cause:      wantCause,
			wantNilRes: true,
		},
		{
			name:       "typed nil message forwards nil",
			result:     (*a2a.Message)(nil),
			msg:        a2a.NewMessage(a2a.MessageRoleUser, a2a.TextPart{Text: "hi"}),
			cause:      wantCause,
			wantNilRes: true,
		},
		{
			name:       "non-nil message result converts and forwards",
			result:     a2a.NewMessage(a2a.MessageRoleAgent, a2a.TextPart{Text: "done"}),
			msg:        a2a.NewMessage(a2a.MessageRoleUser, a2a.TextPart{Text: "hi"}),
			cause:      nil,
			wantNilRes: false,
		},
		{
			name:       "non-nil task result converts and forwards",
			result:     &a2a.Task{ID: "task-1", ContextID: "ctx-1", Status: a2a.TaskStatus{State: a2a.TaskStateCompleted}},
			msg:        a2a.NewMessage(a2a.MessageRoleUser, a2a.TextPart{Text: "hi"}),
			cause:      nil,
			wantNilRes: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var called bool
			var gotResult a2a.SendMessageResult
			var gotCause error

			exec := NewExecutor(ExecutorConfig{
				RunnerConfig: runner.Config{
					AppName:        "test_app",
					Agent:          a,
					SessionService: session.InMemoryService(),
				},
				A2AExecutionCleanupCallback: func(_ context.Context, _ *a2asrv.RequestContext, _ []*a2a.AgentCard, result a2a.SendMessageResult, cause error) {
					called = true
					gotResult = result
					gotCause = cause
				},
			})

			reqCtx := &a2asrv.RequestContext{
				TaskID:     "task-1",
				ContextID:  "ctx-1",
				Message:    tc.msg,
				StoredTask: tc.storedTask,
			}
			exec.Cleanup(t.Context(), reqCtx, tc.result, tc.cause)

			if !called {
				t.Fatal("A2AExecutionCleanupCallback was not called")
			}
			if (gotResult == nil) != tc.wantNilRes {
				t.Errorf("callback result = %#v (nil=%v), want nil=%v", gotResult, gotResult == nil, tc.wantNilRes)
			}
			if !errors.Is(gotCause, tc.cause) || (tc.cause != nil && gotCause.Error() != tc.cause.Error()) {
				t.Errorf("callback cause = %v, want %v", gotCause, tc.cause)
			}
		})
	}
}
