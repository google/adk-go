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

package remoteagent

import (
	"context"
	"errors"
	"iter"
	"net/http"
	"testing"
	"testing/synctest"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/auth"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/session"
)

// A remote task may run for as long as the remote agent keeps sending
// something. Only silence ends the request, and with it the task.
func TestRemoteAgent_LongTask(t *testing.T) {
	for _, tc := range []struct {
		name string
		auth auth.CredentialProvider
		mode agent.StreamingMode
		// The remote agent reports progress this often, this many times.
		every     time.Duration
		reports   int
		wantErr   error
		wantState a2a.TaskState
		wantTook  time.Duration
	}{
		{name: "streaming", mode: agent.StreamingModeSSE, every: 5 * time.Minute, reports: 12, wantState: a2a.TaskStateCompleted, wantTook: time.Hour},
		{name: "streaming with auth", auth: auth.StaticToken("tok"), mode: agent.StreamingModeSSE, every: 5 * time.Minute, reports: 12, wantState: a2a.TaskStateCompleted, wantTook: time.Hour},
		// Nothing arrives before the task is done.
		{name: "not streaming", mode: agent.StreamingModeNone, every: 9 * time.Minute, reports: 1, wantState: a2a.TaskStateCompleted, wantTook: 9 * time.Minute},
		{name: "silent", mode: agent.StreamingModeSSE, every: 11 * time.Minute, reports: 1, wantErr: context.DeadlineExceeded, wantState: a2a.TaskStateCanceled, wantTook: 10 * time.Minute},
		{name: "silent with auth", auth: auth.StaticToken("tok"), mode: agent.StreamingModeSSE, every: 11 * time.Minute, reports: 1, wantErr: context.DeadlineExceeded, wantState: a2a.TaskStateCanceled, wantTook: 10 * time.Minute},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				// Let a task that the client gave up on finish.
				defer time.Sleep(time.Hour)
				taskIDs := make(chan a2a.TaskID, 1)
				handler := a2asrv.NewHandler(&mockA2AExecutor{
					executeFn: func(ctx context.Context, execCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
						return func(yield func(a2a.Event, error) bool) {
							taskIDs <- execCtx.TaskID
							if !yield(a2a.NewSubmittedTask(execCtx, execCtx.Message), nil) {
								return
							}
							for range tc.reports {
								select {
								case <-ctx.Done():
									return
								case <-time.After(tc.every):
								}
								if !yield(a2a.NewStatusUpdateEvent(execCtx, a2a.TaskStateWorking, nil), nil) {
									return
								}
							}
							if !yield(a2a.NewArtifactEvent(execCtx, a2a.NewTextPart("recounted")), nil) {
								return
							}
							yield(a2a.NewStatusUpdateEvent(execCtx, a2a.TaskStateCompleted, nil), nil)
						}
					},
					cancelFn: func(_ context.Context, execCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
						return func(yield func(a2a.Event, error) bool) {
							yield(a2a.NewStatusUpdateEvent(execCtx, a2a.TaskStateCanceled, nil), nil)
						}
					},
				})
				orig := http.DefaultTransport
				http.DefaultTransport = testutil.HandlerTransport{Handler: a2asrv.NewJSONRPCHandler(handler)}
				defer func() { http.DefaultTransport = orig }()

				remote, err := NewA2A(A2AConfig{
					Name: "a2a",
					Auth: tc.auth,
					AgentCard: &a2a.AgentCard{
						SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("https://agent.example.test/rpc", a2a.TransportProtocolJSONRPC)},
						Capabilities:        a2a.AgentCapabilities{Streaming: true},
					},
				})
				if err != nil {
					t.Fatalf("NewA2A() error = %v", err)
				}
				start := time.Now()
				events, err := runAndCollect(newInvocationContextWithStreamingMode(t, []*session.Event{newUserHello()}, tc.mode), remote)
				if !errors.Is(err, tc.wantErr) {
					t.Errorf("agent.Run() error = %v, want %v", err, tc.wantErr)
				}
				if took := time.Since(start); took != tc.wantTook {
					t.Errorf("agent.Run() took %v, want %v", took, tc.wantTook)
				}
				var got string
				for _, ev := range events {
					if ev.Partial || ev.Content == nil {
						continue
					}
					for _, p := range ev.Content.Parts {
						got += p.Text
					}
				}
				if want := "recounted"; tc.wantErr == nil && got != want {
					t.Errorf("agent.Run() text = %q, want %q", got, want)
				}
				task, err := handler.GetTask(t.Context(), &a2a.GetTaskRequest{ID: <-taskIDs})
				if err != nil {
					t.Fatalf("handler.GetTask() error = %v", err)
				}
				if task.Status.State != tc.wantState {
					t.Errorf("remote task state = %q, want %q", task.Status.State, tc.wantState)
				}
			})
		})
	}
}
