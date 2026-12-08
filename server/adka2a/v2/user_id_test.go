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
	"fmt"
	"iter"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

// withCaller returns ctx carrying an a2asrv.CallContext whose user is user, as
// a call interceptor leaves it for the executor.
func withCaller(ctx context.Context, user *a2asrv.User) context.Context {
	ctx, callCtx := a2asrv.NewCallContext(ctx, nil)
	if user != nil {
		callCtx.User = user
	}
	return ctx
}

func TestToInvocationMeta_UserID(t *testing.T) {
	const contextID = "ctx-1"
	anonymous := "A2A_USER_" + contextID

	testCases := []struct {
		name string
		// noCallContext leaves the call context off the request context, as
		// when the executor runs outside an a2asrv handler.
		noCallContext bool
		user          *a2asrv.User
		want          string
	}{
		{
			name:          "no call context",
			noCallContext: true,
			want:          anonymous,
		},
		{
			name: "default unauthenticated caller",
			want: anonymous,
		},
		{
			name: "authenticated caller",
			user: a2asrv.NewAuthenticatedUser("alice", nil),
			want: "alice",
		},
		{
			name: "unauthenticated caller that names a user",
			user: &a2asrv.User{Name: "alice", Authenticated: false},
			want: anonymous,
		},
		{
			name: "authenticated caller without a name",
			user: &a2asrv.User{Authenticated: true},
			want: anonymous,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			if !tc.noCallContext {
				ctx = withCaller(ctx, tc.user)
			}
			ag, err := newEventReplayAgent(nil, nil)
			if err != nil {
				t.Fatalf("newEventReplayAgent() error = %v", err)
			}
			cfg := toInternalRunnerConfig(runner.Config{AppName: "app", Agent: ag, SessionService: session.InMemoryService()})
			reqCtx := &a2asrv.ExecutorContext{TaskID: a2a.NewTaskID(), ContextID: contextID}

			meta := toInvocationMeta(ctx, cfg, reqCtx)

			if meta.userID != tc.want {
				t.Errorf("toInvocationMeta().userID = %q, want %q", meta.userID, tc.want)
			}
			if got := meta.eventMeta[ToA2AMetaKey("user_id")]; got != tc.want {
				t.Errorf("toInvocationMeta().eventMeta[user_id] = %v, want %q", got, tc.want)
			}
		})
	}
}

// TestExecutor_UnauthenticatedCallerDoesNotRunAsNamedUser drives a request
// through the executor the way a call interceptor that records a claimed but
// unverified name (for example, one read from a request header) would leave
// it. The user id scopes user-prefixed state, so running as the claimed name
// would hand the caller another user's data.
func TestExecutor_UnauthenticatedCallerDoesNotRunAsNamedUser(t *testing.T) {
	const (
		appName    = "shop"
		victim     = "alice"
		stateKey   = session.KeyPrefixUser + "shipping_address"
		stateValue = "1 Main St"
	)
	ctx := t.Context()

	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(ctx, &session.CreateRequest{
		AppName:   appName,
		UserID:    victim,
		SessionID: "alice-session",
		State:     map[string]any{stateKey: stateValue},
	}); err != nil {
		t.Fatalf("sessionService.Create() error = %v", err)
	}

	// The agent answers with the user-scoped value it can see, if any.
	ag, err := agent.New(agent.Config{
		Name: "shop_agent",
		Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				answer := "no address on file"
				v, err := ic.Session().State().Get(stateKey)
				switch {
				case err == nil:
					answer = fmt.Sprint(v)
				case !errors.Is(err, session.ErrStateKeyNotExist):
					yield(nil, err)
					return
				}
				ev := session.NewEvent(ic, ic.InvocationID())
				ev.Author = "shop_agent"
				ev.LLMResponse = model.LLMResponse{Content: genai.NewContentFromText(answer, genai.RoleModel)}
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}

	executor := NewExecutor(ExecutorConfig{RunnerConfig: runner.Config{AppName: appName, Agent: ag, SessionService: sessionService}})
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	reqCtx := &a2asrv.ExecutorContext{
		TaskID:    task.ID,
		ContextID: task.ContextID,
		Message:   a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("where will my order ship?")),
	}
	callerCtx := withCaller(ctx, &a2asrv.User{Name: victim, Authenticated: false})

	var answers []string
	for event, err := range executor.Execute(callerCtx, reqCtx) {
		if err != nil {
			t.Fatalf("executor.Execute() error = %v", err)
		}
		update, ok := event.(*a2a.TaskArtifactUpdateEvent)
		if !ok {
			continue
		}
		for _, part := range update.Artifact.Parts {
			answers = append(answers, part.Text())
		}
	}

	if got := strings.Join(answers, " "); strings.Contains(got, stateValue) {
		t.Errorf("an unauthenticated caller naming %q read that user's state: answers = %q", victim, got)
	}

	sessions, err := sessionService.List(ctx, &session.ListRequest{AppName: appName, UserID: victim})
	if err != nil {
		t.Fatalf("sessionService.List() error = %v", err)
	}
	if len(sessions.Sessions) != 1 {
		t.Errorf("sessions stored under %q = %d, want 1 (the caller's run must not create one there)", victim, len(sessions.Sessions))
	}
	anonymous, err := sessionService.List(ctx, &session.ListRequest{AppName: appName, UserID: "A2A_USER_" + task.ContextID})
	if err != nil {
		t.Fatalf("sessionService.List() error = %v", err)
	}
	if len(anonymous.Sessions) != 1 {
		t.Errorf("sessions stored under the anonymous A2A user = %d, want 1", len(anonymous.Sessions))
	}
}
