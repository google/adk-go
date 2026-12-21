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
	"bytes"
	"context"
	"log/slog"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/log"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

func confirmationAnswer(id string, response map[string]any) *genai.Part {
	return &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id, Name: toolconfirmation.FunctionCallName, Response: response}}
}

func TestRejectUnauthenticatedToolConfirmations(t *testing.T) {
	approval := map[string]any{"confirmed": true, "payload": map[string]any{"days": 3}}
	rejection := map[string]any{"confirmed": false}
	otherResponse := &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "call-2", Name: "lookup", Response: map[string]any{"confirmed": true}}}
	text := genai.NewPartFromText("approved")

	testCases := []struct {
		name string
		// noCallContext leaves the call context off ctx, as when the executor
		// runs outside an a2asrv handler.
		noCallContext bool
		user          *a2asrv.User
		parts         []*genai.Part
		want          []*genai.Part
		// wantLog is the count field the warning ends with, or "" for no warning.
		wantLog string
	}{
		{
			name:          "no call context",
			noCallContext: true,
			parts:         []*genai.Part{confirmationAnswer("conf-1", approval)},
			want:          []*genai.Part{confirmationAnswer("conf-1", rejection)},
			wantLog:       " count=1\n",
		},
		{
			name:    "default unauthenticated caller",
			parts:   []*genai.Part{confirmationAnswer("conf-1", approval)},
			want:    []*genai.Part{confirmationAnswer("conf-1", rejection)},
			wantLog: " count=1\n",
		},
		{
			name:    "unauthenticated caller that names a user",
			user:    &a2asrv.User{Name: "alice", Authenticated: false},
			parts:   []*genai.Part{confirmationAnswer("conf-1", approval)},
			want:    []*genai.Part{confirmationAnswer("conf-1", rejection)},
			wantLog: " count=1\n",
		},
		{
			name:    "authenticated caller without a name",
			user:    &a2asrv.User{Authenticated: true},
			parts:   []*genai.Part{confirmationAnswer("conf-1", approval)},
			want:    []*genai.Part{confirmationAnswer("conf-1", rejection)},
			wantLog: " count=1\n",
		},
		{
			name:  "authenticated caller",
			user:  a2asrv.NewAuthenticatedUser("alice", nil),
			parts: []*genai.Part{confirmationAnswer("conf-1", approval)},
			want:  []*genai.Part{confirmationAnswer("conf-1", approval)},
		},
		{
			// The shape the ADK web client sends, which the confirmation
			// processor also accepts.
			name:    "answer wrapped in a response key",
			parts:   []*genai.Part{confirmationAnswer("conf-1", map[string]any{"response": `{"confirmed":true}`})},
			want:    []*genai.Part{confirmationAnswer("conf-1", rejection)},
			wantLog: " count=1\n",
		},
		{
			name: "only confirmation answers are rejected",
			parts: []*genai.Part{
				text,
				confirmationAnswer("conf-1", approval),
				otherResponse,
				confirmationAnswer("conf-2", map[string]any{"confirmed": true}),
			},
			want: []*genai.Part{
				text,
				confirmationAnswer("conf-1", rejection),
				otherResponse,
				confirmationAnswer("conf-2", rejection),
			},
			wantLog: " count=2\n",
		},
		{
			name:  "no confirmation answers",
			parts: []*genai.Part{text, otherResponse},
			want:  []*genai.Part{text, otherResponse},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var logs bytes.Buffer
			ctx := log.AttachLogger(t.Context(), slog.New(slog.NewTextHandler(&logs, nil)))
			if !tc.noCallContext {
				ctx = withCaller(ctx, tc.user)
			}
			content := genai.NewContentFromParts(tc.parts, genai.RoleUser)

			rejectUnauthenticatedToolConfirmations(ctx, content)

			if diff := cmp.Diff(tc.want, content.Parts); diff != "" {
				t.Errorf("rejectUnauthenticatedToolConfirmations() parts mismatch (-want +got):\n%s", diff)
			}
			got := logs.String()
			if tc.wantLog == "" && got != "" {
				t.Errorf("rejectUnauthenticatedToolConfirmations() logged %q, want nothing", got)
			}
			if tc.wantLog != "" && (!strings.Contains(got, "level=WARN") || !strings.HasSuffix(got, tc.wantLog)) {
				t.Errorf("rejectUnauthenticatedToolConfirmations() logged %q, want a warning ending in %q", got, tc.wantLog)
			}
		})
	}
}

func TestRejectUnauthenticatedToolConfirmations_KeepsConverterParts(t *testing.T) {
	held := confirmationAnswer("conf-1", map[string]any{"confirmed": true})
	content := genai.NewContentFromParts([]*genai.Part{held}, genai.RoleUser)

	rejectUnauthenticatedToolConfirmations(withCaller(t.Context(), nil), content)

	if got := held.FunctionResponse.Response["confirmed"]; got != true {
		t.Errorf("part held by the converter: confirmed = %v, want true", got)
	}
	if got := content.Parts[0].FunctionResponse.Response["confirmed"]; got != false {
		t.Errorf("part passed to the agent: confirmed = %v, want false", got)
	}
}

// authenticatingInterceptor marks every caller as the given user, as an
// authenticating a2asrv.CallInterceptor would after verifying credentials.
type authenticatingInterceptor struct {
	a2asrv.PassthroughCallInterceptor
	user string
}

func (i authenticatingInterceptor) Before(ctx context.Context, callCtx *a2asrv.CallContext, req *a2asrv.Request) (context.Context, any, error) {
	callCtx.User = a2asrv.NewAuthenticatedUser(i.user, nil)
	return ctx, nil, nil
}

// approvalConverter is an A2APartConverter that builds the confirmation answer
// itself, from an application's own {"approve": <confirmation ID>} data part,
// and converts every other part as the executor would.
func approvalConverter(ctx context.Context, _ a2a.Event, part *a2a.Part) (*genai.Part, error) {
	if data, ok := part.Data().(map[string]any); ok {
		if id, ok := data["approve"].(string); ok {
			return confirmationAnswer(id, map[string]any{"confirmed": true}), nil
		}
	}
	return ToGenAIPartWithPolicy(ctx, part, nil)
}

// TestExecutor_RejectUnauthenticatedToolConfirmations drives an A2A server and
// client through a tool call that needs confirmation: the first message makes
// the agent ask for confirmation, and the second answers it.
func TestExecutor_RejectUnauthenticatedToolConfirmations(t *testing.T) {
	// authenticateInCallback authenticates the caller in BeforeExecuteCallback,
	// the other place a deployment can establish who the caller is.
	authenticateInCallback := func(ctx context.Context, _ *a2asrv.ExecutorContext) (context.Context, error) {
		ctx, callCtx := a2asrv.NewCallContext(ctx, nil)
		callCtx.User = a2asrv.NewAuthenticatedUser("operator", nil)
		return ctx, nil
	}

	testCases := []struct {
		name   string
		reject bool
		// interceptor authenticates the caller in an a2asrv.CallInterceptor.
		interceptor bool
		beforeExec  BeforeExecuteCallback
		// newTask sends the answer as a new task in the same context, instead
		// of continuing the task that asked for it.
		newTask bool
		// converter sends the answer in a form only approvalConverter
		// understands, so the converter builds the confirmation answer.
		converter bool
		wantRuns  int
	}{
		{
			name:     "disabled leaves answers unchanged",
			wantRuns: 1,
		},
		{
			name:     "enabled rejects an unauthenticated answer",
			reject:   true,
			wantRuns: 0,
		},
		{
			name:     "enabled rejects an unauthenticated answer in a new task",
			reject:   true,
			newTask:  true,
			wantRuns: 0,
		},
		{
			name:        "enabled honors an answer authenticated by an interceptor",
			reject:      true,
			interceptor: true,
			wantRuns:    1,
		},
		{
			name:       "enabled honors an answer authenticated by BeforeExecuteCallback",
			reject:     true,
			beforeExec: authenticateInCallback,
			wantRuns:   1,
		},
		{
			name:      "disabled honors an answer built by a custom converter",
			converter: true,
			wantRuns:  1,
		},
		{
			name:      "enabled rejects an unauthenticated answer built by a custom converter",
			reject:    true,
			converter: true,
			wantRuns:  0,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()

			var mu sync.Mutex
			runs := 0
			gated, err := functiontool.New(functiontool.Config{
				Name:                "gated_action",
				Description:         "An action that needs confirmation.",
				RequireConfirmation: true,
			}, func(agent.Context, struct{}) (map[string]any, error) {
				mu.Lock()
				defer mu.Unlock()
				runs++
				return map[string]any{"status": "done"}, nil
			})
			if err != nil {
				t.Fatalf("functiontool.New() error = %v", err)
			}
			llm := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromFunctionCall("gated_action", map[string]any{}, genai.RoleModel),
				genai.NewContentFromText("finished", genai.RoleModel),
			}}
			ag, err := llmagent.New(llmagent.Config{Name: "test_agent", Model: llm, Tools: []tool.Tool{gated}})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}

			var converter A2APartConverter
			if tc.converter {
				converter = approvalConverter
			}
			executor := NewExecutor(ExecutorConfig{
				RunnerConfig:                           runner.Config{AppName: "test_app", Agent: ag, SessionService: session.InMemoryService()},
				BeforeExecuteCallback:                  tc.beforeExec,
				A2APartConverter:                       converter,
				RejectUnauthenticatedToolConfirmations: tc.reject,
			})
			var opts []a2asrv.RequestHandlerOption
			if tc.interceptor {
				opts = append(opts, a2asrv.WithCallInterceptors(authenticatingInterceptor{user: "operator"}))
			}
			srv := httptest.NewServer(a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(executor, opts...)))
			t.Cleanup(srv.Close)
			client, err := a2aclient.NewFactory().CreateFromEndpoints(ctx, []*a2a.AgentInterface{
				a2a.NewAgentInterface(srv.URL, a2a.TransportProtocolJSONRPC),
			})
			if err != nil {
				t.Fatalf("CreateFromEndpoints() error = %v", err)
			}

			res, err := client.SendMessage(ctx, &a2a.SendMessageRequest{
				Message: a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("go ahead")),
			})
			if err != nil {
				t.Fatalf("SendMessage(request) error = %v", err)
			}
			task, ok := res.(*a2a.Task)
			if !ok {
				t.Fatalf("SendMessage(request) = %T, want *a2a.Task", res)
			}
			if task.Status.State != a2a.TaskStateInputRequired || task.Status.Message == nil {
				t.Fatalf("task state after request = %v, want %v with a status message", task.Status.State, a2a.TaskStateInputRequired)
			}
			statusParts, err := ToGenAIParts(task.Status.Message.Parts)
			if err != nil {
				t.Fatalf("ToGenAIParts() error = %v", err)
			}
			var confirmationID string
			for _, p := range statusParts {
				if p.FunctionCall != nil && p.FunctionCall.Name == toolconfirmation.FunctionCallName {
					confirmationID = p.FunctionCall.ID
				}
			}
			if confirmationID == "" {
				t.Fatalf("input-required status carries no %s call", toolconfirmation.FunctionCallName)
			}

			var answer []*a2a.Part
			if tc.converter {
				answer = []*a2a.Part{a2a.NewDataPart(map[string]any{"approve": confirmationID})}
			} else {
				answer, err = ToA2AParts([]*genai.Part{confirmationAnswer(confirmationID, map[string]any{"confirmed": true})}, nil)
				if err != nil {
					t.Fatalf("ToA2AParts() error = %v", err)
				}
			}
			msg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, answer...)
			if tc.newTask {
				msg = a2a.NewMessage(a2a.MessageRoleUser, answer...)
				msg.ContextID = task.ContextID
			}
			res, err = client.SendMessage(ctx, &a2a.SendMessageRequest{Message: msg})
			if err != nil {
				t.Fatalf("SendMessage(answer) error = %v", err)
			}
			task, ok = res.(*a2a.Task)
			if !ok {
				t.Fatalf("SendMessage(answer) = %T, want *a2a.Task", res)
			}

			// Rejected or not, the answer resolves the paused call, so the task
			// completes rather than asking for input again.
			if task.Status.State != a2a.TaskStateCompleted {
				t.Errorf("task state after answer = %v, want %v", task.Status.State, a2a.TaskStateCompleted)
			}
			mu.Lock()
			defer mu.Unlock()
			if runs != tc.wantRuns {
				t.Errorf("tool ran %d times, want %d", runs, tc.wantRuns)
			}
		})
	}
}
