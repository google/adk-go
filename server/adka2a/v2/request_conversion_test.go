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
	"iter"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

// runCall is what the executor passed to Runner.Run.
type runCall struct {
	userID    string
	sessionID string
	content   *genai.Content
	cfg       agent.RunConfig
}

// recordingProvider returns a RunnerProvider whose runner passes every Run call
// to record and yields no events.
func recordingProvider(record func(runCall)) RunnerProvider {
	runnerConfig := RunnerConfig{
		AppName:        "test",
		Agent:          utils.Must(agent.New(agent.Config{Name: "agent"})),
		SessionService: session.InMemoryService(),
	}
	return func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
		return runnerConfig, &testRunner{
			runFunc: func(_ context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error] {
				record(runCall{userID: userID, sessionID: sessionID, content: msg, cfg: cfg})
				return func(func(*session.Event, error) bool) {}
			},
		}, nil
	}
}

// executeOnce runs one Execute call with a recording runner and returns the
// single Run call the executor made.
func executeOnce(ctx context.Context, t *testing.T, config ExecutorConfig, execCtx *a2asrv.ExecutorContext) runCall {
	t.Helper()
	var calls []runCall
	config.RunnerProvider = recordingProvider(func(c runCall) { calls = append(calls, c) })
	for _, err := range NewExecutor(config).Execute(ctx, execCtx) {
		if err != nil {
			t.Fatalf("Execute() error = %v", err)
		}
	}
	if len(calls) != 1 {
		t.Fatalf("Execute() made %d Run calls, want 1", len(calls))
	}
	return calls[0]
}

func newRequest(metadata map[string]any) *a2asrv.ExecutorContext {
	return &a2asrv.ExecutorContext{
		ContextID: "ctx-1",
		TaskID:    a2a.NewTaskID(),
		Message:   a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("hi")),
		Metadata:  metadata,
	}
}

func TestExecute_NewMessageRoleIsUser(t *testing.T) {
	upperCase := func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
		return []*genai.Part{genai.NewPartFromText(strings.ToUpper(part.Text()))}, nil
	}
	tests := []struct {
		name      string
		role      a2a.MessageRole
		parts     []*a2a.Part
		converter A2APartConverter
		wantTexts []string
	}{
		{name: "default converter", role: a2a.MessageRoleAgent, parts: []*a2a.Part{a2a.NewTextPart("a"), a2a.NewTextPart("b")}, wantTexts: []string{"a", "b"}},
		{name: "custom converter", role: a2a.MessageRoleAgent, parts: []*a2a.Part{a2a.NewTextPart("a"), a2a.NewTextPart("b")}, converter: upperCase, wantTexts: []string{"A", "B"}},
		{name: "no parts", role: a2a.MessageRoleAgent, parts: nil, wantTexts: nil},
		{name: "unspecified role", role: a2a.MessageRoleUnspecified, parts: []*a2a.Part{a2a.NewTextPart("a")}, wantTexts: []string{"a"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			execCtx := newRequest(nil)
			execCtx.Message = a2a.NewMessage(tc.role, tc.parts...)

			got := executeOnce(t.Context(), t, ExecutorConfig{A2APartConverter: tc.converter}, execCtx)

			if got.content.Role != genai.RoleUser {
				t.Errorf("Run() msg.Role = %q, want %q", got.content.Role, genai.RoleUser)
			}
			var gotTexts []string
			for _, p := range got.content.Parts {
				gotTexts = append(gotTexts, p.Text)
			}
			if diff := cmp.Diff(tc.wantTexts, gotTexts); diff != "" {
				t.Errorf("Run() msg part texts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: the run's new message keeps only the first part of a converter's
// result, or the conversion stops at a part the converter dropped.
func TestDefaultRequestConverter_SeveralPartsPerRequestPart(t *testing.T) {
	conv := func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
		switch part.Text() {
		case "q1":
			return []*genai.Part{genai.NewPartFromText("a"), genai.NewPartFromText("b")}, nil
		case "q2":
			return nil, nil
		default:
			return []*genai.Part{genai.NewPartFromText("c")}, nil
		}
	}
	execCtx := newRequest(nil)
	execCtx.Message = a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("q1"), a2a.NewTextPart("q2"), a2a.NewTextPart("q3"))

	got := executeOnce(t.Context(), t, ExecutorConfig{A2APartConverter: conv}, execCtx)

	if got.content.Role != genai.RoleUser {
		t.Errorf("Run() msg.Role = %q, want %q", got.content.Role, genai.RoleUser)
	}
	var gotTexts []string
	for _, p := range got.content.Parts {
		gotTexts = append(gotTexts, p.Text)
	}
	if diff := cmp.Diff([]string{"a", "b", "c"}, gotTexts); diff != "" {
		t.Errorf("Run() msg part texts mismatch (-want +got):\n%s", diff)
	}
}

func TestExecute_UnauthenticatedUserNameIgnored(t *testing.T) {
	ctx, callCtx := a2asrv.NewCallContext(t.Context(), nil)
	callCtx.User = &a2asrv.User{Name: "victim@example.com", Authenticated: false}

	got := executeOnce(ctx, t, ExecutorConfig{}, newRequest(nil))

	if got.userID != "A2A_USER_ctx-1" || got.sessionID != "ctx-1" {
		t.Errorf("Run() userID, sessionID = %q, %q, want %q, %q", got.userID, got.sessionID, "A2A_USER_ctx-1", "ctx-1")
	}
}

func TestExecute_FallbackUserWithoutUsableCallContextUser(t *testing.T) {
	tests := []struct {
		name string
		ctx  func(context.Context) context.Context
	}{
		{name: "no call context", ctx: func(ctx context.Context) context.Context { return ctx }},
		{name: "nil user", ctx: func(ctx context.Context) context.Context {
			ctx, callCtx := a2asrv.NewCallContext(ctx, nil)
			callCtx.User = nil
			return ctx
		}},
		{name: "authenticated user with empty name", ctx: func(ctx context.Context) context.Context {
			ctx, callCtx := a2asrv.NewCallContext(ctx, nil)
			callCtx.User = a2asrv.NewAuthenticatedUser("", nil)
			return ctx
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := executeOnce(tc.ctx(t.Context()), t, ExecutorConfig{}, newRequest(nil))

			if got.userID != "A2A_USER_ctx-1" {
				t.Errorf("Run() userID = %q, want %q", got.userID, "A2A_USER_ctx-1")
			}
		})
	}
}
