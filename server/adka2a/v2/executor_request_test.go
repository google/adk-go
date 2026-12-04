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
	"io"
	"iter"
	"strings"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

const (
	hookAppName   = "test"
	hookTaskID    = a2a.TaskID("task-1")
	hookContextID = "ctx-1"
	hookUserID    = "A2A_USER_ctx-1"
)

// scriptedRun is a runner double: every Run call is recorded and yields the
// configured events, then failWith when it is set. It never writes the session.
type scriptedRun struct {
	sessions session.Service
	events   []*session.Event
	failWith error

	mu      sync.Mutex
	calls   []runCall
	yielded int
}

func newScriptedRun(events ...*session.Event) *scriptedRun {
	return &scriptedRun{sessions: session.InMemoryService(), events: events}
}

func (s *scriptedRun) provider() RunnerProvider {
	cfg := RunnerConfig{
		AppName:        hookAppName,
		Agent:          utils.Must(agent.New(agent.Config{Name: "test"})),
		SessionService: s.sessions,
	}
	return func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
		return cfg, &testRunner{runFunc: s.run}, nil
	}
}

func (s *scriptedRun) run(_ context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error] {
	s.mu.Lock()
	s.calls = append(s.calls, runCall{userID: userID, sessionID: sessionID, content: msg, cfg: cfg})
	s.mu.Unlock()
	return func(yield func(*session.Event, error) bool) {
		for _, event := range s.events {
			s.mu.Lock()
			s.yielded++
			s.mu.Unlock()
			if !yield(event, nil) {
				return
			}
		}
		if s.failWith != nil {
			yield(nil, s.failWith)
		}
	}
}

func (s *scriptedRun) runCalls() []runCall {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]runCall(nil), s.calls...)
}

func (s *scriptedRun) yieldedCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.yielded
}

// executeResult is everything one Execute call yielded.
type executeResult struct {
	events []a2a.Event
	errs   []error
}

func collect(ctx context.Context, executor *Executor, execCtx *a2asrv.ExecutorContext) executeResult {
	var res executeResult
	for event, err := range executor.Execute(ctx, execCtx) {
		if err != nil {
			res.errs = append(res.errs, err)
			continue
		}
		res.events = append(res.events, event)
	}
	return res
}

// newHookRequest is a request for task-1 in ctx-1 with the user text "hi";
// it starts a new task.
func newHookRequest() *a2asrv.ExecutorContext {
	info := a2a.TaskInfo{TaskID: hookTaskID, ContextID: hookContextID}
	return &a2asrv.ExecutorContext{
		TaskID:    hookTaskID,
		ContextID: hookContextID,
		Message:   a2a.NewMessageForTask(a2a.MessageRoleUser, info, a2a.NewTextPart("hi")),
	}
}

func stateName(state a2a.TaskState) string {
	return strings.ToLower(strings.TrimPrefix(string(state), "TASK_STATE_"))
}

// describe names each event by kind and state, for example "status:working".
func describe(events []a2a.Event) []string {
	var out []string
	for _, event := range events {
		switch v := event.(type) {
		case *a2a.Task:
			out = append(out, "task:"+stateName(v.Status.State))
		case *a2a.TaskStatusUpdateEvent:
			out = append(out, "status:"+stateName(v.Status.State))
		case *a2a.TaskArtifactUpdateEvent:
			out = append(out, "artifact")
		default:
			out = append(out, fmt.Sprintf("%T", event))
		}
	}
	return out
}

func lastStatus(t *testing.T, events []a2a.Event) *a2a.TaskStatusUpdateEvent {
	t.Helper()
	if len(events) == 0 {
		t.Fatal("Execute() yielded no events, want a final status update")
	}
	status, ok := events[len(events)-1].(*a2a.TaskStatusUpdateEvent)
	if !ok {
		t.Fatalf("last event = %T, want *a2a.TaskStatusUpdateEvent", events[len(events)-1])
	}
	return status
}

func statusTexts(status *a2a.TaskStatusUpdateEvent) []string {
	if status.Status.Message == nil {
		return nil
	}
	var texts []string
	for _, part := range status.Status.Message.Parts {
		texts = append(texts, part.Text())
	}
	return texts
}

// wantInvocationMeta is the metadata of a status update of a run under the
// default ids, with the extension key every status update carries.
func wantInvocationMeta() map[string]any {
	return map[string]any{
		"adk_app_name":   hookAppName,
		"adk_user_id":    hookUserID,
		"adk_session_id": hookContextID,
		ADKExtensionURI:  wantExtensionValue(),
	}
}

// wantExtensionValue is the value the executor writes under ADKExtensionURI.
func wantExtensionValue() map[string]any { return map[string]any{"adk_agent_executor_v2": true} }

func contentText(c *genai.Content) string {
	if c == nil || len(c.Parts) == 0 {
		return ""
	}
	return c.Parts[0].Text
}

func TestExecute_RejectsIncompleteRequest(t *testing.T) {
	testCases := []struct {
		name    string
		edit    func(*a2asrv.ExecutorContext)
		wantErr string
	}{
		{
			name:    "no message is reported before no task ID",
			edit:    func(r *a2asrv.ExecutorContext) { r.Message, r.TaskID = nil, "" },
			wantErr: "message not provided",
		},
		{
			name:    "no task ID",
			edit:    func(r *a2asrv.ExecutorContext) { r.TaskID = "" },
			wantErr: "task ID not provided",
		},
		{
			name:    "no context ID",
			edit:    func(r *a2asrv.ExecutorContext) { r.ContextID = "" },
			wantErr: "context ID not provided",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			providerCalls, beforeCalls := 0, 0
			run := newScriptedRun()
			provider := run.provider()
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider: func(ctx context.Context, r *a2asrv.ExecutorContext, p *plugin.Plugin) (RunnerConfig, Runner, error) {
					providerCalls++
					return provider(ctx, r, p)
				},
				BeforeExecuteCallback: func(ctx context.Context, _ *a2asrv.ExecutorContext) (context.Context, error) {
					beforeCalls++
					return ctx, nil
				},
			})
			req := newHookRequest()
			tc.edit(req)

			res := collect(t.Context(), executor, req)

			if len(res.errs) != 1 || res.errs[0].Error() != tc.wantErr {
				t.Fatalf("Execute() errors = %v, want exactly [%s]", res.errs, tc.wantErr)
			}
			if !errors.Is(res.errs[0], a2a.ErrInvalidParams) {
				t.Errorf("Execute() error %v does not wrap a2a.ErrInvalidParams", res.errs[0])
			}
			if len(res.events) != 0 {
				t.Errorf("Execute() events = %v, want none", describe(res.events))
			}
			if providerCalls != 0 || beforeCalls != 0 {
				t.Errorf("RunnerProvider called %d times and BeforeExecuteCallback %d times, want 0 and 0", providerCalls, beforeCalls)
			}
		})
	}
}

func TestExecute_RechecksRequestAfterBeforeExecuteCallback(t *testing.T) {
	testCases := []struct {
		name    string
		edit    func(*a2asrv.ExecutorContext)
		wantErr string
	}{
		{name: "message removed", edit: func(r *a2asrv.ExecutorContext) { r.Message = nil }, wantErr: "message not provided"},
		{name: "task ID removed", edit: func(r *a2asrv.ExecutorContext) { r.TaskID = "" }, wantErr: "task ID not provided"},
	}
	newExecutor := func(run *scriptedRun, edit func(*a2asrv.ExecutorContext)) *Executor {
		return NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider:     run.provider(),
			BeforeExecuteCallback: func(ctx context.Context, r *a2asrv.ExecutorContext) (context.Context, error) {
				edit(r)
				return ctx, nil
			},
		})
	}
	for _, tc := range testCases {
		t.Run(tc.name+", legacy stream publishes the failure", func(t *testing.T) {
			run := newScriptedRun()

			res := collect(t.Context(), newExecutor(run, tc.edit), newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if diff := cmp.Diff([]string{"task:submitted", "status:failed"}, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			failed := lastStatus(t, res.events)
			if failed.TaskID != hookTaskID || failed.ContextID != hookContextID {
				t.Errorf("failed update ids = (%s, %s), want the announced (%s, %s)", failed.TaskID, failed.ContextID, hookTaskID, hookContextID)
			}
			if diff := cmp.Diff([]string{tc.wantErr}, statusTexts(failed)); diff != "" {
				t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
			}
			if _, err := run.sessions.Get(t.Context(), &session.GetRequest{AppName: hookAppName, UserID: hookUserID, SessionID: hookContextID}); err == nil {
				t.Error("sessions.Get() found a session, want none created")
			}
		})

		t.Run(tc.name+", new stream returns the failure", func(t *testing.T) {
			run := newScriptedRun()

			res := collect(requestADKExtension(t.Context()), newExecutor(run, tc.edit), newHookRequest())

			if len(res.errs) != 1 || res.errs[0].Error() != tc.wantErr {
				t.Fatalf("Execute() errors = %v, want exactly [%s]", res.errs, tc.wantErr)
			}
			if len(res.events) != 0 {
				t.Errorf("Execute() events = %v, want none", describe(res.events))
			}
			if _, err := run.sessions.Get(t.Context(), &session.GetRequest{AppName: hookAppName, UserID: hookUserID, SessionID: hookContextID}); err == nil {
				t.Error("sessions.Get() found a session, want none created")
			}
		})
	}
}

func TestExecute_ActivatesExtensionWhenRequested(t *testing.T) {
	const other = "https://example.com/other"
	testCases := []struct {
		name      string
		requested []string
		want      []string
	}{
		{name: "requested with another", requested: []string{ADKExtensionURI, other}, want: []string{ADKExtensionURI}},
		{name: "not requested", requested: []string{other}, want: nil},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun()
			executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})
			ctx, callCtx := a2asrv.NewCallContext(t.Context(), a2asrv.NewServiceParams(map[string][]string{a2a.SvcParamExtensions: tc.requested}))

			res := collect(ctx, executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if diff := cmp.Diff(tc.want, callCtx.Extensions().ActivatedURIs(), cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("ActivatedURIs() mismatch (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("no call context", func(t *testing.T) {
		run := newScriptedRun()
		executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})

		res := collect(t.Context(), executor, newHookRequest())

		if len(res.errs) != 0 {
			t.Fatalf("Execute() errors = %v, want none", res.errs)
		}
		if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:completed"}, describe(res.events)); diff != "" {
			t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestExecute_RunnerProviderFailureIsReturned(t *testing.T) {
	cause := errors.New("provider boom")
	newExecutor := func(beforeCalls *int) *Executor {
		return NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
				return RunnerConfig{}, nil, cause
			},
			BeforeExecuteCallback: func(ctx context.Context, _ *a2asrv.ExecutorContext) (context.Context, error) {
				*beforeCalls++
				return ctx, nil
			},
		})
	}

	t.Run("legacy stream publishes the failure", func(t *testing.T) {
		beforeCalls := 0

		res := collect(t.Context(), newExecutor(&beforeCalls), newHookRequest())

		if len(res.errs) != 0 {
			t.Fatalf("Execute() errors = %v, want none", res.errs)
		}
		if diff := cmp.Diff([]string{"task:submitted", "status:failed"}, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{cause.Error()}, statusTexts(lastStatus(t, res.events))); diff != "" {
			t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
		}
		if beforeCalls != 0 {
			t.Errorf("BeforeExecuteCallback called %d times, want 0", beforeCalls)
		}
	})

	t.Run("new stream returns the failure", func(t *testing.T) {
		beforeCalls := 0

		res := collect(requestADKExtension(t.Context()), newExecutor(&beforeCalls), newHookRequest())

		if len(res.errs) != 1 || res.errs[0].Error() != "failed to create a runner: provider boom" || !errors.Is(res.errs[0], cause) {
			t.Fatalf("Execute() errors = %v, want exactly one wrapping %q", res.errs, cause)
		}
		if len(res.events) != 0 {
			t.Errorf("Execute() events = %v, want none", describe(res.events))
		}
		if beforeCalls != 0 {
			t.Errorf("BeforeExecuteCallback called %d times, want 0", beforeCalls)
		}
	})
}

func TestExecute_UsesMessageReplacedByBeforeExecuteCallback(t *testing.T) {
	run := newScriptedRun()
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		BeforeExecuteCallback: func(ctx context.Context, r *a2asrv.ExecutorContext) (context.Context, error) {
			r.Message = a2a.NewMessageForTask(a2a.MessageRoleUser, r, a2a.NewTextPart("replaced"))
			return ctx, nil
		},
	})

	res := collect(t.Context(), executor, newHookRequest())

	calls := run.runCalls()
	if len(calls) != 1 {
		t.Fatalf("runner called %d times, want 1", len(calls))
	}
	if got := contentText(calls[0].content); got != "replaced" || calls[0].content.Role != genai.RoleUser {
		t.Errorf("runner content = %q with role %q, want %q with role user", got, calls[0].content.Role, "replaced")
	}
	task, ok := res.events[0].(*a2a.Task)
	if !ok {
		t.Fatalf("first event = %T, want *a2a.Task", res.events[0])
	}
	// The submitted Task is published before the callback runs, so it holds the request as the client sent it.
	if got := task.History[0].Parts[0].Text(); got != "hi" {
		t.Errorf("Task.History[0] text = %q, want %q", got, "hi")
	}
	if task.Metadata != nil {
		t.Errorf("Task metadata = %v, want nil", task.Metadata)
	}
}

func TestExecute_ResolvesSessionFromConverterIDs(t *testing.T) {
	converter := func(sessionID string) RequestConverter {
		return func(context.Context, *a2asrv.ExecutorContext, A2APartConverter) (RunRequest, error) {
			return RunRequest{UserID: "tenant-7", SessionID: sessionID, Content: genai.NewContentFromText("x", genai.RoleUser)}, nil
		}
	}

	t.Run("missing session is created", func(t *testing.T) {
		run := newScriptedRun()
		executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider(), RequestConverter: converter("sess-9")})

		res := collect(t.Context(), executor, newHookRequest())

		got, err := run.sessions.Get(t.Context(), &session.GetRequest{AppName: hookAppName, UserID: "tenant-7", SessionID: "sess-9"})
		if err != nil {
			t.Fatalf("sessions.Get(tenant-7, sess-9) error = %v, want the created session", err)
		}
		if n := len(maps2slice(got.Session.State().All())); n != 0 {
			t.Errorf("created session has %d state keys, want 0", n)
		}
		calls := run.runCalls()
		if len(calls) != 1 || calls[0].userID != "tenant-7" || calls[0].sessionID != "sess-9" {
			t.Fatalf("runner calls = %+v, want one with (tenant-7, sess-9)", calls)
		}
		if got := res.events[0].Meta(); got != nil {
			t.Errorf("Task metadata = %v, want nil", got)
		}
		want := map[string]any{"adk_app_name": hookAppName, "adk_user_id": "tenant-7", "adk_session_id": "sess-9"}
		if diff := cmp.Diff(want, res.events[1].Meta()); diff != "" {
			t.Errorf("working update metadata mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("existing session is reused", func(t *testing.T) {
		run := newScriptedRun()
		created, err := run.sessions.Create(t.Context(), &session.CreateRequest{AppName: hookAppName, UserID: "tenant-7", SessionID: "sess-9"})
		if err != nil {
			t.Fatalf("sessions.Create() error = %v", err)
		}
		if err := run.sessions.AppendEvent(t.Context(), created.Session, session.NewEvent(t.Context(), "inv-0")); err != nil {
			t.Fatalf("sessions.AppendEvent() error = %v", err)
		}
		executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider(), RequestConverter: converter("sess-9")})

		res := collect(t.Context(), executor, newHookRequest())

		if got := lastStatus(t, res.events).Status.State; got != a2a.TaskStateCompleted {
			t.Errorf("final state = %s, want completed", got)
		}
		got, err := run.sessions.Get(t.Context(), &session.GetRequest{AppName: hookAppName, UserID: "tenant-7", SessionID: "sess-9"})
		if err != nil {
			t.Fatalf("sessions.Get() error = %v", err)
		}
		if n := got.Session.Events().Len(); n != 1 {
			t.Errorf("session has %d events, want the 1 it had before the run", n)
		}
	})

	t.Run("empty session ID gets a generated session", func(t *testing.T) {
		run := newScriptedRun()
		executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider(), RequestConverter: converter("")})

		res := collect(t.Context(), executor, newHookRequest())

		calls := run.runCalls()
		if len(calls) != 1 || calls[0].sessionID == "" {
			t.Fatalf("runner calls = %+v, want one with a non-empty session id", calls)
		}
		sessionID := calls[0].sessionID
		if _, err := run.sessions.Get(t.Context(), &session.GetRequest{AppName: hookAppName, UserID: "tenant-7", SessionID: sessionID}); err != nil {
			t.Errorf("sessions.Get(tenant-7, %s) error = %v, want the session the run used", sessionID, err)
		}
		if got := res.events[0].Meta(); got != nil {
			t.Errorf("Task metadata = %v, want nil", got)
		}
		for i := 1; i < len(res.events); i++ {
			if got := res.events[i].Meta()["adk_session_id"]; got != sessionID {
				t.Errorf("event %d (%s) adk_session_id = %v, want %s", i, describe(res.events[i:i+1]), got, sessionID)
			}
		}
	})
}

func maps2slice(seq iter.Seq2[string, any]) []string {
	var keys []string
	for k := range seq {
		keys = append(keys, k)
	}
	return keys
}

func TestExecute_NewTaskSessionFailurePublishesTaskThenFailed(t *testing.T) {
	run := newScriptedRun()
	run.sessions = &testSessionService{Service: session.InMemoryService(), createErr: true}
	executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})

	res := collect(t.Context(), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:failed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if taskMeta := res.events[0].Meta(); taskMeta != nil {
		t.Errorf("Task metadata = %v, want nil", taskMeta)
	}
	failed := lastStatus(t, res.events)
	if failed.Metadata != nil {
		t.Errorf("failed metadata = %v, want nil", failed.Metadata)
	}
	if diff := cmp.Diff([]string{"failed to create a session: session creation failed"}, statusTexts(failed)); diff != "" {
		t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
	}
	if _, ok := failed.Status.Message.Parts[0].Meta()[metadataIsErrMessageKey]; ok {
		t.Errorf("failed part has %s, want none", metadataIsErrMessageKey)
	}
	if n := len(run.runCalls()); n != 0 {
		t.Errorf("runner called %d times, want 0", n)
	}
}

func TestExecute_RunsWithWhatRequestConverterReturned(t *testing.T) {
	run := newScriptedRun()
	var gotMessageText, gotPartText string
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		RunConfig:          agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		A2APartConverter: func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) {
			return []*genai.Part{genai.NewPartFromText("sentinel")}, nil
		},
		RequestConverter: func(ctx context.Context, execCtx *a2asrv.ExecutorContext, partConverter A2APartConverter) (RunRequest, error) {
			gotMessageText = execCtx.Message.Parts[0].Text()
			parts, err := partConverter(ctx, execCtx.Message, a2a.NewTextPart("p"))
			if err != nil {
				return RunRequest{}, err
			}
			gotPartText = parts[0].Text
			return RunRequest{
				UserID:    "u",
				SessionID: "s",
				Content:   &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{genai.NewPartFromText("custom")}},
				RunConfig: agent.RunConfig{StreamingMode: agent.StreamingModeNone, MaxLLMCalls: 7},
			}, nil
		},
	})
	req := newHookRequest()
	req.Metadata = map[string]any{"m": 1}

	collect(t.Context(), executor, req)

	calls := run.runCalls()
	if len(calls) != 1 {
		t.Fatalf("runner called %d times, want 1", len(calls))
	}
	call := calls[0]
	if call.content.Role != genai.RoleModel || contentText(call.content) != "custom" {
		t.Errorf("runner content = %q with role %q, want %q with role model", contentText(call.content), call.content.Role, "custom")
	}
	if call.cfg.StreamingMode != agent.StreamingModeNone || call.cfg.MaxLLMCalls != 7 {
		t.Errorf("runner RunConfig = %+v, want StreamingMode=%q MaxLLMCalls=7", call.cfg, agent.StreamingModeNone)
	}
	if gotMessageText != "hi" || gotPartText != "sentinel" {
		t.Errorf("converter saw message %q and part converter result %q, want %q and %q", gotMessageText, gotPartText, "hi", "sentinel")
	}
}

func TestExecute_RequestConverterFailureFailsTask(t *testing.T) {
	content := genai.NewContentFromText("x", genai.RoleUser)
	testCases := []struct {
		name       string
		run        RunRequest
		err        error
		storedTask bool
		wantEvents []string
		wantText   string
	}{
		{name: "error", err: errors.New("converter boom"), wantEvents: []string{"task:submitted", "status:failed"}, wantText: "converter boom"},
		{name: "wrapped error", err: fmt.Errorf("wrap: %w", io.EOF), wantEvents: []string{"task:submitted", "status:failed"}, wantText: "wrap: EOF"},
		{name: "empty user ID", run: RunRequest{Content: content}, wantEvents: []string{"task:submitted", "status:failed"}, wantText: "request converter returned an empty user ID"},
		{name: "no content", run: RunRequest{UserID: "u"}, wantEvents: []string{"task:submitted", "status:failed"}, wantText: "request converter returned no content"},
		{name: "error for a stored task", err: errors.New("converter boom"), storedTask: true, wantEvents: []string{"status:failed"}, wantText: "converter boom"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun()
			afterCalls := 0
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     run.provider(),
				RequestConverter: func(context.Context, *a2asrv.ExecutorContext, A2APartConverter) (RunRequest, error) {
					return tc.run, tc.err
				},
				AfterExecuteCallback: func(ExecutorContext, *a2a.TaskStatusUpdateEvent, error) error {
					afterCalls++
					return nil
				},
			})
			req := newHookRequest()
			if tc.storedTask {
				req.StoredTask = &a2a.Task{ID: hookTaskID, ContextID: hookContextID, Status: a2a.TaskStatus{State: a2a.TaskStateWorking}}
			}

			res := collect(t.Context(), executor, req)

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if diff := cmp.Diff(tc.wantEvents, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			failed := lastStatus(t, res.events)
			if diff := cmp.Diff([]string{tc.wantText}, statusTexts(failed)); diff != "" {
				t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
			}
			if failed.Status.Message.Role != a2a.MessageRoleAgent {
				t.Errorf("failed message role = %v, want agent", failed.Status.Message.Role)
			}
			if _, ok := failed.Status.Message.Parts[0].Meta()[metadataIsErrMessageKey]; ok {
				t.Errorf("failed part has %s, want none", metadataIsErrMessageKey)
			}
			if failed.Metadata != nil {
				t.Errorf("failed metadata = %v, want nil", failed.Metadata)
			}
			if n := len(run.runCalls()); n != 0 {
				t.Errorf("runner called %d times, want 0", n)
			}
			list, err := run.sessions.List(t.Context(), &session.ListRequest{AppName: hookAppName})
			if err != nil {
				t.Fatalf("sessions.List() error = %v", err)
			}
			if len(list.Sessions) != 0 {
				t.Errorf("session service holds %d sessions, want 0", len(list.Sessions))
			}
			if afterCalls != 0 {
				t.Errorf("AfterExecuteCallback called %d times, want 0", afterCalls)
			}
		})
	}
}

func TestDefaultRequestConverter_WrapsConversionFailure(t *testing.T) {
	sentinel := errors.New("bad part")
	partConverter := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) { return nil, sentinel }

	got, err := DefaultRequestConverter(agent.RunConfig{})(t.Context(), newHookRequest(), partConverter)

	if err == nil || err.Error() != "a2a message conversion failed: bad part" || !errors.Is(err, sentinel) {
		t.Fatalf("DefaultRequestConverter() error = %v, want %q wrapping the cause", err, "a2a message conversion failed: bad part")
	}
	if diff := cmp.Diff(RunRequest{}, got); diff != "" {
		t.Errorf("DefaultRequestConverter() result mismatch (-want +got):\n%s", diff)
	}
}

func TestExecute_CancellationIsReturnedNotPublished(t *testing.T) {
	textEvent := func() *session.Event {
		return &session.Event{LLMResponse: modelResponseFromParts(genai.NewPartFromText("a"))}
	}
	testCases := []struct {
		name string
		// setup returns the config hooks and whether the context is canceled before Execute.
		setup          func(cancel context.CancelFunc, run *scriptedRun) ExecutorConfig
		cancelFirst    bool
		wantCanceled   bool
		wantErrText    string
		wantEvents     []string
		wantFailedText string
	}{
		{
			name:        "request converter reports the canceled context",
			cancelFirst: true,
			setup: func(_ context.CancelFunc, _ *scriptedRun) ExecutorConfig {
				return ExecutorConfig{ExposeErrorDetails: true, RequestConverter: func(ctx context.Context, _ *a2asrv.ExecutorContext, _ A2APartConverter) (RunRequest, error) {
					return RunRequest{}, ctx.Err()
				}}
			},
			wantCanceled: true,
		},
		{
			name: "provider wraps context.Canceled",
			setup: func(context.CancelFunc, *scriptedRun) ExecutorConfig {
				return ExecutorConfig{ExposeErrorDetails: true, ADKEventConverterProvider: func(context.Context, a2a.TaskInfo, GenAIPartConverter) (ADKEventConverter, error) {
					return nil, fmt.Errorf("provider: %w", context.Canceled)
				}}
			},
			wantCanceled: true,
			wantEvents:   []string{"task:submitted", "status:working"},
		},
		{
			name: "event converter cancels",
			setup: func(cancel context.CancelFunc, run *scriptedRun) ExecutorConfig {
				run.events = []*session.Event{textEvent()}
				return ExecutorConfig{ExposeErrorDetails: true, ADKEventConverterProvider: func(context.Context, a2a.TaskInfo, GenAIPartConverter) (ADKEventConverter, error) {
					return func(ctx context.Context, _ *session.Event) ([]a2a.Event, error) {
						cancel()
						return nil, ctx.Err()
					}, nil
				}}
			},
			wantCanceled: true,
			wantEvents:   []string{"task:submitted", "status:working"},
		},
		{
			name: "runner yields context.Canceled",
			setup: func(_ context.CancelFunc, run *scriptedRun) ExecutorConfig {
				run.failWith = context.Canceled
				return ExecutorConfig{}
			},
			wantCanceled: true,
			wantEvents:   []string{"task:submitted", "status:working"},
		},
		{
			name:        "canceled context with an unrelated error",
			cancelFirst: true,
			setup: func(context.CancelFunc, *scriptedRun) ExecutorConfig {
				return ExecutorConfig{ExposeErrorDetails: true, RequestConverter: func(context.Context, *a2asrv.ExecutorContext, A2APartConverter) (RunRequest, error) {
					return RunRequest{}, errors.New("boom")
				}}
			},
			wantErrText: "boom",
		},
		{
			name: "deadline exceeded is a failure",
			setup: func(_ context.CancelFunc, run *scriptedRun) ExecutorConfig {
				run.events = []*session.Event{textEvent()}
				return ExecutorConfig{ExposeErrorDetails: true, ADKEventConverterProvider: func(context.Context, a2a.TaskInfo, GenAIPartConverter) (ADKEventConverter, error) {
					return func(context.Context, *session.Event) ([]a2a.Event, error) {
						return nil, fmt.Errorf("slow: %w", context.DeadlineExceeded)
					}, nil
				}}
			},
			wantEvents:     []string{"task:submitted", "status:working", "status:failed"},
			wantFailedText: "slow: context deadline exceeded",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(requestADKExtension(t.Context()))
			defer cancel()
			run := newScriptedRun()
			cfg := tc.setup(cancel, run)
			cfg.RunnerProvider = run.provider()
			afterCalls := 0
			cfg.AfterExecuteCallback = func(ExecutorContext, *a2a.TaskStatusUpdateEvent, error) error {
				afterCalls++
				return nil
			}
			if tc.cancelFirst {
				cancel()
			}

			res := collect(ctx, NewExecutor(cfg), newHookRequest())

			if diff := cmp.Diff(tc.wantEvents, describe(res.events)); diff != "" {
				t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			if tc.wantFailedText != "" {
				if len(res.errs) != 0 {
					t.Fatalf("Execute() errors = %v, want none", res.errs)
				}
				if diff := cmp.Diff([]string{tc.wantFailedText}, statusTexts(lastStatus(t, res.events))); diff != "" {
					t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
				}
				return
			}
			if len(res.errs) != 1 {
				t.Fatalf("Execute() errors = %v, want exactly one", res.errs)
			}
			if tc.wantCanceled && !errors.Is(res.errs[0], context.Canceled) {
				t.Errorf("Execute() error = %v, want one wrapping context.Canceled", res.errs[0])
			}
			if tc.wantErrText != "" && res.errs[0].Error() != tc.wantErrText {
				t.Errorf("Execute() error = %q, want %q", res.errs[0], tc.wantErrText)
			}
			if afterCalls != 0 {
				t.Errorf("AfterExecuteCallback called %d times, want 0", afterCalls)
			}
		})
	}
}

func TestExecutor_Cancel_WithoutTaskIDYieldsErrorOnly(t *testing.T) {
	executor := NewExecutor(ExecutorConfig{})

	res := executeResult{}
	for event, err := range executor.Cancel(t.Context(), &a2asrv.ExecutorContext{ContextID: hookContextID}) {
		if err != nil {
			res.errs = append(res.errs, err)
			continue
		}
		res.events = append(res.events, event)
	}

	if len(res.events) != 0 {
		t.Errorf("Cancel() yielded events %v, want none", describe(res.events))
	}
	if len(res.errs) != 1 || res.errs[0].Error() != "A2A cancellation must have a task ID" {
		t.Fatalf("Cancel() errors = %v, want one error \"A2A cancellation must have a task ID\"", res.errs)
	}
	if !errors.Is(res.errs[0], a2a.ErrInvalidParams) {
		t.Errorf("Cancel() error %v does not wrap a2a.ErrInvalidParams", res.errs[0])
	}
	if errors.Is(res.errs[0], a2a.ErrInvalidRequest) {
		t.Errorf("Cancel() error %v wraps a2a.ErrInvalidRequest, want only a2a.ErrInvalidParams", res.errs[0])
	}
}

// A consumer that stops reading, as `break` in a range loop over Execute does, gets no further event, and the
// runner is not asked for another event.
// Fails if: Execute treats the stop as a failure and yields a final status after yield returned false.
func TestExecute_StopsWhenConsumerStops(t *testing.T) {
	t.Run("legacy stream, stop at the first status update with a message", func(t *testing.T) {
		run := newScriptedRun(textEvent("one"), textEvent("two"))
		executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})

		var got []a2a.Event
		executor.Execute(t.Context(), newHookRequest())(func(event a2a.Event, err error) bool {
			if err != nil {
				t.Errorf("Execute() error = %v, want none", err)
			}
			got = append(got, event)
			update, isStatus := event.(*a2a.TaskStatusUpdateEvent)
			return !isStatus || update.Status.Message == nil
		})

		if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working"}, describe(got)); diff != "" {
			t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if n := run.yieldedCount(); n != 1 {
			t.Errorf("runner yielded %d events, want 1", n)
		}
	})

	t.Run("new stream, stop at the first artifact", func(t *testing.T) {
		run := newScriptedRun(textEvent("one"), textEvent("two"))
		executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})

		var got []a2a.Event
		executor.Execute(requestADKExtension(t.Context()), newHookRequest())(func(event a2a.Event, err error) bool {
			if err != nil {
				t.Errorf("Execute() error = %v, want none", err)
			}
			got = append(got, event)
			_, isArtifact := event.(*a2a.TaskArtifactUpdateEvent)
			return !isArtifact
		})

		if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact"}, describe(got)); diff != "" {
			t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if n := run.yieldedCount(); n != 1 {
			t.Errorf("runner yielded %d events, want 1", n)
		}
	})
}

// The new stream writes {adk_agent_executor_v2: true} under ADKExtensionURI on every task, status update and artifact
// update, and every event gets its own value object, so a consumer that edits one event's value changes no other
// event, in the same run or in a concurrent one. Cancel writes no metadata.
// Fails if: artifact updates get no key, metaWithADKExtension shares one value map between calls, or Cancel adds the
// key.
func TestExecute_EventsCarryDistinctExtensionValueMaps(t *testing.T) {
	t.Run("one run and its cancellation", func(t *testing.T) {
		run := newScriptedRun(textEvent("one"), textEvent("two"))
		executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())
		var canceled []a2a.Event
		for event, err := range executor.Cancel(t.Context(), &a2asrv.ExecutorContext{TaskID: hookTaskID, ContextID: hookContextID}) {
			if err != nil {
				t.Fatalf("Cancel() error = %v, want none", err)
			}
			canceled = append(canceled, event)
		}

		if len(res.errs) != 0 {
			t.Fatalf("Execute() errors = %v, want none", res.errs)
		}
		if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "artifact", "status:completed"}, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"status:canceled"}, describe(canceled)); diff != "" {
			t.Fatalf("Cancel() events mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(map[string]any{"adk_agent_executor_v2": true}, res.events[0].Meta()[ADKExtensionURI]); diff != "" {
			t.Fatalf("submitted task extension value mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(map[string]any{"adk_agent_executor_v2": true}, res.events[2].Meta()[ADKExtensionURI]); diff != "" {
			t.Fatalf("first artifact update extension value mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(map[string]any{"adk_agent_executor_v2": true}, res.events[3].Meta()[ADKExtensionURI]); diff != "" {
			t.Fatalf("second artifact update extension value mismatch (-want +got):\n%s", diff)
		}

		inner, ok := res.events[0].Meta()[ADKExtensionURI].(map[string]any)
		if !ok {
			t.Fatalf("submitted task extension value is %T, want map[string]any", res.events[0].Meta()[ADKExtensionURI])
		}
		inner["adk_agent_executor_v2"] = false
		inner["mutated"] = true
		artifactInner, ok := res.events[2].Meta()[ADKExtensionURI].(map[string]any)
		if !ok {
			t.Fatalf("first artifact update extension value is %T, want map[string]any", res.events[2].Meta()[ADKExtensionURI])
		}
		artifactInner["adk_agent_executor_v2"] = false
		artifactInner["mutated"] = true

		if diff := cmp.Diff(map[string]any{"adk_agent_executor_v2": true}, res.events[1].Meta()[ADKExtensionURI]); diff != "" {
			t.Errorf("working update extension value after editing the task's (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(map[string]any{"adk_agent_executor_v2": true}, res.events[3].Meta()[ADKExtensionURI]); diff != "" {
			t.Errorf("second artifact update extension value after editing the first's (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(map[string]any{"adk_agent_executor_v2": true}, res.events[4].Meta()[ADKExtensionURI]); diff != "" {
			t.Errorf("completed update extension value after editing the task's (-want +got):\n%s", diff)
		}
		if got := canceled[0].Meta(); got != nil {
			t.Errorf("canceled update metadata = %v, want nil", got)
		}
	})

	t.Run("concurrent runs", func(t *testing.T) {
		var wg sync.WaitGroup
		for i := range 2 {
			wg.Go(func() {
				run := newScriptedRun(textEvent("one"))
				executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})
				req := newHookRequest()
				req.TaskID = a2a.TaskID(fmt.Sprintf("task-%d", i))

				res := collect(requestADKExtension(t.Context()), executor, req)

				for _, event := range res.events {
					if inner, ok := event.Meta()[ADKExtensionURI].(map[string]any); ok {
						inner["mutated"] = true
					}
				}
				if len(res.errs) != 0 || len(res.events) != 4 {
					t.Errorf("run %d: Execute() yielded %v and errors %v, want 4 events and no error", i, describe(res.events), res.errs)
				}
			})
		}
		wg.Wait()
	})
}
