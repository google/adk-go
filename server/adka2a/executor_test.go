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
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/a2a"
	"github.com/a2aproject/a2a-go/a2asrv"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	v2 "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

const (
	wrapperTaskID    = a2a.TaskID("task-1")
	wrapperContextID = "ctx-1"
)

// runRecord is what the executor passed to Runner.Run.
type runRecord struct {
	userID    string
	sessionID string
	content   *genai.Content
	cfg       agent.RunConfig
}

// fakeRunner is a runner double: it records every Run call and yields the configured events. It never writes the
// session.
type fakeRunner struct {
	events []*session.Event

	mu    sync.Mutex
	calls []runRecord
}

func (r *fakeRunner) Run(_ context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error] {
	r.mu.Lock()
	r.calls = append(r.calls, runRecord{userID: userID, sessionID: sessionID, content: msg, cfg: cfg})
	r.mu.Unlock()
	return func(yield func(*session.Event, error) bool) {
		for _, event := range r.events {
			if !yield(event, nil) {
				return
			}
		}
	}
}

func (r *fakeRunner) runCalls() []runRecord {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]runRecord(nil), r.calls...)
}

func (r *fakeRunner) provider() RunnerProvider {
	cfg := RunnerConfig{
		AppName:        "test",
		Agent:          utils.Must(agent.New(agent.Config{Name: "test"})),
		SessionService: session.InMemoryService(),
	}
	return func(context.Context, *a2asrv.RequestContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
		return cfg, r, nil
	}
}

// recordingQueue is a queue double that keeps every written event.
type recordingQueue struct {
	events []a2a.Event
}

func (q *recordingQueue) Read(context.Context) (a2a.Event, a2a.TaskVersion, error) {
	return nil, 0, errors.New("recordingQueue is write-only")
}

func (q *recordingQueue) Write(_ context.Context, event a2a.Event) error {
	q.events = append(q.events, event)
	return nil
}

func (q *recordingQueue) WriteVersioned(ctx context.Context, event a2a.Event, _ a2a.TaskVersion) error {
	return q.Write(ctx, event)
}

func (q *recordingQueue) Close() error { return nil }

// newWrapperRequest is a v0.3 request for task-1 in ctx-1 with the user text "hi"; it starts a new task.
func newWrapperRequest() *a2asrv.RequestContext {
	return &a2asrv.RequestContext{
		TaskID:    wrapperTaskID,
		ContextID: wrapperContextID,
		Message: &a2a.Message{
			ID:        "msg-1",
			Role:      a2a.MessageRoleUser,
			TaskID:    wrapperTaskID,
			ContextID: wrapperContextID,
			Parts:     a2a.ContentParts{a2a.TextPart{Text: "hi"}},
		},
	}
}

func execute(ctx context.Context, t *testing.T, config ExecutorConfig, reqCtx *a2asrv.RequestContext) []a2a.Event {
	t.Helper()
	queue := &recordingQueue{}
	if err := NewExecutor(config).Execute(ctx, reqCtx, queue); err != nil {
		t.Fatalf("Execute() error = %v, want nil", err)
	}
	return queue.events
}

// describeLegacy names each event by kind, state and final flag, for example "status:working:false".
func describeLegacy(events []a2a.Event) []string {
	var out []string
	for _, event := range events {
		switch v := event.(type) {
		case *a2a.Task:
			out = append(out, "task:"+string(v.Status.State))
		case *a2a.TaskStatusUpdateEvent:
			out = append(out, fmt.Sprintf("status:%s:%t", v.Status.State, v.Final))
		case *a2a.TaskArtifactUpdateEvent:
			out = append(out, "artifact")
		default:
			out = append(out, fmt.Sprintf("%T", event))
		}
	}
	return out
}

func textEvent(text string) *session.Event {
	return &session.Event{
		Author:      "test",
		LLMResponse: model.LLMResponse{Content: genai.NewContentFromText(text, genai.RoleModel)},
	}
}

func TestExecutor_Execute_ActivatesExtensionFromV03Request(t *testing.T) {
	testCases := []struct {
		name string
		meta map[string][]string
		want []string
	}{
		{
			name: "requested with the v0.3 header",
			meta: map[string][]string{"X-A2A-Extensions": {v2.ADKExtensionURI}},
			want: []string{v2.ADKExtensionURI},
		},
		{
			name: "not requested",
			meta: map[string][]string{},
			want: []string{},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, callCtx := a2asrv.WithCallContext(t.Context(), a2asrv.NewRequestMeta(tc.meta))
			runner := &fakeRunner{}

			execute(ctx, t, ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: runner.provider()}, newWrapperRequest())

			if diff := cmp.Diff(tc.want, callCtx.Extensions().ActivatedURIs(), cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("ActivatedURIs() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestExecutor_AfterExecuteCallback_SeesFinalForAuthRequired(t *testing.T) {
	credentialCall := &session.Event{
		Author:             "test",
		LongRunningToolIDs: []string{"call-1"},
		LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "adk_request_credential"}},
		}}},
	}
	testCases := []struct {
		name      string
		event     *session.Event
		wantState a2a.TaskState
	}{
		{name: "credential request", event: credentialCall, wantState: a2a.TaskStateAuthRequired},
		{name: "plain answer", event: textEvent("done"), wantState: a2a.TaskStateCompleted},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			runner := &fakeRunner{events: []*session.Event{tc.event}}
			var gotState a2a.TaskState
			var gotFinal bool
			config := ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     runner.provider(),
				AfterExecuteCallback: func(_ ExecutorContext, finalEvent *a2a.TaskStatusUpdateEvent, _ error) error {
					gotState, gotFinal = finalEvent.Status.State, finalEvent.Final
					return nil
				},
			}

			events := execute(t.Context(), t, config, newWrapperRequest())

			if gotState != tc.wantState || !gotFinal {
				t.Errorf("AfterExecuteCallback saw state %q with Final %t, want %q with Final true", gotState, gotFinal, tc.wantState)
			}
			last, ok := events[len(events)-1].(*a2a.TaskStatusUpdateEvent)
			if !ok || last.Status.State != tc.wantState || !last.Final {
				t.Errorf("last queue event = %v, want status:%s:true", describeLegacy(events[len(events)-1:]), tc.wantState)
			}
		})
	}
}

// longRunningCall is an event holding the long-running function call id to name.
func longRunningCall(id, name string) *session.Event {
	return &session.Event{
		Author:             "test",
		LongRunningToolIDs: []string{id},
		LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: id, Name: name}},
		}}},
	}
}

func TestExecutor_Execute_PausedStateFollowsLastLongRunningCall(t *testing.T) {
	answerToCall1 := &session.Event{
		Author: "test",
		LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{ID: "call-1", Name: "do_thing"}},
		}}},
	}
	failedWithCredentialCall := &session.Event{
		Author: "test",
		LLMResponse: model.LLMResponse{ErrorCode: "X", ErrorMessage: "boom", Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: "call-9", Name: "adk_request_credential"}},
		}}},
	}
	testCases := []struct {
		name   string
		events []*session.Event
		want   string
	}{
		{
			name:   "credential request",
			events: []*session.Event{longRunningCall("call-1", "adk_request_credential")},
			want:   "status:auth-required:true",
		},
		{
			name:   "other call",
			events: []*session.Event{longRunningCall("call-1", "do_thing")},
			want:   "status:input-required:true",
		},
		{
			name:   "credential request then other call",
			events: []*session.Event{longRunningCall("call-1", "adk_request_credential"), longRunningCall("call-2", "do_thing")},
			want:   "status:input-required:true",
		},
		{
			name:   "other call then credential request",
			events: []*session.Event{longRunningCall("call-1", "do_thing"), longRunningCall("call-2", "adk_request_credential")},
			want:   "status:auth-required:true",
		},
		{
			name:   "answer to the other call after the credential request",
			events: []*session.Event{longRunningCall("call-1", "do_thing"), longRunningCall("call-2", "adk_request_credential"), answerToCall1},
			want:   "status:auth-required:true",
		},
		{
			name:   "error event holding a credential call",
			events: []*session.Event{failedWithCredentialCall},
			want:   "status:failed:true",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			runner := &fakeRunner{events: tc.events}

			// The last-call rule is the new stream's; the header selects it.
			got := execute(withADKExtensionHeader(t.Context()), t, ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: runner.provider()}, newWrapperRequest())

			if last := describeLegacy(got[len(got)-1:]); last[0] != tc.want {
				t.Errorf("last queue event = %s, want %s; all events: %v", last[0], tc.want, describeLegacy(got))
			}
		})
	}
}

func TestExecutor_RequestConverterReceivesV03Request(t *testing.T) {
	type seen struct {
		taskID, contextID, messageText, convertedText string
	}
	var got seen
	runner := &fakeRunner{}
	config := ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     runner.provider(),
		A2APartConverter: func(context.Context, a2a.Event, a2a.Part) ([]*genai.Part, error) {
			return []*genai.Part{genai.NewPartFromText("sentinel")}, nil
		},
		RequestConverter: func(ctx context.Context, reqCtx *a2asrv.RequestContext, partConverter A2APartConverter) (RunRequest, error) {
			got.taskID, got.contextID = string(reqCtx.TaskID), reqCtx.ContextID
			got.messageText = reqCtx.Message.Parts[0].(a2a.TextPart).Text
			if partConverter == nil {
				return RunRequest{}, errors.New("no part converter")
			}
			converted, err := partConverter(ctx, reqCtx.Message, reqCtx.Message.Parts[0])
			if err != nil {
				return RunRequest{}, err
			}
			if len(converted) != 1 {
				return RunRequest{}, errors.New("part converter did not return exactly one part")
			}
			got.convertedText = converted[0].Text
			return RunRequest{
				UserID:    "custom-user",
				SessionID: "custom-session",
				Content:   genai.NewContentFromText("custom", genai.RoleUser),
			}, nil
		},
	}

	execute(t.Context(), t, config, newWrapperRequest())

	want := seen{taskID: "task-1", contextID: "ctx-1", messageText: "hi", convertedText: "sentinel"}
	if diff := cmp.Diff(want, got, cmp.AllowUnexported(seen{})); diff != "" {
		t.Errorf("RequestConverter saw (-want +got):\n%s", diff)
	}
	calls := runner.runCalls()
	if len(calls) != 1 || calls[0].userID != "custom-user" || calls[0].sessionID != "custom-session" {
		t.Errorf("runner calls = %+v, want one call for custom-user in custom-session", calls)
	}
}

func TestExecutor_EventConverterProviderUsesV03Types(t *testing.T) {
	var gotTask a2a.TaskInfo
	var gotConverted string
	runner := &fakeRunner{events: []*session.Event{textEvent("hello")}}
	config := ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     runner.provider(),
		GenAIPartConverter: func(context.Context, *session.Event, *genai.Part) ([]a2a.Part, error) {
			return []a2a.Part{a2a.TextPart{Text: "from-config"}}, nil
		},
		ADKEventConverterProvider: func(ctx context.Context, task a2a.TaskInfo, partConverter GenAIPartConverter) (ADKEventConverter, error) {
			gotTask = task
			if partConverter == nil {
				return nil, errors.New("no part converter")
			}
			parts, err := partConverter(ctx, nil, genai.NewPartFromText("x"))
			if err != nil {
				return nil, err
			}
			if len(parts) != 1 {
				return nil, errors.New("part converter did not return exactly one part")
			}
			gotConverted = parts[0].(a2a.TextPart).Text
			return func(context.Context, *session.Event) ([]a2a.Event, error) {
				return []a2a.Event{&a2a.TaskArtifactUpdateEvent{
					TaskID:    task.TaskID,
					ContextID: task.ContextID,
					Artifact:  &a2a.Artifact{ID: "art-1", Parts: a2a.ContentParts{a2a.TextPart{Text: "out"}}},
				}}, nil
			}, nil
		},
	}

	// ADKEventConverterProvider applies to the new stream only; the header selects it.
	events := execute(withADKExtensionHeader(t.Context()), t, config, newWrapperRequest())

	if want := (a2a.TaskInfo{TaskID: "task-1", ContextID: "ctx-1"}); gotTask != want {
		t.Errorf("provider task = %+v, want %+v", gotTask, want)
	}
	if gotConverted != "from-config" {
		t.Errorf("provider part converter result = %q, want %q", gotConverted, "from-config")
	}
	var artifacts []*a2a.TaskArtifactUpdateEvent
	for _, event := range events {
		if v, ok := event.(*a2a.TaskArtifactUpdateEvent); ok {
			artifacts = append(artifacts, v)
		}
	}
	if len(artifacts) != 1 {
		t.Fatalf("queue events = %v, want exactly one artifact update", describeLegacy(events))
	}
	got := artifacts[0]
	if got.Artifact.ID != "art-1" || len(got.Artifact.Parts) != 1 {
		t.Fatalf("artifact = %+v, want art-1 with one part", got.Artifact)
	}
	if text, _ := got.Artifact.Parts[0].(a2a.TextPart); text.Text != "out" {
		t.Errorf("artifact part = %#v, want text %q", got.Artifact.Parts[0], "out")
	}
	if got.Metadata["adk_app_name"] != "test" {
		t.Errorf("artifact update metadata adk_app_name = %v, want %q", got.Metadata["adk_app_name"], "test")
	}
}

func TestDefaultRequestConverter_V03(t *testing.T) {
	testCases := []struct {
		name     string
		user     string // the authenticated caller on the v0.3 call context; empty means no call context
		override string // the user id the hook sets after the default conversion; empty means none
		wantUser string
	}{
		{name: "hook overrides the user", override: "tenant-1", wantUser: "tenant-1"},
		{name: "authenticated caller", user: "alice", wantUser: "alice"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			base := agent.RunConfig{StreamingMode: agent.StreamingModeSSE, MaxLLMCalls: 7}
			ctx := t.Context()
			if tc.user != "" {
				var callCtx *a2asrv.CallContext
				ctx, callCtx = a2asrv.WithCallContext(ctx, nil)
				callCtx.User = &a2asrv.AuthenticatedUser{UserName: tc.user}
			}
			reqCtx := newWrapperRequest()
			reqCtx.Message.Role = a2a.MessageRoleAgent
			reqCtx.Metadata = map[string]any{"k": "v"}
			runner := &fakeRunner{}
			config := ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     runner.provider(),
				A2APartConverter: func(context.Context, a2a.Event, a2a.Part) ([]*genai.Part, error) {
					return []*genai.Part{genai.NewPartFromText("sentinel"), genai.NewPartFromText("second")}, nil
				},
				RequestConverter: func(ctx context.Context, reqCtx *a2asrv.RequestContext, partConverter A2APartConverter) (RunRequest, error) {
					run, err := DefaultRequestConverter(base)(ctx, reqCtx, partConverter)
					if tc.override != "" {
						run.UserID = tc.override
					}
					return run, err
				},
			}

			execute(ctx, t, config, reqCtx)

			calls := runner.runCalls()
			if len(calls) != 1 {
				t.Fatalf("runner called %d times, want 1", len(calls))
			}
			got := calls[0]
			if got.userID != tc.wantUser || got.sessionID != "ctx-1" {
				t.Errorf("runner ids = (%q, %q), want (%q, %q)", got.userID, got.sessionID, tc.wantUser, "ctx-1")
			}
			wantContent := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "sentinel"}, {Text: "second"}}}
			if diff := cmp.Diff(wantContent, got.content); diff != "" {
				t.Errorf("runner content mismatch (-want +got):\n%s", diff)
			}
			if got.cfg.StreamingMode != agent.StreamingModeSSE || got.cfg.MaxLLMCalls != 7 {
				t.Errorf("runner RunConfig = %+v, want StreamingMode=%q MaxLLMCalls=7", got.cfg, agent.StreamingModeSSE)
			}
		})
	}
}

func TestDefaultRequestConverter_V03ReadsCallerOfV03CallContext(t *testing.T) {
	ctx, callCtx := a2asrv.WithCallContext(t.Context(), nil)
	callCtx.User = &a2asrv.AuthenticatedUser{UserName: "alice"}

	run, err := DefaultRequestConverter(agent.RunConfig{})(ctx, newWrapperRequest(), nil)
	if err != nil {
		t.Fatalf("DefaultRequestConverter() error = %v, want nil", err)
	}

	if run.UserID != "alice" || run.SessionID != "ctx-1" {
		t.Errorf("DefaultRequestConverter() ids = (%q, %q), want (%q, %q)", run.UserID, run.SessionID, "alice", "ctx-1")
	}
}

func TestExecutor_EventConverterNilEventFailsTask(t *testing.T) {
	runner := &fakeRunner{events: []*session.Event{textEvent("hello")}}
	config := ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     runner.provider(),
		ADKEventConverterProvider: func(context.Context, a2a.TaskInfo, GenAIPartConverter) (ADKEventConverter, error) {
			return func(context.Context, *session.Event) ([]a2a.Event, error) {
				return []a2a.Event{nil}, nil
			}, nil
		},
	}

	// ADKEventConverterProvider applies to the new stream only; the header selects it.
	events := execute(withADKExtensionHeader(t.Context()), t, config, newWrapperRequest())

	want := []string{"task:submitted", "status:working:false", "status:failed:true"}
	if diff := cmp.Diff(want, describeLegacy(events)); diff != "" {
		t.Fatalf("queue events mismatch (-want +got):\n%s", diff)
	}
	failed := events[len(events)-1].(*a2a.TaskStatusUpdateEvent)
	var texts []string
	for _, part := range failed.Status.Message.Parts {
		if text, ok := part.(a2a.TextPart); ok {
			texts = append(texts, text.Text)
		}
	}
	if diff := cmp.Diff([]string{"event converter returned a nil event"}, texts); diff != "" {
		t.Errorf("failed status texts mismatch (-want +got):\n%s", diff)
	}
}

func TestExecutor_V03GenAIPartConverterSeveralParts(t *testing.T) {
	t.Run("every returned part reaches the artifact", func(t *testing.T) {
		runner := &fakeRunner{events: []*session.Event{textEvent("out")}}
		config := ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider:     runner.provider(),
			GenAIPartConverter: func(context.Context, *session.Event, *genai.Part) ([]a2a.Part, error) {
				return []a2a.Part{a2a.TextPart{Text: "a"}, a2a.TextPart{Text: "b"}}, nil
			},
		}

		events := execute(t.Context(), t, config, newWrapperRequest())

		var texts []string
		for _, event := range events {
			update, ok := event.(*a2a.TaskArtifactUpdateEvent)
			if !ok {
				continue
			}
			for _, part := range update.Artifact.Parts {
				text, _ := part.(a2a.TextPart)
				texts = append(texts, text.Text)
			}
		}
		if diff := cmp.Diff([]string{"a", "b"}, texts); diff != "" {
			t.Errorf("artifact part texts mismatch (-want +got):\n%s; all events: %v", diff, describeLegacy(events))
		}
	})

	t.Run("a nil element fails the task", func(t *testing.T) {
		runner := &fakeRunner{events: []*session.Event{textEvent("out")}}
		config := ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider:     runner.provider(),
			GenAIPartConverter: func(context.Context, *session.Event, *genai.Part) ([]a2a.Part, error) {
				return []a2a.Part{a2a.TextPart{Text: "a"}, nil}, nil
			},
		}

		events := execute(t.Context(), t, config, newWrapperRequest())

		want := []string{"task:submitted", "status:working:false", "status:failed:true"}
		if diff := cmp.Diff(want, describeLegacy(events)); diff != "" {
			t.Fatalf("queue events mismatch (-want +got):\n%s", diff)
		}
		failed := events[len(events)-1].(*a2a.TaskStatusUpdateEvent)
		var texts []string
		for _, part := range failed.Status.Message.Parts {
			if text, ok := part.(a2a.TextPart); ok {
				texts = append(texts, text.Text)
			}
		}
		wantTexts := []string{"part conversion failed: part 0: part converter returned a nil part at index 1"}
		if diff := cmp.Diff(wantTexts, texts); diff != "" {
			t.Errorf("failed status texts mismatch (-want +got):\n%s", diff)
		}
	})
}
