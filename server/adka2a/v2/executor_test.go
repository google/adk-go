// Copyright 2025 Google LLC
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
	"encoding/json"
	"fmt"
	"iter"
	"log/slog"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/log"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// No testQueue needed anymore.

// testQueue removed.

type testSessionService struct {
	session.Service
	createErr bool
}

func (s *testSessionService) Create(ctx context.Context, req *session.CreateRequest) (*session.CreateResponse, error) {
	if s.createErr {
		return nil, fmt.Errorf("session creation failed")
	}
	return s.Service.Create(ctx, req)
}

func newEventReplayAgent(events []*session.Event, failWith error) (agent.Agent, error) {
	return agent.New(agent.Config{
		Name: "test",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				for _, event := range events {
					if !yield(event, nil) {
						return
					}
				}
				if failWith != nil {
					yield(nil, failWith)
				}
			}
		},
	})
}

type eventIndex struct{ i int }

func TestExecutor_Execute(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	hiMsg := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("hi"))
	hiMsgForTask := a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("hi"))

	testCases := []struct {
		name               string
		request            *a2a.SendMessageRequest
		events             []*session.Event
		wantEvents         []a2a.Event
		createSessionFails bool
		agentRunFails      error
		queueWriteFails    *eventIndex
		wantErr            bool
	}{
		{
			name:    "no message",
			request: &a2a.SendMessageRequest{},
			wantErr: true,
		},
		{
			name: "malformed data",
			request: &a2a.SendMessageRequest{
				Message: a2a.NewMessageForTask(a2a.MessageRoleUser, task, func() *a2a.Part {
					p := a2a.NewDataPart(make(chan int))
					p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionCall)
					return p
				}()),
			},
			wantErr: true,
		},
		{
			name:               "session setup fails",
			request:            &a2a.SendMessageRequest{Message: hiMsgForTask},
			createSessionFails: true,
			wantEvents: []a2a.Event{
				newFinalStatusUpdate(
					task, a2a.TaskStateFailed,
					a2a.NewMessageForTask(a2a.MessageRoleAgent, task, &a2a.Part{
						Content:  a2a.Text("agent run failed"),
						Metadata: map[string]any{metadataIsErrMessageKey: true},
					}),
				),
			},
		},
		{
			name:    "success for a new task",
			request: &a2a.SendMessageRequest{Message: hiMsg},
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello"))},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText(", world!"))},
			},
			wantEvents: []a2a.Event{
				func() *a2a.Task {
					// The executor marks every task it emits with the ADK A2A extension key.
					submitted := a2a.NewSubmittedTask(task, hiMsg)
					submitted.Metadata = map[string]any{ADKExtensionURI: true}
					return submitted
				}(),
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				a2a.NewArtifactEvent(task, a2a.NewTextPart("Hello")),
				a2a.NewArtifactUpdateEvent(task, a2a.NewArtifactID(), a2a.NewTextPart(", world!")),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil),
			},
		},
		{
			name:    "success for existing task",
			request: &a2a.SendMessageRequest{Message: hiMsgForTask},
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello"))},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText(", world!"))},
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				a2a.NewArtifactEvent(task, a2a.NewTextPart("Hello")),
				a2a.NewArtifactUpdateEvent(task, a2a.NewArtifactID(), a2a.NewTextPart(", world!")),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil),
			},
		},
		{
			name:            "queue write fails",
			request:         &a2a.SendMessageRequest{Message: hiMsgForTask},
			queueWriteFails: &eventIndex{0},
			wantErr:         true,
		},
		{
			name:    "llm fails",
			request: &a2a.SendMessageRequest{Message: hiMsgForTask},
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello"))},
				{LLMResponse: model.LLMResponse{ErrorCode: "418", ErrorMessage: "I'm a teapot"}},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText(", world!"))},
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				a2a.NewArtifactEvent(task, a2a.NewTextPart("Hello")),
				a2a.NewArtifactUpdateEvent(task, a2a.NewArtifactID(), a2a.NewTextPart(", world!")),
				toTaskFailedUpdateEvent(
					task, errorFromResponse(&model.LLMResponse{ErrorCode: "418", ErrorMessage: "I'm a teapot"}),
					map[string]any{ToA2AMetaKey("error_code"): "418"},
					true,
				),
			},
		},
		{
			name:    "agent run fails",
			request: &a2a.SendMessageRequest{Message: hiMsgForTask},
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello"))},
			},
			agentRunFails: fmt.Errorf("OOF"),
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				a2a.NewArtifactEvent(task, a2a.NewTextPart("Hello")),
				newFinalStatusUpdate(
					task, a2a.TaskStateFailed,
					a2a.NewMessageForTask(a2a.MessageRoleAgent, task, &a2a.Part{
						Content:  a2a.Text("agent run failed"),
						Metadata: map[string]any{metadataIsErrMessageKey: true},
					}),
				),
			},
		},
		{
			name:    "agent run and queue write fail",
			request: &a2a.SendMessageRequest{Message: hiMsgForTask},
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello"))},
			},
			queueWriteFails: &eventIndex{2},
			agentRunFails:   fmt.Errorf("OOF"),
			wantErr:         true,
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				a2a.NewArtifactEvent(task, a2a.NewTextPart("Hello")),
			},
		},
	}

	for _, tc := range testCases {
		ignoreOptions := []cmp.Option{
			cmpopts.IgnoreFields(a2a.Message{}, "ID"),
			cmpopts.IgnoreFields(a2a.Artifact{}, "ID"),
			cmpopts.IgnoreFields(a2a.TaskStatus{}, "Timestamp"),
			cmpopts.IgnoreFields(a2a.TaskStatusUpdateEvent{}, "Metadata"),
			cmpopts.IgnoreFields(a2a.TaskArtifactUpdateEvent{}, "Metadata"),
		}

		t.Run(tc.name, func(t *testing.T) {
			agent, err := newEventReplayAgent(tc.events, tc.agentRunFails)
			if err != nil {
				t.Fatalf("newEventReplayAgent() error = %v, want nil", err)
			}
			sessionService := &testSessionService{Service: session.InMemoryService(), createErr: tc.createSessionFails}
			runnerConfig := runner.Config{AppName: agent.Name(), Agent: agent, SessionService: sessionService}
			executor := NewExecutor(ExecutorConfig{RunnerConfig: runnerConfig})
			var gotEvents []a2a.Event
			reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: tc.request.Message}
			if tc.request.Message != nil && tc.request.Message.TaskID == task.ID {
				reqCtx.StoredTask = task
			}

			var executeErr error
			for event, err := range executor.Execute(t.Context(), reqCtx) {
				if err != nil {
					executeErr = err
					break
				}
				if tc.queueWriteFails != nil && tc.queueWriteFails.i == len(gotEvents) {
					executeErr = fmt.Errorf("queue write failed")
					break
				}
				gotEvents = append(gotEvents, event)
			}
			if executeErr != nil {
				if !tc.wantErr {
					t.Fatalf("executor.Execute() error = %v, want nil", executeErr)
				}
				return
			}
			if tc.wantErr {
				t.Fatalf("executor.Execute() error = nil, want error")
			}
			if diff := cmp.Diff(tc.wantEvents, gotEvents, ignoreOptions...); diff != "" {
				t.Errorf("executor.Execute() produced wrong events (-want +got):\n%s", diff)
			}
		})
	}
}

func TestExecutor_Cancel(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	executor := NewExecutor(ExecutorConfig{})
	reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID}

	var gotEvents []a2a.Event

	reqCtx.StoredTask = task
	for event, err := range executor.Cancel(t.Context(), reqCtx) {
		if err != nil {
			t.Fatalf("executor.Cancel() error = %v, want nil", err)
		}
		gotEvents = append(gotEvents, event)
	}
	if len(gotEvents) != 1 {
		t.Fatalf("executor.Cancel() produced %d events, want 1", len(gotEvents))
	}
	event := gotEvents[0].(*a2a.TaskStatusUpdateEvent)
	if event.Status.State != a2a.TaskStateCanceled {
		t.Fatalf("executor.Cancel() = %v, want a single TaskStateCanceled update", event)
	}
}

func TestExecutor_Cancel_WithoutTaskID(t *testing.T) {
	executor := NewExecutor(ExecutorConfig{})
	reqCtx := &a2asrv.ExecutorContext{ContextID: a2a.NewContextID()}

	var gotEvents []a2a.Event
	var gotErr error
	for event, err := range executor.Cancel(t.Context(), reqCtx) {
		if err != nil {
			gotErr = err
			continue
		}
		gotEvents = append(gotEvents, event)
	}

	if gotErr == nil {
		t.Fatal("executor.Cancel() error = nil, want an error for a missing task ID")
	}
	if len(gotEvents) != 0 {
		t.Fatalf("executor.Cancel() produced %d events, want 0", len(gotEvents))
	}
}

func TestExecutor_SessionReuse(t *testing.T) {
	ctx := t.Context()
	agent, err := newEventReplayAgent([]*session.Event{}, nil)
	if err != nil {
		t.Fatalf("newEventReplayAgent() error = %v, want nil", err)
	}

	sessionService := session.InMemoryService()
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	req := &a2a.SendMessageRequest{Message: a2a.NewMessageForTask(a2a.MessageRoleUser, task)}
	reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: req.Message}
	runnerConfig := runner.Config{AppName: agent.Name(), Agent: agent, SessionService: sessionService}
	config := ExecutorConfig{RunnerConfig: runnerConfig}
	executor := NewExecutor(config)
	var gotEvents []a2a.Event

	for event, err := range executor.Execute(ctx, reqCtx) {
		if err != nil {
			t.Fatalf("executor.Execute() error = %v, want nil", err)
		}
		gotEvents = append(gotEvents, event)
	}
	for event, err := range executor.Execute(ctx, reqCtx) {
		if err != nil {
			t.Fatalf("executor.Execute() error = %v, want nil", err)
		}
		gotEvents = append(gotEvents, event)
	}

	meta := toInvocationMeta(ctx, toInternalRunnerConfig(config.RunnerConfig), reqCtx)
	sessions, err := sessionService.List(ctx, &session.ListRequest{AppName: runnerConfig.AppName, UserID: meta.userID})
	if err != nil {
		t.Fatalf("sessionService.List() error = %v, want nil", err)
	}
	if len(sessions.Sessions) != 1 {
		t.Fatalf("sessionService.List() got %d sessions, want 1", sessions.Sessions)
	}

	reqCtx.ContextID = a2a.NewContextID()
	otherContextMeta := toInvocationMeta(ctx, toInternalRunnerConfig(config.RunnerConfig), reqCtx)
	if meta.sessionID == otherContextMeta.sessionID {
		t.Fatal("want sessionID to be different for different contextIDs")
	}
}

// The session check before a run must not read the events, since the runner
// reads them again. Each turn therefore costs one events read: the first turn
// creates the session and the second finds it.
func TestExecutor_ReadsEventsOncePerTurn(t *testing.T) {
	ctx := t.Context()
	agent, err := newEventReplayAgent([]*session.Event{}, nil)
	if err != nil {
		t.Fatalf("newEventReplayAgent() error = %v, want nil", err)
	}
	sessionService := &testutil.RecordingSessionService{Service: session.InMemoryService()}
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: a2a.NewMessageForTask(a2a.MessageRoleUser, task)}
	executor := NewExecutor(ExecutorConfig{RunnerConfig: runner.Config{AppName: agent.Name(), Agent: agent, SessionService: sessionService}})

	for turn := range 2 {
		for _, err := range executor.Execute(ctx, reqCtx) {
			if err != nil {
				t.Fatalf("turn %d: executor.Execute() error = %v, want nil", turn, err)
			}
		}
	}

	gets := sessionService.Gets()
	var full, light int
	for _, g := range gets {
		if g.ExcludeEvents {
			light++
		} else {
			full++
		}
	}
	if full != 2 || light != 2 {
		t.Errorf("session reads over 2 turns = %d with events and %d without, want 2 and 2 (requests: %+v)", full, light, gets)
	}
}

func TestExecutor_Callbacks(t *testing.T) {
	type contextKeyType struct{}
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	hiMsg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("hi"))

	testCases := []struct {
		name               string
		createSessionFails bool
		events             []*session.Event
		beforeExecution    BeforeExecuteCallback
		afterEvent         AfterEventCallback
		afterExecution     AfterExecuteCallback
		wantEvents         []a2a.Event
		wantErr            error
	}{
		{
			name: "abort execution",
			beforeExecution: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) (context.Context, error) {
				return nil, fmt.Errorf("aborted")
			},
			wantErr: fmt.Errorf("aborted"),
		},
		{
			name: "instrument context",
			beforeExecution: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) (context.Context, error) {
				return context.WithValue(ctx, contextKeyType{}, "bar"), nil
			},
			afterExecution: func(ctx ExecutorContext, finalUpdate *a2a.TaskStatusUpdateEvent, err error) error {
				text, _ := ctx.Value(contextKeyType{}).(string)
				finalUpdate.Status.Message = a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart(text))
				return nil
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("bar"))),
			},
		},
		{
			name: "intercept processing failure",
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello, world!"))},
			},
			afterEvent: func(ctx ExecutorContext, event *session.Event, processed *a2a.TaskArtifactUpdateEvent) error {
				return fmt.Errorf("fail!")
			},
			afterExecution: func(ctx ExecutorContext, finalUpdate *a2a.TaskStatusUpdateEvent, err error) error {
				if err == nil || err.Error() != "fail!" {
					return fmt.Errorf("got err = %v, want %q", err, "fail!")
				}
				finalUpdate.Status.Message = a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("bar"))
				return nil
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				newFinalStatusUpdate(task, a2a.TaskStateFailed, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("bar"))),
			},
		},
		{
			name: "intercept llm failure",
			events: []*session.Event{
				{LLMResponse: model.LLMResponse{ErrorCode: "418", ErrorMessage: "I'm a teapot"}},
			},
			afterExecution: func(ctx ExecutorContext, finalUpdate *a2a.TaskStatusUpdateEvent, err error) error {
				if err == nil {
					return fmt.Errorf("expected non-nil error in AfterExecuteCallback")
				}
				finalUpdate.Status.Message = a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("intercepted: "+err.Error()))
				return nil
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				newFinalStatusUpdate(task, a2a.TaskStateFailed, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart(`intercepted: llm error response (code 418): "I'm a teapot"`))),
			},
		},
		{
			name: "intercept multi-llm failure",
			events: []*session.Event{
				{LLMResponse: model.LLMResponse{ErrorCode: "418", ErrorMessage: "I'm a teapot"}},
				{LLMResponse: model.LLMResponse{ErrorCode: "500", ErrorMessage: "second error"}},
			},
			afterExecution: func(ctx ExecutorContext, finalUpdate *a2a.TaskStatusUpdateEvent, err error) error {
				if err == nil {
					return fmt.Errorf("expected non-nil error in AfterExecuteCallback")
				}
				finalUpdate.Status.Message = a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("intercepted: "+err.Error()))
				return nil
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				newFinalStatusUpdate(task, a2a.TaskStateFailed, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart(`intercepted: llm error response (code 418): "I'm a teapot"`))),
			},
		},
		{
			name:               "intercept session setup failure",
			createSessionFails: true,
			afterExecution: func(ctx ExecutorContext, finalUpdate *a2a.TaskStatusUpdateEvent, err error) error {
				want := "failed to create a session: session creation failed"
				if err == nil || err.Error() != want {
					return fmt.Errorf("got err = %v, want %q", err, want)
				}
				eventCount := 0
				for range ctx.ReadonlyState().All() {
					eventCount++
				}
				finalUpdate.Status.Message = a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart(fmt.Sprintf("%d events", eventCount)))
				return nil
			},
			wantEvents: []a2a.Event{newFinalStatusUpdate(task, a2a.TaskStateFailed, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("0 events")))},
		},
		{
			name: "enrich event",
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello"))},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText(", world!"))},
			},
			afterEvent: func(ctx ExecutorContext, event *session.Event, processed *a2a.TaskArtifactUpdateEvent) error {
				processed.Artifact.Parts = append(processed.Artifact.Parts, a2a.NewTextPart(" (enriched)"))
				return nil
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				a2a.NewArtifactEvent(task, a2a.NewTextPart("Hello"), a2a.NewTextPart(" (enriched)")),
				a2a.NewArtifactUpdateEvent(task, a2a.NewArtifactID(), a2a.NewTextPart(", world!"), a2a.NewTextPart(" (enriched)")),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil),
			},
		},
		{
			name: "can access session events",
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello"))},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText(", world!"))},
			},
			afterExecution: func(ctx ExecutorContext, finalUpdate *a2a.TaskStatusUpdateEvent, err error) error {
				eventCount := ctx.Events().Len()
				finalUpdate.Status.Message = a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart(fmt.Sprintf("event count = %d", eventCount)))
				return nil
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				a2a.NewArtifactEvent(task, a2a.NewTextPart("Hello")),
				a2a.NewArtifactUpdateEvent(task, a2a.NewArtifactID(), a2a.NewTextPart(", world!")),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted,
					a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("event count = 3")),
				),
			},
		},
		{
			name: "abort execution",
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello"))},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText(", world!"))},
			},
			afterEvent: func(ctx ExecutorContext, event *session.Event, processed *a2a.TaskArtifactUpdateEvent) error {
				return fmt.Errorf("abort execution")
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				toTaskFailedUpdateEvent(task, fmt.Errorf("processor failed: abort execution"), nil, false),
			},
		},
	}

	for _, tc := range testCases {
		ignoreOptions := []cmp.Option{
			cmpopts.IgnoreFields(a2a.Message{}, "ID"),
			cmpopts.IgnoreFields(a2a.Artifact{}, "ID"),
			cmpopts.IgnoreFields(a2a.TaskStatus{}, "Timestamp"),
			cmpopts.IgnoreFields(a2a.TaskStatusUpdateEvent{}, "Metadata"),
			cmpopts.IgnoreFields(a2a.TaskArtifactUpdateEvent{}, "Metadata"),
		}

		t.Run(tc.name, func(t *testing.T) {
			agent, err := newEventReplayAgent(tc.events, nil)
			if err != nil {
				t.Fatalf("newEventReplayAgent() error = %v, want nil", err)
			}
			sessionService := &testSessionService{Service: session.InMemoryService(), createErr: tc.createSessionFails}
			runnerConfig := runner.Config{AppName: agent.Name(), Agent: agent, SessionService: sessionService}
			executor := NewExecutor(ExecutorConfig{
				RunnerConfig:          runnerConfig,
				BeforeExecuteCallback: tc.beforeExecution,
				AfterEventCallback:    tc.afterEvent,
				AfterExecuteCallback:  tc.afterExecution,
			})
			var gotEvents []a2a.Event
			reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: hiMsg, StoredTask: task}

			var executeErr error
			for event, err := range executor.Execute(t.Context(), reqCtx) {
				if err != nil {
					executeErr = err
					break
				}
				gotEvents = append(gotEvents, event)
			}
			if executeErr != nil {
				if tc.wantErr == nil {
					t.Fatalf("executor.Execute() error = %v, want nil", executeErr)
				}
				return
			}
			if tc.wantErr != nil {
				t.Fatalf("executor.Execute() error = nil, want %v", tc.wantErr)
			}
			if tc.wantEvents != nil {
				if diff := cmp.Diff(tc.wantEvents, gotEvents, ignoreOptions...); diff != "" {
					t.Errorf("executor.Execute() produced wrong events (-want +got):\n%s", diff)
				}
			}
		})
	}
}

func startA2AServer(agentExecutor a2asrv.AgentExecutor) *httptest.Server {
	requestHandler := a2asrv.NewHandler(agentExecutor)
	return httptest.NewServer(a2asrv.NewJSONRPCHandler(requestHandler))
}

func TestExecutor_Cancel_AfterEvent(t *testing.T) {
	sessionService := session.InMemoryService()
	channel := make(chan struct{})

	agent, err := agent.New(agent.Config{
		Name: "test",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				defer close(channel)
				<-ctx.Done()
				yield(nil, ctx.Err())
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v, want nil", err)
	}

	executor := NewExecutor(ExecutorConfig{
		RunnerConfig: runner.Config{
			AppName:        agent.Name(),
			Agent:          agent,
			SessionService: sessionService,
		},
	})

	server := startA2AServer(executor)
	defer server.Close()

	card := &a2a.AgentCard{
		SupportedInterfaces: []*a2a.AgentInterface{
			a2a.NewAgentInterface(server.URL, a2a.TransportProtocolJSONRPC),
		},
	}

	client, err := a2aclient.NewFromCard(t.Context(), card)
	if err != nil {
		t.Fatalf("a2aclient.NewFromCard() error = %v, want nil", err)
	}

	msgId := a2a.NewMessageID()
	result, sendErr := client.SendMessage(t.Context(), &a2a.SendMessageRequest{
		Message: &a2a.Message{ID: msgId, Parts: a2a.ContentParts{a2a.NewTextPart("TEST")}, Role: a2a.MessageRoleUser},
		Config:  &a2a.SendMessageConfig{ReturnImmediately: true},
	})

	if sendErr != nil {
		t.Fatalf("client.SendMessage() error = %v, want nil", sendErr)
	}

	taskID := result.TaskInfo().TaskID

	task, err := client.CancelTask(t.Context(), &a2a.CancelTaskRequest{ID: taskID})
	if err != nil {
		t.Fatalf("client.CancelTask() error = %v, want nil", err)
	}

	if task.Status.State != a2a.TaskStateCanceled {
		t.Fatalf("executor.Cancel() state = %v, want %v", task.Status.State, a2a.TaskStateCanceled)
	}

	// Verify that execution context is closed
	select {
	case <-channel:
		t.Log("Agent successfully unblocked")
	case <-time.After(1 * time.Second):
		t.Fatal("Agent did not unblock")
	}
}

// The model can start two long running calls one after the other. The task then
// waits for both answers in one message, and that message completes it.
func TestExecutor_AnswersCallsFromTwoModelTurns(t *testing.T) {
	startReport, err := functiontool.New(functiontool.Config{
		Name: "start_report", Description: "Starts a report.", IsLongRunning: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		return map[string]any{"status": "pending"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	reports, err := llmagent.New(llmagent.Config{
		Name: "reports",
		Model: &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromFunctionCall("start_report", nil, genai.RoleModel),
			genai.NewContentFromFunctionCall("start_report", nil, genai.RoleModel),
			genai.NewContentFromText("Both reports have started.", genai.RoleModel),
			genai.NewContentFromText("Both reports are ready.", genai.RoleModel),
		}},
		Tools: []tool.Tool{startReport},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	handler := a2asrv.NewHandler(NewExecutor(ExecutorConfig{
		RunnerConfig: runner.Config{AppName: "app", Agent: reports, SessionService: session.InMemoryService()},
	}))
	send := func(msg *a2a.Message) *a2a.Task {
		t.Helper()
		res, err := handler.SendMessage(t.Context(), &a2a.SendMessageRequest{Message: msg})
		if err != nil {
			t.Fatalf("SendMessage() error = %v", err)
		}
		task, ok := res.(*a2a.Task)
		if !ok {
			t.Fatalf("SendMessage() = %T, want *a2a.Task", res)
		}
		return task
	}

	task := send(a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Start the sales and stock reports.")))
	if task.Status.Message == nil {
		t.Fatalf("task status = %+v, want a message with the calls", task.Status)
	}
	waiting, err := ToGenAIParts(task.Status.Message.Parts)
	if err != nil {
		t.Fatalf("ToGenAIParts() error = %v", err)
	}
	var answers []*genai.Part
	for _, p := range waiting {
		if fc := p.FunctionCall; fc != nil {
			answers = append(answers, &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: fc.ID, Name: fc.Name, Response: map[string]any{"status": "done"}}})
		}
	}
	if len(answers) != 2 {
		t.Fatalf("the task waits for %d calls, want 2", len(answers))
	}
	parts, err := ToA2AParts(answers, nil)
	if err != nil {
		t.Fatalf("ToA2AParts() error = %v", err)
	}
	task = send(a2a.NewMessageForTask(a2a.MessageRoleUser, task, parts...))
	if task.Status.State != a2a.TaskStateCompleted {
		t.Errorf("task state after the answers = %v, want %v", task.Status.State, a2a.TaskStateCompleted)
	}
}

func TestExecutor_Converters(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	hiMsg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("hi"))

	t.Run("A2APartConverter", func(t *testing.T) {
		t.Run("modify input", func(t *testing.T) {
			var receivedText string
			agent, err := agent.New(agent.Config{
				Name: "test",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					if parts := ctx.UserContent().Parts; len(parts) > 0 {
						receivedText = parts[0].Text
					}
					return func(yield func(*session.Event, error) bool) {}
				},
			})
			if err != nil {
				t.Fatalf("agent.New() error = %v", err)
			}

			executor := NewExecutor(ExecutorConfig{
				RunnerConfig: runner.Config{AppName: agent.Name(), Agent: agent, SessionService: session.InMemoryService()},
				A2APartConverter: func(ctx context.Context, evt a2a.Event, part *a2a.Part) (*genai.Part, error) {
					if part.Text() == "hi" {
						return genai.NewPartFromText("HELLO"), nil
					}
					return nil, nil
				},
			})

			reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: hiMsg, StoredTask: task}
			for event, err := range executor.Execute(t.Context(), reqCtx) {
				if err != nil {
					t.Fatalf("executor.Execute() error = %v", err)
				}
				_ = event // ignored
			}

			if receivedText != "HELLO" {
				t.Errorf("received text = %q, want %q", receivedText, "HELLO")
			}
		})

		t.Run("filter input", func(t *testing.T) {
			var receivedParts int
			agent, err := agent.New(agent.Config{
				Name: "test",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					receivedParts = len(ctx.UserContent().Parts)
					return func(yield func(*session.Event, error) bool) {}
				},
			})
			if err != nil {
				t.Fatalf("agent.New() error = %v", err)
			}

			executor := NewExecutor(ExecutorConfig{
				RunnerConfig: runner.Config{AppName: agent.Name(), Agent: agent, SessionService: session.InMemoryService()},
				A2APartConverter: func(ctx context.Context, evt a2a.Event, part *a2a.Part) (*genai.Part, error) {
					return nil, nil
				},
			})

			reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: hiMsg, StoredTask: task}
			for event, err := range executor.Execute(t.Context(), reqCtx) {
				if err != nil {
					t.Fatalf("executor.Execute() error = %v", err)
				}
				_ = event // ignored
			}

			if receivedParts != 0 {
				t.Errorf("received parts count = %d, want 0", receivedParts)
			}
		})
	})

	t.Run("GenAIPartConverter", func(t *testing.T) {
		agentEvents := []*session.Event{
			{LLMResponse: model.LLMResponse{
				Content: &genai.Content{Parts: []*genai.Part{genai.NewPartFromText("world")}},
			}},
		}

		t.Run("modify output", func(t *testing.T) {
			agent, err := newEventReplayAgent(agentEvents, nil)
			if err != nil {
				t.Fatalf("newEventReplayAgent() error = %v", err)
			}

			executor := NewExecutor(ExecutorConfig{
				RunnerConfig: runner.Config{AppName: agent.Name(), Agent: agent, SessionService: session.InMemoryService()},
				GenAIPartConverter: func(ctx context.Context, evt *session.Event, part *genai.Part) (*a2a.Part, error) {
					if part.Text == "world" {
						return a2a.NewTextPart("WORLD"), nil
					}
					return a2a.NewTextPart(part.Text), nil
				},
			})

			var gotEvents []a2a.Event
			reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: hiMsg, StoredTask: task}
			for event, err := range executor.Execute(t.Context(), reqCtx) {
				if err != nil {
					t.Fatalf("executor.Execute() error = %v", err)
				}
				gotEvents = append(gotEvents, event)
			}

			found := false
			for _, e := range gotEvents {
				if ae, ok := e.(*a2a.TaskArtifactUpdateEvent); ok {
					for _, p := range ae.Artifact.Parts {
						if p.Text() == "WORLD" {
							found = true
						}
					}
				}
			}
			if !found {
				t.Errorf("did not find 'WORLD' in events: %v", gotEvents)
			}
		})

		t.Run("filter output", func(t *testing.T) {
			agent, err := newEventReplayAgent(agentEvents, nil)
			if err != nil {
				t.Fatalf("newEventReplayAgent() error = %v", err)
			}

			executor := NewExecutor(ExecutorConfig{
				RunnerConfig: runner.Config{AppName: agent.Name(), Agent: agent, SessionService: session.InMemoryService()},
				GenAIPartConverter: func(ctx context.Context, evt *session.Event, part *genai.Part) (*a2a.Part, error) {
					return nil, nil
				},
			})

			var gotEvents []a2a.Event
			reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: hiMsg, StoredTask: task}
			for event, err := range executor.Execute(t.Context(), reqCtx) {
				if err != nil {
					t.Fatalf("executor.Execute() error = %v", err)
				}
				gotEvents = append(gotEvents, event)
			}

			for _, e := range gotEvents {
				if ae, ok := e.(*a2a.TaskArtifactUpdateEvent); ok {
					if len(ae.Artifact.Parts) != 0 {
						t.Errorf("found %d parts but expected 0", len(ae.Artifact.Parts))
					}
				}
			}
		})
	})
}

func TestExecutor_OutputArtifactPerEvent(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	hiMsg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("hi"))

	testCases := []struct {
		name             string
		events           []*session.Event
		wantEvents       []a2a.Event
		wantArtifactMeta []map[string]any
	}{
		{
			name: "single artifact per event chain",
			events: []*session.Event{
				{LLMResponse: modelPartialResponseFromParts(genai.NewPartFromText("Hello, ")), Author: "agent"},
				{LLMResponse: modelPartialResponseFromParts(genai.NewPartFromText("world!")), Author: "agent"},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello, world!")), Author: "agent"},
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("Hello, ")}},
					Append:   false, LastChunk: false,
				},
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("world!")}},
					Append:   true, LastChunk: false,
				},
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("Hello, world!")}},
					Append:   false, LastChunk: true,
				},
				newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil),
			},
		},
		{
			name: "multiple authors",
			events: []*session.Event{
				{LLMResponse: modelPartialResponseFromParts(genai.NewPartFromText("Agent1: H")), Author: "agent1"},
				{LLMResponse: modelPartialResponseFromParts(genai.NewPartFromText("Agent2: W")), Author: "agent2"},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Agent1: Hello")), Author: "agent1"},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Agent2: World")), Author: "agent2"},
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("Agent1: H")}},
					Append:   false, LastChunk: false,
				},
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("Agent2: W")}},
					Append:   false, LastChunk: false,
				},
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("Agent1: Hello")}},
					Append:   false, LastChunk: true,
				},
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("Agent2: World")}},
					Append:   false, LastChunk: true,
				},
				newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil),
			},
		},
		{
			name: "metadata and thoughts",
			events: []*session.Event{
				{
					LLMResponse:  modelPartialResponseFromParts(&genai.Part{Text: "Thinking...", Thought: true}),
					Author:       "agent",
					InvocationID: "inv1",
				},
				{
					LLMResponse:  modelResponseFromParts(genai.NewPartFromText("Done")),
					Author:       "agent",
					InvocationID: "inv1",
				},
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{
						Parts: a2a.ContentParts{
							func() *a2a.Part {
								p := a2a.NewTextPart("Thinking...")
								p.SetMeta(ToA2AMetaKey("thought"), true)
								return p
							}(),
						},
					},
					Append: false, LastChunk: false,
				},
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{
						Parts: a2a.ContentParts{a2a.NewTextPart("Done")},
					},
					Append: false, LastChunk: true,
				},
				newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil),
			},
			wantArtifactMeta: []map[string]any{
				{ToA2AMetaKey("invocation_id"): "inv1"},
				{ToA2AMetaKey("invocation_id"): "inv1"},
			},
		},
		{
			name: "mixed segments",
			events: []*session.Event{
				{
					LLMResponse: modelResponseFromParts(
						&genai.Part{Text: "Thought part", Thought: true},
						genai.NewPartFromText("Text part"),
					),
					Author: "agent",
				},
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{
						Parts: a2a.ContentParts{
							func() *a2a.Part {
								p := a2a.NewTextPart("Thought part")
								p.SetMeta(ToA2AMetaKey("thought"), true)
								return p
							}(),
							a2a.NewTextPart("Text part"),
						},
					},
					Append: false, LastChunk: true,
				},
				newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil),
			},
		},
		{
			name: "sequential distinct artifact chains",
			events: []*session.Event{
				{LLMResponse: modelPartialResponseFromParts(genai.NewPartFromText("1.a")), Author: "agent"},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("1.final")), Author: "agent"},
				{LLMResponse: modelPartialResponseFromParts(genai.NewPartFromText("2.a")), Author: "agent"},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("2.final")), Author: "agent"},
			},
			wantEvents: []a2a.Event{
				a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil),
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("1.a")}},
					Append:   false, LastChunk: false,
				},
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("1.final")}},
					Append:   false, LastChunk: true,
				},
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("2.a")}},
					Append:   false, LastChunk: false,
				},
				&a2a.TaskArtifactUpdateEvent{
					Artifact: &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("2.final")}},
					Append:   false, LastChunk: true,
				},
				newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil),
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			agent, _ := newEventReplayAgent(tc.events, nil)
			executor := NewExecutor(ExecutorConfig{
				RunnerConfig: runner.Config{AppName: agent.Name(), Agent: agent, SessionService: session.InMemoryService()},
				OutputMode:   OutputArtifactPerEvent,
			})

			var gotEvents []a2a.Event
			reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: hiMsg, StoredTask: task}

			for event, err := range executor.Execute(t.Context(), reqCtx) {
				if err != nil {
					t.Fatalf("executor.Execute() error = %v", err)
				}
				gotEvents = append(gotEvents, event)
			}

			ignoreOptions := []cmp.Option{
				cmpopts.IgnoreFields(a2a.Message{}, "ID"),
				cmpopts.IgnoreFields(a2a.Artifact{}, "ID", "Metadata"), // checked manually
				cmpopts.IgnoreFields(a2a.TaskStatus{}, "Timestamp"),
				cmpopts.IgnoreFields(a2a.TaskStatusUpdateEvent{}, "Metadata", "TaskID", "ContextID"),
				cmpopts.IgnoreFields(a2a.TaskArtifactUpdateEvent{}, "Metadata", "TaskID", "ContextID"),
			}
			if len(gotEvents) != len(tc.wantEvents) {
				t.Fatalf("got %d events, want %d", len(gotEvents), len(tc.wantEvents))
			}

			authorToID, lastFinishedID := make(map[string]a2a.ArtifactID), make(map[string]a2a.ArtifactID)
			artifactCount := 0

			for i := range gotEvents {
				got := gotEvents[i]
				want := tc.wantEvents[i]

				if diff := cmp.Diff(want, got, ignoreOptions...); diff != "" {
					t.Errorf("event[%d] mismatch (-want +got):\n%s", i, diff)
				}

				// Metadata check for cases that care about it
				if ge, ok := got.(*a2a.TaskArtifactUpdateEvent); ok {
					if artifactCount < len(tc.wantArtifactMeta) {
						wantMeta := tc.wantArtifactMeta[artifactCount]
						for k, v := range wantMeta {
							if gotV := ge.Artifact.Metadata[k]; gotV != v {
								t.Errorf("event[%d] Metadata[%s] = %v, want %v", i, k, gotV, v)
							}
						}
					}
					artifactCount++
				}

				// Custom check for ArtifactID consistency
				if ge, ok := got.(*a2a.TaskArtifactUpdateEvent); ok {
					author := tc.events[i-1].Author // i-1 because first event is TaskStatusUpdateEvent
					if id, ok := authorToID[author]; ok {
						if ge.Artifact.ID != id {
							t.Errorf("event[%d] expected ArtifactID %v, got %v", i, id, ge.Artifact.ID)
						}
					} else {
						// New artifact stream started for this author
						if prevID, ok := lastFinishedID[author]; ok {
							if ge.Artifact.ID == prevID {
								t.Errorf("event[%d] expected NEW ArtifactID, but got same as previous chain: %v", i, ge.Artifact.ID)
							}
						}
						authorToID[author] = ge.Artifact.ID
					}
					if !tc.events[i-1].Partial {
						// Stream ended for this author
						lastFinishedID[author] = ge.Artifact.ID
						delete(authorToID, author)
					}
				}
			}
		})
	}
}

func TestExecutor_RunnerProvider(t *testing.T) {
	wantText := "Hello"
	ctx := t.Context()
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	hiMsg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("hi"))
	reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: hiMsg, StoredTask: task}

	runnerConfig := runner.Config{
		AppName:        "test",
		SessionService: session.InMemoryService(),
		Agent:          utils.Must(agent.New(agent.Config{Name: "agent"})),
	}
	executor := NewExecutor(ExecutorConfig{
		RunnerConfig: runnerConfig,
		RunnerProvider: func(pCtx context.Context, pReqCtx *a2asrv.ExecutorContext, plugin *plugin.Plugin) (RunnerConfig, Runner, error) {
			return toInternalRunnerConfig(runnerConfig), &testRunner{
				runFunc: func(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						yield(&session.Event{LLMResponse: modelResponseFromParts(genai.NewPartFromText(wantText))}, nil)
					}
				},
			}, nil
		},
	})

	var events []a2a.Event
	for event, err := range executor.Execute(ctx, reqCtx) {
		if err != nil {
			t.Fatalf("executor.Execute() error = %v", err)
		}
		events = append(events, event)
	}
	if len(events) < 2 {
		t.Fatalf("executor.Execute() produced %d events, want at least 2", len(events))
	}
	ta, ok := events[1].(*a2a.TaskArtifactUpdateEvent)
	if !ok {
		t.Fatalf("queue.events[1] = %T, want a2a.TaskArtifactUpdateEvent", events[1])
	}
	if ta.Artifact.Parts[0].Text() != wantText {
		t.Fatalf("ta.Artifact.Parts[0] = %v, want text part with text = %q", ta.Artifact.Parts[0], wantText)
	}
}

type testRunner struct {
	runFunc func(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error]
}

func (r *testRunner) Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error] {
	return r.runFunc(ctx, userID, sessionID, msg, cfg)
}

func TestExecutor_LargeIntegerInToolResponse(t *testing.T) {
	testCases := []struct {
		name  string
		value any
		want  string
	}{
		{name: "just beyond 2^53", value: int64(9007199254740993), want: `{"ids":[9007199254740993]}`},
		{name: "beyond uint64", value: json.Number("18446744073709551617"), want: `{"ids":[18446744073709551617]}`},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			response := genai.NewPartFromFunctionResponse("lookup", map[string]any{"ids": []any{tc.value}})
			agent, err := newEventReplayAgent([]*session.Event{{LLMResponse: modelResponseFromParts(response)}}, nil)
			if err != nil {
				t.Fatalf("newEventReplayAgent() error = %v, want nil", err)
			}
			handler := a2asrv.NewHandler(NewExecutor(ExecutorConfig{
				RunnerConfig: runner.Config{AppName: agent.Name(), Agent: agent, SessionService: session.InMemoryService()},
			}))

			result, err := handler.SendMessage(t.Context(), &a2a.SendMessageRequest{
				Message: a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("hi")),
			})
			if err != nil {
				t.Fatalf("handler.SendMessage() error = %v, want nil", err)
			}
			// Read the task back, so the value also went through the task store.
			task, err := handler.GetTask(t.Context(), &a2a.GetTaskRequest{ID: result.TaskInfo().TaskID})
			if err != nil {
				t.Fatalf("handler.GetTask() error = %v, want nil", err)
			}

			if task.Status.State != a2a.TaskStateCompleted {
				t.Fatalf("task.Status.State = %q, want %q", task.Status.State, a2a.TaskStateCompleted)
			}
			if len(task.Artifacts) != 1 || len(task.Artifacts[0].Parts) != 1 {
				t.Fatalf("task.Artifacts = %+v, want one artifact with one part", task.Artifacts)
			}
			data, ok := task.Artifacts[0].Parts[0].Data().(map[string]any)
			if !ok {
				t.Fatalf("part data is %T, want map[string]any", task.Artifacts[0].Parts[0].Data())
			}
			got, err := json.Marshal(data["response"])
			if err != nil {
				t.Fatalf("json.Marshal() error = %v, want nil", err)
			}
			if string(got) != tc.want {
				t.Errorf("tool response in the task = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestExecutor_ExposeErrorDetails(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	hiMsgForTask := a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("hi"))

	testCases := []struct {
		name               string
		events             []*session.Event
		createSessionFails bool
		agentRunFails      error
		afterEvent         AfterEventCallback
		exposeErrorDetails bool
		wantErrorText      string
		wantWarnCount      int
		wantCallbackErr    string
	}{
		{
			name:               "session setup failure exposes details",
			createSessionFails: true,
			exposeErrorDetails: true,
			wantErrorText:      "failed to create a session: session creation failed",
			wantCallbackErr:    "failed to create a session: session creation failed",
		},
		{
			name:               "session setup failure redacted by default",
			createSessionFails: true,
			wantErrorText:      "agent run failed",
			wantWarnCount:      1,
			wantCallbackErr:    "failed to create a session: session creation failed",
		},
		{
			name:               "agent run failure exposes details",
			agentRunFails:      fmt.Errorf("database connection refused"),
			exposeErrorDetails: true,
			wantErrorText:      "agent run failed: database connection refused",
			wantCallbackErr:    "database connection refused",
		},
		{
			name:            "agent run failure redacted by default",
			agentRunFails:   fmt.Errorf("database connection refused"),
			wantErrorText:   "agent run failed",
			wantWarnCount:   1,
			wantCallbackErr: "database connection refused",
		},
		{
			name: "llm failure always relays error response",
			events: []*session.Event{
				{LLMResponse: model.LLMResponse{ErrorCode: "503", ErrorMessage: "model overloaded"}},
			},
			wantErrorText:   `llm error response (code 503): "model overloaded"`,
			wantCallbackErr: `llm error response (code 503): "model overloaded"`,
		},
		{
			name: "relayed remote agent failure redacted by default",
			events: []*session.Event{
				{
					LLMResponse: model.LLMResponse{
						ErrorMessage: "agent run failed: downstream db secret",
						CustomMetadata: map[string]any{
							customMetaTaskIDKey:   "remote-task-1",
							customMetaResponseKey: map[string]any{"status": map[string]any{"state": "TASK_STATE_FAILED", "message": map[string]any{"parts": []any{map[string]any{"text": "downstream db secret"}}}}},
						},
					},
				},
			},
			wantErrorText:   "agent run failed",
			wantWarnCount:   1,
			wantCallbackErr: "downstream db secret",
		},
		{
			name: "relayed remote agent failure exposes details",
			events: []*session.Event{
				{
					LLMResponse: model.LLMResponse{
						ErrorMessage: "agent run failed: downstream db secret",
						CustomMetadata: map[string]any{
							customMetaTaskIDKey:   "remote-task-1",
							customMetaResponseKey: map[string]any{"status": map[string]any{"state": "TASK_STATE_FAILED", "message": map[string]any{"parts": []any{map[string]any{"text": "downstream db secret"}}}}},
						},
					},
				},
			},
			exposeErrorDetails: true,
			wantErrorText:      `llm error response: "agent run failed: downstream db secret"`,
			wantCallbackErr:    "downstream db secret",
		},
		{
			name: "processor failure exposes details",
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello"))},
			},
			afterEvent: func(ctx ExecutorContext, event *session.Event, processed *a2a.TaskArtifactUpdateEvent) error {
				return fmt.Errorf("plugin aborted execution")
			},
			exposeErrorDetails: true,
			wantErrorText:      "processor failed: plugin aborted execution",
			wantCallbackErr:    "plugin aborted execution",
		},
		{
			name: "processor failure redacted by default",
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello"))},
			},
			afterEvent: func(ctx ExecutorContext, event *session.Event, processed *a2a.TaskArtifactUpdateEvent) error {
				return fmt.Errorf("plugin aborted execution")
			},
			wantErrorText:   "agent run failed",
			wantWarnCount:   1,
			wantCallbackErr: "plugin aborted execution",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			warns := &warnLogRecorder{}
			ctx := log.AttachLogger(t.Context(), slog.New(warns))

			agent, err := newEventReplayAgent(tc.events, tc.agentRunFails)
			if err != nil {
				t.Fatalf("newEventReplayAgent() error = %v, want nil", err)
			}
			sessionService := &testSessionService{Service: session.InMemoryService(), createErr: tc.createSessionFails}
			runnerConfig := runner.Config{AppName: agent.Name(), Agent: agent, SessionService: sessionService}
			var gotCallbackErr error
			executor := NewExecutor(ExecutorConfig{
				RunnerConfig:       runnerConfig,
				AfterEventCallback: tc.afterEvent,
				AfterExecuteCallback: func(ctx ExecutorContext, finalUpdate *a2a.TaskStatusUpdateEvent, err error) error {
					gotCallbackErr = err
					return nil
				},
				ExposeErrorDetails: tc.exposeErrorDetails,
			})

			reqCtx := &a2asrv.ExecutorContext{
				TaskID:     task.ID,
				ContextID:  task.ContextID,
				Message:    hiMsgForTask,
				StoredTask: task,
			}

			var finalStatus *a2a.TaskStatusUpdateEvent
			for event, err := range executor.Execute(ctx, reqCtx) {
				if err != nil {
					t.Fatalf("executor.Execute() error = %v, want nil", err)
				}
				if statusEv, ok := event.(*a2a.TaskStatusUpdateEvent); ok && statusEv.Status.State == a2a.TaskStateFailed {
					finalStatus = statusEv
				}
			}

			if finalStatus == nil {
				t.Fatalf("executor.Execute() did not emit a failed TaskStatusUpdateEvent")
			}
			if finalStatus.Status.Message == nil || len(finalStatus.Status.Message.Parts) == 0 {
				t.Fatalf("failed event has no message parts: %v", finalStatus.Status.Message)
			}
			gotText := finalStatus.Status.Message.Parts[0].Text()
			if gotText != tc.wantErrorText {
				t.Errorf("error text = %q, want %q", gotText, tc.wantErrorText)
			}
			isErr, _ := finalStatus.Status.Message.Parts[0].Metadata[metadataIsErrMessageKey].(bool)
			if !isErr {
				t.Errorf("metadataIsErrMessageKey = %v, want true", isErr)
			}
			if gotCallbackErr == nil || !strings.Contains(gotCallbackErr.Error(), tc.wantCallbackErr) {
				t.Errorf("AfterExecuteCallback err = %v, want containing %q", gotCallbackErr, tc.wantCallbackErr)
			}
			gotWarns := warns.agentRunFailedWarns()
			if len(gotWarns) != tc.wantWarnCount {
				t.Fatalf("got %d warn logs, want %d", len(gotWarns), tc.wantWarnCount)
			}
			if tc.wantWarnCount > 0 && !strings.Contains(gotWarns[0].errText, tc.wantCallbackErr) {
				t.Errorf("logged error = %q, want containing %q", gotWarns[0].errText, tc.wantCallbackErr)
			}
			if !tc.exposeErrorDetails {
				if cm, ok := finalStatus.Metadata[metadataCustomMetaKey].(map[string]any); ok {
					if _, hasResp := cm[customMetaResponseKey]; hasResp {
						t.Errorf("metadata[%q] still contains %q: %v", metadataCustomMetaKey, customMetaResponseKey, cm)
					}
				}
			}
		})
	}
}
