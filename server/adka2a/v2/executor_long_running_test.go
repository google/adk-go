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
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// longRunningCall is an event holding one long-running function call.
func longRunningCall(id, name string) *session.Event {
	return &session.Event{
		Author:             "test",
		LongRunningToolIDs: []string{id},
		LLMResponse:        modelResponseFromParts(&genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: name}}),
	}
}

func dataField(part *a2a.Part, key string) any {
	data, _ := part.Data().(map[string]any)
	return data[key]
}

// A credential request ends input-required too: the a2a-go v2 server ends an execution only at a terminal or
// input-required event. The v0.3 executor of package server/adka2a reports such a run auth-required.
func TestExecute_LongRunningCallsEndInputRequired(t *testing.T) {
	testCases := []struct {
		name  string
		calls []string
	}{
		{name: "credential request", calls: []string{"adk_request_credential"}},
		{name: "other call", calls: []string{"do_thing"}},
		{name: "credential request then other call", calls: []string{"adk_request_credential", "do_thing"}},
		{name: "other call then credential request", calls: []string{"do_thing", "adk_request_credential"}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var events []*session.Event
			for i, name := range tc.calls {
				events = append(events, longRunningCall(fmt.Sprintf("call-%d", i+1), name))
			}
			run := newScriptedRun(events...)
			executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})

			res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

			for _, event := range res.events {
				if _, ok := event.(*a2a.TaskArtifactUpdateEvent); ok {
					t.Errorf("Execute() published an artifact update, want none: %v", describe(res.events))
				}
			}
			final := lastStatus(t, res.events)
			if final.Status.State != a2a.TaskStateInputRequired {
				t.Errorf("final state = %s, want %s", final.Status.State, a2a.TaskStateInputRequired)
			}
			var gotNames []any
			for i, part := range final.Status.Message.Parts {
				gotNames = append(gotNames, dataField(part, "name"))
				if part.Meta()[a2aDataPartMetaLongRunningKey] != true {
					t.Errorf("final part %d %s = %v, want true", i, a2aDataPartMetaLongRunningKey, part.Meta()[a2aDataPartMetaLongRunningKey])
				}
			}
			var wantNames []any
			for _, name := range tc.calls {
				wantNames = append(wantNames, name)
			}
			if diff := cmp.Diff(wantNames, gotNames); diff != "" {
				t.Errorf("final message calls mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(wantInvocationMeta(), final.Metadata); diff != "" {
				t.Errorf("final metadata mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestExecute_LongRunningMarkingAppliesToCustomPartConverter(t *testing.T) {
	run := newScriptedRun(longRunningCall("c1", "adk_request_credential"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		GenAIPartConverter: func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			if part.FunctionCall == nil {
				return []*a2a.Part{a2a.NewTextPart(part.Text)}, nil
			}
			out := a2a.NewDataPart(map[string]any{"name": part.FunctionCall.Name, "id": part.FunctionCall.ID})
			out.Metadata = map[string]any{a2aDataPartMetaTypeKey: a2aDataPartTypeFunctionCall}
			return []*a2a.Part{out}, nil
		},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	final := lastStatus(t, res.events)
	if final.Status.State != a2a.TaskStateInputRequired {
		t.Errorf("final state = %s, want input-required", final.Status.State)
	}
	if got := final.Status.Message.Parts[0].Meta()[a2aDataPartMetaLongRunningKey]; got != true {
		t.Errorf("final part 0 %s = %v, want true", a2aDataPartMetaLongRunningKey, got)
	}
}

// Fails if: only the first part a converter returns for a long-running call is
// marked, or a part that is not a function-call data part is marked.
func TestExecute_LongRunningMarksEveryReturnedFunctionCall(t *testing.T) {
	callPart := func(id string) *a2a.Part {
		p := a2a.NewDataPart(map[string]any{"id": id})
		p.Metadata = map[string]any{a2aDataPartMetaTypeKey: a2aDataPartTypeFunctionCall}
		return p
	}
	run := newScriptedRun(longRunningCall("lr1", "approve"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		GenAIPartConverter: func(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) {
			return []*a2a.Part{callPart("lr1"), callPart("other"), a2a.NewTextPart("note")}, nil
		},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	final := lastStatus(t, res.events)
	if final.Status.State != a2a.TaskStateInputRequired {
		t.Fatalf("final state = %s, want input-required", final.Status.State)
	}
	type mark struct {
		ID, Text    string
		LongRunning any
	}
	var got []mark
	for _, part := range final.Status.Message.Parts {
		id, _ := dataField(part, "id").(string)
		got = append(got, mark{ID: id, Text: part.Text(), LongRunning: part.Meta()[a2aDataPartMetaLongRunningKey]})
	}
	want := []mark{{ID: "lr1", LongRunning: true}, {ID: "other", LongRunning: true}, {Text: "note"}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("final message parts mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: a converter's result for a long-running call that holds a nil part
// is published instead of failing the task, or the failure names another
// long-running part than the one whose result holds the nil part.
func TestExecute_InputRequiredNilElementFailsTask(t *testing.T) {
	run := newScriptedRun(&session.Event{
		Author:             "test",
		LongRunningToolIDs: []string{"lr1", "lr2"},
		LLMResponse: modelResponseFromParts(
			&genai.Part{FunctionCall: &genai.FunctionCall{ID: "lr1", Name: "approve"}},
			&genai.Part{FunctionCall: &genai.FunctionCall{ID: "lr2", Name: "approve"}},
		),
	})
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		GenAIPartConverter: func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			if part.FunctionCall.ID == "lr2" {
				return []*a2a.Part{nil}, nil
			}
			return []*a2a.Part{a2a.NewTextPart(part.FunctionCall.ID)}, nil
		},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	final := lastStatus(t, res.events)
	if final.Status.State != a2a.TaskStateFailed {
		t.Fatalf("final state = %s, want failed", final.Status.State)
	}
	want := []string{"processor failed: input required processing failed: failed to convert input required parts to A2A parts: part 1: part converter returned a nil part at index 0"}
	if diff := cmp.Diff(want, statusTexts(final)); diff != "" {
		t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: the parts a converter returns for a long-running call along with an
// error are published instead of failing the task.
func TestExecute_InputRequiredConverterErrorFailsTask(t *testing.T) {
	run := newScriptedRun(longRunningCall("lr1", "approve"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		GenAIPartConverter: func(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) {
			return []*a2a.Part{a2a.NewTextPart("k")}, errors.New("boom")
		},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	final := lastStatus(t, res.events)
	if final.Status.State != a2a.TaskStateFailed {
		t.Fatalf("final state = %s, want failed", final.Status.State)
	}
	want := []string{"processor failed: input required processing failed: failed to convert input required parts to A2A parts: boom"}
	if diff := cmp.Diff(want, statusTexts(final)); diff != "" {
		t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
	}
}

func TestExecute_LongRunningPartsConvertedToNothingFailTask(t *testing.T) {
	dropCalls := func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
		if part.FunctionCall != nil {
			return nil, nil
		}
		return []*a2a.Part{a2a.NewTextPart(part.Text)}, nil
	}

	t.Run("no error event", func(t *testing.T) {
		run := newScriptedRun(textEvent("before"), longRunningCall("c1", "do_thing"))
		executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider(), GenAIPartConverter: dropCalls})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

		if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "status:failed"}, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if got := res.events[2].(*a2a.TaskArtifactUpdateEvent).Artifact.Parts[0].Text(); got != "before" {
			t.Errorf("artifact text = %q, want %q", got, "before")
		}
		failed := lastStatus(t, res.events)
		if diff := cmp.Diff([]string{"Long-running function calls produced no A2A response parts"}, statusTexts(failed)); diff != "" {
			t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
		}
		if _, ok := failed.Status.Message.Parts[0].Meta()[metadataIsErrMessageKey]; ok {
			t.Errorf("failed part has %s, want none", metadataIsErrMessageKey)
		}
		if diff := cmp.Diff(wantInvocationMeta(), failed.Metadata); diff != "" {
			t.Errorf("failed metadata mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("error event wins", func(t *testing.T) {
		run := newScriptedRun(textEvent("before"), longRunningCall("c1", "do_thing"), &session.Event{LLMResponse: model.LLMResponse{ErrorMessage: "boom"}})
		executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider(), GenAIPartConverter: dropCalls})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

		failed := lastStatus(t, res.events)
		if failed.Status.State != a2a.TaskStateFailed {
			t.Fatalf("final state = %s, want failed", failed.Status.State)
		}
		if diff := cmp.Diff([]string{"boom"}, statusTexts(failed)); diff != "" {
			t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestExecute_LongRunningResponseWithCustomPartConverter(t *testing.T) {
	response := &session.Event{
		Author:      "test",
		LLMResponse: modelResponseFromParts(&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "ask"}}),
	}
	run := newScriptedRun(longRunningCall("c1", "ask"), response)
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		GenAIPartConverter: func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			switch {
			case part.FunctionCall != nil:
				return []*a2a.Part{a2a.NewTextPart("call " + part.FunctionCall.Name)}, nil
			case part.FunctionResponse != nil:
				return []*a2a.Part{a2a.NewTextPart("response " + part.FunctionResponse.Name)}, nil
			}
			return []*a2a.Part{a2a.NewTextPart(part.Text)}, nil
		},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	for _, event := range res.events {
		if _, ok := event.(*a2a.TaskArtifactUpdateEvent); ok {
			t.Errorf("Execute() published an artifact update, want the response held back: %v", describe(res.events))
		}
	}
	final := lastStatus(t, res.events)
	if final.Status.State != a2a.TaskStateInputRequired {
		t.Fatalf("final state = %s, want input-required", final.Status.State)
	}
	if diff := cmp.Diff([]string{"call ask", "response ask"}, statusTexts(final)); diff != "" {
		t.Errorf("final message texts mismatch (-want +got):\n%s", diff)
	}
}

func TestExecute_ErrorMessageWithoutCodeFailsTask(t *testing.T) {
	run := newScriptedRun(&session.Event{LLMResponse: model.LLMResponse{ErrorMessage: "boom"}})
	executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:failed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	failed := lastStatus(t, res.events)
	if diff := cmp.Diff([]string{"boom"}, statusTexts(failed)); diff != "" {
		t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
	}
	if _, ok := failed.Metadata[metadataErrorCodeKey]; ok {
		t.Errorf("failed metadata = %v, want no %s", failed.Metadata, metadataErrorCodeKey)
	}
}

func TestExecute_ErrorEventBeatsLongRunningCalls(t *testing.T) {
	run := newScriptedRun(longRunningCall("c1", "do_thing"), &session.Event{LLMResponse: model.LLMResponse{ErrorCode: "X", ErrorMessage: "boom"}})
	executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:failed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"boom"}, statusTexts(lastStatus(t, res.events))); diff != "" {
		t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
	}
}

// pendingCallTask is a stored task in state whose status message holds the
// function call c1 named adk_request_credential.
func pendingCallTask(t *testing.T, state a2a.TaskState) *a2a.Task {
	t.Helper()
	parts, err := ToA2AParts([]*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "adk_request_credential"}}}, []string{"c1"})
	if err != nil {
		t.Fatalf("ToA2AParts() error = %v", err)
	}
	return &a2a.Task{
		ID:        hookTaskID,
		ContextID: hookContextID,
		Status:    a2a.TaskStatus{State: state, Message: a2a.NewMessageForTask(a2a.MessageRoleAgent, hookTask, parts...)},
	}
}

func TestHandleInputRequired_AcceptsAuthRequired(t *testing.T) {
	plain := genai.NewContentFromText("hello", genai.RoleUser)
	answered := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "adk_request_credential"}}}}
	testCases := []struct {
		name      string
		state     a2a.TaskState
		content   *genai.Content
		wantState a2a.TaskState // empty: no reply
	}{
		{name: "auth-required without answer", state: a2a.TaskStateAuthRequired, content: plain, wantState: a2a.TaskStateAuthRequired},
		{name: "input-required without answer", state: a2a.TaskStateInputRequired, content: plain, wantState: a2a.TaskStateInputRequired},
		{name: "working", state: a2a.TaskStateWorking, content: plain},
		{name: "auth-required answered", state: a2a.TaskStateAuthRequired, content: answered},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			req := newHookRequest()
			req.StoredTask = pendingCallTask(t, tc.state)

			got, err := HandleInputRequired(req, tc.content)
			if err != nil {
				t.Fatalf("HandleInputRequired() error = %v", err)
			}

			if tc.wantState == "" {
				if got != nil {
					t.Fatalf("HandleInputRequired() = %v, want nil", got)
				}
				return
			}
			if got == nil {
				t.Fatalf("HandleInputRequired() = nil, want a %s update", tc.wantState)
			}
			if got.Status.State != tc.wantState {
				t.Errorf("reply state = %s, want %s", got.Status.State, tc.wantState)
			}
			parts := got.Status.Message.Parts
			if len(parts) != 2 || dataField(parts[0], "id") != "c1" || parts[1].Text() != `no input provided for function call ID "c1"` {
				t.Errorf("reply parts = %v, want the call c1 and the missing-input text", parts)
			}
		})
	}
}

func TestExecute_UnansweredContinuationRepliesInPriorState(t *testing.T) {
	for _, state := range []a2a.TaskState{a2a.TaskStateAuthRequired, a2a.TaskStateInputRequired} {
		t.Run(stateName(state), func(t *testing.T) {
			run := newScriptedRun()
			executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})
			req := newHookRequest()
			req.StoredTask = pendingCallTask(t, state)

			res := collect(t.Context(), executor, req)

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if diff := cmp.Diff([]string{"status:" + stateName(state)}, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(wantLegacyMeta(), res.events[0].Meta()); diff != "" {
				t.Errorf("reply metadata mismatch (-want +got):\n%s", diff)
			}
			if n := len(run.runCalls()); n != 0 {
				t.Errorf("runner called %d times, want 0", n)
			}
			if _, err := run.sessions.Get(t.Context(), &session.GetRequest{AppName: hookAppName, UserID: hookUserID, SessionID: hookContextID}); err != nil {
				t.Errorf("sessions.Get() error = %v, want the session resolved before the reply", err)
			}
		})
	}
}

// A long-running call or its response is recorded only from a non-partial event; a partial copy is removed from the
// published event and not recorded.
// Fails if: a long-running call or response in a partial event is recorded for the final status update.
func TestExecute_LongRunningPartsRecordedFromNonPartialEventsOnly(t *testing.T) {
	callPart := &genai.Part{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "ask"}}
	responsePart := &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "ask"}}
	partialCall := &session.Event{Author: "test", LongRunningToolIDs: []string{"c1"}, LLMResponse: modelPartialResponseFromParts(callPart)}
	call := &session.Event{Author: "test", LongRunningToolIDs: []string{"c1"}, LLMResponse: modelResponseFromParts(callPart)}
	partialResponse := &session.Event{Author: "test", LLMResponse: modelPartialResponseFromParts(responsePart)}
	response := &session.Event{Author: "test", LLMResponse: modelResponseFromParts(responsePart)}

	testCases := []struct {
		name   string
		events []*session.Event
		// wantEvents is the stream Execute yields, by kind and state.
		wantEvents []string
		// wantParts is the final status message, one "<type> <id>" entry per part.
		wantParts []string
	}{
		{
			name:       "call only in a partial event",
			events:     []*session.Event{partialCall},
			wantEvents: []string{"task:submitted", "status:working", "status:completed"},
		},
		{
			name:       "response to a call seen only in a partial event",
			events:     []*session.Event{partialCall, response},
			wantEvents: []string{"task:submitted", "status:working", "artifact", "status:completed"},
		},
		{
			name:       "call in a partial then a non-partial event",
			events:     []*session.Event{partialCall, call},
			wantEvents: []string{"task:submitted", "status:working", "status:input_required"},
			wantParts:  []string{"function_call c1"},
		},
		{
			name:       "response only in a partial event",
			events:     []*session.Event{call, partialResponse},
			wantEvents: []string{"task:submitted", "status:working", "status:input_required"},
			wantParts:  []string{"function_call c1"},
		},
		{
			name:       "response in a partial then a non-partial event",
			events:     []*session.Event{call, partialResponse, response},
			wantEvents: []string{"task:submitted", "status:working", "status:input_required"},
			wantParts:  []string{"function_call c1", "function_response c1"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun(tc.events...)
			executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})

			res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

			if diff := cmp.Diff(tc.wantEvents, describe(res.events)); diff != "" {
				t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			final := lastStatus(t, res.events)
			var gotParts []string
			if final.Status.Message != nil {
				for _, part := range final.Status.Message.Parts {
					gotParts = append(gotParts, fmt.Sprintf("%v %v", part.Meta()[a2aDataPartMetaTypeKey], dataField(part, "id")))
				}
			}
			if diff := cmp.Diff(tc.wantParts, gotParts); diff != "" {
				t.Errorf("final message parts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// A function response is long-running only when a non-partial event carried its call; the response event's own
// LongRunningToolIDs do not make it one.
// Fails if: a response whose id is only in its own event's LongRunningToolIDs is held for the final status update.
func TestExecute_LongRunningResponseNeedsRecordedCall(t *testing.T) {
	callPart := &genai.Part{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "ask"}}
	partialCall := &session.Event{Author: "test", LongRunningToolIDs: []string{"c1"}, LLMResponse: modelPartialResponseFromParts(callPart)}
	response := &session.Event{
		Author:             "test",
		LongRunningToolIDs: []string{"c1"},
		LLMResponse:        modelResponseFromParts(&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "ask"}}),
	}
	run := newScriptedRun(partialCall, response)
	executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "status:completed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	var gotParts []string
	for _, part := range res.events[2].(*a2a.TaskArtifactUpdateEvent).Artifact.Parts {
		gotParts = append(gotParts, fmt.Sprintf("%v %v", part.Meta()[a2aDataPartMetaTypeKey], dataField(part, "id")))
	}
	if diff := cmp.Diff([]string{"function_response c1"}, gotParts); diff != "" {
		t.Errorf("artifact parts mismatch (-want +got):\n%s", diff)
	}
}

// A long-running call or response that two non-partial events carry under the same id is put into the final status
// message once.
// Fails if: a part whose id was already recorded is recorded again.
func TestExecute_RepeatedLongRunningPartRecordedOnce(t *testing.T) {
	call := longRunningCall("c1", "ask")
	response := &session.Event{Author: "test", LLMResponse: modelResponseFromParts(&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "ask"}})}

	testCases := []struct {
		name   string
		events []*session.Event
		// wantParts is the final status message, one "<type> <id>" entry per part.
		wantParts []string
	}{
		{
			name:      "call repeated",
			events:    []*session.Event{call, call},
			wantParts: []string{"function_call c1"},
		},
		{
			name:      "response repeated",
			events:    []*session.Event{call, response, response},
			wantParts: []string{"function_call c1", "function_response c1"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun(tc.events...)
			executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})

			res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

			if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:input_required"}, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			var gotParts []string
			for _, part := range lastStatus(t, res.events).Status.Message.Parts {
				gotParts = append(gotParts, fmt.Sprintf("%v %v", part.Meta()[a2aDataPartMetaTypeKey], dataField(part, "id")))
			}
			if diff := cmp.Diff(tc.wantParts, gotParts); diff != "" {
				t.Errorf("final message parts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
