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

package adka2a_test

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/platform"
	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// legacyMessage returns a message with id "m", role and one text part per text.
func legacyMessage(role a2a.MessageRole, texts ...string) *a2a.Message {
	parts := make(a2a.ContentParts, 0, len(texts))
	for _, text := range texts {
		parts = append(parts, a2a.NewTextPart(text))
	}
	return &a2a.Message{ID: "m", Role: role, Parts: parts}
}

// legacyThoughtPart returns a text part that converts to a thought part.
func legacyThoughtPart(text string) *a2a.Part {
	part := a2a.NewTextPart(text)
	part.SetMeta(adka2a.ToA2AMetaKey("thought"), true)
	return part
}

// legacyLongRunningPart returns a text part "call" flagged adk_is_long_running.
func legacyLongRunningPart() *a2a.Part {
	part := a2a.NewTextPart("call")
	part.SetMeta(adka2a.ToA2AMetaKey("is_long_running"), true)
	return part
}

// legacyCallConverter converts a part with text "call" to a function call with
// id and name "wait", and every other part with adka2a.ToGenAIParts.
func legacyCallConverter(id string) adka2a.A2APartConverter {
	return func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
		if part.Text() == "call" {
			return []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: id, Name: "wait"}}}, nil
		}
		return adka2a.ToGenAIParts([]*a2a.Part{part})
	}
}

// legacyDropConverter drops the parts whose text is drop and converts the rest
// with adka2a.ToGenAIParts.
func legacyDropConverter(drop string) adka2a.A2APartConverter {
	return func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
		if part.Text() == drop {
			return nil, nil
		}
		return adka2a.ToGenAIParts([]*a2a.Part{part})
	}
}

// eventParts returns the parts of the event's content, or nil without content.
func eventParts(event *session.Event) []*genai.Part {
	if event.Content == nil {
		return nil
	}
	return event.Content.Parts
}

// noActions is the Actions value of an event that received no action.
func noActions() session.EventActions {
	return session.EventActions{StateDelta: map[string]any{}, ArtifactDelta: map[string]int64{}}
}

// Fails if: the legacy message conversion reads the message's metadata
// (actions, state delta, custom metadata, error code, usage metadata) or its
// task and context ids.
func TestLegacyMessageToSessionEvent_IgnoresMessageMetadata(t *testing.T) {
	msg := &a2a.Message{
		ID: "m", Role: a2a.MessageRoleAgent, TaskID: "t", ContextID: "c",
		Parts: a2a.ContentParts{a2a.NewTextPart("hi")},
		Metadata: map[string]any{
			"adk_actions":         map[string]any{"escalate": true, "skipSummarization": true, "stateDelta": map[string]any{"k": "v"}},
			"adk_escalate":        true,
			"adk_custom_metadata": map[string]any{"x": 1},
			"adk_error_code":      "E1",
			"adk_usage_metadata":  map[string]any{"promptTokenCount": 3},
		},
	}

	got, err := adka2a.LegacyMessageToSessionEvent(peerTestContext(t), msg, "", nil)
	if err != nil {
		t.Fatalf("LegacyMessageToSessionEvent() error = %v, want nil", err)
	}

	if diff := cmp.Diff(noActions(), got.Actions); diff != "" {
		t.Errorf("Actions mismatch (-want +got):\n%s", diff)
	}
	if got.CustomMetadata != nil {
		t.Errorf("CustomMetadata = %v, want nil", got.CustomMetadata)
	}
	if got.ErrorCode != "" {
		t.Errorf("ErrorCode = %q, want empty", got.ErrorCode)
	}
	if got.UsageMetadata != nil {
		t.Errorf("UsageMetadata = %+v, want nil", got.UsageMetadata)
	}
	want := &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "hi"}}}
	if diff := cmp.Diff(want, got.Content); diff != "" {
		t.Errorf("Content mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: an empty author gives the context's agent name instead of
// "a2a agent", a given author is not used, or the branch or invocation id do
// not come from the context.
func TestLegacyMessageToSessionEvent_DefaultAuthorWithContext(t *testing.T) {
	testCases := []struct {
		name       string
		author     string
		wantAuthor string
	}{
		{name: "empty author", author: "", wantAuthor: "a2a agent"},
		{name: "given author", author: "test-author", wantAuthor: "test-author"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := peerTestContext(t)

			got, err := adka2a.LegacyMessageToSessionEvent(ctx, legacyMessage(a2a.MessageRoleAgent, "hi"), tc.author, nil)
			if err != nil {
				t.Fatalf("LegacyMessageToSessionEvent() error = %v, want nil", err)
			}

			if got.Author != tc.wantAuthor {
				t.Errorf("Author = %q, want %q", got.Author, tc.wantAuthor)
			}
			if got.Branch != "main" {
				t.Errorf("Branch = %q, want %q", got.Branch, "main")
			}
			if got.InvocationID != ctx.InvocationID() {
				t.Errorf("InvocationID = %q, want %q", got.InvocationID, ctx.InvocationID())
			}
		})
	}
}

// Fails if: a part the converter drops stops the conversion of the parts after
// it, or the remaining parts change order.
func TestLegacyMessageToSessionEvent_DroppedPartKeepsOrder(t *testing.T) {
	msg := legacyMessage(a2a.MessageRoleUser, "a", "b", "c")

	got, err := adka2a.LegacyMessageToSessionEvent(peerTestContext(t), msg, "", legacyDropConverter("b"))
	if err != nil {
		t.Fatalf("LegacyMessageToSessionEvent() error = %v, want nil", err)
	}

	want := &genai.Content{Role: "user", Parts: []*genai.Part{{Text: "a"}, {Text: "c"}}}
	if diff := cmp.Diff(want, got.Content); diff != "" {
		t.Errorf("Content mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: a message without parts gives nil content parts, or an unset role
// maps to "user".
func TestLegacyMessageToSessionEvent_ZeroMessage(t *testing.T) {
	got, err := adka2a.LegacyMessageToSessionEvent(peerTestContext(t), &a2a.Message{}, "", nil)
	if err != nil {
		t.Fatalf("LegacyMessageToSessionEvent() error = %v, want nil", err)
	}

	want := &genai.Content{Role: "model", Parts: []*genai.Part{}}
	if diff := cmp.Diff(want, got.Content); diff != "" {
		t.Errorf("Content mismatch (-want +got):\n%s", diff)
	}
	if got.LongRunningToolIDs != nil {
		t.Errorf("LongRunningToolIDs = %v, want nil", got.LongRunningToolIDs)
	}
}

// Fails if: the id of a function call converted from a part flagged
// adk_is_long_running does not reach the event's LongRunningToolIDs.
func TestLegacyMessageToSessionEvent_LongRunningToolIDs(t *testing.T) {
	msg := &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{legacyLongRunningPart(), a2a.NewTextPart("x")}}

	got, err := adka2a.LegacyMessageToSessionEvent(peerTestContext(t), msg, "", legacyCallConverter("fc-1"))
	if err != nil {
		t.Fatalf("LegacyMessageToSessionEvent() error = %v, want nil", err)
	}

	if diff := cmp.Diff([]string{"fc-1"}, got.LongRunningToolIDs); diff != "" {
		t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
	}
	wantParts := []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "fc-1", Name: "wait"}}, {Text: "x"}}
	if diff := cmp.Diff(wantParts, eventParts(got)); diff != "" {
		t.Errorf("parts mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: a long-running function call without an id records an empty
// long-running id instead of none.
func TestLegacyMessageToSessionEvent_LongRunningCallWithoutID(t *testing.T) {
	msg := &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{legacyLongRunningPart(), a2a.NewTextPart("x")}}

	got, err := adka2a.LegacyMessageToSessionEvent(peerTestContext(t), msg, "", legacyCallConverter(""))
	if err != nil {
		t.Fatalf("LegacyMessageToSessionEvent() error = %v, want nil", err)
	}

	if got.LongRunningToolIDs != nil {
		t.Errorf("LongRunningToolIDs = %#v, want nil", got.LongRunningToolIDs)
	}
	wantParts := []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "wait"}}, {Text: "x"}}
	if diff := cmp.Diff(wantParts, eventParts(got)); diff != "" {
		t.Errorf("parts mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: a nil message or a nil part does not fail the conversion, the
// converter's error is not wrapped with %w, or an event comes back with an
// error.
func TestLegacyMessageToSessionEvent_Errors(t *testing.T) {
	errBoom := errors.New("boom")
	failing := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) { return nil, errBoom }
	testCases := []struct {
		name    string
		msg     *a2a.Message
		conv    adka2a.A2APartConverter
		wantErr error
	}{
		{name: "nil message", msg: nil},
		{name: "nil part", msg: &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{nil}}},
		{name: "converter error", msg: legacyMessage(a2a.MessageRoleAgent, "hi"), conv: failing, wantErr: errBoom},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.LegacyMessageToSessionEvent(peerTestContext(t), tc.msg, "", tc.conv)
			if err == nil {
				t.Fatal("LegacyMessageToSessionEvent() error = nil, want an error")
			}
			if got != nil {
				t.Errorf("LegacyMessageToSessionEvent() event = %+v, want nil", got)
			}
			if tc.wantErr != nil && !errors.Is(err, tc.wantErr) {
				t.Errorf("LegacyMessageToSessionEvent() error = %v, want it to wrap %v", err, tc.wantErr)
			}
		})
	}
}

// Fails if: a task with artifacts drops any artifact or reorders them, a task
// whose artifacts all have no parts falls back to the status message, history
// wins over the status message, the status message loses its role, the first
// agent history message or an empty status message is taken, a history message
// whose role is not agent is taken, or a nil artifact or history element is
// treated as present.
func TestLegacyTaskToSessionEvent_MessageSource(t *testing.T) {
	artifact := func(texts ...string) *a2a.Artifact {
		return &a2a.Artifact{ID: "a", Parts: legacyMessage(a2a.MessageRoleAgent, texts...).Parts}
	}
	testCases := []struct {
		name string
		task *a2a.Task
		want *genai.Content
	}{
		{
			name: "all artifacts win over status message and history",
			task: &a2a.Task{
				ID: "t", Artifacts: []*a2a.Artifact{artifact("first"), artifact("second")},
				Status:  a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: legacyMessage(a2a.MessageRoleAgent, "status")},
				History: []*a2a.Message{legacyMessage(a2a.MessageRoleAgent, "hist")},
			},
			want: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "first"}, {Text: "second"}}},
		},
		{
			name: "part-less last artifact",
			task: &a2a.Task{
				ID: "t", Artifacts: []*a2a.Artifact{artifact("first"), {ID: "empty"}},
				Status: a2a.TaskStatus{State: a2a.TaskStateCompleted},
			},
			want: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "first"}}},
		},
		{
			name: "all artifacts part-less win over status message",
			task: &a2a.Task{
				ID: "t", Artifacts: []*a2a.Artifact{{ID: "e1"}, {ID: "e2"}},
				Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: legacyMessage(a2a.MessageRoleAgent, "status")},
			},
			want: &genai.Content{Role: "model", Parts: []*genai.Part{}},
		},
		{
			name: "status message wins over history",
			task: &a2a.Task{
				ID:      "t",
				Status:  a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: legacyMessage(a2a.MessageRoleAgent, "status")},
				History: []*a2a.Message{legacyMessage(a2a.MessageRoleAgent, "hist")},
			},
			want: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "status"}}},
		},
		{
			name: "status message keeps its role",
			task: &a2a.Task{ID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: legacyMessage(a2a.MessageRoleUser, "q")}},
			want: &genai.Content{Role: "user", Parts: []*genai.Part{{Text: "q"}}},
		},
		{
			name: "last agent history message when the status message has no parts",
			task: &a2a.Task{
				ID:     "t",
				Status: a2a.TaskStatus{State: a2a.TaskStateSubmitted, Message: &a2a.Message{ID: "s"}},
				History: []*a2a.Message{
					legacyMessage(a2a.MessageRoleAgent, "h1"),
					legacyMessage(a2a.MessageRoleAgent, "h2"),
					legacyMessage(a2a.MessageRoleUser, "u"),
				},
			},
			want: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "h2"}}},
		},
		{
			name: "trailing nil artifact",
			task: &a2a.Task{ID: "t", Artifacts: []*a2a.Artifact{artifact("x"), nil}, Status: a2a.TaskStatus{State: a2a.TaskStateCompleted}},
			want: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "x"}}},
		},
		{
			name: "only nil artifacts",
			task: &a2a.Task{
				ID: "t", Artifacts: []*a2a.Artifact{nil},
				Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: legacyMessage(a2a.MessageRoleAgent, "s")},
			},
			want: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "s"}}},
		},
		{
			name: "trailing nil history message",
			task: &a2a.Task{
				ID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateCompleted},
				History: []*a2a.Message{legacyMessage(a2a.MessageRoleAgent, "h"), nil},
			},
			want: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "h"}}},
		},
		{
			name: "history message with an unset role is skipped",
			task: &a2a.Task{
				ID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateCompleted},
				History: []*a2a.Message{legacyMessage(a2a.MessageRoleAgent, "a"), legacyMessage("", "b")},
			},
			want: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "a"}}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.LegacyTaskToSessionEvent(peerTestContext(t), tc.task, "", nil)
			if err != nil {
				t.Fatalf("LegacyTaskToSessionEvent() error = %v, want nil", err)
			}

			if diff := cmp.Diff(tc.want, got.Content); diff != "" {
				t.Errorf("Content mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: skip summarization is missing for a completed, failed or canceled
// task, is set for a rejected task, or is set for a completed task whose
// content has no parts.
func TestLegacyTaskToSessionEvent_SkipSummarization(t *testing.T) {
	testCases := []struct {
		name  string
		state a2a.TaskState
		conv  adka2a.A2APartConverter
		want  bool
	}{
		{name: "completed", state: a2a.TaskStateCompleted, want: true},
		{name: "failed", state: a2a.TaskStateFailed, want: true},
		{name: "canceled", state: a2a.TaskStateCanceled, want: true},
		{name: "rejected", state: a2a.TaskStateRejected, want: false},
		{name: "completed with the only part dropped", state: a2a.TaskStateCompleted, conv: legacyDropConverter("x"), want: false},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			task := &a2a.Task{
				ID:        "t",
				Artifacts: []*a2a.Artifact{{ID: "a", Parts: a2a.ContentParts{a2a.NewTextPart("x")}}},
				Status:    a2a.TaskStatus{State: tc.state},
			}

			got, err := adka2a.LegacyTaskToSessionEvent(peerTestContext(t), task, "", tc.conv)
			if err != nil {
				t.Fatalf("LegacyTaskToSessionEvent() error = %v, want nil", err)
			}

			if got.Actions.SkipSummarization != tc.want {
				t.Errorf("SkipSummarization = %v, want %v", got.Actions.SkipSummarization, tc.want)
			}
		})
	}
}

// Fails if: a failed task does not get error code A2A_TASK_FAILED and its
// content text as ErrorMessage, or the task's or status message's metadata is
// read.
func TestLegacyTaskToSessionEvent_IgnoresMetadataAndMarksFailed(t *testing.T) {
	statusMsg := legacyMessage(a2a.MessageRoleAgent, "boom")
	statusMsg.Metadata = map[string]any{"adk_error_code": "E2", "adk_actions": map[string]any{"escalate": true}}
	task := &a2a.Task{
		ID:       "t",
		Status:   a2a.TaskStatus{State: a2a.TaskStateFailed, Message: statusMsg},
		Metadata: map[string]any{"adk_escalate": true, "adk_custom_metadata": map[string]any{"x": 1}},
	}

	got, err := adka2a.LegacyTaskToSessionEvent(peerTestContext(t), task, "", nil)
	if err != nil {
		t.Fatalf("LegacyTaskToSessionEvent() error = %v, want nil", err)
	}

	if got.ErrorMessage != "boom" {
		t.Errorf("ErrorMessage = %q, want %q", got.ErrorMessage, "boom")
	}
	if got.ErrorCode != "A2A_TASK_FAILED" {
		t.Errorf("ErrorCode = %q, want %q", got.ErrorCode, "A2A_TASK_FAILED")
	}
	if got.Actions.Escalate {
		t.Error("Actions.Escalate = true, want false")
	}
	if got.CustomMetadata != nil {
		t.Errorf("CustomMetadata = %v, want nil", got.CustomMetadata)
	}
	if diff := cmp.Diff([]*genai.Part{{Text: "boom"}}, eventParts(got)); diff != "" {
		t.Errorf("parts mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: a direct task conversion replaces the prompt of an input-required
// task with a synthetic function call, or sets TurnComplete.
func TestLegacyTaskToSessionEvent_NoRequiredInputCall(t *testing.T) {
	ctx := peerTestContextOn(t, platform.WithUUIDProvider(t.Context(), func() string { return "uuid-1" }))
	task := &a2a.Task{ID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: legacyMessage(a2a.MessageRoleAgent, "need input")}}

	got, err := adka2a.LegacyTaskToSessionEvent(ctx, task, "", nil)
	if err != nil {
		t.Fatalf("LegacyTaskToSessionEvent() error = %v, want nil", err)
	}

	if diff := cmp.Diff([]*genai.Part{{Text: "need input"}}, eventParts(got)); diff != "" {
		t.Errorf("parts mismatch (-want +got):\n%s", diff)
	}
	if got.LongRunningToolIDs != nil {
		t.Errorf("LongRunningToolIDs = %v, want nil", got.LongRunningToolIDs)
	}
	if got.TurnComplete {
		t.Error("TurnComplete = true, want false")
	}
}

// Fails if: a terminal task with nothing to show gets content, an action or
// TurnComplete, or loses the given author or the context's branch.
func TestLegacyTaskToSessionEvent_MinimalEventInTerminalState(t *testing.T) {
	task := &a2a.Task{ID: "t", ContextID: "c", Status: a2a.TaskStatus{State: a2a.TaskStateCompleted}}

	got, err := adka2a.LegacyTaskToSessionEvent(peerTestContext(t), task, "test-author", nil)
	if err != nil {
		t.Fatalf("LegacyTaskToSessionEvent() error = %v, want nil", err)
	}

	if got.Content != nil {
		t.Errorf("Content = %+v, want nil", got.Content)
	}
	if diff := cmp.Diff(noActions(), got.Actions); diff != "" {
		t.Errorf("Actions mismatch (-want +got):\n%s", diff)
	}
	if got.TurnComplete {
		t.Error("TurnComplete = true, want false")
	}
	if got.Author != "test-author" {
		t.Errorf("Author = %q, want %q", got.Author, "test-author")
	}
	if got.Branch != "main" {
		t.Errorf("Branch = %q, want %q", got.Branch, "main")
	}
}

// Fails if: a terminal task's long-running ids are cleared.
func TestLegacyTaskToSessionEvent_TerminalTaskKeepsLongRunningIDs(t *testing.T) {
	task := &a2a.Task{
		ID:        "t",
		Artifacts: []*a2a.Artifact{{ID: "a", Parts: a2a.ContentParts{legacyLongRunningPart()}}},
		Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
	}

	got, err := adka2a.LegacyTaskToSessionEvent(peerTestContext(t), task, "", legacyCallConverter("fc-1"))
	if err != nil {
		t.Fatalf("LegacyTaskToSessionEvent() error = %v, want nil", err)
	}

	if diff := cmp.Diff([]string{"fc-1"}, got.LongRunningToolIDs); diff != "" {
		t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: a nil task does not fail the conversion, or the converter's error
// is not wrapped with %w.
func TestLegacyTaskToSessionEvent_Errors(t *testing.T) {
	t.Run("nil task", func(t *testing.T) {
		got, err := adka2a.LegacyTaskToSessionEvent(peerTestContext(t), nil, "", nil)
		if err == nil {
			t.Fatal("LegacyTaskToSessionEvent() error = nil, want an error")
		}
		if got != nil {
			t.Errorf("LegacyTaskToSessionEvent() event = %+v, want nil", got)
		}
	})
	t.Run("converter error", func(t *testing.T) {
		errBoom := errors.New("boom")
		failing := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) { return nil, errBoom }
		task := &a2a.Task{ID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: legacyMessage(a2a.MessageRoleAgent, "s")}}

		got, err := adka2a.LegacyTaskToSessionEvent(peerTestContext(t), task, "", failing)
		if !errors.Is(err, errBoom) {
			t.Errorf("LegacyTaskToSessionEvent() error = %v, want it to wrap %v", err, errBoom)
		}
		if got != nil {
			t.Errorf("LegacyTaskToSessionEvent() event = %+v, want nil", got)
		}
	})
}

// Fails if: the synthetic function call of an input-required or auth-required
// task or status update is missing, has the wrong name or argument, may not
// replace an artifact part, replaces a part when a long-running id exists, or
// is made for an event without content.
func TestLegacyResponseToSessionEvent_RequiredInputCall(t *testing.T) {
	inputCall := func(prompt string) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{
			ID: "uuid-1", Name: "mock_function_call_for_required_user_input", Args: map[string]any{"input_required": prompt},
		}}
	}
	testCases := []struct {
		name      string
		item      a2a.Event
		conv      adka2a.A2APartConverter
		wantParts []*genai.Part
		wantIDs   []string
	}{
		{
			name:      "input-required task",
			item:      &a2a.Task{ID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: legacyMessage(a2a.MessageRoleAgent, "need input")}},
			wantParts: []*genai.Part{inputCall("need input")},
			wantIDs:   []string{"uuid-1"},
		},
		{
			name: "auth-required task",
			item: &a2a.Task{ID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateAuthRequired, Message: legacyMessage(a2a.MessageRoleAgent, "log in")}},
			wantParts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
				ID: "uuid-1", Name: "mock_function_call_for_required_user_auth", Args: map[string]any{"auth_required": "log in"},
			}}},
			wantIDs: []string{"uuid-1"},
		},
		{
			name: "input-required task with an artifact",
			item: &a2a.Task{
				ID:        "t",
				Artifacts: []*a2a.Artifact{{ID: "a", Parts: a2a.ContentParts{a2a.NewTextPart("art")}}},
				Status:    a2a.TaskStatus{State: a2a.TaskStateInputRequired},
			},
			wantParts: []*genai.Part{inputCall("art")},
			wantIDs:   []string{"uuid-1"},
		},
		{
			name: "input-required task with a long-running call",
			item: &a2a.Task{ID: "t", Status: a2a.TaskStatus{
				State:   a2a.TaskStateInputRequired,
				Message: &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{legacyLongRunningPart()}},
			}},
			conv:      legacyCallConverter("fc-9"),
			wantParts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "fc-9", Name: "wait"}}},
			wantIDs:   []string{"fc-9"},
		},
		{
			name: "input-required status update",
			item: &a2a.TaskStatusUpdateEvent{
				TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: legacyMessage(a2a.MessageRoleAgent, "need")},
			},
			wantParts: []*genai.Part{inputCall("need")},
			wantIDs:   []string{"uuid-1"},
		},
		{
			name:      "input-required task without a message",
			item:      &a2a.Task{ID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateInputRequired}},
			wantParts: nil,
			wantIDs:   nil,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := peerTestContextOn(t, platform.WithUUIDProvider(t.Context(), func() string { return "uuid-1" }))

			got, err := adka2a.LegacyResponseToSessionEvent(ctx, tc.item, tc.conv)
			if err != nil {
				t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
			}

			if diff := cmp.Diff(tc.wantParts, eventParts(got)); diff != "" {
				t.Errorf("parts mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantIDs, got.LongRunningToolIDs); diff != "" {
				t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
			}
			if !got.TurnComplete {
				t.Error("TurnComplete = false, want true")
			}
		})
	}
}

// Fails if: a status update's message is marked thought in a terminal state or
// sets skip summarization, a bare status update in a state that ends or pauses
// the interaction gives no event, a bare update in another state gives one, a
// message without parts counts as a message, or a user message loses its role.
func TestLegacyResponseToSessionEvent_StatusUpdate(t *testing.T) {
	update := func(state a2a.TaskState, msg *a2a.Message) *a2a.TaskStatusUpdateEvent {
		return &a2a.TaskStatusUpdateEvent{TaskID: "t", ContextID: "c", Status: a2a.TaskStatus{State: state, Message: msg}}
	}

	t.Run("completed with message", func(t *testing.T) {
		got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), update(a2a.TaskStateCompleted, legacyMessage(a2a.MessageRoleAgent, "done")), nil)
		if err != nil {
			t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
		}
		if diff := cmp.Diff([]*genai.Part{{Text: "done"}}, eventParts(got)); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if got.Actions.SkipSummarization {
			t.Error("SkipSummarization = true, want false")
		}
		if !got.TurnComplete {
			t.Error("TurnComplete = false, want true")
		}
	})

	for _, state := range []a2a.TaskState{a2a.TaskStateRejected, a2a.TaskStateInputRequired, a2a.TaskStateAuthRequired, a2a.TaskStateFailed} {
		t.Run("bare "+string(state), func(t *testing.T) {
			got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), update(state, nil), nil)
			if err != nil {
				t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
			}
			if got == nil {
				t.Fatal("LegacyResponseToSessionEvent() = nil, want an event")
			}
			if got.Content != nil {
				t.Errorf("Content = %+v, want nil", got.Content)
			}
			if !got.TurnComplete {
				t.Error("TurnComplete = false, want true")
			}
			if got.Author != "remote" {
				t.Errorf("Author = %q, want %q", got.Author, "remote")
			}
		})
	}

	for _, state := range []a2a.TaskState{a2a.TaskStateSubmitted, a2a.TaskStateUnspecified} {
		t.Run("bare "+string(state)+" gives no event", func(t *testing.T) {
			got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), update(state, nil), nil)
			if err != nil {
				t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
			}
			if got != nil {
				t.Errorf("LegacyResponseToSessionEvent() = %+v, want nil", got)
			}
		})
	}

	t.Run("completed with a part-less message", func(t *testing.T) {
		got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), update(a2a.TaskStateCompleted, &a2a.Message{ID: "m"}), nil)
		if err != nil {
			t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
		}
		if got == nil {
			t.Fatal("LegacyResponseToSessionEvent() = nil, want an event")
		}
		if got.Content != nil {
			t.Errorf("Content = %+v, want nil", got.Content)
		}
	})

	t.Run("working with a part-less message gives no event", func(t *testing.T) {
		got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), update(a2a.TaskStateWorking, &a2a.Message{ID: "m"}), nil)
		if err != nil {
			t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
		}
		if got != nil {
			t.Errorf("LegacyResponseToSessionEvent() = %+v, want nil", got)
		}
	})

	t.Run("user message keeps the user role", func(t *testing.T) {
		got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), update(a2a.TaskStateCompleted, legacyMessage(a2a.MessageRoleUser, "echo")), nil)
		if err != nil {
			t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
		}
		want := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "echo"}}}
		if diff := cmp.Diff(want, got.Content); diff != "" {
			t.Errorf("Content mismatch (-want +got):\n%s", diff)
		}
	})
}

// Fails if: an artifact update's Partial is not !LastChunk, for example when it
// also reads Append or the update's adk_partial metadata.
func TestLegacyResponseToSessionEvent_ArtifactUpdatePartial(t *testing.T) {
	testCases := []struct {
		name        string
		append      bool
		lastChunk   bool
		meta        map[string]any
		wantPartial bool
	}{
		{name: "appending chunk", append: true, lastChunk: false, wantPartial: true},
		{name: "appending last chunk", append: true, lastChunk: true, wantPartial: false},
		{name: "last chunk with adk_partial", lastChunk: true, meta: map[string]any{"adk_partial": true}, wantPartial: false},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			item := &a2a.TaskArtifactUpdateEvent{
				TaskID: "t", ContextID: "c",
				Artifact: &a2a.Artifact{ID: "a", Parts: a2a.ContentParts{a2a.NewTextPart("x")}},
				Append:   tc.append, LastChunk: tc.lastChunk, Metadata: tc.meta,
			}

			got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), item, nil)
			if err != nil {
				t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
			}

			if got.Partial != tc.wantPartial {
				t.Errorf("Partial = %v, want %v", got.Partial, tc.wantPartial)
			}
			want := &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "x"}}}
			if diff := cmp.Diff(want, got.Content); diff != "" {
				t.Errorf("Content mismatch (-want +got):\n%s", diff)
			}
			if got.TurnComplete {
				t.Error("TurnComplete = true, want false")
			}
		})
	}
}

// Fails if: the part converter receives the status message or a built message
// instead of the response item.
func TestLegacyResponseToSessionEvent_PartConverterGetsItem(t *testing.T) {
	testCases := []struct {
		name string
		item a2a.Event
	}{
		{
			name: "status update",
			item: &a2a.TaskStatusUpdateEvent{TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateWorking, Message: legacyMessage(a2a.MessageRoleAgent, "p")}},
		},
		{
			name: "artifact update",
			item: &a2a.TaskArtifactUpdateEvent{TaskID: "t", Artifact: &a2a.Artifact{ID: "a", Parts: a2a.ContentParts{a2a.NewTextPart("x")}}, LastChunk: true},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var recorded a2a.Event
			conv := func(_ context.Context, a2aEvent a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
				recorded = a2aEvent
				return adka2a.ToGenAIParts([]*a2a.Part{part})
			}

			if _, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), tc.item, conv); err != nil {
				t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
			}

			if recorded != tc.item {
				t.Errorf("part converter got A2A event %#v, want the item %#v", recorded, tc.item)
			}
		})
	}
}

// Fails if: a nil ctx panics or does not give the "a2a agent" author, an empty
// branch and a fresh invocation id.
func TestLegacyResponseToSessionEvent_NilContext(t *testing.T) {
	got, err := adka2a.LegacyResponseToSessionEvent(nil, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("hi")), nil)
	if err != nil {
		t.Fatalf("LegacyResponseToSessionEvent(nil, ...) error = %v, want nil", err)
	}

	if got.Author != "a2a agent" {
		t.Errorf("Author = %q, want %q", got.Author, "a2a agent")
	}
	if got.Branch != "" {
		t.Errorf("Branch = %q, want empty", got.Branch)
	}
	if got.InvocationID == "" {
		t.Error("InvocationID is empty, want a fresh id")
	}
	if diff := cmp.Diff([]*genai.Part{{Text: "hi"}}, eventParts(got)); diff != "" {
		t.Errorf("parts mismatch (-want +got):\n%s", diff)
	}
	if !got.TurnComplete {
		t.Error("TurnComplete = false, want true")
	}
}

// Fails if: the event of a task, message, status update with or without a
// message, or artifact update is not authored by the context's agent.
func TestLegacyResponseToSessionEvent_AuthorIsContextAgent(t *testing.T) {
	testCases := []struct {
		name string
		item a2a.Event
	}{
		{name: "task", item: &a2a.Task{ID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: legacyMessage(a2a.MessageRoleAgent, "s")}}},
		{name: "message", item: legacyMessage(a2a.MessageRoleAgent, "x")},
		{name: "status update with a message", item: &a2a.TaskStatusUpdateEvent{TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateWorking, Message: legacyMessage(a2a.MessageRoleAgent, "p")}}},
		{name: "bare status update", item: &a2a.TaskStatusUpdateEvent{TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateCompleted}}},
		{name: "artifact update", item: &a2a.TaskArtifactUpdateEvent{TaskID: "t", Artifact: &a2a.Artifact{ID: "a", Parts: a2a.ContentParts{a2a.NewTextPart("x")}}}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), tc.item, nil)
			if err != nil {
				t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
			}

			if got.Author != "remote" {
				t.Errorf("Author = %q, want %q", got.Author, "remote")
			}
		})
	}
}

// Fails if: a nil, typed-nil or unknown item, or an artifact update without an
// artifact, panics or does not return an error.
func TestLegacyResponseToSessionEvent_InvalidItem(t *testing.T) {
	testCases := []struct {
		name string
		item a2a.Event
	}{
		{name: "nil", item: nil},
		{name: "nil task", item: (*a2a.Task)(nil)},
		{name: "nil message", item: (*a2a.Message)(nil)},
		{name: "nil status update", item: (*a2a.TaskStatusUpdateEvent)(nil)},
		{name: "nil artifact update", item: (*a2a.TaskArtifactUpdateEvent)(nil)},
		{name: "artifact update without artifact", item: &a2a.TaskArtifactUpdateEvent{TaskID: "t"}},
		{name: "unknown type", item: struct{ *a2a.Message }{a2a.NewMessage(a2a.MessageRoleAgent)}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), tc.item, nil)
			if err == nil {
				t.Fatal("LegacyResponseToSessionEvent() error = nil, want an error")
			}
			if got != nil {
				t.Errorf("LegacyResponseToSessionEvent() event = %+v, want nil", got)
			}
		})
	}
}

// Fails if: the conversion marks the A2A task's parts as thought or shares
// state between calls; under -race, if concurrent calls on one task race.
func TestLegacyResponseToSessionEvent_ConcurrentCallsShareInput(t *testing.T) {
	task := &a2a.Task{
		ID:        "t",
		Artifacts: []*a2a.Artifact{{ID: "a", Parts: a2a.ContentParts{a2a.NewTextPart("x")}}},
		Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
	}
	const workers = 8
	contexts := make([]agent.InvocationContext, workers)
	for i := range contexts {
		contexts[i] = peerTestContext(t)
	}
	events := make([]*session.Event, workers)
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for i := range workers {
		wg.Go(func() {
			events[i], errs[i] = adka2a.LegacyResponseToSessionEvent(contexts[i], task, nil)
		})
	}
	wg.Wait()

	for i := range workers {
		if errs[i] != nil {
			t.Fatalf("call %d: LegacyResponseToSessionEvent() error = %v, want nil", i, errs[i])
		}
		if diff := cmp.Diff([]*genai.Part{{Text: "x", Thought: true}}, eventParts(events[i])); diff != "" {
			t.Errorf("call %d: parts mismatch (-want +got):\n%s", i, diff)
		}
	}
	if diff := cmp.Diff(a2a.NewTextPart("x"), task.Artifacts[0].Parts[0]); diff != "" {
		t.Errorf("task part changed (-want +got):\n%s", diff)
	}
}

// Fails if: a direct call keeps the thought parts of mixed content, writes
// a2a:task_id only when the id is not empty, writes an empty a2a:context_id,
// or stamps a message's task id.
func TestLegacyResponseToSessionEvent_FiltersThoughtsAndStampsIDs(t *testing.T) {
	testCases := []struct {
		name      string
		item      a2a.Event
		wantParts []*genai.Part
		wantMeta  map[string]any
	}{
		{
			name: "completed task with mixed parts",
			item: &a2a.Task{ID: "t-1", ContextID: "c-1", Status: a2a.TaskStatus{
				State:   a2a.TaskStateCompleted,
				Message: &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{legacyThoughtPart("r"), a2a.NewTextPart("a")}},
			}},
			wantParts: []*genai.Part{{Text: "a"}},
			wantMeta:  map[string]any{"a2a:task_id": "t-1", "a2a:context_id": "c-1"},
		},
		{
			name: "working task with an empty id",
			item: &a2a.Task{ID: "", ContextID: "c", Status: a2a.TaskStatus{
				State: a2a.TaskStateWorking, Message: legacyMessage(a2a.MessageRoleAgent, "p"),
			}},
			wantParts: []*genai.Part{{Text: "p", Thought: true}},
			wantMeta:  map[string]any{"a2a:task_id": "", "a2a:context_id": "c"},
		},
		{
			name: "status update without a context id",
			item: &a2a.TaskStatusUpdateEvent{TaskID: "t-u", ContextID: "", Status: a2a.TaskStatus{
				State: a2a.TaskStateCompleted, Message: legacyMessage(a2a.MessageRoleAgent, "done"),
			}},
			wantParts: []*genai.Part{{Text: "done"}},
			wantMeta:  map[string]any{"a2a:task_id": "t-u"},
		},
		{
			name: "message",
			item: &a2a.Message{
				ID: "m-1", Role: a2a.MessageRoleAgent, TaskID: "t-m", ContextID: "c-m",
				Parts: a2a.ContentParts{a2a.NewTextPart("hi")},
			},
			wantParts: []*genai.Part{{Text: "hi"}},
			wantMeta:  map[string]any{"a2a:context_id": "c-m"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), tc.item, nil)
			if err != nil {
				t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
			}

			if diff := cmp.Diff(tc.wantParts, eventParts(got)); diff != "" {
				t.Errorf("parts mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantMeta, got.CustomMetadata); diff != "" {
				t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: the event of a message without a context id has a nil custom
// metadata map instead of an empty one.
func TestLegacyResponseToSessionEvent_MessageWithoutContextID(t *testing.T) {
	item := &a2a.Message{ID: "m-1", Role: a2a.MessageRoleAgent, TaskID: "t-m", Parts: a2a.ContentParts{a2a.NewTextPart("hi")}}

	got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), item, nil)
	if err != nil {
		t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
	}

	if diff := cmp.Diff(map[string]any{}, got.CustomMetadata); diff != "" {
		t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: an artifact update without parts gives an event.
func TestLegacyResponseToSessionEvent_ArtifactUpdateWithoutParts(t *testing.T) {
	item := &a2a.TaskArtifactUpdateEvent{TaskID: "t", ContextID: "c", Artifact: &a2a.Artifact{ID: "a"}, LastChunk: true}

	got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), item, nil)
	if err != nil {
		t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
	}
	if got != nil {
		t.Errorf("LegacyResponseToSessionEvent() = %+v, want nil", got)
	}
}

// Fails if: a part converter error on a task, message, status update or
// artifact update is not wrapped with %w, or the conversion returns an event
// with it.
func TestLegacyResponseToSessionEvent_ConverterError(t *testing.T) {
	testCases := []struct {
		name string
		item a2a.Event
	}{
		{
			name: "task",
			item: &a2a.Task{ID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: legacyMessage(a2a.MessageRoleAgent, "s")}},
		},
		{
			name: "message",
			item: legacyMessage(a2a.MessageRoleAgent, "x"),
		},
		{
			name: "status update",
			item: &a2a.TaskStatusUpdateEvent{TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateWorking, Message: legacyMessage(a2a.MessageRoleAgent, "p")}},
		},
		{
			name: "artifact update",
			item: &a2a.TaskArtifactUpdateEvent{TaskID: "t", Artifact: &a2a.Artifact{ID: "a", Parts: a2a.ContentParts{a2a.NewTextPart("x")}}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			errBoom := errors.New("boom")
			failing := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) { return nil, errBoom }

			got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), tc.item, failing)
			if !errors.Is(err, errBoom) {
				t.Errorf("LegacyResponseToSessionEvent() error = %v, want it to wrap %v", err, errBoom)
			}
			if got != nil {
				t.Errorf("LegacyResponseToSessionEvent() event = %+v, want nil", got)
			}
		})
	}
}

// Fails if: a failed task misses ErrorCode A2A_TASK_FAILED or the exact
// ErrorMessage (joined text without separator, thought text included, or
// "Remote agent task failed" when no text is present), reads Status.Message
// when artifacts exist, falls back when all artifacts are part-less, or sets
// SkipSummarization on empty content.
func TestLegacyTaskToSessionEvent_FailedMarking(t *testing.T) {
	artifact := func(parts ...*a2a.Part) *a2a.Artifact {
		return &a2a.Artifact{ID: "a", Parts: parts}
	}
	wantDataPart := &genai.Part{
		InlineData: &genai.Blob{Data: []byte(`<a2a_datapart_json>{"k":"v"}</a2a_datapart_json>`), MIMEType: "text/plain"},
	}
	testCases := []struct {
		name         string
		task         *a2a.Task
		conv         adka2a.A2APartConverter
		wantContent  *genai.Content
		wantErrMsg   string
		wantSkipSumm bool
	}{
		{
			name: "multiple artifacts joined without separator beat status message",
			task: &a2a.Task{
				ID:        "t",
				Artifacts: []*a2a.Artifact{artifact(a2a.NewTextPart("partial ")), artifact(a2a.NewTextPart("failed"))},
				Status:    a2a.TaskStatus{State: a2a.TaskStateFailed, Message: legacyMessage(a2a.MessageRoleAgent, "ignored")},
			},
			wantContent:  &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "partial "}, {Text: "failed"}}},
			wantErrMsg:   "partial failed",
			wantSkipSumm: true,
		},
		{
			name: "thought part text included in error message",
			task: &a2a.Task{
				ID:        "t",
				Artifacts: []*a2a.Artifact{artifact(legacyThoughtPart("think:"), a2a.NewTextPart("boom"))},
				Status:    a2a.TaskStatus{State: a2a.TaskStateFailed},
			},
			wantContent:  &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "think:", Thought: true}, {Text: "boom"}}},
			wantErrMsg:   "think:boom",
			wantSkipSumm: true,
		},
		{
			name: "history fallback text becomes error message",
			task: &a2a.Task{
				ID:     "t",
				Status: a2a.TaskStatus{State: a2a.TaskStateFailed},
				History: []*a2a.Message{
					legacyMessage(a2a.MessageRoleAgent, "h1"),
					legacyMessage(a2a.MessageRoleAgent, "h2"),
					legacyMessage(a2a.MessageRoleUser, "u"),
				},
			},
			wantContent:  &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "h2"}}},
			wantErrMsg:   "h2",
			wantSkipSumm: true,
		},
		{
			name:         "bare failed task gets default message",
			task:         &a2a.Task{ID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateFailed}},
			wantContent:  nil,
			wantErrMsg:   "Remote agent task failed",
			wantSkipSumm: false,
		},
		{
			name: "all part-less artifacts beat status message and get default message",
			task: &a2a.Task{
				ID:        "t",
				Artifacts: []*a2a.Artifact{{ID: "e1"}, {ID: "e2"}},
				Status:    a2a.TaskStatus{State: a2a.TaskStateFailed, Message: legacyMessage(a2a.MessageRoleAgent, "Quota exceeded")},
			},
			wantContent:  &genai.Content{Role: "model", Parts: []*genai.Part{}},
			wantErrMsg:   "Remote agent task failed",
			wantSkipSumm: false,
		},
		{
			name: "non-text artifact part keeps skip summarization and gets default message",
			task: &a2a.Task{
				ID:        "t",
				Artifacts: []*a2a.Artifact{artifact(a2a.NewDataPart(map[string]any{"k": "v"}))},
				Status:    a2a.TaskStatus{State: a2a.TaskStateFailed, Message: legacyMessage(a2a.MessageRoleAgent, "ignored")},
			},
			wantContent:  &genai.Content{Role: "model", Parts: []*genai.Part{wantDataPart}},
			wantErrMsg:   "Remote agent task failed",
			wantSkipSumm: true,
		},
		{
			name: "converter drops all parts gives default message without skip summarization",
			task: &a2a.Task{
				ID:        "t",
				Artifacts: []*a2a.Artifact{artifact(a2a.NewTextPart("drop"))},
				Status:    a2a.TaskStatus{State: a2a.TaskStateFailed},
			},
			conv:         legacyDropConverter("drop"),
			wantContent:  &genai.Content{Role: "model", Parts: []*genai.Part{}},
			wantErrMsg:   "Remote agent task failed",
			wantSkipSumm: false,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.LegacyTaskToSessionEvent(peerTestContext(t), tc.task, "", tc.conv)
			if err != nil {
				t.Fatalf("LegacyTaskToSessionEvent() error = %v, want nil", err)
			}
			if diff := cmp.Diff(tc.wantContent, got.Content); diff != "" {
				t.Errorf("Content mismatch (-want +got):\n%s", diff)
			}
			if got.ErrorCode != "A2A_TASK_FAILED" {
				t.Errorf("ErrorCode = %q, want %q", got.ErrorCode, "A2A_TASK_FAILED")
			}
			if got.ErrorMessage != tc.wantErrMsg {
				t.Errorf("ErrorMessage = %q, want %q", got.ErrorMessage, tc.wantErrMsg)
			}
			if got.Actions.SkipSummarization != tc.wantSkipSumm {
				t.Errorf("SkipSummarization = %v, want %v", got.Actions.SkipSummarization, tc.wantSkipSumm)
			}
		})
	}
}

// Fails if: any non-failed task state sets ErrorCode or ErrorMessage.
func TestLegacyTaskToSessionEvent_NonFailedStatesUnmarked(t *testing.T) {
	states := []a2a.TaskState{
		a2a.TaskStateUnspecified,
		a2a.TaskStateSubmitted,
		a2a.TaskStateWorking,
		a2a.TaskStateCompleted,
		a2a.TaskStateCanceled,
		a2a.TaskStateRejected,
		a2a.TaskStateInputRequired,
		a2a.TaskStateAuthRequired,
	}
	for _, state := range states {
		stateName := string(state)
		if stateName == "" {
			stateName = "unspecified"
		}
		t.Run(stateName+" with artifact", func(t *testing.T) {
			task := &a2a.Task{
				ID:        "t",
				Artifacts: []*a2a.Artifact{{ID: "a", Parts: a2a.ContentParts{a2a.NewTextPart("ok")}}},
				Status:    a2a.TaskStatus{State: state},
			}
			got, err := adka2a.LegacyTaskToSessionEvent(peerTestContext(t), task, "", nil)
			if err != nil {
				t.Fatalf("LegacyTaskToSessionEvent() error = %v, want nil", err)
			}
			if got.ErrorCode != "" {
				t.Errorf("ErrorCode = %q, want empty", got.ErrorCode)
			}
			if got.ErrorMessage != "" {
				t.Errorf("ErrorMessage = %q, want empty", got.ErrorMessage)
			}
		})
		t.Run(stateName+" bare", func(t *testing.T) {
			task := &a2a.Task{ID: "t", Status: a2a.TaskStatus{State: state}}
			got, err := adka2a.LegacyTaskToSessionEvent(peerTestContext(t), task, "", nil)
			if err != nil {
				t.Fatalf("LegacyTaskToSessionEvent() error = %v, want nil", err)
			}
			if got.ErrorCode != "" {
				t.Errorf("ErrorCode = %q, want empty", got.ErrorCode)
			}
			if got.ErrorMessage != "" {
				t.Errorf("ErrorMessage = %q, want empty", got.ErrorMessage)
			}
		})
	}
}

// Fails if: a failed status update or task misses ErrorCode A2A_TASK_FAILED or
// its ErrorMessage, runs thought filtering before computing ErrorMessage, reads
// peer adk_error_code metadata, or drops TurnComplete or a2a ids.
func TestLegacyResponseToSessionEvent_FailedStatusUpdateAndTask(t *testing.T) {
	wantDataPart := &genai.Part{
		InlineData: &genai.Blob{Data: []byte(`<a2a_datapart_json>{"k":"v"}</a2a_datapart_json>`), MIMEType: "text/plain"},
	}
	multiPartMsg := legacyMessage(a2a.MessageRoleAgent, "part1:", "part2")
	multiPartMsg.Metadata = map[string]any{"adk_error_code": "SAFETY"}

	testCases := []struct {
		name        string
		item        a2a.Event
		conv        adka2a.A2APartConverter
		wantContent *genai.Content
		wantErrMsg  string
		wantMeta    map[string]any
	}{
		{
			name: "failed status update multi-part message ignores peer error code",
			item: &a2a.TaskStatusUpdateEvent{
				TaskID:    "t",
				ContextID: "c",
				Metadata:  map[string]any{"adk_error_code": "SAFETY"},
				Status:    a2a.TaskStatus{State: a2a.TaskStateFailed, Message: multiPartMsg},
			},
			wantContent: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "part1:"}, {Text: "part2"}}},
			wantErrMsg:  "part1:part2",
			wantMeta:    map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"},
		},
		{
			name: "failed status update mixed thought and text keeps thought in error message",
			item: &a2a.TaskStatusUpdateEvent{
				TaskID:    "t",
				ContextID: "c",
				Status: a2a.TaskStatus{
					State: a2a.TaskStateFailed,
					Message: &a2a.Message{
						ID:    "m",
						Role:  a2a.MessageRoleAgent,
						Parts: a2a.ContentParts{legacyThoughtPart("think:"), a2a.NewTextPart("boom")},
					},
				},
			},
			wantContent: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "boom"}}},
			wantErrMsg:  "think:boom",
			wantMeta:    map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"},
		},
		{
			name: "failed task mixed thought and text keeps thought in error message",
			item: &a2a.Task{
				ID:        "t",
				ContextID: "c",
				Artifacts: []*a2a.Artifact{{ID: "a", Parts: a2a.ContentParts{legacyThoughtPart("think:"), a2a.NewTextPart("boom")}}},
				Status:    a2a.TaskStatus{State: a2a.TaskStateFailed},
			},
			wantContent: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "boom"}}},
			wantErrMsg:  "think:boom",
			wantMeta:    map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"},
		},
		{
			name: "bare failed status update gets default message",
			item: &a2a.TaskStatusUpdateEvent{
				TaskID:    "t",
				ContextID: "c",
				Status:    a2a.TaskStatus{State: a2a.TaskStateFailed},
			},
			wantContent: nil,
			wantErrMsg:  "Remote agent task failed",
			wantMeta:    map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"},
		},
		{
			name: "failed status update with part-less message gets default message",
			item: &a2a.TaskStatusUpdateEvent{
				TaskID:    "t",
				ContextID: "c",
				Status:    a2a.TaskStatus{State: a2a.TaskStateFailed, Message: &a2a.Message{ID: "m"}},
			},
			wantContent: nil,
			wantErrMsg:  "Remote agent task failed",
			wantMeta:    map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"},
		},
		{
			name: "failed status update with non-text part gets default message",
			item: &a2a.TaskStatusUpdateEvent{
				TaskID:    "t",
				ContextID: "c",
				Status: a2a.TaskStatus{
					State:   a2a.TaskStateFailed,
					Message: &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewDataPart(map[string]any{"k": "v"})}},
				},
			},
			wantContent: &genai.Content{Role: "model", Parts: []*genai.Part{wantDataPart}},
			wantErrMsg:  "Remote agent task failed",
			wantMeta:    map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"},
		},
		{
			name: "failed status update with all parts dropped gets default message",
			item: &a2a.TaskStatusUpdateEvent{
				TaskID:    "t",
				ContextID: "c",
				Status:    a2a.TaskStatus{State: a2a.TaskStateFailed, Message: legacyMessage(a2a.MessageRoleAgent, "drop")},
			},
			conv:        legacyDropConverter("drop"),
			wantContent: &genai.Content{Role: "model", Parts: []*genai.Part{}},
			wantErrMsg:  "Remote agent task failed",
			wantMeta:    map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), tc.item, tc.conv)
			if err != nil {
				t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
			}
			if got == nil {
				t.Fatal("LegacyResponseToSessionEvent() = nil, want an event")
			}
			if diff := cmp.Diff(tc.wantContent, got.Content); diff != "" {
				t.Errorf("Content mismatch (-want +got):\n%s", diff)
			}
			if got.ErrorCode != "A2A_TASK_FAILED" {
				t.Errorf("ErrorCode = %q, want %q", got.ErrorCode, "A2A_TASK_FAILED")
			}
			if got.ErrorMessage != tc.wantErrMsg {
				t.Errorf("ErrorMessage = %q, want %q", got.ErrorMessage, tc.wantErrMsg)
			}
			if !got.TurnComplete {
				t.Error("TurnComplete = false, want true")
			}
			if diff := cmp.Diff(tc.wantMeta, got.CustomMetadata); diff != "" {
				t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: a non-failed status update, message or artifact update sets
// ErrorCode or ErrorMessage.
func TestLegacyResponseToSessionEvent_NonFailedItemsUnmarked(t *testing.T) {
	testCases := []struct {
		name string
		item a2a.Event
	}{
		{name: "status completed", item: &a2a.TaskStatusUpdateEvent{TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: legacyMessage(a2a.MessageRoleAgent, "done")}}},
		{name: "status canceled", item: &a2a.TaskStatusUpdateEvent{TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateCanceled, Message: legacyMessage(a2a.MessageRoleAgent, "stop")}}},
		{name: "status rejected", item: &a2a.TaskStatusUpdateEvent{TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateRejected, Message: legacyMessage(a2a.MessageRoleAgent, "no")}}},
		{name: "status input-required", item: &a2a.TaskStatusUpdateEvent{TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: legacyMessage(a2a.MessageRoleAgent, "ask")}}},
		{name: "status auth-required", item: &a2a.TaskStatusUpdateEvent{TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateAuthRequired, Message: legacyMessage(a2a.MessageRoleAgent, "auth")}}},
		{name: "status working", item: &a2a.TaskStatusUpdateEvent{TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateWorking, Message: legacyMessage(a2a.MessageRoleAgent, "work")}}},
		{name: "status submitted", item: &a2a.TaskStatusUpdateEvent{TaskID: "t", Status: a2a.TaskStatus{State: a2a.TaskStateSubmitted, Message: legacyMessage(a2a.MessageRoleAgent, "sub")}}},
		{name: "message", item: legacyMessage(a2a.MessageRoleAgent, "hi")},
		{name: "artifact update", item: &a2a.TaskArtifactUpdateEvent{TaskID: "t", Artifact: &a2a.Artifact{ID: "a", Parts: a2a.ContentParts{a2a.NewTextPart("chunk")}}, LastChunk: true}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), tc.item, nil)
			if err != nil {
				t.Fatalf("LegacyResponseToSessionEvent() error = %v, want nil", err)
			}
			if got == nil {
				t.Fatal("LegacyResponseToSessionEvent() = nil, want an event")
			}
			if got.ErrorCode != "" {
				t.Errorf("ErrorCode = %q, want empty", got.ErrorCode)
			}
			if got.ErrorMessage != "" {
				t.Errorf("ErrorMessage = %q, want empty", got.ErrorMessage)
			}
		})
	}
}

// Fails if: a part converter error on a failed task or failed status update is
// swallowed or returns a marked event instead of (nil, wrapped err).
func TestLegacyConversion_FailedConverterError(t *testing.T) {
	errBoom := errors.New("boom")
	failing := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) { return nil, errBoom }

	t.Run("failed task", func(t *testing.T) {
		task := &a2a.Task{
			ID:        "t",
			Artifacts: []*a2a.Artifact{{ID: "a", Parts: a2a.ContentParts{a2a.NewTextPart("x")}}},
			Status:    a2a.TaskStatus{State: a2a.TaskStateFailed},
		}
		got, err := adka2a.LegacyTaskToSessionEvent(peerTestContext(t), task, "", failing)
		if !errors.Is(err, errBoom) {
			t.Errorf("LegacyTaskToSessionEvent() error = %v, want it to wrap %v", err, errBoom)
		}
		if got != nil {
			t.Errorf("LegacyTaskToSessionEvent() event = %+v, want nil", got)
		}
	})

	t.Run("failed status update", func(t *testing.T) {
		update := &a2a.TaskStatusUpdateEvent{
			TaskID: "t",
			Status: a2a.TaskStatus{State: a2a.TaskStateFailed, Message: legacyMessage(a2a.MessageRoleAgent, "x")},
		}
		got, err := adka2a.LegacyResponseToSessionEvent(peerTestContext(t), update, failing)
		if !errors.Is(err, errBoom) {
			t.Errorf("LegacyResponseToSessionEvent() error = %v, want it to wrap %v", err, errBoom)
		}
		if got != nil {
			t.Errorf("LegacyResponseToSessionEvent() event = %+v, want nil", got)
		}
	})
}

// Fails if: collecting parts across multiple artifacts mutates the caller's
// first artifact's Parts slice or backing array, or concurrent calls on one
// failed multi-artifact task race or disagree.
func TestLegacyTaskToSessionEvent_ConcurrentMultiArtifactFailedTask(t *testing.T) {
	firstParts := make(a2a.ContentParts, 1, 4)
	firstParts[0] = a2a.NewTextPart("a")
	task := &a2a.Task{
		ID: "t",
		Artifacts: []*a2a.Artifact{
			{ID: "a1", Parts: firstParts},
			nil,
			{ID: "empty"},
			{ID: "a2", Parts: a2a.ContentParts{a2a.NewTextPart("b")}},
			{ID: "a3", Parts: a2a.ContentParts{a2a.NewTextPart("c")}},
		},
		Status: a2a.TaskStatus{State: a2a.TaskStateFailed},
	}
	wantContent := &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "a"}, {Text: "b"}, {Text: "c"}}}

	const workers = 8
	contexts := make([]agent.InvocationContext, workers)
	for i := range contexts {
		contexts[i] = peerTestContext(t)
	}
	events := make([]*session.Event, workers)
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for i := range workers {
		wg.Go(func() {
			events[i], errs[i] = adka2a.LegacyTaskToSessionEvent(contexts[i], task, "", nil)
		})
	}
	wg.Wait()

	for i := range workers {
		if errs[i] != nil {
			t.Fatalf("call %d: LegacyTaskToSessionEvent() error = %v, want nil", i, errs[i])
		}
		if diff := cmp.Diff(wantContent, events[i].Content); diff != "" {
			t.Errorf("call %d: Content mismatch (-want +got):\n%s", i, diff)
		}
		if events[i].ErrorCode != "A2A_TASK_FAILED" {
			t.Errorf("call %d: ErrorCode = %q, want %q", i, events[i].ErrorCode, "A2A_TASK_FAILED")
		}
		if events[i].ErrorMessage != "abc" {
			t.Errorf("call %d: ErrorMessage = %q, want %q", i, events[i].ErrorMessage, "abc")
		}
	}
	if len(task.Artifacts[0].Parts) != 1 {
		t.Fatalf("len(task.Artifacts[0].Parts) = %d, want 1", len(task.Artifacts[0].Parts))
	}
	if diff := cmp.Diff(a2a.NewTextPart("a"), task.Artifacts[0].Parts[0]); diff != "" {
		t.Errorf("task.Artifacts[0].Parts[0] changed (-want +got):\n%s", diff)
	}
	backing := task.Artifacts[0].Parts[:cap(task.Artifacts[0].Parts)]
	for idx := 1; idx < len(backing); idx++ {
		if backing[idx] != nil {
			t.Errorf("task.Artifacts[0].Parts backing[%d] = %+v, want nil", idx, backing[idx])
		}
	}
}
