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
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// legacyOutboundEvent returns an event by author "a" whose content, with role
// model, holds one text part per text.
func legacyOutboundEvent(texts ...string) *session.Event {
	parts := make([]*genai.Part, 0, len(texts))
	for _, text := range texts {
		parts = append(parts, genai.NewPartFromText(text))
	}
	return &session.Event{Author: "a", LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: parts}}}
}

// a2aTexts returns the text of each part.
func a2aTexts(parts []*a2a.Part) []string {
	var texts []string
	for _, p := range parts {
		texts = append(texts, p.Text())
	}
	return texts
}

// Fails if: the role argument is ignored, the event's metadata is copied into
// the message, or the parts of a result are not flattened in source order.
func TestLegacyEventToMessage_FlattensConverterResults(t *testing.T) {
	event := legacyOutboundEvent("s1", "s2", "s3")
	event.CustomMetadata = map[string]any{"k": "v"}
	var calls []string
	var gotEvents []*session.Event
	conv := func(_ context.Context, ev *session.Event, part *genai.Part) ([]*a2a.Part, error) {
		calls = append(calls, part.Text)
		gotEvents = append(gotEvents, ev)
		switch part.Text {
		case "s1":
			return []*a2a.Part{a2a.NewTextPart("x1"), a2a.NewTextPart("x2")}, nil
		case "s2":
			return nil, nil
		default:
			return []*a2a.Part{a2a.NewTextPart("y")}, nil
		}
	}

	msg, err := adka2a.LegacyEventToMessage(t.Context(), event, a2a.MessageRoleUser, conv)
	if err != nil {
		t.Fatalf("LegacyEventToMessage() error = %v, want nil", err)
	}

	if msg.Role != a2a.MessageRoleUser {
		t.Errorf("message role = %q, want %q", msg.Role, a2a.MessageRoleUser)
	}
	if diff := cmp.Diff([]string{"x1", "x2", "y"}, a2aTexts(msg.Parts)); diff != "" {
		t.Errorf("part texts mismatch (-want +got):\n%s", diff)
	}
	if msg.Metadata != nil || msg.TaskID != "" || msg.ContextID != "" {
		t.Errorf("message metadata, task id, context id = %v, %q, %q, want nil, empty, empty", msg.Metadata, msg.TaskID, msg.ContextID)
	}
	if msg.ID == "" {
		t.Error("message id is empty, want an id")
	}
	if diff := cmp.Diff([]string{"s1", "s2", "s3"}, calls); diff != "" {
		t.Errorf("converter calls mismatch (-want +got):\n%s", diff)
	}
	for i, ev := range gotEvents {
		if ev != event {
			t.Errorf("converter call %d got event %p, want %p", i, ev, event)
		}
	}
}

// Fails if: function-call data parts are marked whatever their id, parts that
// are not function calls are marked, or no part is marked.
func TestLegacyEventToMessage_MarksLongRunningByID(t *testing.T) {
	dataPart := func(kind, id string) *a2a.Part {
		p := a2a.NewDataPart(map[string]any{"id": id, "name": "f"})
		p.Metadata = map[string]any{"adk_type": kind}
		return p
	}
	conv := func(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) {
		return []*a2a.Part{
			dataPart("function_call", "lr"),
			dataPart("function_call", "other"),
			dataPart("function_response", "lr"),
			a2a.NewTextPart("t"),
		}, nil
	}
	testCases := []struct {
		name        string
		longRunning []string
		want        []any
	}{
		{name: "listed id", longRunning: []string{"lr"}, want: []any{true, nil, nil, nil}},
		{name: "no long-running ids", longRunning: nil, want: []any{nil, nil, nil, nil}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			event := legacyOutboundEvent("call")
			event.LongRunningToolIDs = tc.longRunning

			msg, err := adka2a.LegacyEventToMessage(t.Context(), event, a2a.MessageRoleAgent, conv)
			if err != nil {
				t.Fatalf("LegacyEventToMessage() error = %v, want nil", err)
			}

			var got []any
			for _, part := range msg.Parts {
				got = append(got, part.Meta()["adk_is_long_running"])
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("adk_is_long_running per part mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: an event with no content, or whose parts were all dropped, gives a
// message instead of (nil, nil), or the role is checked before it is known that
// a message will be built.
func TestLegacyEventToMessage_NothingToSend(t *testing.T) {
	dropping := func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
		if part.Text == "a" {
			return nil, nil
		}
		return []*a2a.Part{}, nil
	}
	testCases := []struct {
		name      string
		event     *session.Event
		role      a2a.MessageRole
		wantCalls int
	}{
		{name: "no content", event: &session.Event{Author: "a"}, role: a2a.MessageRoleAgent, wantCalls: 0},
		{name: "no parts", event: legacyOutboundEvent(), role: a2a.MessageRoleAgent, wantCalls: 0},
		{name: "every part dropped", event: legacyOutboundEvent("a", "b"), role: a2a.MessageRoleAgent, wantCalls: 2},
		{name: "bad role and no content", event: &session.Event{Author: "a"}, role: a2a.MessageRole("model"), wantCalls: 0},
		{name: "bad role and every part dropped", event: legacyOutboundEvent("a", "b"), role: a2a.MessageRole("model"), wantCalls: 2},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			conv := func(ctx context.Context, ev *session.Event, part *genai.Part) ([]*a2a.Part, error) {
				calls++
				return dropping(ctx, ev, part)
			}

			msg, err := adka2a.LegacyEventToMessage(t.Context(), tc.event, tc.role, conv)

			if msg != nil || err != nil {
				t.Errorf("LegacyEventToMessage() = (%+v, %v), want (nil, nil)", msg, err)
			}
			if calls != tc.wantCalls {
				t.Errorf("converter calls = %d, want %d", calls, tc.wantCalls)
			}
		})
	}
}

// Fails if: a nil event, a nil event part or a role other than user and agent
// gives a message, or the converter is called with a nil part.
func TestLegacyEventToMessage_InvalidInput(t *testing.T) {
	nilPartEvent := legacyOutboundEvent("a")
	nilPartEvent.Content.Parts = append(nilPartEvent.Content.Parts, nil)
	testCases := []struct {
		name      string
		event     *session.Event
		role      a2a.MessageRole
		wantErr   string
		wantCalls int
	}{
		{name: "nil event", event: nil, role: a2a.MessageRoleAgent, wantErr: "event not provided", wantCalls: 0},
		{name: "role model", event: legacyOutboundEvent("a"), role: a2a.MessageRole("model"), wantErr: `unsupported message role "model"`, wantCalls: 1},
		{name: "unspecified role", event: legacyOutboundEvent("a"), role: a2a.MessageRoleUnspecified, wantErr: `unsupported message role ""`, wantCalls: 1},
		{name: "nil part", event: nilPartEvent, role: a2a.MessageRoleAgent, wantErr: "part 1 is nil", wantCalls: 0},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			conv := func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
				calls++
				return []*a2a.Part{a2a.NewTextPart(part.Text)}, nil
			}

			msg, err := adka2a.LegacyEventToMessage(t.Context(), tc.event, tc.role, conv)

			if msg != nil {
				t.Errorf("LegacyEventToMessage() message = %+v, want nil", msg)
			}
			if err == nil || err.Error() != tc.wantErr {
				t.Errorf("LegacyEventToMessage() error = %v, want %q", err, tc.wantErr)
			}
			if calls != tc.wantCalls {
				t.Errorf("converter calls = %d, want %d", calls, tc.wantCalls)
			}
		})
	}
}

// Fails if: the parts a converter returns along with an error are used, the
// error is not wrapped, or the event is modified.
func TestLegacyEventToMessage_ConverterErrorLeavesEventUnchanged(t *testing.T) {
	boom := errors.New("boom")
	conv := func(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) {
		return []*a2a.Part{a2a.NewTextPart("x")}, boom
	}
	event := legacyOutboundEvent("s")

	msg, err := adka2a.LegacyEventToMessage(t.Context(), event, a2a.MessageRoleAgent, conv)

	if msg != nil {
		t.Errorf("LegacyEventToMessage() message = %+v, want nil", msg)
	}
	if err == nil || err.Error() != "part conversion failed: boom" || !errors.Is(err, boom) {
		t.Errorf("LegacyEventToMessage() error = %v, want %q wrapping the cause", err, "part conversion failed: boom")
	}
	if diff := cmp.Diff(legacyOutboundEvent("s"), event); diff != "" {
		t.Errorf("event modified (-want +got):\n%s", diff)
	}
}

// Fails if: the default conversion turns a part that carries nothing into a
// failure instead of dropping it, or does not mark a long-running call.
func TestLegacyEventToMessage_DefaultConverterDropsAndMarks(t *testing.T) {
	event := &session.Event{
		Author:             "a",
		LongRunningToolIDs: []string{"lr"},
		LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
			genai.NewPartFromText("hi"),
			{InlineData: &genai.Blob{MIMEType: "image/png"}},
			{FunctionCall: &genai.FunctionCall{ID: "lr", Name: "f"}},
		}}},
	}

	msg, err := adka2a.LegacyEventToMessage(t.Context(), event, a2a.MessageRoleAgent, nil)
	if err != nil {
		t.Fatalf("LegacyEventToMessage() error = %v, want nil", err)
	}

	if len(msg.Parts) != 2 {
		t.Fatalf("len(parts) = %d, want 2", len(msg.Parts))
	}
	if got := msg.Parts[0].Text(); got != "hi" {
		t.Errorf("part 0 text = %q, want %q", got, "hi")
	}
	gotMeta := []any{msg.Parts[1].Meta()["adk_type"], msg.Parts[1].Meta()["adk_is_long_running"]}
	if diff := cmp.Diff([]any{"function_call", true}, gotMeta); diff != "" {
		t.Errorf("part 1 adk_type, adk_is_long_running mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: the converter does not receive the caller's context.
func TestLegacyEventToMessage_PassesContextToConverter(t *testing.T) {
	type ctxKey struct{}
	ctx, cancel := context.WithCancel(context.WithValue(t.Context(), ctxKey{}, "v"))
	cancel()
	conv := func(ctx context.Context, _ *session.Event, _ *genai.Part) ([]*a2a.Part, error) {
		if ctx.Value(ctxKey{}) != "v" {
			return nil, errors.New("wrong ctx")
		}
		return nil, ctx.Err()
	}

	_, err := adka2a.LegacyEventToMessage(ctx, legacyOutboundEvent("s"), a2a.MessageRoleAgent, conv)

	if !errors.Is(err, context.Canceled) {
		t.Errorf("LegacyEventToMessage() error = %v, want it to wrap %v", err, context.Canceled)
	}
}
