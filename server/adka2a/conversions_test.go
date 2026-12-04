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

	"github.com/a2aproject/a2a-go/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/server/adka2a"
)

func TestLegacyToGenAIPart_UnconvertibleDropped(t *testing.T) {
	testCases := []struct {
		name string
		part a2a.Part
	}{
		{name: "empty file uri", part: a2a.FilePart{File: a2a.FileURI{URI: ""}}},
		{name: "nil data map", part: a2a.DataPart{}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.ToGenAIPart(tc.part)
			if err != nil {
				t.Fatalf("ToGenAIPart() error = %v, want nil", err)
			}
			if got != nil {
				t.Errorf("ToGenAIPart() = %v, want nil", got)
			}
		})
	}
}

func TestLegacyToA2APart_NilDataBlob(t *testing.T) {
	testCases := []struct {
		name    string
		part    *genai.Part
		wantErr bool
	}{
		{
			name: "nil data blob is dropped",
			part: &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png"}},
		},
		{
			name:    "nil part is an error",
			part:    nil,
			wantErr: true,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.ToA2APart(tc.part, nil)
			if (err != nil) != tc.wantErr {
				t.Errorf("ToA2APart() error = %v, want error: %t", err, tc.wantErr)
			}
			if got != nil {
				t.Errorf("ToA2APart() = %#v, want nil", got)
			}
		})
	}
}

func TestLegacyToGenAIPartsWithConfigForwardsBackend(t *testing.T) {
	testCases := []struct {
		name    string
		backend genai.Backend
		want    []*genai.Part
	}{
		{
			name:    "vertex ai",
			backend: genai.BackendVertexAI,
			want:    []*genai.Part{{Text: "t"}},
		},
		{
			name:    "gemini api",
			backend: genai.BackendGeminiAPI,
			want:    []*genai.Part{{Text: "t", PartMetadata: map[string]any{"k": "v"}}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			parts := []a2a.Part{a2a.TextPart{Text: "t", Metadata: map[string]any{"k": "v"}}}
			got, err := adka2a.ToGenAIPartsWithConfig(parts, adka2a.ToGenAIConfig{Backend: tc.backend})
			if err != nil {
				t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
			}
		})
	}
}

func TestLegacyToGenAIPartsDropsPartMetadata(t *testing.T) {
	got, err := adka2a.ToGenAIParts([]a2a.Part{a2a.TextPart{Text: "t", Metadata: map[string]any{"k": "v"}}})
	if err != nil {
		t.Fatalf("ToGenAIParts() error = %v, want nil", err)
	}
	if diff := cmp.Diff([]*genai.Part{{Text: "t"}}, got); diff != "" {
		t.Errorf("ToGenAIParts() wrong result (-want +got):\n%s", diff)
	}
}

func TestToSessionEventWithParts_LegacyConversion(t *testing.T) {
	agnt, err := agent.New(agent.Config{Name: "legacy-worker"})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:  agnt,
		Branch: "b1",
	})

	customConverter := func(_ context.Context, ev a2a.Event, part a2a.Part) ([]*genai.Part, error) {
		if ev == nil {
			return nil, errors.New("expected non-nil a2a.Event in partConverter")
		}
		tp, ok := part.(a2a.TextPart)
		if !ok {
			return adka2a.ToGenAIParts([]a2a.Part{part})
		}
		if tp.Text == "drop-me" {
			return nil, nil
		}
		if tp.Text == "boom" {
			return nil, errors.New("converter boom")
		}
		return []*genai.Part{{Text: "custom:" + tp.Text}}, nil
	}

	t.Run("task_with_custom_part_converter", func(t *testing.T) {
		task := &a2a.Task{
			ID:        "task-1",
			ContextID: "ctx-1",
			Status: a2a.TaskStatus{
				State:   a2a.TaskStateCompleted,
				Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.TextPart{Text: "drop-me"}, a2a.TextPart{Text: "hello"}),
			},
		}
		got, err := adka2a.ToSessionEventWithParts(invCtx, task, customConverter)
		if err != nil {
			t.Fatalf("ToSessionEventWithParts(Task) error = %v", err)
		}
		if got == nil {
			t.Fatal("ToSessionEventWithParts(Task) = nil, want non-nil event")
		}
		if got.Author != "legacy-worker" {
			t.Errorf("got.Author = %q, want %q", got.Author, "legacy-worker")
		}
		if got.Branch != "b1" {
			t.Errorf("got.Branch = %q, want %q", got.Branch, "b1")
		}
		if got.Content == nil || len(got.Content.Parts) != 1 || got.Content.Parts[0].Text != "custom:hello" {
			t.Errorf("got.Content = %+v, want [custom:hello]", got.Content)
		}
		if got.CustomMetadata[adka2a.ToADKMetaKey("task_id")] != "task-1" {
			t.Errorf("task_id = %v, want task-1", got.CustomMetadata[adka2a.ToADKMetaKey("task_id")])
		}
		if got.CustomMetadata[adka2a.ToADKMetaKey("context_id")] != "ctx-1" {
			t.Errorf("context_id = %v, want ctx-1", got.CustomMetadata[adka2a.ToADKMetaKey("context_id")])
		}
	})

	t.Run("status_update_and_artifact_update_and_message", func(t *testing.T) {
		su := &a2a.TaskStatusUpdateEvent{
			TaskID:    "task-2",
			ContextID: "ctx-2",
			Status: a2a.TaskStatus{
				State:   a2a.TaskStateWorking,
				Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.TextPart{Text: "status"}),
			},
		}
		gotSU, err := adka2a.ToSessionEventWithParts(nil, su, customConverter)
		if err != nil {
			t.Fatalf("ToSessionEventWithParts(StatusUpdate) error = %v", err)
		}
		if gotSU == nil || gotSU.Author != "a2a agent" || gotSU.Content == nil || len(gotSU.Content.Parts) != 1 || gotSU.Content.Parts[0].Text != "custom:status" {
			t.Errorf("StatusUpdate event = %+v, want author=\"a2a agent\" and text=\"custom:status\"", gotSU)
		}

		au := &a2a.TaskArtifactUpdateEvent{
			TaskID:    "task-2",
			ContextID: "ctx-2",
			Artifact: &a2a.Artifact{
				ID:    "art-1",
				Parts: a2a.ContentParts{a2a.TextPart{Text: "artifact"}},
			},
			LastChunk: true,
		}
		gotAU, err := adka2a.ToSessionEventWithParts(invCtx, au, nil)
		if err != nil {
			t.Fatalf("ToSessionEventWithParts(ArtifactUpdate, nil converter) error = %v", err)
		}
		if gotAU == nil || gotAU.Content == nil || len(gotAU.Content.Parts) != 1 || gotAU.Content.Parts[0].Text != "artifact" {
			t.Errorf("ArtifactUpdate event = %+v, want text=\"artifact\"", gotAU)
		}

		droppedAU := &a2a.TaskArtifactUpdateEvent{
			TaskID:    "task-2",
			ContextID: "ctx-2",
			Artifact: &a2a.Artifact{
				ID:    "art-drop",
				Parts: a2a.ContentParts{a2a.TextPart{Text: "drop-me"}},
			},
			LastChunk: true,
		}
		gotDropped, err := adka2a.ToSessionEventWithParts(invCtx, droppedAU, customConverter)
		if err != nil {
			t.Fatalf("ToSessionEventWithParts(dropped ArtifactUpdate) error = %v", err)
		}
		if gotDropped != nil {
			t.Errorf("ToSessionEventWithParts(dropped ArtifactUpdate) = %+v, want nil", gotDropped)
		}

		msg := a2a.NewMessage(a2a.MessageRoleAgent, a2a.TextPart{Text: "msg-text"})
		msg.ContextID = "ctx-msg"
		gotMsg, err := adka2a.ToSessionEventWithParts(invCtx, msg, customConverter)
		if err != nil {
			t.Fatalf("ToSessionEventWithParts(Message) error = %v", err)
		}
		if gotMsg == nil || gotMsg.Content == nil || len(gotMsg.Content.Parts) != 1 || gotMsg.Content.Parts[0].Text != "custom:msg-text" {
			t.Errorf("Message event = %+v, want text=\"custom:msg-text\"", gotMsg)
		}
	})

	t.Run("error_cases_and_nil_guards", func(t *testing.T) {
		errCases := []struct {
			name  string
			event a2a.Event
			conv  adka2a.A2APartConverter
		}{
			{name: "untyped_nil", event: nil},
			{name: "typed_nil_task", event: (*a2a.Task)(nil)},
			{name: "typed_nil_message", event: (*a2a.Message)(nil)},
			{name: "typed_nil_status_update", event: (*a2a.TaskStatusUpdateEvent)(nil)},
			{name: "typed_nil_artifact_update", event: (*a2a.TaskArtifactUpdateEvent)(nil)},
			{name: "artifact_update_nil_artifact", event: &a2a.TaskArtifactUpdateEvent{TaskID: "t-1"}},
			{
				name:  "part_converter_error",
				event: a2a.NewMessage(a2a.MessageRoleAgent, a2a.TextPart{Text: "boom"}),
				conv:  customConverter,
			},
		}
		for _, tc := range errCases {
			t.Run(tc.name, func(t *testing.T) {
				got, err := adka2a.ToSessionEventWithParts(invCtx, tc.event, tc.conv)
				if err == nil {
					t.Errorf("ToSessionEventWithParts(%s) = (%+v, nil), want non-nil error", tc.name, got)
				}
				if got != nil {
					t.Errorf("ToSessionEventWithParts(%s) event = %+v, want nil", tc.name, got)
				}
			})
		}
	})
}

func TestToSessionEventWithParts_LegacySeveralParts(t *testing.T) {
	msg := a2a.NewMessage(a2a.MessageRoleAgent, a2a.TextPart{Text: "p"})
	conv := func(context.Context, a2a.Event, a2a.Part) ([]*genai.Part, error) {
		return []*genai.Part{{Text: "a"}, {Text: "b"}}, nil
	}

	got, err := adka2a.ToSessionEventWithParts(nil, msg, conv)
	if err != nil {
		t.Fatalf("ToSessionEventWithParts() error = %v", err)
	}

	if got == nil || got.Content == nil {
		t.Fatalf("ToSessionEventWithParts() = %+v, want an event with content", got)
	}
	var texts []string
	for _, p := range got.Content.Parts {
		texts = append(texts, p.Text)
	}
	if diff := cmp.Diff([]string{"a", "b"}, texts); diff != "" {
		t.Errorf("event part texts mismatch (-want +got):\n%s", diff)
	}
}
