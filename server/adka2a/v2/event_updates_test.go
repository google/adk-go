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
	"encoding/json"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

var testTask = a2a.TaskInfo{TaskID: "task-1", ContextID: "ctx-1"}

func textEvent(author string, partial bool, texts ...string) *session.Event {
	parts := make([]*genai.Part, 0, len(texts))
	for _, text := range texts {
		parts = append(parts, genai.NewPartFromText(text))
	}
	return &session.Event{
		Author:      author,
		LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: parts}, Partial: partial},
	}
}

// convertOne calls EventToA2AEvents and fails the test unless it returns exactly one event without an error.
func convertOne(t *testing.T, ctx context.Context, ev *session.Event, open map[string]a2a.ArtifactID, task a2a.TaskInfo, conv adka2a.GenAIPartConverter) a2a.Event {
	t.Helper()
	got, err := adka2a.EventToA2AEvents(ctx, ev, open, task, conv)
	if err != nil {
		t.Fatalf("EventToA2AEvents() error = %v, want nil", err)
	}
	if len(got) != 1 {
		t.Fatalf("EventToA2AEvents() returned %d events, want 1: %v", len(got), got)
	}
	return got[0]
}

func convertArtifact(t *testing.T, ctx context.Context, ev *session.Event, open map[string]a2a.ArtifactID, task a2a.TaskInfo, conv adka2a.GenAIPartConverter) *a2a.TaskArtifactUpdateEvent {
	t.Helper()
	got := convertOne(t, ctx, ev, open, task, conv)
	update, ok := got.(*a2a.TaskArtifactUpdateEvent)
	if !ok {
		t.Fatalf("EventToA2AEvents() returned %T, want *a2a.TaskArtifactUpdateEvent", got)
	}
	return update
}

func convertStatus(t *testing.T, ctx context.Context, ev *session.Event, open map[string]a2a.ArtifactID, task a2a.TaskInfo, conv adka2a.GenAIPartConverter) *a2a.TaskStatusUpdateEvent {
	t.Helper()
	got := convertOne(t, ctx, ev, open, task, conv)
	update, ok := got.(*a2a.TaskStatusUpdateEvent)
	if !ok {
		t.Fatalf("EventToA2AEvents() returned %T, want *a2a.TaskStatusUpdateEvent", got)
	}
	if update.Status.Message == nil {
		t.Fatal("EventToA2AEvents() status update has no message")
	}
	return update
}

// artifactFlags is the part of an artifact update the stream rules decide.
type artifactFlags struct {
	TaskID    a2a.TaskID
	ContextID string
	ID        a2a.ArtifactID
	Append    bool
	LastChunk bool
	Parts     a2a.ContentParts
	Metadata  map[string]any
}

func flagsOf(u *a2a.TaskArtifactUpdateEvent) artifactFlags {
	return artifactFlags{
		TaskID:    u.TaskID,
		ContextID: u.ContextID,
		ID:        u.Artifact.ID,
		Append:    u.Append,
		LastChunk: u.LastChunk,
		Parts:     u.Artifact.Parts,
		Metadata:  u.Metadata,
	}
}

// Fails if LastChunk is not !event.Partial, Append is true on the first partial chunk or on the final chunk,
// a non-partial chunk does not delete the author's entry, authors overwrite one another's entries, or the
// task ids are not copied to the update.
func TestEventToA2AEvents_ArtifactStreamLifecycle(t *testing.T) {
	ctx := t.Context()
	open := map[string]a2a.ArtifactID{}

	a1 := convertArtifact(t, ctx, textEvent("agent-a", true, "c1"), open, testTask, nil)
	idA1 := a1.Artifact.ID
	if idA1 == "" {
		t.Fatal("step 1: artifact id is empty")
	}
	want := artifactFlags{TaskID: "task-1", ContextID: "ctx-1", ID: idA1, Append: false, LastChunk: false, Parts: a2a.ContentParts{a2a.NewTextPart("c1")}}
	if diff := cmp.Diff(want, flagsOf(a1)); diff != "" {
		t.Errorf("step 1 (agent-a partial): update mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]a2a.ArtifactID{"agent-a": idA1}, open); diff != "" {
		t.Errorf("step 1: open artifacts mismatch (-want +got):\n%s", diff)
	}

	b1 := convertArtifact(t, ctx, textEvent("agent-b", true, "b1"), open, testTask, nil)
	idB1 := b1.Artifact.ID
	if idB1 == "" || idB1 == idA1 {
		t.Fatalf("step 2: artifact id = %q, want a new id different from %q", idB1, idA1)
	}
	want = artifactFlags{TaskID: "task-1", ContextID: "ctx-1", ID: idB1, Append: false, LastChunk: false, Parts: a2a.ContentParts{a2a.NewTextPart("b1")}}
	if diff := cmp.Diff(want, flagsOf(b1)); diff != "" {
		t.Errorf("step 2 (agent-b partial): update mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]a2a.ArtifactID{"agent-a": idA1, "agent-b": idB1}, open); diff != "" {
		t.Errorf("step 2: open artifacts mismatch (-want +got):\n%s", diff)
	}

	a2 := convertArtifact(t, ctx, textEvent("agent-a", true, "c2"), open, testTask, nil)
	want = artifactFlags{TaskID: "task-1", ContextID: "ctx-1", ID: idA1, Append: true, LastChunk: false, Parts: a2a.ContentParts{a2a.NewTextPart("c2")}}
	if diff := cmp.Diff(want, flagsOf(a2)); diff != "" {
		t.Errorf("step 3 (agent-a partial again): update mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]a2a.ArtifactID{"agent-a": idA1, "agent-b": idB1}, open); diff != "" {
		t.Errorf("step 3: open artifacts mismatch (-want +got):\n%s", diff)
	}

	a3 := convertArtifact(t, ctx, textEvent("agent-a", false, "c1c2"), open, testTask, nil)
	want = artifactFlags{TaskID: "task-1", ContextID: "ctx-1", ID: idA1, Append: false, LastChunk: true, Parts: a2a.ContentParts{a2a.NewTextPart("c1c2")}}
	if diff := cmp.Diff(want, flagsOf(a3)); diff != "" {
		t.Errorf("step 4 (agent-a final): update mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]a2a.ArtifactID{"agent-b": idB1}, open); diff != "" {
		t.Errorf("step 4: open artifacts mismatch (-want +got):\n%s", diff)
	}

	solo := convertArtifact(t, ctx, textEvent("agent-a", false, "solo"), open, a2a.TaskInfo{}, nil)
	idA2 := solo.Artifact.ID
	if idA2 == "" || idA2 == idA1 {
		t.Fatalf("step 5: artifact id = %q, want a new id different from %q", idA2, idA1)
	}
	want = artifactFlags{TaskID: "", ContextID: "", ID: idA2, Append: false, LastChunk: true, Parts: a2a.ContentParts{a2a.NewTextPart("solo")}}
	if diff := cmp.Diff(want, flagsOf(solo)); diff != "" {
		t.Errorf("step 5 (agent-a single final, zero task): update mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]a2a.ArtifactID{"agent-b": idB1}, open); diff != "" {
		t.Errorf("step 5: open artifacts mismatch (-want +got):\n%s", diff)
	}
}

type ctxKey struct{}

// Fails if the default conversion does not pass event.LongRunningToolIDs to ToA2AParts, the part converter
// is ignored, ctx is not passed to it, or a part it drops with nil is kept.
func TestEventToA2AEvents_PartConverterAndDefaultLongRunning(t *testing.T) {
	t.Run("default converter marks long-running function call", func(t *testing.T) {
		ev := &session.Event{
			Author:             "agent-a",
			LongRunningToolIDs: []string{"call-lr"},
			LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{ID: "call-lr", Name: "wait", Args: map[string]any{"x": "1"}}},
				{FunctionCall: &genai.FunctionCall{ID: "call-sync", Name: "now", Args: map[string]any{}}},
			}}},
		}

		update := convertArtifact(t, t.Context(), ev, map[string]a2a.ArtifactID{}, testTask, nil)

		parts := update.Artifact.Parts
		if len(parts) != 2 {
			t.Fatalf("artifact has %d parts, want 2", len(parts))
		}
		type marks struct {
			Type        any
			LongRunning any
		}
		got := []marks{
			{parts[0].Metadata["adk_type"], parts[0].Metadata["adk_is_long_running"]},
			{parts[1].Metadata["adk_type"], parts[1].Metadata["adk_is_long_running"]},
		}
		want := []marks{{"function_call", true}, {"function_call", false}}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("part metadata mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("custom converter transforms and filters parts with ctx", func(t *testing.T) {
		ctx := context.WithValue(t.Context(), ctxKey{}, "v1")
		conv := func(ctx context.Context, _ *session.Event, p *genai.Part) ([]*a2a.Part, error) {
			if ctx.Value(ctxKey{}) != "v1" {
				return nil, errors.New("ctx not passed to the part converter")
			}
			if p.Text == "drop" {
				return nil, nil
			}
			return []*a2a.Part{a2a.NewTextPart("custom:" + p.Text)}, nil
		}

		update := convertArtifact(t, ctx, textEvent("agent-a", false, "keep-1", "drop", "keep-2"), map[string]a2a.ArtifactID{}, testTask, conv)

		want := a2a.ContentParts{a2a.NewTextPart("custom:keep-1"), a2a.NewTextPart("custom:keep-2")}
		if diff := cmp.Diff(want, update.Artifact.Parts); diff != "" {
			t.Errorf("artifact parts mismatch (-want +got):\n%s", diff)
		}
	})
}

func dropAll(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) { return nil, nil }

// Fails if: the artifact keeps only the first part of a converter's result, or
// an empty non-nil result is not a drop.
func TestEventToA2AEvents_ConverterResultsFlattenInSourceOrder(t *testing.T) {
	conv := func(_ context.Context, _ *session.Event, p *genai.Part) ([]*a2a.Part, error) {
		switch p.Text {
		case "t1":
			return []*a2a.Part{a2a.NewTextPart("a"), a2a.NewTextPart("b")}, nil
		case "t2":
			return []*a2a.Part{}, nil
		default:
			return []*a2a.Part{a2a.NewTextPart("c")}, nil
		}
	}

	update := convertArtifact(t, t.Context(), textEvent("agent-a", false, "t1", "t2", "t3"), map[string]a2a.ArtifactID{}, testTask, conv)

	want := a2a.ContentParts{a2a.NewTextPart("a"), a2a.NewTextPart("b"), a2a.NewTextPart("c")}
	if diff := cmp.Diff(want, update.Artifact.Parts); diff != "" {
		t.Errorf("artifact parts mismatch (-want +got):\n%s", diff)
	}
}

// Fails if the action-only update is not decided by the whole EventActions value being non-zero (for
// example when it ignores StateDelta or RequestedAuthConfigs), adk_actions carries an empty map or an
// action outside its four fields, the message Parts is nil (JSON null), the metadata goes on the update,
// or the update is decided by event.Content instead of by the converted parts.
func TestEventToA2AEvents_NoPartsAndActionPresence(t *testing.T) {
	t.Run("zero actions give no update", func(t *testing.T) {
		tests := []struct {
			name string
			ev   *session.Event
		}{
			{"no content", &session.Event{Author: "agent-a"}},
			{"error code only", &session.Event{Author: "agent-a", LLMResponse: model.LLMResponse{ErrorCode: "ERR001", ErrorMessage: "boom"}}},
			{"empty parts", &session.Event{Author: "agent-a", LLMResponse: model.LLMResponse{Content: &genai.Content{Parts: []*genai.Part{}}}}},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				open := map[string]a2a.ArtifactID{}

				got, err := adka2a.EventToA2AEvents(t.Context(), tc.ev, open, testTask, nil)

				if err != nil || got != nil {
					t.Errorf("EventToA2AEvents() = %v, %v; want nil, nil", got, err)
				}
				if len(open) != 0 {
					t.Errorf("open artifacts = %v, want empty", open)
				}
			})
		}
	})

	t.Run("event from NewEvent gives a working update without adk_actions", func(t *testing.T) {
		ev := session.NewEvent(t.Context(), "inv-1")
		ev.Author = "agent-a"

		update := convertStatus(t, t.Context(), ev, map[string]a2a.ArtifactID{}, testTask, nil)

		msg := update.Status.Message
		type statusView struct {
			State          a2a.TaskState
			Role           a2a.MessageRole
			MsgTaskID      a2a.TaskID
			MsgContextID   string
			PartsNil       bool
			PartsLen       int
			UpdateMetadata map[string]any
			MsgMetadata    map[string]any
		}
		got := statusView{update.Status.State, msg.Role, msg.TaskID, msg.ContextID, msg.Parts == nil, len(msg.Parts), update.Metadata, msg.Metadata}
		want := statusView{
			State:        a2a.TaskStateWorking,
			Role:         a2a.MessageRoleAgent,
			MsgTaskID:    "task-1",
			MsgContextID: "ctx-1",
			PartsNil:     false,
			PartsLen:     0,
			MsgMetadata:  map[string]any{"adk_invocation_id": "inv-1", "adk_author": "agent-a", "adk_event_id": ev.ID},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("status update mismatch (-want +got):\n%s", diff)
		}
		js, err := json.Marshal(msg)
		if err != nil {
			t.Fatalf("json.Marshal(message) error = %v", err)
		}
		if !strings.Contains(string(js), `"parts":[]`) {
			t.Errorf("message JSON = %s, want it to contain \"parts\":[]", js)
		}
	})

	t.Run("all parts dropped with actions gives a working update", func(t *testing.T) {
		ev := textEvent("agent-a", false, "x", "y")
		ev.Actions = session.EventActions{SkipSummarization: true}
		open := map[string]a2a.ArtifactID{"agent-a": "open-1"}

		update := convertStatus(t, t.Context(), ev, open, testTask, dropAll)

		if diff := cmp.Diff(map[string]any{"skipSummarization": true}, update.Status.Message.Metadata["adk_actions"]); diff != "" {
			t.Errorf("adk_actions mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(map[string]a2a.ArtifactID{"agent-a": "open-1"}, open); diff != "" {
			t.Errorf("open artifacts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("all parts dropped with zero actions gives no update", func(t *testing.T) {
		open := map[string]a2a.ArtifactID{"agent-a": "open-1"}

		got, err := adka2a.EventToA2AEvents(t.Context(), textEvent("agent-a", false, "x"), open, testTask, dropAll)

		if err != nil || got != nil {
			t.Errorf("EventToA2AEvents() = %v, %v; want nil, nil", got, err)
		}
		if diff := cmp.Diff(map[string]a2a.ArtifactID{"agent-a": "open-1"}, open); diff != "" {
			t.Errorf("open artifacts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("one action decides presence and adk_actions", func(t *testing.T) {
		tests := []struct {
			name    string
			actions session.EventActions
			want    any // the adk_actions value; nil when the key must be absent
		}{
			{
				name: "requested auth config only",
				actions: session.EventActions{RequestedAuthConfigs: map[string]toolauth.Config{
					"call-1": {AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2}},
				}},
			},
			{name: "state delta only", actions: session.EventActions{StateDelta: map[string]any{"k": "v"}}},
			{name: "escalate only", actions: session.EventActions{Escalate: true}, want: map[string]any{"escalate": true}},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				ev := &session.Event{Author: "agent-a", Actions: tc.actions}

				update := convertStatus(t, t.Context(), ev, map[string]a2a.ArtifactID{}, testTask, nil)

				if update.Status.State != a2a.TaskStateWorking {
					t.Errorf("state = %q, want %q", update.Status.State, a2a.TaskStateWorking)
				}
				got, present := update.Status.Message.Metadata["adk_actions"]
				if (tc.want != nil) != present {
					t.Fatalf("adk_actions present = %v, want %v (value %v)", present, tc.want != nil, got)
				}
				if diff := cmp.Diff(tc.want, got); present && diff != "" {
					t.Errorf("adk_actions mismatch (-want +got):\n%s", diff)
				}
			})
		}
	})
}

// Fails if any of the ten adk_* keys or the two flat keys is missing or misspelled, event.ID is not written
// to adk_event_id, the metadata goes on the update instead of the artifact or status message, internal
// custom metadata leaks, or the event's custom metadata is modified.
func TestEventToA2AEvents_MetadataPlacementAndCompleteness(t *testing.T) {
	richEvent := func(content *genai.Content) *session.Event {
		return &session.Event{
			ID:           "ev-1",
			InvocationID: "inv-1",
			Author:       "agent-1",
			Branch:       "b.1",
			LLMResponse: model.LLMResponse{
				Content:           content,
				ErrorCode:         "E42",
				CitationMetadata:  &genai.CitationMetadata{Citations: []*genai.Citation{{Title: "doc", URI: "https://example.com"}}},
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q1"}},
				UsageMetadata:     &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 5, CandidatesTokenCount: 7},
				CustomMetadata:    map[string]any{"public_key": "pub_val", "__adk_internal_secret": "drop_me", "adk.workflow.step": "drop_wf", "adk.workflow.hop_owner": "wf@1/alpha@1"},
			},
			Actions: session.EventActions{Escalate: true, SkipSummarization: true, TransferToAgent: "agent-2", ArtifactDelta: map[string]int64{"file.txt": 3}},
		}
	}
	wantMeta := map[string]any{
		"adk_invocation_id":      "inv-1",
		"adk_author":             "agent-1",
		"adk_event_id":           "ev-1",
		"adk_branch":             "b.1",
		"adk_error_code":         "E42",
		"adk_citation_metadata":  map[string]any{"citations": []any{map[string]any{"title": "doc", "uri": "https://example.com"}}},
		"adk_grounding_metadata": map[string]any{"webSearchQueries": []any{"q1"}},
		"adk_usage_metadata":     map[string]any{"promptTokenCount": float64(5), "candidatesTokenCount": float64(7)},
		"adk_custom_metadata":    map[string]any{"public_key": "pub_val"},
		"adk_actions": map[string]any{
			"escalate":          true,
			"skipSummarization": true,
			"transferToAgent":   "agent-2",
			"artifactDelta":     map[string]any{"file.txt": float64(3)},
		},
		"adk_escalate":          true,
		"adk_transfer_to_agent": "agent-2",
	}
	wantCustom := map[string]any{"public_key": "pub_val", "__adk_internal_secret": "drop_me", "adk.workflow.step": "drop_wf", "adk.workflow.hop_owner": "wf@1/alpha@1"}

	tests := []struct {
		name string
		ev   *session.Event
		// carrier returns the metadata map the event metadata must be on, and the update's own metadata.
		carrier func(t *testing.T, got a2a.Event) (carrierMeta, updateMeta map[string]any)
	}{
		{
			name: "artifact update",
			ev:   richEvent(genai.NewContentFromText("answer", genai.RoleModel)),
			carrier: func(t *testing.T, got a2a.Event) (map[string]any, map[string]any) {
				u, ok := got.(*a2a.TaskArtifactUpdateEvent)
				if !ok {
					t.Fatalf("got %T, want *a2a.TaskArtifactUpdateEvent", got)
				}
				return u.Artifact.Metadata, u.Metadata
			},
		},
		{
			name: "status update",
			ev:   richEvent(nil),
			carrier: func(t *testing.T, got a2a.Event) (map[string]any, map[string]any) {
				u, ok := got.(*a2a.TaskStatusUpdateEvent)
				if !ok || u.Status.Message == nil {
					t.Fatalf("got %T (%v), want *a2a.TaskStatusUpdateEvent with a message", got, got)
				}
				return u.Status.Message.Metadata, u.Metadata
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := convertOne(t, t.Context(), tc.ev, map[string]a2a.ArtifactID{}, testTask, nil)

			carrierMeta, updateMeta := tc.carrier(t, got)
			if updateMeta != nil {
				t.Errorf("update metadata = %v, want nil", updateMeta)
			}
			if diff := cmp.Diff(wantMeta, carrierMeta); diff != "" {
				t.Errorf("event metadata mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(wantCustom, tc.ev.CustomMetadata); diff != "" {
				t.Errorf("event custom metadata was modified (-want +got):\n%s", diff)
			}

			back, err := adka2a.ToSessionEvent(nil, got)
			if err != nil {
				t.Fatalf("ToSessionEvent() error = %v", err)
			}
			type restored struct {
				Escalate, SkipSummarization bool
				ErrorCode                   string
				Citation                    *genai.CitationMetadata
				Grounding                   *genai.GroundingMetadata
				Usage                       *genai.GenerateContentResponseUsageMetadata
				PublicKey                   any
			}
			gotBack := restored{back.Actions.Escalate, back.Actions.SkipSummarization, back.ErrorCode, back.CitationMetadata, back.GroundingMetadata, back.UsageMetadata, back.CustomMetadata["public_key"]}
			wantBack := restored{
				Escalate:          true,
				SkipSummarization: true,
				ErrorCode:         "E42",
				Citation:          &genai.CitationMetadata{Citations: []*genai.Citation{{Title: "doc", URI: "https://example.com"}}},
				Grounding:         &genai.GroundingMetadata{WebSearchQueries: []string{"q1"}},
				Usage:             &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 5, CandidatesTokenCount: 7},
				PublicKey:         "pub_val",
			}
			if diff := cmp.Diff(wantBack, gotBack); diff != "" {
				t.Errorf("ToSessionEvent() round trip mismatch (-want +got):\n%s", diff)
			}
			agentName, ok := adka2a.TransferToAgentFromMeta(carrierMeta)
			if agentName != "agent-2" || !ok {
				t.Errorf("TransferToAgentFromMeta() = %q, %v; want \"agent-2\", true", agentName, ok)
			}
		})
	}

	t.Run("only internal custom metadata", func(t *testing.T) {
		ev := textEvent("agent-1", false, "answer")
		ev.CustomMetadata = map[string]any{"__adk_internal_only": true}

		update := convertArtifact(t, t.Context(), ev, map[string]a2a.ArtifactID{}, testTask, nil)

		if v, ok := update.Artifact.Metadata["adk_custom_metadata"]; ok {
			t.Errorf("adk_custom_metadata = %v, want absent", v)
		}
		if diff := cmp.Diff(map[string]any{"__adk_internal_only": true}, ev.CustomMetadata); diff != "" {
			t.Errorf("event custom metadata was modified (-want +got):\n%s", diff)
		}
	})
}

// Fails if a nil check is missing or swapped, an error does not wrap its cause, or the artifact map is
// written before the event metadata is encoded.
func TestEventToA2AEvents_ErrorsLeaveStateUnchanged(t *testing.T) {
	sentinelErr := errors.New("converter boom")
	failing := func(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) { return nil, sentinelErr }
	nilPartEvent := &session.Event{Author: "a", LLMResponse: model.LLMResponse{Content: &genai.Content{Parts: []*genai.Part{nil}}}}
	nanEvent := textEvent("a", false, "hi")
	nanEvent.GroundingMetadata = &genai.GroundingMetadata{GroundingSupports: []*genai.GroundingSupport{{ConfidenceScores: []float32{float32(math.NaN())}}}}

	tests := []struct {
		name      string
		ev        *session.Event
		conv      adka2a.GenAIPartConverter
		wantText  string
		wantCause error
	}{
		{name: "nil event", ev: nil, wantText: "event not provided"},
		{name: "part converter error", ev: textEvent("a", false, "hi"), conv: failing, wantText: "part conversion failed:", wantCause: sentinelErr},
		{name: "default conversion error", ev: nilPartEvent, wantText: "part conversion failed:"},
		{name: "metadata that cannot be encoded", ev: nanEvent, wantText: "event metadata conversion failed:"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			open := map[string]a2a.ArtifactID{"a": "id-1"}

			got, err := adka2a.EventToA2AEvents(t.Context(), tc.ev, open, testTask, tc.conv)

			if got != nil {
				t.Errorf("EventToA2AEvents() events = %v, want nil", got)
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantText) {
				t.Errorf("EventToA2AEvents() error = %v, want it to contain %q", err, tc.wantText)
			}
			if tc.wantCause != nil && !errors.Is(err, tc.wantCause) {
				t.Errorf("EventToA2AEvents() error = %v, want it to wrap %v", err, tc.wantCause)
			}
			if diff := cmp.Diff(map[string]a2a.ArtifactID{"a": "id-1"}, open); diff != "" {
				t.Errorf("open artifacts mismatch (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("nil artifact map", func(t *testing.T) {
		got, err := adka2a.EventToA2AEvents(t.Context(), textEvent("a", false, "hi"), nil, testTask, nil)

		if got != nil || err == nil || err.Error() != "artifact map not provided" {
			t.Errorf("EventToA2AEvents() = %v, %v; want nil, \"artifact map not provided\"", got, err)
		}
	})
}

// Fails if adk_actions carries a field of EventActions other than escalate, skipSummarization,
// transferToAgent and artifactDelta, such as the state delta or a requested auth config.
func TestEventToA2AEvents_ActionsAllowlistRedactsCredentialsAndState(t *testing.T) {
	secrets := []string{
		"super-secret-client-key-123", "bearer-secret-456", "secret-state-token-999", "secret-payload-789",
		"cursor-secret", "compacted-secret", "requestedAuthConfigs", "stateDelta", "requestedToolConfirmations",
		"agentState", "rewindBeforeInvocationId", "compaction",
	}
	withSecretActions := func(ev *session.Event) *session.Event {
		ev.Author = "agent-a"
		ev.Actions.StateDelta = map[string]any{"api_token": "secret-state-token-999"}
		ev.Actions.RequestedAuthConfigs = map[string]toolauth.Config{"call-1": {
			AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2},
			RawAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2:   &toolauth.OAuth2Auth{ClientID: "cid", ClientSecret: "super-secret-client-key-123"},
			},
			ExchangedAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeHTTP,
				HTTP:     &toolauth.HTTPAuth{Scheme: "bearer", Credentials: toolauth.HTTPCredentials{Token: "bearer-secret-456"}},
			},
		}}
		ev.Actions.RequestedToolConfirmations = map[string]toolconfirmation.ToolConfirmation{"call-2": {Hint: "confirm-hint", Payload: "secret-payload-789"}}
		ev.Actions.Compaction = &session.EventCompaction{CompactedContent: genai.NewContentFromText("compacted-secret", genai.RoleModel)}
		return ev
	}
	withAllowedActions := func(ev *session.Event) *session.Event {
		ev.Actions.Escalate = true
		ev.Actions.SkipSummarization = true
		ev.Actions.TransferToAgent = "target-agent"
		ev.Actions.ArtifactDelta = map[string]int64{"report.pdf": 2}
		return ev
	}
	carrierMeta := func(t *testing.T, got a2a.Event) map[string]any {
		t.Helper()
		switch u := got.(type) {
		case *a2a.TaskArtifactUpdateEvent:
			return u.Artifact.Metadata
		case *a2a.TaskStatusUpdateEvent:
			return u.Status.Message.Metadata
		}
		t.Fatalf("got %T, want an update event", got)
		return nil
	}
	wantActions := map[string]any{"escalate": true, "skipSummarization": true, "transferToAgent": "target-agent", "artifactDelta": map[string]any{"report.pdf": float64(2)}}

	tests := []struct {
		name        string
		ev          *session.Event
		wantActions any // nil when adk_actions must be absent
	}{
		{name: "status update", ev: withAllowedActions(withSecretActions(session.NewEvent(t.Context(), "inv-1"))), wantActions: wantActions},
		{name: "artifact update", ev: withAllowedActions(withSecretActions(textEventFrom(session.NewEvent(t.Context(), "inv-1"), "ok"))), wantActions: wantActions},
		{name: "only actions that are not carried", ev: withSecretActions(session.NewEvent(t.Context(), "inv-1"))},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := convertOne(t, t.Context(), tc.ev, map[string]a2a.ArtifactID{}, testTask, nil)

			gotActions, present := carrierMeta(t, got)["adk_actions"]
			if (tc.wantActions != nil) != present {
				t.Fatalf("adk_actions present = %v, want %v (value %v)", present, tc.wantActions != nil, gotActions)
			}
			if diff := cmp.Diff(tc.wantActions, gotActions); present && diff != "" {
				t.Errorf("adk_actions mismatch (-want +got):\n%s", diff)
			}
			js, err := json.Marshal(got)
			if err != nil {
				t.Fatalf("json.Marshal() error = %v", err)
			}
			for _, s := range secrets {
				if strings.Contains(string(js), s) {
					t.Errorf("update JSON contains %q", s)
				}
			}
		})
	}
}

// textEventFrom gives ev one model text part.
func textEventFrom(ev *session.Event, text string) *session.Event {
	ev.Content = genai.NewContentFromText(text, genai.RoleModel)
	return ev
}
