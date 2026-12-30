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

package vertexai

import (
	"encoding/json"
	"errors"
	"math"
	"testing"
	"time"

	aiplatformpb "cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	"google.golang.org/genai"
	"google.golang.org/protobuf/types/known/structpb"
	"google.golang.org/protobuf/types/known/timestamppb"

	"google.golang.org/adk/v2/session"
)

func TestAppendEventPreservesClientID(t *testing.T) {
	ctx := t.Context()
	svc := &vertexAiService{client: newFakeVertexAiClient(t, &fakeVertexAiSessionService{})}
	req := &session.GetRequest{AppName: "123", UserID: "user1", SessionID: "s1"}
	initial, err := svc.Get(ctx, req)
	if err != nil {
		t.Fatalf("initial Get() error = %v", err)
	}

	turn := &session.Event{ID: "client-uuid-turn", InvocationID: "inv1", Author: "user"}
	turn.Content = genai.NewContentFromText("hello", genai.RoleUser)
	turn.Actions.StateDelta = map[string]any{"cleared": nil, "saved": true}
	turn.Actions.ArtifactDelta = map[string]int64{}
	summary := &session.Event{ID: "client-uuid-summary", InvocationID: "inv2", Author: "agent"}
	summary.Actions.Compaction = &session.EventCompaction{
		StartTimestamp:   time.Unix(1, 0).UTC(),
		EndTimestamp:     time.Unix(2, 0).UTC(),
		CompactedContent: genai.NewContentFromText("summary", genai.RoleModel),
	}
	for _, event := range []*session.Event{turn, summary} {
		if err := svc.AppendEvent(ctx, initial.Session, event); err != nil {
			t.Fatalf("AppendEvent() error = %v", err)
		}
	}
	if _, ok := turn.Actions.StateDelta["cleared"]; !ok || turn.Actions.ArtifactDelta == nil {
		t.Error("AppendEvent changed the caller's delta maps")
	}

	reloaded, err := svc.Get(ctx, req)
	if err != nil {
		t.Fatalf("Get() after append error = %v", err)
	}
	events := reloaded.Session.Events()
	if events.Len() != 2 {
		t.Fatalf("got %d events, want 2", events.Len())
	}
	if events.At(0).ID != "client-uuid-turn" {
		t.Error("plain turn lost its client ID on reload")
	}
	content := events.At(0).Content
	if content == nil || len(content.Parts) != 1 || content.Parts[0] == nil || content.Parts[0].Text != "hello" {
		t.Error("plain turn lost its content on reload")
	}
	if actions := events.At(0).Actions; len(actions.StateDelta) != 1 || actions.StateDelta["saved"] != true || actions.ArtifactDelta != nil {
		t.Error("preserving the ID changed how a plain turn's deltas reload")
	}
	if events.At(1).ID != "client-uuid-summary" {
		t.Error("compaction lost its client ID on reload")
	}
}

func TestAppendEventCannotEncodeClientEvent(t *testing.T) {
	fake := &fakeVertexAiSessionService{}
	client := newFakeVertexAiClient(t, fake)
	event := &session.Event{ID: "client-uuid", Author: "agent", InvocationID: "inv1"}
	// Protobuf can carry a NaN retrieval score. Only the client ID
	// requires this event to be encoded as JSON in raw_event.
	event.GroundingMetadata = &genai.GroundingMetadata{
		RetrievalMetadata: &genai.RetrievalMetadata{GoogleSearchDynamicRetrievalScore: float32(math.NaN())},
	}

	err := client.appendEvent(t.Context(), "test-app", "session-1", event)
	if _, ok := errors.AsType[*json.UnsupportedValueError](err); !ok {
		t.Errorf("appendEvent() error type = %T, want a JSON encoding error", err)
	}
	if len(fake.events) != 0 {
		t.Error("appendEvent persisted an event without its client ID")
	}

	event.ID = ""
	if err := client.appendEvent(t.Context(), "test-app", "session-1", event); err != nil {
		t.Fatalf("appendEvent() without a client ID failed: %v", err)
	}
	if len(fake.events) != 1 || fake.events[0].RawEvent != nil {
		t.Fatal("expected one event stored in the structured fields alone")
	}
	retrieval := fake.events[0].GetEventMetadata().GetGroundingMetadata().GetRetrievalMetadata()
	if !math.IsNaN(float64(retrieval.GetGoogleSearchDynamicRetrievalScore())) {
		t.Error("the structured event lost its NaN retrieval score")
	}
}

func TestGetEventIDsFromMixedHistory(t *testing.T) {
	raw := &structpb.Struct{}
	if err := raw.UnmarshalJSON([]byte(pythonRawEvent)); err != nil {
		t.Fatal(err)
	}
	ts := time.Unix(1733040001, 0).UTC()
	fake := &fakeVertexAiSessionService{events: []*aiplatformpb.SessionEvent{
		{
			Name: "sessions/s1/events/1234567890", RawEvent: raw,
			Author: "agent", InvocationId: "inv1", Timestamp: timestamppb.New(ts),
		},
		{Name: "sessions/s1/events/missing", RawEvent: &structpb.Struct{}},
		{
			Name: "sessions/s1/events/empty",
			RawEvent: &structpb.Struct{Fields: map[string]*structpb.Value{
				"id": structpb.NewStringValue(""),
			}},
		},
		{Name: "sessions/s1/events/legacy"},
	}}
	svc := &vertexAiService{client: newFakeVertexAiClient(t, fake)}
	got, err := svc.Get(t.Context(), &session.GetRequest{AppName: "123", UserID: "user1", SessionID: "s1"})
	if err != nil {
		t.Fatalf("Get() error = %v", err)
	}
	events := got.Session.Events()
	want := []string{"test-id", "missing", "empty", "legacy"}
	if events.Len() != len(want) {
		t.Fatalf("got %d events, want %d", events.Len(), len(want))
	}
	for i, id := range want {
		if events.At(i).ID != id {
			t.Errorf("event %d has the wrong ID", i)
		}
	}
	if first := events.At(0); first.Author != "agent" || first.InvocationID != "inv1" || !first.Timestamp.Equal(ts) {
		t.Error("the envelope must still supply author, invocation and timestamp")
	}
}

// No SessionEvent column holds the live session id, so an event whose only
// other field is that id must be written with raw_event or the id reads back
// empty. The test fails if eventNeedsRawEvent does not count the id.
func TestVertexAiClientLiveSessionIDRoundTrip(t *testing.T) {
	tests := []struct {
		name          string
		liveSessionID string
	}{
		{name: "with live session id", liveSessionID: "live-1"},
		{name: "without live session id", liveSessionID: ""},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			service := &fakeVertexAiSessionService{}
			client := newFakeVertexAiClient(t, service)

			// A client event ID would force raw_event on its own.
			event := &session.Event{Author: "agent", InvocationID: "invocation-1"}
			event.LiveSessionID = tc.liveSessionID

			if err := client.appendEvent(ctx, "test-app", "session-1", event); err != nil {
				t.Fatalf("appendEvent() failed: %v", err)
			}
			got, err := client.listSessionEvents(ctx, "test-app", "session-1", time.Time{}, 0)
			if err != nil {
				t.Fatalf("listSessionEvents() failed: %v", err)
			}
			if gotLen := len(got); gotLen != 1 {
				t.Fatalf("len(got) = %d, want 1", gotLen)
			}
			if got[0].LiveSessionID != tc.liveSessionID {
				t.Errorf("LiveSessionID = %q, want %q", got[0].LiveSessionID, tc.liveSessionID)
			}
		})
	}
}
