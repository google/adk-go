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
	"testing"
	"time"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// TestAppendEvent_zeroTimestampIsStamped pins the #3086 contract: an event
// appended without a Timestamp must be stamped with the current time, like
// the in-memory, database, and firestore services stamp theirs (#3037).
// Without the stamp the zero time is sent to Vertex AI as Unix
// -62135596800 and the local session's LastUpdateTime rewinds to year 1.
func TestAppendEvent_zeroTimestampIsStamped(t *testing.T) {
	fake := &fakeVertexAiSessionService{}
	client := newFakeVertexAiClient(t, fake)
	svc := &vertexAiService{client: client}

	sess := &localSession{
		appName:   "123",
		userID:    "user1",
		sessionID: "owned",
		state:     map[string]any{},
	}
	event := &session.Event{
		ID:           "event1",
		Author:       "user",
		InvocationID: "inv1",
	}

	before := time.Now().UTC()
	if err := svc.AppendEvent(t.Context(), sess, event); err != nil {
		t.Fatalf("AppendEvent() error = %v", err)
	}
	after := time.Now().UTC()

	if event.Timestamp.IsZero() {
		t.Errorf("event Timestamp still zero after AppendEvent, want current time")
	} else if event.Timestamp.Before(before.Add(-time.Second)) || event.Timestamp.After(after.Add(time.Second)) {
		t.Errorf("event Timestamp = %v, want between %v and %v", event.Timestamp, before, after)
	}

	if got := len(fake.events); got != 1 {
		t.Fatalf("AppendEvent RPCs stored %d events, want 1", got)
	}
	sent := fake.events[0].GetTimestamp().AsTime()
	if sent.Year() == 1 {
		t.Errorf("persisted event timestamp = %v (zero time sent as Unix %d), want current time", sent, sent.Unix())
	}

	if !sess.updatedAt.Equal(event.Timestamp) {
		t.Errorf("local session updatedAt = %v, want event Timestamp %v (LastUpdateTime must not rewind)", sess.updatedAt, event.Timestamp)
	}
}

// TestAppendEvent_explicitTimestampPreserved pins that stamping only fills
// in a missing Timestamp; an explicitly set one reaches storage unchanged.
func TestAppendEvent_explicitTimestampPreserved(t *testing.T) {
	fake := &fakeVertexAiSessionService{}
	client := newFakeVertexAiClient(t, fake)
	svc := &vertexAiService{client: client}

	sess := &localSession{
		appName:   "123",
		userID:    "user1",
		sessionID: "owned",
		state:     map[string]any{},
	}
	want := time.Date(2026, 12, 24, 10, 30, 0, 0, time.UTC)
	event := &session.Event{
		ID:           "event1",
		Author:       "user",
		InvocationID: "inv1",
		Timestamp:    want,
	}

	if err := svc.AppendEvent(t.Context(), sess, event); err != nil {
		t.Fatalf("AppendEvent() error = %v", err)
	}
	if !event.Timestamp.Equal(want) {
		t.Errorf("event Timestamp = %v, want unchanged %v", event.Timestamp, want)
	}
	if got := fake.events[0].GetTimestamp().AsTime(); !got.Equal(want) {
		t.Errorf("persisted event timestamp = %v, want %v", got, want)
	}
}

// TestAppendEvent_partialEventTimestampNotStamped pins that a partial event
// is skipped before stamping, like the in-memory and database services:
// the client and local session ignore partials, so the caller's event must
// not be mutated.
func TestAppendEvent_partialEventTimestampNotStamped(t *testing.T) {
	fake := &fakeVertexAiSessionService{}
	client := newFakeVertexAiClient(t, fake)
	svc := &vertexAiService{client: client}

	sess := &localSession{
		appName:   "123",
		userID:    "user1",
		sessionID: "owned",
		state:     map[string]any{},
	}
	event := &session.Event{
		ID:           "partial1",
		Author:       "user",
		InvocationID: "inv1",
		LLMResponse:  model.LLMResponse{Partial: true},
	}

	if err := svc.AppendEvent(t.Context(), sess, event); err != nil {
		t.Fatalf("AppendEvent() error = %v", err)
	}
	if !event.Timestamp.IsZero() {
		t.Errorf("partial event Timestamp = %v, want still zero (partials are skipped before stamping)", event.Timestamp)
	}
	if got := len(fake.events); got != 0 {
		t.Errorf("AppendEvent RPCs stored %d events, want 0 for a partial event", got)
	}
}
