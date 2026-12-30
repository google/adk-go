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

	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"
	"google.golang.org/protobuf/types/known/structpb"
	"google.golang.org/protobuf/types/known/timestamppb"

	"google.golang.org/adk/v2/session"
)

// TestGet_readsEventsWrittenByAdkPython loads sessions whose raw_event has the
// form adk-python stores, event.model_dump(exclude_none=True, mode="json",
// by_alias=True) (vertex_ai_session_service.py), shortened here: bytes as
// URL-safe base64 and a compaction range as float epoch seconds. An event that
// does not decode makes the whole session unreadable.
func TestGet_readsEventsWrittenByAdkPython(t *testing.T) {
	t.Parallel()

	// 0xfb 0xff 0xbf 0x01 is "-_-_AQ==" in the URL-safe alphabet and
	// "+/+/AQ==" in the standard one.
	data := []byte{0xfb, 0xff, 0xbf, 0x01}
	tests := []struct {
		name     string
		rawEvent string
		check    func(t *testing.T, got *session.Event)
	}{
		{
			name: "text only",
			rawEvent: `{"content": {"parts": [{"text": "hi"}], "role": "user"}, "invocationId": "i1", "author": "agent",
			  "actions": {"stateDelta": {}, "artifactDelta": {}}, "id": "e1", "timestamp": 1733040000.0}`,
			check: func(t *testing.T, got *session.Event) {
				if diff := cmp.Diff(genai.NewContentFromText("hi", genai.RoleUser), got.Content); diff != "" {
					t.Errorf("Content mismatch (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "thought signature of a tool call",
			rawEvent: `{"content": {"parts": [{"functionCall": {"id": "c1", "args": {"q": "x"}, "name": "lookup"},
			  "thoughtSignature": "-_-_AQ=="}], "role": "model"}, "invocationId": "i1", "author": "agent",
			  "actions": {"stateDelta": {}, "artifactDelta": {}}, "id": "e1", "timestamp": 1733040000.0}`,
			check: func(t *testing.T, got *session.Event) {
				want := &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{
					FunctionCall:     &genai.FunctionCall{ID: "c1", Name: "lookup", Args: map[string]any{"q": "x"}},
					ThoughtSignature: data,
				}}}
				if diff := cmp.Diff(want, got.Content); diff != "" {
					t.Errorf("Content mismatch (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "uploaded image",
			rawEvent: `{"content": {"parts": [{"inlineData": {"data": "-_-_AQ==", "mimeType": "image/png"}}], "role": "user"},
			  "invocationId": "i1", "author": "user", "actions": {"stateDelta": {}, "artifactDelta": {}}, "id": "e1",
			  "timestamp": 1733040000.0}`,
			check: func(t *testing.T, got *session.Event) {
				want := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromBytes(data, "image/png")}}
				if diff := cmp.Diff(want, got.Content); diff != "" {
					t.Errorf("Content mismatch (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "search suggestions",
			rawEvent: `{"content": {"parts": [{"text": "hi"}], "role": "model"}, "groundingMetadata": {"searchEntryPoint":
			  {"sdkBlob": "-_-_AQ=="}}, "invocationId": "i1", "author": "agent", "actions": {"stateDelta": {},
			  "artifactDelta": {}}, "id": "e1", "timestamp": 1733040000.0}`,
			check: func(t *testing.T, got *session.Event) {
				want := &genai.GroundingMetadata{SearchEntryPoint: &genai.SearchEntryPoint{SDKBlob: data}}
				if diff := cmp.Diff(want, got.GroundingMetadata); diff != "" {
					t.Errorf("GroundingMetadata mismatch (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "compaction summary",
			rawEvent: `{"invocationId": "i1", "author": "user", "actions": {"stateDelta": {}, "artifactDelta": {},
			  "compaction": {"startTimestamp": 1733040000.1234006, "endTimestamp": 1733040001.1234014,
			  "compactedContent": {"parts": [{"text": "summary", "thoughtSignature": "-_-_AQ=="}], "role": "model"}}},
			  "id": "e1", "timestamp": 1733040003.0}`,
			check: func(t *testing.T, got *session.Event) {
				// The microseconds datetime.fromtimestamp picks for these floats.
				// Rounding the end scaled as a whole would give ...402.
				want := &session.EventCompaction{
					StartTimestamp: time.UnixMicro(1733040000123401).UTC(),
					EndTimestamp:   time.UnixMicro(1733040001123401).UTC(),
					CompactedContent: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{
						Text: "summary", ThoughtSignature: data,
					}}},
				}
				if diff := cmp.Diff(want, got.Actions.Compaction); diff != "" {
					t.Errorf("Compaction mismatch (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "compaction range halfway between two microseconds",
			rawEvent: `{"invocationId": "i1", "author": "user", "actions": {"stateDelta": {}, "artifactDelta": {},
			  "compaction": {"startTimestamp": 1733040000.0078125, "endTimestamp": 1733040001.0234375,
			  "compactedContent": {"parts": [{"text": "summary"}], "role": "model"}}}, "id": "e1",
			  "timestamp": 1733040003.0}`,
			check: func(t *testing.T, got *session.Event) {
				// datetime.fromtimestamp rounds half to even.
				want := &session.EventCompaction{
					StartTimestamp:   time.UnixMicro(1733040000007812).UTC(),
					EndTimestamp:     time.UnixMicro(1733040001023438).UTC(),
					CompactedContent: genai.NewContentFromText("summary", genai.RoleModel),
				}
				if diff := cmp.Diff(want, got.Actions.Compaction); diff != "" {
					t.Errorf("Compaction mismatch (-want +got):\n%s", diff)
				}
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			raw := &structpb.Struct{}
			if err := raw.UnmarshalJSON([]byte(tc.rawEvent)); err != nil {
				t.Fatalf("UnmarshalJSON() failed: %v", err)
			}
			fake := &fakeVertexAiSessionService{events: []*aiplatformpb.SessionEvent{{
				Name:         "sessions/owned/events/e1",
				Author:       "agent",
				InvocationId: "i1",
				Timestamp:    timestamppb.New(time.Unix(1733040003, 0)),
				RawEvent:     raw,
			}}}
			svc := &vertexAiService{client: newFakeVertexAiClient(t, fake)}

			got, err := svc.Get(t.Context(), &session.GetRequest{AppName: "123", UserID: "user1", SessionID: "owned"})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}
			if n := got.Session.Events().Len(); n != 1 {
				t.Fatalf("Get() returned %d events, want 1", n)
			}
			tc.check(t, got.Session.Events().At(0))
		})
	}
}
