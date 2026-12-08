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

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

func TestEventNeedsRawEventForEventActions(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		actions session.EventActions
		want    bool
	}{
		{
			name:    "plain event stays on legacy wire format",
			actions: session.EventActions{},
			want:    false,
		},
		{
			name: "state and artifact deltas stay on legacy wire format",
			actions: session.EventActions{
				StateDelta:    map[string]any{"k": "v"},
				ArtifactDelta: map[string]int64{"a.txt": 1},
			},
			want: false,
		},
		{
			name:    "transfer to agent requires raw_event",
			actions: session.EventActions{TransferToAgent: "sub_agent"},
			want:    true,
		},
		{
			name:    "escalate requires raw_event",
			actions: session.EventActions{Escalate: true},
			want:    true,
		},
		{
			name:    "skip summarization requires raw_event",
			actions: session.EventActions{SkipSummarization: true},
			want:    true,
		},
		{
			name: "requested tool confirmations requires raw_event",
			actions: session.EventActions{
				RequestedToolConfirmations: map[string]toolconfirmation.ToolConfirmation{
					"call-1": {Hint: "confirm delete", Confirmed: false},
				},
			},
			want: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ev := &session.Event{
				ID:           "evt-1",
				Author:       "agent",
				InvocationID: "inv-1",
				Actions:      tc.actions,
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromText("ok", genai.RoleModel),
				},
			}
			if got := eventNeedsRawEvent(ev); got != tc.want {
				t.Errorf("eventNeedsRawEvent() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestEventActionsRoundTrip(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		actions session.EventActions
	}{
		{
			name:    "transfer to agent",
			actions: session.EventActions{TransferToAgent: "billing_agent"},
		},
		{
			name:    "escalate",
			actions: session.EventActions{Escalate: true},
		},
		{
			name:    "skip summarization",
			actions: session.EventActions{SkipSummarization: true},
		},
		{
			name: "requested tool confirmations",
			actions: session.EventActions{
				RequestedToolConfirmations: map[string]toolconfirmation.ToolConfirmation{
					"call-1": {Hint: "approve transfer?", Confirmed: false, Payload: map[string]any{"amount": float64(50)}},
					"call-2": {Hint: "already approved", Confirmed: true},
				},
			},
		},
		{
			name: "transfer to agent with state delta",
			actions: session.EventActions{
				StateDelta:      map[string]any{"step": "handoff"},
				TransferToAgent: "billing_agent",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			fake := &fakeVertexAiSessionService{}
			svc := &vertexAiService{client: newFakeVertexAiClient(t, fake)}
			sess := &localSession{
				appName:   "123",
				userID:    "user1",
				sessionID: "s1",
				state:     map[string]any{},
			}
			ev := &session.Event{
				ID:           "evt-1",
				Author:       "agent",
				InvocationID: "inv-1",
				Actions:      tc.actions,
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromText("done", genai.RoleModel),
				},
			}
			if err := svc.AppendEvent(t.Context(), sess, ev); err != nil {
				t.Fatalf("AppendEvent() error = %v", err)
			}

			gotResp, err := svc.Get(t.Context(), &session.GetRequest{
				AppName:   "123",
				UserID:    "user1",
				SessionID: "s1",
			})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}
			if gotResp.Session.Events().Len() != 1 {
				t.Fatalf("Events().Len() = %d, want 1", gotResp.Session.Events().Len())
			}
			gotActions := gotResp.Session.Events().At(0).Actions
			if diff := cmp.Diff(tc.actions, gotActions); diff != "" {
				t.Errorf("Actions mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
