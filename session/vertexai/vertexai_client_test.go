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

	"google.golang.org/adk/v2/session"
)

// No SessionEvent column holds the interaction or environment id, so a
// content-less event carrying either id is stored with raw_event; otherwise
// the ids read back empty.
func TestVertexAiClientInteractionAndEnvironmentIDRoundTrip(t *testing.T) {
	tests := []struct {
		name          string
		interactionID string
		environmentID string
	}{
		{name: "interaction id only", interactionID: "int-vx-1"},
		{name: "environment id only", environmentID: "env-vx-1"},
		{name: "neither set"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			client := newFakeVertexAiClient(t, &fakeVertexAiSessionService{})

			event := session.NewEvent(ctx, "invocation-1")
			event.Author = "mgr"
			event.InteractionID = tc.interactionID
			event.EnvironmentID = tc.environmentID

			if err := client.appendEvent(ctx, "test-app", "session-1", event); err != nil {
				t.Fatalf("appendEvent() failed: %v", err)
			}
			got, err := client.listSessionEvents(ctx, "test-app", "session-1", time.Time{}, 0)
			if err != nil {
				t.Fatalf("listSessionEvents() failed: %v", err)
			}
			if len(got) != 1 {
				t.Fatalf("len(got) = %d, want 1", len(got))
			}
			if got[0].InteractionID != tc.interactionID {
				t.Errorf("InteractionID = %q, want %q", got[0].InteractionID, tc.interactionID)
			}
			if got[0].EnvironmentID != tc.environmentID {
				t.Errorf("EnvironmentID = %q, want %q", got[0].EnvironmentID, tc.environmentID)
			}
		})
	}
}
