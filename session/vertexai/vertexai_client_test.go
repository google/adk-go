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

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

func TestEventNeedsRawEventForGoAway(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		event *session.Event
		want  bool
	}{
		{
			name: "goAway requires raw_event",
			event: &session.Event{
				ID:     "ga-1",
				Author: "agent",
				LLMResponse: model.LLMResponse{
					GoAway: &genai.LiveServerGoAway{TimeLeft: 5 * time.Second},
				},
			},
			want: true,
		},
		{
			name:  "plain event stays on legacy wire format",
			event: &session.Event{ID: "plain", Author: "agent"},
			want:  false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := eventNeedsRawEvent(tc.event); got != tc.want {
				t.Errorf("eventNeedsRawEvent() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestGoAwayRoundTripThroughRawEvent(t *testing.T) {
	t.Parallel()

	want := &session.Event{
		ID:           "live-1",
		Author:       "agent",
		InvocationID: "inv-live",
		LLMResponse: model.LLMResponse{
			GoAway: &genai.LiveServerGoAway{TimeLeft: 4 * time.Second},
		},
	}

	raw, err := eventToRawEvent(want)
	if err != nil {
		t.Fatalf("eventToRawEvent() error = %v", err)
	}
	if _, ok := raw.GetFields()["goAway"]; !ok {
		t.Errorf("raw_event missing camelCase goAway key: %v", raw.GetFields())
	}

	got, err := eventFromRawEvent(raw)
	if err != nil {
		t.Fatalf("eventFromRawEvent() error = %v", err)
	}
	if diff := cmp.Diff(want.GoAway, got.GoAway); diff != "" {
		t.Errorf("GoAway mismatch (-want +got):\n%s", diff)
	}
}
