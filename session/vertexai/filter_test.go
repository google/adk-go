// Copyright 2025 Google LLC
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
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	aiplatformpb "cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

func TestQuoteFilterLiteral(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  string
	}{
		{
			name:  "plain value",
			input: "alice",
			want:  `"alice"`,
		},
		{
			// A double quote in the value must not break out of the literal and
			// append an OR predicate that would return every user's sessions.
			name:  "quote injection is neutralized",
			input: `attacker" OR userId!="`,
			want:  `"attacker\" OR userId!=\""`,
		},
		{
			name:  "backslash only",
			input: `\`,
			want:  `"\\"`,
		},
		{
			name:  "empty string",
			input: "",
			want:  `""`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := quoteFilterLiteral(tc.input); got != tc.want {
				t.Errorf("quoteFilterLiteral(%q) = %q, want %q", tc.input, got, tc.want)
			}
		})
	}
}

type filterCapturingSessionService struct {
	fakeVertexAiSessionService
	lastFilter string
}

func (s *filterCapturingSessionService) ListEvents(ctx context.Context, req *aiplatformpb.ListEventsRequest) (*aiplatformpb.ListEventsResponse, error) {
	s.lastFilter = req.GetFilter()
	resp, err := s.fakeVertexAiSessionService.ListEvents(ctx, req)
	if err != nil {
		return nil, err
	}
	if tsStr, ok := strings.CutPrefix(req.GetFilter(), "timestamp>="); ok {
		tsStr = strings.Trim(tsStr, `"`)
		cutoff, err := time.Parse(time.RFC3339Nano, tsStr)
		if err != nil {
			return nil, fmt.Errorf("invalid filter timestamp %q: %w", tsStr, err)
		}
		var filtered []*aiplatformpb.SessionEvent
		for _, ev := range resp.SessionEvents {
			if !ev.GetTimestamp().AsTime().Before(cutoff) {
				filtered = append(filtered, ev)
			}
		}
		resp.SessionEvents = filtered
	}
	return resp, nil
}

func TestListSessionEvents_AfterSubSecondPrecision(t *testing.T) {
	t.Parallel()

	t1 := time.Date(2026, 1, 1, 12, 0, 0, 100_000_000, time.UTC)
	t2 := time.Date(2026, 1, 1, 12, 0, 0, 500_000_000, time.UTC)

	tests := []struct {
		name       string
		after      time.Time
		wantFilter string
		wantIDs    []string
	}{
		{
			name:       "zero after omits filter",
			after:      time.Time{},
			wantFilter: "",
			wantIDs:    []string{"event-1", "event-2"},
		},
		{
			name:       "subsecond after preserves fractional seconds",
			after:      t2,
			wantFilter: `timestamp>="2026-01-01T12:00:00.5+00:00"`,
			wantIDs:    []string{"event-2"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			fake := &filterCapturingSessionService{}
			svc := &vertexAiService{client: newFakeVertexAiClient(t, fake)}
			sess := &localSession{
				appName:   "123",
				userID:    "user1",
				sessionID: "s1",
				state:     map[string]any{},
			}
			for i, ts := range []time.Time{t1, t2} {
				ev := &session.Event{
					ID:           fmt.Sprintf("ev-%d", i+1),
					Timestamp:    ts,
					Author:       "user",
					InvocationID: "inv-1",
					LLMResponse:  model.LLMResponse{Content: genai.NewContentFromText("hi", genai.RoleUser)},
				}
				if err := svc.AppendEvent(t.Context(), sess, ev); err != nil {
					t.Fatalf("AppendEvent() error = %v", err)
				}
			}

			gotResp, err := svc.Get(t.Context(), &session.GetRequest{
				AppName:   "123",
				UserID:    "user1",
				SessionID: "s1",
				After:     tc.after,
			})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}
			if fake.lastFilter != tc.wantFilter {
				t.Errorf("ListEvents filter = %q, want %q", fake.lastFilter, tc.wantFilter)
			}
			if gotResp.Session.Events().Len() != len(tc.wantIDs) {
				t.Fatalf("Events().Len() = %d, want %d", gotResp.Session.Events().Len(), len(tc.wantIDs))
			}
			for i, wantID := range tc.wantIDs {
				if gotID := gotResp.Session.Events().At(i).ID; gotID != wantID {
					t.Errorf("Events().At(%d).ID = %q, want %q", i, gotID, wantID)
				}
			}
		})
	}
}
