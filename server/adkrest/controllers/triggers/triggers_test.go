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

package triggers

import (
	"errors"
	"fmt"
	"iter"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

// TestRunAgentReturnsOnlyTheSuccessfulAttemptsEvents pins that a throttled
// attempt's events do not leak into the result of the retry that succeeds,
// while the session keeps them as the record of what happened.
func TestRunAgentReturnsOnlyTheSuccessfulAttemptsEvents(t *testing.T) {
	throttled := errors.New("429 Too Many Requests")
	tests := []struct {
		name string
		// attempts[i] lists the event IDs attempt i+1 yields. Every attempt
		// but the last then fails with a 429.
		attempts    [][]string
		wantEvents  []string
		wantSession []string
	}{
		{
			name:        "partial attempt then success",
			attempts:    [][]string{{"a1-e1"}, {"a2-e1"}},
			wantEvents:  []string{"a2-e1"},
			wantSession: []string{"a1-e1", "a2-e1"},
		},
		{
			name:        "two partial attempts then success",
			attempts:    [][]string{{"a1-e1", "a1-e2"}, {"a2-e1"}, {"a3-e1", "a3-e2"}},
			wantEvents:  []string{"a3-e1", "a3-e2"},
			wantSession: []string{"a1-e1", "a1-e2", "a2-e1", "a3-e1", "a3-e2"},
		},
		{
			name:        "empty attempt then success",
			attempts:    [][]string{{}, {"a2-e1"}},
			wantEvents:  []string{"a2-e1"},
			wantSession: []string{"a2-e1"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			attempt := 0
			a, err := agent.New(agent.Config{
				Name: "test-agent",
				Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						ids := tt.attempts[attempt]
						attempt++
						for _, id := range ids {
							if !yield(&session.Event{ID: id}, nil) {
								return
							}
						}
						if attempt < len(tt.attempts) {
							yield(nil, throttled)
						}
					}
				},
			})
			if err != nil {
				t.Fatalf("agent.New() error = %v", err)
			}
			sessions := session.InMemoryService()
			r := newRetriableRunner(ControllerConfig{
				SessionService: sessions,
				AgentLoader:    agent.NewSingleLoader(a),
				// Exactly enough retries for the last attempt to run.
				TriggerConfig: TriggerConfig{MaxRetries: len(tt.attempts) - 1, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
			})

			ctx := t.Context()
			events, err := r.RunAgent(ctx, "test-agent", "user", "hi")
			if err != nil {
				t.Fatalf("RunAgent() error = %v", err)
			}
			if attempt != len(tt.attempts) {
				t.Fatalf("attempts = %d, want %d", attempt, len(tt.attempts))
			}
			if diff := cmp.Diff(tt.wantEvents, eventIDs(events)); diff != "" {
				t.Errorf("RunAgent() events mismatch (-want +got):\n%s", diff)
			}

			list, err := sessions.List(ctx, &session.ListRequest{AppName: "test-agent", UserID: "user"})
			if err != nil {
				t.Fatalf("List() error = %v", err)
			}
			if len(list.Sessions) != 1 {
				t.Fatalf("List() = %d sessions, want 1", len(list.Sessions))
			}
			got, err := sessions.Get(ctx, &session.GetRequest{AppName: "test-agent", UserID: "user", SessionID: list.Sessions[0].ID()})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}
			var agentEvents []*session.Event
			for ev := range got.Session.Events().All() {
				if ev.Author != "user" {
					agentEvents = append(agentEvents, ev)
				}
			}
			if diff := cmp.Diff(tt.wantSession, eventIDs(agentEvents)); diff != "" {
				t.Errorf("session agent events mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestRunAgentFailsWhenEveryAttemptIsThrottled pins the retry limit from
// above: once retries run out, RunAgent returns the last rate-limit error and
// no events, after exactly MaxRetries+1 attempts.
func TestRunAgentFailsWhenEveryAttemptIsThrottled(t *testing.T) {
	const maxRetries = 2
	var throttled []error
	a, err := agent.New(agent.Config{
		Name: "test-agent",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				// A distinct error per attempt, so the test sees which one is returned.
				attemptErr := fmt.Errorf("429 Too Many Requests (attempt %d)", len(throttled)+1)
				throttled = append(throttled, attemptErr)
				if !yield(&session.Event{ID: "partial"}, nil) {
					return
				}
				yield(nil, attemptErr)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	r := newRetriableRunner(ControllerConfig{
		SessionService: session.InMemoryService(),
		AgentLoader:    agent.NewSingleLoader(a),
		TriggerConfig:  TriggerConfig{MaxRetries: maxRetries, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
	})

	events, err := r.RunAgent(t.Context(), "test-agent", "user", "hi")
	if len(throttled) != maxRetries+1 {
		t.Fatalf("RunAgent() made %d attempts, want %d (error = %v)", len(throttled), maxRetries+1, err)
	}
	last := throttled[len(throttled)-1]
	if !errors.Is(err, last) {
		t.Errorf("RunAgent() error = %v, want %v", err, last)
	}
	for _, earlier := range throttled[:len(throttled)-1] {
		if errors.Is(err, earlier) {
			t.Errorf("RunAgent() error = %v, want it not to carry %v", err, earlier)
		}
	}
	if events != nil {
		t.Errorf("RunAgent() events = %v, want nil", eventIDs(events))
	}
}

func eventIDs(events []*session.Event) []string {
	ids := []string{}
	for _, ev := range events {
		ids = append(ids, ev.ID)
	}
	return ids
}

func TestCalculateBackoff(t *testing.T) {
	tests := []struct {
		name     string
		attempt  int
		base     time.Duration
		maxDelay time.Duration
		wantMin  time.Duration
		wantMax  time.Duration
	}{
		{
			name:     "negative base returns 0",
			attempt:  2,
			base:     -time.Second,
			maxDelay: 30 * time.Second,
			wantMin:  0,
			wantMax:  0,
		},
		{
			name:     "negative maxDelay returns 0",
			attempt:  2,
			base:     time.Second,
			maxDelay: -time.Second,
			wantMin:  0,
			wantMax:  0,
		},
		{
			name:     "negative attempt treated as 0",
			attempt:  -1,
			base:     time.Second,
			maxDelay: 30 * time.Second,
			wantMin:  time.Second,
			wantMax:  1500 * time.Millisecond,
		},
		{
			name:     "attempt 0",
			attempt:  0,
			base:     time.Second,
			maxDelay: 30 * time.Second,
			wantMin:  time.Second,
			wantMax:  1500 * time.Millisecond,
		},
		{
			name:     "large attempt clamps to maxDelay without int64 overflow",
			attempt:  34,
			base:     time.Second,
			maxDelay: 30 * time.Second,
			wantMin:  30 * time.Second,
			wantMax:  45 * time.Second,
		},
		{
			name:     "huge attempt clamps to maxDelay without Inf",
			attempt:  2000,
			base:     time.Second,
			maxDelay: 30 * time.Second,
			wantMin:  30 * time.Second,
			wantMax:  45 * time.Second,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := calculateBackoff(tc.attempt, tc.base, tc.maxDelay)
			if got < tc.wantMin || got > tc.wantMax {
				t.Errorf("calculateBackoff(%d, %v, %v) = %v, want in [%v, %v]", tc.attempt, tc.base, tc.maxDelay, got, tc.wantMin, tc.wantMax)
			}
		})
	}
}
