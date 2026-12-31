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

package llminternal

import (
	"iter"
	"slices"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

// countingSession records how a processor accesses session.Events so probe
// tests can verify single-snapshot reverse indexing without calling All.
type countingSession struct {
	events      []*session.Event
	eventsCalls int
	lenCalls    int
	allCalls    int
	atIndices   []int
}

func (s *countingSession) ID() string                { return "test-session" }
func (s *countingSession) AppName() string           { return "test-app" }
func (s *countingSession) UserID() string            { return "test-user" }
func (s *countingSession) State() session.State      { return nil }
func (s *countingSession) LastUpdateTime() time.Time { return time.Time{} }

func (s *countingSession) Events() session.Events {
	s.eventsCalls++
	return s
}

func (s *countingSession) All() iter.Seq[*session.Event] {
	s.allCalls++
	return slices.Values(s.events)
}

func (s *countingSession) Len() int {
	s.lenCalls++
	return len(s.events)
}

func (s *countingSession) At(i int) *session.Event {
	s.atIndices = append(s.atIndices, i)
	return s.events[i]
}

func (s *countingSession) assertAccess(t *testing.T, wantAt []int) {
	t.Helper()
	if s.eventsCalls != 1 {
		t.Errorf("Events() calls = %d, want 1", s.eventsCalls)
	}
	if s.lenCalls != 1 {
		t.Errorf("Len() calls = %d, want 1", s.lenCalls)
	}
	if s.allCalls != 0 {
		t.Errorf("All() calls = %d, want 0", s.allCalls)
	}
	if !slices.Equal(s.atIndices, wantAt) {
		t.Errorf("At() indices = %v, want %v", s.atIndices, wantAt)
	}
}

func newProbeContext(tb testing.TB, sess session.Session, branch string) agent.InvocationContext {
	tb.Helper()
	base, err := agent.New(agent.Config{Name: "agent"})
	if err != nil {
		tb.Fatalf("agent.New() error = %v", err)
	}
	return icontext.NewInvocationContext(tb.Context(), icontext.InvocationContextParams{
		Agent:   &mockLLMAgent{Agent: base, s: &State{}},
		Session: sess,
		Branch:  branch,
	})
}

func userFunctionResponseEvent(branch, id, name string, resp map[string]any) *session.Event {
	return &session.Event{
		Author: "user",
		Branch: branch,
		LLMResponse: model.LLMResponse{
			Content: &genai.Content{
				Role: genai.RoleUser,
				Parts: []*genai.Part{{
					FunctionResponse: &genai.FunctionResponse{
						ID:       id,
						Name:     name,
						Response: resp,
					},
				}},
			},
		},
	}
}

func TestAuthPreprocessorProbe(t *testing.T) {
	const credID = "cred-1"
	credentialAnswer := func(branch string) *session.Event {
		return userFunctionResponseEvent(branch, credID, toolauth.RequestCredentialFunctionCallName, map[string]any{})
	}
	agentText := func(branch string) *session.Event {
		return &session.Event{
			Author:      "agent",
			Branch:      branch,
			LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("ok", genai.RoleModel)},
		}
	}

	tests := []struct {
		name   string
		branch string
		events []*session.Event
		wantAt []int
	}{
		{
			name: "EmptySession",
		},
		{
			name: "FastPathStopsAtTail/NonCredentialFunctionResponse",
			events: append(
				benchEvents(98, "agent"),
				credentialAnswer(""),
				userFunctionResponseEvent("", credID, "other_tool", map[string]any{"ok": true}),
			),
			wantAt: []int{99},
		},
		{
			name: "FastPathStopsAtTail/TrailingNonUserText",
			events: append(
				benchEvents(98, "agent"),
				credentialAnswer(""),
				agentText(""),
			),
			wantAt: []int{99},
		},
		{
			name: "TrailingNilContentSkipped",
			events: []*session.Event{
				credentialAnswer(""),
				{Author: "user"},
				{Author: "agent"},
			},
			wantAt: []int{2, 1, 0, 0, 1, 2},
		},
		{
			name:   "BranchFiltering",
			branch: "parent.a",
			events: []*session.Event{
				{
					// Same author and call ID as the answered request so
					// issuedCredentialRequests attempts to decode it and fails
					// if the slow path drops the branch filter.
					Author: "agent",
					Branch: "parent.b",
					LLMResponse: model.LLMResponse{
						Content: &genai.Content{
							Role: genai.RoleModel,
							Parts: []*genai.Part{{
								FunctionCall: &genai.FunctionCall{
									ID:   credID,
									Name: toolauth.RequestCredentialFunctionCallName,
									Args: map[string]any{"functionCallId": 123},
								},
							}},
						},
					},
				},
				credentialAnswer("parent.a"),
				agentText("parent.b"),
			},
			wantAt: []int{2, 1, 0, 1, 2},
		},
		{
			name:   "OutOfBranchAnswerIgnored",
			branch: "parent.a",
			events: []*session.Event{credentialAnswer("parent.b")},
			wantAt: []int{0},
		},
		{
			name:   "IndexZeroSingleSnapshot",
			events: []*session.Event{credentialAnswer("")},
			wantAt: []int{0, 0},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			sess := &countingSession{events: tc.events}
			ctx := newProbeContext(t, sess, tc.branch)

			gotEvents := 0
			for _, err := range authPreprocessor(ctx, &model.LLMRequest{}, &Flow{}) {
				if err != nil {
					t.Errorf("authPreprocessor() unexpected error: %v", err)
					break
				}
				gotEvents++
			}
			if gotEvents != 0 {
				t.Errorf("authPreprocessor() got %d events, want 0", gotEvents)
			}
			sess.assertAccess(t, tc.wantAt)
		})
	}
}
