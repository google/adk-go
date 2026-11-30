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

package utils_test

import (
	"iter"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// eventList is a session.Events backed by a slice.
type eventList []*session.Event

func (l eventList) All() iter.Seq[*session.Event] {
	return func(yield func(*session.Event) bool) {
		for _, ev := range l {
			if !yield(ev) {
				return
			}
		}
	}
}

func (l eventList) Len() int                { return len(l) }
func (l eventList) At(i int) *session.Event { return l[i] }

func TestFunctionCallEvent(t *testing.T) {
	call := func(invocationID, callID string) *session.Event {
		return &session.Event{
			ID:           "call-" + invocationID,
			InvocationID: invocationID,
			Author:       "agent",
			LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{ID: callID, Name: "ask"}},
			}}},
		}
	}
	rewind := func(target string) *session.Event {
		return &session.Event{ID: "rewind-" + target, InvocationID: "rewind-" + target, Actions: session.EventActions{RewindBeforeInvocationID: target}}
	}
	answer := &genai.Content{Role: "user", Parts: []*genai.Part{
		{FunctionResponse: &genai.FunctionResponse{ID: "fc-1", Name: "ask"}},
	}}

	tests := []struct {
		name   string
		events eventList
		want   string // ID of the event found, "" for none
	}{
		{name: "call found", events: eventList{call("inv-1", "fc-1")}, want: "call-inv-1"},
		{name: "latest call wins", events: eventList{call("inv-1", "fc-1"), call("inv-2", "fc-1")}, want: "call-inv-2"},
		{name: "call removed by a rewind", events: eventList{call("inv-1", "fc-1"), rewind("inv-1")}, want: ""},
		{name: "earlier call kept when a later one is rewound", events: eventList{call("inv-1", "fc-1"), call("inv-2", "fc-1"), rewind("inv-2")}, want: "call-inv-1"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := utils.FunctionCallEvent(tc.events, answer)
			gotID := ""
			if got != nil {
				gotID = got.ID
			}
			if gotID != tc.want {
				t.Errorf("FunctionCallEvent() = event %q, want %q", gotID, tc.want)
			}
		})
	}
}
