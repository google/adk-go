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
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

func TestShouldPauseInvocation(t *testing.T) {
	callContent := func(id string) *genai.Content {
		return &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{{
				FunctionCall: &genai.FunctionCall{ID: id, Name: "wait_for_user"},
			}},
		}
	}

	tests := []struct {
		name  string
		event *session.Event
		want  bool
	}{
		{
			name:  "nil event",
			event: nil,
			want:  false,
		},
		{
			name: "empty long-running tool IDs",
			event: &session.Event{
				LLMResponse: model.LLMResponse{Content: callContent("call-1")},
			},
			want: false,
		},
		{
			name: "partial streaming event with matching long-running call",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					Partial: true,
					Content: callContent("call-1"),
				},
				LongRunningToolIDs: []string{"call-1"},
			},
			want: false,
		},
		{
			name: "non-partial event with nil content",
			event: &session.Event{
				LongRunningToolIDs: []string{"call-1"},
			},
			want: false,
		},
		{
			name: "non-partial event with non-matching function call ID",
			event: &session.Event{
				LLMResponse:        model.LLMResponse{Content: callContent("call-2")},
				LongRunningToolIDs: []string{"call-1"},
			},
			want: false,
		},
		{
			name: "non-partial event with matching long-running call",
			event: &session.Event{
				LLMResponse:        model.LLMResponse{Content: callContent("call-1")},
				LongRunningToolIDs: []string{"call-1"},
			},
			want: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := utils.ShouldPauseInvocation(tc.event); got != tc.want {
				t.Errorf("ShouldPauseInvocation() = %v, want %v", got, tc.want)
			}
		})
	}
}
