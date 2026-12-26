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
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

// The flow gives each call in a model response its own ID, but a session can
// still hold two calls with one ID when its events did not come through the
// flow. A decision keyed by that ID could belong to either call.
func TestPriorToolConfirmations_SharedCallIDReusesNoDecision(t *testing.T) {
	tests := []struct {
		name     string
		dangerID string
		safeID   string
		want     map[string]*toolconfirmation.ToolConfirmation
	}{
		{
			name:     "distinct IDs reuse each call's own decision",
			dangerID: "call_1",
			safeID:   "call_2",
			want: map[string]*toolconfirmation.ToolConfirmation{
				"call_1": {Confirmed: false},
				"call_2": {Confirmed: true},
			},
		},
		{
			name:     "a shared ID reuses no decision",
			dangerID: "call_1",
			safeID:   "call_1",
			want:     nil,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			danger := &genai.FunctionCall{ID: tc.dangerID, Name: "act_op", Args: map[string]any{"arg1": "danger"}}
			safe := &genai.FunctionCall{ID: tc.safeID, Name: "act_op", Args: map[string]any{"arg1": "safe"}}
			rerun := []*genai.Part{{FunctionCall: danger}, {FunctionCall: safe}}
			confirmationRequest := func(id string, orig *genai.FunctionCall) *genai.Part {
				return &genai.Part{FunctionCall: &genai.FunctionCall{
					ID:   id,
					Name: toolconfirmation.FunctionCallName,
					Args: map[string]any{
						"originalFunctionCall": orig,
						"toolConfirmation":     toolconfirmation.ToolConfirmation{Hint: "confirm act_op"},
					},
				}}
			}
			confirmationAnswer := func(id string, confirmed bool) *genai.Part {
				return &genai.Part{FunctionResponse: &genai.FunctionResponse{
					ID:       id,
					Name:     toolconfirmation.FunctionCallName,
					Response: map[string]any{"confirmed": confirmed},
				}}
			}
			events := []*session.Event{
				{Author: "assistant", LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: rerun}}},
				{Author: "assistant", LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
					confirmationRequest("conf_danger", danger),
					confirmationRequest("conf_safe", safe),
				}}}},
				{Author: "user", LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
					confirmationAnswer("conf_danger", false),
					confirmationAnswer("conf_safe", true),
				}}}},
			}

			got := priorToolConfirmations(events, 0, "assistant", rerun)

			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("priorToolConfirmations() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
