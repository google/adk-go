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

package googlellm

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

func TestLiveConnectionRecv_DuplicatePartPointerIndexFiltering(t *testing.T) {
	conn := NewLiveConnection(nil, "gemini-live-2.5-flash-preview")
	sharedPart := &genai.Part{Text: "echo"}
	thoughtPart := &genai.Part{Text: "plan", Thought: true}
	origParts := []*genai.Part{sharedPart, thoughtPart, sharedPart}

	msg := &genai.LiveServerMessage{
		ServerContent: &genai.LiveServerContent{
			ModelTurn: &genai.Content{
				Role:  genai.RoleModel,
				Parts: origParts,
			},
		},
	}

	first := conn.processServerMessage(msg)
	got := []*model.LLMResponse{first}
	for len(conn.bufferedResponses) > 0 {
		next := conn.bufferedResponses[0]
		conn.bufferedResponses = conn.bufferedResponses[1:]
		got = append(got, next)
	}

	want := []*model.LLMResponse{
		{
			Content: &genai.Content{
				Role:  genai.RoleModel,
				Parts: []*genai.Part{{Text: "echo"}},
			},
		},
		{
			Content: &genai.Content{
				Role:  genai.RoleModel,
				Parts: []*genai.Part{{Text: "plan", Thought: true}},
			},
		},
		{
			Content: &genai.Content{
				Role:  genai.RoleModel,
				Parts: []*genai.Part{{Text: "echo"}},
			},
			Partial: true,
		},
	}

	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("responses mismatch (-want +got):\n%s", diff)
	}
	if len(msg.ServerContent.ModelTurn.Parts) != 3 {
		t.Errorf("ModelTurn.Parts length mutated to %d, want 3", len(msg.ServerContent.ModelTurn.Parts))
	}
}
