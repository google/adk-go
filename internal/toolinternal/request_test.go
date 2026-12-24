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

package toolinternal_test

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/model"
)

func TestFunctionResponses(t *testing.T) {
	response := func(id, name string) *genai.Part {
		return &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id, Name: name}}
	}
	responses := genai.NewContentFromParts([]*genai.Part{
		response("1", "loader"), response("2", "other"), response("3", "loader"),
	}, genai.RoleUser)
	text := genai.NewContentFromText("text", genai.RoleUser)

	tests := []struct {
		name   string
		before []*genai.Content // before the tools process the request
		now    []*genai.Content // when the loader looks for its responses
		want   []string
	}{
		{
			name: "no contents",
		},
		{
			name:   "in the last content",
			before: []*genai.Content{text, responses},
			now:    []*genai.Content{text, responses},
			want:   []string{"1", "3"},
		},
		{
			name:   "before a content that a tool appended",
			before: []*genai.Content{responses},
			now:    []*genai.Content{responses, text},
			want:   []string{"1", "3"},
		},
		{
			name:   "before a new message of the user",
			before: []*genai.Content{responses, text},
			now:    []*genai.Content{responses, text},
		},
		{
			name: "only content that a tool appended",
			now:  []*genai.Content{text},
		},
		{
			name:   "in contents that a tool put in place of the others",
			before: []*genai.Content{text},
			now:    []*genai.Content{responses},
			want:   []string{"1", "3"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := toolinternal.WithLastContent(
				icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{}),
				&model.LLMRequest{Contents: tc.before},
			)

			var got []string
			for _, r := range toolinternal.FunctionResponses(ctx, &model.LLMRequest{Contents: tc.now}, "loader") {
				got = append(got, r.ID)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("FunctionResponses() IDs mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
