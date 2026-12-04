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
)

func TestIsTextPart(t *testing.T) {
	tests := []struct {
		name string
		part *genai.Part
		want bool
	}{
		{name: "text", part: &genai.Part{Text: "x"}, want: true},
		{name: "empty part", part: &genai.Part{}, want: true},
		{name: "empty text", part: &genai.Part{Text: ""}, want: true},
		{name: "thought only", part: &genai.Part{Thought: true}, want: true},
		{name: "thought signature only", part: &genai.Part{ThoughtSignature: []byte("s")}, want: true},
		{name: "part metadata only", part: &genai.Part{PartMetadata: map[string]any{"k": "v"}}, want: true},
		{name: "text with file", part: &genai.Part{Text: "x", FileData: &genai.FileData{FileURI: "gs://b/o"}}, want: true},
		{name: "file", part: &genai.Part{FileData: &genai.FileData{FileURI: "gs://b/o"}}, want: false},
		{name: "inline data", part: &genai.Part{InlineData: &genai.Blob{}}, want: false},
		{name: "function call", part: &genai.Part{FunctionCall: &genai.FunctionCall{}}, want: false},
		{name: "function response", part: &genai.Part{FunctionResponse: &genai.FunctionResponse{}}, want: false},
		{name: "executable code", part: &genai.Part{ExecutableCode: &genai.ExecutableCode{}}, want: false},
		{name: "code execution result", part: &genai.Part{CodeExecutionResult: &genai.CodeExecutionResult{}}, want: false},
		{name: "tool call", part: &genai.Part{ToolCall: &genai.ToolCall{}}, want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := utils.IsTextPart(tt.part); got != tt.want {
				t.Errorf("IsTextPart(%+v) = %v, want %v", tt.part, got, tt.want)
			}
		})
	}
}
