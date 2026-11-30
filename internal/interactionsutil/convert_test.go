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

package interactionsutil_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"
	"google.golang.org/genai/interactions/models/interactions"

	"google.golang.org/adk/v2/internal/interactionsutil"
)

func marshalStepsJSON(t *testing.T, steps []interactions.Step) string {
	t.Helper()
	in := interactions.NewInteractionsInput(steps)
	raw, err := json.Marshal(in)
	if err != nil {
		t.Fatalf("json.Marshal(NewInteractionsInput(steps)) failed: %v", err)
	}
	var compact any
	if err := json.Unmarshal(raw, &compact); err != nil {
		t.Fatalf("json.Unmarshal(raw) failed: %v", err)
	}
	canonical, err := json.Marshal(compact)
	if err != nil {
		t.Fatalf("json.Marshal(compact) failed: %v", err)
	}
	return string(canonical)
}

// Empty-slice invariant (input: []), skipping empty/nil parts, role mapping,
// part ordering, and ConvertContentsToSteps aggregation.
func TestConvertContentToSteps_EmptyAndRoleMapping(t *testing.T) {
	tests := []struct {
		name     string
		content  *genai.Content
		wantJSON string
	}{
		{
			name:     "nil content marshals as empty JSON array",
			content:  nil,
			wantJSON: `[]`,
		},
		{
			name:     "empty content marshals as empty JSON array",
			content:  &genai.Content{},
			wantJSON: `[]`,
		},
		{
			name:     "nil and zero parts are skipped",
			content:  &genai.Content{Parts: []*genai.Part{nil, {}}},
			wantJSON: `[]`,
		},
		{
			name:     "empty role defaults to user_input",
			content:  &genai.Content{Parts: []*genai.Part{{Text: "hi"}}},
			wantJSON: `[{"content":[{"text":"hi","type":"text"}],"type":"user_input"}]`,
		},
		{
			name:     "explicit user role maps to user_input in part order",
			content:  &genai.Content{Role: "user", Parts: []*genai.Part{{Text: "first"}, nil, {}, {Text: "second"}}},
			wantJSON: `[{"content":[{"text":"first","type":"text"}],"type":"user_input"},{"content":[{"text":"second","type":"text"}],"type":"user_input"}]`,
		},
		{
			name:     "model role maps to model_output",
			content:  &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "ok"}}},
			wantJSON: `[{"content":[{"text":"ok","type":"text"}],"type":"model_output"}]`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			steps, err := interactionsutil.ConvertContentToSteps(tc.content)
			if err != nil {
				t.Fatalf("ConvertContentToSteps() unexpected error = %v", err)
			}
			if steps == nil {
				t.Fatal("ConvertContentToSteps() returned nil slice, want non-nil []interactions.Step")
			}
			if got := marshalStepsJSON(t, steps); got != tc.wantJSON {
				t.Errorf("ConvertContentToSteps() JSON = %s, want %s", got, tc.wantJSON)
			}
		})
	}

	t.Run("ConvertContentsToSteps empty and multi-turn", func(t *testing.T) {
		emptySteps, err := interactionsutil.ConvertContentsToSteps(nil)
		if err != nil {
			t.Fatalf("ConvertContentsToSteps(nil) unexpected error = %v", err)
		}
		if emptySteps == nil {
			t.Fatal("ConvertContentsToSteps(nil) returned nil slice, want non-nil")
		}
		if got := marshalStepsJSON(t, emptySteps); got != `[]` {
			t.Errorf("ConvertContentsToSteps(nil) JSON = %s, want []", got)
		}

		multiSteps, err := interactionsutil.ConvertContentsToSteps([]*genai.Content{
			{Role: "user", Parts: []*genai.Part{{Text: "q"}}},
			nil,
			{Role: "model", Parts: []*genai.Part{{Text: "a"}}},
		})
		if err != nil {
			t.Fatalf("ConvertContentsToSteps(multi) unexpected error = %v", err)
		}
		wantMulti := `[{"content":[{"text":"q","type":"text"}],"type":"user_input"},{"content":[{"text":"a","type":"text"}],"type":"model_output"}]`
		if got := marshalStepsJSON(t, multiSteps); got != wantMulti {
			t.Errorf("ConvertContentsToSteps(multi) JSON = %s, want %s", got, wantMulti)
		}
	})
}

// InlineData base64 encoding and FileData URI mapping across image/, audio/,
// video/, and fallback document MIME prefixes under user and model roles.
func TestConvertContentToSteps_MediaParts(t *testing.T) {
	tests := []struct {
		name     string
		content  *genai.Content
		wantJSON string
	}{
		{
			name: "inline image/png",
			content: &genai.Content{Parts: []*genai.Part{
				{InlineData: &genai.Blob{Data: []byte("img"), MIMEType: "image/png"}},
			}},
			wantJSON: `[{"content":[{"data":"aW1n","mime_type":"image/png","type":"image"}],"type":"user_input"}]`,
		},
		{
			name: "inline audio/mp3",
			content: &genai.Content{Parts: []*genai.Part{
				{InlineData: &genai.Blob{Data: []byte("aud"), MIMEType: "audio/mp3"}},
			}},
			wantJSON: `[{"content":[{"data":"YXVk","mime_type":"audio/mp3","type":"audio"}],"type":"user_input"}]`,
		},
		{
			name: "inline video/mp4",
			content: &genai.Content{Parts: []*genai.Part{
				{InlineData: &genai.Blob{Data: []byte("vid"), MIMEType: "video/mp4"}},
			}},
			wantJSON: `[{"content":[{"data":"dmlk","mime_type":"video/mp4","type":"video"}],"type":"user_input"}]`,
		},
		{
			name: "inline document fallback with empty mime_type",
			content: &genai.Content{Parts: []*genai.Part{
				{InlineData: &genai.Blob{Data: []byte("doc"), MIMEType: ""}},
			}},
			wantJSON: `[{"content":[{"data":"ZG9j","mime_type":"","type":"document"}],"type":"user_input"}]`,
		},
		{
			name: "file_data image/jpeg",
			content: &genai.Content{Parts: []*genai.Part{
				{FileData: &genai.FileData{FileURI: "gs://b/i.jpg", MIMEType: "image/jpeg"}},
			}},
			wantJSON: `[{"content":[{"mime_type":"image/jpeg","type":"image","uri":"gs://b/i.jpg"}],"type":"user_input"}]`,
		},
		{
			name: "file_data audio/wav",
			content: &genai.Content{Parts: []*genai.Part{
				{FileData: &genai.FileData{FileURI: "gs://b/a.wav", MIMEType: "audio/wav"}},
			}},
			wantJSON: `[{"content":[{"mime_type":"audio/wav","type":"audio","uri":"gs://b/a.wav"}],"type":"user_input"}]`,
		},
		{
			name: "file_data video/mp4",
			content: &genai.Content{Parts: []*genai.Part{
				{FileData: &genai.FileData{FileURI: "gs://b/v.mp4", MIMEType: "video/mp4"}},
			}},
			wantJSON: `[{"content":[{"mime_type":"video/mp4","type":"video","uri":"gs://b/v.mp4"}],"type":"user_input"}]`,
		},
		{
			name: "file_data application/pdf with model role",
			content: &genai.Content{
				Role: "model",
				Parts: []*genai.Part{
					{FileData: &genai.FileData{FileURI: "gs://b/f.pdf", MIMEType: "application/pdf"}},
				},
			},
			wantJSON: `[{"content":[{"mime_type":"application/pdf","type":"document","uri":"gs://b/f.pdf"}],"type":"model_output"}]`,
		},
		{
			name: "file_data empty mime_type fallback to document",
			content: &genai.Content{Parts: []*genai.Part{
				{FileData: &genai.FileData{FileURI: "gs://b/raw", MIMEType: ""}},
			}},
			wantJSON: `[{"content":[{"mime_type":"","type":"document","uri":"gs://b/raw"}],"type":"user_input"}]`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			steps, err := interactionsutil.ConvertContentToSteps(tc.content)
			if err != nil {
				t.Fatalf("ConvertContentToSteps() unexpected error = %v", err)
			}
			if got := marshalStepsJSON(t, steps); got != tc.wantJSON {
				t.Errorf("ConvertContentToSteps() JSON = %s, want %s", got, tc.wantJSON)
			}
		})
	}
}

// FunctionCall, FunctionResponse (unescaped map payload, "error" key detection,
// exact "None" for nil Response, exact {} for empty non-nil map[string]any{},
// marshal error), Thought (with/without base64 signature and Text+Thought
// precedence), ExecutableCode, and CodeExecutionResult outcomes.
func TestConvertContentToSteps_ToolThoughtAndCodeParts(t *testing.T) {
	tests := []struct {
		name     string
		part     *genai.Part
		wantJSON string
	}{
		{
			name: "function_call with nil args emits empty object and omits thought_signature",
			part: &genai.Part{
				FunctionCall:     &genai.FunctionCall{ID: "", Name: "fn", Args: nil},
				ThoughtSignature: []byte("s"),
			},
			wantJSON: `[{"arguments":{},"id":"","name":"fn","type":"function_call"}]`,
		},
		{
			name: "function_response map payload is not double-escaped and is_error is false",
			part: &genai.Part{
				FunctionResponse: &genai.FunctionResponse{
					ID:       "c1",
					Name:     "bash",
					Response: map[string]any{"stdout": `{"a":1}`},
				},
			},
			wantJSON: `[{"call_id":"c1","is_error":false,"name":"bash","result":{"stdout":"{\"a\":1}"},"type":"function_result"}]`,
		},
		{
			name: "function_response with error key sets is_error true",
			part: &genai.Part{
				FunctionResponse: &genai.FunctionResponse{
					ID:       "c2",
					Name:     "bash",
					Response: map[string]any{"error": "bad"},
				},
			},
			wantJSON: `[{"call_id":"c2","is_error":true,"name":"bash","result":{"error":"bad"},"type":"function_result"}]`,
		},
		{
			name: "function_response with nil Response emits exact string None and empty name",
			part: &genai.Part{
				FunctionResponse: &genai.FunctionResponse{
					ID:       "c3",
					Name:     "",
					Response: nil,
				},
			},
			wantJSON: `[{"call_id":"c3","is_error":false,"name":"","result":"None","type":"function_result"}]`,
		},
		{
			name: "function_response with empty non-nil map emits exact empty object",
			part: &genai.Part{
				FunctionResponse: &genai.FunctionResponse{
					ID:       "c4",
					Name:     "noop",
					Response: map[string]any{},
				},
			},
			wantJSON: `[{"call_id":"c4","is_error":false,"name":"noop","result":{},"type":"function_result"}]`,
		},
		{
			name: "function_response with nil error value still sets is_error true",
			part: &genai.Part{
				FunctionResponse: &genai.FunctionResponse{
					ID:       "c5",
					Name:     "fn",
					Response: map[string]any{"error": nil},
				},
			},
			wantJSON: `[{"call_id":"c5","is_error":true,"name":"fn","result":{"error":null},"type":"function_result"}]`,
		},
		{
			name:     "thought without signature",
			part:     &genai.Part{Thought: true},
			wantJSON: `[{"type":"thought"}]`,
		},
		{
			name:     "thought with base64 signature",
			part:     &genai.Part{Thought: true, ThoughtSignature: []byte("sig")},
			wantJSON: `[{"signature":"c2ln","type":"thought"}]`,
		},
		{
			name:     "text takes precedence over thought flag",
			part:     &genai.Part{Text: "Let me think...", Thought: true},
			wantJSON: `[{"content":[{"text":"Let me think...","type":"text"}],"type":"user_input"}]`,
		},
		{
			name: "executable_code",
			part: &genai.Part{
				ExecutableCode: &genai.ExecutableCode{Code: "echo 1", Language: "BASH"},
			},
			wantJSON: `[{"arguments":{"code":"echo 1","language":"BASH"},"id":"","type":"code_execution_call"}]`,
		},
		{
			name: "code_execution_result OUTCOME_OK sets is_error false",
			part: &genai.Part{
				CodeExecutionResult: &genai.CodeExecutionResult{Output: "7", Outcome: genai.OutcomeOK},
			},
			wantJSON: `[{"call_id":"","is_error":false,"result":"7","type":"code_execution_result"}]`,
		},
		{
			name: "code_execution_result OUTCOME_FAILED sets is_error true",
			part: &genai.Part{
				CodeExecutionResult: &genai.CodeExecutionResult{Output: "boom", Outcome: genai.OutcomeFailed},
			},
			wantJSON: `[{"call_id":"","is_error":true,"result":"boom","type":"code_execution_result"}]`,
		},
		{
			name: "code_execution_result OUTCOME_DEADLINE_EXCEEDED sets is_error true",
			part: &genai.Part{
				CodeExecutionResult: &genai.CodeExecutionResult{Output: "timeout", Outcome: genai.OutcomeDeadlineExceeded},
			},
			wantJSON: `[{"call_id":"","is_error":true,"result":"timeout","type":"code_execution_result"}]`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			steps, err := interactionsutil.ConvertContentToSteps(&genai.Content{Parts: []*genai.Part{tc.part}})
			if err != nil {
				t.Fatalf("ConvertContentToSteps() unexpected error = %v", err)
			}
			got := marshalStepsJSON(t, steps)
			if got != tc.wantJSON {
				t.Errorf("ConvertContentToSteps() JSON = %s, want %s", got, tc.wantJSON)
			}
			if tc.name == "function_response map payload is not double-escaped and is_error is false" && strings.Contains(got, `\\`) {
				t.Errorf("function_response JSON was double-escaped: %s", got)
			}
		})
	}

	t.Run("unmarshalable function_response returns error", func(t *testing.T) {
		bad := &genai.Content{
			Parts: []*genai.Part{
				{FunctionResponse: &genai.FunctionResponse{
					ID:       "c_bad",
					Name:     "fn",
					Response: map[string]any{"ch": make(chan int)},
				}},
			},
		}
		if _, err := interactionsutil.ConvertContentToSteps(bad); err == nil {
			t.Fatal("ConvertContentToSteps(unmarshalable map) error = nil, want non-nil")
		}
		if _, err := interactionsutil.ConvertContentsToSteps([]*genai.Content{bad}); err == nil {
			t.Fatal("ConvertContentsToSteps(unmarshalable map) error = nil, want non-nil")
		}
	})
}

// Converting GenerateContentConfig server-side built-in tools
// (GoogleSearch, CodeExecution, URLContext, ComputerUse) and nil/empty configs.
func TestConvertToolsConfigToInteractions(t *testing.T) {
	if got := interactionsutil.ConvertToolsConfigToInteractions(nil); len(got) != 0 {
		t.Errorf("ConvertToolsConfigToInteractions(nil) = %v, want empty", got)
	}
	if got := interactionsutil.ConvertToolsConfigToInteractions(&genai.GenerateContentConfig{}); len(got) != 0 {
		t.Errorf("ConvertToolsConfigToInteractions(empty) = %v, want empty", got)
	}

	cfg := &genai.GenerateContentConfig{
		Tools: []*genai.Tool{
			nil,
			{GoogleSearch: &genai.GoogleSearch{}},
			{CodeExecution: &genai.ToolCodeExecution{}},
			{URLContext: &genai.URLContext{}},
			{ComputerUse: &genai.ComputerUse{}},
		},
	}
	got := interactionsutil.ConvertToolsConfigToInteractions(cfg)
	raw, err := json.Marshal(got)
	if err != nil {
		t.Fatalf("json.Marshal(got) failed: %v", err)
	}
	var wire []map[string]any
	if err := json.Unmarshal(raw, &wire); err != nil {
		t.Fatalf("json.Unmarshal(raw) failed: %v", err)
	}
	want := []map[string]any{
		{"type": "google_search"},
		{"type": "code_execution"},
		{"type": "url_context"},
		{"type": "computer_use"},
	}
	if diff := cmp.Diff(want, wire); diff != "" {
		t.Errorf("ConvertToolsConfigToInteractions() mismatch (-want +got):\n%s", diff)
	}
}
