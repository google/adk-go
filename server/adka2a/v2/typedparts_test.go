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

package adka2a

import (
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"
)

// typedDataPart returns an A2A data part holding data, with meta as its
// metadata.
func typedDataPart(data, meta map[string]any) *a2a.Part {
	p := a2a.NewDataPart(data)
	p.Metadata = meta
	return p
}

// toGenAIOne converts one A2A part with ToGenAIParts and fails the test
// unless it gives exactly one part.
func toGenAIOne(t *testing.T, part *a2a.Part) *genai.Part {
	t.Helper()
	got, err := ToGenAIParts([]*a2a.Part{part})
	if err != nil {
		t.Fatalf("ToGenAIParts() error = %v, want nil", err)
	}
	if len(got) != 1 {
		t.Fatalf("ToGenAIParts() returned %d parts, want 1", len(got))
	}
	return got[0]
}

// toA2AOne converts one genai part with ToA2AParts and fails the test
// unless it gives exactly one part.
func toA2AOne(t *testing.T, part *genai.Part, longRunningToolIDs []string) *a2a.Part {
	t.Helper()
	got, err := ToA2AParts([]*genai.Part{part}, longRunningToolIDs)
	if err != nil {
		t.Fatalf("ToA2AParts() error = %v, want nil", err)
	}
	if len(got) != 1 {
		t.Fatalf("ToA2AParts() returned %d parts, want 1", len(got))
	}
	return got[0]
}

func TestToGenAIParts_FunctionCallSnakeCase(t *testing.T) {
	part := typedDataPart(map[string]any{
		"id":            "c1",
		"name":          "f",
		"will_continue": true,
		"args":          map[string]any{"will_continue": "keep", "tool_type": "keep"},
		"partial_args": []any{
			map[string]any{"json_path": "$.a", "string_value": "s", "number_value": 1.5, "will_continue": false},
		},
	}, map[string]any{"adk_type": "function_call"})

	got := toGenAIOne(t, part)

	want := &genai.FunctionCall{
		ID:           "c1",
		Name:         "f",
		WillContinue: new(true),
		Args:         map[string]any{"will_continue": "keep", "tool_type": "keep"},
		PartialArgs: []*genai.PartialArg{
			{JsonPath: "$.a", StringValue: "s", NumberValue: new(1.5), WillContinue: new(false)},
		},
	}
	if diff := cmp.Diff(want, got.FunctionCall); diff != "" {
		t.Errorf("ToGenAIParts() FunctionCall mismatch (-want +got):\n%s", diff)
	}
}

func TestToGenAIParts_FunctionResponseSnakeCase(t *testing.T) {
	testCases := []struct {
		name string
		data map[string]any
		want *genai.FunctionResponse
	}{
		{
			name: "nested snake_case keys",
			data: map[string]any{
				"name":          "f",
				"will_continue": true,
				"response":      map[string]any{"tool_type": "keep"},
				"parts": []any{
					map[string]any{"inline_data": map[string]any{"mime_type": "image/png", "display_name": "d", "data": "AAE="}},
					map[string]any{"file_data": map[string]any{"file_uri": "gs://b/o", "mime_type": "text/plain"}},
				},
			},
			want: &genai.FunctionResponse{
				Name:         "f",
				WillContinue: new(true),
				Response:     map[string]any{"tool_type": "keep"},
				Parts: []*genai.FunctionResponsePart{
					{InlineData: &genai.FunctionResponseBlob{MIMEType: "image/png", DisplayName: "d", Data: []byte{0, 1}}},
					{FileData: &genai.FunctionResponseFileData{FileURI: "gs://b/o", MIMEType: "text/plain"}},
				},
			},
		},
		{
			name: "URL-safe inline data",
			data: map[string]any{
				"name": "f",
				"parts": []any{
					map[string]any{"inline_data": map[string]any{"mime_type": "image/png", "data": "-__-"}},
				},
			},
			want: &genai.FunctionResponse{
				Name: "f",
				Parts: []*genai.FunctionResponsePart{
					{InlineData: &genai.FunctionResponseBlob{MIMEType: "image/png", Data: []byte{0xfb, 0xff, 0xfe}}},
				},
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := toGenAIOne(t, typedDataPart(tc.data, map[string]any{"adk_type": "function_response"}))

			if diff := cmp.Diff(tc.want, got.FunctionResponse); diff != "" {
				t.Errorf("ToGenAIParts() FunctionResponse mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIParts_UserDataKeysUntouched(t *testing.T) {
	part := typedDataPart(map[string]any{
		"name":          "f",
		"will_continue": true,
		"args":          map[string]any{"some_key": map[string]any{"inner_key": 1}},
	}, map[string]any{"adk_type": "function_call"})

	got := toGenAIOne(t, part)

	want := &genai.FunctionCall{
		Name:         "f",
		WillContinue: new(true),
		Args:         map[string]any{"some_key": map[string]any{"inner_key": float64(1)}},
	}
	if diff := cmp.Diff(want, got.FunctionCall); diff != "" {
		t.Errorf("ToGenAIParts() FunctionCall mismatch (-want +got):\n%s", diff)
	}
}

func TestToGenAIParts_ToolTypeCamelCase(t *testing.T) {
	part := typedDataPart(
		map[string]any{"id": "t", "toolType": "GOOGLE_SEARCH_WEB"},
		map[string]any{"adk_type": "tool_call"},
	)

	got := toGenAIOne(t, part)

	want := &genai.ToolCall{ID: "t", ToolType: genai.ToolTypeGoogleSearchWeb}
	if diff := cmp.Diff(want, got.ToolCall); diff != "" {
		t.Errorf("ToGenAIParts() ToolCall mismatch (-want +got):\n%s", diff)
	}
}

func TestToA2AParts_PartMetadataMerge(t *testing.T) {
	part := &genai.Part{
		FunctionCall: &genai.FunctionCall{Name: "f"},
		PartMetadata: map[string]any{"adk_type": "text", "k": "v"},
	}

	got := toA2AOne(t, part, nil)

	want := typedDataPart(
		map[string]any{"name": "f"},
		map[string]any{"adk_type": "text", "k": "v", "adk_is_long_running": false},
	)
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ToA2AParts() mismatch (-want +got):\n%s", diff)
	}
}

func TestToA2AParts_ThoughtSignatureWrittenPerKind(t *testing.T) {
	sig := []byte("sig!")
	testCases := []struct {
		name     string
		part     *genai.Part
		wantType string
		wantSig  string
	}{
		{
			name:     "function call",
			part:     &genai.Part{FunctionCall: &genai.FunctionCall{Name: "f"}, ThoughtSignature: []byte{0xfb, 0xff, 0xfe}},
			wantType: "function_call",
			wantSig:  "+//+",
		},
		{
			name:     "function response",
			part:     &genai.Part{FunctionResponse: &genai.FunctionResponse{Name: "f"}, ThoughtSignature: sig},
			wantType: "function_response",
			wantSig:  "c2lnIQ==",
		},
		{
			name:     "code execution result",
			part:     &genai.Part{CodeExecutionResult: &genai.CodeExecutionResult{Outcome: genai.OutcomeOK}, ThoughtSignature: sig},
			wantType: "code_execution_result",
			wantSig:  "c2lnIQ==",
		},
		{
			name:     "executable code",
			part:     &genai.Part{ExecutableCode: &genai.ExecutableCode{Code: "print(1)"}, ThoughtSignature: sig},
			wantType: "executable_code",
			wantSig:  "c2lnIQ==",
		},
		{
			name:     "tool call",
			part:     &genai.Part{ToolCall: &genai.ToolCall{ID: "t"}, ThoughtSignature: sig},
			wantType: "tool_call",
			wantSig:  "c2lnIQ==",
		},
		{
			name:     "tool response",
			part:     &genai.Part{ToolResponse: &genai.ToolResponse{ID: "t"}, ThoughtSignature: sig},
			wantType: "tool_response",
			wantSig:  "c2lnIQ==",
		},
		{
			// Any non-nil signature is written, an empty one too.
			name:     "empty signature",
			part:     &genai.Part{FunctionCall: &genai.FunctionCall{Name: "f"}, ThoughtSignature: []byte{}},
			wantType: "function_call",
			wantSig:  "",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := toA2AOne(t, tc.part, nil)

			if typ := got.Meta()["adk_type"]; typ != tc.wantType {
				t.Errorf("ToA2AParts() adk_type = %v, want %q", typ, tc.wantType)
			}
			if s := got.Meta()["adk_thought_signature"]; s != tc.wantSig {
				t.Errorf("ToA2AParts() adk_thought_signature = %v, want %q", s, tc.wantSig)
			}
		})
	}
}

func TestToGenAIParts_CodeExecutionSignature(t *testing.T) {
	testCases := []struct {
		name string
		part *a2a.Part
		want *genai.Part
	}{
		{
			name: "code execution result",
			part: typedDataPart(
				map[string]any{"outcome": "OUTCOME_OK", "output": "o"},
				map[string]any{"adk_type": "code_execution_result", "adk_thought_signature": "c2lnIQ=="},
			),
			want: &genai.Part{
				CodeExecutionResult: &genai.CodeExecutionResult{Outcome: genai.OutcomeOK, Output: "o"},
				ThoughtSignature:    []byte("sig!"),
			},
		},
		{
			name: "executable code",
			part: typedDataPart(
				map[string]any{"code": "print(1)", "language": string(genai.LanguagePython)},
				map[string]any{"adk_type": "executable_code", "adk_thought_signature": "c2lnIQ=="},
			),
			want: &genai.Part{
				ExecutableCode:   &genai.ExecutableCode{Code: "print(1)", Language: genai.LanguagePython},
				ThoughtSignature: []byte("sig!"),
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := toGenAIOne(t, tc.part)

			if diff := cmp.Diff(tc.want, got, cmpopts.IgnoreFields(genai.Part{}, "PartMetadata")); diff != "" {
				t.Errorf("ToGenAIParts() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIParts_ThoughtSignatureNonStringValue(t *testing.T) {
	testCases := []struct {
		name  string
		value any
		want  []byte
	}{
		{name: "empty string", value: "", want: []byte{}},
		{name: "bytes", value: []byte("raw"), want: []byte("raw")},
		{name: "number", value: 42, want: nil},
		{name: "bool", value: true, want: nil},
		{name: "nil", value: nil, want: nil},
		{name: "map", value: map[string]any{}, want: nil},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			part := typedDataPart(
				map[string]any{"name": "f"},
				map[string]any{"adk_type": "function_call", "adk_thought_signature": tc.value},
			)

			got := toGenAIOne(t, part)

			if diff := cmp.Diff(tc.want, got.ThoughtSignature); diff != "" {
				t.Errorf("ToGenAIParts() ThoughtSignature mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(&genai.FunctionCall{Name: "f"}, got.FunctionCall); diff != "" {
				t.Errorf("ToGenAIParts() FunctionCall mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIParts_VertexModeDropsTypedPartMetadata(t *testing.T) {
	sig := []byte("sig!")
	testCases := []struct {
		name string
		kind string
		data map[string]any
		want *genai.Part
	}{
		{
			name: "function call",
			kind: "function_call",
			data: map[string]any{"name": "f"},
			want: &genai.Part{FunctionCall: &genai.FunctionCall{Name: "f"}, ThoughtSignature: sig},
		},
		{
			name: "function response",
			kind: "function_response",
			data: map[string]any{"name": "f", "response": map[string]any{"r": 1}},
			want: &genai.Part{
				FunctionResponse: &genai.FunctionResponse{Name: "f", Response: map[string]any{"r": float64(1)}},
				ThoughtSignature: sig,
			},
		},
		{
			name: "tool call",
			kind: "tool_call",
			data: map[string]any{"id": "t", "tool_type": "GOOGLE_SEARCH_WEB"},
			want: &genai.Part{ToolCall: &genai.ToolCall{ID: "t", ToolType: genai.ToolTypeGoogleSearchWeb}, ThoughtSignature: sig},
		},
		{
			name: "tool response",
			kind: "tool_response",
			data: map[string]any{"id": "t", "toolType": "GOOGLE_SEARCH_WEB"},
			want: &genai.Part{ToolResponse: &genai.ToolResponse{ID: "t", ToolType: genai.ToolTypeGoogleSearchWeb}, ThoughtSignature: sig},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			part := typedDataPart(tc.data, map[string]any{
				"adk_type":              tc.kind,
				"adk_thought_signature": "c2lnIQ==",
				"custom":                "v",
			})

			got := toGenAIOne(t, part)

			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("ToGenAIParts() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToA2AParts_VertexModeKeepsPartMetadata(t *testing.T) {
	part := &genai.Part{
		FunctionCall: &genai.FunctionCall{Name: "f"},
		PartMetadata: map[string]any{"k": "v"},
	}

	got := toA2AOne(t, part, nil)

	want := map[string]any{"k": "v", "adk_type": "function_call", "adk_is_long_running": false}
	if diff := cmp.Diff(want, got.Meta()); diff != "" {
		t.Errorf("ToA2AParts() metadata mismatch (-want +got):\n%s", diff)
	}
}

func TestToA2AParts_EmptyArgsKept(t *testing.T) {
	testCases := []struct {
		name     string
		part     *genai.Part
		wantData map[string]any
	}{
		{
			name:     "function call with empty args",
			part:     &genai.Part{FunctionCall: &genai.FunctionCall{Name: "f", Args: map[string]any{}}},
			wantData: map[string]any{"name": "f", "args": map[string]any{}},
		},
		{
			name:     "function response with empty response",
			part:     &genai.Part{FunctionResponse: &genai.FunctionResponse{Name: "f", Response: map[string]any{}}},
			wantData: map[string]any{"name": "f", "response": map[string]any{}},
		},
		{
			name:     "tool call with empty args",
			part:     &genai.Part{ToolCall: &genai.ToolCall{ID: "t", Args: map[string]any{}}},
			wantData: map[string]any{"id": "t", "args": map[string]any{}},
		},
		{
			name:     "tool response with empty response",
			part:     &genai.Part{ToolResponse: &genai.ToolResponse{ID: "t", Response: map[string]any{}}},
			wantData: map[string]any{"id": "t", "response": map[string]any{}},
		},
		{
			name:     "function call with nil args",
			part:     &genai.Part{FunctionCall: &genai.FunctionCall{Name: "f"}},
			wantData: map[string]any{"name": "f"},
		},
		{
			name:     "function response with nil response",
			part:     &genai.Part{FunctionResponse: &genai.FunctionResponse{Name: "f"}},
			wantData: map[string]any{"name": "f"},
		},
		{
			name:     "tool call with nil args",
			part:     &genai.Part{ToolCall: &genai.ToolCall{ID: "t"}},
			wantData: map[string]any{"id": "t"},
		},
		{
			name:     "tool response with nil response",
			part:     &genai.Part{ToolResponse: &genai.ToolResponse{ID: "t"}},
			wantData: map[string]any{"id": "t"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := toA2AOne(t, tc.part, nil)

			if diff := cmp.Diff(tc.wantData, got.Data()); diff != "" {
				t.Errorf("ToA2AParts() data mismatch (-want +got):\n%s", diff)
			}
			// cmp tells a nil map from an empty one, so the read back must
			// keep a non-nil empty Args or Response and leave a nil one nil.
			back := toGenAIOne(t, got)
			if diff := cmp.Diff(tc.part, back, cmpopts.IgnoreFields(genai.Part{}, "PartMetadata")); diff != "" {
				t.Errorf("ToGenAIParts() read back mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToA2AParts_MultipleTypedFields(t *testing.T) {
	// Each row after the first sets two kinds that are adjacent in the
	// conversion order; the first one wins.
	testCases := []struct {
		name string
		part *genai.Part
		want *a2a.Part
	}{
		{
			name: "function call and tool call",
			part: &genai.Part{
				FunctionCall: &genai.FunctionCall{Name: "f"},
				ToolCall:     &genai.ToolCall{ID: "t"},
			},
			want: typedDataPart(
				map[string]any{"name": "f"},
				map[string]any{"adk_type": "function_call", "adk_is_long_running": false},
			),
		},
		{
			name: "function call and function response",
			part: &genai.Part{
				FunctionCall:     &genai.FunctionCall{Name: "f"},
				FunctionResponse: &genai.FunctionResponse{Name: "r"},
			},
			want: typedDataPart(
				map[string]any{"name": "f"},
				map[string]any{"adk_type": "function_call", "adk_is_long_running": false},
			),
		},
		{
			name: "function response and code execution result",
			part: &genai.Part{
				FunctionResponse:    &genai.FunctionResponse{Name: "r"},
				CodeExecutionResult: &genai.CodeExecutionResult{Outcome: genai.OutcomeOK},
			},
			want: typedDataPart(
				map[string]any{"name": "r"},
				map[string]any{"adk_type": "function_response"},
			),
		},
		{
			name: "code execution result and executable code",
			part: &genai.Part{
				CodeExecutionResult: &genai.CodeExecutionResult{Outcome: genai.OutcomeOK},
				ExecutableCode:      &genai.ExecutableCode{Code: "print(1)"},
			},
			want: typedDataPart(
				map[string]any{"outcome": "OUTCOME_OK"},
				map[string]any{"adk_type": "code_execution_result"},
			),
		},
		{
			name: "executable code and tool call",
			part: &genai.Part{
				ExecutableCode: &genai.ExecutableCode{Code: "print(1)"},
				ToolCall:       &genai.ToolCall{ID: "t"},
			},
			want: typedDataPart(
				map[string]any{"code": "print(1)"},
				map[string]any{"adk_type": "executable_code"},
			),
		},
		{
			name: "tool call and tool response",
			part: &genai.Part{
				ToolCall:     &genai.ToolCall{ID: "c"},
				ToolResponse: &genai.ToolResponse{ID: "r"},
			},
			want: typedDataPart(
				map[string]any{"id": "c"},
				map[string]any{"adk_type": "tool_call"},
			),
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ToA2AParts([]*genai.Part{tc.part}, nil)
			if err != nil {
				t.Fatalf("ToA2AParts() error = %v, want nil", err)
			}

			if diff := cmp.Diff([]*a2a.Part{tc.want}, got); diff != "" {
				t.Errorf("ToA2AParts() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToA2AParts_InvalidJSON(t *testing.T) {
	part := &genai.Part{FunctionCall: &genai.FunctionCall{Name: "f", Args: map[string]any{"c": make(chan int)}}}

	got, err := ToA2AParts([]*genai.Part{part}, nil)

	if err == nil || !strings.Contains(err.Error(), "encode function_call data part") {
		t.Errorf("ToA2AParts() error = %v, want an error containing %q", err, "encode function_call data part")
	}
	if got != nil {
		t.Errorf("ToA2AParts() = %v, want nil", got)
	}
}

func TestToGenAIParts_WrongType(t *testing.T) {
	part := typedDataPart(map[string]any{"name": "f", "args": "payload-secret"}, map[string]any{"adk_type": "function_call"})

	got, err := ToGenAIParts([]*a2a.Part{part})

	if err == nil || !strings.Contains(err.Error(), "decode function_call data part") {
		t.Errorf("ToGenAIParts() error = %v, want an error containing %q", err, "decode function_call data part")
	}
	if err != nil && strings.Contains(err.Error(), "payload-secret") {
		t.Errorf("ToGenAIParts() error = %v, want no payload value in it", err)
	}
	if got != nil {
		t.Errorf("ToGenAIParts() = %v, want nil", got)
	}
}

// TestToGenAIParts_StrictThoughtSignature_F3 checks that adk_thought_signature
// is decoded as strict standard base64: a signature with a character outside
// the standard alphabet leaves ThoughtSignature nil, and the part still
// converts.
func TestToGenAIParts_StrictThoughtSignature_F3(t *testing.T) {
	testCases := []struct {
		name string
		sig  string
	}{
		// Lenient decoding gives "abc"; Go's DecodeString returns the same
		// partial result together with its error.
		{name: "character outside the alphabet", sig: "YWJj!"},
		// The URL-safe encoding of fb ff fe 01 02.
		{name: "URL-safe alphabet", sig: "-__-AQI="},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			part := typedDataPart(
				map[string]any{"name": "f"},
				map[string]any{"adk_type": "function_call", "adk_thought_signature": tc.sig},
			)

			got := toGenAIOne(t, part)

			if got.ThoughtSignature != nil {
				t.Errorf("ToGenAIParts() ThoughtSignature = %v, want nil", got.ThoughtSignature)
			}
			if diff := cmp.Diff(&genai.FunctionCall{Name: "f"}, got.FunctionCall); diff != "" {
				t.Errorf("ToGenAIParts() FunctionCall mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestToGenAIParts_UnknownPayloadFields_F5 checks that a typed payload with a
// field the reader does not know still converts, and the unknown field is
// ignored.
func TestToGenAIParts_UnknownPayloadFields_F5(t *testing.T) {
	part := typedDataPart(map[string]any{"name": "f", "extra": 1}, map[string]any{"adk_type": "function_call"})

	got := toGenAIOne(t, part)

	if diff := cmp.Diff(&genai.FunctionCall{Name: "f"}, got.FunctionCall); diff != "" {
		t.Errorf("ToGenAIParts() FunctionCall mismatch (-want +got):\n%s", diff)
	}
}

// TestToGenAIParts_BothKeySpellings_F5 is the part-level test for a payload
// holding one field in both spellings: the part converts and keeps the
// camelCase value.
func TestToGenAIParts_BothKeySpellings_F5(t *testing.T) {
	part := typedDataPart(
		map[string]any{"id": "t", "tool_type": "URL_CONTEXT", "toolType": "GOOGLE_SEARCH_WEB"},
		map[string]any{"adk_type": "tool_call"},
	)

	got := toGenAIOne(t, part)

	want := &genai.ToolCall{ID: "t", ToolType: genai.ToolTypeGoogleSearchWeb}
	if diff := cmp.Diff(want, got.ToolCall); diff != "" {
		t.Errorf("ToGenAIParts() ToolCall mismatch (-want +got):\n%s", diff)
	}
}
