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

package adka2a_test

import (
	"testing"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
)

func TestToA2APartsMergesPartMetadata(t *testing.T) {
	inlineVideo := func(partMetadata map[string]any) *genai.Part {
		return &genai.Part{
			InlineData:    &genai.Blob{Data: []byte{1}, MIMEType: "video/mp4"},
			VideoMetadata: &genai.VideoMetadata{StartOffset: 10 * time.Second, EndOffset: 25 * time.Second, FPS: new(2.0)},
			PartMetadata:  partMetadata,
		}
	}

	testCases := []struct {
		name string
		part *genai.Part
		want map[string]any
	}{
		{
			name: "caller key beside the thought key",
			part: &genai.Part{Text: "t", Thought: true, PartMetadata: map[string]any{"caller": "x"}},
			want: map[string]any{"adk_thought": true, "caller": "x"},
		},
		{
			name: "caller thought key wins",
			part: &genai.Part{Text: "t", Thought: true, PartMetadata: map[string]any{"adk_thought": false}},
			want: map[string]any{"adk_thought": false},
		},
		{
			name: "file data part",
			part: &genai.Part{
				FileData:     &genai.FileData{FileURI: "gs://b/f.pdf", MIMEType: "application/pdf"},
				PartMetadata: map[string]any{"k": "v"},
			},
			want: map[string]any{"k": "v"},
		},
		{
			name: "inline data part with video metadata",
			part: inlineVideo(map[string]any{"k": "v"}),
			want: map[string]any{
				"adk_video_metadata": map[string]any{"startOffset": "10s", "endOffset": "25s", "fps": 2.0},
				"k":                  "v",
			},
		},
		{
			name: "caller media key wins",
			part: inlineVideo(map[string]any{"adk_video_metadata": "caller"}),
			want: map[string]any{"adk_video_metadata": "caller"},
		},
		{
			name: "no metadata gives nil",
			part: &genai.Part{Text: "t"},
			want: nil,
		},
		{
			name: "function call merges caller metadata",
			part: &genai.Part{
				FunctionCall: &genai.FunctionCall{ID: "c1", Name: "fn"},
				PartMetadata: map[string]any{"caller": "x"},
			},
			want: map[string]any{
				"adk_type":            "function_call",
				"adk_is_long_running": false,
				"caller":              "x",
			},
		},
		{
			name: "function response merges caller metadata",
			part: &genai.Part{
				FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "fn", Response: map[string]any{"ok": true}},
				PartMetadata:     map[string]any{"caller": "x"},
			},
			want: map[string]any{
				"adk_type": "function_response",
				"caller":   "x",
			},
		},
		{
			name: "executable code merges caller metadata",
			part: &genai.Part{
				ExecutableCode: &genai.ExecutableCode{Code: "print(1)", Language: genai.LanguagePython},
				PartMetadata:   map[string]any{"caller": "x"},
			},
			want: map[string]any{
				"adk_type": "executable_code",
				"caller":   "x",
			},
		},
		{
			name: "code execution result merges caller metadata",
			part: &genai.Part{
				CodeExecutionResult: &genai.CodeExecutionResult{Outcome: genai.OutcomeOK, Output: "1"},
				PartMetadata:        map[string]any{"caller": "x"},
			},
			want: map[string]any{
				"adk_type": "code_execution_result",
				"caller":   "x",
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.ToA2AParts([]*genai.Part{tc.part}, nil)
			if err != nil {
				t.Fatalf("ToA2AParts() error = %v, want nil", err)
			}
			if len(got) != 1 {
				t.Fatalf("ToA2AParts() returned %d parts, want 1", len(got))
			}
			if diff := cmp.Diff(tc.want, got[0].Metadata); diff != "" {
				t.Errorf("ToA2AParts() Metadata wrong (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIPartsEmptyMetadataGivesNil(t *testing.T) {
	testCases := []struct {
		name string
		part *a2a.Part
	}{
		{name: "text", part: a2a.NewTextPart("t")},
		{name: "file uri", part: a2a.NewFileURLPart("gs://b/f.pdf", "application/pdf")},
		{name: "raw bytes", part: a2a.NewRawPart([]byte{1})},
		{name: "data", part: a2a.NewDataPart(map[string]any{"a": 1.0})},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			tc.part.Metadata = map[string]any{}

			got, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{tc.part}, adka2a.ToGenAIConfig{Backend: genai.BackendGeminiAPI})
			if err != nil {
				t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
			}
			if len(got) != 1 {
				t.Fatalf("ToGenAIPartsWithConfig() returned %d parts, want 1", len(got))
			}
			if got[0].PartMetadata != nil {
				t.Errorf("ToGenAIPartsWithConfig() PartMetadata = %#v, want nil", got[0].PartMetadata)
			}
		})
	}
}

func TestToA2APartsModifierOnlyPartIsEmptyText(t *testing.T) {
	testCases := []struct {
		name string
		part *genai.Part
		want *a2a.Part
	}{
		{
			name: "thought only",
			part: &genai.Part{Thought: true},
			want: &a2a.Part{Content: a2a.Text(""), Metadata: map[string]any{"adk_thought": true}},
		},
		{
			name: "thought signature only",
			part: &genai.Part{ThoughtSignature: []byte{1}},
			want: &a2a.Part{Content: a2a.Text("")},
		},
		{
			name: "part metadata only",
			part: &genai.Part{PartMetadata: map[string]any{"k": "v"}},
			want: &a2a.Part{Content: a2a.Text(""), Metadata: map[string]any{"k": "v"}},
		},
		{
			name: "video metadata only",
			part: &genai.Part{VideoMetadata: &genai.VideoMetadata{FPS: new(1.0)}},
			want: &a2a.Part{Content: a2a.Text("")},
		},
		{
			name: "media resolution only",
			part: &genai.Part{MediaResolution: &genai.PartMediaResolution{Level: genai.PartMediaResolutionLevelMediaResolutionLow}},
			want: &a2a.Part{Content: a2a.Text("")},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.ToA2AParts([]*genai.Part{tc.part}, nil)
			if err != nil {
				t.Fatalf("ToA2AParts() error = %v, want nil", err)
			}
			if diff := cmp.Diff([]*a2a.Part{tc.want}, got); diff != "" {
				t.Errorf("ToA2AParts() wrong result (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIPartsPartMetadataIsACopy(t *testing.T) {
	p := textPartWithMeta()

	got, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{p}, adka2a.ToGenAIConfig{Backend: genai.BackendGeminiAPI})
	if err != nil {
		t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
	}
	if len(got) != 1 {
		t.Fatalf("ToGenAIPartsWithConfig() returned %d parts, want 1", len(got))
	}
	got[0].PartMetadata["x"] = 1

	if diff := cmp.Diff(map[string]any{"k": "v"}, p.Metadata); diff != "" {
		t.Errorf("A2A part Metadata changed through the result's PartMetadata (-want +got):\n%s", diff)
	}
}

func TestToGenAIPartsStructuredDataPartMetadata(t *testing.T) {
	dataPartWithType := func(data map[string]any, adkType string) *a2a.Part {
		p := a2a.NewDataPart(data)
		p.Metadata = map[string]any{
			"adk_type": adkType,
			"caller":   "x",
		}
		return p
	}

	testCases := []struct {
		name     string
		part     *a2a.Part
		wantBase genai.Part
		wantMeta map[string]any
	}{
		{
			name:     "function call",
			part:     dataPartWithType(map[string]any{"id": "c1", "name": "fn"}, "function_call"),
			wantBase: genai.Part{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "fn"}},
			wantMeta: map[string]any{"adk_type": "function_call", "caller": "x"},
		},
		{
			name:     "function response",
			part:     dataPartWithType(map[string]any{"id": "c1", "name": "fn", "response": map[string]any{"ok": true}}, "function_response"),
			wantBase: genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "fn", Response: map[string]any{"ok": true}}},
			wantMeta: map[string]any{"adk_type": "function_response", "caller": "x"},
		},
		{
			name:     "executable code",
			part:     dataPartWithType(map[string]any{"code": "print(1)", "language": string(genai.LanguagePython)}, "executable_code"),
			wantBase: genai.Part{ExecutableCode: &genai.ExecutableCode{Code: "print(1)", Language: genai.LanguagePython}},
			wantMeta: map[string]any{"adk_type": "executable_code", "caller": "x"},
		},
		{
			name:     "code execution result",
			part:     dataPartWithType(map[string]any{"outcome": "OUTCOME_OK", "output": "1"}, "code_execution_result"),
			wantBase: genai.Part{CodeExecutionResult: &genai.CodeExecutionResult{Outcome: genai.OutcomeOK, Output: "1"}},
			wantMeta: map[string]any{"adk_type": "code_execution_result", "caller": "x"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name+"/gemini api", func(t *testing.T) {
			got, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{tc.part}, adka2a.ToGenAIConfig{Backend: genai.BackendGeminiAPI})
			if err != nil {
				t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
			}
			want := tc.wantBase
			want.PartMetadata = tc.wantMeta
			if diff := cmp.Diff([]*genai.Part{&want}, got); diff != "" {
				t.Errorf("ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
			}
		})
		t.Run(tc.name+"/vertex ai", func(t *testing.T) {
			got, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{tc.part}, adka2a.ToGenAIConfig{Backend: genai.BackendVertexAI})
			if err != nil {
				t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
			}
			want := tc.wantBase
			if diff := cmp.Diff([]*genai.Part{&want}, got); diff != "" {
				t.Errorf("ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
			}
		})
	}
}
