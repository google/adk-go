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

	"github.com/a2aproject/a2a-go/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/server/adka2a"
)

func TestLegacyToGenAIPart_UnconvertibleDropped(t *testing.T) {
	testCases := []struct {
		name string
		part a2a.Part
	}{
		{name: "empty file uri", part: a2a.FilePart{File: a2a.FileURI{URI: ""}}},
		{name: "nil data map", part: a2a.DataPart{}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.ToGenAIPart(tc.part)
			if err != nil {
				t.Fatalf("ToGenAIPart() error = %v, want nil", err)
			}
			if got != nil {
				t.Errorf("ToGenAIPart() = %v, want nil", got)
			}
		})
	}
}

func TestLegacyToA2APart_NilDataBlob(t *testing.T) {
	testCases := []struct {
		name    string
		part    *genai.Part
		wantErr bool
	}{
		{
			name: "nil data blob is dropped",
			part: &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png"}},
		},
		{
			name:    "nil part is an error",
			part:    nil,
			wantErr: true,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.ToA2APart(tc.part, nil)
			if (err != nil) != tc.wantErr {
				t.Errorf("ToA2APart() error = %v, want error: %t", err, tc.wantErr)
			}
			if got != nil {
				t.Errorf("ToA2APart() = %#v, want nil", got)
			}
		})
	}
}

func TestLegacyToGenAIPartsWithConfigForwardsBackend(t *testing.T) {
	testCases := []struct {
		name    string
		backend genai.Backend
		want    []*genai.Part
	}{
		{
			name:    "vertex ai",
			backend: genai.BackendVertexAI,
			want:    []*genai.Part{{Text: "t"}},
		},
		{
			name:    "gemini api",
			backend: genai.BackendGeminiAPI,
			want:    []*genai.Part{{Text: "t", PartMetadata: map[string]any{"k": "v"}}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			parts := []a2a.Part{a2a.TextPart{Text: "t", Metadata: map[string]any{"k": "v"}}}
			got, err := adka2a.ToGenAIPartsWithConfig(parts, adka2a.ToGenAIConfig{Backend: tc.backend})
			if err != nil {
				t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
			}
		})
	}
}

func TestLegacyToGenAIPartsDropsPartMetadata(t *testing.T) {
	got, err := adka2a.ToGenAIParts([]a2a.Part{a2a.TextPart{Text: "t", Metadata: map[string]any{"k": "v"}}})
	if err != nil {
		t.Fatalf("ToGenAIParts() error = %v, want nil", err)
	}
	if diff := cmp.Diff([]*genai.Part{{Text: "t"}}, got); diff != "" {
		t.Errorf("ToGenAIParts() wrong result (-want +got):\n%s", diff)
	}
}
