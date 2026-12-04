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

func textPartWithMeta() *a2a.Part {
	p := a2a.NewTextPart("t")
	p.SetMeta("k", "v")
	return p
}

func TestToGenAIPartsWithConfig_BackendVertex(t *testing.T) {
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
			name:    "enterprise",
			backend: genai.BackendEnterprise,
			want:    []*genai.Part{{Text: "t"}},
		},
		{
			name:    "unspecified",
			backend: genai.BackendUnspecified,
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
			got, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{textPartWithMeta()}, adka2a.ToGenAIConfig{Backend: tc.backend})
			if err != nil {
				t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIPartsDropsPartMetadata(t *testing.T) {
	got, err := adka2a.ToGenAIParts([]*a2a.Part{textPartWithMeta()})
	if err != nil {
		t.Fatalf("ToGenAIParts() error = %v, want nil", err)
	}
	if diff := cmp.Diff([]*genai.Part{{Text: "t"}}, got); diff != "" {
		t.Errorf("ToGenAIParts() wrong result (-want +got):\n%s", diff)
	}
}

func TestToGenAIPartsVertexKeepsMediaControlFields(t *testing.T) {
	p := a2a.NewFileURLPart("gs://b/v.mp4", "video/mp4")
	p.Metadata = map[string]any{
		"adk_video_metadata":   map[string]any{"startOffset": "10s", "endOffset": "25s", "fps": 2.0},
		"adk_media_resolution": map[string]any{"level": "MEDIA_RESOLUTION_LOW", "numTokens": 256.0},
		"caller":               "x",
	}
	want := []*genai.Part{{
		FileData:      &genai.FileData{FileURI: "gs://b/v.mp4", MIMEType: "video/mp4"},
		VideoMetadata: &genai.VideoMetadata{StartOffset: 10 * time.Second, EndOffset: 25 * time.Second, FPS: new(2.0)},
		MediaResolution: &genai.PartMediaResolution{
			Level:     genai.PartMediaResolutionLevelMediaResolutionLow,
			NumTokens: genai.Ptr[int32](256),
		},
	}}

	got, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{p}, adka2a.ToGenAIConfig{Backend: genai.BackendVertexAI})
	if err != nil {
		t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
	}
}

func TestToGenAIPartDropsPartMetadata(t *testing.T) {
	got, err := adka2a.ToGenAIPart(textPartWithMeta())
	if err != nil {
		t.Fatalf("ToGenAIPart() error = %v, want nil", err)
	}
	if diff := cmp.Diff(&genai.Part{Text: "t"}, got); diff != "" {
		t.Errorf("ToGenAIPart() wrong result (-want +got):\n%s", diff)
	}
}
