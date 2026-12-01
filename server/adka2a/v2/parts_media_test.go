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

func TestToA2APartsMediaControlWireForm(t *testing.T) {
	vm := &genai.VideoMetadata{StartOffset: 10 * time.Second, EndOffset: 25 * time.Second, FPS: new(2.0)}
	mr := &genai.PartMediaResolution{Level: genai.PartMediaResolutionLevelMediaResolutionLow, NumTokens: genai.Ptr[int32](256)}
	fileData := &genai.FileData{FileURI: "gs://b/v.mp4", MIMEType: "video/mp4"}
	wantVM := map[string]any{"startOffset": "10s", "endOffset": "25s", "fps": 2.0}
	wantMR := map[string]any{"level": "MEDIA_RESOLUTION_LOW", "numTokens": 256.0}

	testCases := []struct {
		name string
		part *genai.Part
		want map[string]any
	}{
		{
			name: "file data with media resolution",
			part: &genai.Part{FileData: fileData, MediaResolution: mr},
			want: map[string]any{"adk_media_resolution": wantMR},
		},
		{
			name: "inline data with video metadata",
			part: &genai.Part{InlineData: &genai.Blob{Data: []byte{1}, MIMEType: "video/mp4"}, VideoMetadata: vm},
			want: map[string]any{"adk_video_metadata": wantVM},
		},
		{
			name: "file data with both fields",
			part: &genai.Part{FileData: fileData, VideoMetadata: vm, MediaResolution: mr},
			want: map[string]any{"adk_video_metadata": wantVM, "adk_media_resolution": wantMR},
		},
		{
			name: "text part carries no media fields",
			part: &genai.Part{Text: "t", VideoMetadata: vm},
			want: nil,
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

func TestToA2APartsVideoOffsetEncoding(t *testing.T) {
	testCases := []struct {
		name string
		vm   *genai.VideoMetadata
		want map[string]any
	}{
		{
			name: "sub-second start offset rounds to whole seconds",
			vm:   &genai.VideoMetadata{StartOffset: 1500 * time.Millisecond},
			want: map[string]any{"startOffset": "2s"},
		},
		{
			name: "end offset alone writes a zero start offset",
			vm:   &genai.VideoMetadata{EndOffset: 25 * time.Second},
			want: map[string]any{"startOffset": "0s", "endOffset": "25s"},
		},
		{
			name: "both sub-second offsets",
			vm:   &genai.VideoMetadata{StartOffset: 500 * time.Millisecond, EndOffset: 2500 * time.Millisecond},
			want: map[string]any{"startOffset": "0s", "endOffset": "2s"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			part := &genai.Part{InlineData: &genai.Blob{Data: []byte{1}, MIMEType: "video/mp4"}, VideoMetadata: tc.vm}
			got, err := adka2a.ToA2AParts([]*genai.Part{part}, nil)
			if err != nil {
				t.Fatalf("ToA2AParts() error = %v, want nil", err)
			}
			if len(got) != 1 {
				t.Fatalf("ToA2AParts() returned %d parts, want 1", len(got))
			}
			if diff := cmp.Diff(tc.want, got[0].Metadata["adk_video_metadata"]); diff != "" {
				t.Errorf("ToA2AParts() adk_video_metadata wrong (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIPartsRestoresMediaControlFields(t *testing.T) {
	fileData := &genai.FileData{FileURI: "gs://b/v.mp4", MIMEType: "video/mp4"}
	urlPart := func(meta map[string]any) *a2a.Part {
		p := a2a.NewFileURLPart("gs://b/v.mp4", "video/mp4")
		p.Metadata = meta
		return p
	}
	rawPart := func(meta map[string]any) *a2a.Part {
		p := a2a.NewRawPart([]byte{1})
		p.MediaType = "video/mp4"
		p.Metadata = meta
		return p
	}
	textPart := func(meta map[string]any) *a2a.Part {
		p := a2a.NewTextPart("t")
		p.Metadata = meta
		return p
	}

	testCases := []struct {
		name string
		part *a2a.Part
		want *genai.Part
	}{
		{
			name: "media resolution on a file uri part",
			part: urlPart(map[string]any{
				"adk_media_resolution": map[string]any{"level": "MEDIA_RESOLUTION_HIGH", "numTokens": 512},
				"caller":               "x",
			}),
			want: &genai.Part{
				FileData: fileData,
				MediaResolution: &genai.PartMediaResolution{
					Level:     genai.PartMediaResolutionLevelMediaResolutionHigh,
					NumTokens: genai.Ptr[int32](512),
				},
				PartMetadata: map[string]any{"caller": "x"},
			},
		},
		{
			name: "video metadata on a raw part leaves no metadata",
			part: rawPart(map[string]any{
				"adk_video_metadata": map[string]any{"startOffset": "1s", "endOffset": "3s", "fps": 1.5},
			}),
			want: &genai.Part{
				InlineData:    &genai.Blob{Data: []byte{1}, MIMEType: "video/mp4"},
				VideoMetadata: &genai.VideoMetadata{StartOffset: time.Second, EndOffset: 3 * time.Second, FPS: new(1.5)},
			},
		},
		{
			name: "other adk keys stay in part metadata",
			part: urlPart(map[string]any{
				"adk_video_metadata": map[string]any{"startOffset": "1s"},
				"adk_future_field":   1,
				"adk_partial":        true,
			}),
			want: &genai.Part{
				FileData:      fileData,
				VideoMetadata: &genai.VideoMetadata{StartOffset: time.Second},
				PartMetadata:  map[string]any{"adk_future_field": 1, "adk_partial": true},
			},
		},
		{
			name: "text part does not read media keys",
			part: textPart(map[string]any{"adk_video_metadata": map[string]any{"startOffset": "1s"}}),
			want: &genai.Part{
				Text:         "t",
				PartMetadata: map[string]any{"adk_video_metadata": map[string]any{"startOffset": "1s"}},
			},
		},
		{
			name: "null media value is not read",
			part: urlPart(map[string]any{"adk_video_metadata": nil, "caller": "x"}),
			want: &genai.Part{
				FileData:     fileData,
				PartMetadata: map[string]any{"adk_video_metadata": nil, "caller": "x"},
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{tc.part}, adka2a.ToGenAIConfig{Backend: genai.BackendGeminiAPI})
			if err != nil {
				t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
			}
			if diff := cmp.Diff([]*genai.Part{tc.want}, got); diff != "" {
				t.Errorf("ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIPartsMalformedMediaControlIsError(t *testing.T) {
	testCases := []struct {
		name string
		meta map[string]any
	}{
		{name: "video metadata not an object", meta: map[string]any{"adk_video_metadata": "garbage"}},
		{name: "unparsable offset", meta: map[string]any{"adk_video_metadata": map[string]any{"startOffset": "abc"}}},
		{name: "media resolution not an object", meta: map[string]any{"adk_media_resolution": "garbage"}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			p := a2a.NewFileURLPart("gs://b/v.mp4", "video/mp4")
			p.Metadata = tc.meta

			got, err := adka2a.ToGenAIParts([]*a2a.Part{p})
			if err == nil {
				t.Errorf("ToGenAIParts() error = nil, want non-nil")
			}
			if got != nil {
				t.Errorf("ToGenAIParts() = %v, want nil", got)
			}
		})
	}
}

func TestToGenAIPartsSamePartConvertsTwice(t *testing.T) {
	p := a2a.NewFileURLPart("gs://b/v.mp4", "video/mp4")
	p.Metadata = map[string]any{"adk_video_metadata": map[string]any{"startOffset": "1s"}}
	cfg := adka2a.ToGenAIConfig{Backend: genai.BackendGeminiAPI}
	want := []*genai.Part{{
		FileData:      &genai.FileData{FileURI: "gs://b/v.mp4", MIMEType: "video/mp4"},
		VideoMetadata: &genai.VideoMetadata{StartOffset: time.Second},
	}}

	first, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{p}, cfg)
	if err != nil {
		t.Fatalf("first ToGenAIPartsWithConfig() error = %v, want nil", err)
	}
	second, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{p}, cfg)
	if err != nil {
		t.Fatalf("second ToGenAIPartsWithConfig() error = %v, want nil", err)
	}

	if diff := cmp.Diff(want, first); diff != "" {
		t.Errorf("first ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(want, second); diff != "" {
		t.Errorf("second ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
	}
	wantMeta := map[string]any{"adk_video_metadata": map[string]any{"startOffset": "1s"}}
	if diff := cmp.Diff(wantMeta, p.Metadata); diff != "" {
		t.Errorf("A2A part Metadata changed by the conversion (-want +got):\n%s", diff)
	}
}
