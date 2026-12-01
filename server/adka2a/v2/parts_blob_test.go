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

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
)

func TestDataPart_WrapperShapedObjectRoundTrip(t *testing.T) {
	testCases := []struct {
		name     string
		data     map[string]any
		wantBlob string
	}{
		{
			name:     "object of wrapper shape with kind data is escaped",
			data:     map[string]any{"data": map[string]any{"foo": "bar"}, "kind": "data"},
			wantBlob: `<a2a_datapart_json>{"data":{"data":{"foo":"bar"},"kind":"data"},"kind":"data"}</a2a_datapart_json>`,
		},
		{
			name:     "object with non-object data and kind data is escaped",
			data:     map[string]any{"data": []any{1.0, 2.0}, "kind": "data"},
			wantBlob: `<a2a_datapart_json>{"data":{"data":[1,2],"kind":"data"},"kind":"data"}</a2a_datapart_json>`,
		},
		{
			name:     "data key without kind stays bare",
			data:     map[string]any{"data": map[string]any{"foo": "bar"}},
			wantBlob: `<a2a_datapart_json>{"data":{"foo":"bar"}}</a2a_datapart_json>`,
		},
		{
			name:     "data and metadata keys without kind stay bare",
			data:     map[string]any{"data": map[string]any{"items": []any{1.0}}, "metadata": map[string]any{"adk_type": "function_call"}},
			wantBlob: `<a2a_datapart_json>{"data":{"items":[1]},"metadata":{"adk_type":"function_call"}}</a2a_datapart_json>`,
		},
		{
			name:     "kind other than data stays bare",
			data:     map[string]any{"data": map[string]any{"x": 1.0}, "kind": "text"},
			wantBlob: `<a2a_datapart_json>{"data":{"x":1},"kind":"text"}</a2a_datapart_json>`,
		},
		{
			name:     "metadata not an object stays bare",
			data:     map[string]any{"data": map[string]any{"x": 1.0}, "metadata": "s", "kind": "data"},
			wantBlob: `<a2a_datapart_json>{"data":{"x":1},"kind":"data","metadata":"s"}</a2a_datapart_json>`,
		},
		{
			name:     "extra key stays bare",
			data:     map[string]any{"data": map[string]any{"x": 1.0}, "extra": 1.0, "kind": "data"},
			wantBlob: `<a2a_datapart_json>{"data":{"x":1},"extra":1,"kind":"data"}</a2a_datapart_json>`,
		},
		{
			name:     "null metadata with kind data is wrapper shape and is escaped",
			data:     map[string]any{"data": map[string]any{"x": 1.0}, "metadata": nil, "kind": "data"},
			wantBlob: `<a2a_datapart_json>{"data":{"data":{"x":1},"kind":"data","metadata":null},"kind":"data"}</a2a_datapart_json>`,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			gotGenAI, err := adka2a.ToGenAIParts([]*a2a.Part{a2a.NewDataPart(tc.data)})
			if err != nil {
				t.Fatalf("ToGenAIParts() error = %v, want nil", err)
			}
			wantGenAI := []*genai.Part{{InlineData: &genai.Blob{Data: []byte(tc.wantBlob), MIMEType: "text/plain"}}}
			if diff := cmp.Diff(wantGenAI, gotGenAI); diff != "" {
				t.Fatalf("ToGenAIParts() wrong result (-want +got):\n%s", diff)
			}

			gotA2A, err := adka2a.ToA2AParts(gotGenAI, nil)
			if err != nil {
				t.Fatalf("ToA2AParts() error = %v, want nil", err)
			}
			if diff := cmp.Diff([]*a2a.Part{a2a.NewDataPart(tc.data)}, gotA2A); diff != "" {
				t.Errorf("ToA2AParts() wrong result (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIParts_VertexDataPartMetadataSurvives(t *testing.T) {
	testCases := []struct {
		name             string
		backend          genai.Backend
		wantBlob         string
		wantPartMetadata map[string]any
	}{
		{
			name:     "vertex ai embeds metadata in the blob",
			backend:  genai.BackendVertexAI,
			wantBlob: `<a2a_datapart_json>{"data":{"k":"v"},"metadata":{"mimeType":"a2ui"},"kind":"data"}</a2a_datapart_json>`,
		},
		{
			name:             "gemini api keeps metadata in PartMetadata",
			backend:          genai.BackendGeminiAPI,
			wantBlob:         `<a2a_datapart_json>{"k":"v"}</a2a_datapart_json>`,
			wantPartMetadata: map[string]any{"mimeType": "a2ui"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			p := a2a.NewDataPart(map[string]any{"k": "v"})
			p.SetMeta("mimeType", "a2ui")

			gotGenAI, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{p}, adka2a.ToGenAIConfig{Backend: tc.backend})
			if err != nil {
				t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
			}
			wantGenAI := []*genai.Part{{
				InlineData:   &genai.Blob{Data: []byte(tc.wantBlob), MIMEType: "text/plain"},
				PartMetadata: tc.wantPartMetadata,
			}}
			if diff := cmp.Diff(wantGenAI, gotGenAI); diff != "" {
				t.Fatalf("ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
			}

			gotA2A, err := adka2a.ToA2AParts(gotGenAI, nil)
			if err != nil {
				t.Fatalf("ToA2AParts() error = %v, want nil", err)
			}
			want := a2a.NewDataPart(map[string]any{"k": "v"})
			want.Metadata = map[string]any{"mimeType": "a2ui"}
			if diff := cmp.Diff([]*a2a.Part{want}, gotA2A); diff != "" {
				t.Errorf("ToA2AParts() wrong result (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIParts_NonObjectDataStaysBare(t *testing.T) {
	got, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{a2a.NewDataPart([]any{1.0, 2.0})}, adka2a.ToGenAIConfig{Backend: genai.BackendGeminiAPI})
	if err != nil {
		t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
	}
	want := []*genai.Part{{InlineData: &genai.Blob{Data: []byte(`<a2a_datapart_json>[1,2]</a2a_datapart_json>`), MIMEType: "text/plain"}}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
	}
}

func TestDataPart_NonObjectRoundTrip(t *testing.T) {
	testCases := []struct {
		name    string
		data    any
		meta    map[string]any
		backend genai.Backend
	}{
		{
			name:    "array bare on vertex",
			data:    []any{1.0, 2.0},
			backend: genai.BackendVertexAI,
		},
		{
			name:    "array with metadata on vertex",
			data:    []any{1.0, 2.0},
			meta:    map[string]any{"mimeType": "a2ui"},
			backend: genai.BackendVertexAI,
		},
		{
			name:    "array with metadata on gemini api",
			data:    []any{1.0, 2.0},
			meta:    map[string]any{"mimeType": "a2ui"},
			backend: genai.BackendGeminiAPI,
		},
		{
			name:    "string with metadata on vertex",
			data:    "hello",
			meta:    map[string]any{"k": "v"},
			backend: genai.BackendVertexAI,
		},
		{
			name:    "number bare on gemini api",
			data:    42.0,
			backend: genai.BackendGeminiAPI,
		},
		{
			name:    "bool with metadata on vertex",
			data:    true,
			meta:    map[string]any{"k": "v"},
			backend: genai.BackendVertexAI,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			in := a2a.NewDataPart(tc.data)
			in.Metadata = tc.meta

			gotGenAI, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{in}, adka2a.ToGenAIConfig{Backend: tc.backend})
			if err != nil {
				t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
			}
			gotA2A, err := adka2a.ToA2AParts(gotGenAI, nil)
			if err != nil {
				t.Fatalf("ToA2AParts() error = %v, want nil", err)
			}
			if diff := cmp.Diff([]*a2a.Part{in}, gotA2A); diff != "" {
				t.Errorf("round-trip wrong result (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToA2AParts_BareDataEnvelopeNotUnwrapped(t *testing.T) {
	part := &genai.Part{
		InlineData: &genai.Blob{
			Data:     []byte(`<a2a_datapart_json>{"data":{"items":[1]},"metadata":{"adk_type":"function_call"}}</a2a_datapart_json>`),
			MIMEType: "text/plain",
		},
	}
	want := a2a.NewDataPart(map[string]any{
		"data":     map[string]any{"items": []any{1.0}},
		"metadata": map[string]any{"adk_type": "function_call"},
	})

	got, err := adka2a.ToA2AParts([]*genai.Part{part}, nil)
	if err != nil {
		t.Fatalf("ToA2AParts() error = %v, want nil", err)
	}
	if diff := cmp.Diff([]*a2a.Part{want}, got); diff != "" {
		t.Errorf("ToA2AParts() wrong result (-want +got):\n%s", diff)
	}
}

func TestToA2AParts_NullDataBlobDecodesToNilMap(t *testing.T) {
	part := &genai.Part{
		InlineData: &genai.Blob{
			Data:     []byte(`<a2a_datapart_json>null</a2a_datapart_json>`),
			MIMEType: "text/plain",
		},
	}
	want := a2a.NewDataPart(map[string]any(nil))

	got, err := adka2a.ToA2AParts([]*genai.Part{part}, nil)
	if err != nil {
		t.Fatalf("ToA2AParts() error = %v, want nil", err)
	}
	if diff := cmp.Diff([]*a2a.Part{want}, got); diff != "" {
		t.Errorf("ToA2AParts() wrong result (-want +got):\n%s", diff)
	}
}

func TestToGenAIParts_VertexDataPartEmptyMetadataStaysBare(t *testing.T) {
	p := a2a.NewDataPart(map[string]any{"k": "v"})
	p.Metadata = map[string]any{}

	got, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{p}, adka2a.ToGenAIConfig{Backend: genai.BackendVertexAI})
	if err != nil {
		t.Fatalf("ToGenAIPartsWithConfig() error = %v, want nil", err)
	}
	want := []*genai.Part{{InlineData: &genai.Blob{Data: []byte(`<a2a_datapart_json>{"k":"v"}</a2a_datapart_json>`), MIMEType: "text/plain"}}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ToGenAIPartsWithConfig() wrong result (-want +got):\n%s", diff)
	}
}

func TestToA2AParts_PartMetadataWinsOverEmbeddedMetadata(t *testing.T) {
	part := &genai.Part{
		InlineData: &genai.Blob{
			Data:     []byte(`<a2a_datapart_json>{"data":{"a":1},"metadata":{"k":"embedded","e":1},"kind":"data"}</a2a_datapart_json>`),
			MIMEType: "text/plain",
		},
		PartMetadata: map[string]any{"k": "part"},
	}
	want := a2a.NewDataPart(map[string]any{"a": 1.0})
	want.Metadata = map[string]any{"k": "part", "e": 1.0}

	got, err := adka2a.ToA2AParts([]*genai.Part{part}, nil)
	if err != nil {
		t.Fatalf("ToA2AParts() error = %v, want nil", err)
	}
	if diff := cmp.Diff([]*a2a.Part{want}, got); diff != "" {
		t.Errorf("ToA2AParts() wrong result (-want +got):\n%s", diff)
	}
}

func TestToA2AParts_MalformedDataBlobIsError(t *testing.T) {
	part := &genai.Part{InlineData: &genai.Blob{Data: []byte(`<a2a_datapart_json>{bad</a2a_datapart_json>`), MIMEType: "text/plain"}}

	got, err := adka2a.ToA2AParts([]*genai.Part{part}, nil)
	if err == nil {
		t.Errorf("ToA2AParts() error = nil, want non-nil")
	}
	if got != nil {
		t.Errorf("ToA2AParts() = %v, want nil", got)
	}
}
