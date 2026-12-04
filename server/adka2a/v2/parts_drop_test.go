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
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
)

func TestToA2APart_NilDataDropped(t *testing.T) {
	got, err := adka2a.ToA2APart(&genai.Part{InlineData: &genai.Blob{MIMEType: "image/png"}}, nil)
	if err != nil {
		t.Fatalf("ToA2APart() error = %v, want nil", err)
	}
	if got != nil {
		t.Errorf("ToA2APart() = %v, want nil", got)
	}
}

func TestToA2AParts_NilDataDropped(t *testing.T) {
	got, err := adka2a.ToA2AParts([]*genai.Part{{InlineData: &genai.Blob{MIMEType: "image/png"}}}, nil)
	if err != nil {
		t.Fatalf("ToA2AParts() error = %v, want nil", err)
	}
	if diff := cmp.Diff([]*a2a.Part{}, got); diff != "" {
		t.Errorf("ToA2AParts() wrong result (-want +got):\n%s", diff)
	}
}

func TestToA2AParts_EmptyBytesKept(t *testing.T) {
	got, err := adka2a.ToA2AParts([]*genai.Part{{InlineData: &genai.Blob{Data: []byte{}, MIMEType: "image/png"}}}, nil)
	if err != nil {
		t.Fatalf("ToA2AParts() error = %v, want nil", err)
	}
	want := &a2a.Part{Content: a2a.Raw([]byte{}), MediaType: "image/png"}
	if diff := cmp.Diff([]*a2a.Part{want}, got); diff != "" {
		t.Errorf("ToA2AParts() wrong result (-want +got):\n%s", diff)
	}
}

func TestToGenAIPart_UnconvertibleDropped(t *testing.T) {
	testCases := []struct {
		name string
		part *a2a.Part
	}{
		{name: "no content", part: &a2a.Part{}},
		{name: "empty url", part: &a2a.Part{Content: a2a.URL("")}},
		{name: "nil raw bytes", part: &a2a.Part{Content: a2a.Raw(nil)}},
		{name: "nil data value", part: &a2a.Part{Content: a2a.Data{Value: nil}}},
		{name: "typed nil map data value", part: a2a.NewDataPart(map[string]any(nil))},
		{name: "typed nil slice data value", part: a2a.NewDataPart([]any(nil))},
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

func TestToGenAIParts_UnconvertibleDropped(t *testing.T) {
	got, err := adka2a.ToGenAIParts([]*a2a.Part{{Content: a2a.URL("")}})
	if err != nil {
		t.Fatalf("ToGenAIParts() error = %v, want nil", err)
	}
	if diff := cmp.Diff([]*genai.Part{}, got); diff != "" {
		t.Errorf("ToGenAIParts() wrong result (-want +got):\n%s", diff)
	}
}

func TestToGenAIParts_NilPartIsError(t *testing.T) {
	got, err := adka2a.ToGenAIParts([]*a2a.Part{nil})
	if err == nil {
		t.Errorf("ToGenAIParts() error = nil, want non-nil")
	}
	if got != nil {
		t.Errorf("ToGenAIParts() = %v, want nil", got)
	}
}

func TestToGenAIParts_ErrorNamesPartIndex(t *testing.T) {
	got, err := adka2a.ToGenAIParts([]*a2a.Part{a2a.NewTextPart("t"), nil})
	if err == nil || got != nil {
		t.Fatalf("ToGenAIParts([text, nil]) = (%v, %v), want (nil, error)", got, err)
	}
	if !strings.Contains(err.Error(), "part 1") {
		t.Errorf("ToGenAIParts([text, nil]) error = %q, want it to name part 1", err)
	}
}
