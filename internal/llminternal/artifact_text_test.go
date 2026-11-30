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

package llminternal

import (
	"bytes"
	"slices"
	"testing"

	"google.golang.org/genai"
)

// TestArtifactText_NilData checks how artifactText renders inline data whose
// Data is nil or empty. It also checks that the part is left unchanged.
func TestArtifactText_NilData(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name     string
		fileName string
		part     *genai.Part
		want     string
	}{
		{
			name:     "non_inline_text_part",
			fileName: "notes",
			part:     genai.NewPartFromText("plain text"),
			want:     "plain text",
		},
		{
			name:     "non_inline_file_data_part",
			fileName: "uri.bin",
			part:     genai.NewPartFromURI("gs://bucket/doc.bin", "application/octet-stream"),
			want:     "",
		},
		{
			name:     "txt_extension_with_empty_mime_decodes",
			fileName: "notes.txt",
			part:     genai.NewPartFromBytes([]byte("plain text"), ""),
			want:     "plain text",
		},
		{
			name:     "nil_data_application_zip",
			fileName: "archive.zip",
			part:     &genai.Part{InlineData: &genai.Blob{MIMEType: "application/zip", Data: nil}},
			want:     "[Artifact: archive.zip, type: application/zip. No inline data was provided.]",
		},
		{
			name:     "nil_data_empty_mime_defaults_to_octet_stream",
			fileName: "no-mime",
			part:     &genai.Part{InlineData: &genai.Blob{MIMEType: " ; charset=utf-8", Data: nil}},
			want:     "[Artifact: no-mime, type: application/octet-stream. No inline data was provided.]",
		},
		{
			name:     "nil_data_mixed_case_text_plain_lowercased_and_precedes_text",
			fileName: "notes.txt",
			part:     &genai.Part{InlineData: &genai.Blob{MIMEType: "Text/Plain; charset=utf-8", Data: nil}},
			want:     "[Artifact: notes.txt, type: text/plain. No inline data was provided.]",
		},
		{
			name:     "nil_data_part_with_fallback_text_ignores_part_text",
			fileName: "archive.zip",
			part:     &genai.Part{Text: "fallback", InlineData: &genai.Blob{MIMEType: "application/zip", Data: nil}},
			want:     "[Artifact: archive.zip, type: application/zip. No inline data was provided.]",
		},
		{
			name:     "nil_data_gemini_inline_png_returns_empty",
			fileName: "empty.png",
			part:     &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: nil}},
			want:     "",
		},
		{
			name:     "nil_data_gemini_inline_uppercase_pdf_returns_empty",
			fileName: "report.txt",
			part:     &genai.Part{InlineData: &genai.Blob{MIMEType: "APPLICATION/PDF", Data: nil}},
			want:     "",
		},
		{
			name:     "empty_non_nil_slice_zip_returns_empty",
			fileName: "empty.zip",
			part:     &genai.Part{InlineData: &genai.Blob{MIMEType: "application/zip", Data: []byte{}}},
			want:     "",
		},
		{
			name:     "empty_non_nil_slice_text_plain_returns_empty",
			fileName: "empty.txt",
			part:     &genai.Part{InlineData: &genai.Blob{MIMEType: "text/plain", Data: []byte{}}},
			want:     "",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var origText, origMIME string
			var wasNilData bool
			var origData []byte
			if tc.part != nil {
				origText = tc.part.Text
				if tc.part.InlineData != nil {
					origMIME = tc.part.InlineData.MIMEType
					wasNilData = tc.part.InlineData.Data == nil
					origData = slices.Clone(tc.part.InlineData.Data)
				}
			}

			got := artifactText(tc.fileName, tc.part)
			if got != tc.want {
				t.Errorf("artifactText(%q) = %q, want %q", tc.fileName, got, tc.want)
			}

			if tc.part != nil {
				if tc.part.Text != origText {
					t.Errorf("artifactText(%q) mutated part.Text", tc.fileName)
				}
				if tc.part.InlineData != nil {
					if tc.part.InlineData.MIMEType != origMIME || (tc.part.InlineData.Data == nil) != wasNilData || !bytes.Equal(tc.part.InlineData.Data, origData) {
						t.Errorf("artifactText(%q) mutated part.InlineData", tc.fileName)
					}
				}
			}
		})
	}
}
