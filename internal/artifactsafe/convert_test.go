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

package artifactsafe_test

import (
	"bytes"
	"slices"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/artifactsafe"
)

func TestNormalizeMIMETypeAndPredicates(t *testing.T) {
	t.Parallel()

	t.Run("NormalizeMIMEType", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			in   string
			want string
		}{
			{in: "", want: ""},
			{in: "   \t\n  ", want: ""},
			{in: "; charset=utf-8", want: ""},
			{in: "  Text/Plain ; charset=utf-8 ; boundary=x ", want: "text/plain"},
			{in: "APPLICATION/PDF", want: "application/pdf"},
			{in: "Image/PNG; charset=UTF-8", want: "image/png"},
			{in: "application/json\u00a0; charset=utf-8", want: "application/json"},
		}
		for _, tc := range cases {
			if got := artifactsafe.NormalizeMIMEType(tc.in); got != tc.want {
				t.Errorf("NormalizeMIMEType(%q) = %q, want %q", tc.in, got, tc.want)
			}
		}
	})

	t.Run("IsGeminiInlineMIMEType", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			in   string
			want bool
		}{
			{in: "image/png", want: true},
			{in: "image/jpeg", want: true},
			{in: "audio/wav", want: true},
			{in: "video/mp4", want: true},
			{in: "application/pdf", want: true},
			{in: "image/svg", want: false},
			{in: "image/svg+xml", want: false},
			{in: "image/xml", want: false},
			{in: "Image/PNG", want: false},
			{in: "APPLICATION/PDF", want: false},
			{in: "", want: false},
			{in: "text/plain", want: false},
			{in: "application/octet-stream", want: false},
		}
		for _, tc := range cases {
			if got := artifactsafe.IsGeminiInlineMIMEType(tc.in); got != tc.want {
				t.Errorf("IsGeminiInlineMIMEType(%q) = %v, want %v", tc.in, got, tc.want)
			}
		}
	})

	t.Run("IsTextLikeMIMEType", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			in   string
			want bool
		}{
			{in: "text/plain", want: true},
			{in: "text/html", want: true},
			{in: "text/", want: true},
			{in: "application/csv", want: true},
			{in: "application/json", want: true},
			{in: "application/svg+xml", want: true},
			{in: "application/xml", want: true},
			{in: "image/svg", want: true},
			{in: "image/svg+xml", want: true},
			{in: "image/xml", want: true},
			{in: "TEXT/PLAIN", want: false},
			{in: "application/JSON", want: false},
			{in: "Image/SVG+XML", want: false},
			{in: "application/pdf", want: false},
			{in: "", want: false},
		}
		for _, tc := range cases {
			if got := artifactsafe.IsTextLikeMIMEType(tc.in); got != tc.want {
				t.Errorf("IsTextLikeMIMEType(%q) = %v, want %v", tc.in, got, tc.want)
			}
		}
	})

	t.Run("HasTextFileExtension", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			in   string
			want bool
		}{
			{in: "data.csv", want: true},
			{in: "NOTES.TXT", want: true},
			{in: "dir/cfg.Json", want: true},
			{in: "a.b.XML", want: true},
			{in: ".csv", want: true},
			{in: "data.cſv", want: false},
			{in: "doc.docx", want: false},
			{in: "sheet.xlsx", want: false},
			{in: "readme.txt.bak", want: false},
			{in: "", want: false},
		}
		for _, tc := range cases {
			if got := artifactsafe.HasTextFileExtension(tc.in); got != tc.want {
				t.Errorf("HasTextFileExtension(%q) = %v, want %v", tc.in, got, tc.want)
			}
		}
	})
}

func TestSafePartForLLM_PassThroughAndNonInline(t *testing.T) {
	t.Parallel()

	if got := artifactsafe.SafePartForLLM(nil, "any.txt"); got != nil {
		t.Fatalf("SafePartForLLM(nil, \"any.txt\") = %v, want nil", got)
	}

	pText := genai.NewPartFromText("plain")
	if got := artifactsafe.SafePartForLLM(pText, "notes.bin"); got != pText || got.Text != "plain" {
		t.Errorf("SafePartForLLM(pText) = %p (Text=%q), want %p (Text=\"plain\")", got, gotText(got), pText)
	}

	pFile := genai.NewPartFromURI("gs://bucket/file.bin", "application/octet-stream")
	if got := artifactsafe.SafePartForLLM(pFile, "file.bin"); got != pFile {
		t.Errorf("SafePartForLLM(pFile) = %p, want %p", got, pFile)
	}

	cases := []struct {
		name         string
		part         *genai.Part
		artifactName string
	}{
		{
			name:         "image_png_with_params_over_csv_ext",
			part:         genai.NewPartFromBytes([]byte{0x89, 'P', 'N', 'G'}, "image/png; charset=binary"),
			artifactName: "photo.csv",
		},
		{
			name:         "image_png_nil_data_passes_through",
			part:         &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: nil}},
			artifactName: "empty.png",
		},
		{
			name:         "audio_wav",
			part:         genai.NewPartFromBytes([]byte("RIFF"), "audio/wav"),
			artifactName: "sound.wav",
		},
		{
			name:         "video_mp4",
			part:         genai.NewPartFromBytes([]byte("ftyp"), "video/mp4"),
			artifactName: "clip.mp4",
		},
		{
			name:         "pdf_already_canonical_over_docx_ext",
			part:         genai.NewPartFromBytes([]byte("%PDF-1.7"), "application/pdf; version=1.7"),
			artifactName: "fake.docx",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := artifactsafe.SafePartForLLM(tc.part, tc.artifactName)
			if got != tc.part {
				t.Errorf("SafePartForLLM(%s) returned pointer %p, want identical pointer %p", tc.name, got, tc.part)
			}
		})
	}
}

func TestSafePartForLLM_CanonicalizesInlineMIMEType(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name         string
		part         *genai.Part
		artifactName string
		wantMIME     string
	}{
		{
			name:         "uppercase_application_pdf",
			part:         genai.NewPartFromBytes([]byte("%PDF-1.7"), "APPLICATION/PDF"),
			artifactName: "report.pdf",
			wantMIME:     "application/pdf",
		},
		{
			name: "mixed_case_image_png_with_params_and_display_name",
			part: &genai.Part{
				InlineData: &genai.Blob{
					DisplayName: "photo.png",
					MIMEType:    "Image/PNG; charset=UTF-8",
					Data:        []byte{0x89, 'P', 'N', 'G'},
				},
			},
			artifactName: "photo.csv",
			wantMIME:     "image/png; charset=UTF-8",
		},
		{
			name:         "padded_pdf_with_params_over_docx_ext",
			part:         genai.NewPartFromBytes([]byte("%PDF-1.7"), " application/pdf ; version=1.7 "),
			artifactName: "fake.docx",
			wantMIME:     "application/pdf; version=1.7 ",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			origMIME := tc.part.InlineData.MIMEType
			origData := slices.Clone(tc.part.InlineData.Data)

			got := artifactsafe.SafePartForLLM(tc.part, tc.artifactName)
			if got == tc.part {
				t.Fatalf("SafePartForLLM(%s) returned input part pointer, want copy with canonical MIME", tc.name)
			}
			if got == nil || got.InlineData == nil {
				t.Fatalf("SafePartForLLM(%s) = %#v, want inline data part", tc.name, got)
			}
			if got.InlineData == tc.part.InlineData {
				t.Errorf("SafePartForLLM(%s) aliased input Blob pointer", tc.name)
			}
			want := &genai.Part{
				InlineData: &genai.Blob{
					DisplayName: tc.part.InlineData.DisplayName,
					MIMEType:    tc.wantMIME,
					Data:        origData,
				},
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("SafePartForLLM(%s) mismatch (-want +got):\n%s", tc.name, diff)
			}
			if tc.part.InlineData.MIMEType != origMIME || !bytes.Equal(tc.part.InlineData.Data, origData) {
				t.Errorf("SafePartForLLM(%s) mutated input part", tc.name)
			}
		})
	}
}

func gotText(p *genai.Part) string {
	if p == nil {
		return "<nil>"
	}
	return p.Text
}

func TestSafePartForLLM_TextConversionAndUTF8Subparts(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name         string
		part         *genai.Part
		artifactName string
		wantText     string
	}{
		{
			name:         "image_svg_denied_inline_converted_to_text",
			part:         genai.NewPartFromBytes([]byte("<svg/>"), "image/svg"),
			artifactName: "icon.bin",
			wantText:     "<svg/>",
		},
		{
			name:         "image_xml_denied_inline_converted_to_text",
			part:         genai.NewPartFromBytes([]byte("<svg/>"), "image/xml"),
			artifactName: "icon.bin",
			wantText:     "<svg/>",
		},
		{
			name:         "application_svg_xml",
			part:         genai.NewPartFromBytes([]byte("<svg/>"), "application/svg+xml"),
			artifactName: "icon.bin",
			wantText:     "<svg/>",
		},
		{
			name:         "application_xml",
			part:         genai.NewPartFromBytes([]byte("<feed/>"), "application/xml"),
			artifactName: "feed.bin",
			wantText:     "<feed/>",
		},
		{
			name:         "application_json_with_charset_untrimmed",
			part:         genai.NewPartFromBytes([]byte("{\"k\":1}\n"), "application/json; charset=utf-8"),
			artifactName: "blob",
			wantText:     "{\"k\":1}\n",
		},
		{
			name:         "uppercase_text_plain",
			part:         genai.NewPartFromBytes([]byte("hello"), "TEXT/PLAIN"),
			artifactName: "a.bin",
			wantText:     "hello",
		},
		{
			name:         "mixed_case_image_svg_xml_with_charset",
			part:         genai.NewPartFromBytes([]byte("<svg/>"), "Image/SVG+XML; charset=UTF-8"),
			artifactName: "logo.bin",
			wantText:     "<svg/>",
		},
		{
			name:         "uppercase_application_svg_xml",
			part:         genai.NewPartFromBytes([]byte("<svg/>"), "APPLICATION/SVG+XML"),
			artifactName: "logo.bin",
			wantText:     "<svg/>",
		},
		{
			name:         "mixed_case_application_json",
			part:         genai.NewPartFromBytes([]byte("{\"ok\":true}"), "application/JSON; charset=utf-8"),
			artifactName: "data.bin",
			wantText:     "{\"ok\":true}",
		},
		{
			name:         "uppercase_txt_extension",
			part:         genai.NewPartFromBytes([]byte("hello"), "application/x-custom"),
			artifactName: "README.TXT",
			wantText:     "hello",
		},
		{
			name:         "uppercase_json_extension",
			part:         genai.NewPartFromBytes([]byte("{\"a\":true}"), "application/x-custom"),
			artifactName: "config.JSON",
			wantText:     "{\"a\":true}",
		},
		{
			name:         "uppercase_xml_extension",
			part:         genai.NewPartFromBytes([]byte("<x/>"), "application/x-custom"),
			artifactName: "layout.XML",
			wantText:     "<x/>",
		},
		{
			name:         "empty_non_nil_text_bytes",
			part:         &genai.Part{InlineData: &genai.Blob{MIMEType: "text/plain", Data: []byte{}}},
			artifactName: "empty.txt",
			wantText:     "",
		},
		{
			name:         "utf8_truncated_3byte_eof",
			part:         genai.NewPartFromBytes([]byte("\xe2\x82"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFD",
		},
		{
			name:         "utf8_truncated_3byte_before_ascii",
			part:         genai.NewPartFromBytes([]byte("\xe2\x82A"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFDA",
		},
		{
			name:         "utf8_mixed_subparts",
			part:         genai.NewPartFromBytes([]byte("caf\xe9 \xe2\xe3"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "caf\uFFFD \uFFFD\uFFFD",
		},
		{
			name:         "utf8_surrogate_ed_a0_80",
			part:         genai.NewPartFromBytes([]byte("\xed\xa0\x80"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFD\uFFFD\uFFFD",
		},
		{
			name:         "utf8_above_max_codepoint_f4_90_80_80",
			part:         genai.NewPartFromBytes([]byte("\xf4\x90\x80\x80"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFD\uFFFD\uFFFD\uFFFD",
		},
		{
			name:         "utf8_overlong_3byte_e0_80_af",
			part:         genai.NewPartFromBytes([]byte("\xe0\x80\xaf"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFD\uFFFD\uFFFD",
		},
		{
			name:         "utf8_overlong_4byte_f0_80_80_80",
			part:         genai.NewPartFromBytes([]byte("\xf0\x80\x80\x80"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFD\uFFFD\uFFFD\uFFFD",
		},
		{
			name:         "utf8_overlong_2byte_c0_af",
			part:         genai.NewPartFromBytes([]byte("\xc0\xaf"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFD\uFFFD",
		},
		{
			name:         "utf8_truncated_4byte_len2_eof",
			part:         genai.NewPartFromBytes([]byte("\xf0\x9f"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFD",
		},
		{
			name:         "utf8_truncated_4byte_len2_before_ascii",
			part:         genai.NewPartFromBytes([]byte("\xf0\x9fA"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFDA",
		},
		{
			name:         "utf8_truncated_4byte_len3_before_ascii",
			part:         genai.NewPartFromBytes([]byte("\xf0\x9f\x92abc"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFDabc",
		},
		{
			name:         "utf8_lone_continuation_and_ff",
			part:         genai.NewPartFromBytes([]byte("\x80\xff"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFD\uFFFD",
		},
		{
			name:         "utf8_byte_above_f4_before_continuation",
			part:         genai.NewPartFromBytes([]byte("\xf5\x80A"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFD\uFFFDA",
		},
		{
			name:         "utf8_truncated_4byte_len2_before_valid_multibyte",
			part:         genai.NewPartFromBytes([]byte("\xf0\x9f\xc3\xa9"), "text/plain"),
			artifactName: "bad.txt",
			wantText:     "\uFFFDé",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			origMIME := tc.part.InlineData.MIMEType
			origData := slices.Clone(tc.part.InlineData.Data)

			got := artifactsafe.SafePartForLLM(tc.part, tc.artifactName)
			want := &genai.Part{Text: tc.wantText}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("SafePartForLLM(%s) mismatch (-want +got):\n%s", tc.name, diff)
			}
			if got == tc.part {
				t.Errorf("SafePartForLLM(%s) mutated/returned input part pointer", tc.name)
			}
			if tc.part.Text != "" || tc.part.InlineData == nil || tc.part.InlineData.MIMEType != origMIME || !bytes.Equal(tc.part.InlineData.Data, origData) {
				t.Errorf("SafePartForLLM(%s) mutated input part", tc.name)
			}
		})
	}
}

func TestSafePartForLLM_NilDataAndBinaryPlaceholder(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name         string
		part         *genai.Part
		artifactName string
		wantText     string
	}{
		{
			name:         "nil_data_application_zip",
			part:         &genai.Part{InlineData: &genai.Blob{MIMEType: "application/zip", Data: nil}},
			artifactName: "archive.zip",
			wantText:     "[Artifact: archive.zip, type: application/zip. No inline data was provided.]",
		},
		{
			name:         "nil_data_empty_mime_defaults_to_octet_stream",
			part:         &genai.Part{InlineData: &genai.Blob{MIMEType: " ; charset=utf-8", Data: nil}},
			artifactName: "no-mime",
			wantText:     "[Artifact: no-mime, type: application/octet-stream. No inline data was provided.]",
		},
		{
			name:         "nil_data_text_plain_precedes_text_conversion",
			part:         &genai.Part{InlineData: &genai.Blob{MIMEType: "text/plain", Data: nil}},
			artifactName: "notes.txt",
			wantText:     "[Artifact: notes.txt, type: text/plain. No inline data was provided.]",
		},
		{
			name:         "empty_non_nil_slice_binary_placeholder",
			part:         &genai.Part{InlineData: &genai.Blob{MIMEType: "application/zip", Data: []byte{}}},
			artifactName: "n.zip",
			wantText:     "[Binary artifact: n.zip, type: application/zip, size: 0.0 KB. Content cannot be displayed inline.]",
		},
		{
			name:         "uppercase_binary_mime_normalized_to_lowercase",
			part:         genai.NewPartFromBytes([]byte("hi"), "APPLICATION/ZIP; p=1"),
			artifactName: "a.zip",
			wantText:     "[Binary artifact: a.zip, type: application/zip, size: 0.0 KB. Content cannot be displayed inline.]",
		},
		{
			name:         "empty_mime_with_params_160_bytes_0_2_kb",
			part:         genai.NewPartFromBytes(make([]byte, 160), " ; v=1"),
			artifactName: "raw.bin",
			wantText:     "[Binary artifact: raw.bin, type: application/octet-stream, size: 0.2 KB. Content cannot be displayed inline.]",
		},
		{
			name:         "unparsed_xls_spreadsheet_1075_bytes_1_0_kb",
			part:         genai.NewPartFromBytes(make([]byte, 1075), "application/vnd.ms-excel"),
			artifactName: "sheet.xls",
			wantText:     "[Binary artifact: sheet.xls, type: application/vnd.ms-excel, size: 1.0 KB. Content cannot be displayed inline.]",
		},
		{
			name:         "parameterized_binary_mime_1536_bytes_1_5_kb",
			part:         genai.NewPartFromBytes(make([]byte, 1536), "application/x-bin; p=1"),
			artifactName: "blob",
			wantText:     "[Binary artifact: blob, type: application/x-bin, size: 1.5 KB. Content cannot be displayed inline.]",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			origMIME := tc.part.InlineData.MIMEType
			wasNil := tc.part.InlineData.Data == nil
			origData := slices.Clone(tc.part.InlineData.Data)

			got := artifactsafe.SafePartForLLM(tc.part, tc.artifactName)
			want := &genai.Part{Text: tc.wantText}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("SafePartForLLM(%s) mismatch (-want +got):\n%s", tc.name, diff)
			}
			if got == tc.part {
				t.Errorf("SafePartForLLM(%s) returned input part pointer", tc.name)
			}
			if tc.part.Text != "" || tc.part.InlineData == nil || tc.part.InlineData.MIMEType != origMIME || (tc.part.InlineData.Data == nil) != wasNil || !bytes.Equal(tc.part.InlineData.Data, origData) {
				t.Errorf("SafePartForLLM(%s) mutated input part", tc.name)
			}
		})
	}
}
