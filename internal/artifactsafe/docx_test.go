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
	"archive/zip"
	"bytes"
	"encoding/hex"
	"hash/crc32"
	"io"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/artifactsafe"
)

const wordprocessingMLNS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

type testZIPEntry struct {
	name   string
	body   []byte
	method uint16
	raw    *zip.FileHeader
}

func buildTestZIP(t *testing.T, entries ...testZIPEntry) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for _, e := range entries {
		var (
			fw  io.Writer
			err error
		)
		if e.raw != nil {
			hdr := *e.raw
			hdr.Name = e.name
			fw, err = zw.CreateRaw(&hdr)
		} else {
			hdr := &zip.FileHeader{
				Name:   e.name,
				Method: e.method,
			}
			fw, err = zw.CreateHeader(hdr)
		}
		if err != nil {
			t.Fatalf("create zip entry %q: %v", e.name, err)
		}
		if _, err := fw.Write(e.body); err != nil {
			t.Fatalf("write zip entry %q: %v", e.name, err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("close zip writer: %v", err)
	}
	return buf.Bytes()
}

func wrapWordXML(body string) []byte {
	return []byte(`<w:document xmlns:w="` + wordprocessingMLNS + `"><w:body>` + body + `</w:body></w:document>`)
}

func buildDeflateDOCX(t *testing.T, xmlBytes []byte) []byte {
	t.Helper()
	return buildTestZIP(t, testZIPEntry{
		name:   "word/document.xml",
		body:   xmlBytes,
		method: zip.Deflate,
	})
}

func TestExtractDOCXText_Cases(t *testing.T) {
	t.Parallel()

	t.Run("SafePartForLLM_candidate_triggers", func(t *testing.T) {
		t.Parallel()
		validZ := buildDeflateDOCX(t, wrapWordXML(`<w:p><w:r><w:t>Z</w:t></w:r></w:p>`))

		triggerCases := []struct {
			name         string
			mimeType     string
			artifactName string
			wantText     string
		}{
			{
				name:         "docx_mime_without_extension",
				mimeType:     "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
				artifactName: "blob",
				wantText:     "Z",
			},
			{
				name:         "uppercase_docx_mime_without_extension",
				mimeType:     "APPLICATION/VND.OPENXMLFORMATS-OFFICEDOCUMENT.WORDPROCESSINGML.DOCUMENT",
				artifactName: "blob",
				wantText:     "Z",
			},
			{
				name:         "empty_mime_defaults_to_octet_stream",
				mimeType:     "",
				artifactName: "blob",
				wantText:     "Z",
			},
			{
				name:         "uppercase_docx_extension_overrides_application_zip",
				mimeType:     "application/zip",
				artifactName: "REPORT.DOCX",
				wantText:     "Z",
			},
			{
				name:         "docx_extension_runs_before_text_plain",
				mimeType:     "text/plain",
				artifactName: "report.docx",
				wantText:     "Z",
			},
		}
		for _, tc := range triggerCases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				got := artifactsafe.SafePartForLLM(genai.NewPartFromBytes(validZ, tc.mimeType), tc.artifactName)
				want := &genai.Part{Text: tc.wantText}
				if diff := cmp.Diff(want, got); diff != "" {
					t.Errorf("SafePartForLLM(%s) mismatch (-want +got):\n%s", tc.name, diff)
				}
			})
		}

		// A valid DOCX with zero <w:t> runs yields an empty text part, not a binary placeholder.
		emptyRunsDOCX := buildDeflateDOCX(t, wrapWordXML(`<w:p/>`))
		gotEmpty := artifactsafe.SafePartForLLM(genai.NewPartFromBytes(emptyRunsDOCX, "application/octet-stream"), "empty.docx")
		if diff := cmp.Diff(&genai.Part{Text: ""}, gotEmpty); diff != "" {
			t.Errorf("SafePartForLLM(emptyRunsDOCX) mismatch (-want +got):\n%s", diff)
		}

		// Non-candidate ZIP (application/zip without .docx extension) must not run DOCX extraction.
		storedZ := buildTestZIP(t, testZIPEntry{
			name:   "word/document.xml",
			body:   wrapWordXML(`<w:p><w:t>Z</w:t></w:p>`),
			method: zip.Store,
		})
		gotNonCandidate := artifactsafe.SafePartForLLM(genai.NewPartFromBytes(storedZ, "application/zip"), "report.zip")
		wantNonCandidate := &genai.Part{
			Text: "[Binary artifact: report.zip, type: application/zip, size: 0.3 KB. Content cannot be displayed inline.]",
		}
		if diff := cmp.Diff(wantNonCandidate, gotNonCandidate); diff != "" {
			t.Errorf("SafePartForLLM(non-candidate zip) mismatch (-want +got):\n%s", diff)
		}
	})

	// bzip2XMLHex is the bzip2 compression of:
	// `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:t>Bzip2OK</w:t></w:p></w:body></w:document>`
	const bzip2PlainXML = `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:t>Bzip2OK</w:t></w:p></w:body></w:document>`
	bzip2Compressed, err := hex.DecodeString("425a683931415926535950e144410000111d805001d1171008bfe7def0200064254d11a99927a990f51ea6d479194227a9191a1a643464d03265377d07efa3ba84a10c3f2d3801db2bc20330b6bdd16c5e317d15b15d1059c2cae23bec5bed9da6fbe6a8d73b12b9720d536c58e6697ca72259229ee43f5dd96280426102bfe2040049eefd654a8bb9229c28482870a22080")
	if err != nil {
		t.Fatalf("decode bzip2 hex: %v", err)
	}

	storedPlainXML := wrapWordXML(`<w:p><w:t>StoredOK</w:t></w:p>`)
	largeCapXML := []byte(`<w:document xmlns:w="` + wordprocessingMLNS + `"><w:body><w:p><w:t>HEAD</w:t></w:p>` + strings.Repeat(" ", 10*1024*1024) + `<w:p><w:t>TAIL</w:t></w:p></w:body></w:document>`)
	const (
		exact10MiBHead = `<w:document xmlns:w="` + wordprocessingMLNS + `"><w:body><w:p><w:t>Exact10M</w:t></w:p>`
		exact10MiBTail = `</w:body></w:document>`
	)
	exact10MiBXML := []byte(exact10MiBHead + strings.Repeat(" ", 10*1024*1024-len(exact10MiBHead)-len(exact10MiBTail)) + exact10MiBTail)

	extractCases := []struct {
		name     string
		archive  []byte
		wantText string
	}{
		{
			name:     "multi_run_and_multi_paragraph",
			archive:  buildDeflateDOCX(t, wrapWordXML(`<w:p><w:r><w:t>A</w:t></w:r><w:r><w:t> B</w:t></w:r></w:p><w:p><w:r><w:t>C</w:t></w:r></w:p>`)),
			wantText: "A B\nC",
		},
		{
			name:     "empty_paragraphs_without_runs_dropped",
			archive:  buildDeflateDOCX(t, wrapWordXML(`<w:p><w:t>A</w:t></w:p><w:p/><w:p><w:pPr><w:pStyle w:val="H1"/></w:pPr></w:p><w:p><w:t>C</w:t></w:p>`)),
			wantText: "A\nC",
		},
		{
			name:     "empty_wt_run_retained_as_empty_paragraph",
			archive:  buildDeflateDOCX(t, wrapWordXML(`<w:p><w:t></w:t></w:p><w:p><w:t>second</w:t></w:p>`)),
			wantText: "\nsecond",
		},
		{
			name:     "multiple_empty_wt_runs_single_empty_paragraph",
			archive:  buildDeflateDOCX(t, wrapWordXML(`<w:p><w:t></w:t><w:t></w:t></w:p><w:p><w:t>next</w:t></w:p>`)),
			wantText: "\nnext",
		},
		{
			name:     "malformed_nested_open_tags_before_valid_run",
			archive:  buildDeflateDOCX(t, wrapWordXML(`<w:p foo <w:p bar><w:t attr="1" <w:t>X</w:t></w:p><w:p><w:t>aborted<w:t>Y</w:t></w:p>`)),
			wantText: "X\nY",
		},
		{
			name:     "tab_br_and_self_closing_wt_ignored",
			archive:  buildDeflateDOCX(t, wrapWordXML(`<w:p><w:t>A</w:t><w:tab/><w:t>B</w:t><w:br/><w:t/><w:t>C</w:t></w:p>`)),
			wantText: "ABC",
		},
		{
			name:     "table_cells",
			archive:  buildDeflateDOCX(t, wrapWordXML(`<w:tbl><w:tr><w:tc><w:p><w:t>c1</w:t></w:p></w:tc><w:tc><w:p><w:t>c2</w:t></w:p></w:tc></w:tr></w:tbl>`)),
			wantText: "c1\nc2",
		},
		{
			name:     "custom_unicode_namespace_prefix",
			archive:  buildDeflateDOCX(t, []byte(`<wé:document xmlns:wé="`+wordprocessingMLNS+`"><wé:body><wé:p><wé:t>Bonjour</wé:t></wé:p></wé:body></wé:document>`)),
			wantText: "Bonjour",
		},
		{
			name:     "missing_xmlns_falls_back_to_w",
			archive:  buildDeflateDOCX(t, []byte(`<w:document><w:body><w:p><w:t>FallbackW</w:t></w:p></w:body></w:document>`)),
			wantText: "FallbackW",
		},
		{
			name:     "xml_entities_left_undecoded",
			archive:  buildDeflateDOCX(t, wrapWordXML(`<w:p><w:t>A &amp; B &lt;c&gt;</w:t></w:p>`)),
			wantText: "A &amp; B &lt;c&gt;",
		},
		{
			name:     "default_namespace_unmatched",
			archive:  buildDeflateDOCX(t, []byte(`<document xmlns="`+wordprocessingMLNS+`"><body><p><t>DefaultNS</t></p></body></document>`)),
			wantText: "",
		},
		{
			name:     "single_quoted_namespace_unmatched",
			archive:  buildDeflateDOCX(t, []byte(`<p:document xmlns:p='`+wordprocessingMLNS+`'><p:body><p:p><p:t>SingleQuote</p:t></p:p></p:body></p:document>`)),
			wantText: "",
		},
		{
			name:     "hyphenated_namespace_prefix_unmatched",
			archive:  buildDeflateDOCX(t, []byte(`<my-w:document xmlns:my-w="`+wordprocessingMLNS+`"><my-w:body><my-w:p><my-w:t>Hyphen</my-w:t></my-w:p></my-w:body></my-w:document>`)),
			wantText: "",
		},
		{
			name:     "zero_wt_elements_returns_empty_true",
			archive:  buildDeflateDOCX(t, wrapWordXML(`<w:p/>`)),
			wantText: "",
		},
		{
			name:     "unclosed_xml",
			archive:  buildDeflateDOCX(t, []byte(`<w:document xmlns:w="`+wordprocessingMLNS+`"><w:body><w:p><w:t>M</w:t>`)),
			wantText: "M",
		},
		{
			name:     "cdata_inside_wt",
			archive:  buildDeflateDOCX(t, wrapWordXML(`<w:p><w:t><![CDATA[X]]></w:t></w:p>`)),
			wantText: "",
		},
		{
			name:     "invalid_utf8_bytes_ignored",
			archive:  buildDeflateDOCX(t, append(append([]byte(`<w:document xmlns:w="`+wordprocessingMLNS+`"><w:body><w:p><w:t>Hel`), 0xff, 0xfe, 0xe2, 0x82), []byte(`lo</w:t></w:p></w:body></w:document>`)...)),
			wantText: "Hello",
		},
		{
			name: "stored_compression",
			archive: buildTestZIP(t, testZIPEntry{
				name:   "word/document.xml",
				body:   storedPlainXML,
				method: zip.Store,
			}),
			wantText: "StoredOK",
		},
		{
			name: "bzip2_compression",
			archive: buildTestZIP(t, testZIPEntry{
				name: "word/document.xml",
				body: bzip2Compressed,
				raw: &zip.FileHeader{
					Method:             12,
					CRC32:              crc32.ChecksumIEEE([]byte(bzip2PlainXML)),
					CompressedSize64:   uint64(len(bzip2Compressed)),
					UncompressedSize64: uint64(len(bzip2PlainXML)),
				},
			}),
			wantText: "Bzip2OK",
		},
		{
			name:     "ten_mib_read_cap_truncates_tail",
			archive:  buildDeflateDOCX(t, largeCapXML),
			wantText: "HEAD",
		},
		{
			name:     "exact_ten_mib_document_xml_succeeds",
			archive:  buildDeflateDOCX(t, exact10MiBXML),
			wantText: "Exact10M",
		},
		{
			name: "duplicate_word_document_xml_selects_last",
			archive: buildTestZIP(t,
				testZIPEntry{name: "word/document.xml", body: wrapWordXML(`<w:p><w:t>FIRST</w:t></w:p>`), method: zip.Deflate},
				testZIPEntry{name: "word/document.xml", body: wrapWordXML(`<w:p><w:t>SECOND</w:t></w:p>`), method: zip.Deflate},
			),
			wantText: "SECOND",
		},
		{
			name: "encrypted_first_duplicate_overridden_by_unencrypted_last",
			archive: buildTestZIP(t,
				testZIPEntry{
					name: "word/document.xml",
					body: storedPlainXML,
					raw: &zip.FileHeader{
						Flags:              0x1,
						Method:             zip.Store,
						CRC32:              crc32.ChecksumIEEE(storedPlainXML),
						CompressedSize64:   uint64(len(storedPlainXML)),
						UncompressedSize64: uint64(len(storedPlainXML)),
					},
				},
				testZIPEntry{name: "word/document.xml", body: wrapWordXML(`<w:p><w:t>SECOND</w:t></w:p>`), method: zip.Deflate},
			),
			wantText: "SECOND",
		},
	}

	for _, tc := range extractCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			origArchive := slices.Clone(tc.archive)
			got, ok := artifactsafe.ExtractDOCXText(tc.archive)
			if !ok || got != tc.wantText {
				t.Errorf("ExtractDOCXText(%s) = (%q, %v), want (%q, true)", tc.name, got, ok, tc.wantText)
			}
			if !bytes.Equal(tc.archive, origArchive) {
				t.Errorf("ExtractDOCXText(%s) mutated input slice", tc.name)
			}
		})
	}
}

func TestExtractDOCXText_ErrorFallbackRegression(t *testing.T) {
	t.Parallel()

	validArchive := buildDeflateDOCX(t, wrapWordXML(`<w:p><w:t>Valid</w:t></w:p>`))
	truncatedZIP := validArchive[:len(validArchive)/2]

	zipWithoutWordDocXML := buildTestZIP(t,
		testZIPEntry{name: "xl/workbook.xml", body: []byte("<workbook/>"), method: zip.Deflate},
		testZIPEntry{name: "word/document.xml/", body: nil, method: zip.Store},
	)

	corruptDeflatePayload := []byte{0xff, 0xff, 0xff, 0xff}
	corruptDeflateZIP := buildTestZIP(t, testZIPEntry{
		name: "word/document.xml",
		body: corruptDeflatePayload,
		raw: &zip.FileHeader{
			Method:             zip.Deflate,
			CRC32:              0x12345678,
			CompressedSize64:   uint64(len(corruptDeflatePayload)),
			UncompressedSize64: 64,
		},
	})

	corruptBzip2Payload := []byte("BZh9corrupt")
	corruptBzip2ZIP := buildTestZIP(t, testZIPEntry{
		name: "word/document.xml",
		body: corruptBzip2Payload,
		raw: &zip.FileHeader{
			Method:             12,
			CRC32:              0x12345678,
			CompressedSize64:   uint64(len(corruptBzip2Payload)),
			UncompressedSize64: 64,
		},
	})

	lzmaPayload := []byte("lzma-bytes")
	lzmaMethod14ZIP := buildTestZIP(t, testZIPEntry{
		name: "word/document.xml",
		body: lzmaPayload,
		raw: &zip.FileHeader{
			Method:             14,
			CRC32:              0x12345678,
			CompressedSize64:   uint64(len(lzmaPayload)),
			UncompressedSize64: 64,
		},
	})

	encryptedBody := wrapWordXML(`<w:p><w:t>Secret</w:t></w:p>`)
	encryptedFlagZIP := buildTestZIP(t, testZIPEntry{
		name: "word/document.xml",
		body: encryptedBody,
		raw: &zip.FileHeader{
			Flags:              0x1,
			Method:             zip.Store,
			CRC32:              crc32.ChecksumIEEE(encryptedBody),
			CompressedSize64:   uint64(len(encryptedBody)),
			UncompressedSize64: uint64(len(encryptedBody)),
		},
	})

	encryptedLastDuplicateZIP := buildTestZIP(t,
		testZIPEntry{name: "word/document.xml", body: wrapWordXML(`<w:p><w:t>PlainFirst</w:t></w:p>`), method: zip.Deflate},
		testZIPEntry{
			name: "word/document.xml",
			body: encryptedBody,
			raw: &zip.FileHeader{
				Flags:              0x1,
				Method:             zip.Store,
				CRC32:              crc32.ChecksumIEEE(encryptedBody),
				CompressedSize64:   uint64(len(encryptedBody)),
				UncompressedSize64: uint64(len(encryptedBody)),
			},
		},
	)

	smallXMLPrefix := wrapWordXML(`<w:p><w:t>Hello</w:t></w:p>`)
	small200B := append(slices.Clone(smallXMLPrefix), bytes.Repeat([]byte(" "), 200-len(smallXMLPrefix))...)
	corruptCRC32SmallZIP := buildTestZIP(t, testZIPEntry{
		name: "word/document.xml",
		body: small200B,
		raw: &zip.FileHeader{
			Method:             zip.Store,
			CRC32:              0xdeadbeef,
			CompressedSize64:   uint64(len(small200B)),
			UncompressedSize64: uint64(len(small200B)),
		},
	})

	const exactCap = 10 * 1024 * 1024
	exact10MiB := make([]byte, exactCap)
	copy(exact10MiB, smallXMLPrefix)
	for i := len(smallXMLPrefix); i < exactCap; i++ {
		exact10MiB[i] = ' '
	}
	corruptCRC32Exact10MiBZIP := buildTestZIP(t, testZIPEntry{
		name: "word/document.xml",
		body: exact10MiB,
		raw: &zip.FileHeader{
			Method:             zip.Store,
			CRC32:              0xdeadbeef,
			CompressedSize64:   uint64(len(exact10MiB)),
			UncompressedSize64: uint64(len(exact10MiB)),
		},
	})

	failCases := []struct {
		name string
		data []byte
	}{
		{name: "nil_bytes", data: nil},
		{name: "empty_bytes", data: []byte{}},
		{name: "non_zip_bytes", data: []byte("not a zip")},
		{name: "truncated_zip", data: truncatedZIP},
		{name: "zip_without_word_document_xml", data: zipWithoutWordDocXML},
		{name: "corrupt_deflate_stream", data: corruptDeflateZIP},
		{name: "corrupt_bzip2_stream", data: corruptBzip2ZIP},
		{name: "unsupported_lzma_method_14", data: lzmaMethod14ZIP},
		{name: "encrypted_flag_0x1", data: encryptedFlagZIP},
		{name: "encrypted_last_duplicate_entry", data: encryptedLastDuplicateZIP},
		{name: "corrupt_crc32_small_200b", data: corruptCRC32SmallZIP},
		{name: "corrupt_crc32_exact_10mib", data: corruptCRC32Exact10MiBZIP},
	}

	for _, tc := range failCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, ok := artifactsafe.ExtractDOCXText(tc.data)
			if ok || got != "" {
				t.Errorf("ExtractDOCXText(%s) = (%q, %v), want (\"\", false)", tc.name, got, ok)
			}
		})
	}

	t.Run("SafePartForLLM_corrupt_deflate_falls_back_to_binary_placeholder", func(t *testing.T) {
		t.Parallel()
		// len(corruptDeflateZIP) is 136 bytes -> 136 / 1024 = 0.1328125 -> "0.1 KB".
		if len(corruptDeflateZIP) != 136 {
			t.Fatalf("len(corruptDeflateZIP) = %d, expected 136", len(corruptDeflateZIP))
		}
		got := artifactsafe.SafePartForLLM(genai.NewPartFromBytes(corruptDeflateZIP, "application/octet-stream"), "broken.docx")
		want := &genai.Part{
			Text: "[Binary artifact: broken.docx, type: application/octet-stream, size: 0.1 KB. Content cannot be displayed inline.]",
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("SafePartForLLM(corruptDeflateZIP) mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("SafePartForLLM_invalid_docx_with_text_mime_falls_back_to_text", func(t *testing.T) {
		t.Parallel()
		got := artifactsafe.SafePartForLLM(genai.NewPartFromBytes([]byte("not a zip"), "text/plain"), "broken.docx")
		want := &genai.Part{Text: "not a zip"}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("SafePartForLLM(not a zip, text/plain, broken.docx) mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestExtractDOCXText_InsecureSiblingPath(t *testing.T) {
	// Do not call t.Parallel: t.Setenv requires serial execution so GODEBUG=zipinsecurepath=0
	// makes archive/zip.NewReader return zip.ErrInsecurePath alongside a non-nil *zip.Reader.
	t.Setenv("GODEBUG", "zipinsecurepath=0")

	archive := buildTestZIP(t,
		testZIPEntry{name: "../outside.txt", body: []byte("ignored"), method: zip.Deflate},
		testZIPEntry{name: "word/document.xml", body: wrapWordXML(`<w:p><w:t>InsecureSiblingOK</w:t></w:p>`), method: zip.Deflate},
	)
	origArchive := slices.Clone(archive)

	got, ok := artifactsafe.ExtractDOCXText(archive)
	if !ok || got != "InsecureSiblingOK" {
		t.Errorf("ExtractDOCXText(insecure sibling path) = (%q, %v), want (\"InsecureSiblingOK\", true)", got, ok)
	}
	if !bytes.Equal(archive, origArchive) {
		t.Errorf("ExtractDOCXText(insecure sibling path) mutated input slice")
	}
}

func TestExtractDOCXText_BoundedAllocationsOnRepeatedTags(t *testing.T) {
	// Do not call t.Parallel: testing.AllocsPerRun requires serial execution.
	cases := []struct {
		name string
		xml  []byte
	}{
		{
			name: "repeated_empty_p_tags_10mib",
			xml:  []byte(strings.Repeat("<w:p>", (10*1024*1024)/5)),
		},
		{
			name: "repeated_empty_t_tags_10mib",
			xml:  []byte(strings.Repeat("<w:t></w:t>", (10*1024*1024)/11)),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			archive := buildDeflateDOCX(t, tc.xml)
			var (
				got string
				ok  bool
			)
			allocs := testing.AllocsPerRun(1, func() {
				got, ok = artifactsafe.ExtractDOCXText(archive)
			})
			if !ok || got != "" {
				t.Fatalf("ExtractDOCXText(%s) = (%q, %v), want (\"\", true)", tc.name, got, ok)
			}
			const maxAllocs = 5000
			if allocs > maxAllocs {
				t.Errorf("ExtractDOCXText(%s) allocations = %.0f, want <= %d", tc.name, allocs, maxAllocs)
			}
		})
	}
}
