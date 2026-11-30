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

package artifactsafe

import (
	"archive/zip"
	"bytes"
	"compress/bzip2"
	"errors"
	"io"
	"regexp"
	"strings"
)

const (
	zipMethodBZIP2      = 12
	maxDOCXXMLBytes     = 10 * 1024 * 1024
	docxDocumentXMLPath = "word/document.xml"
)

var docxNamespaceRe = regexp.MustCompile(`xmlns:([\p{L}\p{N}_]+)="http://schemas\.openxmlformats\.org/wordprocessingml/2006/main"`)

func newBZIP2Reader(r io.Reader) io.ReadCloser {
	return io.NopCloser(bzip2.NewReader(r))
}

// ExtractDOCXText extracts paragraph text from a DOCX ZIP payload.
//
// Preconditions: data may be nil or arbitrary bytes; it is not mutated.
//
// Postconditions: If data is a ZIP archive containing an entry named exactly
// "word/document.xml" (selecting the last matching entry in central-directory
// zr.File order if duplicates exist) whose first 10 MiB (10 * 1024 * 1024 bytes)
// can be opened, read, and checksum-verified (including an additional 1-byte
// Read to reach EOF and trigger archive/zip CRC32 verification when exactly 10 MiB
// are read; supporting stored, Deflate, and bzip2 compression), returns (text, true).
// Inside the extracted UTF-8 XML (invalid bytes dropped), every <P:p[^>]*> split
// piece with at least one <P:t[^>]*>([^<]*)</P:t> match (len(matches) > 0,
// preserving empty "" entries from <P:t></P:t> runs) is joined with "\n",
// returning "" when zero <P:t> elements match. Otherwise returns ("", false).
//
// Zero value: N/A (package-level function; nil or empty data returns ("", false)).
// Failure: returns ("", false) on any ZIP format, missing entry, unsupported
// compression (including encrypted entries or LZMA), decompression error, or
// CRC32 checksum mismatch.
// Concurrency: safe for concurrent use; registers bzip2 decompression per reader
// with no package-level mutable state.
func ExtractDOCXText(data []byte) (string, bool) {
	zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil && (!errors.Is(err, zip.ErrInsecurePath) || zr == nil) {
		return "", false
	}
	zr.RegisterDecompressor(zipMethodBZIP2, newBZIP2Reader)

	var target *zip.File
	for _, f := range zr.File {
		if f.Name == docxDocumentXMLPath {
			target = f
		}
	}
	if target == nil {
		return "", false
	}
	if target.Flags&0x1 != 0 {
		return "", false
	}

	rc, err := target.Open()
	if err != nil {
		return "", false
	}
	defer func() { _ = rc.Close() }()

	b, err := io.ReadAll(io.LimitReader(rc, maxDOCXXMLBytes))
	if err == nil && len(b) == maxDOCXXMLBytes {
		var extra [1]byte
		if _, eofErr := rc.Read(extra[:]); eofErr != nil && eofErr != io.EOF {
			err = eofErr
		}
	}
	if err != nil {
		return "", false
	}

	xmlContent := strings.ToValidUTF8(string(b), "")
	prefix := "w"
	if m := docxNamespaceRe.FindStringSubmatch(xmlContent); len(m) > 1 {
		prefix = m[1]
	}

	return extractParagraphs(xmlContent, prefix), true
}

// extractParagraphs scans xmlContent in one linear pass, joining the text of
// each <P:p...> segment that contains at least one <P:t...>...</P:t> run with
// "\n".
func extractParagraphs(xmlContent, prefix string) string {
	pOpen := "<" + prefix + ":p"
	tOpen := "<" + prefix + ":t"
	tClose := "</" + prefix + ":t>"

	var out strings.Builder
	hasParagraph := false
	for rem := xmlContent; ; {
		idx := strings.Index(rem, pOpen)
		if idx < 0 {
			extractPieceText(&out, &hasParagraph, rem, tOpen, tClose)
			break
		}
		gtRel := strings.IndexByte(rem[idx+len(pOpen):], '>')
		if gtRel < 0 {
			extractPieceText(&out, &hasParagraph, rem, tOpen, tClose)
			break
		}
		extractPieceText(&out, &hasParagraph, rem[:idx], tOpen, tClose)
		rem = rem[idx+len(pOpen)+gtRel+1:]
	}
	return out.String()
}

func extractPieceText(out *strings.Builder, hasParagraph *bool, piece, tOpen, tClose string) {
	minMatchLen := len(tOpen) + 1 + len(tClose)
	matched := false
	for rem := piece; len(rem) >= minMatchLen; {
		idx := strings.Index(rem, tOpen)
		if idx < 0 {
			return
		}
		afterOpen := idx + len(tOpen)
		gtRel := strings.IndexByte(rem[afterOpen:], '>')
		if gtRel < 0 {
			return
		}
		textStart := afterOpen + gtRel + 1
		ltRel := strings.IndexByte(rem[textStart:], '<')
		if ltRel < 0 {
			return
		}
		textEnd := textStart + ltRel
		if !strings.HasPrefix(rem[textEnd:], tClose) {
			rem = rem[textEnd:]
			continue
		}
		if !matched {
			if *hasParagraph {
				out.WriteByte('\n')
			}
			*hasParagraph = true
			matched = true
		}
		out.WriteString(rem[textStart:textEnd])
		rem = rem[textEnd+len(tClose):]
	}
}
