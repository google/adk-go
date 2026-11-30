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

// Package artifactsafe converts artifact parts into representations safe to
// include in LLM requests and provides shared MIME and filename predicates.
package artifactsafe

import (
	"fmt"
	"path"
	"strings"
	"unicode/utf8"

	"google.golang.org/genai"
)

// SafePartForLLM converts part into a representation safe to send to Gemini,
// using artifactName for filename suffix heuristics and placeholder messages.
//
// Preconditions: artifactName is the model-supplied artifact name (for user-facing
// messages and extension checks). part may be nil; if non-nil, its fields and
// InlineData.Data slice are treated as read-only.
//
// Postconditions:
//   - If part is nil, returns nil.
//   - If part.InlineData is nil, returns part unchanged without copying.
//   - If part.InlineData's normalized lowercase MIME type is accepted inline by
//     Gemini (image/*, audio/*, video/*, or application/pdf, excluding SVG/XML
//     image subtypes), returns part unchanged when its base media type is
//     already trimmed and lowercase, or otherwise returns a shallow copy of part
//     and InlineData with the base media type trimmed and lowercased while
//     preserving any trailing parameters.
//   - Otherwise, an empty/whitespace normalized MIME type defaults to
//     "application/octet-stream".
//   - If part.InlineData.Data is nil, returns a text part with
//     "[Artifact: <artifactName>, type: <MIME>. No inline data was provided.]".
//   - If the artifact is a DOCX candidate and ExtractDOCXText succeeds, returns
//     a text part holding the extracted text (which may be empty).
//   - If IsTextLikeMIMEType(mime) or HasTextFileExtension(artifactName), returns
//     a text part decoded as UTF-8 replacing each maximal invalid subpart with U+FFFD.
//   - Otherwise returns a text part with
//     "[Binary artifact: <artifactName>, type: <MIME>, size: <S> KB. Content cannot be displayed inline.]"
//     formatted with one decimal place.
//
// Zero value: N/A (package-level function; passing nil returns nil).
// Failure: never fails or returns an error; malformed DOCX archives fall through
// to text-like or binary placeholder conversion.
// Concurrency: safe for concurrent use as long as the caller does not mutate part.
func SafePartForLLM(part *genai.Part, artifactName string) *genai.Part {
	if part == nil || part.InlineData == nil {
		return part
	}
	rawMIME := NormalizeMIMEType(part.InlineData.MIMEType)
	if IsGeminiInlineMIMEType(rawMIME) {
		canonicalMIME := canonicalInlineMIMEType(part.InlineData.MIMEType, rawMIME)
		if part.InlineData.MIMEType == canonicalMIME {
			return part
		}
		blobCopy := *part.InlineData
		blobCopy.MIMEType = canonicalMIME
		partCopy := *part
		partCopy.InlineData = &blobCopy
		return &partCopy
	}
	mime := rawMIME
	if mime == "" {
		mime = "application/octet-stream"
	}
	if part.InlineData.Data == nil {
		return genai.NewPartFromText(fmt.Sprintf(
			"[Artifact: %s, type: %s. No inline data was provided.]",
			artifactName, mime,
		))
	}
	data := part.InlineData.Data
	if isDOCXCandidate(mime, artifactName) {
		if text, ok := ExtractDOCXText(data); ok {
			return genai.NewPartFromText(text)
		}
	}
	if IsTextLikeMIMEType(mime) || HasTextFileExtension(artifactName) {
		return genai.NewPartFromText(decodeUTF8Replace(data))
	}
	sizeKB := float64(len(data)) / 1024.0
	return genai.NewPartFromText(fmt.Sprintf(
		"[Binary artifact: %s, type: %s, size: %.1f KB. Content cannot be displayed inline.]",
		artifactName, mime, sizeKB,
	))
}

func canonicalInlineMIMEType(originalMIME, normalizedBase string) string {
	_, params, hasSemi := strings.Cut(originalMIME, ";")
	if !hasSemi {
		return normalizedBase
	}
	return normalizedBase + ";" + params
}

// NormalizeMIMEType strips parameters starting at the first ';', trims
// surrounding Unicode whitespace, and lowercases the media type.
// Zero value: "" returns "". Total for any string; safe for concurrent use.
func NormalizeMIMEType(mimeType string) string {
	mediaType, _, _ := strings.Cut(mimeType, ";")
	return strings.ToLower(strings.TrimSpace(mediaType))
}

// IsGeminiInlineMIMEType reports whether normalizedMIME is accepted inline by
// Gemini (image/*, audio/*, video/*, or application/pdf, excluding image/svg,
// image/svg+xml, and image/xml). Callers are responsible for passing a
// normalized lowercase MIME type (such as from NormalizeMIMEType).
// Zero value: "" returns false. Total for any string; safe for concurrent use.
func IsGeminiInlineMIMEType(normalizedMIME string) bool {
	switch normalizedMIME {
	case "image/svg", "image/svg+xml", "image/xml":
		return false
	case "application/pdf":
		return true
	}
	return strings.HasPrefix(normalizedMIME, "image/") ||
		strings.HasPrefix(normalizedMIME, "audio/") ||
		strings.HasPrefix(normalizedMIME, "video/")
}

// IsTextLikeMIMEType reports whether normalizedMIME is text/* or one of the
// explicit text-like media types (application/csv, application/json,
// application/svg+xml, application/xml, image/svg, image/svg+xml, image/xml).
// Callers are responsible for passing a normalized lowercase MIME type (such as
// from NormalizeMIMEType).
// Zero value: "" returns false. Total for any string; safe for concurrent use.
func IsTextLikeMIMEType(normalizedMIME string) bool {
	if strings.HasPrefix(normalizedMIME, "text/") {
		return true
	}
	switch normalizedMIME {
	case "application/csv", "application/json", "application/svg+xml", "application/xml",
		"image/svg", "image/svg+xml", "image/xml":
		return true
	}
	return false
}

// HasTextFileExtension reports whether name ends case-insensitively with
// .csv, .txt, .json, or .xml.
// Zero value: "" returns false. Total for any string; safe for concurrent use.
func HasTextFileExtension(name string) bool {
	switch strings.ToLower(path.Ext(name)) {
	case ".csv", ".txt", ".json", ".xml":
		return true
	}
	return false
}

func isDOCXCandidate(mime, artifactName string) bool {
	switch mime {
	case "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
		"application/octet-stream":
		return true
	}
	return strings.HasSuffix(strings.ToLower(artifactName), ".docx")
}

// decodeUTF8Replace decodes b as UTF-8, replacing each maximal invalid subpart
// per Unicode Standard Section 3.9 Table 3-7 with U+FFFD.
func decodeUTF8Replace(b []byte) string {
	if utf8.Valid(b) {
		return string(b)
	}
	var sb strings.Builder
	sb.Grow(len(b))
	for i := 0; i < len(b); {
		r, size := utf8.DecodeRune(b[i:])
		if r == utf8.RuneError && size == 1 {
			sb.WriteRune(utf8.RuneError)
			i += invalidSubpartLen(b[i:])
			continue
		}
		sb.WriteRune(r)
		i += size
	}
	return sb.String()
}

// invalidSubpartLen returns the byte length (1, 2, or 3) of the maximal
// well-formed UTF-8 prefix starting at b[0], given that b does not start with a
// valid UTF-8 rune.
func invalidSubpartLen(b []byte) int {
	if len(b) < 2 {
		return 1
	}
	b0 := b[0]
	if b0 < 0xE0 || b0 > 0xF4 {
		return 1
	}
	min2, max2 := byte(0x80), byte(0xBF)
	switch b0 {
	case 0xE0:
		min2 = 0xA0
	case 0xED:
		max2 = 0x9F
	case 0xF0:
		min2 = 0x90
	case 0xF4:
		max2 = 0x8F
	}
	if b[1] < min2 || b[1] > max2 {
		return 1
	}
	if b0 >= 0xF0 && len(b) >= 3 && b[2] >= 0x80 && b[2] <= 0xBF {
		return 3
	}
	return 2
}
