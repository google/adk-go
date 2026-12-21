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

package openapitoolset

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"strings"
	"unicode/utf16"
	"unicode/utf8"

	"golang.org/x/text/encoding"
	"golang.org/x/text/encoding/ianaindex"
	"golang.org/x/text/encoding/unicode"
)

// decodeText returns body as text, decoded by the charset that declaredCharset reads from
// contentType; UTF-8 when there is none or lookupCharset does not know it. Total: bytes the
// charset cannot decode become U+FFFD. Deterministic and safe for concurrent use.
func decodeText(contentType string, body []byte) string {
	enc := lookupCharset(declaredCharset(contentType))
	if enc == nil || enc == unicode.UTF8 {
		return decodeUTF8(body)
	}
	text, err := enc.NewDecoder().Bytes(body)
	if err != nil {
		return decodeUTF8(body)
	}
	return string(text)
}

// decodeUTF8 decodes b as UTF-8, replacing each maximal invalid subpart with
// U+FFFD without normalizing "\r\n" or "\r" line endings.
func decodeUTF8(b []byte) string {
	if len(b) == 0 {
		return ""
	}
	text, err := unicode.UTF8.NewDecoder().Bytes(b)
	if err != nil {
		return strings.ToValidUTF8(string(b), "\uFFFD")
	}
	return string(text)
}

// declaredCharset returns the lower-cased value of the first charset parameter of contentType,
// or "" when there is none or its value holds a byte outside ASCII. Total.
//
// The scan is lenient: the header is split at each ';' outside double quotes (a '"' not
// preceded by a backslash opens or closes a quote, and an unterminated quote runs to the end),
// each part is read as name=value at its first '=', and the first part named charset in any
// case decides, wherever it stands. Surrounding double quotes are removed from the value.
func declaredCharset(contentType string) string {
	for _, part := range splitUnquoted(contentType) {
		name, value, _ := strings.Cut(part, "=")
		if !strings.EqualFold(strings.TrimSpace(name), "charset") {
			continue
		}
		if strings.IndexFunc(value, func(r rune) bool { return r >= utf8.RuneSelf }) >= 0 {
			return ""
		}
		value = strings.TrimSpace(value)
		if len(value) >= 2 && value[0] == '"' && value[len(value)-1] == '"' {
			value = value[1 : len(value)-1]
		}
		return strings.ToLower(value)
	}
	return ""
}

// splitUnquoted splits s at each ';' that is not inside double quotes.
func splitUnquoted(s string) []string {
	var parts []string
	quoted := false
	start := 0
	for i := range len(s) {
		switch {
		case s[i] == '"' && (i == 0 || s[i-1] != '\\'):
			quoted = !quoted
		case s[i] == ';' && !quoted:
			parts = append(parts, s[start:i])
			start = i + 1
		}
	}
	return append(parts, s[start:])
}

// lookupCharset returns a new decoder source for a declared charset name, or nil when none is
// known. Total.
//
// The name is also normalized: case folded, every run of characters other than ASCII letters,
// ASCII digits and '.' collapsed to one '_', and such runs at either end dropped, so
// "'ISO-8859-1'" and "<utf-8>" resolve. "utf-16" is little-endian unless the body starts with a
// byte order mark. Otherwise the candidates are tried in order in the IANA registry: the name
// case folded with surrounding white space and quotes removed (so registered names that hold
// ':' or '+', such as "ISO_8859-1:1987", resolve as written), the normalized name, the same
// with '_' read as '-', and that form rewritten by charsetAlias. A registered name without a
// decoder counts as unknown.
func lookupCharset(name string) encoding.Encoding {
	trimmed := strings.ToLower(strings.Trim(name, " \t'\""))
	name = normalizeCharsetName(name)
	if name == "" {
		return nil
	}
	dashed := strings.ReplaceAll(name, "_", "-")
	if dashed == "utf-16" {
		return unicode.UTF16(unicode.LittleEndian, unicode.UseBOM)
	}
	for _, candidate := range []string{trimmed, name, dashed, charsetAlias(dashed)} {
		enc, err := ianaindex.IANA.Encoding(candidate)
		if err == nil && enc != nil && enc != encoding.Replacement {
			return enc
		}
	}
	return nil
}

// normalizeCharsetName folds name to lower case and collapses every run of characters other
// than ASCII letters, ASCII digits and '.' into one '_', dropping such runs at either end.
func normalizeCharsetName(name string) string {
	var b strings.Builder
	pending := false
	for i := range len(name) {
		c := name[i]
		if 'A' <= c && c <= 'Z' {
			c += 'a' - 'A'
		}
		if !('a' <= c && c <= 'z' || '0' <= c && c <= '9' || c == '.') {
			pending = true
			continue
		}
		if pending && b.Len() > 0 {
			b.WriteByte('_')
		}
		pending = false
		b.WriteByte(c)
	}
	return b.String()
}

// charsetAlias rewrites a common charset name that the IANA registry does not list to the
// registered name of the same table, or returns "" when it has no rewrite. gb2312 is read as
// GBK, its superset.
func charsetAlias(name string) string {
	switch name {
	case "ascii":
		return "us-ascii"
	case "latin-1":
		return "iso-8859-1"
	case "utf8":
		return "utf-8"
	case "gb2312":
		return "gbk"
	}
	if len(name) == 6 && strings.HasPrefix(name, "cp125") && '0' <= name[5] && name[5] <= '8' {
		return "windows-" + name[2:]
	}
	if rest, ok := strings.CutPrefix(name, "iso8859-"); ok {
		return "iso-8859-" + rest
	}
	return ""
}

// jsonText returns body as UTF-8 JSON text and true. It reads the encoding from the first
// bytes: a UTF-32 or UTF-16 byte-order mark, or the zero bytes that UTF-32 or UTF-16 text has
// in its first four (or only two) bytes; otherwise UTF-8 after a leading UTF-8 byte-order
// mark. It returns false when the bytes are not valid UTF-8 in that last case, and when a
// UTF-16 or UTF-32 body holds an invalid sequence (an unpaired surrogate, an odd trailing byte,
// a UTF-32 unit above U+10FFFF or in the surrogate range): such a body is text, not JSON.
func jsonText(body []byte) ([]byte, bool) {
	b := body
	switch {
	case bytes.HasPrefix(b, []byte{0, 0, 0xfe, 0xff}):
		return utf32Text(b[4:], binary.BigEndian)
	case bytes.HasPrefix(b, []byte{0xff, 0xfe, 0, 0}):
		return utf32Text(b[4:], binary.LittleEndian)
	case bytes.HasPrefix(b, []byte{0xfe, 0xff}):
		return utf16Text(b[2:], binary.BigEndian)
	case bytes.HasPrefix(b, []byte{0xff, 0xfe}):
		return utf16Text(b[2:], binary.LittleEndian)
	case bytes.HasPrefix(b, []byte{0xef, 0xbb, 0xbf}):
		b = b[3:]
	case len(b) >= 4 && b[0] == 0:
		if b[1] != 0 {
			return utf16Text(b, binary.BigEndian)
		}
		return utf32Text(b, binary.BigEndian)
	case len(b) >= 4 && b[1] == 0:
		if b[2] != 0 || b[3] != 0 {
			return utf16Text(b, binary.LittleEndian)
		}
		return utf32Text(b, binary.LittleEndian)
	case len(b) == 2 && b[0] == 0:
		return utf16Text(b, binary.BigEndian)
	case len(b) == 2 && b[1] == 0:
		return utf16Text(b, binary.LittleEndian)
	}
	return b, utf8.Valid(b)
}

// utf16Text returns b, UTF-16 text in byte order order, as UTF-8 and true, or false when b
// has an odd length or an unpaired surrogate.
func utf16Text(b []byte, order binary.ByteOrder) ([]byte, bool) {
	if len(b)%2 != 0 {
		return nil, false
	}
	out := make([]byte, 0, len(b))
	for i := 0; i < len(b); i += 2 {
		r := rune(order.Uint16(b[i:]))
		if utf16.IsSurrogate(r) {
			if i+3 >= len(b) {
				return nil, false
			}
			r = utf16.DecodeRune(r, rune(order.Uint16(b[i+2:])))
			if r == utf8.RuneError {
				return nil, false
			}
			i += 2
		}
		out = utf8.AppendRune(out, r)
	}
	return out, true
}

// utf32Text returns b, UTF-32 text in byte order order, as UTF-8 and true, or false when the
// length of b is not a multiple of four or a unit is above U+10FFFF or a surrogate.
func utf32Text(b []byte, order binary.ByteOrder) ([]byte, bool) {
	if len(b)%4 != 0 {
		return nil, false
	}
	out := make([]byte, 0, len(b))
	for i := 0; i < len(b); i += 4 {
		u := order.Uint32(b[i:])
		if u > utf8.MaxRune || utf16.IsSurrogate(rune(u)) {
			return nil, false
		}
		out = utf8.AppendRune(out, rune(u))
	}
	return out, true
}

// decodeJSON returns the JSON value in body, or ok=false when body is not a JSON document:
// jsonText, then json.Unmarshal of its text.
func decodeJSON(body []byte) (v any, ok bool) {
	text, ok := jsonText(body)
	if !ok {
		return nil, false
	}
	if err := json.Unmarshal(text, &v); err != nil {
		return nil, false
	}
	return v, true
}
