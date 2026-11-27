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

package bashtool

import (
	"errors"
	"strings"
)

// The two ways splitWords fails. Neither text reaches the model.
var (
	errUnterminatedQuote = errors.New("no closing quotation")
	errTrailingEscape    = errors.New("no escaped character")
)

// splitWords splits s into words with POSIX shell quoting rules, no
// comments, and only space, tab, carriage return and newline as separators. Outside quotes a backslash makes the next character literal,
// a newline included. Inside single quotes every character is literal.
// Inside double quotes a backslash escapes only '"' and '\' and is kept
// before any other character. A quoted empty string is a word. Nothing is
// expanded: "$HOME", "|" and "#" are ordinary characters.
//
// splitWords works on bytes, so non-ASCII text and invalid UTF-8 pass
// through unchanged. It returns errUnterminatedQuote for a quote that is
// never closed and errTrailingEscape for a backslash at the end of s.
func splitWords(s string) ([]string, error) {
	var words []string
	var word strings.Builder
	// inWord is true once the current word has started, even if it is still
	// empty, as after an opening quote.
	inWord := false
	for i := 0; i < len(s); i++ {
		switch c := s[i]; c {
		case ' ', '\t', '\r', '\n':
			if inWord {
				words = append(words, word.String())
				word.Reset()
				inWord = false
			}
		case '\\':
			i++
			if i == len(s) {
				return nil, errTrailingEscape
			}
			word.WriteByte(s[i])
			inWord = true
		case '\'':
			end := strings.IndexByte(s[i+1:], '\'')
			if end < 0 {
				return nil, errUnterminatedQuote
			}
			word.WriteString(s[i+1 : i+1+end])
			i += 1 + end
			inWord = true
		case '"':
			end, err := readDoubleQuoted(&word, s[i+1:])
			if err != nil {
				return nil, err
			}
			i += 1 + end
			inWord = true
		default:
			word.WriteByte(c)
			inWord = true
		}
	}
	if inWord {
		words = append(words, word.String())
	}
	return words, nil
}

// readDoubleQuoted appends to word the text of a double-quoted string whose
// opening quote precedes s, and returns the index in s of the closing quote.
func readDoubleQuoted(word *strings.Builder, s string) (int, error) {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == '"' {
			return i, nil
		}
		if c == '\\' && i+1 < len(s) {
			if next := s[i+1]; next == '"' || next == '\\' {
				i++
				c = next
			}
		}
		word.WriteByte(c)
	}
	return 0, errUnterminatedQuote
}
