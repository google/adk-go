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

package sqlitememory

import (
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/cases"
	"golang.org/x/text/language"
	"golang.org/x/text/unicode/norm"
	"golang.org/x/text/unicode/runenames"
	"google.golang.org/genai"
)

func eventSearchText(content *genai.Content, maxBytes int) (string, bool) {
	var parts []string
	for _, part := range content.Parts {
		if part == nil || part.Thought {
			continue
		}
		if text := strings.TrimFunc(strings.ReplaceAll(part.Text, "\n", " "), isSpace); text != "" {
			parts = append(parts, text)
		}
	}
	if len(parts) == 0 {
		return "", false
	}
	text := norm.NFC.String(strings.Join(parts, " "))
	// Split before lowercasing, which can introduce a combining mark (e.g. U+0130).
	text = cases.Lower(language.Und).String(splitScriptRuns(text))
	if len(text) <= maxBytes {
		return text, true
	}
	for maxBytes > 0 && !utf8.RuneStart(text[maxBytes]) {
		maxBytes--
	}
	return text[:maxBytes], true
}

func splitScriptRuns(text string) string {
	if isASCII(text) {
		return text
	}
	var out []string
	for _, word := range strings.FieldsFunc(text, isSpace) {
		if isASCII(word) {
			out = append(out, word)
			continue
		}
		// A mark stays in the run of the character before it; one with no
		// character before it, such as U+FE0F, is dropped.
		word = strings.TrimLeftFunc(word, isMark)
		if word == "" {
			continue
		}
		start := 0
		var latin bool
		for i, r := range word {
			if isMark(r) {
				continue
			}
			next := isLatin(r)
			if i > 0 && next != latin {
				out = append(out, word[start:i])
				start = i
			}
			latin = next
		}
		out = append(out, word[start:])
	}
	return strings.Join(out, " ")
}

func isMark(r rune) bool {
	return r >= utf8.RuneSelf && unicode.IsMark(r)
}

func isASCII(text string) bool {
	for i := range len(text) {
		if text[i] >= utf8.RuneSelf {
			return false
		}
	}
	return true
}

func isLatin(r rune) bool {
	if r < utf8.RuneSelf {
		return unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_'
	}
	return strings.HasPrefix(runenames.Name(r), "LATIN")
}

func isSpace(r rune) bool {
	// Python also treats the four ASCII separators as whitespace.
	return unicode.IsSpace(r) || (r >= '\x1c' && r <= '\x1f')
}

func extractTokens(query string) []string {
	query = splitScriptRuns(norm.NFC.String(query))
	words := strings.FieldsFunc(query, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r) && r != '_' && r != '%' && !unicode.IsMark(r)
	})
	var tokens []string
	seen := make(map[string]bool, len(words))
	lower := cases.Lower(language.Und)
	for _, word := range words {
		token := lower.String(strings.TrimLeftFunc(word, unicode.IsMark))
		if token != "" && !seen[token] {
			seen[token] = true
			tokens = append(tokens, token)
		}
	}
	return tokens
}

func hasUnspacedScript(token string) bool {
	for _, r := range token {
		if r < utf8.RuneSelf {
			continue
		}
		name := runenames.Name(r)
		// runenames gives algorithmic CJK and Hangul names as range labels.
		if strings.HasPrefix(name, "<CJK Ideograph") || name == "<Hangul Syllable>" ||
			strings.Contains(name, "CJK COMPATIBILITY IDEOGRAPH") || strings.Contains(name, "HIRAGANA") ||
			strings.Contains(name, "KATAKANA") || strings.Contains(name, "HANGUL") || strings.Contains(name, "THAI") {
			return true
		}
	}
	return false
}
