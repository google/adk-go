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
	"regexp"
	"strings"
)

var (
	nonAlphanumeric  = regexp.MustCompile(`[^a-zA-Z0-9]+`)
	lowerThenUpper   = regexp.MustCompile(`([a-z0-9])([A-Z])`)
	acronymThenWord  = regexp.MustCompile(`([A-Z]+)([A-Z][a-z])`)
	underscoreRunsRe = regexp.MustCompile(`_+`)
)

// toSnakeCase converts s to snake_case: runs of characters other than ASCII
// letters and digits become "_", "_" separates a lower-case letter or digit
// from a following capital and an acronym from a following word, and the
// result is lower-cased with runs of "_" collapsed and leading and trailing
// "_" removed.
func toSnakeCase(s string) string {
	s = nonAlphanumeric.ReplaceAllString(s, "_")
	s = lowerThenUpper.ReplaceAllString(s, "${1}_${2}")
	s = acronymThenWord.ReplaceAllString(s, "${1}_${2}")
	s = strings.ToLower(s)
	s = underscoreRunsRe.ReplaceAllString(s, "_")
	return strings.Trim(s, "_")
}

// maxToolNameLen is the longest tool name, in characters, that a tool gets
// from its operation. Gemini limits function names to 64 characters.
const maxToolNameLen = 60

// truncateRunes returns the first n characters of s.
func truncateRunes(s string, n int) string {
	count := 0
	for i := range s {
		if count == n {
			return s[:i]
		}
		count++
	}
	return s
}

// reservedParamNames holds the 35 parameter names that get the prefix
// "param_": False, None, True, and, as, assert, async, await, break, class,
// continue, def, del, elif, else, except, finally, for, from, global, if,
// import, in, is, lambda, nonlocal, not, or, pass, raise, return, try, while,
// with and yield. The declaration keeps the prefix.
var reservedParamNames = map[string]bool{
	"False": true, "None": true, "True": true, "and": true, "as": true, "assert": true,
	"async": true, "await": true, "break": true, "class": true, "continue": true, "def": true,
	"del": true, "elif": true, "else": true, "except": true, "finally": true, "for": true,
	"from": true, "global": true, "if": true, "import": true, "in": true, "is": true,
	"lambda": true, "nonlocal": true, "not": true, "or": true, "pass": true, "raise": true,
	"return": true, "try": true, "while": true, "with": true, "yield": true,
}

// prefixReservedParamName returns "param_" + s when s is in
// reservedParamNames, and s otherwise.
func prefixReservedParamName(s string) string {
	if reservedParamNames[s] {
		return "param_" + s
	}
	return s
}
