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
	"slices"
	"strings"
	"unicode"
)

// Refusal texts the model reads.
const (
	textRequired        = "Command is required."
	textUnableToParse   = "Unable to parse command."
	textBlockedOperator = "Command contains blocked operator: "
	textBlockedPrefix   = "Command blocked. Permitted prefixes are: "
)

// policy decides, without running anything, whether a command may be sent
// for confirmation. It is immutable once built.
type policy struct {
	// allowAll is set when the allowlist is nil or holds the entry "*".
	allowAll bool
	// prefixes holds the words of each usable allowlist entry, in order.
	prefixes [][]string
	// listed is the text that names the allowlist in the refusal and the
	// description: the entries with leading and trailing whitespace (see
	// isSpaceOrSeparator) stripped, blank ones left out, joined with ", ",
	// or "<none>".
	listed    string
	operators []string
}

// newPolicy builds the policy of an allowlist and a list of blocked
// operators. A nil allowlist allows every command; a non-nil empty one
// allows none. An entry that cannot be split into words, or has none, never
// matches, but is still listed when it is not blank. newPolicy keeps no
// reference to either slice.
func newPolicy(allowed, operators []string) policy {
	p := policy{operators: slices.Clone(operators)}
	if allowed == nil {
		p.allowAll = true
	}
	var listed []string
	for _, entry := range allowed {
		if entry == "*" {
			p.allowAll = true
		}
		if trimmed := strings.TrimFunc(entry, isSpaceOrSeparator); trimmed != "" {
			listed = append(listed, trimmed)
		}
		words, err := splitWords(entry)
		if err != nil || len(words) == 0 {
			continue
		}
		p.prefixes = append(p.prefixes, words)
	}
	p.listed = "<none>"
	if len(listed) > 0 {
		p.listed = strings.Join(listed, ", ")
	}
	return p
}

// check returns the words to run command with, or the text that refuses it.
// The checks run in this order: a blank command, then the blocked
// operators as substrings of the whole command, then the allowlist. A
// command that cannot be split is refused under every policy, before the
// user is asked to confirm it.
func (p policy) check(command string) (argv []string, refusal string) {
	stripped := strings.TrimFunc(command, isSpaceOrSeparator)
	if stripped == "" {
		return nil, textRequired
	}
	for _, op := range p.operators {
		if strings.Contains(command, op) {
			return nil, textBlockedOperator + op
		}
	}
	argv, err := splitWords(command)
	if err != nil {
		return nil, textUnableToParse
	}
	if p.allowAll {
		return argv, ""
	}
	// The allowlist is matched against the stripped command, and the command
	// runs as sent; the two split alike except when the command starts or
	// ends with whitespace that splitWords does not separate on, such as
	// "\v".
	words, err := splitWords(stripped)
	if err != nil {
		return nil, textUnableToParse
	}
	for _, prefix := range p.prefixes {
		if len(words) >= len(prefix) && slices.Equal(words[:len(prefix)], prefix) {
			return argv, ""
		}
	}
	return nil, textBlockedPrefix + p.listed
}

// isSpaceOrSeparator reports whether r is trimmed from the ends of a command
// or an allowlist entry: a character unicode.IsSpace accepts, or one of the
// information separators U+001C to U+001F.
func isSpaceOrSeparator(r rune) bool {
	return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f)
}
