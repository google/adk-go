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

package agentanalytics

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"google.golang.org/adk/v2/session"
)

const (
	redactedValue                    = "[REDACTED]"
	redactedURIPlaceholder           = "[REDACTED_SENSITIVE_URI]"
	redactedSensitiveTextPlaceholder = "[REDACTED_SENSITIVE_TEXT]"
	formattingFailedPlaceholder      = "[FORMATTER_FAILED]"
	unparseableJSONPlaceholder       = "[UNPARSEABLE_JSON_BLOB]"

	maxInspectableJSONTextBytes  = 4_000_000 // adk-python _MAX_JSON_INSPECT_CHARS
	maxCanonicalUnescapePasses   = 4
	maxQuotedFragmentsPerInspect = 64
	maxRedactionPasses           = 4
	maxBasicCredentialBytes      = 16 * 1024
	maxNestedKeyLen              = 128
	maxRewriteGrowth             = 8
	maxRewriteSlack              = 4096

	regexpSpace        = "\t\n\f\r "
	delimSpace         = "\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\v\f\r\x0e\x0f\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f \x7f"
	closingPunctuation = `}])"'\:.`
)

var (
	authHeaderRe    = regexp.MustCompile(`(?im)\b((?:proxy[_-])?author[i\x{0130}]zat[i\x{0130}]on|x[_-]ap[i\x{0130}][_-]key|ap[i\x{0130}][_-]key)[ \t]*:[ \t]*[^\s\r\n][^\r\n]*`)
	authHeaderKeyRe = regexp.MustCompile(`(?i)\b(?:(?:proxy[_-])?author[i\x{0130}]zat[i\x{0130}]on|x[_-]ap[i\x{0130}][_-]key|ap[i\x{0130}][_-]key)[ \t]*:`)
	bearerTokenRe   = regexp.MustCompile(`(?i)\b(bearer)\s+("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|\[[^\]\r\n\s]+\][^\s,;)"']*|[^\s,;)"'\]]+)`)
	basicTokenRe    = regexp.MustCompile(`(?i)\b(basic)\s+([A-Za-z0-9+/]+={0,2})`)

	// jsonKeyPrefixRe stops right at ":" so FindAllStringSubmatchIndex never
	// consumes adjacent keys; Go-side isValidJSONPatternKey filters candidates.
	jsonKeyPrefixRe   = regexp.MustCompile(`"[\s\p{Z}]*([^"'\s\r\n,}](?:[^"'\r\n,}]*?[^"'\s\r\n,}])?)[\s\p{Z}]*"\s*:`)
	textKeyEndRe      = regexp.MustCompile(`(?i)(?:^|[^0-9A-Za-z_])(` + bareCandidateKeyRegex() + `)$`)
	nestedKeyNameRe   = regexp.MustCompile(`(?i)^(?:\\?["'])?(?:(?:` + regexp.QuoteMeta(session.KeyPrefixUser) + `|` + regexp.QuoteMeta(session.KeyPrefixApp) + `)*)(` + fixedSensitiveKeyRegex() + `)$`)
	compoundKeyNameRe = regexp.MustCompile(`(?i)^(?:\\?["'])?(?:[^\s\\]*[^\w\s\\])?(` + bareCandidateKeyRegex() + `)$`)
	quotedValueRe     = regexp.MustCompile(`^(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|` + escapedQuotedRegex(`"`) + `|` + escapedQuotedRegex(`'`) + `)`)
)

func escapedQuotedRegex(q string) string {
	return `\\` + q + `(?:\\\\(?:\\\\|\\` + q + `|[^\\` + q + `])|\\[^\\` + q + `]|[^\\` + q + `])*\\` + q
}

func trimBOMAndSpace(s string) string {
	return strings.TrimFunc(s, func(r rune) bool { return unicode.IsSpace(r) || r == '\ufeff' })
}

func isKnownSentinel(s string) bool {
	switch s {
	case redactedValue, redactedURIPlaceholder, redactedSensitiveTextPlaceholder,
		formattingFailedPlaceholder, unparseableJSONPlaceholder, inlineDataText,
		binaryDataPlaceholder, circularRefPlaceholder, maxDepthPlaceholder,
		sanitizeBudgetPlaceholder, unsupportedKeyPlaceholder, unsupportedObjPlaceholder:
		return true
	}
	return false
}

// runFixedPoint repeats step while its output changes and still starts with
// "{", "[", or "\"", up to maxRedactionPasses times, failing closed to
// "[REDACTED_SENSITIVE_TEXT]" if it does not settle.
//
// Pass 2 is required when Pass 1 re-serializes nested JSON (with keys sorted)
// and text scrubbing then breaks the inner JSON leaf while leaving the outer
// container valid; for example:
//
//	{"k":"{\"zz_a\":\"access_token='\",\"b_sec\":\"SECRETZQ\",\"c_close\":\"'\",\"z\":\"{\\\"DB_PASSWORD\\\":\\\"p\\\"}\"}"}
//
// Pass 2 fails the corrupted inner leaf closed to "[UNPARSEABLE_JSON_BLOB]"
// instead of leaving "SECRETZQ" exposed. It also ensures idempotency when
// Pass 1 scrubs a URI inside a JSON string to "[REDACTED_SENSITIVE_URI] ...",
// such as {"log":"https://u:p@h/a \"token\":\"SECRET\""}.
func runFixedPoint(in string, step func(s string, laterPass bool) (out string, lost, settled bool)) (string, bool) {
	out, lost, settled := step(in, false)
	for cur, pass := in, 1; !settled && out != cur; pass++ {
		if t := trimBOMAndSpace(out); t != "" && t[0] != '{' && t[0] != '[' && t[0] != '"' {
			break
		}
		if pass == maxRedactionPasses {
			return redactedSensitiveTextPlaceholder, true
		}
		next, nextLost, nextSettled := step(out, true)
		if next == out {
			break
		}
		cur = out
		out = next
		lost = lost || nextLost
		settled = nextSettled
	}
	return out, lost
}

func redactStringValue(str string, depth int, budget *nodeBudget) (string, bool) {
	return redactTextEntry(str, depth, budget, false)
}

func sanitizeRawText(raw string) (string, bool) {
	return redactTextEntry(raw, 0, nil, true)
}

// redactTextEntry runs JSON-aware redaction followed by text-pattern scrubbing
// until fixed point. sanitizeRawText sets checkHarmlessOnFirstPass so malformed
// JSON-like prose (such as "[INFO] ready") stays readable on pass 1, whereas
// redactStringValue (used by smartTruncate) fails malformed "{"/"["/"\"" strings
// closed on pass 1 and only relaxes that check on later passes over output that
// pass 1 already scrubbed.
func redactTextEntry(in string, depth int, budget *nodeBudget, checkHarmlessOnFirstPass bool) (string, bool) {
	return runFixedPoint(in, func(s string, laterPass bool) (string, bool, bool) {
		b := budget
		if b == nil || laterPass {
			b = &nodeBudget{remaining: maxSanitizeNodes}
		}
		redacted, changed, lost := redactJSONTextPass(s, depth, laterPass, b)
		if !changed {
			if scrubbed := scrubErrorText(s); scrubbed != s {
				return scrubbed, true, false
			}
			return s, false, true
		}
		if redacted == unparseableJSONPlaceholder {
			if (checkHarmlessOnFirstPass || laterPass) && isPositivelyHarmlessProse(s, trimBOMAndSpace(s), laterPass) {
				return s, false, true
			}
			return redacted, lost, true
		}
		if scrubbed := scrubErrorText(redacted); scrubbed != redacted {
			if startsWithJSONContainer(s) && !json.Valid([]byte(scrubbed)) {
				return redactedSensitiveTextPlaceholder, true, true
			}
			return scrubbed, true, false
		}
		return redacted, lost, !lost
	})
}

// redactErrorMessage scrubs credentials from an error string before it is
// written to error_message. Valid JSON documents are redacted by key and then
// scrubbed leaf-by-leaf via scrubErrorJSONStrings so a header in one string
// leaf does not erase sibling JSON fields.
func redactErrorMessage(msg string) string {
	out, _ := runFixedPoint(msg, func(s string, laterPass bool) (string, bool, bool) {
		if s == "" || isKnownSentinel(s) {
			return s, false, true
		}
		budget := &nodeBudget{remaining: maxSanitizeNodes}
		trimmed := trimBOMAndSpace(s)
		if strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[") {
			if decoded, sawDup, exceeded, err := unmarshalJSONStrictWithBudget(trimmed, budget); err == nil && !exceeded {
				redacted, valChanged, valLost := redactJSONValue(decoded, 1, laterPass, true, budget)
				if !jsonObjectKeysSettled(redacted, 1) {
					return redactedSensitiveTextPlaceholder, true, true
				}
				scrubbed, strChanged := scrubErrorJSONStrings(redacted, 1)
				if valChanged || sawDup || valLost || strChanged {
					b, err := json.Marshal(scrubbed)
					if err != nil {
						return unparseableJSONPlaceholder, true, true
					}
					return string(b), true, !strChanged && !valLost
				}
				return s, false, true
			}
			if hasAnyCredentialMarker(trimmed) || hasEncodedCredentialMarker(trimmed) || hasCandidateQuotedSensitiveKey(trimmed, 0, false) {
				return unparseableJSONPlaceholder, true, true
			}
		} else if strings.HasPrefix(trimmed, `"`) {
			if redacted, ok, _ := redactJSONTextPass(s, 0, laterPass, budget); ok {
				if redacted == unparseableJSONPlaceholder && isPositivelyHarmlessProse(s, trimmed, laterPass) {
					return s, false, true
				}
				scrubbed := scrubErrorText(redacted)
				return scrubbed, true, scrubbed == redacted
			}
		}
		scrubbed := scrubErrorText(s)
		return scrubbed, scrubbed != s, scrubbed == s
	})
	return out
}

func startsWithJSONContainer(s string) bool {
	t := trimBOMAndSpace(s)
	return strings.HasPrefix(t, "{") || strings.HasPrefix(t, "[")
}

func hasQuotedSensitiveKey(s string, skipRedacted bool) bool {
	if !mayMatchTextPatterns(s) || !strings.ContainsAny(s, "\"'") || !strings.ContainsAny(s, ":=") {
		return false
	}
	for i, prev := 0, -1; i < len(s); i++ {
		if s[i] != '"' && s[i] != '\'' {
			continue
		}
		if prev >= 0 && isValidJSONPatternKey(trimBOMAndSpace(s[prev+1:i])) && followedByKeyDelimiter(s[i+1:], skipRedacted) {
			return true
		}
		prev = i
	}
	return false
}

func hasCandidateQuotedSensitiveKey(s string, depth int, skipRedacted bool) bool {
	if depth > 4 || s == "" {
		return false
	}
	if len(s) > maxInspectableJSONTextBytes {
		s = s[:maxInspectableJSONTextBytes]
	}
	if hasQuotedSensitiveKey(s, skipRedacted) {
		return true
	}
	if canon := canonicalizeCredentialMarker(s); canon != s && hasQuotedSensitiveKey(canon, skipRedacted && !strings.ContainsAny(canon, "{[")) {
		return true
	}
	var quoteChar byte
	start, escaped := 0, false
	for i, b := range []byte(s) {
		if quoteChar == 0 {
			if b == '"' || b == '\'' {
				quoteChar, start, escaped = b, i, false
			}
			continue
		}
		if escaped || b == '\\' {
			escaped = !escaped
			continue
		}
		if b != quoteChar {
			continue
		}
		q, candidate := quoteChar, canonicalizeCredentialMarker(s[start+1:i])
		quoteChar = 0
		if q == '"' {
			var unquoted string
			if json.Unmarshal([]byte(s[start:i+1]), &unquoted) == nil {
				candidate = unquoted
			}
		}
		if (isSensitiveKey(candidate) || isSensitiveKey(canonicalizeCredentialMarker(candidate))) && followedByKeyDelimiter(s[i+1:], skipRedacted) {
			return true
		}
		if strings.ContainsAny(candidate, `"'`) && hasCandidateQuotedSensitiveKey(candidate, depth+1, skipRedacted && !strings.ContainsAny(candidate, "{[")) {
			return true
		}
	}
	return false
}

func followedByKeyDelimiter(rest string, skipRedacted bool) bool {
	sawObfuscated := false
	for i, r := range rest {
		if r <= 0x20 || r == 0x7f || unicode.IsSpace(r) || unicode.In(r, unicode.Z, unicode.Cf) {
			sawObfuscated = sawObfuscated || (r != ' ' && r != '\t' && r != '\n' && r != '\r' && r != '\f')
			continue
		}
		return (r == ':' || r == '=') && (sawObfuscated || !skipRedacted || !isRedactedPlaceholderPrefix(rest[i+1:], true))
	}
	return false
}

func stripLeadingClosers(s, chars string) string {
	for len(s) > 0 {
		if strings.IndexByte(chars, s[0]) >= 0 {
			s = s[1:]
		} else if len(s) >= 2 && s[0] == '\\' && (s[1] == '"' || s[1] == '\'') {
			s = s[2:]
		} else {
			break
		}
	}
	return s
}

func isRedactedPlaceholderPrefix(s string, allowLeadingSpace bool) bool {
	if allowLeadingSpace {
		s = strings.TrimLeftFunc(s, func(r rune) bool { return unicode.IsSpace(r) || unicode.In(r, unicode.Z) })
	}
	for _, q := range []string{`\"`, `\'`, `"`, `'`, ""} {
		if !allowLeadingSpace && q != "" {
			continue
		}
		tail, ok := strings.CutPrefix(s, q+redactedValue+q)
		if !ok {
			continue
		}
		if !allowLeadingSpace {
			tail = stripLeadingClosers(tail, `"'`)
		}
		if tail == "" || strings.IndexByte(regexpSpace, tail[0]) >= 0 || strings.IndexByte(",;&", tail[0]) >= 0 {
			return true
		}
		if tail[0] == ':' {
			return strings.TrimLeftFunc(tail[1:], func(r rune) bool { return r <= 0x20 || r == 0x7f || unicode.IsSpace(r) || unicode.In(r, unicode.Z) }) == ""
		}
		if strings.IndexByte("}].)", tail[0]) >= 0 {
			tail = stripLeadingClosers(tail, `}].)"'`)
			return tail == "" || strings.IndexByte(regexpSpace, tail[0]) >= 0 || strings.IndexByte(",;&", tail[0]) >= 0
		}
	}
	return false
}

func hasUnescapedQuoteEscape(s string) bool {
	bs := 0
	for i := range len(s) {
		if s[i] == '\\' {
			bs++
		} else if s[i] == '"' && bs%2 == 1 {
			return true
		} else {
			bs = 0
		}
	}
	return false
}

func isBalancedAlreadyRedactedProse(raw string) bool {
	quotes := 0
	for i, c := range []byte(raw) {
		switch {
		case c == '"':
			quotes++
		case c == '{', c == '[' && !isRedactedPlaceholderPrefix(raw[i:], false),
			c == '\\' && i+1 < len(raw) && (raw[i+1] == '"' || raw[i+1] == '\''):
			return false
		}
	}
	return quotes%2 == 0
}

// isPositivelyHarmlessProse reports whether malformed "{", "[", or "\""-led
// text is safe to return verbatim instead of "[UNPARSEABLE_JSON_BLOB]". It
// requires the text to be within maxInspectableJSONTextBytes and free of
// unescaped quote escapes, text/encoded/JSON-escaped credentials, and quoted
// sensitive keys (except already-redacted values in balanced quote-led output
// produced by an earlier pass).
func isPositivelyHarmlessProse(raw, trimmed string, laterPass bool) bool {
	if len(raw) > maxInspectableJSONTextBytes || hasUnescapedQuoteEscape(raw) ||
		(laterPass && strings.HasPrefix(trimmed, `"`) && startsLikeEncodedContainer(trimmed)) ||
		scrubErrorText(raw) != raw || hasEncodedCredentialMarker(raw) {
		return false
	}
	allowRedacted := laterPass && strings.HasPrefix(trimmed, `"`) && isBalancedAlreadyRedactedProse(raw)
	if hasCandidateQuotedSensitiveKey(raw, 0, allowRedacted) {
		return false
	}
	canon := canonicalizeCredentialMarker(raw)
	if hasQuotedSensitiveKey(canon, allowRedacted && (canon == raw || !strings.ContainsAny(canon, "{["))) {
		return false
	}
	return (strings.HasPrefix(trimmed, "[") || strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, `"`)) && !hasJSONEscapedCredential(raw)
}

func hasJSONEscapedCredential(s string) bool {
	if !strings.Contains(s, `\`) {
		return false
	}
	for open := strings.IndexByte(s, '"'); open >= 0; {
		n := strings.IndexByte(s[open+1:], '"')
		if n < 0 {
			return false
		}
		closing := open + 1 + n
		var decoded string
		if q := s[open : closing+1]; strings.Contains(q, `\`) && json.Unmarshal([]byte(q), &decoded) == nil && hasAnyCredentialMarker(decoded) {
			return true
		}
		open = closing
	}
	return false
}

func rewritesTooLong(in string, out []byte) bool {
	return len(out) > maxInspectableJSONTextBytes || len(out) > maxRewriteGrowth*len(in)+maxRewriteSlack
}

func startsWithRedactedURI(s string) bool {
	rest, ok := strings.CutPrefix(s, redactedURIPlaceholder)
	return ok && (rest == "" || strings.IndexByte(regexpSpace, rest[0]) >= 0 || strings.IndexByte("\"'<>.,;:)]}", rest[0]) >= 0)
}

func hasRedactableContainerText(s, whole string, laterPass bool) bool {
	if !strings.ContainsAny(s, "{[") {
		return false
	}
	if !laterPass || !isBalancedAlreadyRedactedProse(whole) || hasCandidateQuotedSensitiveKey(whole, 0, true) {
		return true
	}
	for i, c := range []byte(s) {
		if c == '{' || (c == '[' && !isRedactedPlaceholderPrefix(s[i:], false)) {
			return true
		}
	}
	return false
}

// redactJSONTextPass parses and redacts a "{", "[", or "\""-led string under
// depth and node-budget limits, failing closed to a placeholder on malformed
// or oversized inputs. laterPass indicates s came from an earlier redaction
// pass of the same call, allowing "[REDACTED_SENSITIVE_URI]"-led text and
// balanced already-redacted fragments to settle without failing closed.
func redactJSONTextPass(s string, depth int, laterPass bool, budget *nodeBudget) (sanitized string, changed, contentLost bool) {
	trimmed := trimBOMAndSpace(s)
	if trimmed == "" || isKnownSentinel(trimmed) || strings.IndexByte(`{["`, trimmed[0]) < 0 {
		return s, false, false
	}
	if laterPass && trimmed[0] != '"' && startsWithRedactedURI(trimmed) {
		if hasAnyCredentialMarker(trimmed) || hasEncodedCredentialMarker(trimmed) || hasCandidateQuotedSensitiveKey(trimmed, 0, false) || !isPositivelyHarmlessProse(s, trimmed, true) {
			return unparseableJSONPlaceholder, true, true
		}
		return s, false, false
	}
	if depth >= maxSanitizeDepth {
		return maxDepthPlaceholder, true, true
	}
	if budget != nil && !budget.take() {
		return sanitizeBudgetPlaceholder, true, true
	}
	if len(trimmed) > maxInspectableJSONTextBytes {
		return unparseableJSONPlaceholder, true, true
	}
	if trimmed[0] == '"' {
		dec := json.NewDecoder(strings.NewReader(trimmed))
		var decoded string
		if err := dec.Decode(&decoded); err != nil {
			if startsLikeEncodedContainer(trimmed) || hasAnyCredentialMarker(trimmed) {
				return unparseableJSONPlaceholder, true, true
			}
			return s, false, false
		}
		suffix := trimmed[dec.InputOffset():]
		if ts := trimBOMAndSpace(suffix); ts != "" && (hasRedactableContainerText(suffix, trimmed, laterPass) ||
			strings.HasPrefix(ts, `\`) || hasAnyCredentialMarker(suffix) || inspectQuotedFragments(suffix, depth+1, laterPass, budget)) {
			return unparseableJSONPlaceholder, true, true
		}
		trimmedInner := trimBOMAndSpace(decoded)
		var innerSan string
		var innerChanged, innerLost bool
		if trimmedInner != "" && strings.IndexByte(`{["`, trimmedInner[0]) >= 0 {
			innerSan, innerChanged, innerLost = redactJSONTextPass(decoded, depth+1, laterPass, budget)
		} else if hasRedactableContainerText(decoded, decoded, laterPass) || hasAnyCredentialMarker(decoded) || inspectQuotedFragments(decoded, depth+1, laterPass, budget) {
			return unparseableJSONPlaceholder, true, true
		}
		if innerChanged && isKnownSentinel(innerSan) && innerSan != redactedValue {
			return innerSan, true, true
		}
		if !innerChanged {
			return s, false, false
		}
		b, err := json.Marshal(innerSan)
		if err != nil || rewritesTooLong(trimmed[:dec.InputOffset()], b) {
			return unparseableJSONPlaceholder, true, true
		}
		return string(b) + suffix, true, innerLost
	}
	decoded, sawDup, exceeded, err := unmarshalJSONStrictWithBudget(trimmed, budget)
	if exceeded {
		return sanitizeBudgetPlaceholder, true, true
	}
	if err != nil {
		return unparseableJSONPlaceholder, true, true
	}
	redacted, valChanged, valLost := redactJSONValue(decoded, depth+1, laterPass, false, budget)
	if str, ok := redacted.(string); ok && (str == sanitizeBudgetPlaceholder || (str == redactedSensitiveTextPlaceholder && valLost)) {
		return str, true, true
	}
	if !valChanged && !sawDup && !valLost {
		return s, false, false
	}
	b, err := json.Marshal(redacted)
	if err != nil || rewritesTooLong(trimmed, b) {
		return unparseableJSONPlaceholder, true, true
	}
	return string(b), true, valLost
}

// inspectQuotedFragments reports whether any quoted JSON string inside s
// requires redaction, fails closed, or exceeds maxQuotedFragmentsPerInspect.
// failedUntil caches failed decode spans so unclosed quotes stay O(n).
func inspectQuotedFragments(s string, depth int, laterPass bool, budget *nodeBudget) bool {
	if depth >= maxSanitizeDepth {
		return true
	}
	for i, fragments, failedUntil := 0, 0, 0; i < len(s); i++ {
		if s[i] != '"' {
			continue
		}
		if fragments++; fragments > maxQuotedFragmentsPerInspect || (budget != nil && !budget.take()) {
			return true
		}
		sub := s[i:]
		if i < failedUntil {
			if startsLikeEncodedContainer(sub) {
				return true
			}
			continue
		}
		dec := json.NewDecoder(strings.NewReader(sub))
		var decoded string
		if err := dec.Decode(&decoded); err != nil {
			var syntaxErr *json.SyntaxError
			if errors.Is(err, io.ErrUnexpectedEOF) {
				failedUntil = len(s)
			} else if errors.As(err, &syntaxErr) && syntaxErr.Offset > 1 {
				failedUntil = i + int(syntaxErr.Offset) - 1
			}
			if startsLikeEncodedContainer(sub) {
				return true
			}
			continue
		}
		if _, changed, lost := redactJSONTextPass(sub[:dec.InputOffset()], depth+1, laterPass, budget); changed || lost {
			return true
		}
		if n := int(dec.InputOffset()); n > 1 {
			i += n - 1
		}
	}
	return false
}

func startsLikeEncodedContainer(s string) bool {
	after := strings.TrimLeftFunc(s[1:], func(r rune) bool { return unicode.IsSpace(r) || r == '\ufeff' })
	if strings.HasPrefix(after, "[") && isRedactedPlaceholderPrefix(after, false) {
		return false
	}
	return len(after) > 0 && strings.IndexByte(`{[\"`, after[0]) >= 0
}

func budgetTruncatedMap(outMap map[string]any, lastKey string, hasLastKey bool) (any, bool, bool) {
	if len(outMap) == 0 {
		return sanitizeBudgetPlaceholder, true, true
	}
	if hasLastKey {
		delete(outMap, lastKey)
	}
	outMap[sanitizeBudgetPlaceholder] = sanitizeBudgetPlaceholder
	return outMap, true, true
}

// redactJSONValue redacts the values of sensitive keys in a decoded JSON value
// and the JSON text held in its strings.
//
// In v0.1.0, compound sensitive keys were not recognized as JSON keys, so a
// header pattern inside a compound key's string value ran to end-of-line during
// the whole-text scrub. To preserve that v0.1.0 redaction floor on text entry
// points (keepSiblings=false), a non-base sensitive key whose string holds a
// header or Bearer marker, or any string child that collapses to
// "[REDACTED_SENSITIVE_TEXT]", replaces the whole document with
// "[REDACTED_SENSITIVE_TEXT]". redactErrorMessage sets keepSiblings=true and
// scrubs each string independently so sibling fields remain readable.
func redactJSONValue(v any, depth int, laterPass, keepSiblings bool, budget *nodeBudget) (out any, changed, contentLost bool) {
	if depth >= maxSanitizeDepth {
		return maxDepthPlaceholder, true, true
	}
	if budget != nil && !budget.take() {
		return sanitizeBudgetPlaceholder, true, true
	}
	switch x := v.(type) {
	case map[string]any:
		outMap := make(map[string]any, min(len(x), maxContainerAlloc))
		var lastKey string
		var hasLastKey bool
		for k, val := range x {
			if budget != nil && budget.remaining <= 0 {
				return budgetTruncatedMap(outMap, lastKey, hasLastKey)
			}
			if isSensitiveKey(k) {
				if budget != nil && !budget.take() {
					return budgetTruncatedMap(outMap, lastKey, hasLastKey)
				}
				if str, ok := val.(string); ok {
					if !keepSiblings && !isBaseSensitiveKey(k, true) && hasCrossFieldRunOnValue(str) {
						return redactedSensitiveTextPlaceholder, true, true
					}
					changed = changed || str != redactedValue
				} else {
					changed = true
				}
				outMap[k] = redactedValue
				lastKey = k
				hasLastKey = true
				continue
			}
			newVal, c, lost := redactJSONValue(val, depth+1, laterPass, keepSiblings, budget)
			if str, ok := newVal.(string); ok {
				if !keepSiblings && str == redactedSensitiveTextPlaceholder && lost {
					return redactedSensitiveTextPlaceholder, true, true
				}
				if str == sanitizeBudgetPlaceholder && budget != nil && budget.remaining <= 0 {
					return budgetTruncatedMap(outMap, lastKey, hasLastKey)
				}
			}
			outMap[k] = newVal
			lastKey = k
			hasLastKey = true
			changed = changed || c
			contentLost = contentLost || lost
		}
		return outMap, changed, contentLost
	case []any:
		outSlice := make([]any, 0, min(len(x), maxContainerAlloc))
		for _, val := range x {
			if budget != nil && budget.remaining <= 0 {
				if len(outSlice) == 0 {
					return sanitizeBudgetPlaceholder, true, true
				}
				outSlice[len(outSlice)-1] = sanitizeBudgetPlaceholder
				return outSlice, true, true
			}
			newVal, c, lost := redactJSONValue(val, depth+1, laterPass, keepSiblings, budget)
			if str, ok := newVal.(string); ok && !keepSiblings && str == redactedSensitiveTextPlaceholder && lost {
				return redactedSensitiveTextPlaceholder, true, true
			}
			outSlice = append(outSlice, newVal)
			changed = changed || c
			contentLost = contentLost || lost
			if str, ok := newVal.(string); ok && str == sanitizeBudgetPlaceholder && budget != nil && budget.remaining <= 0 {
				if len(outSlice) <= 1 {
					return sanitizeBudgetPlaceholder, true, true
				}
				outSlice[len(outSlice)-2] = sanitizeBudgetPlaceholder
				return outSlice[:len(outSlice)-1], true, true
			}
		}
		return outSlice, changed, contentLost
	case string:
		return redactJSONTextPass(x, depth+1, laterPass, budget)
	default:
		return v, false, false
	}
}

func unmarshalJSONStrictWithBudget(s string, budget *nodeBudget) (val any, sawDup, exceeded bool, err error) {
	dec := json.NewDecoder(strings.NewReader(s))
	dec.UseNumber()
	if val, sawDup, exceeded, err = decodeJSONValue(dec, 0, budget); err != nil || exceeded {
		return nil, false, exceeded, err
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, false, false, errors.New("unexpected data after JSON value")
	}
	return val, sawDup, false, nil
}

func decodeJSONValue(dec *json.Decoder, depth int, budget *nodeBudget) (any, bool, bool, error) {
	if depth > maxSanitizeDepth*2 {
		return nil, false, false, errors.New("JSON nesting exceeds limit")
	}
	if budget != nil && !budget.take() {
		return nil, false, true, errors.New("JSON node budget exceeded")
	}
	tok, err := dec.Token()
	if err != nil {
		return nil, false, false, err
	}
	delim, ok := tok.(json.Delim)
	if !ok {
		return tok, false, false, nil
	}
	if delim == '{' {
		m, sawDup := make(map[string]any), false
		for dec.More() {
			keyTok, err := dec.Token()
			if err != nil {
				return nil, false, false, err
			}
			key, ok := keyTok.(string)
			if !ok {
				return nil, false, false, errors.New("expected string key in JSON object")
			}
			val, childDup, exceeded, err := decodeJSONValue(dec, depth+1, budget)
			if err != nil || exceeded {
				return nil, false, exceeded, err
			}
			_, exists := m[key]
			sawDup, m[key] = sawDup || childDup || exists, val
		}
		if endTok, err := dec.Token(); err != nil || endTok != json.Delim('}') {
			return nil, false, false, errors.New("unclosed JSON object")
		}
		return m, sawDup, false, nil
	}
	if delim == '[' {
		s, sawDup := []any{}, false
		for dec.More() {
			val, childDup, exceeded, err := decodeJSONValue(dec, depth+1, budget)
			if err != nil || exceeded {
				return nil, false, exceeded, err
			}
			sawDup, s = sawDup || childDup, append(s, val)
		}
		if endTok, err := dec.Token(); err != nil || endTok != json.Delim(']') {
			return nil, false, false, errors.New("unclosed JSON array")
		}
		return s, sawDup, false, nil
	}
	return nil, false, false, errors.New("unexpected JSON delimiter")
}

func scrubErrorJSONStrings(v any, depth int) (any, bool) {
	if depth >= maxSanitizeDepth {
		return v, false
	}
	switch x := v.(type) {
	case map[string]any:
		changed, out := false, make(map[string]any, len(x))
		for k, val := range x {
			newVal, c := scrubErrorJSONStrings(val, depth+1)
			out[k], changed = newVal, changed || c
		}
		return out, changed
	case []any:
		changed, out := false, make([]any, len(x))
		for i, val := range x {
			newVal, c := scrubErrorJSONStrings(val, depth+1)
			out[i], changed = newVal, changed || c
		}
		return out, changed
	case string:
		if isKnownSentinel(x) {
			return x, false
		}
		scrubbed := scrubErrorText(x)
		return scrubbed, scrubbed != x
	default:
		return v, false
	}
}

// jsonObjectKeysSettled rejects a decoded JSON tree whose object keys are
// unresolved encoded credential names. Values are checked separately.
func jsonObjectKeysSettled(v any, depth int) bool {
	switch x := v.(type) {
	case map[string]any:
		if depth >= maxSanitizeDepth {
			return false
		}
		for key, val := range x {
			if !jsonKeySettled(key) {
				return false
			}
			if !jsonObjectKeysSettled(val, depth+1) {
				return false
			}
		}
	case []any:
		if depth >= maxSanitizeDepth {
			return false
		}
		for _, val := range x {
			if !jsonObjectKeysSettled(val, depth+1) {
				return false
			}
		}
	}
	return true
}

func jsonKeySettled(key string) bool {
	canonical := canonicalizeCredentialMarker(key)
	return canonical == key || !isSensitiveKey(canonical)
}

func hasCrossFieldRunOnValue(str string) bool {
	if !mayMatchTextPatterns(str) {
		return false
	}
	if authHeaderKeyRe.MatchString(str) {
		return true
	}
	canon := canonicalizeCredentialMarker(str)
	return authHeaderKeyRe.MatchString(canon) || (strings.ContainsAny(canon, `"'`) && strings.Contains(strings.ToLower(canon), "bearer"))
}

// scrubErrorText runs scrubErrorTokens until it reaches a fixed point (up to
// maxRedactionPasses times, failing closed to "[REDACTED_SENSITIVE_TEXT]") and
// fails closed if encoded or backslash-escaped credentials survive.
//
// The loop is required when Pass 1's key=value pass collapses a multiline
// header onto one line (for example, "Authorization:\n  Bearer SECRET123" ->
// "Authorization:[REDACTED] [REDACTED]", or "api_key:\n  SECRET123\nregion: us"
// -> "api_key:[REDACTED]\nregion: us") so Pass 2's header pattern normalizes it
// to "Authorization: [REDACTED]" / "api_key: [REDACTED]\nregion: us".
//
// The asciiOnly backslash retry preserves v0.1.0 fail-closed behavior when a
// double-escaped Unicode format rune sits next to a URI token, as in:
// `{"s":"https\\ufeff://h/a;Bearer+SECRETZQ+token=x"}`.
func scrubErrorText(msg string) string {
	scrubbed := scrubErrorTokens(msg)
	if exposesEncodedPattern(scrubbed, scrubErrorTokens) || hasBackslashEscapedCredentialWith(msg, scrubbed, canonicalizeCredentialMarker) ||
		(scrubbed != msg && strings.Contains(msg, `\\u`) && hasBackslashEscapedCredentialWith(msg, scrubbed, func(s string) string {
			return canonicalizeCredentialMarkerWith(s, true)
		})) {
		return redactedSensitiveTextPlaceholder
	}
	for prev, pass := msg, 1; scrubbed != prev; pass++ {
		if pass == maxRedactionPasses {
			return redactedSensitiveTextPlaceholder
		}
		prev = scrubbed
		scrubbed = scrubErrorTokens(scrubbed)
	}
	return scrubbed
}

// keptLiterals splits scrubbed around redaction placeholders to obtain the
// non-redacted fragments that must still appear in order after unescaping.
func keptLiterals(scrubbed string) []string {
	parts := []string{scrubbed}
	for _, sentinel := range []string{redactedURIPlaceholder, redactedValue, url.QueryEscape(redactedValue)} {
		var next []string
		for _, part := range parts {
			for piece := range strings.SplitSeq(part, sentinel) {
				if piece != "" {
					next = append(next, piece)
				}
			}
		}
		parts = next
	}
	return parts
}

func keptInOrder(parts []string, s string) bool {
	for _, part := range parts {
		i := strings.Index(s, part)
		if i < 0 {
			return false
		}
		s = s[i+len(part):]
	}
	return true
}

func unescapeCredentialStep(s string, canonFn func(string) string) string {
	if strings.Contains(s, `\`) {
		s = unescapeBackslashControls(s)
	}
	if strings.ContainsAny(s, "%xXuU") {
		s = canonFn(s)
	}
	return s
}

// hasBackslashEscapedCredentialWith reports whether iteratively unescaping
// backslash controls and percent/\x/\u sequences (up to
// 2*maxCanonicalUnescapePasses passes, failing closed if escapes keep changing)
// exposes a credential missed by scrubErrorTokens, or breaks the in-order
// survival of scrubbed's non-redacted literals. Preserved from v0.1.0 for
// inputs such as `Bearer\tsecret`, `password=\"SECRET\\\ax monkey=ok tail\"`,
// and `{"s":"https\\ufeff://h/a;Bearer+SECRETZQ+token=x"}`.
func hasBackslashEscapedCredentialWith(raw, scrubbed string, canonFn func(string) string) bool {
	var parts []string
	curRaw, curScrubbed := raw, scrubbed
	for range 2 * maxCanonicalUnescapePasses {
		if !strings.ContainsAny(curRaw, `\%`) {
			return false
		}
		nextRaw := unescapeCredentialStep(curRaw, canonFn)
		if nextRaw == curRaw {
			return false
		}
		if curScrubbed == curRaw {
			if scrubErrorTokens(nextRaw) != nextRaw || exposesEncodedPattern(nextRaw, scrubErrorTokens) {
				return true
			}
			curRaw, curScrubbed = nextRaw, nextRaw
			continue
		}
		if parts == nil {
			parts = keptLiterals(curScrubbed)
		}
		nextScrubbed := unescapeCredentialStep(curScrubbed, canonFn)
		for j, part := range parts {
			parts[j] = unescapeCredentialStep(part, canonFn)
		}
		if scrubErrorTokens(nextScrubbed) != nextScrubbed || exposesEncodedPattern(nextScrubbed, scrubErrorTokens) || !keptInOrder(parts, scrubErrorTokens(nextRaw)) {
			return true
		}
		curRaw, curScrubbed = nextRaw, nextScrubbed
	}
	return unescapeCredentialStep(curRaw, canonFn) != curRaw
}

var backslashControlEscapes = [128]byte{'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t', '/': '/', '"': '"', '\'': '\''}

func unescapeBackslashControls(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		if s[i] != '\\' {
			n := strings.IndexByte(s[i:], '\\')
			if n < 0 {
				b.WriteString(s[i:])
				break
			}
			b.WriteString(s[i : i+n])
			i += n - 1
			continue
		}
		j := i + 1
		for j < len(s) && s[j] == '\\' {
			j++
		}
		if j == len(s) {
			b.WriteByte('\\')
			break
		}
		if c := s[j]; c < 128 && backslashControlEscapes[c] != 0 {
			b.WriteByte(backslashControlEscapes[c])
		} else {
			b.WriteByte('\\')
			b.WriteByte(c)
		}
		i = j
	}
	return b.String()
}

func scrubErrorTokens(msg string) string { return scrubTextPatterns(scrubURITokens(msg)) }

func scrubTextPatterns(s string) string {
	folded, ok := foldForTextPatterns(s)
	if !ok {
		return s
	}
	if strings.Contains(s, ":") && (strings.Contains(folded, "author") || strings.Contains(folded, "apikey")) {
		s = authHeaderRe.ReplaceAllString(s, "${1}: "+redactedValue)
	}
	if strings.Contains(folded, "bearer") {
		s = replaceSinglePass(s, bearerTokenRe, redactBearerToken)
	}
	if strings.Contains(folded, "basic") {
		s = replaceSinglePass(s, basicTokenRe, redactBasicCredential)
	}
	if q := strings.IndexByte(s, '"'); q >= 0 && strings.IndexByte(s[q+1:], ':') >= 0 {
		s = redactJSONPatternPairs(s)
	}
	if strings.ContainsAny(s, ":=") {
		s = redactTextPatternPairs(s)
	}
	return s
}

func replaceSinglePass(s string, re *regexp.Regexp, repl func(s string, loc []int) string) string {
	matches := re.FindAllStringSubmatchIndex(s, -1)
	if len(matches) == 0 {
		return s
	}
	var b strings.Builder
	last := 0
	for _, loc := range matches {
		if loc[0] >= last {
			if out := repl(s, loc); out != s[loc[0]:loc[1]] {
				b.WriteString(s[last:loc[0]])
				b.WriteString(out)
				last = loc[1]
			}
		}
	}
	if last == 0 {
		return s
	}
	b.WriteString(s[last:])
	return b.String()
}

func redactBearerToken(s string, loc []int) string {
	if rest := s[loc[4]:]; len(rest) >= 2 && strings.EqualFold(rest[:2], "of") {
		if r, _ := utf8.DecodeRuneInString(rest[2:]); len(rest) == 2 || unicode.IsSpace(r) {
			return s[loc[0]:loc[5]]
		}
	}
	if inner, _ := unquoteValue(s[loc[4]:loc[5]]); isRedactedValue(inner) {
		return s[loc[0]:loc[5]]
	}
	return s[loc[2]:loc[3]] + " " + redactedValue
}

func redactBasicCredential(s string, loc []int) string {
	encoded := s[loc[4]:loc[5]]
	if loc[5] < len(s) && isBase64Byte(s[loc[5]]) {
		return s[loc[0]:loc[5]]
	}
	if len(encoded) <= maxBasicCredentialBytes {
		if decoded, err := base64.StdEncoding.DecodeString(encoded); err != nil || (!strings.Contains(encoded, "=") && !bytes.Contains(decoded, []byte(":"))) {
			return s[loc[0]:loc[5]]
		}
	}
	return s[loc[2]:loc[3]] + " " + redactedValue
}

func isBase64Byte(c byte) bool {
	return 'A' <= c && c <= 'Z' || 'a' <= c && c <= 'z' || '0' <= c && c <= '9' || c == '+' || c == '/' || c == '='
}

func skipSpace(s string, i int, space string) int {
	for i < len(s) && strings.IndexByte(space, s[i]) >= 0 {
		i++
	}
	return i
}

func bareValueEnd(s string, start int, stop string, cache *int) int {
	if cache != nil && start < *cache {
		return *cache
	}
	end := start
	for end < len(s) && strings.IndexByte(stop, s[end]) < 0 {
		end++
	}
	if cache != nil {
		*cache = end
	}
	return end
}

// matchValueToken returns the end offset of a quoted or bare value at valStart,
// extending past a closing quote when glued to word bytes.
func matchValueToken(s string, valStart int, bareStop string) int {
	return matchValueTokenCached(s, valStart, bareStop, nil)
}

func matchValueTokenCached(s string, valStart int, bareStop string, bareCache *int) int {
	if valStart < len(s) && (s[valStart] == '"' || s[valStart] == '\'' || s[valStart] == '\\') {
		if q := quotedValueRe.FindString(s[valStart:]); q != "" {
			if quotedValueEnds(s[valStart:], len(q)) {
				return valStart + len(q)
			}
			return bareValueEnd(s, valStart+len(q), bareStop, bareCache)
		}
	}
	return bareValueEnd(s, valStart, bareStop, bareCache)
}

func redactJSONPatternPairs(s string) string {
	matches := jsonKeyPrefixRe.FindAllStringSubmatchIndex(s, -1)
	if len(matches) == 0 {
		return s
	}
	var b strings.Builder
	last, coveredEnd := 0, 0
	for i, loc := range matches {
		if loc[0] < coveredEnd {
			continue
		}
		trimmedKey := trimBOMAndSpace(s[loc[2]:loc[3]])
		if !isValidJSONPatternKey(trimmedKey) {
			continue
		}
		valStart := skipSpace(s, loc[1], regexpSpace)
		if valStart >= len(s) {
			continue
		}
		valEnd := sensitiveValueEnd(s, valStart, matchValueToken(s, valStart, regexpSpace+",}"))
		if valEnd == valStart {
			continue
		}
		lineStart := strings.ContainsAny(s[loc[1]:valStart], "\r\n")
		if i+1 < len(matches) && matches[i+1][0] == valStart {
			if nextKey := trimBOMAndSpace(s[matches[i+1][2]:matches[i+1][3]]); isValidJSONPatternKey(nextKey) {
				if lineStart && !hasStackedTempColon(nextKey) && (!isBaseSensitiveKey(trimmedKey, false) || isBaseSensitiveKey(nextKey, false)) {
					continue
				}
				if nv := skipSpace(s, matches[i+1][1], regexpSpace); nv < len(s) {
					valEnd = max(valEnd, sensitiveValueEnd(s, nv, matchValueToken(s, nv, regexpSpace+",}")))
				}
			}
		} else if s[valStart] != '{' && s[valStart] != '[' {
			if kind, _ := nestsSensitiveKeyInMatches(s, valStart, valEnd, lineStart && !isBaseSensitiveKey(trimmedKey, false), nil, 0); kind == nestedKey {
				continue
			} else if kind == valueEndingInKeyName {
				valEnd = extendOverlappingTextPair(s, valStart, valEnd)
			}
			bareEnd := 0
			for j := i + 1; j < len(matches) && matches[j][0] < valEnd && valEnd < len(s); j++ {
				if !isValidJSONPatternKey(trimBOMAndSpace(s[matches[j][2]:matches[j][3]])) {
					continue
				}
				nv := skipSpace(s, matches[j][1], regexpSpace)
				if nv >= len(s) {
					continue
				}
				if s[nv] == '{' || s[nv] == '[' {
					cEnd := sensitiveValueEnd(s, nv, nv)
					tokEnd := bareValueEnd(s, nv, regexpSpace+",}", &bareEnd)
					valEnd = max(valEnd, cEnd, tokEnd)
					for j+1 < len(matches) && matches[j+1][0] < cEnd {
						j++
					}
					continue
				}
				if s[nv] == '"' || s[nv] == '\'' || s[nv] == '\\' {
					valEnd = max(valEnd, matchValueTokenCached(s, nv, regexpSpace+",}", &bareEnd))
					continue
				}
				if nv < bareEnd {
					continue
				}
				valEnd = max(valEnd, bareValueEnd(s, nv, regexpSpace+",}", &bareEnd))
			}
		}
		if inner, q := unquoteValue(s[valStart:valEnd]); isRedactedValue(inner) {
			coveredEnd = valEnd
			continue
		} else if q != "" && !isBaseSensitiveKey(trimmedKey, false) && hasCrossFieldRunOnValue(inner) {
			return redactedSensitiveTextPlaceholder
		} else if hasUnbalancedEscapedQuote(s[valStart:valEnd]) {
			return redactedSensitiveTextPlaceholder
		}
		b.WriteString(s[last:loc[0]])
		b.WriteString(`"` + trimmedKey + `":"` + redactedValue + `"`)
		last = valEnd
		coveredEnd = valEnd
	}
	if last == 0 {
		return s
	}
	b.WriteString(s[last:])
	return b.String()
}

// hasUnbalancedEscapedQuote reports whether a single JSON value token starting
// with a backslash holds an escaped+bare quote mix, such as:
//
//	"password":\''' S3CR3T
//
// that would unbalance quotes if redacted in place.
func hasUnbalancedEscapedQuote(v string) bool {
	if len(v) < 2 || v[0] != '\\' {
		return false
	}
	var sqEsc, sqBare, dqEsc, dqBare, bs int
	for i := range len(v) {
		switch v[i] {
		case '\\':
			bs++
		case '\'':
			if bs%2 == 1 {
				sqEsc++
			} else {
				sqBare++
			}
			bs = 0
		case '"':
			if bs%2 == 1 {
				dqEsc++
			} else {
				dqBare++
			}
			bs = 0
		default:
			bs = 0
		}
	}
	return (sqEsc >= 1 && sqBare >= 1 && sqEsc+sqBare >= 3) || sqBare >= 3 ||
		(dqEsc >= 1 && dqBare >= 1 && dqEsc+dqBare >= 3) || dqBare >= 3
}

type textKeyMatch struct {
	start, keyEnd, quoteEnd, end int
}

func prevKeyRuneSize(s string, pos, floor int) int {
	if pos <= floor {
		return 0
	}
	if c := s[pos-1]; c < utf8.RuneSelf {
		if isWordByte(c) || c == '.' || c == '-' {
			return 1
		}
		return 0
	}
	r, sz := utf8.DecodeLastRuneInString(s[floor:pos])
	if r == '\u0130' || r == '\u017f' || r == '\u212a' {
		return sz
	}
	return 0
}

// textKeyPrefixSpans finds candidate bare key=value and key: value prefixes by
// jumping straight to "=" and ":" delimiters via strings.IndexAny and walking
// back over the key name, rather than stepping a 36-key Unicode-folded RE2
// expression across every byte of large logs (which is much slower on
// multi-hundred-KB inputs, especially under -race). It also anchors "."- and
// "-"-prefixed temp: keys (such as "state.temp:x=V", "--temp:scratch=V", and
// `log: "x": " state.temp:x"="<value>"`) at "temp:". Callers filter the
// returned spans with sensitiveKeyStart.
func textKeyPrefixSpans(s string) []textKeyMatch {
	var out []textKeyMatch
	keepUntil := 0
	for from, floor := 0, 0; from < len(s); {
		rel := strings.IndexAny(s[from:], "=:")
		if rel < 0 {
			break
		}
		delim := from + rel
		quoteEnd := delim
		for quoteEnd > floor && strings.IndexByte(delimSpace, s[quoteEnd-1]) >= 0 {
			quoteEnd--
		}
		keyEnd := quoteEnd
		if keyEnd > floor && (s[keyEnd-1] == '"' || s[keyEnd-1] == '\'') {
			keyEnd--
			if keyEnd > floor && s[keyEnd-1] == '\\' {
				keyEnd--
			}
		}
		start := keyEnd
		for start > floor {
			sz := prevKeyRuneSize(s, start, floor)
			if sz == 0 {
				break
			}
			start -= sz
		}
		if start == keyEnd {
			from = delim + 1
			floor = delim + 1
			continue
		}
		if s[delim] == ':' && quoteEnd == delim && keyEnd == delim && keyEnd-start >= 4 &&
			hasFoldPrefix(s[keyEnd-4:keyEnd], "temp") && (keyEnd-start == 4 || !isWordByte(s[keyEnd-5])) {
			tempStart := keyEnd - 4
			keepUntil = max(keepUntil, delim+maxNestedKeyLen)
			kEnd := delim + 1
			for kEnd < len(s) && strings.IndexByte("=:\"' \t\r\n\f,}", s[kEnd]) < 0 {
				kEnd++
			}
			if kEnd > delim+1 {
				qEnd := kEnd
				if qEnd < len(s) && (s[qEnd] == '"' || s[qEnd] == '\'') {
					qEnd++
				} else if qEnd+1 < len(s) && s[qEnd] == '\\' && (s[qEnd+1] == '"' || s[qEnd+1] == '\'') {
					qEnd += 2
				}
				d := skipSpace(s, qEnd, delimSpace)
				if d < len(s) && (s[d] == '=' || s[d] == ':') {
					out = append(out, textKeyMatch{tempStart, kEnd, qEnd, d + 1})
					from = d + 1
					floor = d + 1
					continue
				}
			}
		}
		// Inside the bounded window after a temp: prefix, retain non-sensitive
		// continuation spans (for example after '/', '@', '+', or a space):
		// nested-key classification needs them to extend the earlier temp key.
		if sensitiveKeyStart(s, start, keyEnd) >= 0 || start < keepUntil {
			out = append(out, textKeyMatch{start, keyEnd, quoteEnd, delim + 1})
		}
		from = delim + 1
		floor = delim + 1
	}
	return out
}

func extendOverlappingTextPair(s string, valStart, valEnd int) int {
	for _, m := range textKeyPrefixSpans(s[valStart:min(len(s), valEnd+maxNestedKeyLen)]) {
		if valStart+m.start >= valEnd {
			break
		}
		if sensitiveKeyStart(s, valStart+m.start, valStart+m.keyEnd) >= 0 {
			nv := skipSpace(s, valStart+m.end, delimSpace)
			if nv >= len(s) {
				return nv
			}
			return max(valEnd, sensitiveValueEnd(s, nv, matchValueToken(s, nv, regexpSpace+",;&")))
		}
	}
	return valEnd
}

// isPathPrefixedDottedKey skips bare Go *os.PathError filenames such as
// "open /etc/ssl/private.key: no such file" while still redacting assignments.
func isPathPrefixedDottedKey(s string, floor, keyStart, keyEnd int, delim byte, valStart int) bool {
	k := s[keyStart:keyEnd]
	if delim != ':' || hasFoldPrefix(k, session.KeyPrefixTemp) {
		return false
	}
	if dot := strings.LastIndexByte(k, '.'); dot <= 0 || !strings.EqualFold(k[dot+1:], "key") {
		return false
	}
	if valStart < len(s) && (strings.IndexByte(`"'{[`, s[valStart]) >= 0 ||
		(s[valStart] == '\\' && valStart+1 < len(s) && (s[valStart+1] == '"' || s[valStart+1] == '\''))) {
		return false
	}
	if keyStart > 0 && (s[keyStart-1] == '/' || s[keyStart-1] == '\\') {
		return !(s[keyStart-1] == '/' && keyStart >= 3 && s[keyStart-3:keyStart] == "://")
	}
	wEnd := keyStart
	for wEnd > floor && (s[wEnd-1] == ' ' || s[wEnd-1] == '\t') {
		wEnd--
	}
	wStart := wEnd
	for wStart > floor && ('a' <= s[wStart-1] && s[wStart-1] <= 'z' || 'A' <= s[wStart-1] && s[wStart-1] <= 'Z') {
		wStart--
	}
	if wEnd == keyStart || wStart == wEnd || (wStart > floor && (isWordByte(s[wStart-1]) || strings.IndexByte(`.-/\`, s[wStart-1]) >= 0)) {
		return false
	}
	switch strings.ToLower(s[wStart:wEnd]) {
	case "open", "openat", "create", "stat", "lstat", "fstat", "read", "write", "readfile",
		"writefile", "readlink", "remove", "removeall", "rename", "chmod", "chown", "lchown",
		"chtimes", "truncate", "mkdir", "mkdirall", "rmdir", "chdir", "readdir", "symlink", "link", "load", "parse":
		return true
	}
	return false
}

func redactTextPatternPairs(s string) string {
	matches := textKeyPrefixSpans(s)
	if len(matches) == 0 {
		return s
	}
	var b strings.Builder
	var brackets openBrackets
	last, coveredEnd := 0, 0
	for i, loc := range matches {
		keyStart := sensitiveKeyStart(s, loc.start, loc.keyEnd)
		if keyStart < 0 || keyStart < coveredEnd {
			continue
		}
		valStart := skipSpace(s, loc.end, delimSpace)
		if valStart >= len(s) || isPathPrefixedDottedKey(s, last, keyStart, loc.keyEnd, s[loc.end-1], valStart) {
			continue
		}
		valEnd := matchValueToken(s, valStart, regexpSpace+",;&")
		if valEnd == valStart {
			continue
		}
		open := brackets.before(s, keyStart)
		kind, pairIdx := nestsSensitiveKeyInMatches(s, valStart, valEnd, strings.ContainsAny(s[loc.end:valStart], "\r\n"), matches, i+1)
		if kind == nestedKey {
			continue
		}
		var end int
		if kind == valueEndingInKeyName {
			end, _, _ = nestedPairEndInMatches(s, pairIdx, valEnd, open, matches, nil, nil)
		} else {
			end = textValueEnd(s, valStart, valEnd, open)
			_, valQuote := unquoteValue(s[valStart:valEnd])
			cEnd0 := sensitiveValueEnd(s, valStart, valStart)
			isContainer := valStart < len(s) && (s[valStart] == '{' || (s[valStart] == '[' && !isRedactedPlaceholderPrefix(s[valStart:], false)))
			// Also scan pairs glued after a container value (such as
			// "dbPassword={abc}/password: V") so the trailing pair is redacted too.
			if valQuote != "" || (isContainer && end > cEnd0) {
				bareCache, checkedBareEnd := 0, 0
				for j := i + 1; j < len(matches) && matches[j].start < end && end < len(s); j++ {
					if (isContainer && matches[j].start < cEnd0) || sensitiveKeyStart(s, matches[j].start, matches[j].keyEnd) < 0 || !valueStartsAt(s, matches[j].end) {
						continue
					}
					if nv := skipSpace(s, matches[j].end, delimSpace); nv < checkedBareEnd && checkedBareEnd-nv > maxNestedKeyLen &&
						strings.IndexByte(`{["'\`, s[nv]) < 0 {
						continue
					}
					ext, lastIdx, cEnd := nestedPairEndInMatches(s, j, end, open, matches, &bareCache, &checkedBareEnd)
					if ext > end {
						end = ext
					}
					if lastIdx > j {
						j = lastIdx
					}
					for cEnd > 0 && j+1 < len(matches) && matches[j+1].start < cEnd {
						j++
					}
				}
			}
		}
		brackets.skip(end)
		if end == valStart {
			continue
		}
		valSpan := s[valStart:end]
		if kind == valueEndingInKeyName {
			valSpan = s[valStart:valEnd]
		}
		inner, quote := unquoteValue(valSpan)
		if kind != valueEndingInKeyName && isRedactedValue(inner) {
			coveredEnd = end
			continue
		}
		outQuote := quote
		if quote == "'" && strings.Contains(inner, `\'`) && strings.ContainsAny(inner, regexpSpace+",;&") &&
			(end == len(s) || strings.IndexByte(regexpSpace+",;&:)", s[end]) >= 0) {
			// A libpq single-quoted value with an escaped apostrophe reads as
			// punctuation after the order check unescapes it. Drop the quotes
			// on the rewritten value so that check keeps the surrounding DSN
			// fields without a quote-boundary exception.
			outQuote = ""
		}
		b.WriteString(s[last:keyStart])
		b.WriteString(s[keyStart:loc.quoteEnd] + s[loc.end-1:loc.end] + outQuote + redactedValue + outQuote)
		last = end
		coveredEnd = end
	}
	if last == 0 {
		return s
	}
	b.WriteString(s[last:])
	return b.String()
}

type nestedKeyKind int

const (
	notNestedKey nestedKeyKind = iota
	nestedKey
	valueEndingInKeyName
)

// nestsSensitiveKeyInMatches classifies whether s[start:end] (at most
// maxNestedKeyLen bytes and not a "{" or "[" container) introduces another
// sensitive key with a non-empty value after it.
//
// It returns nestedKey when the inner pair should be redacted on its own while
// keeping the outer key (for example, "credentials:\n  password: SECRET"), and
// valueEndingInKeyName when a same-line value ends in a sensitive key name (for
// example, "password=dev-SECRET-password: dial tcp") so both pairs are redacted
// together.
func nestsSensitiveKeyInMatches(s string, start, end int, lineStart bool, matches []textKeyMatch, nextIdx int) (nestedKeyKind, int) {
	if end-start > maxNestedKeyLen || s[start] == '{' || (s[start] == '[' && !strings.HasPrefix(s[start:], redactedValue)) {
		return notNestedKey, -1
	}
	v := s[start:end]
	if inner, quote := unquoteValue(v); quote != "" {
		if rest := strings.TrimLeft(s[end:], delimSpace); rest == "" || (rest[0] != ':' && rest[0] != '=') || !valueStartsAt(rest, 1) {
			return notNestedKey, -1
		}
		return classifyNestedCandidate(inner, start+len(quote), len(inner), lineStart, matches, nextIdx)
	}
	if lineStart {
		// Require a real pre-indexed match without trailing Unicode space so
		// inputs like "password:\ntoken\u00a0:SECRET" do not drop the outer pair.
		if eq := strings.IndexAny(v, ":="); eq > 0 && eq < len(v)-1 && !hasFoldPrefix(v, session.KeyPrefixTemp) &&
			!hasTrailingUnicodeSpace(v[:eq]) && isSensitiveKey(v[:eq]) && valueStartsAt(s, start+eq+1) {
			if matches == nil {
				return nestedKey, -1
			}
			for j := max(0, nextIdx-1); j < len(matches) && matches[j].start <= start+eq; j++ {
				if matches[j].keyEnd == start+eq && matches[j].start >= start {
					return nestedKey, j
				}
			}
		}
	}
	if strings.HasSuffix(v, ":") || strings.HasSuffix(v, "=") {
		if valueStartsAt(s, end) {
			// Pass len(v)-1 so a delimSpace byte inside a temp: key (such as
			// "password=temp:a\v: V") still resolves its pre-indexed match.
			if kind, idx := classifyNestedCandidate(strings.TrimRight(v[:len(v)-1], delimSpace), start, len(v)-1, lineStart, matches, nextIdx); kind != notNestedKey {
				return kind, idx
			}
		}
	}
	if rest := strings.TrimLeft(s[end:], delimSpace); rest != "" && (rest[0] == ':' || rest[0] == '=') {
		if valueStartsAt(rest, 1) {
			if kind, idx := classifyNestedCandidate(v, start, len(v), lineStart, matches, nextIdx); kind != notNestedKey {
				return kind, idx
			}
		}
	}
	if q := strings.IndexAny(v, "\"'\\{["); q > 0 && (v[q-1] == ':' || v[q-1] == '=') {
		isContainer := v[q] == '{' || (v[q] == '[' && !isRedactedPlaceholderPrefix(s[start+q:], false))
		if (isContainer || len(quotedValueRe.FindString(s[start+q:])) > end-start-q) && valueStartsAt(s, start+q) {
			if kind, idx := classifyNestedCandidate(v[:q-1], start, q-1, lineStart, matches, nextIdx); kind != notNestedKey {
				return kind, idx
			}
		}
	}
	if i := strings.LastIndexAny(v, ":="); i > 0 {
		if inner, _ := unquoteValue(trimTrailingPunctuation(v[i+1:])); isRedactedValue(inner) {
			return classifyNestedCandidate(v[:i], start, i, lineStart, matches, nextIdx)
		}
	}
	return notNestedKey, -1
}

// classifyNestedCandidate resolves a candidate key name found inside another
// sensitive key's value into nestedKey, valueEndingInKeyName, or notNestedKey,
// and returns its index in matches (or -1 if not pre-indexed). Exact keys
// always classify as nestedKey; compound keys classify as nestedKey only when
// lineStart is true (as in YAML blocks) and as valueEndingInKeyName inline.
func classifyNestedCandidate(name string, at, rawLen int, lineStart bool, matches []textKeyMatch, nextIdx int) (nestedKeyKind, int) {
	if strings.Contains(name, `\`) && !strings.HasPrefix(name, `\"`) && !strings.HasPrefix(name, `\'`) {
		return notNestedKey, -1
	}
	unquoted, offset := name, 0
	for _, q := range []string{`\"`, `\'`, `"`, `'`} {
		if strings.HasPrefix(unquoted, q) {
			unquoted, offset = unquoted[len(q):], len(q)
			break
		}
	}
	idx := -1
	for j := max(0, nextIdx-1); j < len(matches) && matches[j].start <= at+rawLen; j++ {
		if (matches[j].keyEnd == at+len(name) || matches[j].keyEnd == at+rawLen) && matches[j].start >= at+offset {
			idx = j
			break
		}
	}
	if _, ok := sensitiveKeys[unquoted]; ok || nestedKeyNameRe.MatchString(name) {
		return nestedKey, idx
	}
	if hasStackedTempColon(unquoted) {
		return valueEndingInKeyName, idx
	}
	if isSensitiveKey(unquoted) {
		if lineStart {
			return nestedKey, idx
		}
		return valueEndingInKeyName, idx
	}
	m := compoundKeyNameRe.FindStringSubmatchIndex(name)
	if m == nil || sensitiveKeyStart(name[m[2]:m[3]], 0, m[3]-m[2]) < 0 {
		return notNestedKey, -1
	}
	if lineStart && (strings.HasPrefix(name[offset:], name[m[2]:m[3]]) || isBaseSensitiveKey(name[m[2]:m[3]], false)) {
		return nestedKey, idx
	}
	return valueEndingInKeyName, idx
}

// hasTrailingUnicodeSpace reports whether s ends with a non-ASCII space or
// format rune (such as U+00A0 or U+3000 in "password:\ntoken\u00a0:SECRET").
func hasTrailingUnicodeSpace(s string) bool {
	if s == "" || s[len(s)-1] < utf8.RuneSelf {
		return false
	}
	r, _ := utf8.DecodeLastRuneInString(s)
	return unicode.IsSpace(r) || unicode.In(r, unicode.Z, unicode.Cf)
}

// nestedPairEndInMatches follows a chain of nested sensitive keys starting at
// matches[idx] and returns the terminal value end offset, the last match index
// visited (so callers do not re-walk the chain), and the container end offset
// when the terminal value starts with "{" or "[". When bareCache and
// checkedBareEnd are non-nil (quoted-value scan), repeated bare scans and
// dominated closer trims are skipped in O(1).
func nestedPairEndInMatches(s string, idx, fallback, open int, matches []textKeyMatch, bareCache, checkedBareEnd *int) (end, lastIdx, containerEnd int) {
	if idx < 0 || idx >= len(matches) {
		return fallback, idx, 0
	}
	lastIdx = idx
	for idx >= 0 && idx < len(matches) {
		lastIdx = idx
		loc := matches[idx]
		valStart := skipSpace(s, loc.end, delimSpace)
		if valStart >= len(s) {
			return valStart, lastIdx, 0
		}
		valEnd := matchValueTokenCached(s, valStart, regexpSpace+",;&", bareCache)
		if valEnd == valStart {
			return valStart, lastIdx, 0
		}
		kind, next := nestsSensitiveKeyInMatches(s, valStart, valEnd, strings.ContainsAny(s[loc.end:valStart], "\r\n"), matches, idx+1)
		if kind == notNestedKey || next <= idx {
			if s[valStart] == '{' || s[valStart] == '[' {
				containerEnd = sensitiveValueEnd(s, valStart, valStart)
				// Follow a sensitive pair glued directly after the container
				// (such as "password=temp:a:b: [x]token: SECRET" or
				// "password=x_password: {a}/token: SECRET").
				if valEnd > containerEnd {
					chained := false
					for j := idx + 1; j < len(matches) && matches[j].start < valEnd; j++ {
						if matches[j].start >= containerEnd && sensitiveKeyStart(s, matches[j].start, matches[j].keyEnd) >= 0 && valueStartsAt(s, matches[j].end) {
							idx, chained = j, true
							break
						}
					}
					if chained {
						continue
					}
				}
				if bareCache != nil {
					if max(valEnd, containerEnd) <= fallback {
						return fallback, lastIdx, containerEnd
					}
					if checkedBareEnd != nil && valEnd > containerEnd && containerEnd < *checkedBareEnd && valEnd == *checkedBareEnd {
						return fallback, lastIdx, containerEnd
					}
				}
				end = containerEnd + len(trimEnclosingClosers(s[containerEnd:max(valEnd, containerEnd)], open))
				if checkedBareEnd != nil && valEnd > *checkedBareEnd {
					*checkedBareEnd = valEnd
				}
				return end, lastIdx, containerEnd
			}
			if bareCache != nil && valEnd <= fallback {
				return fallback, lastIdx, 0
			}
			end = textValueEnd(s, valStart, valEnd, open)
			if checkedBareEnd != nil && valEnd > *checkedBareEnd && valEnd-valStart > maxNestedKeyLen && strings.IndexByte(`"'\`, s[valStart]) < 0 {
				*checkedBareEnd = valEnd
			}
			return end, lastIdx, 0
		}
		idx = next
	}
	return fallback, lastIdx, 0
}

func textValueEnd(s string, start, end, open int) int {
	if _, quote := unquoteValue(s[start:end]); quote != "" {
		return end
	}
	rest := sensitiveValueEnd(s, start, start)
	return rest + len(trimEnclosingClosers(s[rest:max(end, rest)], open))
}

// hasNonEmptyTextValue reports whether s contains at least one byte before any
// optional text-value stop byte (whitespace, ",", ";", "&") that is neither
// delimiter whitespace nor closingPunctuation.
func hasNonEmptyTextValue(s string, stopOnTextStop bool) bool {
	for _, c := range []byte(s) {
		if stopOnTextStop && (strings.IndexByte(regexpSpace, c) >= 0 || c == ',' || c == ';' || c == '&') {
			return false
		}
		if strings.IndexByte(delimSpace, c) < 0 && strings.IndexByte(closingPunctuation, c) < 0 {
			return true
		}
	}
	return false
}

// valueStartsAt reports whether a redactable value starts at s[i] (after
// optional whitespace), containing at least one byte outside delimSpace and
// closingPunctuation (so "{Password:abc-token: }" and empty quotes return false).
func valueStartsAt(s string, i int) bool {
	rest := strings.TrimLeft(s[i:], delimSpace)
	if rest != "" && strings.IndexByte(`"'\`, rest[0]) >= 0 {
		if q := quotedValueRe.FindString(rest); q != "" && quotedValueEnds(rest, len(q)) {
			inner, _ := unquoteValue(q)
			return hasNonEmptyTextValue(inner, false)
		}
	}
	return hasNonEmptyTextValue(rest, true)
}

func quotedValueEnds(s string, n int) bool {
	after := s[n:]
	if after == "" {
		return true
	}
	r, _ := utf8.DecodeRuneInString(after)
	if r == '_' || unicode.IsLetter(r) || unicode.IsDigit(r) {
		return false
	}
	_, quote := unquoteValue(s[:n])
	return !strings.HasPrefix(after, quote)
}

// openBrackets tracks unmatched "{" and "[" depth monotonically across a
// string so trimEnclosingClosers knows how many trailing closers belong to
// surrounding containers rather than the redacted value.
type openBrackets struct{ pos, depth int }

func (b *openBrackets) before(s string, i int) int {
	for ; b.pos < i; b.pos++ {
		switch s[b.pos] {
		case '{', '[':
			b.depth++
		case '}', ']':
			b.depth = max(b.depth-1, 0)
		}
	}
	return b.depth
}

func (b *openBrackets) skip(i int) { b.pos = max(b.pos, i) }

// trimEnclosingClosers strips trailing "}" and "]" (and punctuation after them)
// from v when they close brackets opened before v (at most open of them),
// keeping brackets opened inside v or followed by non-punctuation bytes.
func trimEnclosingClosers(v string, open int) string {
	tail := len(strings.TrimRight(v, closingPunctuation))
	var inner openBrackets
	depth := inner.before(v, tail)
	var closers []int
	for i := tail; i < len(v); i++ {
		if v[i] == '}' || v[i] == ']' {
			closers = append(closers, i)
		}
	}
	if j := max(depth, len(closers)-open); j < len(closers) {
		return v[:closers[j]]
	}
	return v
}

// sensitiveValueEnd returns the end of a "{" or "[" container value starting
// at s[start] (respecting quoted and backslash-quoted strings), or len(s) if
// unclosed; for non-container values it returns end unchanged.
func sensitiveValueEnd(s string, start, end int) int {
	if start >= len(s) || (s[start] != '{' && s[start] != '[') {
		return end
	}
	depth, quote, escaped := 0, byte(0), false
	for i := start; i < len(s); i++ {
		c := s[i]
		switch {
		case escaped:
			if c != '\\' || i+1 == len(s) {
				break
			}
			switch s[i+1] {
			case quote:
				quote, escaped = 0, false
				i++
			case '\\':
				i += 2
				if i < len(s) && s[i] == '\\' {
					i++
				}
			default:
				i++
			}
		case c == '\\':
			if quote == 0 && i+1 < len(s) && (s[i+1] == '"' || s[i+1] == '\'') {
				quote, escaped = s[i+1], true
			}
			i++
		case quote != 0:
			if c == quote {
				quote = 0
			}
		case c == '"' || c == '\'':
			quote = c
		case c == '{' || c == '[':
			depth++
		case c == '}' || c == ']':
			if depth--; depth == 0 {
				return max(end, i+1)
			}
		}
	}
	return len(s)
}

func unquoteValue(v string) (inner, quote string) {
	for _, q := range []string{`\"`, `\'`, `"`, `'`} {
		if len(v) >= 2*len(q) && strings.HasPrefix(v, q) && strings.HasSuffix(v, q) {
			return v[len(q) : len(v)-len(q)], q
		}
	}
	return v, ""
}

func isRedactedMarker(v string) bool {
	if isKnownSentinel(v) {
		return true
	}
	decoded, err := url.PathUnescape(v)
	return err == nil && decoded != v && isKnownSentinel(decoded)
}

func isRedactedValue(v string) bool {
	return isRedactedMarker(v) || isRedactedMarker(trimTrailingPunctuation(v))
}

func hasEncodedCredentialMarker(msg string) bool { return exposesEncodedPattern(msg, scrubErrorTokens) }

func exposesEncodedPattern(msg string, scrub func(string) string) bool {
	if msg == "" || isKnownSentinel(msg) {
		return false
	}
	cleaned := strings.ReplaceAll(strings.ReplaceAll(msg, "%5BREDACTED%5D", redactedValue), "%5bredacted%5d", redactedValue)
	canon := canonicalizeCredentialMarker(cleaned)
	if canon != cleaned && scrub(canon) != canon {
		return true
	}
	canonASCII := canonicalizeCredentialMarkerWith(cleaned, true)
	return canonASCII != cleaned && canonASCII != canon && scrub(canonASCII) != canonASCII
}

func hasAnyCredentialMarker(s string) bool {
	if s == "" {
		return false
	}
	if scrubErrorText(s) != s || hasCandidateQuotedSensitiveKey(s, 0, false) {
		return true
	}
	canon := canonicalizeCredentialMarker(s)
	return hasQuotedSensitiveKey(canon, false) || (canon != s && scrubErrorTokens(canon) != canon)
}

// applyContentFormatter runs formatter on payload. It fails closed: if the
// formatter returns an error or panics, it returns the "[FORMATTER_FAILED]"
// placeholder, a safe type-only diagnostic note for error_message, and true.
// Raw error strings or panic values are never logged because they may contain
// unredacted payload data.
func applyContentFormatter(formatter ContentFormatter, logger Logger, payload any, eventType string, debugErrors bool) (result any, errNote string, failed bool) {
	if formatter == nil {
		return payload, "", false
	}
	defer func() {
		if r := recover(); r != nil {
			if logger != nil {
				logger.Printf("agentanalytics: ContentFormatter panicked for event %s (type=%T); content replaced", eventType, r)
			}
			result, errNote, failed = formattingFailedPlaceholder, "content_formatter panicked", true
		}
	}()
	formatted, err := formatter(payload, eventType)
	if err != nil {
		if logger != nil {
			if debugErrors {
				logger.Printf("agentanalytics: ContentFormatter failed for event %s (type=%T, err_len=%d); content replaced", eventType, err, len(err.Error()))
			} else {
				logger.Printf("agentanalytics: ContentFormatter failed for event %s (%T); content replaced", eventType, err)
			}
		}
		return formattingFailedPlaceholder, fmt.Sprintf("content_formatter raised %T", err), true
	}
	return formatted, "", false
}

// Payload columns that PayloadColumnDenylist may suppress.
const (
	columnContent      = "content"
	columnContentParts = "content_parts"
	columnAttributes   = "attributes"
	columnLatencyMS    = "latency_ms"
)

// parsePayloadColumnDenylist validates cols and returns them as a set.
func parsePayloadColumnDenylist(cols []string) (map[string]struct{}, error) {
	denied := make(map[string]struct{}, len(cols))
	for _, c := range cols {
		switch c {
		case columnContent, columnContentParts, columnAttributes, columnLatencyMS:
			denied[c] = struct{}{}
		default:
			return nil, fmt.Errorf("unsupported PayloadColumnDenylist entry %q: allowed values are %q, %q, %q and %q",
				c, columnContent, columnContentParts, columnAttributes, columnLatencyMS)
		}
	}
	return denied, nil
}

// customMetadataFilter selects CustomMetadata keys by exact name or by prefix
// (entries ending in "*").
type customMetadataFilter struct {
	exact    map[string]struct{}
	prefixes []string
}

func newCustomMetadataFilter(allowlist []string) customMetadataFilter {
	f := customMetadataFilter{exact: make(map[string]struct{})}
	for _, entry := range allowlist {
		if prefix, ok := strings.CutSuffix(entry, "*"); ok {
			f.prefixes = append(f.prefixes, prefix)
		} else {
			f.exact[entry] = struct{}{}
		}
	}
	return f
}

func (f customMetadataFilter) allows(key string) bool {
	if _, ok := f.exact[key]; ok {
		return true
	}
	for _, p := range f.prefixes {
		if strings.HasPrefix(key, p) {
			return true
		}
	}
	return false
}

// apply returns the allowed entries of md, or nil if there are none.
func (f customMetadataFilter) apply(md map[string]any) map[string]any {
	var out map[string]any
	for k, v := range md {
		if !f.allows(k) {
			continue
		}
		if out == nil {
			out = make(map[string]any)
		}
		out[k] = v
	}
	return out
}
