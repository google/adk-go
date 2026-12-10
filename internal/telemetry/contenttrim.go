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

package telemetry

import (
	"encoding/json"
	"unicode/utf8"

	"go.opentelemetry.io/otel/attribute"
)

// minTrimBytes is the smallest a payload is cut to. A payload at or below it is
// never touched, so a short question or a short tool result is always recorded
// whole.
const minTrimBytes = 256

// trimContent shortens v to fit limit bytes of JSON when it is the input
// messages of a call and has payloads large enough to give up bytes. It reports
// false when v cannot be shortened to fit, and the caller drops the attribute
// instead.
//
// Only the input grows with the session, as every call carries the whole
// conversation so far. The output of one call, the system instructions and a
// tool's arguments or result keep being dropped when over the limit.
func trimContent(key attribute.Key, v contentValue, limit int) (contentValue, bool) {
	msgs, ok := v.(messageList)
	if !ok || key != genAIInputMessages {
		return nil, false
	}
	return trimToFit(msgs, limit)
}

// trimToFit cuts the largest payloads of msgs, and only those, until the JSON
// encoding fits limit. Every turn and part is kept, in order. Each payload
// larger than the chosen cap is replaced by its first cap bytes and marked
// truncated, and the cap is the largest one that fits, so the cut falls evenly
// on the large payloads and leaves the small ones whole.
//
// A conversation is rebuilt on every model call, so it grows with the session
// and past the limit a long investigation would otherwise record nothing at
// all. The conversation is not silently shortened: a cut payload says so, and a
// consumer that needs the original reads it from where the application stores
// it.
//
// It reports false when even the smallest cap leaves msgs over limit, which
// means the turns themselves are too many to record.
func trimToFit(msgs messageList, limit int) (messageList, bool) {
	fits := func(c int) bool {
		encoded, err := json.Marshal(capPayloads(msgs, c))
		return err == nil && len(encoded) <= limit
	}
	// With no payload above the floor, capping changes nothing, so this is also
	// the check that msgs has no payload to give up. No cap above limit can fit.
	lo, hi := minTrimBytes, min(largestPayload(msgs), limit)
	if !fits(lo) {
		return nil, false
	}
	// Invariant: lo fits, and anything above hi cuts nothing.
	for lo < hi {
		mid := lo + (hi-lo+1)/2
		if fits(mid) {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	return capPayloads(msgs, lo), true
}

// payloadBytes is the size of the part's cuttable payload, or 0 for a part with
// none.
func payloadBytes(p contentValue) int {
	switch p := p.(type) {
	case textPart:
		return len(p.Content)
	case toolCallPart:
		return len(p.Arguments)
	case toolResponsePart:
		return len(p.Response)
	}
	return 0
}

func largestPayload(msgs messageList) int {
	var largest int
	for _, m := range msgs {
		for _, p := range m.Parts {
			largest = max(largest, payloadBytes(p))
		}
	}
	return largest
}

// capPayloads returns a copy of msgs with every payload over limit bytes cut to
// its first limit bytes. msgs is not modified.
func capPayloads(msgs messageList, limit int) messageList {
	out := make(messageList, len(msgs))
	for i, m := range msgs {
		parts := make(partList, len(m.Parts))
		for j, p := range m.Parts {
			parts[j] = capPayload(p, limit)
		}
		m.Parts = parts
		out[i] = m
	}
	return out
}

// capPayload cuts p's payload to limit bytes and marks it truncated. Tool
// payloads are JSON, and a cut piece of JSON is not, so a cut payload becomes a
// JSON string holding the start of the encoding.
func capPayload(p contentValue, limit int) contentValue {
	switch p := p.(type) {
	case textPart:
		if len(p.Content) > limit {
			p.Content, p.Truncated = cutUTF8(p.Content, limit), true
		}
		return p
	case toolCallPart:
		if len(p.Arguments) > limit {
			p.Arguments, p.Truncated = cutJSON(p.Arguments, limit), true
		}
		return p
	case toolResponsePart:
		if len(p.Response) > limit {
			p.Response, p.Truncated = cutJSON(p.Response, limit), true
		}
		return p
	}
	return p
}

// cutJSON is the first limit bytes of raw, as a JSON string. Only the part of
// raw the cut can reach is copied into a string.
func cutJSON(raw rawJSON, limit int) rawJSON {
	encoded, err := json.Marshal(cutUTF8(string(raw[:min(len(raw), limit+utf8.UTFMax)]), limit))
	if err != nil {
		// Unreachable: a string always encodes.
		return rawJSON(unserializablePlaceholder)
	}
	return encoded
}

// cutUTF8 is the longest prefix of s within n bytes that does not end inside a
// character, since OTLP exporters reject invalid UTF-8. A character is at most
// utf8.UTFMax bytes, so the cut backs off at most that far: bytes that are not
// UTF-8 at all have no character to respect and are cut where they are.
func cutUTF8(s string, n int) string {
	if n >= len(s) {
		return s
	}
	for i := n; i >= 0 && i > n-utf8.UTFMax; i-- {
		if utf8.RuneStart(s[i]) {
			return s[:i]
		}
	}
	return s[:n]
}
