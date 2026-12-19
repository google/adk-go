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
	"fmt"
	"log"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

// toolRound is a model turn calling a tool and the turn answering it, as a
// conversation accumulates them. The response holds size bytes of payload.
func toolRound(id string, size int) []*genai.Content {
	return []*genai.Content{
		{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
			ID: id, Name: "search", Args: map[string]any{"q": id},
		}}}},
		{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
			ID: id, Name: "search", Response: map[string]any{"rows": strings.Repeat("r", size)},
		}}}},
	}
}

func userTurn(text string) *genai.Content {
	return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: text}}}
}

// recordedInput returns the decoded gen_ai.input.messages of a request, failing
// the test when the attribute was not recorded.
func recordedInput(t *testing.T, contents []*genai.Content) []map[string]any {
	t.Helper()
	msgs, _ := recordedInputSize(t, contents)
	return msgs
}

// recordedInputSize is recordedInput and the attribute's size in bytes. It holds
// the attribute to the limit the implementation promises, not only to the one
// the backend enforces, so a cap that is a byte too generous fails here.
func recordedInputSize(t *testing.T, contents []*genai.Content) ([]map[string]any, int) {
	t.Helper()
	raw, ok := attrJSON(spanContentAttributes(requestContent(&model.LLMRequest{Contents: contents})), genAIInputMessages)
	if !ok {
		t.Fatal("gen_ai.input.messages was dropped")
	}
	if len(raw) > maxContentAttributeBytes {
		t.Errorf("attribute is %d bytes, over the %d the implementation allows", len(raw), maxContentAttributeBytes)
	}
	if len(raw) > cloudTraceAttributeValueLimit {
		t.Errorf("attribute is %d bytes, over the %d the backend accepts", len(raw), cloudTraceAttributeValueLimit)
	}
	var msgs []map[string]any
	if err := json.Unmarshal([]byte(raw), &msgs); err != nil {
		t.Fatalf("attribute is not valid JSON: %v", err)
	}
	return msgs, len(raw)
}

// messageParts returns the parts of message i.
func messageParts(t *testing.T, msgs []map[string]any, i int) []map[string]any {
	t.Helper()
	raw, _ := msgs[i]["parts"].([]any)
	out := make([]map[string]any, len(raw))
	for j, p := range raw {
		out[j], _ = p.(map[string]any)
	}
	return out
}

func forBothSchemas(t *testing.T, fn func(t *testing.T)) {
	t.Helper()
	for _, schema := range []string{otelSemconv136, "otel_semconv_1_44"} {
		t.Run(schema, func(t *testing.T) {
			captureContent(t)
			t.Setenv(adkTelemetrySchemaVersionOptIn, schema)
			fn(t)
		})
	}
}

// TestOversizedInputIsTrimmedNotDropped is the point of this file: a long
// conversation keeps every turn, in order, and loses only the tail of its
// largest payloads, each of which says so.
func TestOversizedInputIsTrimmedNotDropped(t *testing.T) {
	forBothSchemas(t, func(t *testing.T) {
		contents := []*genai.Content{userTurn("what is wrong with ring 12?")}
		for i := range 20 {
			contents = append(contents, toolRound(fmt.Sprintf("c%d", i), 10_000)...)
		}

		msgs, size := recordedInputSize(t, contents)

		if len(msgs) != len(contents) {
			t.Fatalf("recorded %d messages, want all %d turns", len(msgs), len(contents))
		}
		// The cap is the largest that fits: a trimmer that cut everything to the
		// floor would also fit, and would throw away evidence it had room for.
		if slack := maxContentAttributeBytes - size; slack > 1024 {
			t.Errorf("attribute uses %d of %d bytes, want the cut to use the room it has", size, maxContentAttributeBytes)
		}
		if got := messageParts(t, msgs, 0)[0]["content"]; got != "what is wrong with ring 12?" {
			t.Errorf("the question was changed: %v", got)
		}
		var marked int
		for i := 1; i < len(msgs); i++ {
			for _, p := range messageParts(t, msgs, i) {
				if p["type"] == "tool_call_response" && p["truncated"] == true {
					marked++
				}
			}
		}
		if marked == 0 {
			t.Error("no tool response is marked truncated although the conversation was cut to fit")
		}
	})
}

// TestTrimLeavesSmallPayloadsAlone shows the cut falls on the large payload
// only. A small tool result next to a huge one is recorded whole.
func TestTrimLeavesSmallPayloadsAlone(t *testing.T) {
	forBothSchemas(t, func(t *testing.T) {
		contents := []*genai.Content{userTurn("status?")}
		contents = append(contents, toolRound("small", 100)...)
		contents = append(contents, toolRound("huge", 300_000)...)

		msgs := recordedInput(t, contents)

		small := messageParts(t, msgs, 2)[0]
		if small["truncated"] != nil {
			t.Errorf("a 100-byte result was marked truncated: %v", small)
		}
		if resp, _ := small["response"].(map[string]any); resp["rows"] != strings.Repeat("r", 100) {
			t.Errorf("the small result was changed: %v", small["response"])
		}
		huge := messageParts(t, msgs, 4)[0]
		if huge["truncated"] != true {
			t.Errorf("the 300 KB result is not marked truncated (truncated=%v)", huge["truncated"])
		}
		head, _ := huge["response"].(string)
		if !strings.HasPrefix(head, `{"rows":"rrrr`) {
			t.Errorf("the truncated result is not a prefix of the original payload (%d bytes)", len(head))
		}
	})
}

// TestTrimCapsLargePayloadsEqually keeps one very large result from taking the
// budget of the others: every payload above the cap is cut to the same length.
func TestTrimCapsLargePayloadsEqually(t *testing.T) {
	forBothSchemas(t, func(t *testing.T) {
		contents := []*genai.Content{userTurn("q")}
		for i, size := range []int{50_000, 100_000, 200_000} {
			contents = append(contents, toolRound(fmt.Sprintf("c%d", i), size)...)
		}

		msgs := recordedInput(t, contents)

		var lengths []int
		for i := 1; i < len(msgs); i++ {
			for _, p := range messageParts(t, msgs, i) {
				if head, ok := p["response"].(string); ok && p["type"] == "tool_call_response" {
					lengths = append(lengths, len(head))
				}
			}
		}
		if len(lengths) != 3 || lengths[0] != lengths[1] || lengths[1] != lengths[2] {
			t.Errorf("truncated payload lengths = %v, want three equal caps", lengths)
		}
	})
}

// TestTrimDoesNotCutInsideARune covers text parts: a cut multi-byte character
// would make the attribute invalid UTF-8, which OTLP exporters reject.
func TestTrimDoesNotCutInsideARune(t *testing.T) {
	forBothSchemas(t, func(t *testing.T) {
		original := strings.Repeat("é", 100_000)

		msgs := recordedInput(t, []*genai.Content{userTurn(original)})

		p := messageParts(t, msgs, 0)[0]
		content, _ := p["content"].(string)
		if !utf8.ValidString(content) || !strings.HasPrefix(original, content) {
			t.Errorf("trimmed text is not a clean prefix of the original (%d bytes)", len(content))
		}
		if p["truncated"] != true || p["type"] != "text" {
			t.Errorf("trimmed text part has type %v and truncated %v, want text and true", p["type"], p["truncated"])
		}
	})
}

// TestTrimCutsToolCallArguments covers the model's own output: a tool call whose
// arguments are large (a pasted document, a long query) is cut like a response.
func TestTrimCutsToolCallArguments(t *testing.T) {
	forBothSchemas(t, func(t *testing.T) {
		contents := []*genai.Content{userTurn("q"), {Role: genai.RoleModel, Parts: []*genai.Part{{
			FunctionCall: &genai.FunctionCall{ID: "c1", Name: "write", Args: map[string]any{"doc": strings.Repeat("d", 200_000)}},
		}}}}

		msgs := recordedInput(t, contents)

		call := messageParts(t, msgs, 1)[0]
		head, _ := call["arguments"].(string)
		if call["truncated"] != true || !strings.HasPrefix(head, `{"doc":"dddd`) {
			t.Errorf("tool call arguments were not cut to a marked prefix (truncated=%v)", call["truncated"])
		}
		if call["name"] != "write" || call["id"] != "c1" {
			t.Errorf("the call identity was lost (name=%v id=%v)", call["name"], call["id"])
		}
	})
}

// TestCutUTF8 pins the character boundary at every offset, which an
// end-to-end test reaches only when the cap happens to fall inside a character.
func TestCutUTF8(t *testing.T) {
	for _, tc := range []struct {
		s    string
		n    int
		want string
	}{
		{"abc", 10, "abc"},
		{"abc", 3, "abc"},
		{"abc", 2, "ab"},
		{"aé", 2, "a"},   // the cut would split é (2 bytes)
		{"aé", 3, "aé"},  // exactly at the end
		{"a€b", 3, "a"},  // € is 3 bytes: cuts at 2 and 3 fall inside it
		{"a€b", 4, "a€"}, // clean boundary
		{"€", 1, ""},     // nothing fits
		{"", 5, ""},
	} {
		if got := cutUTF8(tc.s, tc.n); got != tc.want {
			t.Errorf("cutUTF8(%q, %d) = %q, want %q", tc.s, tc.n, got, tc.want)
		}
	}
}

// payloadsOfKind is one payload of each cuttable kind, in
// n bytes. The tool payloads are JSON objects holding n bytes of
// the letter p, so a cut one is always a prefix of a known string.
func payloadsOfKind(n int) map[string]contentValue {
	return map[string]contentValue{
		"text": textPart{Type: partTypeText, Content: strings.Repeat("t", n)},
		// {"a":""} is 8 bytes, so each tool payload is exactly n bytes.
		"tool call":     toolCallPart{Type: partTypeToolCall, Name: "f", Arguments: toolPayload(map[string]any{"a": strings.Repeat("p", n-8)})},
		"tool response": toolResponsePart{Type: partTypeToolCallResponse, Name: "f", Response: toolPayload(map[string]any{"r": strings.Repeat("p", n-8)})},
	}
}

func encodedLen(t *testing.T, v any) int {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return len(b)
}

// TestTrimToFitUsesTheWholeBudget pins "the largest cap that fits" for every
// kind of payload, with the limit exactly at the size a cap of 777 bytes
// encodes to: one byte less room must give a smaller cap, and exactly that much
// room must not.
func TestTrimToFitUsesTheWholeBudget(t *testing.T) {
	for kind, part := range payloadsOfKind(3000) {
		t.Run(kind, func(t *testing.T) {
			// The largest payload comes first, with a small one after it, so the
			// size to search up to has to be the largest and not the last.
			msgs := messageList{{Role: roleUser, Parts: partList{part, textPart{Type: partTypeText, Content: "tail"}}}}
			const want = 777
			limit := encodedLen(t, capPayloads(msgs, want))

			got, ok := trimToFit(msgs, limit)

			if !ok || !reflect.DeepEqual(got, capPayloads(msgs, want)) {
				t.Errorf("trimToFit with room for exactly a %d-byte cap did not return that cap (ok=%t)", want, ok)
			}
			if smaller, ok := trimToFit(msgs, limit-1); !ok || reflect.DeepEqual(smaller, capPayloads(msgs, want)) {
				t.Errorf("trimToFit with one byte less room returned the same cap (ok=%t)", ok)
			}
		})
	}
}

// TestCapPayloadMarksOnlyWhatItCut: a payload exactly at the cap is recorded
// whole and unmarked, and one byte over is cut and marked.
func TestCapPayloadMarksOnlyWhatItCut(t *testing.T) {
	const limit = 300
	marked := func(p contentValue) bool {
		switch p := p.(type) {
		case textPart:
			return p.Truncated
		case toolCallPart:
			return p.Truncated
		case toolResponsePart:
			return p.Truncated
		}
		return false
	}
	for _, n := range []int{limit - 1, limit, limit + 1} {
		for kind, part := range payloadsOfKind(n) {
			t.Run(fmt.Sprintf("%s/%d", kind, n), func(t *testing.T) {
				cut := n > limit
				if payloadBytes(part) != n {
					t.Fatalf("test payload is %d bytes, want %d", payloadBytes(part), n)
				}
				got := capPayload(part, limit)
				if marked(got) != cut {
					t.Errorf("payload of %d bytes at a %d-byte cap: marked = %t, want %t", payloadBytes(part), limit, marked(got), cut)
				}
				if !cut && !reflect.DeepEqual(got, part) {
					t.Error("a payload within the cap was changed")
				}
			})
		}
	}
}

// TestCapPayloadNeverCutsInsideACharacter uses a cap that lands inside a
// two-byte character, which the end-to-end tests reach only by chance.
func TestCapPayloadNeverCutsInsideACharacter(t *testing.T) {
	const limit = 301 // odd: every character starts at an even offset
	text := textPart{Type: partTypeText, Content: strings.Repeat("é", 1000)}
	got := capPayload(text, limit).(textPart)
	if !utf8.ValidString(got.Content) || len(got.Content) != limit-1 || !strings.HasPrefix(text.Content, got.Content) {
		t.Errorf("text cut at %d bytes is %d bytes (valid UTF-8: %t), want a clean %d-byte prefix", limit, len(got.Content), utf8.ValidString(got.Content), limit-1)
	}

	call := toolCallPart{Type: partTypeToolCall, Name: "f", Arguments: toolPayload(map[string]any{"a": strings.Repeat("é", 1000)})}
	var head string
	if err := json.Unmarshal(capPayload(call, limit).(toolCallPart).Arguments, &head); err != nil || !utf8.ValidString(head) {
		t.Errorf("tool call arguments cut at %d bytes are not a valid JSON string of valid UTF-8: %v", limit, err)
	}
	if len(head) > limit {
		t.Errorf("tool call arguments cut at %d bytes hold %d bytes", limit, len(head))
	}
}

// TestCutUTF8KeepsInvalidInputAsFarAsItGoes: bytes that are not UTF-8 have no
// character to respect, so the cut is not backed off through them.
func TestCutUTF8KeepsInvalidInputAsFarAsItGoes(t *testing.T) {
	if got := cutUTF8(strings.Repeat("\x80", 1000), 500); len(got) != 500 {
		t.Errorf("a cut through 1000 stray continuation bytes kept %d bytes, want 500", len(got))
	}
}

// TestOnlyInputMessagesAreTrimmed: the other content attributes keep the
// behavior they had, which is to be dropped when over the limit.
func TestOnlyInputMessagesAreTrimmed(t *testing.T) {
	big := strings.Repeat("o", 3*maxContentAttributeBytes)
	for name, content := range map[string]contentAttr{
		"output messages":    {genAIOutputMessages, messageList{{Role: roleAssistant, Parts: partList{textPart{Type: partTypeText, Content: big}}}}},
		"system instruction": {genAISystemInstructions, partList{textPart{Type: partTypeText, Content: big}}},
		"tool call result":   {genAIToolCallResult, toolPayload(map[string]any{"r": big})},
	} {
		forBothSchemas(t, func(t *testing.T) {
			if got, ok := attrJSON(spanContentAttributes([]contentAttr{content}), content.key); ok {
				t.Errorf("%s of %d bytes was recorded, want it dropped", name, len(got))
			}
		})
	}
}

// TestAttributeThatFitsIsRecordedVerbatim guards the common case: nothing is
// cut, and nothing is marked, when the conversation fits.
func TestAttributeThatFitsIsRecordedVerbatim(t *testing.T) {
	forBothSchemas(t, func(t *testing.T) {
		contents := []*genai.Content{userTurn("hi")}
		contents = append(contents, toolRound("c0", 20_000)...)

		raw, _ := attrJSON(spanContentAttributes(requestContent(&model.LLMRequest{Contents: contents})), genAIInputMessages)

		if strings.Contains(raw, `"truncated"`) || !strings.Contains(raw, strings.Repeat("r", 20_000)) {
			t.Error("a conversation that fits was altered")
		}
	})
}

// TestOversizedAttributeIsDroppedWhenTrimmingCannotHelp keeps the old behavior
// for the one case a payload cap cannot fix: the structure itself (turns and
// small parts) is over the limit.
func TestOversizedAttributeIsDroppedWhenTrimmingCannotHelp(t *testing.T) {
	forBothSchemas(t, func(t *testing.T) {
		var contents []*genai.Content
		for range 40_000 {
			contents = append(contents, userTurn("x"))
		}
		var logged strings.Builder
		defer log.SetOutput(log.Writer())
		log.SetOutput(&logged)

		attrs := spanContentAttributes(requestContent(&model.LLMRequest{Contents: contents}))

		if got, ok := attrJSON(attrs, genAIInputMessages); ok {
			t.Errorf("an attribute of %d bytes was recorded, want it dropped", len(got))
		}
		if !strings.Contains(logged.String(), "leaving "+string(genAIInputMessages)+" off the span") {
			t.Errorf("dropping the attribute logged %q, want a warning naming it", logged.String())
		}
	})
}
