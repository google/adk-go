// Copyright 2025 Google LLC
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

package responses

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/google/go-cmp/cmp"
	oairesponses "github.com/openai/openai-go/v3/responses"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal"

	"google.golang.org/adk/v2/model/openaimodel/internal/shared"
)

func decodeEvent(tb testing.TB, body string) oairesponses.ResponseStreamEventUnion {
	tb.Helper()
	var evt oairesponses.ResponseStreamEventUnion
	if err := json.Unmarshal([]byte(body), &evt); err != nil {
		tb.Fatalf("decodeEvent: %v", err)
	}
	return evt
}

func TestStreamTranslator_TextDelta(t *testing.T) {
	tr := newStreamTranslator()
	event := decodeEvent(t, `{"type":"response.output_text.delta","delta":"chunk"}`)
	resp, err := tr.process(event)
	if err != nil {
		t.Fatalf("process() err = %v", err)
	}
	if resp == nil || resp.Candidates[0].Content.Parts[0].Text != "chunk" {
		t.Fatalf("unexpected translation: %+v", resp)
	}
}

func TestStreamTranslator_RefusalDelta(t *testing.T) {
	tr := newStreamTranslator()
	event := decodeEvent(t, `{"type":"response.refusal.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"I cannot help with that.","sequence_number":1}`)
	resp, err := tr.process(event)
	if err != nil {
		t.Fatalf("process() err = %v", err)
	}
	if resp == nil || len(resp.Candidates) != 1 || len(resp.Candidates[0].Content.Parts) != 1 {
		t.Fatalf("unexpected translation: %+v", resp)
	}
	part := resp.Candidates[0].Content.Parts[0]
	if part.Text != "I cannot help with that." {
		t.Errorf("part.Text = %q, want %q", part.Text, "I cannot help with that.")
	}
	if part.Thought {
		t.Error("part.Thought = true, want false")
	}
}

func TestStreamTranslator_EmptyRefusalDelta(t *testing.T) {
	tr := newStreamTranslator()
	event := decodeEvent(t, `{"type":"response.refusal.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"","sequence_number":1}`)
	resp, err := tr.process(event)
	if err != nil {
		t.Fatalf("process() err = %v", err)
	}
	if resp != nil {
		t.Fatalf("process() response = %+v, want nil", resp)
	}
}

// TestStreamTranslator_EmptyDeltas pins that an empty delta yields no part and
// buffers nothing. TestStreamTranslator_EmptyRefusalDelta covers the refusal
// delta.
func TestStreamTranslator_EmptyDeltas(t *testing.T) {
	tests := []struct {
		name  string
		event string
	}{
		{
			name:  "output text",
			event: `{"type":"response.output_text.delta","delta":""}`,
		},
		{
			name:  "reasoning text",
			event: `{"type":"response.reasoning_text.delta","delta":""}`,
		},
		{
			name:  "reasoning summary text",
			event: `{"type":"response.reasoning_summary_text.delta","delta":""}`,
		},
		{
			name:  "function call arguments",
			event: `{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":""}`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tr := newStreamTranslator()
			resp, err := tr.process(decodeEvent(t, tc.event))
			if err != nil {
				t.Fatalf("process() err = %v", err)
			}
			if resp != nil {
				t.Errorf("process() returned a response, want none")
			}
			if got := len(tr.functionArgs); got != 0 {
				t.Errorf("len(functionArgs) = %d, want 0", got)
			}
		})
	}
}

func TestStreamTranslator_FunctionCall(t *testing.T) {
	tr := newStreamTranslator()
	added := decodeEvent(t, `{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_real","name":"lookup"}}`)
	if _, err := tr.process(added); err != nil {
		t.Fatalf("process(added) err = %v", err)
	}
	delta := decodeEvent(t, `{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"city\":\""}`)
	if _, err := tr.process(delta); err != nil {
		t.Fatalf("process(delta) err = %v", err)
	}
	delta = decodeEvent(t, `{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"Paris\"}"}`)
	if _, err := tr.process(delta); err != nil {
		t.Fatalf("process(delta) err = %v", err)
	}
	done := decodeEvent(t, `{"type":"response.function_call_arguments.done","item_id":"fc_1","arguments":""}`)
	resp, err := tr.process(done)
	if err != nil {
		t.Fatalf("process(done) err = %v", err)
	}
	part := resp.Candidates[0].Content.Parts[0]
	if part.FunctionCall == nil || part.FunctionCall.Name != "lookup" {
		t.Fatalf("function call not translated: %+v", part)
	}
	if part.FunctionCall.Args["city"] != "Paris" {
		t.Fatalf("args mismatch: %+v", part.FunctionCall.Args)
	}
	if part.FunctionCall.ID != "call_real" {
		t.Fatalf("call ID mismatch, got %q, want %q", part.FunctionCall.ID, "call_real")
	}
}

// TestStreamTranslator_FunctionCallNameOnlyOnDoneEvent pins where the name may
// come from. The OpenAI API does not put one on the done event, so the SDK no
// longer decodes it and response.output_item.added is the only source. A
// provider that sends the name only on the done event loses it, and a nameless
// call is dropped rather than surfaced, so the loss is silent.
func TestStreamTranslator_FunctionCallNameOnlyOnDoneEvent(t *testing.T) {
	tr := newStreamTranslator()
	done := decodeEvent(t, `{"type":"response.function_call_arguments.done","item_id":"fc_1","name":"lookup","arguments":"{}"}`)
	resp, err := tr.process(done)
	if err != nil {
		t.Fatalf("process(done) err = %v", err)
	}
	part := resp.Candidates[0].Content.Parts[0]
	if part.FunctionCall == nil {
		t.Fatalf("no function call: %+v", part)
	}
	if part.FunctionCall.Name != "" {
		t.Errorf("FunctionCall.Name = %q, want empty: the done event is not a name source", part.FunctionCall.Name)
	}
}

// TestStreamTranslator_MissingItemID pins that a function call arguments event
// without an item_id is rejected rather than buffered or emitted: nothing ties
// it to its call's arguments, name or call ID.
func TestStreamTranslator_MissingItemID(t *testing.T) {
	tests := []struct {
		name  string
		event string
	}{
		{
			name:  "delta",
			event: `{"type":"response.function_call_arguments.delta","item_id":"","delta":"{\"query\":\"cats\"}"}`,
		},
		{
			name:  "empty delta",
			event: `{"type":"response.function_call_arguments.delta","item_id":"","delta":""}`,
		},
		{
			name:  "done with inline arguments",
			event: `{"type":"response.function_call_arguments.done","item_id":"","arguments":"{\"query\":\"cats\"}"}`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			resp, err := newStreamTranslator().process(decodeEvent(t, tc.event))
			if !errors.Is(err, errFunctionCallMissingItemID) {
				t.Errorf("process() err = %v, want %v", err, errFunctionCallMissingItemID)
			}
			if resp != nil {
				t.Errorf("process() returned a response, want none")
			}
		})
	}
}

// TestStreamTranslator_DirectFields pins that the delta and arguments-done
// branches read the fields the SDK already decoded onto the event. The event
// under test is a struct literal, which leaves JSON.raw empty, so a branch
// that decoded the event a second time through AsResponse*() would find no
// fields at all.
func TestStreamTranslator_DirectFields(t *testing.T) {
	wantCall := &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc_1", Args: map[string]any{"k": "v"}}}
	tests := []struct {
		name string
		// events run in order on one translator. Only the last may yield a
		// response.
		events []oairesponses.ResponseStreamEventUnion
		want   *genai.Part
	}{
		{
			name:   "output text delta",
			events: []oairesponses.ResponseStreamEventUnion{{Type: responseOutputTextDelta, Delta: "hello"}},
			want:   &genai.Part{Text: "hello"},
		},
		{
			name:   "refusal delta",
			events: []oairesponses.ResponseStreamEventUnion{{Type: responseRefusalDelta, Delta: "no"}},
			want:   &genai.Part{Text: "no"},
		},
		{
			name:   "reasoning text delta",
			events: []oairesponses.ResponseStreamEventUnion{{Type: responseReasoningTextDelta, Delta: "step"}},
			want:   &genai.Part{Text: "step", Thought: true},
		},
		{
			name:   "reasoning summary text delta",
			events: []oairesponses.ResponseStreamEventUnion{{Type: responseReasoningSummaryTextDelta, Delta: "brief"}},
			want:   &genai.Part{Text: "brief", Thought: true},
		},
		{
			// The done event is decoded and carries no arguments, so the call
			// can only be built from what the literal delta buffered.
			name: "function call arguments delta",
			events: []oairesponses.ResponseStreamEventUnion{
				{Type: responseFunctionCallArgumentsDelta, ItemID: "fc_1", Delta: `{"k":"v"}`},
				decodeEvent(t, `{"type":"response.function_call_arguments.done","item_id":"fc_1","arguments":""}`),
			},
			want: wantCall,
		},
		{
			// The delta is decoded and buffers other arguments, so the call
			// matches only if the literal done event's own arguments are used.
			name: "function call arguments done",
			events: []oairesponses.ResponseStreamEventUnion{
				decodeEvent(t, `{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"stale\":true}"}`),
				{Type: responseFunctionCallArgumentsDone, ItemID: "fc_1", Arguments: `{"k":"v"}`},
			},
			want: wantCall,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tr := newStreamTranslator()
			var got *genai.GenerateContentResponse
			for i, evt := range tc.events {
				resp, err := tr.process(evt)
				if err != nil {
					t.Fatalf("process(events[%d]) err = %v", i, err)
				}
				if i < len(tc.events)-1 && resp != nil {
					t.Fatalf("process(events[%d]) returned a response, want none", i)
				}
				got = resp
			}
			if !cmp.Equal(shared.SinglePartResponse(tc.want), got) {
				t.Errorf("process() response mismatch (nil=%t)", got == nil)
			}
		})
	}
}

func TestStreamTranslator_WithAggregator(t *testing.T) {
	tr := newStreamTranslator()
	aggregator := llminternal.NewStreamingResponseAggregator()

	events := []oairesponses.ResponseStreamEventUnion{
		decodeEvent(t, `{"type":"response.output_text.delta","delta":"hel"}`),
		decodeEvent(t, `{"type":"response.output_text.delta","delta":"lo"}`),
	}
	var finalText string
	for _, evt := range events {
		resp, err := tr.process(evt)
		if err != nil || resp == nil {
			t.Fatalf("unexpected translator result: resp=%v err=%v", resp, err)
		}
		for llmResp, err := range aggregator.ProcessResponse(context.Background(), resp) {
			if err != nil {
				t.Fatalf("aggregator err = %v", err)
			}
			if !llmResp.Partial && llmResp.Content != nil && len(llmResp.Content.Parts) > 0 {
				finalText += llmResp.Content.Parts[0].Text
			}
		}
	}
	if final := aggregator.Close(); final != nil && final.Content != nil && len(final.Content.Parts) > 0 {
		finalText += final.Content.Parts[0].Text
	}
	if finalText != "hello" {
		t.Fatalf("aggregated text mismatch got=%q", finalText)
	}
}

func TestStreamTranslator_ResponseFailed(t *testing.T) {
	tr := newStreamTranslator()
	event := decodeEvent(t, `{"type":"response.failed","response":{"id":"resp_123","status":"failed","error":{"code":"server_error","message":"the model failed to generate a response"}}}`)
	resp, err := tr.process(event)
	if resp != nil {
		t.Errorf("process() = %+v, want nil alongside the error", resp)
	}
	if !errors.Is(err, shared.ErrResponseFailed) {
		t.Fatalf("process() err = %v, want errors.Is(err, shared.ErrResponseFailed)", err)
	}
	if want := `openai: response failed (id "resp_123", code "server_error"): "the model failed to generate a response"`; err.Error() != want {
		t.Errorf("process() err = %q, want %q", err, want)
	}
}

// TestStreamTranslator_ResponseFailed_PathsAgree pins that one server failure
// reads the same on the blocking path and as a streamed "response.failed".
// Comparing the two texts to each other, not to literals, is what stops them
// drifting apart again.
func TestStreamTranslator_ResponseFailed_PathsAgree(t *testing.T) {
	tests := []struct {
		name    string
		errJSON string
	}{
		{name: "message and code", errJSON: `,"error":{"code":"server_error","message":"upstream exploded"}`},
		{name: "message only", errJSON: `,"error":{"message":"upstream exploded"}`},
		{name: "code only", errJSON: `,"error":{"code":"rate_limit_exceeded"}`},
		{name: "no error object", errJSON: ``},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			event := decodeEvent(t, `{"type":"response.failed","response":{"status":"failed"`+tc.errJSON+`}}`)
			failed := event.AsResponseFailed()

			_, streamErr := newStreamTranslator().process(event)
			_, blockErr := convertResponse(&failed.Response)

			for path, err := range map[string]error{"stream": streamErr, "blocking": blockErr} {
				if !errors.Is(err, shared.ErrResponseFailed) {
					t.Fatalf("%s path err = %v, want errors.Is(err, shared.ErrResponseFailed)", path, err)
				}
			}
			if streamErr.Error() != blockErr.Error() {
				t.Errorf("paths disagree:\n stream   = %q\n blocking = %q", streamErr, blockErr)
			}
		})
	}
}

// BenchmarkStreamTranslator_Process measures translating the events a stream
// carries most often. The events are decoded once, outside the loop, so each
// result is the cost of process alone. decode_and_process_output_text_delta
// adds the SDK's own decode of the event, which a real stream pays for every
// event, to show how much of that total process accounts for.
func BenchmarkStreamTranslator_Process(b *testing.B) {
	const (
		textDelta         = `{"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"sequence_number":7,"delta":" world","logprobs":[]}`
		textDeltaLogprobs = `{"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"sequence_number":7,"delta":" world","logprobs":[{"token":" world","logprob":-0.01,"top_logprobs":[{"token":" world","logprob":-0.01}]}]}`
	)
	for _, bc := range []struct {
		name  string
		event string
	}{
		{name: "output_text_delta", event: textDelta},
		{name: "output_text_delta_with_logprobs", event: textDeltaLogprobs},
	} {
		b.Run(bc.name, func(b *testing.B) {
			tr := newStreamTranslator()
			evt := decodeEvent(b, bc.event)
			b.ReportAllocs()
			for b.Loop() {
				if _, err := tr.process(evt); err != nil {
					b.Fatal(err)
				}
			}
		})
	}

	b.Run("decode_and_process_output_text_delta", func(b *testing.B) {
		tr := newStreamTranslator()
		data := []byte(textDelta)
		b.ReportAllocs()
		for b.Loop() {
			var evt oairesponses.ResponseStreamEventUnion
			if err := json.Unmarshal(data, &evt); err != nil {
				b.Fatal(err)
			}
			if _, err := tr.process(evt); err != nil {
				b.Fatal(err)
			}
		}
	})

	// One streamed call: its arguments in eight deltas, then the done event.
	b.Run("function_call_arguments", func(b *testing.B) {
		var events []oairesponses.ResponseStreamEventUnion
		for _, chunk := range []string{`{\"`, `city`, `\":\"`, `Paris`, `\",\"`, `unit`, `\":\"`, `celsius\"}`} {
			events = append(events, decodeEvent(b, `{"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"sequence_number":7,"delta":"`+chunk+`"}`))
		}
		events = append(events, decodeEvent(b, `{"type":"response.function_call_arguments.done","item_id":"fc_1","output_index":0,"sequence_number":7,"arguments":"{\"city\":\"Paris\",\"unit\":\"celsius\"}"}`))
		tr := newStreamTranslator()
		b.ReportAllocs()
		for b.Loop() {
			// The done event drops the call's entries. Putting them back is what
			// response.output_item.added does on a real stream, and it keeps
			// itemIDFallbacks from growing with every iteration.
			tr.itemToCallID["fc_1"] = "call_1"
			tr.itemToName["fc_1"] = "lookup"
			for _, evt := range events {
				if _, err := tr.process(evt); err != nil {
					b.Fatal(err)
				}
			}
		}
	})
}
