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
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	oairesponses "github.com/openai/openai-go/v3/responses"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model/openaimodel/internal/shared"
)

// errFunctionCallMissingItemID reports a function call arguments event with no
// item_id. The translator keys a call's buffered arguments, name and call ID by
// item ID, so such an event cannot be tied to its call: emitted anyway, the
// call has no name, and every call without an item_id would share one argument
// buffer. adk-python places stream events by output_index first
// (_openai_responses_llm.py, _stream_output_key); this translator does not
// track output_index, so it fails the turn rather than guess which call the
// event belongs to.
var errFunctionCallMissingItemID = errors.New("openai: streamed function call event missing item_id")

// streamTranslator helps us process OpenAI streaming events by buffering
// function arguments until a complete function call is received.
type streamTranslator struct {
	functionArgs map[string]*strings.Builder
	itemToCallID map[string]string
	itemToName   map[string]string
	// Complete calls whose IDs came from item_id. The aggregator retains the
	// call pointers, and the same ID string can also be a provider call_id.
	itemIDFallbacks map[*genai.FunctionCall]bool
}

func newStreamTranslator() *streamTranslator {
	return &streamTranslator{
		functionArgs:    make(map[string]*strings.Builder),
		itemToCallID:    make(map[string]string),
		itemToName:      make(map[string]string),
		itemIDFallbacks: make(map[*genai.FunctionCall]bool),
	}
}

func (t *streamTranslator) process(evt oairesponses.ResponseStreamEventUnion) (*genai.GenerateContentResponse, error) {
	// We process each incoming OpenAI streaming event and convert it into a
	// generic genai.GenerateContentResponse.
	// Delta and argument-done cases read fields off evt directly rather than
	// calling AsResponse*(), which re-unmarshals evt.JSON.raw on every event.
	switch evt.Type {
	case responseOutputTextDelta:
		if evt.Delta == "" {
			return nil, nil
		}
		// For text deltas, we create a response with a single text part.
		return shared.SinglePartResponse(&genai.Part{Text: evt.Delta}), nil
	case responseRefusalDelta:
		if evt.Delta == "" {
			return nil, nil
		}
		// Blocking responses expose refusals as text, so streaming does the same.
		return shared.SinglePartResponse(&genai.Part{Text: evt.Delta}), nil
	case responseReasoningTextDelta:
		if evt.Delta == "" {
			return nil, nil
		}
		// Reasoning text deltas are treated as thought parts.
		return shared.SinglePartResponse(&genai.Part{Text: evt.Delta, Thought: true}), nil
	case responseReasoningSummaryTextDelta:
		if evt.Delta == "" {
			return nil, nil
		}
		// Reasoning summary deltas are also treated as thought parts.
		return shared.SinglePartResponse(&genai.Part{Text: evt.Delta, Thought: true}), nil
	case responseFunctionCallArgumentsDelta:
		if evt.ItemID == "" {
			return nil, errFunctionCallMissingItemID
		}
		if evt.Delta != "" {
			// We buffer function call arguments as they stream in, identified by ItemID.
			buf := t.buffer(evt.ItemID)
			buf.WriteString(evt.Delta)
		}
		return nil, nil
	case responseFunctionCallArgumentsDone:
		if evt.ItemID == "" {
			return nil, errFunctionCallMissingItemID
		}
		// When function call arguments are complete, we emit the full function call.
		part, err := t.emitFunctionCall(evt.ItemID, evt.Arguments)
		if err != nil {
			return nil, err
		}
		return shared.SinglePartResponse(part), nil
	case responseFailed:
		failed := evt.AsResponseFailed()
		// Built by the same renderer the blocking path uses, so one server
		// failure reads the same however it arrived.
		return nil, failedResponseError(&failed.Response)
	case errorEvent:
		// Generic stream errors are also returned.
		// Same treatment as a failed response body: the text is the server's,
		// so it is capped, and quoted rather than interpolated bare.
		if msg := shared.ClipServerText(evt.Message); msg != "" {
			return nil, fmt.Errorf("openai stream error: %q", msg)
		}
		return nil, fmt.Errorf("openai stream error")
	case responseOutputItemAdded:
		added := evt.AsResponseOutputItemAdded()
		if added.Item.ID != "" && added.Item.CallID != "" {
			t.itemToCallID[added.Item.ID] = added.Item.CallID
		}
		if added.Item.ID != "" && added.Item.Name != "" {
			t.itemToName[added.Item.ID] = added.Item.Name
		}
		return nil, nil
	case responseOutputTextDone,
		responseRefusalDone,
		responseReasoningTextDone,
		responseReasoningSummaryTextDone,
		responseCompleted,
		responseIncomplete,
		responseInProgress,
		responseOutputItemDone:
		// Informational events with no part of their own. generateStream reads
		// the finish reason off the terminal ones directly.
		return nil, nil
	default:
		// We ignore any other unknown event types.
		return nil, nil
	}
}

// buffer is a helper that provides a strings.Builder for a given ItemID.
// We use this to accumulate partial function call arguments as they stream in.
func (t *streamTranslator) buffer(id string) *strings.Builder {
	if b, ok := t.functionArgs[id]; ok {
		return b
	}
	b := &strings.Builder{}
	t.functionArgs[id] = b
	return b
}

// emitFunctionCall is called when we receive a "response.function_call_arguments.done" event.
// We construct a genai.Part with a genai.FunctionCall by retrieving the complete,
// buffered function arguments (either from the done event or our functionArgs map)
// and unmarshaling them from JSON. Finally, we clean up the buffered arguments.
func (t *streamTranslator) emitFunctionCall(itemID, arguments string) (*genai.Part, error) {
	payload := arguments
	if payload == "" {
		if b, ok := t.functionArgs[itemID]; ok {
			payload = b.String()
		}
	}
	delete(t.functionArgs, itemID)

	callID, hasCallID := t.itemToCallID[itemID]
	if !hasCallID {
		callID = itemID
	}
	delete(t.itemToCallID, itemID)

	// The done event carries no name of its own: it arrived on the
	// function_call item of the earlier response.output_item.added event.
	name := t.itemToName[itemID]
	delete(t.itemToName, itemID)

	if payload == "" {
		payload = "{}"
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(payload), &args); err != nil {
		return nil, fmt.Errorf("openai: parse streamed function args: %w", err)
	}
	if args == nil {
		// Match the blocking path: JSON null means the call takes no arguments.
		args = map[string]any{}
	}
	call := &genai.FunctionCall{Name: name, ID: callID, Args: args}
	if !hasCallID {
		t.itemIDFallbacks[call] = true
	}
	return &genai.Part{FunctionCall: call}, nil
}
