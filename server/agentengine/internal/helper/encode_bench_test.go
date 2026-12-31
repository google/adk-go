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

package helper

import (
	"encoding/json"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/server/agentengine/internal/models"
	"google.golang.org/adk/v2/session"
)

func benchmarkEvents() (session.Event, session.Event) {
	chunk := session.Event{
		ID: "e1", InvocationID: "i1", Author: "agent", Timestamp: time.UnixMicro(1733040000123456),
		LLMResponse: model.LLMResponse{
			Partial: true,
			Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "Checking"}}},
		},
	}
	rich := chunk
	rich.LLMResponse = model.LLMResponse{
		Content: &genai.Content{Role: "model", Parts: []*genai.Part{
			{Text: "Checking the order.", ThoughtSignature: []byte{1, 2, 3}},
			{FunctionCall: &genai.FunctionCall{ID: "f1", Name: "lookup", Args: map[string]any{"order": 42}}},
		}},
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 32, CandidatesTokenCount: 8, TotalTokenCount: 40},
	}
	rich.LongRunningToolIDs = []string{"f1"}
	rich.Actions.StateDelta = map[string]any{"status": "pending"}
	rich.NodeInfo = &session.NodeInfo{Path: "checkout"}
	rich.RequestedInput = &session.RequestInput{
		InterruptID: "approval",
		ResponseSchema: &jsonschema.Schema{Type: "object", Properties: map[string]*jsonschema.Schema{
			"approved": {Type: "boolean", Default: json.RawMessage(`false`)},
		}},
	}
	rich.Output = struct{ OrderID int }{OrderID: 42}
	return chunk, rich
}

func BenchmarkConvertSnake(b *testing.B) {
	chunk, event := benchmarkEvents()
	rich := EventForStream(&event)
	if _, ok := rich.Output.(json.RawMessage); !ok {
		b.Fatal("EventForStream dropped the benchmark output")
	}
	for _, tc := range []struct {
		name  string
		input any
	}{
		{"streaming_chunk", chunk},
		{"rich_event", *rich},
		{"streaming_response_envelope", models.StreamingAgentRunWithEventsResponse{Events: []*session.Event{rich}, SessionID: "s1"}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			if _, err := convertSnake("", tc.input); err != nil {
				b.Fatal("convertSnake warm-up failed")
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := convertSnake("", tc.input); err != nil {
					b.Fatal("convertSnake failed")
				}
			}
		})
	}
	b.Run("event_for_stream_output", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if EventForStream(&event).Output == nil {
				b.Fatal("EventForStream dropped the benchmark output")
			}
		}
	})
}

func BenchmarkEmitJSON(b *testing.B) {
	chunk, event := benchmarkEvents()
	for _, tc := range []struct {
		name  string
		event session.Event
	}{
		{"streaming_chunk", chunk},
		{"rich_event", *EventForStream(&event)},
	} {
		b.Run(tc.name, func(b *testing.B) {
			rw := httptest.NewRecorder()
			if err := EmitJSON(rw, tc.event); err != nil {
				b.Fatal("EmitJSON warm-up failed")
			}
			if tc.event.RequestedInput != nil {
				var fields map[string]json.RawMessage
				if err := json.Unmarshal(rw.Body.Bytes(), &fields); err != nil || fields["requested_input"] == nil || fields["requestedInput"] != nil {
					b.Fatal("EmitJSON did not use the snake-case encoder")
				}
			}
			// Discard writes after checking the wire format, but still flush.
			rw.Body = nil
			b.ReportAllocs()
			for b.Loop() {
				if err := EmitJSON(rw, tc.event); err != nil {
					b.Fatal("EmitJSON failed")
				}
			}
		})
	}
}
