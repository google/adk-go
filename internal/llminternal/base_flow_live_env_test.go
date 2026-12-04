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

package llminternal

import (
	"encoding/json"
	"iter"
	"testing"

	"github.com/gorilla/websocket"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

// Merging parallel live function responses keeps LiveSessionID both on the
// returned event and on the event serialized into the legacy merged-tools span.
func TestRunLiveParallelFunctionResponsesTraceLiveSessionID(t *testing.T) {
	t.Run("mergeParallelFunctionResponseEvents keeps LiveSessionID", func(t *testing.T) {
		ev1 := &session.Event{
			ID:     "e1",
			Author: "agent",
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  "user",
					Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "tool_a", Response: map[string]any{"ok": true}}}},
				},
				LiveSessionID: "live-sess-merge",
			},
		}
		ev2 := &session.Event{
			ID:     "e2",
			Author: "agent",
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  "user",
					Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: "c2", Name: "tool_b", Response: map[string]any{"ok": true}}}},
				},
				LiveSessionID: "live-sess-merge",
			},
		}
		merged, err := mergeParallelFunctionResponseEvents([]*session.Event{ev1, ev2})
		if err != nil {
			t.Fatalf("mergeParallelFunctionResponseEvents failed: %v", err)
		}
		if merged.LiveSessionID != "live-sess-merge" {
			t.Errorf("merged.LiveSessionID = %q, want %q", merged.LiveSessionID, "live-sess-merge")
		}
	})

	t.Run("legacy execute_tool merged span records liveSessionId", func(t *testing.T) {
		t.Cleanup(telemetry.ApplyEnv)
		t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "otel_semconv_1_36")
		telemetry.ApplyEnv()

		spanExporter := tracetest.NewInMemoryExporter()
		telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spanExporter)))

		const callC2C3 = `{"toolCall":{"functionCalls":[{"id":"c2","name":"tool_a","args":{}},{"id":"c3","name":"tool_b","args":{}}]}}`
		client := startLiveServerWithSetupComplete(t, func(int) string {
			return `{"setupComplete":{"sessionId":"live-sess-span"}}`
		}, func(_ int, conn *websocket.Conn) {
			if !writeFrames(t, conn, callC2C3) {
				return
			}
			if !awaitFunctionResponse(conn) {
				return
			}
			if writeFrames(t, conn, serverContentThanks) {
				blockUntilClientCloses(conn)
			}
		})

		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: liveOnlyProcessors,
			Tools:             []tool.Tool{okTool("tool_a"), okTool("tool_b")},
		}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()
		next, stop := iter.Pull2(seq)
		defer stop()

		_ = pullLiveUntil(t, next, isThanksEvent)
		cancelAndDrainLive(cancel, next)

		var toolResponseJSON string
		for _, sp := range spanExporter.GetSpans() {
			if sp.Name != "execute_tool (merged)" {
				continue
			}
			for _, attr := range sp.Attributes {
				if string(attr.Key) == "gcp.vertex.agent.tool_response" {
					toolResponseJSON = attr.Value.AsString()
				}
			}
		}
		if toolResponseJSON == "" {
			t.Fatalf("execute_tool (merged) span missing gcp.vertex.agent.tool_response; spans = %+v", spanExporter.GetSpans())
		}
		var wire map[string]any
		if err := json.Unmarshal([]byte(toolResponseJSON), &wire); err != nil {
			t.Fatalf("json.Unmarshal(tool_response) failed: %v", err)
		}
		if got := wire["liveSessionId"]; got != "live-sess-span" {
			t.Errorf("span tool_response liveSessionId = %v, want %q (raw: %s)", got, "live-sess-span", toolResponseJSON)
		}
	})
}
