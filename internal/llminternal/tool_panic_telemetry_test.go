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
	"fmt"
	"iter"
	"strings"
	"testing"
	"time"

	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// A tool's panic is recovered in one of four places, depending on how the tool
// was built and whether it streams. Only one of them used to record the panic
// on the tool's span, so for the other three the panic value and the stack were
// discarded: the function response the model gets is a generic message by
// design, the span's error is rebuilt from that message, and a deployment that
// registers no tool callbacks and no plugin had nowhere left to read them.
func TestToolPanicIsRecordedOnTheToolSpan(t *testing.T) {
	const panicValue = "panic-payload-73a1"

	// Each tool panics with the same value, from a different recovery point.
	streamingTool, err := functiontool.NewStreaming(
		functiontool.Config{Name: "streaming_function_tool", Description: "streams"},
		func(agent.Context, struct{}) iter.Seq2[string, error] {
			return func(func(string, error) bool) { panic(panicValue) }
		})
	if err != nil {
		t.Fatalf("functiontool.NewStreaming() error = %v", err)
	}
	functionTool, err := functiontool.New(
		functiontool.Config{Name: "function_tool", Description: "returns"},
		func(agent.Context, struct{}) (map[string]any, error) { panic(panicValue) })
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}

	for _, tc := range []struct {
		name string
		// recoveredIn names the place that recovers this tool's panic, so that
		// a failure says which one stopped recording.
		recoveredIn string
		tool        tool.Tool
	}{
		{
			name:        "function tool",
			recoveredIn: "functiontool's Run",
			tool:        functionTool,
		},
		{
			name:        "streaming function tool",
			recoveredIn: "functiontool's RunStream",
			tool:        streamingTool,
		},
		{
			name:        "streaming tool not built with functiontool",
			recoveredIn: "recoverStreamPanic",
			tool:        customStreamTool{stream: func(func(string, error) bool) { panic(panicValue) }},
		},
		{
			name:        "tool not built with functiontool",
			recoveredIn: "recoverToolPanic",
			tool: &mockFunctionTool{
				name:    "custom_tool",
				runFunc: func(agent.Context, map[string]any) (map[string]any, error) { panic(panicValue) },
			},
		},
	} {
		for _, capture := range []bool{true, false} {
			name := tc.name
			if !capture {
				name += ", without content capture"
			}
			// t.Setenv below already makes these cases non-parallel.
			t.Run(name, func(t *testing.T) {
				spans := tracetest.NewInMemoryExporter()
				telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spans)))
				t.Cleanup(telemetry.ApplyEnv)
				mode := ""
				if capture {
					mode = "SPAN_ONLY"
				}
				t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", mode)
				telemetry.ApplyEnv()

				toolName := tc.tool.Name()
				resp := &model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
					FunctionCall: &genai.FunctionCall{ID: "call_1", Name: toolName, Args: map[string]any{}},
				}}}}
				invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
					InvocationID: "inv_1",
					Agent:        &mockAgent{name: "agent_1"},
				})

				ev, err := (&Flow{}).handleFunctionCalls(invCtx, map[string]tool.Tool{toolName: tc.tool}, resp, nil, nil)
				if err != nil {
					t.Fatalf("handleFunctionCalls() error = %v", err)
				}

				// The model still reads the generic message. Recording the
				// panic must not put it back in the function response.
				got := ev.LLMResponse.Content.Parts[0].FunctionResponse.Response["error"]
				if want := fmt.Sprintf("Invoking `%s()` failed with an internal error.", toolName); got != want {
					t.Errorf("FunctionResponse error = %v, want %q", got, want)
				}

				// A panic error's message is the panic value followed by the
				// goroutine stack, under a prefix naming the tool. It belongs
				// on this call's own span: a record on an enclosing or
				// unrelated span reports the failure against the wrong tool.
				wantPrefix := fmt.Sprintf("panic in tool %q: %s", toolName, panicValue)
				wantSpan := "execute_tool " + toolName
				var recorded []string
				for _, span := range spans.GetSpans() {
					for _, event := range span.Events {
						for _, attr := range event.Attributes {
							if attr.Key != "exception.message" {
								continue
							}
							text := attr.Value.AsString()
							if !strings.Contains(text, panicValue) {
								continue
							}
							recorded = append(recorded, text)
							if span.Name != wantSpan {
								t.Errorf("%s recorded the panic on span %q, want %q", tc.recoveredIn, span.Name, wantSpan)
							}
							if !strings.HasPrefix(text, wantPrefix) || !strings.Contains(text, "\nstack: ") || !strings.Contains(text, "runtime/debug.Stack") {
								t.Errorf("%s recorded an error that is not the panic, with its value and stack: %q", tc.recoveredIn, text)
							}
						}
					}
				}
				// Exactly one: two recovery points recording the same panic
				// would report one failure as two.
				want := 1
				if !capture {
					// The message carries the panic value and the stack, so it
					// is only written when content capture on spans is on.
					want = 0
				}
				if len(recorded) != want {
					t.Errorf("%s put the panic on the tool's span %d times, want %d", tc.recoveredIn, len(recorded), want)
				}
			})
		}
	}
}

// A live streaming tool runs in a goroutine that outlives the call, so by the
// time it panics the tool's span has ended and a span that has ended records
// nothing. The panic goes on a span of its own instead, so that live mode is
// not the one place a recovered tool panic reaches no span at all.
func TestLiveStreamingToolPanicIsRecordedOnItsOwnSpan(t *testing.T) {
	const panicValue = "panic-payload-5c2e"

	for _, capture := range []bool{true, false} {
		name := "content capture"
		if !capture {
			name = "without content capture"
		}
		t.Run(name, func(t *testing.T) {
			spans := tracetest.NewInMemoryExporter()
			telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spans)))
			t.Cleanup(telemetry.ApplyEnv)
			mode := ""
			if capture {
				mode = "SPAN_ONLY"
			}
			t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", mode)
			telemetry.ApplyEnv()

			toolsDict := map[string]tool.Tool{"custom_stream": customStreamTool{
				stream: func(func(string, error) bool) { panic(panicValue) },
			}}
			resp := &model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
				FunctionCall: &genai.FunctionCall{ID: "call_1", Name: "custom_stream", Args: map[string]any{}},
			}}}}
			invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
				InvocationID: "inv_1",
				Agent:        &mockAgent{name: "agent_1"},
			})

			liveSess := newLiveSessionImpl()
			liveSess.activeTools = make(map[string][]activeTask)
			if _, err := (&Flow{}).handleFunctionCalls(invCtx, toolsDict, resp, nil, liveSess); err != nil {
				t.Fatalf("handleFunctionCalls() error = %v", err)
			}
			// The stream runs in its own goroutine. It is done once it has
			// deregistered itself, which it does as it unwinds.
			deadline := time.Now().Add(5 * time.Second)
			for {
				liveSess.mu.Lock()
				running := len(liveSess.activeTools["custom_stream"])
				liveSess.mu.Unlock()
				if running == 0 {
					break
				}
				if time.Now().After(deadline) {
					t.Fatal("the streaming tool is still registered after it panicked")
				}
				time.Sleep(time.Millisecond)
			}

			wantPrefix := fmt.Sprintf("panic in tool %q: %s", "custom_stream", panicValue)
			var recorded []string
			for _, span := range spans.GetSpans() {
				for _, event := range span.Events {
					for _, attr := range event.Attributes {
						if attr.Key != "exception.message" || !strings.Contains(attr.Value.AsString(), panicValue) {
							continue
						}
						text := attr.Value.AsString()
						recorded = append(recorded, text)
						if span.Name != "node_panic" {
							t.Errorf("the panic was recorded on span %q, want %q", span.Name, "node_panic")
						}
						if !strings.HasPrefix(text, wantPrefix) || !strings.Contains(text, "\nstack: ") {
							t.Errorf("the recorded error is not the panic, with its value and stack: %q", text)
						}
					}
				}
			}
			want := 1
			if !capture {
				want = 0
			}
			if len(recorded) != want {
				t.Errorf("the live stream's panic went on a span %d times, want %d", len(recorded), want)
			}
		})
	}
}
