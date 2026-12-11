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
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"
	"google.golang.org/genai"

	"google.golang.org/adk/model"
	"google.golang.org/adk/session"
)

func TestWrapYield(t *testing.T) {
	t.Parallel()

	var finalized bool
	finalizeFn := func(span trace.Span, val string, err error) {
		if val != "test" {
			t.Errorf("unexpected value in finalizeFn: got %q, want %q", val, "test")
		}
		if !errors.Is(err, errTest) {
			t.Errorf("unexpected error in finalizeFn: got %v, want %v", err, errTest)
		}
		finalized = true
	}

	yieldFn := func(val string, err error) bool {
		if val != "test" {
			t.Errorf("unexpected value in yieldFn: got %q, want %q", val, "test")
		}
		if !errors.Is(err, errTest) {
			t.Errorf("unexpected error in yieldFn: got %v, want %v", err, errTest)
		}
		return true
	}

	_, span := noop.NewTracerProvider().Tracer("test").Start(context.Background(), "test")
	wrappedYield, endSpan := WrapYield(span, yieldFn, finalizeFn)

	if !wrappedYield("test", errTest) {
		t.Error("wrappedYield should have returned true")
	}

	endSpan()

	if !finalized {
		t.Error("finalizeFn was not called")
	}
}

func TestWrapYield_MultipleCalls(t *testing.T) {
	t.Parallel()

	var finalized bool
	finalizeFn := func(span trace.Span, val string, err error) {
		if val != "last" {
			t.Errorf("unexpected value in finalizeFn: got %q, want %q", val, "last")
		}
		if !errors.Is(err, errTest) {
			t.Errorf("unexpected error in finalizeFn: got %v, want %v", err, errTest)
		}
		finalized = true
	}

	yieldFn := func(val string, err error) bool {
		return true
	}

	_, span := noop.NewTracerProvider().Tracer("test").Start(context.Background(), "test")
	wrappedYield, endSpan := WrapYield(span, yieldFn, finalizeFn)

	wrappedYield("first", nil)
	wrappedYield("", fmt.Errorf("some error"))
	wrappedYield("last", errTest)

	endSpan()

	if !finalized {
		t.Error("finalizeFn was not called")
	}
}

var errTest = errors.New("test error")

type mockAgent struct{}

func (a *mockAgent) Name() string {
	return "test-agent"
}

func (a *mockAgent) Description() string {
	return "test-agent-description"
}

func TestInvokeAgent(t *testing.T) {
	sessionID := "test-session"
	invocationID := "test-invocation-id"
	agent := &mockAgent{}
	tests := []struct {
		name         string
		resultParams TraceAgentResultParams
		wantName     string
		wantStatus   codes.Code
		wantAttrs    map[attribute.Key]string
	}{
		{
			name: "Success",
			resultParams: TraceAgentResultParams{
				ResponseEvent: session.NewEventWithContext(context.Background(), "test-invocation-id"),
			},
			wantName:   "invoke_agent test-agent",
			wantStatus: codes.Unset,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIOperationNameKey:    "invoke_agent",
				semconv.GenAIAgentNameKey:        "test-agent",
				semconv.GenAIAgentDescriptionKey: "test-agent-description",
				semconv.GenAIConversationIDKey:   "test-session",
				gcpVertexAgentInvocationID:       invocationID,
			},
		},
		{
			name: "Error",
			resultParams: TraceAgentResultParams{
				Error: errTest,
			},
			wantName:   "invoke_agent test-agent",
			wantStatus: codes.Error,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIOperationNameKey:    "invoke_agent",
				semconv.GenAIAgentNameKey:        "test-agent",
				semconv.GenAIAgentDescriptionKey: "test-agent-description",
				semconv.GenAIConversationIDKey:   "test-session",
				gcpVertexAgentInvocationID:       invocationID,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exporter := setupTestTracer(t)
			ctx := t.Context()

			_, span := StartInvokeAgentSpan(ctx, agent, sessionID, invocationID)
			TraceAgentResult(span, tc.resultParams)
			span.End()

			spans := exporter.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("expected 1 span, got %d", len(spans))
			}
			gotSpan := spans[0]

			if gotSpan.Name != tc.wantName {
				t.Errorf("expected span name %q, got %q", tc.wantName, gotSpan.Name)
			}
			if gotSpan.Status.Code != tc.wantStatus {
				t.Errorf("expected status %v, got %v", tc.wantStatus, gotSpan.Status.Code)
			}
			if tc.resultParams.Error != nil {
				if gotSpan.Status.Description != tc.resultParams.Error.Error() {
					t.Errorf("expected status description %q, got %q", tc.resultParams.Error.Error(), gotSpan.Status.Description)
				}
			}

			if tc.wantAttrs != nil {
				gotAttrs := attributesToMap(gotSpan.Attributes)
				for k, v := range tc.wantAttrs {
					if gotAttrs[k] != v {
						t.Errorf("attribute %q: got %q, want %q", k, gotAttrs[k], v)
					}
				}
			}
		})
	}
}

func TestGenerateContent(t *testing.T) {
	invocationID := "test-invocation-id"
	tests := []struct {
		name         string
		startParams  StartGenerateContentSpanParams
		resultParams TraceGenerateContentResultParams
		wantName     string
		wantStatus   codes.Code
		wantAttrs    map[attribute.Key]string
	}{
		{
			name: "Success",
			startParams: StartGenerateContentSpanParams{
				ModelName:    "test-model",
				InvocationID: invocationID,
			},
			resultParams: TraceGenerateContentResultParams{
				Response: &model.LLMResponse{
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:        10,
						CandidatesTokenCount:    20,
						CachedContentTokenCount: 5,
						ThoughtsTokenCount:      15,
					},
					FinishReason: genai.FinishReasonStop,
				},
			},
			wantName:   "generate_content test-model",
			wantStatus: codes.Unset,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIOperationNameKey:         "generate_content",
				semconv.GenAIRequestModelKey:          "test-model",
				semconv.GenAIUsageInputTokensKey:      "10",
				semconv.GenAIUsageOutputTokensKey:     "35",
				genAIUsageCacheReadInputTokens:        "5",
				genAIUsageReasoningOutputTokens:       "15",
				semconv.GenAIResponseFinishReasonsKey: "[\"stop\"]",
				gcpVertexAgentInvocationID:            invocationID,
			},
		},
		{
			// Server-side tool use (e.g. Google Search grounding) feeds tokens back to
			// the model as input and reports them outside PromptTokenCount, so
			// input_tokens must be the sum of the two.
			name: "ToolUsePromptTokensCountAsInput",
			startParams: StartGenerateContentSpanParams{
				ModelName:    "test-model",
				InvocationID: invocationID,
			},
			resultParams: TraceGenerateContentResultParams{
				Response: &model.LLMResponse{
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:        10,
						ToolUsePromptTokenCount: 7,
						CandidatesTokenCount:    20,
						ThoughtsTokenCount:      15,
					},
					FinishReason: genai.FinishReasonStop,
				},
			},
			wantName:   "generate_content test-model",
			wantStatus: codes.Unset,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIUsageInputTokensKey:  "17",
				semconv.GenAIUsageOutputTokensKey: "35",
			},
		},
		{
			name: "Error",
			startParams: StartGenerateContentSpanParams{
				ModelName:    "test-model",
				InvocationID: invocationID,
			},
			resultParams: TraceGenerateContentResultParams{
				Error: errTest,
			},
			wantName:   "generate_content test-model",
			wantStatus: codes.Error,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIOperationNameKey:         "generate_content",
				semconv.GenAIRequestModelKey:          "test-model",
				semconv.GenAIResponseFinishReasonsKey: "[\"error\"]",
				gcpVertexAgentInvocationID:            invocationID,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exporter := setupTestTracer(t)
			ctx := t.Context()

			_, span := StartGenerateContentSpan(ctx, tc.startParams)
			TraceGenerateContentResult(span, tc.resultParams)
			span.End()

			spans := exporter.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("expected 1 span, got %d", len(spans))
			}
			gotSpan := spans[0]

			if gotSpan.Name != tc.wantName {
				t.Errorf("expected span name %q, got %q", tc.wantName, gotSpan.Name)
			}
			if gotSpan.Status.Code != tc.wantStatus {
				t.Errorf("expected status %v, got %v", tc.wantStatus, gotSpan.Status.Code)
			}
			if tc.resultParams.Error != nil {
				if gotSpan.Status.Description != tc.resultParams.Error.Error() {
					t.Errorf("expected status description %q, got %q", tc.resultParams.Error.Error(), gotSpan.Status.Description)
				}
			}

			if tc.wantAttrs != nil {
				gotAttrs := attributesToMap(gotSpan.Attributes)
				for k, v := range tc.wantAttrs {
					if gotAttrs[k] != v {
						t.Errorf("attribute %q: got %q, want %q", k, gotAttrs[k], v)
					}
				}
			}
		})
	}
}

func TestTraceGenerateContentResult_MapsFinishReason(t *testing.T) {
	tests := []struct {
		name        string
		response    *model.LLMResponse
		err         error
		want        string
		wantMissing bool
	}{
		{
			name:     "stop",
			response: &model.LLMResponse{FinishReason: genai.FinishReasonStop},
			want:     "stop",
		},
		{
			name: "tool call",
			response: &model.LLMResponse{
				Content:      &genai.Content{Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "lookup"}}}},
				FinishReason: genai.FinishReasonStop,
			},
			want: "tool_call",
		},
		{
			name:     "length",
			response: &model.LLMResponse{FinishReason: genai.FinishReasonMaxTokens},
			want:     "length",
		},
		{
			name:     "safety error code",
			response: &model.LLMResponse{FinishReason: genai.FinishReasonSafety, ErrorCode: "SAFETY"},
			want:     "error",
		},
		{
			name: "stream error",
			response: &model.LLMResponse{
				Content: &genai.Content{Parts: []*genai.Part{{Text: "partial"}}},
				Partial: true,
			},
			err:  errTest,
			want: "error",
		},
		{
			name: "stream error without response",
			err:  errTest,
			want: "error",
		},
		{
			name:        "without response or error",
			wantMissing: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exporter := setupTestTracer(t)
			_, span := StartGenerateContentSpan(t.Context(), StartGenerateContentSpanParams{ModelName: "test-model"})
			TraceGenerateContentResult(span, TraceGenerateContentResultParams{Response: tc.response, Error: tc.err})
			span.End()

			spans := exporter.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("expected 1 span, got %d", len(spans))
			}
			attrs := attributesToMap(spans[0].Attributes)
			if tc.wantMissing {
				if _, ok := attrs[semconv.GenAIResponseFinishReasonsKey]; ok {
					t.Errorf("finish reason is present, want it to be absent")
				}
				return
			}
			want := "[\"" + tc.want + "\"]"
			if got := attrs[semconv.GenAIResponseFinishReasonsKey]; got != want {
				t.Errorf("finish reason = %q, want %q", got, want)
			}
		})
	}
}

func TestTraceGenerateContentResult_NilResponseNilErrorLeavesSpanSuccessful(t *testing.T) {
	exporter := setupTestTracer(t)
	_, span := StartGenerateContentSpan(t.Context(), StartGenerateContentSpanParams{ModelName: "test-model"})

	TraceGenerateContentResult(span, TraceGenerateContentResultParams{})
	span.End()

	spans := exporter.GetSpans()
	if len(spans) != 1 {
		t.Fatalf("expected 1 span, got %d", len(spans))
	}
	if got := spans[0].Status.Code; got != codes.Unset {
		t.Fatalf("span status = %v, want %v", got, codes.Unset)
	}
	if attrs := attributesToMap(spans[0].Attributes); attrs != nil {
		if _, ok := attrs[semconv.GenAIResponseFinishReasonsKey]; ok {
			t.Fatalf("finish reason attribute is present, want it to be absent")
		}
	}
}

func TestExecuteTool(t *testing.T) {
	tests := []struct {
		name         string
		startParams  StartExecuteToolSpanParams
		resultParams TraceToolResultParams
		wantName     string
		wantStatus   codes.Code
		wantAttrs    map[attribute.Key]string
	}{
		{
			name: "Success",
			startParams: StartExecuteToolSpanParams{
				ToolName: "test-tool",
				Args:     map[string]any{"arg": "val"},
			},
			resultParams: TraceToolResultParams{
				Description:   "tool-description",
				ResponseEvent: &session.Event{ID: "test-event"},
			},
			wantName:   "execute_tool test-tool",
			wantStatus: codes.Unset,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIOperationNameKey:   "execute_tool",
				semconv.GenAIToolNameKey:        "test-tool",
				semconv.GenAIToolDescriptionKey: "tool-description",
			},
		},
		{
			name: "Error",
			startParams: StartExecuteToolSpanParams{
				ToolName: "test-tool",
			},
			resultParams: TraceToolResultParams{
				Description: "tool-description",
				Error:       errTest,
			},
			wantName:   "execute_tool test-tool",
			wantStatus: codes.Error,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exporter := setupTestTracer(t)
			ctx := t.Context()

			_, span := StartExecuteToolSpan(ctx, tc.startParams)
			TraceToolResult(span, tc.resultParams)
			span.End()

			spans := exporter.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("expected 1 span, got %d", len(spans))
			}
			gotSpan := spans[0]

			if gotSpan.Name != tc.wantName {
				t.Errorf("expected span name %q, got %q", tc.wantName, gotSpan.Name)
			}
			if gotSpan.Status.Code != tc.wantStatus {
				t.Errorf("expected status %v, got %v", tc.wantStatus, gotSpan.Status.Code)
			}
			if tc.resultParams.Error != nil {
				if gotSpan.Status.Description != tc.resultParams.Error.Error() {
					t.Errorf("expected status description %q, got %q", tc.resultParams.Error.Error(), gotSpan.Status.Description)
				}
			}

			if tc.wantAttrs != nil {
				gotAttrs := attributesToMap(gotSpan.Attributes)
				for k, v := range tc.wantAttrs {
					if gotAttrs[k] != v {
						t.Errorf("attribute %q: got %q, want %q", k, gotAttrs[k], v)
					}
				}
			}
		})
	}
}

func TestToolContentFollowsCaptureSetting(t *testing.T) {
	responseEvent := &session.Event{
		ID: "test-event",
		LLMResponse: model.LLMResponse{Content: &genai.Content{Parts: []*genai.Part{{
			FunctionResponse: &genai.FunctionResponse{ID: "call-1", Response: map[string]any{"token": "secret"}},
		}}}},
	}
	traceTool := func() {
		_, span := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
			ToolName: "test-tool",
			Args:     map[string]any{"token": "secret"},
		})
		TraceToolResult(span, TraceToolResultParams{ResponseEvent: responseEvent})
		span.End()
	}
	traceMerged := func() {
		_, span := StartTrace(t.Context(), "execute_tool (merged tools)")
		TraceMergedToolCallsResult(span, responseEvent, nil)
		span.End()
	}

	for _, capture := range []bool{false, true} {
		for name, run := range map[string]func(){"tool": traceTool, "merged": traceMerged} {
			t.Run(fmt.Sprintf("%s/capture=%t", name, capture), func(t *testing.T) {
				exporter := setupTestTracer(t)
				original := getGenAICaptureMessageContent()
				SetGenAICaptureMessageContent(capture)
				t.Cleanup(func() { SetGenAICaptureMessageContent(original) })

				run()

				spans := exporter.GetSpans()
				if len(spans) != 1 {
					t.Fatalf("got %d spans, want 1", len(spans))
				}
				attrs := attributesToMap(spans[0].Attributes)
				contentKeys := []attribute.Key{gcpVertexAgentToolResponseName}
				if name == "tool" {
					contentKeys = append(contentKeys, gcpVertexAgentToolCallArgsName)
				}
				for _, k := range contentKeys {
					v, ok := attrs[k]
					if !ok {
						t.Errorf("attribute %q missing", k)
					}
					if got := strings.Contains(v, "secret"); got != capture {
						t.Errorf("attribute %q = %q, carries content = %t, want %t", k, v, got, capture)
					}
					if !capture && v != emptyToolContent {
						t.Errorf("attribute %q = %q, want %q", k, v, emptyToolContent)
					}
				}
				want := map[attribute.Key]string{
					semconv.GenAIOperationNameKey: "execute_tool",
					gcpVertexAgentEventID:         "test-event",
				}
				if name == "tool" {
					want[semconv.GenAIToolCallIDKey] = "call-1"
				}
				for k, v := range want {
					if attrs[k] != v {
						t.Errorf("attribute %q = %q, want %q", k, attrs[k], v)
					}
				}
			})
		}
	}

	t.Run("no response with capture", func(t *testing.T) {
		exporter := setupTestTracer(t)
		original := getGenAICaptureMessageContent()
		SetGenAICaptureMessageContent(true)
		t.Cleanup(func() { SetGenAICaptureMessageContent(original) })

		_, span := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{ToolName: "test-tool"})
		TraceToolResult(span, TraceToolResultParams{ResponseEvent: &session.Event{
			LLMResponse: model.LLMResponse{Content: &genai.Content{Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: "call-1"}}}}},
		}})
		span.End()

		if got := attributesToMap(exporter.GetSpans()[0].Attributes)[gcpVertexAgentToolResponseName]; got != "<not specified>" {
			t.Errorf("attribute %q = %q, want %q", gcpVertexAgentToolResponseName, got, "<not specified>")
		}
	})
}

func setupTestTracer(t *testing.T) *tracetest.InMemoryExporter {
	t.Helper()
	exporter := tracetest.NewInMemoryExporter()
	tp := sdktrace.NewTracerProvider(
		sdktrace.WithSyncer(exporter),
	)

	originalTracer := tracer
	tracer = tp.Tracer("test")
	t.Cleanup(func() {
		tracer = originalTracer
	})
	return exporter
}

func attributesToMap(attrs []attribute.KeyValue) map[attribute.Key]string {
	m := make(map[attribute.Key]string, len(attrs))
	for _, attr := range attrs {
		m[attr.Key] = attr.Value.Emit()
	}
	return m
}
