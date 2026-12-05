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
	"context"
	"errors"
	"io"
	"iter"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/log/global"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"
	"golang.org/x/oauth2"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/anthropicmodel"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

type mockModelForTest struct {
	name            string
	generateContent func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error]
}

func (m *mockModelForTest) Name() string {
	return m.name
}

func (*mockModelForTest) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *mockModelForTest) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	if m.generateContent != nil {
		return m.generateContent(ctx, req, stream)
	}
	return func(yield func(*model.LLMResponse, error) bool) {}
}

func (m *mockModelForTest) Backend() genai.Backend {
	return genai.BackendGeminiAPI
}

var (
	testExporter *tracetest.InMemoryExporter
	initTracer   sync.Once

	testLogExporter *inMemoryLogExporter
	initLogger      sync.Once
)

func TestGenerateContentTracing(t *testing.T) {
	setupTestTracer(t)

	modelMock := &mockModelForTest{
		name: "test-model",
		generateContent: func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
			return func(yield func(*model.LLMResponse, error) bool) {
				// A chunk from a model with no aggregator: Partial unset, no
				// finish reason yet.
				if !yield(&model.LLMResponse{
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:     1,
						CandidatesTokenCount: 2,
					},
				}, nil) {
					return
				}
				// Verify span NOT ended.
				gotSpans := testExporter.GetSpans()
				if len(gotSpans) != 0 {
					t.Errorf("expected 0 spans after a chunk with no finish reason, got %d", len(gotSpans))
				}

				// The chunk that reports why generation stopped.
				if !yield(&model.LLMResponse{
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:     10,
						CandidatesTokenCount: 20,
					},
					FinishReason: genai.FinishReasonStop,
				}, nil) {
					return
				}
				// Verify span ENDED.
				gotSpans = testExporter.GetSpans()
				if len(gotSpans) != 1 {
					t.Errorf("expected 1 span after final response, got %d", len(gotSpans))
				}

				// Yield final response - should not panic.
				if !yield(&model.LLMResponse{
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:     100,
						CandidatesTokenCount: 200,
					},
					Partial: false,
				}, nil) {
					return
				}
				// Verify there is no new span.
				gotSpans = testExporter.GetSpans()
				if len(gotSpans) != 1 {
					t.Errorf("expected 1 span after final response, got %d", len(gotSpans))
				}
			}
		},
	}

	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})

	for _, err := range generateContent(ctx, modelMock, &model.LLMRequest{}, true) {
		if err != nil {
			t.Fatalf("generateContent() error = %v", err)
		}
	}

	// Verify that there is only single span.
	gotSpans := testExporter.GetSpans()
	if len(gotSpans) != 1 {
		t.Fatalf("expected 1 span, got %d", len(gotSpans))
	}
	gotSpan := gotSpans[0]

	if gotSpan.Name != "generate_content test-model" {
		t.Errorf("expected span name %q, got %q", "generate_content test-model", gotSpan.Name)
	}

	// Verify span attributes.
	attrs := make(map[attribute.Key]string)
	for _, kv := range gotSpan.Attributes {
		attrs[kv.Key] = kv.Value.Emit()
	}

	if val := attrs[semconv.GenAIUsageInputTokensKey]; val != "10" {
		t.Errorf("expected input tokens 10, got %s", val)
	}
	if val := attrs[semconv.GenAIUsageOutputTokensKey]; val != "20" {
		t.Errorf("expected output tokens 20, got %s", val)
	}
	if val := attrs["gcp.vertexai.invocation_id"]; val != "" {
		t.Errorf("expected invocation id, got %s", val)
	}
}

func TestGenerateContentTracingNoFinalResponse(t *testing.T) {
	setupTestTracer(t)

	modelMock := &mockModelForTest{
		name: "test-model",
		generateContent: func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
			return func(yield func(*model.LLMResponse, error) bool) {
				// Yield partial response.
				if !yield(&model.LLMResponse{
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:     10,
						CandidatesTokenCount: 20,
					},
					Partial: true,
				}, nil) {
					return
				}
				// Verify span NOT ended.
				gotSpans := testExporter.GetSpans()
				if len(gotSpans) != 0 {
					t.Errorf("expected 0 spans after partial response, got %d", len(gotSpans))
				}

				// A trailing empty response must not replace the partial response used
				// when the deferred span records token usage.
				yield(nil, nil)
			}
		},
	}

	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})

	for _, err := range generateContent(ctx, modelMock, &model.LLMRequest{}, true) {
		if err != nil {
			t.Fatalf("generateContent() error = %v", err)
		}
	}

	// Verify that there is only single span.
	gotSpans := testExporter.GetSpans()
	if len(gotSpans) != 1 {
		t.Fatalf("expected 1 span, got %d", len(gotSpans))
	}
	gotSpan := gotSpans[0]

	if gotSpan.Name != "generate_content test-model" {
		t.Errorf("expected span name %q, got %q", "generate_content test-model", gotSpan.Name)
	}

	// Verify span attributes.
	attrs := make(map[attribute.Key]string)
	for _, kv := range gotSpan.Attributes {
		attrs[kv.Key] = kv.Value.Emit()
	}

	if val := attrs[semconv.GenAIUsageInputTokensKey]; val != "10" {
		t.Errorf("expected input tokens 10, got %s", val)
	}
	if val := attrs[semconv.GenAIUsageOutputTokensKey]; val != "20" {
		t.Errorf("expected output tokens 20, got %s", val)
	}
}

func TestGenerateContentTracingError(t *testing.T) {
	setupTestTracer(t)

	modelMock := &mockModelForTest{
		name: "test-model",
		generateContent: func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
			return func(yield func(*model.LLMResponse, error) bool) {
				// Yield partial response.
				if !yield(&model.LLMResponse{
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:     1,
						CandidatesTokenCount: 2,
					},
					Partial: true,
				}, nil) {
					return
				}

				// Yield error.
				yield(nil, errors.New("test error"))

				// Verify span ended.
				gotSpans := testExporter.GetSpans()
				if len(gotSpans) != 1 {
					t.Errorf("expected 1 span after error, got %d", len(gotSpans))
				}
			}
		},
	}

	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})

	for range generateContent(ctx, modelMock, &model.LLMRequest{}, true) { //nolint:errcheck // the model yields an error by design; the span above records it
	}

	// Verify that there is only single span.
	gotSpans := testExporter.GetSpans()
	if len(gotSpans) != 1 {
		t.Fatalf("expected 1 span, got %d", len(gotSpans))
	}
	gotSpan := gotSpans[0]

	if gotSpan.Name != "generate_content test-model" {
		t.Errorf("expected span name %q, got %q", "generate_content test-model", gotSpan.Name)
	}

	if gotSpan.Status.Code != codes.Error {
		t.Errorf("expected span status %q, got %q", codes.Error, gotSpan.Status.Code)
	}

	if gotSpan.Status.Description != "test error" {
		t.Errorf("expected span status description %q, got %q", "test error", gotSpan.Status.Description)
	}
}

func setupTestTracer(t *testing.T) {
	t.Helper()
	initTracer.Do(func() {
		// internal/telemetry initializes the global tracer provider once at startup.
		// Subsequent calls to otel.SetTracerProvider don't update existing tracer providers, so we can override only once.
		testExporter = tracetest.NewInMemoryExporter()
		tp := sdktrace.NewTracerProvider(
			sdktrace.WithSyncer(testExporter),
		)
		otel.SetTracerProvider(tp)
	})
	// Reset the exporter before each test to avoid flakiness.
	testExporter.Reset()
	t.Cleanup(func() {
		testExporter.Reset()
	})
}

type inMemoryLogExporter struct {
	records []sdklog.Record
}

func (e *inMemoryLogExporter) Export(ctx context.Context, records []sdklog.Record) error {
	e.records = append(e.records, records...)
	return nil
}
func (e *inMemoryLogExporter) Shutdown(ctx context.Context) error   { return nil }
func (e *inMemoryLogExporter) ForceFlush(ctx context.Context) error { return nil }

func TestLoggingSpanIDPropagation(t *testing.T) {
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "otel_semconv_1_44")
	telemetry.ApplyEnv()
	setupTestTracer(t)
	logExporter := setupLoggerProvider(t)

	var wantSpanID trace.SpanID
	modelMock := &mockModelForTest{
		name: "test-model",
		generateContent: func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
			// Capture the span ID.
			wantSpanID = trace.SpanFromContext(ctx).SpanContext().SpanID()
			if !wantSpanID.IsValid() {
				t.Fatalf("expected span ID to be valid, got %q", wantSpanID)
			}
			return func(yield func(*model.LLMResponse, error) bool) {
				yield(&model.LLMResponse{
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:     1,
						CandidatesTokenCount: 2,
					},
					Content: &genai.Content{
						Role:  "model",
						Parts: []*genai.Part{{Text: "Response"}},
					},
				}, nil)
			}
		},
	}

	req := &model.LLMRequest{
		Config: &genai.GenerateContentConfig{
			SystemInstruction: &genai.Content{
				Role: "system",
				Parts: []*genai.Part{
					{Text: "You are a helpful assistant."},
				},
			},
		},
		Contents: []*genai.Content{
			{
				Role: "user",
				Parts: []*genai.Part{
					{Text: "Hello"},
				},
			},
		},
	}

	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	for _, err := range generateContent(ctx, modelMock, req, true) {
		if err != nil {
			t.Fatalf("generateContent() error = %v", err)
		}
	}

	wantEvents := []string{"gen_ai.client.inference.operation.details"}
	if len(logExporter.records) != len(wantEvents) {
		t.Fatalf("expected %d log records, got %d", len(wantEvents), len(logExporter.records))
	}

	for i, record := range logExporter.records {
		if got := record.SpanID(); got != wantSpanID {
			t.Errorf("record[%d]: expected span ID %q, got %q", i, wantSpanID, got)
		}
		if got := record.EventName(); got != wantEvents[i] {
			t.Errorf("record[%d]: expected event name %q, got %q", i, wantEvents[i], got)
		}
	}
}

func setupLoggerProvider(t *testing.T) *inMemoryLogExporter {
	t.Helper()
	initLogger.Do(func() {
		// internal/telemetry resolves its logger from the global provider at package init.
		// The global delegate only forwards to the first provider set, so we can override only once.
		testLogExporter = &inMemoryLogExporter{}
		global.SetLoggerProvider(sdklog.NewLoggerProvider(
			sdklog.WithProcessor(sdklog.NewSimpleProcessor(testLogExporter)),
		))
	})
	// Reset the exporter before each test so records from earlier runs don't leak in.
	testLogExporter.records = nil
	t.Cleanup(func() {
		testLogExporter.records = nil
	})
	return testLogExporter
}

// The Gemini model appends to the request while handling it. The span and the
// event both describe the request as the model left it.
func TestInferenceEventDescribesTheRequestTheSpanDoes(t *testing.T) {
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "otel_semconv_1_44")
	t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT")
	telemetry.ApplyEnv()
	spanExporter := tracetest.NewInMemoryExporter()
	telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spanExporter)))
	logExporter := &inMemoryLogExporter{}
	telemetry.OverrideLoggerForTesting(t, sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(logExporter))))

	modelMock := &mockModelForTest{
		name: "test-model",
		generateContent: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
			req.Contents = append(req.Contents, genai.NewContentFromText("appended by the model", genai.RoleUser))
			return func(yield func(*model.LLMResponse, error) bool) {
				yield(&model.LLMResponse{Content: genai.NewContentFromText("Response", genai.RoleModel)}, nil)
			}
		},
	}
	req := &model.LLMRequest{Contents: []*genai.Content{genai.NewContentFromText("Hello", genai.RoleUser)}}
	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	for _, err := range generateContent(ctx, modelMock, req, false) {
		if err != nil {
			t.Fatalf("generateContent() error = %v", err)
		}
	}

	var spanMessages int
	for _, kv := range spanExporter.GetSpans()[0].Attributes {
		if kv.Key == "gen_ai.input.messages" {
			spanMessages = len(kv.Value.AsSlice())
		}
	}
	if spanMessages != 2 {
		t.Errorf("span gen_ai.input.messages holds %d messages, want 2", spanMessages)
	}
	if len(logExporter.records) != 1 {
		t.Fatalf("expected 1 log record, got %d", len(logExporter.records))
	}
	var eventMessages int
	logExporter.records[0].WalkAttributes(func(kv attribute.KeyValue) bool {
		if kv.Key == "gen_ai.input.messages" {
			eventMessages = len(kv.Value.AsSlice())
		}
		return true
	})
	if eventMessages != 2 {
		t.Errorf("event gen_ai.input.messages holds %d messages, want 2", eventMessages)
	}
}

type staticToken struct{}

func (staticToken) Token() (*oauth2.Token, error) { return &oauth2.Token{AccessToken: "t"}, nil }

// The provider follows the platform serving Claude, not its name.
func TestGenerateContentProviderFollowsAnthropicBackend(t *testing.T) {
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "otel_semconv_1_44")
	telemetry.ApplyEnv()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"msg","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)
	}))
	t.Cleanup(server.Close)
	for _, tc := range []struct {
		cfg  anthropicmodel.ClientConfig
		want string
	}{
		{anthropicmodel.ClientConfig{Backend: anthropicmodel.BackendAnthropic, APIKey: "k", BaseURL: server.URL}, "anthropic"},
		{anthropicmodel.ClientConfig{Backend: anthropicmodel.BackendVertex, Project: "p", Location: "us-east5", BaseURL: server.URL, TokenSource: staticToken{}}, "gcp.vertex_ai"},
	} {
		t.Run(string(tc.cfg.Backend), func(t *testing.T) {
			spans := tracetest.NewInMemoryExporter()
			telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spans)))
			m, err := anthropicmodel.NewModel(t.Context(), "claude-sonnet-4-5", tc.cfg)
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
			for _, err := range generateContent(ctx, m, &model.LLMRequest{Contents: []*genai.Content{genai.NewContentFromText("hello", genai.RoleUser)}}, false) {
				if err != nil {
					t.Fatalf("generateContent() error = %v", err)
				}
			}
			var got string
			for _, sp := range spans.GetSpans() {
				if sp.Name != "generate_content claude-sonnet-4-5" {
					continue
				}
				for _, kv := range sp.Attributes {
					if kv.Key == "gen_ai.provider.name" {
						got = kv.Value.AsString()
					}
				}
			}
			if got != tc.want {
				t.Errorf("gen_ai.provider.name = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestHandleFunctionCallsToolConfirmationSpan(t *testing.T) {
	// Restore the environment before reloading telemetry (cleanups run LIFO).
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "otel_semconv_1_44")
	telemetry.ApplyEnv()

	cfg := functiontool.Config{
		Name:                "delete_file",
		Description:         "Deletes a file.",
		RequireConfirmation: true,
	}
	deleteFile, err := functiontool.New(cfg, func(agent.Context, map[string]any) (map[string]any, error) {
		return map[string]any{"deleted": true}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}

	streamDeleteFile, err := functiontool.NewStreaming(cfg, func(agent.Context, map[string]any) iter.Seq2[string, error] {
		return func(yield func(string, error) bool) {
			yield("deleted", nil)
		}
	})
	if err != nil {
		t.Fatalf("functiontool.NewStreaming() error = %v", err)
	}

	for _, tt := range []struct {
		name string
		tool tool.Tool
	}{
		{name: "function tool", tool: deleteFile},
		{name: "aggregated streaming tool", tool: streamDeleteFile},
	} {
		t.Run(tt.name, func(t *testing.T) {
			for _, tc := range []struct {
				name          string
				confirmation  *toolconfirmation.ToolConfirmation
				wantStatus    codes.Code
				wantErrorType string
				wantEvents    int
			}{
				{
					name:       "paused for confirmation is not a failure",
					wantStatus: codes.Unset,
					wantEvents: 0,
				},
				{
					name:         "approved call runs",
					confirmation: &toolconfirmation.ToolConfirmation{Confirmed: true},
					wantStatus:   codes.Unset,
				},
				{
					name:          "rejected call is a named failure",
					confirmation:  &toolconfirmation.ToolConfirmation{Confirmed: false},
					wantStatus:    codes.Error,
					wantErrorType: "tool_confirmation_rejected",
					wantEvents:    1,
				},
			} {
				t.Run(tc.name, func(t *testing.T) {
					setupTestTracer(t)
					fnCall := &genai.FunctionCall{ID: "call_1", Name: "delete_file", Args: map[string]any{"path": "/tmp/x"}}
					resp := &model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{{FunctionCall: fnCall}}}}
					invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
						InvocationID: "inv_1",
						Agent:        &mockAgent{name: "agent_1"},
					})
					var confirmations map[string]*toolconfirmation.ToolConfirmation
					if tc.confirmation != nil {
						confirmations = map[string]*toolconfirmation.ToolConfirmation{fnCall.ID: tc.confirmation}
					}

					if _, err := (&Flow{}).handleFunctionCalls(invCtx, map[string]tool.Tool{"delete_file": tt.tool}, resp, confirmations, nil); err != nil {
						t.Fatalf("handleFunctionCalls() error = %v", err)
					}

					var got *tracetest.SpanStub
					spans := testExporter.GetSpans()
					for i, sp := range spans {
						if sp.Name == "execute_tool delete_file" {
							got = &spans[i]
							break
						}
					}
					if got == nil {
						t.Fatal("execute_tool delete_file span not found")
					}
					if got.Status.Code != tc.wantStatus {
						t.Errorf("span status = %v, want %v", got.Status.Code, tc.wantStatus)
					}
					var errorType string
					for _, kv := range got.Attributes {
						if kv.Key == semconv.ErrorTypeKey {
							errorType = kv.Value.AsString()
						}
					}
					if errorType != tc.wantErrorType {
						t.Errorf("error.type = %q, want %q", errorType, tc.wantErrorType)
					}
					if len(got.Events) != tc.wantEvents {
						t.Errorf("span events = %d, want %d", len(got.Events), tc.wantEvents)
					}
				})
			}
		})
	}
}
