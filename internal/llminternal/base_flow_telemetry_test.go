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
	"fmt"
	"io"
	"iter"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"
	"golang.org/x/oauth2"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	imemory "google.golang.org/adk/v2/internal/memory"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/anthropicmodel"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/loadartifactstool"
	"google.golang.org/adk/v2/tool/loadmemorytool"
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
	traceCtx, finishedSpans := setupTestTracer(t)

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
				gotSpans := finishedSpans()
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
				gotSpans = finishedSpans()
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
				gotSpans = finishedSpans()
				if len(gotSpans) != 1 {
					t.Errorf("expected 1 span after final response, got %d", len(gotSpans))
				}
			}
		},
	}

	ctx := icontext.NewInvocationContext(traceCtx, icontext.InvocationContextParams{})

	for _, err := range generateContent(ctx, modelMock, &model.LLMRequest{}, true) {
		if err != nil {
			t.Fatalf("generateContent() error = %v", err)
		}
	}

	// Verify that there is only single span.
	gotSpans := finishedSpans()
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
	traceCtx, finishedSpans := setupTestTracer(t)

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
				gotSpans := finishedSpans()
				if len(gotSpans) != 0 {
					t.Errorf("expected 0 spans after partial response, got %d", len(gotSpans))
				}

				// A trailing empty response must not replace the partial response used
				// when the deferred span records token usage.
				yield(nil, nil)
			}
		},
	}

	ctx := icontext.NewInvocationContext(traceCtx, icontext.InvocationContextParams{})

	for _, err := range generateContent(ctx, modelMock, &model.LLMRequest{}, true) {
		if err != nil {
			t.Fatalf("generateContent() error = %v", err)
		}
	}

	// Verify that there is only single span.
	gotSpans := finishedSpans()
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
	traceCtx, finishedSpans := setupTestTracer(t)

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
				gotSpans := finishedSpans()
				if len(gotSpans) != 1 {
					t.Errorf("expected 1 span after error, got %d", len(gotSpans))
				}
			}
		},
	}

	ctx := icontext.NewInvocationContext(traceCtx, icontext.InvocationContextParams{})

	for range generateContent(ctx, modelMock, &model.LLMRequest{}, true) { //nolint:errcheck // the model yields an error by design; the span above records it
	}

	// Verify that there is only single span.
	gotSpans := finishedSpans()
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

// setupTestTracer returns a context in a new trace and a function listing the
// finished spans of that trace. A tool started by a live test can outlive the
// test and end its span in the shared exporter later.
func setupTestTracer(t *testing.T) (context.Context, func() tracetest.SpanStubs) {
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

	ctx, root := otel.Tracer("test").Start(t.Context(), "test")
	t.Cleanup(func() { root.End() })
	return ctx, func() tracetest.SpanStubs {
		return slices.DeleteFunc(testExporter.GetSpans(), func(s tracetest.SpanStub) bool {
			return s.SpanContext.TraceID() != root.SpanContext().TraceID()
		})
	}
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
		otel.SetLoggerProvider(sdklog.NewLoggerProvider(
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

// A before-model callback can send a call to another model than the agent's.
// Span and metrics name the model that was asked.
func TestFlowTelemetryNamesTheRequestedModel(t *testing.T) {
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "otel_semconv_1_44")
	telemetry.ApplyEnv()

	for _, tc := range []struct {
		name      string
		requested string
		want      string
	}{
		{name: "callback names another model", requested: "larger-model", want: "larger-model"},
		{name: "callback clears the model", requested: "", want: "agent-model"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			spans := tracetest.NewInMemoryExporter()
			telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spans)))
			reader := sdkmetric.NewManualReader()
			telemetry.OverrideMeterForTesting(t, sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader)))

			ag, err := agent.New(agent.Config{Name: "agent"})
			if err != nil {
				t.Fatal(err)
			}
			flow := &Flow{
				Model: &mockModelForTest{
					name: "agent-model",
					generateContent: func(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
						return func(yield func(*model.LLMResponse, error) bool) {
							yield(&model.LLMResponse{Content: genai.NewContentFromText("hi", genai.RoleModel)}, nil)
						}
					},
				},
				BeforeModelCallbacks: []BeforeModelCallback{
					func(_ agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
						req.Model = tc.requested
						return nil, nil
					},
				},
			}
			ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: ag})
			for _, err := range flow.Run(ctx) {
				if err != nil {
					t.Fatalf("Run() error = %v", err)
				}
			}

			gotSpans := spans.GetSpans()
			if len(gotSpans) != 1 {
				t.Fatalf("got %d spans, want 1", len(gotSpans))
			}
			if want := "generate_content " + tc.want; gotSpans[0].Name != want {
				t.Errorf("span name = %q, want %q", gotSpans[0].Name, want)
			}
			attrs := attribute.NewSet(gotSpans[0].Attributes...)
			// The model reports no version, so the response model is the
			// requested one too.
			for _, key := range []attribute.Key{semconv.GenAIRequestModelKey, semconv.GenAIResponseModelKey} {
				if got, _ := attrs.Value(key); got.AsString() != tc.want {
					t.Errorf("span %s = %q, want %q", key, got.AsString(), tc.want)
				}
			}

			var rm metricdata.ResourceMetrics
			if err := reader.Collect(t.Context(), &rm); err != nil {
				t.Fatal(err)
			}
			var points int
			for _, sm := range rm.ScopeMetrics {
				for _, m := range sm.Metrics {
					if m.Name != "gen_ai.client.inference.duration" {
						continue
					}
					for _, p := range m.Data.(metricdata.Histogram[float64]).DataPoints {
						points++
						if got, _ := p.Attributes.Value(semconv.GenAIRequestModelKey); got.AsString() != tc.want {
							t.Errorf("metric %s = %q, want %q", semconv.GenAIRequestModelKey, got.AsString(), tc.want)
						}
					}
				}
			}
			if points != 1 {
				t.Errorf("got %d gen_ai.client.inference.duration points, want 1", points)
			}
		})
	}
}

type staticToken struct{}

func (staticToken) Token() (*oauth2.Token, error) { return &oauth2.Token{AccessToken: "t"}, nil }

// wrappingModel serves calls with the model it embeds, but only through the
// model.LLM methods, as a wrapper outside ADK does, and names it with Unwrap.
type wrappingModel struct{ model.LLM }

func (w wrappingModel) Unwrap() model.LLM { return w.LLM }

// The provider follows the platform serving Claude, not its name, also through
// a wrapper that names Claude with Unwrap.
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
		cfg     anthropicmodel.ClientConfig
		wrapped bool
		want    string
	}{
		{cfg: anthropicmodel.ClientConfig{Backend: anthropicmodel.BackendAnthropic, APIKey: "k", BaseURL: server.URL}, want: "anthropic"},
		{cfg: anthropicmodel.ClientConfig{Backend: anthropicmodel.BackendVertex, Project: "p", Location: "us-east5", BaseURL: server.URL, TokenSource: staticToken{}}, want: "gcp.vertex_ai"},
		{cfg: anthropicmodel.ClientConfig{Backend: anthropicmodel.BackendVertex, Project: "p", Location: "us-east5", BaseURL: server.URL, TokenSource: staticToken{}}, wrapped: true, want: "gcp.vertex_ai"},
	} {
		name := string(tc.cfg.Backend)
		if tc.wrapped {
			name += "_wrapped"
		}
		t.Run(name, func(t *testing.T) {
			spans := tracetest.NewInMemoryExporter()
			telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spans)))
			m, err := anthropicmodel.NewModel(t.Context(), "claude-sonnet-4-5", tc.cfg)
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			if tc.wrapped {
				m = wrappingModel{m}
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

// vertexModel is a Gemini model on Vertex AI, which reports its backend
// rather than its provider.
type vertexModel struct{ *mockModelForTest }

func (vertexModel) GetGoogleLLMVariant() genai.Backend { return genai.BackendVertexAI }

// A wrapped Gemini model's provider follows the backend the wrapped model
// reports.
func TestGenerateContentProviderOfAWrappedGeminiModel(t *testing.T) {
	spans := tracetest.NewInMemoryExporter()
	telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spans)))
	gemini := vertexModel{&mockModelForTest{
		name: "gemini-2.5-flash",
		generateContent: func(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
			return func(yield func(*model.LLMResponse, error) bool) {
				yield(&model.LLMResponse{Content: genai.NewContentFromText("hi", genai.RoleModel)}, nil)
			}
		},
	}}
	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	for _, err := range generateContent(ctx, wrappingModel{gemini}, &model.LLMRequest{}, false) {
		if err != nil {
			t.Fatalf("generateContent() error = %v", err)
		}
	}
	var got string
	for _, kv := range spans.GetSpans()[0].Attributes {
		if kv.Key == "gen_ai.provider.name" {
			got = kv.Value.AsString()
		}
	}
	if got != "gcp.vertex_ai" {
		t.Errorf("gen_ai.provider.name = %q, want gcp.vertex_ai", got)
	}
}

type testToolCustomErr struct{}

func (testToolCustomErr) Error() string { return "custom tool failure" }

type deferringTool struct{}

func (deferringTool) Name() string        { return "defer_tool" }
func (deferringTool) Description() string { return "defers" }
func (deferringTool) IsLongRunning() bool { return false }
func (deferringTool) DefersResponse() bool {
	return true
}

func (deferringTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{Name: "defer_tool"}
}
func (deferringTool) Run(agent.Context, any) (map[string]any, error) { return nil, nil }

var (
	_ toolinternal.FunctionTool     = deferringTool{}
	_ toolinternal.ResponseDeferrer = deferringTool{}
)

func TestHandleFunctionCalls_ExecuteToolSpanTelemetry(t *testing.T) {
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "otel_semconv_1_44")
	t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "false")
	telemetry.ApplyEnv()

	type emptyArgs struct{}
	mustFuncTool := func(t *testing.T, name string, fn func(agent.Context, emptyArgs) (string, error)) tool.Tool {
		t.Helper()
		tl, err := functiontool.New(functiontool.Config{Name: name, Description: name}, fn)
		if err != nil {
			t.Fatalf("functiontool.New(%s): %v", name, err)
		}
		return tl
	}

	mustStreamTool := func(t *testing.T, name string) tool.Tool {
		t.Helper()
		tl, err := functiontool.NewStreaming(functiontool.Config{Name: name, Description: name}, func(agent.Context, emptyArgs) iter.Seq2[string, error] {
			return func(yield func(string, error) bool) {
				yield("chunk", nil)
			}
		})
		if err != nil {
			t.Fatalf("functiontool.NewStreaming(%s): %v", name, err)
		}
		return tl
	}

	tests := []struct {
		name             string
		flow             *Flow
		live             bool
		tools            map[string]tool.Tool
		calls            []*genai.FunctionCall
		wantSpanCount    int
		wantToolType     string
		wantErrorType    string
		wantSpanCode     codes.Code
		wantStatusPrefix string
		forbidInSpanText string
	}{
		{
			name: "function tool custom error preserves Go error type",
			tools: map[string]tool.Tool{
				"fail": mustFuncTool(t, "fail", func(agent.Context, emptyArgs) (string, error) {
					return "", testToolCustomErr{}
				}),
			},
			calls:         []*genai.FunctionCall{{ID: "1", Name: "fail"}},
			wantSpanCount: 1,
			wantToolType:  "function",
			wantErrorType: "google.golang.org/adk/v2/internal/llminternal.testToolCustomErr",
			wantSpanCode:  codes.Error,
		},
		{
			name: "function tool APIError reports status code",
			tools: map[string]tool.Tool{
				"api": mustFuncTool(t, "api", func(agent.Context, emptyArgs) (string, error) {
					return "", genai.APIError{Code: 429}
				}),
			},
			calls:         []*genai.FunctionCall{{ID: "1", Name: "api"}},
			wantSpanCount: 1,
			wantToolType:  "function",
			wantErrorType: "429",
			wantSpanCode:  codes.Error,
		},
		{
			name: "canceled tool is not recorded as error",
			tools: map[string]tool.Tool{
				"cancel": mustFuncTool(t, "cancel", func(agent.Context, emptyArgs) (string, error) {
					return "", fmt.Errorf("stopped: %w", context.Canceled)
				}),
			},
			calls:         []*genai.FunctionCall{{ID: "1", Name: "cancel"}},
			wantSpanCount: 1,
			wantToolType:  "function",
			wantErrorType: "",
			wantSpanCode:  codes.Unset,
		},
		{
			name: "recovered panic records redacted error type without leaking value",
			tools: map[string]tool.Tool{
				"boom": mustFuncTool(t, "boom", func(agent.Context, emptyArgs) (string, error) {
					panic("SECRET_USER_DATA_CANARY")
				}),
			},
			calls:            []*genai.FunctionCall{{ID: "1", Name: "boom"}},
			wantSpanCount:    1,
			wantToolType:     "function",
			wantErrorType:    "*toolinternal.PanicError",
			wantSpanCode:     codes.Error,
			forbidInSpanText: "SECRET_USER_DATA_CANARY",
		},
		{
			name:             "missing tool records lookup error",
			tools:            map[string]tool.Tool{},
			calls:            []*genai.FunctionCall{{ID: "1", Name: "missing"}},
			wantSpanCount:    1,
			wantToolType:     "",
			wantErrorType:    "*errors.errorString",
			wantSpanCode:     codes.Error,
			wantStatusPrefix: "tool 'missing' not found.",
		},
		{
			name: "missing tool on-tool-error callback preserves custom error",
			flow: &Flow{
				OnToolErrorCallbacks: []OnToolErrorCallback{
					func(agent.Context, tool.Tool, map[string]any, error) (map[string]any, error) {
						return nil, testToolCustomErr{}
					},
				},
			},
			tools:         map[string]tool.Tool{},
			calls:         []*genai.FunctionCall{{ID: "1", Name: "missing"}},
			wantSpanCount: 1,
			wantToolType:  "",
			wantErrorType: "google.golang.org/adk/v2/internal/llminternal.testToolCustomErr",
			wantSpanCode:  codes.Error,
		},
		{
			name: "live streaming tool after-tool callback error preserves Go error type",
			flow: &Flow{
				AfterToolCallbacks: []AfterToolCallback{
					func(agent.Context, tool.Tool, map[string]any, map[string]any, error) (map[string]any, error) {
						return nil, testToolCustomErr{}
					},
				},
			},
			live: true,
			tools: map[string]tool.Tool{
				"stream": mustStreamTool(t, "stream"),
			},
			calls:         []*genai.FunctionCall{{ID: "1", Name: "stream"}},
			wantSpanCount: 1,
			wantToolType:  "function",
			wantErrorType: "google.golang.org/adk/v2/internal/llminternal.testToolCustomErr",
			wantSpanCode:  codes.Error,
		},
		{
			name: "confirmation required pause is not recorded as error",
			tools: map[string]tool.Tool{
				"confirm_tool": mustFuncTool(t, "confirm_tool", func(agent.Context, emptyArgs) (string, error) {
					return "", fmt.Errorf("tool confirm_tool %w", tool.ErrConfirmationRequired)
				}),
			},
			calls:         []*genai.FunctionCall{{ID: "1", Name: "confirm_tool"}},
			wantSpanCount: 1,
			wantToolType:  "function",
			wantErrorType: "",
			wantSpanCode:  codes.Unset,
		},
		{
			name: "confirmation rejected uses named error type",
			tools: map[string]tool.Tool{
				"confirm_tool": mustFuncTool(t, "confirm_tool", func(agent.Context, emptyArgs) (string, error) {
					return "", fmt.Errorf("error tool %q %w", "confirm_tool", tool.ErrConfirmationRejected)
				}),
			},
			calls:         []*genai.FunctionCall{{ID: "1", Name: "confirm_tool"}},
			wantSpanCount: 1,
			wantToolType:  "function",
			wantErrorType: "TOOL_CONFIRMATION_REJECTED",
			wantSpanCode:  codes.Error,
		},
		{
			name: "deferred response tool leaves span unset",
			tools: map[string]tool.Tool{
				"defer_tool": deferringTool{},
			},
			calls:         []*genai.FunctionCall{{ID: "1", Name: "defer_tool"}},
			wantSpanCount: 1,
			wantToolType:  "",
			wantErrorType: "",
			wantSpanCode:  codes.Unset,
		},
		{
			name: "datastore tools report datastore tool type",
			tools: map[string]tool.Tool{
				"load_memory":    loadmemorytool.New(),
				"load_artifacts": loadartifactstool.New(),
			},
			calls: []*genai.FunctionCall{
				{ID: "1", Name: "load_memory", Args: map[string]any{"query": "q"}},
				{ID: "2", Name: "load_artifacts", Args: map[string]any{"artifact_names": []any{}}},
			},
			wantSpanCount: 2,
			wantToolType:  "datastore",
			wantErrorType: "",
			wantSpanCode:  codes.Unset,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spanExp := tracetest.NewInMemoryExporter()
			telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spanExp)))
			reader := sdkmetric.NewManualReader()
			telemetry.OverrideMeterForTesting(t, sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader)))

			ag, err := agent.New(agent.Config{Name: "tool_agent"})
			if err != nil {
				t.Fatal(err)
			}
			invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
				InvocationID: "inv1",
				Agent:        ag,
				Memory:       &imemory.Memory{Service: memory.InMemoryService(), AppName: "app", UserID: "u1", SessionID: "s1"},
				Artifacts:    &artifactinternal.Artifacts{Service: artifact.InMemoryService(), AppName: "app", UserID: "u1", SessionID: "s1"},
			})
			parts := make([]*genai.Part, len(tc.calls))
			for i, fc := range tc.calls {
				parts[i] = &genai.Part{FunctionCall: fc}
			}
			resp := &model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: parts}}

			flow := tc.flow
			if flow == nil {
				flow = &Flow{}
			}
			if tc.live {
				_, err = flow.handleLiveFunctionCalls(invCtx, tc.tools, resp, newToolStreams(nil))
			} else {
				_, err = flow.handleFunctionCalls(invCtx, tc.tools, resp, nil)
			}
			if err != nil {
				t.Fatalf("handleFunctionCalls() error = %v", err)
			}

			var rm metricdata.ResourceMetrics
			if err := reader.Collect(t.Context(), &rm); err != nil {
				t.Fatal(err)
			}
			var gotPoints []metricdata.HistogramDataPoint[float64]
			for _, sm := range rm.ScopeMetrics {
				for _, m := range sm.Metrics {
					if m.Name == "gen_ai.execute_tool.duration" {
						gotPoints = append(gotPoints, m.Data.(metricdata.Histogram[float64]).DataPoints...)
					}
				}
			}
			var totalCount uint64
			for _, p := range gotPoints {
				totalCount += p.Count
				attrs := map[attribute.Key]string{}
				for _, kv := range p.Attributes.ToSlice() {
					attrs[kv.Key] = kv.Value.Emit()
				}
				if attrs[semconv.GenAIAgentNameKey] != "tool_agent" {
					t.Errorf("metric gen_ai.agent.name = %q, want tool_agent", attrs[semconv.GenAIAgentNameKey])
				}
				if attrs[semconv.GenAIToolTypeKey] != tc.wantToolType {
					t.Errorf("metric gen_ai.tool.type = %q, want %q", attrs[semconv.GenAIToolTypeKey], tc.wantToolType)
				}
				if attrs[semconv.ErrorTypeKey] != tc.wantErrorType {
					t.Errorf("metric error.type = %q, want %q", attrs[semconv.ErrorTypeKey], tc.wantErrorType)
				}
			}
			if int(totalCount) != tc.wantSpanCount {
				t.Errorf("total gen_ai.execute_tool.duration recordings = %d, want %d (merged span must not record)", totalCount, tc.wantSpanCount)
			}

			var toolSpans int
			for _, sp := range spanExp.GetSpans() {
				if sp.Name == "execute_tool (merged)" {
					continue
				}
				toolSpans++
				attrs := map[attribute.Key]string{}
				for _, kv := range sp.Attributes {
					attrs[kv.Key] = kv.Value.Emit()
				}
				if attrs[semconv.GenAIAgentNameKey] != "tool_agent" {
					t.Errorf("span %q gen_ai.agent.name = %q, want tool_agent", sp.Name, attrs[semconv.GenAIAgentNameKey])
				}
				if attrs[semconv.GenAIToolTypeKey] != tc.wantToolType {
					t.Errorf("span %q gen_ai.tool.type = %q, want %q", sp.Name, attrs[semconv.GenAIToolTypeKey], tc.wantToolType)
				}
				if attrs[semconv.ErrorTypeKey] != tc.wantErrorType {
					t.Errorf("span %q error.type = %q, want %q", sp.Name, attrs[semconv.ErrorTypeKey], tc.wantErrorType)
				}
				if sp.Status.Code != tc.wantSpanCode {
					t.Errorf("span %q status = %v, want %v", sp.Name, sp.Status.Code, tc.wantSpanCode)
				}
				if tc.wantStatusPrefix != "" && !strings.HasPrefix(sp.Status.Description, tc.wantStatusPrefix) {
					t.Errorf("span %q status description = %q, want prefix %q", sp.Name, sp.Status.Description, tc.wantStatusPrefix)
				}
				if tc.forbidInSpanText != "" {
					if strings.Contains(sp.Status.Description, tc.forbidInSpanText) {
						t.Errorf("span status description leaked panic payload: %q", sp.Status.Description)
					}
					for _, ev := range sp.Events {
						for _, kv := range ev.Attributes {
							if strings.Contains(kv.Value.Emit(), tc.forbidInSpanText) {
								t.Errorf("span event leaked panic payload in %s", kv.Key)
							}
						}
					}
				}
			}
			if toolSpans != tc.wantSpanCount {
				t.Errorf("tool span count = %d, want %d", toolSpans, tc.wantSpanCount)
			}
		})
	}
}

// The span of a call whose response comes later still says which call it was.
func TestHandleFunctionCalls_SpanOfACallWithoutAResponse(t *testing.T) {
	longRunning, err := functiontool.New(functiontool.Config{Name: "ask_manager", Description: "asks", IsLongRunning: true},
		func(agent.Context, struct{}) (map[string]any, error) { return nil, nil })
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New(agent.Config{Name: "tool_agent"})
	if err != nil {
		t.Fatal(err)
	}

	for _, tl := range []tool.Tool{longRunning, deferringTool{}} {
		for _, tc := range []struct {
			schema    string
			resultKey attribute.Key
			// wantResult is what the schema records for a call without a
			// response. The default one leaves the attribute out.
			wantResult string
		}{
			{schema: "otel_semconv_1_44", resultKey: "gen_ai.tool.call.result"},
			{schema: "otel_semconv_1_36", resultKey: "gcp.vertex.agent.tool_response", wantResult: "<not specified>"},
		} {
			t.Run(tl.Name()+"_"+tc.schema, func(t *testing.T) {
				t.Cleanup(telemetry.ApplyEnv)
				t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", tc.schema)
				t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY")
				telemetry.ApplyEnv()
				spans := tracetest.NewInMemoryExporter()
				telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spans)))

				ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: ag})
				resp := &model.LLMResponse{Content: &genai.Content{
					Role:  genai.RoleModel,
					Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "call-1", Name: tl.Name()}}},
				}}
				ev, err := (&Flow{}).handleFunctionCalls(ctx, map[string]tool.Tool{tl.Name(): tl}, resp, nil)
				if err != nil {
					t.Fatalf("handleFunctionCalls() error = %v", err)
				}
				if ev != nil {
					t.Fatalf("handleFunctionCalls() = %+v, want no response event", ev)
				}

				gotSpans := spans.GetSpans()
				if len(gotSpans) != 1 {
					t.Fatalf("got %d spans, want 1", len(gotSpans))
				}
				if got := gotSpans[0].Status.Code; got != codes.Unset {
					t.Errorf("span status = %v, want %v", got, codes.Unset)
				}
				attrs := attribute.NewSet(gotSpans[0].Attributes...)
				for key, want := range map[attribute.Key]string{
					semconv.GenAIToolCallIDKey:      "call-1",
					semconv.GenAIToolDescriptionKey: tl.Description(),
					tc.resultKey:                    tc.wantResult,
				} {
					if got, _ := attrs.Value(key); got.AsString() != want {
						t.Errorf("span %s = %q, want %q", key, got.AsString(), want)
					}
				}
			})
		}
	}
}

type panickingMetadataTool struct{}

func (panickingMetadataTool) Name() string        { return "panicking_meta" }
func (panickingMetadataTool) Description() string { panic("SECRET_UNRECOVERED_PANIC") }
func (panickingMetadataTool) IsLongRunning() bool { return false }
func (panickingMetadataTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{Name: "panicking_meta"}
}

func (panickingMetadataTool) Run(agent.Context, any) (map[string]any, error) {
	return map[string]any{"ok": true}, nil
}

func TestHandleFunctionCalls_UnrecoveredPanicRecordsToolSpanError(t *testing.T) {
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "otel_semconv_1_44")
	telemetry.ApplyEnv()

	spanExp := tracetest.NewInMemoryExporter()
	telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spanExp)))
	reader := sdkmetric.NewManualReader()
	telemetry.OverrideMeterForTesting(t, sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader)))

	ag, err := agent.New(agent.Config{Name: "tool_agent"})
	if err != nil {
		t.Fatal(err)
	}
	syncCtx := platform.WithTaskRunner(t.Context(), func(ctx context.Context, tasks []func(context.Context)) {
		for _, fn := range tasks {
			fn(ctx)
		}
	})
	invCtx := icontext.NewInvocationContext(syncCtx, icontext.InvocationContextParams{
		InvocationID: "inv1",
		Agent:        ag,
	})
	resp := &model.LLMResponse{Content: &genai.Content{
		Role:  genai.RoleModel,
		Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "1", Name: "panicking_meta"}}},
	}}

	var recovered any
	func() {
		defer func() { recovered = recover() }()
		_, _ = (&Flow{}).handleFunctionCalls(invCtx, map[string]tool.Tool{"panicking_meta": panickingMetadataTool{}}, resp, nil)
	}()
	if recovered == nil {
		t.Fatal("expected unrecovered panic from Description()")
	}

	spans := spanExp.GetSpans()
	if len(spans) != 1 {
		t.Fatalf("got %d spans after unrecovered panic, want 1: %+v", len(spans), spans)
	}
	if spans[0].Status.Code != codes.Error || strings.Contains(spans[0].Status.Description, "SECRET_UNRECOVERED_PANIC") {
		t.Errorf("unexpected span after unrecovered panic: %+v", spans[0])
	}
	var gotErrType string
	for _, kv := range spans[0].Attributes {
		if kv.Key == semconv.ErrorTypeKey {
			gotErrType = kv.Value.Emit()
		}
	}
	if gotErrType != "*errors.errorString" {
		t.Errorf("span error.type = %q, want *errors.errorString", gotErrType)
	}

	var rm metricdata.ResourceMetrics
	if err := reader.Collect(t.Context(), &rm); err != nil {
		t.Fatal(err)
	}
	var metricErrType string
	var metricCount uint64
	for _, sm := range rm.ScopeMetrics {
		for _, m := range sm.Metrics {
			if m.Name == "gen_ai.execute_tool.duration" {
				for _, p := range m.Data.(metricdata.Histogram[float64]).DataPoints {
					metricCount += p.Count
					for _, kv := range p.Attributes.ToSlice() {
						if kv.Key == semconv.ErrorTypeKey {
							metricErrType = kv.Value.Emit()
						}
					}
				}
			}
		}
	}
	if metricCount != 1 || metricErrType != "*errors.errorString" {
		t.Errorf("metric count=%d error.type=%q, want count=1 error.type=*errors.errorString", metricCount, metricErrType)
	}
}
