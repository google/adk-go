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
	"iter"
	"maps"
	"slices"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/log"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"
	"google.golang.org/genai"

	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/anthropicmodel"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

type testAgent struct{}

func (testAgent) Name() string        { return "root" }
func (testAgent) Description() string { return "" }

func TestInstrumentInvocation_FirstErrorAndEarlyStop(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	exporter := setupTestTracer(t)
	first, second := errors.New("first"), errors.New("second")
	run := func(context.Context) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			_ = yield(nil, first) && yield(nil, second) && yield(&session.Event{}, nil)
		}
	}

	seen := 0
	for range InstrumentInvocation(t.Context(), testAgent{}, "s", run) { //nolint:errcheck // the run yields errors by design; the span status below carries the first one
		if seen++; seen == 2 {
			break
		}
	}

	spans := exporter.GetSpans()
	if len(spans) != 1 {
		t.Fatalf("got %d ended spans, want 1", len(spans))
	}
	if got := spans[0].Status.Description; got != "first" {
		t.Errorf("status description = %q, want %q", got, "first")
	}
}

func TestInstrumentInvocation_NestedOpensNoSpan(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	exporter := setupTestTracer(t)
	run := func(context.Context) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) { yield(&session.Event{}, nil) }
	}

	ctx, outer := startInvokeWorkflowSpan(t.Context(), "outer", "s")
	for _, err := range InstrumentInvocation(ctx, testAgent{}, "s", run) {
		if err != nil {
			t.Fatalf("InstrumentInvocation() error = %v", err)
		}
	}
	if !outer.timed.span.IsRecording() {
		t.Error("nested invocation ended the enclosing workflow span")
	}
	outer.End()

	if got := len(exporter.GetSpans()); got != 1 {
		t.Errorf("got %d spans, want only the outer one", got)
	}
}

func TestInvocationWorkflowSpanOwnership(t *testing.T) {
	for _, resumeChild := range []bool{false, true} {
		name := "root"
		if resumeChild {
			name = "resumed_child"
		}
		t.Run(name, func(t *testing.T) {
			t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
			exporter := setupTestTracer(t)
			root := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "root"}
			child := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "child"}
			ictx := &fakeInvocationContext{t: t, sessionID: "s", invocationID: "i"}
			var invocation trace.Span
			for _, err := range InstrumentInvocation(t.Context(), root, "s", func(ctx context.Context) iter.Seq2[*session.Event, error] {
				return func(func(*session.Event, error) bool) {
					invocation = trace.SpanFromContext(ctx)
					if !resumeChild {
						var owned *InvocationSpan
						ctx, owned = startAgentSpan(ctx, ictx, root)
						owned.End()
						if !trace.SpanFromContext(ctx).IsRecording() {
							t.Fatal("root workflow ended the runner's span")
						}
						if !trace.SpanContextFromContext(ctx).Equal(invocation.SpanContext()) {
							t.Fatal("root workflow opened a duplicate span")
						}
					}
					childCtx, childSpan := startAgentSpan(ctx, ictx, child)
					if trace.SpanContextFromContext(childCtx).Equal(invocation.SpanContext()) {
						t.Fatal("child workflow reused the root span")
					}
					childSpan.End()
					if !invocation.IsRecording() {
						t.Error("child workflow ended the runner's span")
					}
				}
			}) {
				if err != nil {
					t.Fatalf("InstrumentInvocation() error = %v", err)
				}
			}
			spans := exporter.GetSpans()
			if len(spans) != 2 {
				t.Fatalf("ended spans = %d, want 2", len(spans))
			}
			if !spans[0].Parent.Equal(invocation.SpanContext()) {
				t.Error("child workflow lost its invocation parent")
			}
			var nested bool
			for _, attr := range spans[0].Attributes {
				if attr.Key == genAIWorkflowNested {
					nested = attr.Value.AsBool()
				}
			}
			if !nested {
				t.Error("child workflow is not marked nested")
			}
		})
	}
}

func TestInstrumentGenerateContent_EarlyStop(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	spans := setupTestTracer(t)
	logs := &inMemoryExporter{}
	OverrideLoggerForTesting(t, sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(logs))))
	partial := &model.LLMResponse{Content: genai.NewContentFromText("par", genai.RoleModel), Partial: true}
	final := &model.LLMResponse{Content: genai.NewContentFromText("partial", genai.RoleModel)}
	call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
		return func(yield func(*model.LLMResponse, error) bool) {
			_ = yield(partial, nil) && yield(final, nil)
		}
	}
	params := GenerateContentParams{ModelName: "m", Request: &model.LLMRequest{}, Stream: true}

	for _, err := range InstrumentGenerateContent(t.Context(), params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) {
		if err != nil {
			t.Fatalf("InstrumentGenerateContent() error = %v", err)
		}
		break
	}

	if got := len(spans.GetSpans()); got != 1 {
		t.Fatalf("got %d ended spans, want 1", got)
	}
	if got := len(logs.records); got != 1 {
		t.Fatalf("got %d log records, want 1", got)
	}
	if got := logs.records[0].Severity(); got != log.SeverityDebug {
		t.Errorf("severity = %v, want %v", got, log.SeverityDebug)
	}
	// An abandoned stream reported no finish reason, so none is published.
	for _, kv := range spans.GetSpans()[0].Attributes {
		if kv.Key == semconv.GenAIResponseFinishReasonsKey {
			t.Errorf("span finish reasons = %v, want none", kv.Value.Emit())
		}
	}
	logs.records[0].WalkAttributes(func(kv attribute.KeyValue) bool {
		if kv.Key == semconv.GenAIResponseFinishReasonsKey {
			t.Errorf("event finish reasons = %v, want none", kv.Value.Emit())
		}
		return true
	})
}

// A stream may report usage on one chunk and the finish reason on another, and
// an aggregate arriving after the end is not part of the record.
func TestInstrumentGenerateContent_UsageFromLatestReport(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	spans := setupTestTracer(t)
	usage := func(n int32) *genai.GenerateContentResponseUsageMetadata {
		return &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: n}
	}
	call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
		return func(yield func(*model.LLMResponse, error) bool) {
			_ = yield(&model.LLMResponse{UsageMetadata: usage(10), Partial: true}, nil) &&
				yield(&model.LLMResponse{FinishReason: genai.FinishReasonStop, Partial: true}, nil) &&
				yield(&model.LLMResponse{UsageMetadata: usage(99), FinishReason: genai.FinishReasonStop}, nil)
		}
	}
	params := GenerateContentParams{ModelName: "m", Request: &model.LLMRequest{}, Stream: true}
	for _, err := range InstrumentGenerateContent(t.Context(), params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) {
		if err != nil {
			t.Fatalf("InstrumentGenerateContent() error = %v", err)
		}
	}

	var got int64
	for _, kv := range spans.GetSpans()[0].Attributes {
		if kv.Key == semconv.GenAIUsageInputTokensKey {
			got = kv.Value.AsInt64()
		}
	}
	if got != 10 {
		t.Errorf("input tokens = %d, want 10", got)
	}
}

// modelStep is one value a fake model yields, after a delay.
type modelStep struct {
	resp  *model.LLMResponse
	err   error
	delay time.Duration
}

// generate drives one instrumented model call that yields the steps in order.
// It stops consuming after the given number of values, or drains the call when
// that number is zero.
func generate(t *testing.T, params GenerateContentParams, stopAfter int, steps ...modelStep) {
	t.Helper()
	call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
		return func(yield func(*model.LLMResponse, error) bool) {
			for _, s := range steps {
				time.Sleep(s.delay)
				if !yield(s.resp, s.err) {
					return
				}
			}
		}
	}
	n := 0
	for range InstrumentGenerateContent(t.Context(), params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) { //nolint:errcheck // tests check the telemetry, not the error
		if n++; n == stopAfter {
			break
		}
	}
}

// sortPoints orders metric points by their attributes, which fmt prints with
// sorted keys.
var sortPoints = cmpopts.SortSlices(func(a, b metricPoint) bool { return fmt.Sprint(a.Attrs) < fmt.Sprint(b.Attrs) })

func TestInstrumentGenerateContent_Metrics(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	usage := func(prompt, candidates int32) *genai.GenerateContentResponseUsageMetadata {
		return &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: prompt, CandidatesTokenCount: candidates}
	}
	text := func(n int32) *genai.ModalityTokenCount {
		return &genai.ModalityTokenCount{Modality: genai.MediaModalityText, TokenCount: n}
	}
	streamed := GenerateContentParams{ModelName: "gemini-x", Backend: genai.BackendGeminiAPI, Provider: "gcp.gemini", Request: &model.LLMRequest{}, Stream: true}
	notStreamed := streamed
	notStreamed.Stream = false
	noRequestModel := notStreamed
	noRequestModel.ModelName = ""
	responseModel := semconv.GenAIResponseModel("gemini-x")
	unknown := func(n float64) map[string]float64 { return map[string]float64{"unknown": n} }

	for _, tc := range []struct {
		name      string
		params    GenerateContentParams
		steps     []modelStep
		stopAfter int
		// provider defaults to gcp.gemini.
		provider string
		// histogramAttrs and counterAttrs follow the operation name, provider
		// and request model, which every point carries.
		histogramAttrs, counterAttrs []attribute.KeyValue
		opInput, opOutput            float64
		// Counter points by modality; a nil map expects none.
		input, output, cacheRead, reasoning, cacheWrite map[string]float64
	}{
		{
			name:   "not streamed",
			params: notStreamed,
			steps: []modelStep{{resp: &model.LLMResponse{
				FinishReason: genai.FinishReasonStop,
				ModelVersion: "gemini-x-001",
				UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
					PromptTokenCount: 10, CachedContentTokenCount: 2, CandidatesTokenCount: 4, ThoughtsTokenCount: 1,
				},
			}}},
			histogramAttrs: []attribute.KeyValue{semconv.GenAIResponseModel("gemini-x-001")},
			counterAttrs:   []attribute.KeyValue{semconv.GenAIResponseModel("gemini-x-001")},
			opInput:        10, opOutput: 5,
			input: unknown(10), output: unknown(5), cacheRead: unknown(2), reasoning: unknown(1),
		},
		{
			// Usage is cumulative, so the newest report is the whole figure,
			// and a final chunk without usage does not hide it.
			name:   "newest usage",
			params: streamed,
			steps: []modelStep{
				{resp: &model.LLMResponse{UsageMetadata: usage(10, 1), Partial: true}},
				{resp: &model.LLMResponse{UsageMetadata: usage(10, 3), Partial: true}},
				{resp: &model.LLMResponse{FinishReason: genai.FinishReasonStop, Partial: true}},
				{resp: &model.LLMResponse{FinishReason: genai.FinishReasonStop}},
			},
			histogramAttrs: []attribute.KeyValue{responseModel},
			counterAttrs:   []attribute.KeyValue{responseModel},
			opInput:        10, opOutput: 3,
			input: unknown(10), output: unknown(3),
		},
		{
			// Without a finish reason the span stays open to the end of the
			// stream, which is a normal end, not a panic.
			name:           "stream without a finish reason",
			params:         streamed,
			steps:          []modelStep{{resp: &model.LLMResponse{UsageMetadata: usage(10, 2), Partial: true}}},
			histogramAttrs: []attribute.KeyValue{responseModel},
			counterAttrs:   []attribute.KeyValue{responseModel},
			opInput:        10, opOutput: 2,
			input: unknown(10), output: unknown(2),
		},
		{
			name:   "no request model",
			params: noRequestModel,
			steps: []modelStep{{resp: &model.LLMResponse{
				FinishReason:  genai.FinishReasonStop,
				ModelVersion:  "gemini-x-001",
				UsageMetadata: usage(3, 1),
			}}},
			histogramAttrs: []attribute.KeyValue{semconv.GenAIResponseModel("gemini-x-001")},
			counterAttrs:   []attribute.KeyValue{semconv.GenAIResponseModel("gemini-x-001")},
			opInput:        3, opOutput: 1,
			input: unknown(3), output: unknown(1),
		},
		{
			name:   "cache writes",
			params: notStreamed,
			steps: []modelStep{{resp: &model.LLMResponse{
				FinishReason:   genai.FinishReasonStop,
				UsageMetadata:  usage(10, 4),
				CustomMetadata: map[string]any{anthropicmodel.CacheCreationInputTokensMetadataKey: int64(6)},
			}}},
			histogramAttrs: []attribute.KeyValue{responseModel},
			counterAttrs:   []attribute.KeyValue{responseModel},
			opInput:        10, opOutput: 4,
			input: unknown(10), output: unknown(4), cacheWrite: unknown(6),
		},
		{
			// The aggregate arrives after the span ended, so the span leaves
			// its usage out, but the metrics count it.
			name:   "usage after the span ended",
			params: streamed,
			steps: []modelStep{
				{resp: &model.LLMResponse{Partial: true}},
				{resp: &model.LLMResponse{FinishReason: genai.FinishReasonStop, Partial: true}},
				{resp: &model.LLMResponse{FinishReason: genai.FinishReasonStop, UsageMetadata: usage(7, 2)}},
			},
			histogramAttrs: []attribute.KeyValue{responseModel},
			counterAttrs:   []attribute.KeyValue{responseModel},
			opInput:        7, opOutput: 2,
			input: unknown(7), output: unknown(2),
		},
		{
			name:           "API error",
			params:         streamed,
			steps:          []modelStep{{err: genai.APIError{Code: 429}}},
			histogramAttrs: []attribute.KeyValue{semconv.ErrorTypeKey.String("429")},
		},
		{
			name:   "error after a response",
			params: streamed,
			steps: []modelStep{
				{resp: &model.LLMResponse{UsageMetadata: usage(10, 1), ModelVersion: "gemini-x-001", Partial: true}},
				{err: errors.New("boom")},
			},
			histogramAttrs: []attribute.KeyValue{semconv.GenAIResponseModel("gemini-x-001"), semconv.ErrorTypeKey.String("*errors.errorString")},
			counterAttrs:   []attribute.KeyValue{semconv.GenAIResponseModel("gemini-x-001")},
			opInput:        10, opOutput: 1,
			input: unknown(10), output: unknown(1),
		},
		{
			// The span ends at the cancellation, but the metrics still name the
			// failure that follows it.
			name:   "real error after a cancellation",
			params: streamed,
			steps: []modelStep{
				{err: fmt.Errorf("stream: %w", context.Canceled)},
				{err: errors.New("boom")},
			},
			histogramAttrs: []attribute.KeyValue{semconv.ErrorTypeKey.String("*errors.errorString")},
		},
		{
			name:   "first of two errors",
			params: streamed,
			steps: []modelStep{
				{err: errors.New("boom")},
				{err: genai.APIError{Code: 429}},
			},
			histogramAttrs: []attribute.KeyValue{semconv.ErrorTypeKey.String("*errors.errorString")},
		},
		{
			name:   "canceled",
			params: streamed,
			steps:  []modelStep{{err: fmt.Errorf("stream: %w", context.Canceled)}},
		},
		{
			name:   "consumer stops early",
			params: streamed,
			steps: []modelStep{
				{resp: &model.LLMResponse{UsageMetadata: usage(10, 1), Partial: true}},
				{resp: &model.LLMResponse{UsageMetadata: usage(10, 4), FinishReason: genai.FinishReasonStop, Partial: true}},
			},
			stopAfter:      1,
			histogramAttrs: []attribute.KeyValue{responseModel},
			counterAttrs:   []attribute.KeyValue{responseModel},
			opInput:        10, opOutput: 1,
			input: unknown(10), output: unknown(1),
		},
		{
			name:   "modality split",
			params: notStreamed,
			steps: []modelStep{{resp: &model.LLMResponse{
				FinishReason: genai.FinishReasonStop,
				UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
					PromptTokenCount:           20,
					PromptTokensDetails:        []*genai.ModalityTokenCount{text(15), {Modality: genai.MediaModalityImage, TokenCount: 5}},
					ToolUsePromptTokenCount:    5,
					ToolUsePromptTokensDetails: []*genai.ModalityTokenCount{text(3)},
					CandidatesTokenCount:       30,
					CandidatesTokensDetails:    []*genai.ModalityTokenCount{text(30)},
					ThoughtsTokenCount:         10,
					CachedContentTokenCount:    8,
					CacheTokensDetails:         []*genai.ModalityTokenCount{{Modality: genai.MediaModalityUnspecified, TokenCount: 8}},
				},
			}}},
			histogramAttrs: []attribute.KeyValue{responseModel},
			counterAttrs:   []attribute.KeyValue{responseModel},
			opInput:        25, opOutput: 40,
			input:     map[string]float64{"text": 18, "image": 5, "unknown": 2},
			output:    map[string]float64{"text": 30, "unknown": 10},
			cacheRead: unknown(8),
			reasoning: unknown(10),
		},
		{
			name:           "unknown provider",
			params:         GenerateContentParams{ModelName: "gemini-x", Provider: "unknown", Request: &model.LLMRequest{}},
			steps:          []modelStep{{resp: &model.LLMResponse{FinishReason: genai.FinishReasonStop}}},
			provider:       "unknown",
			histogramAttrs: []attribute.KeyValue{responseModel},
			counterAttrs:   []attribute.KeyValue{responseModel},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setupTestTracer(t)
			reader := setupTestMeter(t)
			generate(t, tc.params, tc.stopAfter, tc.steps...)

			provider := tc.provider
			if provider == "" {
				provider = "gcp.gemini"
			}
			with := func(extra []attribute.KeyValue, more ...attribute.KeyValue) map[attribute.Key]string {
				base := []attribute.KeyValue{semconv.GenAIOperationNameGenerateContent, genAIProviderName.String(provider)}
				if tc.params.ModelName != "" {
					base = append(base, semconv.GenAIRequestModel(tc.params.ModelName))
				}
				return attributesToMap(slices.Concat(base, extra, more))
			}
			byModality := func(split map[string]float64) []metricPoint {
				var out []metricPoint
				for modality, n := range split {
					out = append(out, metricPoint{Attrs: with(tc.counterAttrs, attribute.String("gen_ai.token.modality", modality)), Value: n})
				}
				return out
			}
			want := map[string][]metricPoint{
				"gen_ai.client.inference.duration":                       {{Attrs: with(tc.histogramAttrs), Count: 1}},
				"gen_ai.client.inference.operation.input_tokens":         {{Attrs: with(tc.histogramAttrs), Value: tc.opInput, Count: 1}},
				"gen_ai.client.inference.operation.output_tokens":        {{Attrs: with(tc.histogramAttrs), Value: tc.opOutput, Count: 1}},
				"gen_ai.client.inference.usage.input_tokens":             byModality(tc.input),
				"gen_ai.client.inference.usage.output_tokens":            byModality(tc.output),
				"gen_ai.client.inference.usage.cache_read.input_tokens":  byModality(tc.cacheRead),
				"gen_ai.client.inference.usage.cache_write.input_tokens": byModality(tc.cacheWrite),
				"gen_ai.client.inference.usage.reasoning.output_tokens":  byModality(tc.reasoning),
			}
			maps.DeleteFunc(want, func(_ string, points []metricPoint) bool { return len(points) == 0 })
			got := collectMetrics(t, reader)
			// Timings vary run to run. The chunk timing tests and the test that
			// compares the duration with the span check them.
			delete(got, "gen_ai.client.inference.time_to_first_chunk")
			delete(got, "gen_ai.client.inference.time_per_output_chunk")
			for i := range got["gen_ai.client.inference.duration"] {
				got["gen_ai.client.inference.duration"][i].Value = 0
			}
			if diff := cmp.Diff(want, got, sortPoints); diff != "" {
				t.Errorf("metrics mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// A canceled call did not fail, so neither its span, its event nor its
// metrics name an error, under either schema. It still reports finish reason
// error, since the model never sent one.
func TestInstrumentGenerateContent_CanceledIsNotAnError(t *testing.T) {
	canceled := fmt.Errorf("stream: %w", context.Canceled)
	chunk := func() *model.LLMResponse {
		return &model.LLMResponse{Partial: true, Content: genai.NewContentFromText("a", genai.RoleModel)}
	}
	for _, schema := range []string{otelSemconv136, "otel_semconv_1_44"} {
		for _, shape := range []struct {
			name  string
			steps []modelStep
		}{
			{"chunk then canceled", []modelStep{{resp: chunk()}, {err: canceled}}},
			{"chunk with canceled", []modelStep{{resp: chunk(), err: canceled}}},
		} {
			t.Run(schema+"/"+shape.name, func(t *testing.T) {
				t.Setenv(adkTelemetrySchemaVersionOptIn, schema)
				spans := setupTestTracer(t)
				reader := setupTestMeter(t)
				logs := &inMemoryExporter{}
				OverrideLoggerForTesting(t, sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(logs))))
				params := GenerateContentParams{ModelName: "m", Request: &model.LLMRequest{}, Stream: true}

				generate(t, params, 0, shape.steps...)

				span := spans.GetSpans()[0]
				if span.Status.Code != codes.Unset {
					t.Errorf("span status = %v, want %v", span.Status.Code, codes.Unset)
				}
				if len(span.Events) != 0 {
					t.Errorf("span events = %v, want none", span.Events)
				}
				var finishReasons []string
				for _, kv := range span.Attributes {
					if kv.Key == semconv.ErrorTypeKey {
						t.Errorf("span error.type = %q, want none", kv.Value.String())
					}
					if kv.Key == semconv.GenAIResponseFinishReasonsKey {
						finishReasons = kv.Value.AsStringSlice()
					}
				}
				if want := []string{"error"}; !slices.Equal(finishReasons, want) {
					t.Errorf("span finish reasons = %v, want %v", finishReasons, want)
				}
				for _, r := range logs.records {
					r.WalkAttributes(func(kv attribute.KeyValue) bool {
						if kv.Key == semconv.ErrorTypeKey {
							t.Errorf("event %q error.type = %v, want none", r.EventName(), kv.Value.String())
						}
						if kv.Key == semconv.GenAIResponseFinishReasonsKey && !slices.Equal(kv.Value.AsStringSlice(), finishReasons) {
							t.Errorf("event %q finish reasons = %v, want the span's %v", r.EventName(), kv.Value.AsStringSlice(), finishReasons)
						}
						return true
					})
				}
				for name, points := range collectMetrics(t, reader) {
					for _, p := range points {
						if v, ok := p.Attrs[semconv.ErrorTypeKey]; ok {
							t.Errorf("%s error.type = %q, want none", name, v)
						}
					}
				}
			})
		}
	}
}

func TestInstrumentGenerateContent_ResponseModel(t *testing.T) {
	tests := []struct {
		name      string
		schema    string
		modelName string
		stream    bool
		chunks    []*model.LLMResponse
		wantModel string
	}{
		{
			name:      "non-streaming uses served model version on default schema",
			schema:    "otel_semconv_1_44",
			modelName: "requested-model",
			chunks:    []*model.LLMResponse{{ModelVersion: "served-model-v2", FinishReason: genai.FinishReasonStop}},
			wantModel: "served-model-v2",
		},
		{
			name:      "streaming falls back to requested model when chunks omit model version",
			schema:    "otel_semconv_1_44",
			modelName: "requested-model",
			stream:    true,
			chunks: []*model.LLMResponse{
				{Content: genai.NewContentFromText("hi", genai.RoleModel), Partial: true},
				{FinishReason: genai.FinishReasonStop},
			},
			wantModel: "requested-model",
		},
		{
			name:      "streaming picks latest non-empty model version across chunks",
			schema:    "otel_semconv_1_44",
			modelName: "requested-model",
			stream:    true,
			chunks: []*model.LLMResponse{
				{ModelVersion: "served-v1", Partial: true},
				{FinishReason: genai.FinishReasonStop},
			},
			wantModel: "served-v1",
		},
		{
			name:      "legacy schema records served model version",
			schema:    "otel_semconv_1_36",
			modelName: "requested-model",
			chunks:    []*model.LLMResponse{{ModelVersion: "served-legacy"}},
			wantModel: "served-legacy",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: tc.schema})
			spans := setupTestTracer(t)
			logs := &inMemoryExporter{}
			OverrideLoggerForTesting(t, sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(logs))))

			call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					for _, c := range tc.chunks {
						if !yield(c, nil) {
							return
						}
					}
				}
			}
			params := GenerateContentParams{ModelName: tc.modelName, Request: &model.LLMRequest{}, Stream: tc.stream}
			for _, err := range InstrumentGenerateContent(t.Context(), params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) {
				if err != nil {
					t.Fatalf("InstrumentGenerateContent() error = %v", err)
				}
			}

			var spanModel string
			for _, kv := range spans.GetSpans()[0].Attributes {
				if kv.Key == semconv.GenAIResponseModelKey {
					spanModel = kv.Value.AsString()
				}
			}
			if spanModel != tc.wantModel {
				t.Errorf("span gen_ai.response.model = %q, want %q", spanModel, tc.wantModel)
			}

			if tc.schema == "otel_semconv_1_44" {
				var logModel string
				logs.records[0].WalkAttributes(func(kv attribute.KeyValue) bool {
					if kv.Key == semconv.GenAIResponseModelKey {
						logModel = kv.Value.AsString()
					}
					return true
				})
				if logModel != tc.wantModel {
					t.Errorf("log event gen_ai.response.model = %q, want %q", logModel, tc.wantModel)
				}
			}
		})
	}
}

// A panic that unwinds the call while its span is open keeps propagating, and
// the span and the metrics both record it as an error.
func TestInstrumentGenerateContent_Panic(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	spans := setupTestTracer(t)
	reader := setupTestMeter(t)
	params := GenerateContentParams{ModelName: "m", Backend: genai.BackendGeminiAPI, Request: &model.LLMRequest{}, Stream: true}
	call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
		return func(yield func(*model.LLMResponse, error) bool) {
			if yield(&model.LLMResponse{Partial: true}, nil) {
				panic("model bug")
			}
		}
	}

	func() {
		defer func() {
			if r := recover(); r != "model bug" {
				t.Errorf("recovered %v, want the model's panic", r)
			}
		}()
		for range InstrumentGenerateContent(t.Context(), params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) { //nolint:errcheck // the call panics
		}
	}()

	got := spans.GetSpans()
	if len(got) != 1 {
		t.Fatalf("got %d ended spans, want 1", len(got))
	}
	if got[0].Status.Code != codes.Error {
		t.Errorf("span status = %v, want %v", got[0].Status.Code, codes.Error)
	}
	if v := attributesToMap(got[0].Attributes)[semconv.ErrorTypeKey]; v != "*errors.errorString" {
		t.Errorf("span error.type = %q, want *errors.errorString", v)
	}
	for _, name := range []string{
		"gen_ai.client.inference.duration",
		"gen_ai.client.inference.operation.input_tokens",
		"gen_ai.client.inference.operation.output_tokens",
	} {
		points := collectMetrics(t, reader)[name]
		if len(points) != 1 || points[0].Attrs[semconv.ErrorTypeKey] != "*errors.errorString" {
			t.Errorf("%s = %+v, want one point with error.type *errors.errorString", name, points)
		}
	}
}

// A panic in the caller's code while it handles a chunk keeps propagating, but
// the model answered, so neither the span nor the metrics record an error.
func TestInstrumentGenerateContent_CallerPanic(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	spans := setupTestTracer(t)
	reader := setupTestMeter(t)
	params := GenerateContentParams{ModelName: "m", Backend: genai.BackendGeminiAPI, Request: &model.LLMRequest{}, Stream: true}
	call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
		return func(yield func(*model.LLMResponse, error) bool) {
			_ = yield(&model.LLMResponse{Partial: true, Content: genai.NewContentFromText("a", genai.RoleModel)}, nil) &&
				yield(&model.LLMResponse{FinishReason: genai.FinishReasonStop}, nil)
		}
	}

	func() {
		defer func() {
			if r := recover(); r != "caller bug" {
				t.Errorf("recovered %v, want the caller's panic", r)
			}
		}()
		for range InstrumentGenerateContent(t.Context(), params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) { //nolint:errcheck // the caller panics
			panic("caller bug")
		}
	}()

	got := spans.GetSpans()
	if len(got) != 1 {
		t.Fatalf("got %d ended spans, want 1", len(got))
	}
	if got[0].Status.Code != codes.Unset {
		t.Errorf("span status = %v, want %v", got[0].Status.Code, codes.Unset)
	}
	if v, ok := attributesToMap(got[0].Attributes)[semconv.ErrorTypeKey]; ok {
		t.Errorf("span error.type = %q, want none", v)
	}
	for name, points := range collectMetrics(t, reader) {
		for _, p := range points {
			if v, ok := p.Attrs[semconv.ErrorTypeKey]; ok {
				t.Errorf("%s error.type = %q, want none", name, v)
			}
		}
	}
}

// A panic after the span ended keeps propagating, but the call had already
// finished, so neither the span nor the metrics record an error.
func TestInstrumentGenerateContent_PanicAfterSpanEnded(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	spans := setupTestTracer(t)
	reader := setupTestMeter(t)
	params := GenerateContentParams{ModelName: "m", Backend: genai.BackendGeminiAPI, Request: &model.LLMRequest{}, Stream: true}
	call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
		return func(yield func(*model.LLMResponse, error) bool) {
			if yield(&model.LLMResponse{Partial: true, FinishReason: genai.FinishReasonStop}, nil) {
				panic("model bug")
			}
		}
	}

	func() {
		defer func() {
			if r := recover(); r != "model bug" {
				t.Errorf("recovered %v, want the model's panic", r)
			}
		}()
		for range InstrumentGenerateContent(t.Context(), params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) { //nolint:errcheck // the call panics
		}
	}()

	got := spans.GetSpans()
	if len(got) != 1 {
		t.Fatalf("got %d ended spans, want 1", len(got))
	}
	if got[0].Status.Code != codes.Unset {
		t.Errorf("span status = %v, want %v", got[0].Status.Code, codes.Unset)
	}
	points := collectMetrics(t, reader)["gen_ai.client.inference.duration"]
	if len(points) != 1 {
		t.Fatalf("duration points = %+v, want one", points)
	}
	if v, ok := points[0].Attrs[semconv.ErrorTypeKey]; ok {
		t.Errorf("duration error.type = %q, want none", v)
	}
}

func TestInstrumentGenerateContent_ChunkTiming(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	partial := func(r model.LLMResponse) modelStep {
		r.Partial = true
		return modelStep{resp: &r}
	}
	whole := func(r model.LLMResponse) modelStep { return modelStep{resp: &r} }
	parts := func(p ...*genai.Part) *genai.Content { return &genai.Content{Parts: p} }
	text := model.LLMResponse{Content: parts(genai.NewPartFromText("x"))}
	stop := model.LLMResponse{Content: parts(genai.NewPartFromText("x")), FinishReason: genai.FinishReasonStop}
	empty := model.LLMResponse{FinishReason: genai.FinishReasonStop}
	for _, tc := range []struct {
		name               string
		notStreamed        bool
		steps              []modelStep
		wantFirst, wantPer uint64
	}{
		{
			name:      "stream",
			steps:     []modelStep{partial(text), partial(text), partial(stop), whole(stop)},
			wantFirst: 1, wantPer: 2,
		},
		{
			// A model whose aggregate carries the finish reason: the
			// aggregate ends the span untimed.
			name:      "aggregate ends the call",
			steps:     []modelStep{partial(text), partial(text), whole(stop)},
			wantFirst: 1, wantPer: 1,
		},
		{
			name:      "model never marks partial",
			steps:     []modelStep{whole(text), whole(text), whole(stop)},
			wantFirst: 1, wantPer: 2,
		},
		{
			name:      "chunk after the span ended",
			steps:     []modelStep{partial(stop), partial(text)},
			wantFirst: 1,
		},
		{
			name:  "error before any chunk",
			steps: []modelStep{{err: errors.New("boom")}},
		},
		{
			name:      "error",
			steps:     []modelStep{partial(text), {resp: &model.LLMResponse{Partial: true, Content: parts(genai.NewPartFromText("x"))}, err: errors.New("boom")}},
			wantFirst: 1,
		},
		{
			name:      "chunks without output",
			steps:     []modelStep{partial(model.LLMResponse{Content: parts(&genai.Part{ThoughtSignature: []byte("s")}, nil, &genai.Part{InlineData: &genai.Blob{MIMEType: "audio/pcm"}})}), partial(text), partial(model.LLMResponse{Content: parts(&genai.Part{FunctionCall: &genai.FunctionCall{}}, &genai.Part{ToolCall: &genai.ToolCall{}})}), partial(model.LLMResponse{UsageMetadata: &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 1}}), partial(empty)},
			wantFirst: 1,
		},
		{
			name: "every kind of output",
			steps: []modelStep{
				partial(model.LLMResponse{Content: parts(&genai.Part{Text: "t", Thought: true})}),
				partial(model.LLMResponse{Content: parts(&genai.Part{InlineData: &genai.Blob{Data: []byte("a"), MIMEType: "audio/pcm"}})}),
				partial(model.LLMResponse{Content: parts(&genai.Part{FunctionCall: &genai.FunctionCall{Name: "f"}})}),
				partial(model.LLMResponse{Content: parts(&genai.Part{FunctionCall: &genai.FunctionCall{PartialArgs: []*genai.PartialArg{{JsonPath: "$.a"}}}})}),
				partial(model.LLMResponse{Content: parts(&genai.Part{FunctionCall: &genai.FunctionCall{Args: map[string]any{"a": 1}}})}),
				partial(model.LLMResponse{Content: parts(&genai.Part{ToolCall: &genai.ToolCall{ToolType: genai.ToolTypeGoogleSearchWeb}})}),
				partial(stop),
			},
			wantFirst: 1, wantPer: 6,
		},
		{
			name:        "not streamed",
			notStreamed: true,
			steps:       []modelStep{whole(stop)},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setupTestTracer(t)
			reader := setupTestMeter(t)
			params := GenerateContentParams{ModelName: "m", Backend: genai.BackendGeminiAPI, Request: &model.LLMRequest{}, Stream: !tc.notStreamed}

			generate(t, params, 0, tc.steps...)

			got := collectMetrics(t, reader)
			count := func(name string) uint64 {
				var n uint64
				for _, p := range got[name] {
					n += p.Count
				}
				return n
			}
			if n := count("gen_ai.client.inference.time_to_first_chunk"); n != tc.wantFirst {
				t.Errorf("time_to_first_chunk count = %d, want %d", n, tc.wantFirst)
			}
			if n := count("gen_ai.client.inference.time_per_output_chunk"); n != tc.wantPer {
				t.Errorf("time_per_output_chunk count = %d, want %d", n, tc.wantPer)
			}
		})
	}
}

// The first chunk is timed from the start of the call, each later one from
// the chunk before it, and each carries the response model it reports.
func TestInstrumentGenerateContent_ChunkTimingValues(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	setupTestTracer(t)
	reader := setupTestMeter(t)
	const wait = 50 * time.Millisecond
	params := GenerateContentParams{ModelName: "m", Backend: genai.BackendGeminiAPI, Provider: "gcp.gemini", Request: &model.LLMRequest{}, Stream: true}

	generate(t, params, 0,
		modelStep{resp: &model.LLMResponse{Partial: true, Content: genai.NewContentFromText("a", genai.RoleModel), ModelVersion: "m-001"}, delay: wait},
		modelStep{resp: &model.LLMResponse{Partial: true, Content: genai.NewContentFromText("b", genai.RoleModel)}},
		modelStep{resp: &model.LLMResponse{Partial: true, Content: genai.NewContentFromText("c", genai.RoleModel), FinishReason: genai.FinishReasonStop}},
	)

	got := collectMetrics(t, reader)
	base := []attribute.KeyValue{semconv.GenAIOperationNameGenerateContent, genAIProviderName.String("gcp.gemini"), semconv.GenAIRequestModel("m")}
	first, per := got["gen_ai.client.inference.time_to_first_chunk"], got["gen_ai.client.inference.time_per_output_chunk"]
	if len(first) != 1 || len(per) != 1 {
		t.Fatalf("got %d first-chunk and %d later-chunk points, want 1 each", len(first), len(per))
	}
	if diff := cmp.Diff(attributesToMap(append(slices.Clip(base), semconv.GenAIResponseModel("m-001"))), first[0].Attrs); diff != "" {
		t.Errorf("first chunk attributes mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(attributesToMap(base), per[0].Attrs); diff != "" {
		t.Errorf("later chunk attributes mismatch (-want +got):\n%s", diff)
	}
	if first[0].Value < wait.Seconds() {
		t.Errorf("time to first chunk = %vs, want at least %vs", first[0].Value, wait.Seconds())
	}
	// Timed from the start of the call, the two later chunks would take at
	// least twice as long as the first.
	if per[0].Value >= first[0].Value {
		t.Errorf("time per output chunk sums to %vs, want less than the %vs to the first chunk", per[0].Value, first[0].Value)
	}
}

// Under either schema, the duration is the span's, and the metrics have the
// same names and attributes.
func TestInstrumentGenerateContent_MetricsFollowTheSpan(t *testing.T) {
	shapes := map[string]map[string][]map[attribute.Key]string{}
	for _, schema := range []string{otelSemconv136, "otel_semconv_1_44"} {
		t.Run(schema, func(t *testing.T) {
			t.Setenv(adkTelemetrySchemaVersionOptIn, schema)
			spans := setupTestTracer(t)
			reader := setupTestMeter(t)
			params := GenerateContentParams{ModelName: "m", Backend: genai.BackendGeminiAPI, Request: &model.LLMRequest{}, Stream: true}

			generate(t, params, 0,
				modelStep{resp: &model.LLMResponse{Partial: true}},
				modelStep{resp: &model.LLMResponse{Partial: true, FinishReason: genai.FinishReasonStop}, delay: 10 * time.Millisecond},
				modelStep{resp: &model.LLMResponse{FinishReason: genai.FinishReasonStop}, delay: 10 * time.Millisecond},
			)

			span := spans.GetSpans()[0]
			got := collectMetrics(t, reader)
			// Exporters send a span's timestamps as Unix nanoseconds.
			spanDuration := time.Duration(span.EndTime.UnixNano() - span.StartTime.UnixNano()).Seconds()
			if d := got["gen_ai.client.inference.duration"]; len(d) != 1 || d[0].Value != spanDuration {
				t.Errorf("duration = %+v, want one point of the span's %vs", d, spanDuration)
			}
			shape := map[string][]map[attribute.Key]string{}
			for name, points := range got {
				for _, p := range points {
					shape[name] = append(shape[name], p.Attrs)
				}
			}
			shapes[schema] = shape
		})
	}
	if diff := cmp.Diff(shapes[otelSemconv136], shapes["otel_semconv_1_44"]); diff != "" {
		t.Errorf("legacy metrics differ (-legacy +default):\n%s", diff)
	}
}

// hostTracerProvider starts each span an hour before the context's platform
// time unless the caller sets one. Unless unwrapped is set, it hides the SDK
// span behind its own type, which ends at hostEnd unless the caller sets one.
type hostTracerProvider struct {
	trace.TracerProvider
	unwrapped bool
}

func (p hostTracerProvider) Tracer(name string, opts ...trace.TracerOption) trace.Tracer {
	return hostTracer{p.TracerProvider.Tracer(name, opts...), p.unwrapped}
}

type hostTracer struct {
	trace.Tracer
	unwrapped bool
}

func (t hostTracer) Start(ctx context.Context, name string, opts ...trace.SpanStartOption) (context.Context, trace.Span) {
	opts = append([]trace.SpanStartOption{trace.WithTimestamp(platform.Now(ctx).Add(-time.Hour))}, opts...)
	ctx, span := t.Tracer.Start(ctx, name, opts...)
	if t.unwrapped {
		return ctx, span
	}
	return ctx, hostSpan{span}
}

var hostEnd = time.Date(2000, 1, 2, 0, 0, 0, 0, time.UTC)

type hostSpan struct{ trace.Span }

func (s hostSpan) End(opts ...trace.SpanEndOption) {
	s.Span.End(append([]trace.SpanEndOption{trace.WithTimestamp(hostEnd)}, opts...)...)
}

// When the span's times cannot be read, the tracer's times are left alone and
// the duration is timed on the context's clock. Chunks stay on the wall clock.
func TestInstrumentGenerateContent_TracerChoosesTimes(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	spans := tracetest.NewInMemoryExporter()
	for _, tc := range []struct {
		name    string
		tp      trace.TracerProvider
		wrapped bool
	}{
		{"wrapped span", hostTracerProvider{TracerProvider: sdktrace.NewTracerProvider(sdktrace.WithSyncer(spans))}, true},
		{"sampled out", sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.NeverSample())), false},
		{"no tracer", noop.NewTracerProvider(), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reader := setupTestMeter(t)
			OverrideTracerForTesting(t, tc.tp)
			hostStart := time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC)
			clock := hostStart
			ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return clock })
			// The host's clock moves on while the model runs; the wall clock
			// barely does.
			call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					clock = clock.Add(time.Hour)
					if !yield(&model.LLMResponse{Partial: true, Content: genai.NewContentFromText("a", genai.RoleModel)}, nil) {
						return
					}
					clock = clock.Add(10 * time.Minute)
					yield(&model.LLMResponse{Partial: true, Content: genai.NewContentFromText("b", genai.RoleModel), FinishReason: genai.FinishReasonStop}, nil)
				}
			}
			params := GenerateContentParams{ModelName: "m", Backend: genai.BackendGeminiAPI, Request: &model.LLMRequest{}, Stream: true}

			for range InstrumentGenerateContent(ctx, params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) { //nolint:errcheck // the call yields no errors
			}

			got := collectMetrics(t, reader)
			want := (time.Hour + 10*time.Minute).Seconds()
			if p := got["gen_ai.client.inference.duration"]; len(p) != 1 || p[0].Value != want {
				t.Errorf("duration = %+v, want one point of %vs", p, want)
			}
			// On the context's clock they would take an hour and ten minutes.
			for _, name := range []string{"gen_ai.client.inference.time_to_first_chunk", "gen_ai.client.inference.time_per_output_chunk"} {
				if p := got[name]; len(p) != 1 || p[0].Value >= time.Minute.Seconds() {
					t.Errorf("%s = %+v, want one point of under a minute", name, p)
				}
			}
			if !tc.wrapped {
				return
			}
			ended := spans.GetSpans()
			if len(ended) != 1 {
				t.Fatalf("got %d ended spans, want 1", len(ended))
			}
			if want := hostStart.Add(-time.Hour); !ended[0].StartTime.Equal(want) {
				t.Errorf("span start = %v, want the tracer's %v", ended[0].StartTime, want)
			}
			if !ended[0].EndTime.Equal(hostEnd) {
				t.Errorf("span end = %v, want the tracer's %v", ended[0].EndTime, hostEnd)
			}
		})
	}
}

// With a readable span, the duration is the span's own, whatever clock the
// context carries.
func TestInstrumentGenerateContent_ReadableSpanIgnoresContextClock(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	spans := setupTestTracer(t)
	reader := setupTestMeter(t)
	ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC) })
	call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
		return func(yield func(*model.LLMResponse, error) bool) { yield(&model.LLMResponse{}, nil) }
	}
	params := GenerateContentParams{ModelName: "m", Backend: genai.BackendGeminiAPI, Request: &model.LLMRequest{}}

	for range InstrumentGenerateContent(ctx, params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) { //nolint:errcheck // the call yields no errors
	}

	span := spans.GetSpans()[0]
	spanDuration := time.Duration(span.EndTime.UnixNano() - span.StartTime.UnixNano()).Seconds()
	if d := collectMetrics(t, reader)["gen_ai.client.inference.duration"]; len(d) != 1 || d[0].Value != spanDuration {
		t.Errorf("duration = %+v, want one point of the span's %vs", d, spanDuration)
	}
}

// With a readable span start, the first chunk is timed from it.
func TestInstrumentGenerateContent_FirstChunkFromSpanStart(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	reader := setupTestMeter(t)
	OverrideTracerForTesting(t, hostTracerProvider{TracerProvider: sdktrace.NewTracerProvider(), unwrapped: true})
	params := GenerateContentParams{ModelName: "m", Backend: genai.BackendGeminiAPI, Request: &model.LLMRequest{}, Stream: true}

	generate(t, params, 0, modelStep{resp: &model.LLMResponse{Partial: true, Content: genai.NewContentFromText("a", genai.RoleModel), FinishReason: genai.FinishReasonStop}})

	if p := collectMetrics(t, reader)["gen_ai.client.inference.time_to_first_chunk"]; len(p) != 1 || p[0].Value < time.Hour.Seconds() {
		t.Errorf("time_to_first_chunk = %+v, want one point of at least the hour since the span started", p)
	}
}

type customSpanErr struct{}

func (customSpanErr) Error() string { return "custom span failure" }

func TestInstrumentAgent_SpanLifecycle(t *testing.T) {
	t.Run("error, cancel, early stop, and panic handling", func(t *testing.T) {
		for _, tc := range []struct {
			name            string
			agentType       agentinternal.Type
			run             func(context.Context, func(*session.Event, error) bool)
			stopAfterFirst  bool
			callerPanics    bool
			panics          bool
			wantYieldedErrs []error
			wantStatus      codes.Code
			wantDesc        string
			wantErrType     string
		}{
			{
				name:      "first error wins even if followed by event",
				agentType: agentinternal.TypeLLMAgent,
				run: func(_ context.Context, yield func(*session.Event, error) bool) {
					if yield(nil, customSpanErr{}) {
						yield(&session.Event{}, nil)
					}
				},
				wantYieldedErrs: []error{customSpanErr{}, nil},
				wantStatus:      codes.Error,
				wantDesc:        "custom span failure",
				wantErrType:     "google.golang.org/adk/v2/internal/telemetry.customSpanErr",
			},
			{
				name:      "cancel followed by real error records real error and relays both",
				agentType: agentinternal.TypeLLMAgent,
				run: func(_ context.Context, yield func(*session.Event, error) bool) {
					if yield(nil, context.Canceled) {
						yield(nil, customSpanErr{})
					}
				},
				wantYieldedErrs: []error{context.Canceled, customSpanErr{}},
				wantStatus:      codes.Error,
				wantDesc:        "custom span failure",
				wantErrType:     "google.golang.org/adk/v2/internal/telemetry.customSpanErr",
			},
			{
				name:      "cancel alone leaves span unset and relays cancellation",
				agentType: agentinternal.TypeLLMAgent,
				run: func(_ context.Context, yield func(*session.Event, error) bool) {
					yield(nil, fmt.Errorf("aborted: %w", context.Canceled))
				},
				wantYieldedErrs: []error{context.Canceled},
				wantStatus:      codes.Unset,
			},
			{
				name:      "early consumer break is not an error",
				agentType: agentinternal.TypeLLMAgent,
				run: func(_ context.Context, yield func(*session.Event, error) bool) {
					if yield(&session.Event{}, nil) {
						yield(&session.Event{}, nil)
					}
				},
				stopAfterFirst:  true,
				wantYieldedErrs: []error{nil},
				wantStatus:      codes.Unset,
			},
			{
				name:      "agent panic records agent panic sentinel",
				agentType: agentinternal.TypeLLMAgent,
				run: func(context.Context, func(*session.Event, error) bool) {
					panic("agent exploded")
				},
				panics:      true,
				wantStatus:  codes.Error,
				wantDesc:    errAgentPanicked.Error(),
				wantErrType: "*errors.errorString",
			},
			{
				name:      "workflow panic records workflow panic sentinel",
				agentType: agentinternal.TypeWorkflowAgent,
				run: func(context.Context, func(*session.Event, error) bool) {
					panic("workflow exploded")
				},
				panics:      true,
				wantStatus:  codes.Error,
				wantDesc:    ErrWorkflowPanicked.Error(),
				wantErrType: "*errors.errorString",
			},
			{
				name:      "caller panic leaves span unset and propagates",
				agentType: agentinternal.TypeLLMAgent,
				run: func(_ context.Context, yield func(*session.Event, error) bool) {
					if yield(&session.Event{}, nil) {
						yield(&session.Event{}, nil)
					}
				},
				callerPanics:    true,
				panics:          true,
				wantYieldedErrs: []error{nil},
				wantStatus:      codes.Unset,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
				exporter := setupTestTracer(t)

				a := &fakeAgent{State: agentinternal.State{AgentType: tc.agentType}, name: "worker"}
				ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
				var recovered any
				var gotYielded []error
				func() {
					defer func() { recovered = recover() }()
					for _, err := range InstrumentAgent(t.Context(), ictx, a, tc.run) {
						gotYielded = append(gotYielded, err)
						if tc.callerPanics {
							panic("caller exploded")
						}
						if tc.stopAfterFirst {
							break
						}
					}
				}()
				if (recovered != nil) != tc.panics {
					t.Fatalf("panicked = %v, want %v", recovered != nil, tc.panics)
				}
				if len(gotYielded) != len(tc.wantYieldedErrs) {
					t.Fatalf("yielded %d items (%v), want %d", len(gotYielded), gotYielded, len(tc.wantYieldedErrs))
				}
				for i, wantErr := range tc.wantYieldedErrs {
					if !errors.Is(gotYielded[i], wantErr) {
						t.Errorf("yielded[%d] = %v, want errors.Is(_, %v)", i, gotYielded[i], wantErr)
					}
				}

				spans := exporter.GetSpans()
				if len(spans) != 1 {
					t.Fatalf("got %d spans, want 1", len(spans))
				}
				if spans[0].Status.Code != tc.wantStatus {
					t.Errorf("Status.Code = %v, want %v", spans[0].Status.Code, tc.wantStatus)
				}
				if spans[0].Status.Description != tc.wantDesc {
					t.Errorf("Status.Description = %q, want %q", spans[0].Status.Description, tc.wantDesc)
				}
				if gotErrType := attributesToMap(spans[0].Attributes)[semconv.ErrorTypeKey]; gotErrType != tc.wantErrType {
					t.Errorf("error.type = %q, want %q", gotErrType, tc.wantErrType)
				}
			})
		}
	})
}

func TestInstrumentInvocation_EagerRunPanic(t *testing.T) {
	setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
	exporter := setupTestTracer(t)

	root := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "root"}
	var recovered any
	func() {
		defer func() { recovered = recover() }()
		for range InstrumentInvocation(t.Context(), root, "s1", func(context.Context) iter.Seq2[*session.Event, error] { //nolint:errcheck // test panics eagerly
			panic("eager panic")
		}) {
		}
	}()
	if recovered != "eager panic" {
		t.Fatalf("recovered = %v, want %q", recovered, "eager panic")
	}

	spans := exporter.GetSpans()
	if len(spans) != 1 {
		t.Fatalf("got %d spans, want 1", len(spans))
	}
	if spans[0].Status.Code != codes.Error {
		t.Errorf("Status.Code = %v, want %v", spans[0].Status.Code, codes.Error)
	}
	if spans[0].Status.Description != ErrWorkflowPanicked.Error() {
		t.Errorf("Status.Description = %q, want %q", spans[0].Status.Description, ErrWorkflowPanicked.Error())
	}
	if got := attributesToMap(spans[0].Attributes)[semconv.ErrorTypeKey]; got != "*errors.errorString" {
		t.Errorf("error.type = %q, want *errors.errorString", got)
	}
}

func TestWrapInvocationIter_PanicHandling(t *testing.T) {
	for _, tc := range []struct {
		name         string
		seq          iter.Seq2[*session.Event, error]
		callerPanics bool
		wantStatus   codes.Code
		wantDesc     string
		wantErrType  string
	}{
		{
			name: "iterator panic records workflow panic sentinel",
			seq: func(func(*session.Event, error) bool) {
				panic("live iterator exploded")
			},
			wantStatus:  codes.Error,
			wantDesc:    ErrWorkflowPanicked.Error(),
			wantErrType: "*errors.errorString",
		},
		{
			name: "caller panic inside yield leaves span unset",
			seq: func(yield func(*session.Event, error) bool) {
				yield(&session.Event{}, nil)
			},
			callerPanics: true,
			wantStatus:   codes.Unset,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
			exporter := setupTestTracer(t)

			root := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "root"}
			_, span := StartInvocationSpan(t.Context(), root, "s1")

			var recovered any
			func() {
				defer func() { recovered = recover() }()
				for _, err := range WrapInvocationIter(span, tc.seq) {
					if err != nil {
						t.Errorf("unexpected yielded error: %v", err)
					}
					if tc.callerPanics {
						panic("caller exploded")
					}
				}
			}()
			if recovered == nil {
				t.Fatal("expected panic to propagate")
			}

			spans := exporter.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("got %d spans, want 1", len(spans))
			}
			if spans[0].Status.Code != tc.wantStatus {
				t.Errorf("Status.Code = %v, want %v", spans[0].Status.Code, tc.wantStatus)
			}
			if spans[0].Status.Description != tc.wantDesc {
				t.Errorf("Status.Description = %q, want %q", spans[0].Status.Description, tc.wantDesc)
			}
			if got := attributesToMap(spans[0].Attributes)[semconv.ErrorTypeKey]; got != tc.wantErrType {
				t.Errorf("error.type = %q, want %q", got, tc.wantErrType)
			}
		})
	}
}

func TestInstrumentGenerateContent_LegacyNilAndPostEnd(t *testing.T) {
	first := &model.LLMResponse{Content: genai.NewContentFromText("first", genai.RoleModel)}
	second := &model.LLMResponse{Content: genai.NewContentFromText("second", genai.RoleModel)}
	boom := errors.New("boom")

	for _, tc := range []struct {
		name        string
		steps       []modelStep
		wantYielded int
		wantChoices int
		wantStatus  codes.Code
	}{
		{
			name:        "skips nil response without panicking",
			steps:       []modelStep{{}, {resp: first}},
			wantYielded: 2,
			wantChoices: 1,
		},
		{
			name:        "skips response after span ended",
			steps:       []modelStep{{resp: first}, {resp: second}},
			wantYielded: 2,
			wantChoices: 1,
		},
		{
			name:        "nil response with error still ends span",
			steps:       []modelStep{{err: boom}},
			wantYielded: 1,
			wantChoices: 0,
			wantStatus:  codes.Error,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_36"})
			spans := setupTestTracer(t)
			logs := &inMemoryExporter{}
			OverrideLoggerForTesting(t, sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(logs))))

			call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					for _, s := range tc.steps {
						if !yield(s.resp, s.err) {
							return
						}
					}
				}
			}
			params := GenerateContentParams{ModelName: "m", Request: &model.LLMRequest{}, Stream: true}
			yielded := 0
			for range InstrumentGenerateContent(t.Context(), params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) { //nolint:errcheck // test yields boom error on purpose
				yielded++
			}

			if yielded != tc.wantYielded {
				t.Errorf("yielded %d items, want %d", yielded, tc.wantYielded)
			}
			gotSpans := spans.GetSpans()
			if len(gotSpans) != 1 {
				t.Fatalf("got %d spans, want 1", len(gotSpans))
			}
			if gotSpans[0].Status.Code != tc.wantStatus {
				t.Errorf("status = %v, want %v", gotSpans[0].Status.Code, tc.wantStatus)
			}
			choices := 0
			for _, rec := range logs.records {
				if rec.EventName() == choiceEventName {
					choices++
				}
			}
			if choices != tc.wantChoices {
				t.Errorf("got %d %s log records, want %d", choices, choiceEventName, tc.wantChoices)
			}
		})
	}
}
