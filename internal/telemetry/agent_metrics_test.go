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
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace/noop"
	"google.golang.org/genai"

	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/telemetry/metrics"
	"google.golang.org/adk/v2/internal/telemetry/tooltype"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

func setupTestMeter(t *testing.T) *sdkmetric.ManualReader {
	t.Helper()
	reader := sdkmetric.NewManualReader()
	OverrideMeterForTesting(t, sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader)))
	return reader
}

type metricPoint struct {
	Attrs map[attribute.Key]string
	Value float64
	Count uint64
}

func collectMetrics(t *testing.T, reader *sdkmetric.ManualReader) map[string][]metricPoint {
	t.Helper()
	var rm metricdata.ResourceMetrics
	if err := reader.Collect(context.WithoutCancel(t.Context()), &rm); err != nil {
		t.Fatal(err)
	}
	out := map[string][]metricPoint{}
	for _, sm := range rm.ScopeMetrics {
		for _, m := range sm.Metrics {
			switch d := m.Data.(type) {
			case metricdata.Histogram[float64]:
				for _, p := range d.DataPoints {
					out[m.Name] = append(out[m.Name], metricPoint{attributesToMap(p.Attributes.ToSlice()), p.Sum, p.Count})
				}
			case metricdata.Histogram[int64]:
				for _, p := range d.DataPoints {
					out[m.Name] = append(out[m.Name], metricPoint{attributesToMap(p.Attributes.ToSlice()), float64(p.Sum), p.Count})
				}
			case metricdata.Sum[int64]:
				for _, p := range d.DataPoints {
					out[m.Name] = append(out[m.Name], metricPoint{attributesToMap(p.Attributes.ToSlice()), float64(p.Value), 0})
				}
			default:
				t.Fatalf("%s: unexpected data type %T", m.Name, m.Data)
			}
		}
	}
	return out
}

type stubTool struct {
	typ tooltype.Type
}

func (s stubTool) GenAIToolType() tooltype.Type { return s.typ }

type customMetricErr struct{}

func (customMetricErr) Error() string { return "custom failure" }

func TestExecuteToolDuration(t *testing.T) {
	tests := []struct {
		name      string
		schema    string
		params    StartExecuteToolSpanParams
		resultErr error
		wantAttrs map[attribute.Key]string
		wantCode  codes.Code
	}{
		{
			name:   "function tool success",
			schema: "otel_semconv_1_44",
			params: StartExecuteToolSpanParams{
				ToolName:  "get_weather",
				AgentName: "weather_agent",
				Tool:      stubTool{tooltype.Function},
			},
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIToolNameKey:  "get_weather",
				semconv.GenAIAgentNameKey: "weather_agent",
				semconv.GenAIToolTypeKey:  "function",
			},
			wantCode: codes.Unset,
		},
		{
			name:   "extension tool with custom error",
			schema: "otel_semconv_1_44",
			params: StartExecuteToolSpanParams{
				ToolName:  "query_bq",
				AgentName: "analyst",
				Tool:      stubTool{tooltype.Extension},
			},
			resultErr: customMetricErr{},
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIToolNameKey:  "query_bq",
				semconv.GenAIAgentNameKey: "analyst",
				semconv.GenAIToolTypeKey:  "extension",
				semconv.ErrorTypeKey:      "google.golang.org/adk/v2/internal/telemetry.customMetricErr",
			},
			wantCode: codes.Error,
		},
		{
			name:   "datastore tool with API error",
			schema: "otel_semconv_1_44",
			params: StartExecuteToolSpanParams{
				ToolName:  "load_memory",
				AgentName: "helper",
				Tool:      stubTool{tooltype.Datastore},
			},
			resultErr: fmt.Errorf("lookup: %w", genai.APIError{Code: 503}),
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIToolNameKey:  "load_memory",
				semconv.GenAIAgentNameKey: "helper",
				semconv.GenAIToolTypeKey:  "datastore",
				semconv.ErrorTypeKey:      "503",
			},
			wantCode: codes.Error,
		},
		{
			name:   "canceled is not an error",
			schema: "otel_semconv_1_44",
			params: StartExecuteToolSpanParams{
				ToolName:  "slow_tool",
				AgentName: "helper",
				Tool:      stubTool{tooltype.Function},
			},
			resultErr: fmt.Errorf("aborted: %w", context.Canceled),
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIToolNameKey:  "slow_tool",
				semconv.GenAIAgentNameKey: "helper",
				semconv.GenAIToolTypeKey:  "function",
			},
			wantCode: codes.Unset,
		},
		{
			name:   "unknown tool type and empty agent omitted",
			schema: "otel_semconv_1_44",
			params: StartExecuteToolSpanParams{
				ToolName: "custom_tool",
				Tool:     struct{}{},
			},
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIToolNameKey: "custom_tool",
			},
			wantCode: codes.Unset,
		},
		{
			name:   "recorded under legacy schema too",
			schema: otelSemconv136,
			params: StartExecuteToolSpanParams{
				ToolName:  "legacy_tool",
				AgentName: "legacy_agent",
				Tool:      stubTool{tooltype.Function},
			},
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIToolNameKey:  "legacy_tool",
				semconv.GenAIAgentNameKey: "legacy_agent",
				semconv.GenAIToolTypeKey:  "function",
			},
			wantCode: codes.Unset,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: tc.schema})
			spans := setupTestTracer(t)
			reader := setupTestMeter(t)

			_, span := StartExecuteToolSpan(t.Context(), tc.params)
			TraceToolResult(span, TraceToolResultParams{Error: tc.resultErr})
			span.End()
			// Second End must be a no-op so metrics are not double recorded.
			span.End()

			gotSpans := spans.GetSpans()
			if len(gotSpans) != 1 {
				t.Fatalf("got %d spans, want 1", len(gotSpans))
			}
			if gotSpans[0].Status.Code != tc.wantCode {
				t.Errorf("span status = %v, want %v", gotSpans[0].Status.Code, tc.wantCode)
			}
			spanAttrs := attributesToMap(gotSpans[0].Attributes)
			if tc.schema != otelSemconv136 {
				if got := spanAttrs[semconv.GenAIAgentNameKey]; got != tc.params.AgentName {
					t.Errorf("span gen_ai.agent.name = %q, want %q", got, tc.params.AgentName)
				}
				if got, want := spanAttrs[semconv.GenAIToolTypeKey], string(tooltype.Resolve(tc.params.Tool)); got != want {
					t.Errorf("span gen_ai.tool.type = %q, want %q", got, want)
				}
			} else {
				if _, ok := spanAttrs[semconv.GenAIAgentNameKey]; ok {
					t.Errorf("legacy span unexpectedly set gen_ai.agent.name")
				}
				if _, ok := spanAttrs[semconv.GenAIToolTypeKey]; ok {
					t.Errorf("legacy span unexpectedly set gen_ai.tool.type")
				}
			}

			pts := collectMetrics(t, reader)["gen_ai.execute_tool.duration"]
			if len(pts) != 1 {
				t.Fatalf("got %d datapoints, want 1", len(pts))
			}
			if pts[0].Count != 1 {
				t.Errorf("count = %d, want 1", pts[0].Count)
			}
			if diff := cmp.Diff(tc.wantAttrs, pts[0].Attrs); diff != "" {
				t.Errorf("attributes mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestExecuteToolDuration_NoopTracerUsesPlatformClock(t *testing.T) {
	OverrideTracerForTesting(t, noop.NewTracerProvider())
	reader := setupTestMeter(t)

	now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
	ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return now })
	_, span := StartExecuteToolSpan(ctx, StartExecuteToolSpanParams{ToolName: "clock_tool"})
	TraceToolResult(span, TraceToolResultParams{Error: customMetricErr{}})
	now = now.Add(250 * time.Millisecond)
	span.End()

	pts := collectMetrics(t, reader)["gen_ai.execute_tool.duration"]
	if len(pts) != 1 || pts[0].Value != 0.25 || pts[0].Attrs[semconv.ErrorTypeKey] != "google.golang.org/adk/v2/internal/telemetry.customMetricErr" {
		t.Fatalf("gen_ai.execute_tool.duration = %+v, want single point with value 0.25 and error.type=customMetricErr", pts)
	}
}

func TestMergedToolCallsEmitsNoToolDuration(t *testing.T) {
	setupTestTracer(t)
	reader := setupTestMeter(t)

	_, span := StartTrace(t.Context(), "execute_tool (merged)")
	TraceMergedToolCallsResult(span, nil, nil)
	span.End()

	if pts := collectMetrics(t, reader)["gen_ai.execute_tool.duration"]; len(pts) != 0 {
		t.Errorf("merged span recorded gen_ai.execute_tool.duration = %+v, want none", pts)
	}
}

func TestInstrumentAgent_MetricsAndCallCounts(t *testing.T) {
	t.Run("llm agent counts own inference and concurrent tool calls", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
		spans := setupTestTracer(t)
		reader := setupTestMeter(t)

		a := &fakeAgent{
			State: agentinternal.State{
				AgentType: agentinternal.TypeLLMAgent,
			},
			name: "planner",
		}
		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}

		run := func(ctx context.Context, yield func(*session.Event, error) bool) {
			// Two inference calls: one succeeds, one fails.
			for _, stepErr := range []error{nil, errors.New("boom")} {
				for _, err := range InstrumentGenerateContent(ctx, GenerateContentParams{ModelName: "gemini-2.5-flash"}, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, func(context.Context) iter.Seq2[*model.LLMResponse, error] {
					return func(y func(*model.LLMResponse, error) bool) {
						if stepErr != nil {
							y(nil, stepErr)
							return
						}
						y(&model.LLMResponse{FinishReason: genai.FinishReasonStop}, nil)
					}
				}) {
					if !errors.Is(err, stepErr) {
						t.Errorf("InstrumentGenerateContent() error = %v, want %v", err, stepErr)
					}
				}
			}
			// Three concurrent tool calls under the same agent context.
			var wg sync.WaitGroup
			for i := range 3 {
				wg.Go(func() {
					_, toolSpan := StartExecuteToolSpan(ctx, StartExecuteToolSpanParams{
						ToolName:  fmt.Sprintf("t%d", i),
						AgentName: "planner",
					})
					toolSpan.End()
				})
			}
			wg.Wait()
			yield(&session.Event{}, nil)
		}

		for _, err := range InstrumentAgent(t.Context(), ictx, a, run) {
			if err != nil {
				t.Fatalf("InstrumentAgent() error = %v", err)
			}
		}

		if len(spans.GetSpans()) == 0 {
			t.Fatal("expected recorded spans")
		}

		got := collectMetrics(t, reader)
		wantAttrs := map[attribute.Key]string{
			semconv.GenAIOperationNameKey: "invoke_agent",
			semconv.GenAIAgentNameKey:     "planner",
		}
		if pts := got["gen_ai.invoke_agent.duration"]; len(pts) != 1 {
			t.Fatalf("invoke_agent.duration points = %d, want 1", len(pts))
		} else if diff := cmp.Diff(wantAttrs, pts[0].Attrs); diff != "" {
			t.Errorf("invoke_agent.duration attrs mismatch (-want +got):\n%s", diff)
		}
		if pts := got["gen_ai.invoke_agent.inference_calls"]; len(pts) != 1 || pts[0].Count != 1 || pts[0].Value != 2 {
			t.Errorf("invoke_agent.inference_calls = %+v, want single sample with value 2", pts)
		} else if diff := cmp.Diff(wantAttrs, pts[0].Attrs); diff != "" {
			t.Errorf("invoke_agent.inference_calls attrs mismatch (-want +got):\n%s", diff)
		}
		if pts := got["gen_ai.invoke_agent.tool_calls"]; len(pts) != 1 || pts[0].Count != 1 || pts[0].Value != 3 {
			t.Errorf("invoke_agent.tool_calls = %+v, want single sample with value 3", pts)
		} else if diff := cmp.Diff(wantAttrs, pts[0].Attrs); diff != "" {
			t.Errorf("invoke_agent.tool_calls attrs mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("zero counts emitted for llm agent making no calls", func(t *testing.T) {
		setupTestTracer(t)
		reader := setupTestMeter(t)

		a := &fakeAgent{
			State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent},
			name:  "short_circuited",
		}
		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		for _, err := range InstrumentAgent(t.Context(), ictx, a, func(_ context.Context, yield func(*session.Event, error) bool) {
			yield(&session.Event{}, nil)
		}) {
			if err != nil {
				t.Fatalf("InstrumentAgent() error = %v", err)
			}
		}

		got := collectMetrics(t, reader)
		if pts := got["gen_ai.invoke_agent.inference_calls"]; len(pts) != 1 || pts[0].Count != 1 || pts[0].Value != 0 {
			t.Errorf("invoke_agent.inference_calls = %+v, want single sample with value 0", pts)
		}
		if pts := got["gen_ai.invoke_agent.tool_calls"]; len(pts) != 1 || pts[0].Count != 1 || pts[0].Value != 0 {
			t.Errorf("invoke_agent.tool_calls = %+v, want single sample with value 0", pts)
		}
	})

	t.Run("pure delegating agents omit call count metrics", func(t *testing.T) {
		for _, typ := range []agentinternal.Type{
			agentinternal.TypeSequentialAgent,
			agentinternal.TypeLoopAgent,
			agentinternal.TypeParallelAgent,
			agentinternal.TypeRemoteAgent,
		} {
			t.Run(string(typ), func(t *testing.T) {
				setupTestTracer(t)
				reader := setupTestMeter(t)

				a := &fakeAgent{State: agentinternal.State{AgentType: typ}, name: "orchestrator"}
				ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
				for _, err := range InstrumentAgent(t.Context(), ictx, a, func(_ context.Context, yield func(*session.Event, error) bool) {
					yield(&session.Event{}, nil)
				}) {
					if err != nil {
						t.Fatalf("InstrumentAgent() error = %v", err)
					}
				}

				got := collectMetrics(t, reader)
				wantDur := map[attribute.Key]string{
					semconv.GenAIOperationNameKey: "invoke_agent",
					semconv.GenAIAgentNameKey:     "orchestrator",
				}
				if pts := got["gen_ai.invoke_agent.duration"]; len(pts) != 1 {
					t.Fatalf("invoke_agent.duration points = %d, want 1", len(pts))
				} else if diff := cmp.Diff(wantDur, pts[0].Attrs); diff != "" {
					t.Errorf("invoke_agent.duration attrs mismatch (-want +got):\n%s", diff)
				}
				if pts := got["gen_ai.invoke_agent.inference_calls"]; len(pts) != 0 {
					t.Errorf("invoke_agent.inference_calls = %+v, want none", pts)
				}
				if pts := got["gen_ai.invoke_agent.tool_calls"]; len(pts) != 0 {
					t.Errorf("invoke_agent.tool_calls = %+v, want none", pts)
				}
			})
		}
	})

	t.Run("exclusive attribution across nested agent and nested workflow", func(t *testing.T) {
		setupTestTracer(t)
		reader := setupTestMeter(t)

		parent := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "parent"}
		child := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "child"}
		wf := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "sub_wf"}
		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}

		drain := func(seq iter.Seq2[*session.Event, error]) {
			t.Helper()
			for _, err := range seq {
				if err != nil {
					t.Fatalf("unexpected error = %v", err)
				}
			}
		}

		drain(InstrumentAgent(t.Context(), ictx, parent, func(ctx context.Context, _ func(*session.Event, error) bool) {
			// Parent makes 1 tool call, inside which child runs and makes 1 inference + 1 tool call.
			toolCtx, toolSpan := StartExecuteToolSpan(ctx, StartExecuteToolSpanParams{ToolName: "child", AgentName: "parent"})
			drain(InstrumentAgent(toolCtx, ictx, child, func(childCtx context.Context, _ func(*session.Event, error) bool) {
				metrics.CountInferenceCall(childCtx)
				_, childToolSpan := StartExecuteToolSpan(childCtx, StartExecuteToolSpanParams{ToolName: "leaf", AgentName: "child"})
				childToolSpan.End()
			}))
			toolSpan.End()

			// A nested workflow clears the parent agent scope.
			drain(InstrumentAgent(ctx, ictx, wf, func(wfCtx context.Context, _ func(*session.Event, error) bool) {
				metrics.CountInferenceCall(wfCtx)
			}))
		}))

		got := collectMetrics(t, reader)
		infByAgent := map[string]float64{}
		for _, p := range got["gen_ai.invoke_agent.inference_calls"] {
			if p.Count != 1 {
				t.Errorf("inference_calls count for %q = %d, want 1", p.Attrs[semconv.GenAIAgentNameKey], p.Count)
			}
			infByAgent[p.Attrs[semconv.GenAIAgentNameKey]] = p.Value
		}
		if diff := cmp.Diff(map[string]float64{"parent": 0, "child": 1}, infByAgent); diff != "" {
			t.Errorf("inference_calls by agent mismatch (-want +got):\n%s", diff)
		}
		toolByAgent := map[string]float64{}
		for _, p := range got["gen_ai.invoke_agent.tool_calls"] {
			if p.Count != 1 {
				t.Errorf("tool_calls count for %q = %d, want 1", p.Attrs[semconv.GenAIAgentNameKey], p.Count)
			}
			toolByAgent[p.Attrs[semconv.GenAIAgentNameKey]] = p.Value
		}
		if diff := cmp.Diff(map[string]float64{"parent": 1, "child": 1}, toolByAgent); diff != "" {
			t.Errorf("tool_calls by agent mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("error, cancel, and panic handling", func(t *testing.T) {
		for _, tc := range []struct {
			name            string
			run             func(context.Context, func(*session.Event, error) bool)
			callerPanics    bool
			panics          bool
			wantYieldedErrs []error
			wantErr         string
			wantCode        codes.Code
			wantDesc        string
		}{
			{
				name: "first error wins even if followed by event",
				run: func(ctx context.Context, yield func(*session.Event, error) bool) {
					metrics.CountToolCall(ctx)
					if yield(nil, customMetricErr{}) {
						yield(&session.Event{}, nil)
					}
				},
				wantYieldedErrs: []error{customMetricErr{}, nil},
				wantErr:         "google.golang.org/adk/v2/internal/telemetry.customMetricErr",
				wantCode:        codes.Error,
			},
			{
				name: "cancel followed by real error records the real error",
				run: func(_ context.Context, yield func(*session.Event, error) bool) {
					if yield(nil, context.Canceled) {
						yield(nil, customMetricErr{})
					}
				},
				wantYieldedErrs: []error{context.Canceled, customMetricErr{}},
				wantErr:         "google.golang.org/adk/v2/internal/telemetry.customMetricErr",
				wantCode:        codes.Error,
			},
			{
				name: "cancel is not an error",
				run: func(_ context.Context, yield func(*session.Event, error) bool) {
					yield(nil, fmt.Errorf("aborted: %w", context.Canceled))
				},
				wantYieldedErrs: []error{context.Canceled},
				wantErr:         "",
				wantCode:        codes.Unset,
			},
			{
				name: "panic records error and flushes counts",
				run: func(ctx context.Context, _ func(*session.Event, error) bool) {
					metrics.CountToolCall(ctx)
					panic("agent exploded")
				},
				panics:   true,
				wantErr:  "*errors.errorString",
				wantCode: codes.Error,
				wantDesc: errAgentPanicked.Error(),
			},
			{
				name: "caller panic flushes counts without error",
				run: func(ctx context.Context, yield func(*session.Event, error) bool) {
					metrics.CountToolCall(ctx)
					yield(&session.Event{}, nil)
				},
				callerPanics:    true,
				panics:          true,
				wantYieldedErrs: []error{nil},
				wantErr:         "",
				wantCode:        codes.Unset,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
				spans := setupTestTracer(t)
				reader := setupTestMeter(t)

				a := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "worker"}
				ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
				var recovered any
				var gotYieldedErrs []error
				func() {
					defer func() { recovered = recover() }()
					for _, err := range InstrumentAgent(t.Context(), ictx, a, tc.run) {
						gotYieldedErrs = append(gotYieldedErrs, err)
						if tc.callerPanics {
							panic("caller exploded")
						}
					}
				}()
				if (recovered != nil) != tc.panics {
					t.Fatalf("panicked = %v, want %v", recovered != nil, tc.panics)
				}
				if len(gotYieldedErrs) != len(tc.wantYieldedErrs) {
					t.Fatalf("yielded %d items (%v), want %d", len(gotYieldedErrs), gotYieldedErrs, len(tc.wantYieldedErrs))
				}
				for i, wantErr := range tc.wantYieldedErrs {
					if !errors.Is(gotYieldedErrs[i], wantErr) {
						t.Errorf("yielded[%d] err = %v, want errors.Is(_, %v)", i, gotYieldedErrs[i], wantErr)
					}
				}

				gotSpans := spans.GetSpans()
				if len(gotSpans) != 1 {
					t.Fatalf("got %d spans, want 1", len(gotSpans))
				}
				if gotSpans[0].Status.Code != tc.wantCode {
					t.Errorf("span status = %v, want %v", gotSpans[0].Status.Code, tc.wantCode)
				}
				got := collectMetrics(t, reader)
				pts := got["gen_ai.invoke_agent.duration"]
				if len(pts) != 1 {
					t.Fatalf("got %d duration datapoints, want 1", len(pts))
				}
				if pts[0].Attrs[semconv.ErrorTypeKey] != tc.wantErr {
					t.Errorf("error.type = %q, want %q", pts[0].Attrs[semconv.ErrorTypeKey], tc.wantErr)
				}
				if tc.panics {
					if gotSpans[0].Status.Description != tc.wantDesc {
						t.Errorf("span status description = %q, want %q", gotSpans[0].Status.Description, tc.wantDesc)
					}
					if tcPts := got["gen_ai.invoke_agent.tool_calls"]; len(tcPts) != 1 || tcPts[0].Value != 1 {
						t.Errorf("tool_calls after panic = %+v, want 1", tcPts)
					}
				}
			})
		}
	})

	t.Run("early consumer stop is not an error", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
		spans := setupTestTracer(t)
		reader := setupTestMeter(t)

		a := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "early"}
		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		for _, err := range InstrumentAgent(t.Context(), ictx, a, func(_ context.Context, yield func(*session.Event, error) bool) {
			if yield(&session.Event{}, nil) {
				yield(&session.Event{}, nil)
			}
		}) {
			if err != nil {
				t.Fatalf("InstrumentAgent() error = %v", err)
			}
			break
		}

		gotSpans := spans.GetSpans()
		if len(gotSpans) != 1 || gotSpans[0].Status.Code != codes.Unset {
			t.Fatalf("spans = %+v, want 1 unset span", gotSpans)
		}
		pts := collectMetrics(t, reader)["gen_ai.invoke_agent.duration"]
		if len(pts) != 1 || pts[0].Attrs[semconv.ErrorTypeKey] != "" {
			t.Errorf("invoke_agent.duration = %+v, want single point without error.type", pts)
		}
	})

	t.Run("workflow agent panic records workflow panic description", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
		spans := setupTestTracer(t)
		reader := setupTestMeter(t)

		wf := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "wf"}
		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		var recovered any
		func() {
			defer func() { recovered = recover() }()
			for range InstrumentAgent(t.Context(), ictx, wf, func(context.Context, func(*session.Event, error) bool) { //nolint:errcheck // test panics
				panic("wf exploded")
			}) {
			}
		}()
		if recovered == nil {
			t.Fatal("expected panic")
		}
		gotSpans := spans.GetSpans()
		if len(gotSpans) != 1 || gotSpans[0].Status.Description != ErrWorkflowPanicked.Error() {
			t.Fatalf("spans = %+v, want status description %q", gotSpans, ErrWorkflowPanicked.Error())
		}
		pts := collectMetrics(t, reader)["gen_ai.invoke_workflow.duration"]
		if len(pts) != 1 || pts[0].Attrs[semconv.ErrorTypeKey] != "*errors.errorString" {
			t.Errorf("invoke_workflow.duration = %+v, want error.type=*errors.errorString", pts)
		}
	})

	t.Run("double End and double error on agent and workflow spans", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
		spans := setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		a := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "a"}
		_, aSpan := startAgentSpan(t.Context(), ictx, a)
		aSpan.RecordError(context.Canceled)
		aSpan.RecordError(customMetricErr{})
		aSpan.RecordError(genai.APIError{Code: 500})
		aSpan.End()
		aSpan.End()

		_, wSpan := startInvokeWorkflowSpan(t.Context(), "w", "s1")
		wSpan.RecordError(context.Canceled)
		wSpan.RecordError(customMetricErr{})
		wSpan.RecordError(genai.APIError{Code: 500})
		wSpan.End()
		wSpan.End()

		const wantErrType = "google.golang.org/adk/v2/internal/telemetry.customMetricErr"
		for _, sp := range spans.GetSpans() {
			if got := attributesToMap(sp.Attributes)[semconv.ErrorTypeKey]; got != wantErrType {
				t.Errorf("span %q error.type = %q, want %q", sp.Name, got, wantErrType)
			}
		}

		got := collectMetrics(t, reader)
		if pts := got["gen_ai.invoke_agent.duration"]; len(pts) != 1 || pts[0].Count != 1 || pts[0].Attrs[semconv.ErrorTypeKey] != wantErrType {
			t.Errorf("invoke_agent.duration = %+v, want count=1 with first error type", pts)
		}
		if pts := got["gen_ai.invoke_workflow.duration"]; len(pts) != 1 || pts[0].Count != 1 || pts[0].Attrs[semconv.ErrorTypeKey] != wantErrType {
			t.Errorf("invoke_workflow.duration = %+v, want count=1 with first error type", pts)
		}
	})
}

func TestInvokeWorkflowDuration(t *testing.T) {
	t.Run("root and nested workflow under default schema", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
		setupTestTracer(t)
		reader := setupTestMeter(t)

		root := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "outer"}
		child := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "inner"}
		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}

		for _, err := range InstrumentInvocation(t.Context(), root, "s1", func(ctx context.Context) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {
				// Root workflow running inside the runner's invocation span must NOT emit a duplicate metric.
				for _, err := range InstrumentAgent(ctx, ictx, root, func(rootCtx context.Context, _ func(*session.Event, error) bool) {
					for range InstrumentAgent(rootCtx, ictx, child, func(_ context.Context, yield func(*session.Event, error) bool) { //nolint:errcheck // child intentionally yields customMetricErr
						yield(nil, customMetricErr{})
					}) {
					}
				}) {
					if err != nil {
						t.Fatalf("root InstrumentAgent() error = %v", err)
					}
				}
			}
		}) {
			if err != nil {
				t.Fatalf("InstrumentInvocation() error = %v", err)
			}
		}

		pts := collectMetrics(t, reader)["gen_ai.invoke_workflow.duration"]
		if len(pts) != 2 {
			t.Fatalf("got %d workflow duration datapoints, want 2: %+v", len(pts), pts)
		}
		byName := map[string]map[attribute.Key]string{}
		for _, p := range pts {
			byName[p.Attrs[genAIWorkflowName]] = p.Attrs
		}
		wantOuter := map[attribute.Key]string{
			semconv.GenAIOperationNameKey: invokeWorkflowOperationName,
			genAIWorkflowName:             "outer",
		}
		wantInner := map[attribute.Key]string{
			semconv.GenAIOperationNameKey: invokeWorkflowOperationName,
			genAIWorkflowName:             "inner",
			genAIWorkflowNested:           "true",
			semconv.ErrorTypeKey:          "google.golang.org/adk/v2/internal/telemetry.customMetricErr",
		}
		if diff := cmp.Diff(wantOuter, byName["outer"]); diff != "" {
			t.Errorf("outer attrs mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(wantInner, byName["inner"]); diff != "" {
			t.Errorf("inner attrs mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("legacy non-workflow runner emits no workflow duration", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: otelSemconv136})
		setupTestTracer(t)
		reader := setupTestMeter(t)

		for _, err := range InstrumentInvocation(t.Context(), testAgent{}, "s1", func(context.Context) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) { yield(&session.Event{}, nil) }
		}) {
			if err != nil {
				t.Fatalf("InstrumentInvocation() error = %v", err)
			}
		}

		if pts := collectMetrics(t, reader)["gen_ai.invoke_workflow.duration"]; len(pts) != 0 {
			t.Errorf("legacy non-workflow invocation recorded %+v, want none", pts)
		}
	})

	t.Run("nested workflow under legacy schema omits nested attribute", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: otelSemconv136})
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ctx, outer := startInvokeWorkflowSpan(t.Context(), "outer", "s1")
		_, inner := startInvokeWorkflowSpan(ctx, "inner", "s1")
		inner.End()
		outer.End()

		pts := collectMetrics(t, reader)["gen_ai.invoke_workflow.duration"]
		if len(pts) != 2 {
			t.Fatalf("got %d datapoints, want 2", len(pts))
		}
		for _, p := range pts {
			if _, ok := p.Attrs[genAIWorkflowNested]; ok {
				t.Errorf("legacy workflow duration unexpectedly set gen_ai.workflow.nested: %+v", p.Attrs)
			}
		}
	})

	t.Run("cancel and panic on InstrumentInvocation", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
		setupTestTracer(t)
		reader := setupTestMeter(t)

		// Canceled invocation emits no error.type.
		for range InstrumentInvocation(t.Context(), testAgent{}, "s1", func(context.Context) iter.Seq2[*session.Event, error] { //nolint:errcheck // test yields context.Canceled
			return func(yield func(*session.Event, error) bool) { yield(nil, context.Canceled) }
		}) {
		}
		pts := collectMetrics(t, reader)["gen_ai.invoke_workflow.duration"]
		if len(pts) != 1 {
			t.Fatalf("got %d datapoints after cancel, want 1", len(pts))
		}
		if _, ok := pts[0].Attrs[semconv.ErrorTypeKey]; ok {
			t.Errorf("canceled workflow recorded error.type = %q", pts[0].Attrs[semconv.ErrorTypeKey])
		}

		// A real error yielded after cancellation is still recorded.
		reader = setupTestMeter(t)
		for range InstrumentInvocation(t.Context(), testAgent{}, "s1", func(context.Context) iter.Seq2[*session.Event, error] { //nolint:errcheck // test yields errors
			return func(yield func(*session.Event, error) bool) {
				if yield(nil, context.Canceled) {
					yield(nil, customMetricErr{})
				}
			}
		}) {
		}
		pts = collectMetrics(t, reader)["gen_ai.invoke_workflow.duration"]
		if len(pts) != 1 || pts[0].Attrs[semconv.ErrorTypeKey] != "google.golang.org/adk/v2/internal/telemetry.customMetricErr" {
			t.Errorf("workflow error after cancel = %+v, want customMetricErr", pts)
		}

		// Panicking invocation records error.type and duration.
		reader = setupTestMeter(t)
		var recovered any
		func() {
			defer func() { recovered = recover() }()
			for range InstrumentInvocation(t.Context(), testAgent{}, "s1", func(context.Context) iter.Seq2[*session.Event, error] { //nolint:errcheck // test panics
				return func(func(*session.Event, error) bool) { panic("boom") }
			}) {
			}
		}()
		if recovered == nil {
			t.Fatal("expected panic")
		}
		pts = collectMetrics(t, reader)["gen_ai.invoke_workflow.duration"]
		if len(pts) != 1 || pts[0].Attrs[semconv.ErrorTypeKey] != "*errors.errorString" {
			t.Errorf("panicked workflow = %+v, want error.type=*errors.errorString", pts)
		}
	})

	t.Run("noop tracer uses platform clock for agent and workflow duration", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
		OverrideTracerForTesting(t, noop.NewTracerProvider())
		reader := setupTestMeter(t)

		now := time.Date(2026, 11, 26, 12, 0, 0, 0, time.UTC)
		ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return now })
		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		a := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "a"}

		for _, err := range InstrumentInvocation(ctx, a, "s1", func(invCtx context.Context) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {
				now = now.Add(100 * time.Millisecond)
				for _, err := range InstrumentAgent(invCtx, ictx, a, func(context.Context, func(*session.Event, error) bool) {
					now = now.Add(300 * time.Millisecond)
				}) {
					if err != nil {
						t.Fatalf("InstrumentAgent() error = %v", err)
					}
				}
				now = now.Add(200 * time.Millisecond)
			}
		}) {
			if err != nil {
				t.Fatalf("InstrumentInvocation() error = %v", err)
			}
		}

		got := collectMetrics(t, reader)
		if pts := got["gen_ai.invoke_agent.duration"]; len(pts) != 1 || pts[0].Value != 0.3 {
			t.Errorf("invoke_agent.duration = %+v, want 0.3", pts)
		}
		if pts := got["gen_ai.invoke_workflow.duration"]; len(pts) != 1 || pts[0].Value != 0.6 {
			t.Errorf("invoke_workflow.duration = %+v, want 0.6", pts)
		}
	})
}

type plainAgentLike struct {
	name string
}

func (p plainAgentLike) Name() string        { return p.name }
func (p plainAgentLike) Description() string { return "" }

func TestMetricSpanEdgeGuardsAndConcurrency(t *testing.T) {
	t.Run("non-internal AgentLike with empty name omits agent name and still emits call counts", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		_, aSpan := startAgentSpan(t.Context(), ictx, plainAgentLike{name: ""})
		aSpan.End()

		_, wSpan := startInvokeWorkflowSpan(t.Context(), "", "s1")
		wSpan.End()

		got := collectMetrics(t, reader)
		wantAgentAttrs := map[attribute.Key]string{semconv.GenAIOperationNameKey: "invoke_agent"}
		for _, name := range []string{
			"gen_ai.invoke_agent.duration",
			"gen_ai.invoke_agent.inference_calls",
			"gen_ai.invoke_agent.tool_calls",
		} {
			pts := got[name]
			if len(pts) != 1 {
				t.Fatalf("%s points = %d, want 1", name, len(pts))
			}
			if diff := cmp.Diff(wantAgentAttrs, pts[0].Attrs); diff != "" {
				t.Errorf("%s attrs mismatch (-want +got):\n%s", name, diff)
			}
		}

		wantWorkflowAttrs := map[attribute.Key]string{semconv.GenAIOperationNameKey: "invoke_workflow"}
		if pts := got["gen_ai.invoke_workflow.duration"]; len(pts) != 1 {
			t.Fatalf("invoke_workflow.duration points = %d, want 1", len(pts))
		} else if diff := cmp.Diff(wantWorkflowAttrs, pts[0].Attrs); diff != "" {
			t.Errorf("invoke_workflow.duration attrs mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("concurrent End and RecordError record each metric once without races", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44"})
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		_, toolSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{ToolName: "t", AgentName: "a"})
		_, agentSp := startAgentSpan(t.Context(), ictx, &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "a"})
		_, wfSpan := startInvokeWorkflowSpan(t.Context(), "w", "s1")

		var wg sync.WaitGroup
		for range 8 {
			wg.Go(func() {
				toolSpan.RecordError(customMetricErr{})
				toolSpan.End()
				agentSp.RecordError(customMetricErr{})
				agentSp.End()
				wfSpan.RecordError(customMetricErr{})
				wfSpan.End()
			})
		}
		wg.Wait()

		got := collectMetrics(t, reader)
		for _, name := range []string{
			"gen_ai.execute_tool.duration",
			"gen_ai.invoke_agent.duration",
			"gen_ai.invoke_agent.inference_calls",
			"gen_ai.invoke_agent.tool_calls",
			"gen_ai.invoke_workflow.duration",
		} {
			if pts := got[name]; len(pts) != 1 || pts[0].Count != 1 {
				t.Errorf("%s = %+v, want single datapoint with count=1", name, pts)
			}
		}
	})
}
