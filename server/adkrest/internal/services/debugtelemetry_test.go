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

package services

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"math"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/log"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/model"
)

func TestDebugTelemetryGetSpansBySessionID(t *testing.T) {
	ctx := t.Context()

	type testCase struct {
		name             string
		testSetup        func(ctx context.Context, tracer trace.Tracer, logger log.Logger)
		querySessionID   string
		wantSessionSpans []DebugSpan
	}

	tests := []testCase{
		{
			name: "root span with conversation id",
			testSetup: func(rootCtx context.Context, tracer trace.Tracer, logger log.Logger) {
				rootCtx, rootSpan := tracer.Start(rootCtx, "root-span", trace.WithAttributes(
					attribute.String(string(semconv.GenAIConversationIDKey), "session-1"),
				))
				defer rootSpan.End()

				childCtx, childSpan := tracer.Start(rootCtx, "child-span")
				childLog := log.Record{}
				childLog.SetBody(attribute.StringValue("child-log-body"))
				childLog.SetEventName("child-log-event")
				childLog.SetTimestamp(time.Now())
				logger.Emit(childCtx, childLog)
				childSpan.End()

				rootLog := log.Record{}
				rootLog.SetBody(attribute.StringValue("root-log-body"))
				rootLog.SetEventName("root-log-event")
				rootLog.SetTimestamp(time.Now())
				rootLog.AddAttributes(attribute.KeyValue{
					Key:   "gen_ai.input.messages",
					Value: attribute.SliceValue(attribute.MapValue(attribute.String("role", "user"))),
				})
				logger.Emit(rootCtx, rootLog)
			},
			querySessionID: "session-1",
			wantSessionSpans: []DebugSpan{
				{
					Name:         "root-span",
					ParentSpanID: trace.SpanID{}.String(),
					Attributes: map[string]any{
						string(semconv.GenAIConversationIDKey): "session-1",
					},
					Logs: []DebugLog{
						{
							Body:       "root-log-body",
							Attributes: map[string]any{"gen_ai.input.messages": []any{map[string]any{"role": "user"}}},
							EventName:  "root-log-event",
						},
					},
				},
				{
					Name:         "child-span",
					ParentSpanID: trace.SpanID{}.String(),
					Attributes:   map[string]any{},
					Logs: []DebugLog{
						{
							Body:      "child-log-body",
							EventName: "child-log-event",
						},
					},
				},
			},
		},
		{
			name: "child span with conversation id",
			testSetup: func(rootCtx context.Context, tracer trace.Tracer, logger log.Logger) {
				var rootSpan trace.Span
				rootCtx, rootSpan = tracer.Start(rootCtx, "root")
				childCtx, childSpan := tracer.Start(rootCtx, "child")
				_, secondChildSpan := tracer.Start(rootCtx, "child-2")
				_, thirdChildSpan := tracer.Start(childCtx, "grandchild", trace.WithAttributes(
					semconv.GenAIConversationID("test-session-id"),
				))
				thirdChildSpan.End()
				secondChildSpan.End()
				childSpan.End()
				rootSpan.End()

				// Create another trace with a different session ID (should not be returned).
				_, rootSpan3 := tracer.Start(t.Context(), "root-3", trace.WithAttributes(
					semconv.GenAIConversationID("test-session-id-1"),
				))
				rootSpan3.End()
			},
			querySessionID: "test-session-id",
			wantSessionSpans: []DebugSpan{
				{Name: "root", Attributes: map[string]any{}},
				{Name: "child", Attributes: map[string]any{}},
				{Name: "child-2", Attributes: map[string]any{}},
				{Name: "grandchild", Attributes: map[string]any{string(semconv.GenAIConversationIDKey): "test-session-id"}},
			},
		},
		{
			name: "multiple traces with same session id",
			testSetup: func(ctx context.Context, tracer trace.Tracer, logger log.Logger) {
				// Trace 1
				root1Ctx, root1Span := tracer.Start(ctx, "root-1", trace.WithAttributes(
					semconv.GenAIConversationID("session-1"),
				))
				_, child1 := tracer.Start(root1Ctx, "child-1")
				child1.End()
				root1Span.End()

				// Trace 2 (different trace ID, same session ID)
				// Session ID on child span
				root2Ctx, root2Span := tracer.Start(ctx, "root-2")
				_, child2 := tracer.Start(root2Ctx, "child-2", trace.WithAttributes(
					semconv.GenAIConversationID("session-1"),
				))
				child2.End()
				root2Span.End()
			},
			querySessionID: "session-1",
			wantSessionSpans: []DebugSpan{
				{Name: "root-1", Attributes: map[string]any{string(semconv.GenAIConversationIDKey): "session-1"}},
				{Name: "child-1", Attributes: map[string]any{}},
				{Name: "root-2", Attributes: map[string]any{}},
				{Name: "child-2", Attributes: map[string]any{string(semconv.GenAIConversationIDKey): "session-1"}},
			},
		},
		{
			name: "trace with spans with mixed session ids session-1",
			testSetup: func(ctx context.Context, tracer trace.Tracer, logger log.Logger) {
				rootCtx, rootSpan := tracer.Start(ctx, "mixed-root", trace.WithAttributes(
					semconv.GenAIConversationID("session-1"),
				))
				_, childSpan := tracer.Start(rootCtx, "mixed-child", trace.WithAttributes(
					semconv.GenAIConversationID("session-2"),
				))
				childSpan.End()
				rootSpan.End()
			},
			querySessionID: "session-1",
			wantSessionSpans: []DebugSpan{
				{Name: "mixed-root", Attributes: map[string]any{string(semconv.GenAIConversationIDKey): "session-1"}},
				{Name: "mixed-child", Attributes: map[string]any{string(semconv.GenAIConversationIDKey): "session-2"}},
			},
		},
		{
			name: "trace with spans with mixed session ids session-2",
			testSetup: func(ctx context.Context, tracer trace.Tracer, logger log.Logger) {
				rootCtx, rootSpan := tracer.Start(ctx, "mixed-root", trace.WithAttributes(
					semconv.GenAIConversationID("session-1"),
				))
				_, childSpan := tracer.Start(rootCtx, "mixed-child", trace.WithAttributes(
					semconv.GenAIConversationID("session-2"),
				))
				childSpan.End()
				rootSpan.End()
			},
			querySessionID: "session-2",
			wantSessionSpans: []DebugSpan{
				{Name: "mixed-root", Attributes: map[string]any{string(semconv.GenAIConversationIDKey): "session-1"}},
				{Name: "mixed-child", Attributes: map[string]any{string(semconv.GenAIConversationIDKey): "session-2"}},
			},
		},
		{
			name: "no matching session id",
			testSetup: func(ctx context.Context, tracer trace.Tracer, logger log.Logger) {
				_, rootSpan := tracer.Start(ctx, "root-1", trace.WithAttributes(
					attribute.String(string(semconv.GenAIConversationIDKey), "session-1"),
					attribute.String("gcp.vertex.agent.event_id", "event-1"),
				))
				rootSpan.End()
			},
			querySessionID:   "non-existent-session",
			wantSessionSpans: nil,
		},
		{
			name: "log without span",
			testSetup: func(ctx context.Context, tracer trace.Tracer, logger log.Logger) {
				var logRecord log.Record
				logRecord.SetBody(attribute.StringValue("test body"))
				logRecord.SetEventName("test_event")
				logRecord.SetTimestamp(time.Now())

				logger.Emit(ctx, logRecord)
			},
			querySessionID:   "session-1",
			wantSessionSpans: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			debugTelemetry, tp, lp := setup(t)

			if tt.testSetup != nil {
				tt.testSetup(ctx, tp.Tracer("test-tracer"), lp.Logger("test-logger"))
			}
			if err := tp.ForceFlush(ctx); err != nil {
				t.Fatalf("Failed to flush spans: %v", err)
			}
			if err := lp.ForceFlush(ctx); err != nil {
				t.Fatalf("Failed to flush logs: %v", err)
			}

			cmpOpts := []cmp.Option{
				cmpopts.IgnoreUnexported(attribute.Value{}),
				cmpopts.IgnoreFields(DebugSpan{}, "StartTime", "EndTime", "TraceID", "SpanID", "ParentSpanID"),
				cmpopts.IgnoreFields(DebugLog{}, "ObservedTimestamp", "TraceID", "SpanID"),
				cmpopts.SortSlices(compareDebugSpans),
				cmpopts.EquateEmpty(),
			}

			// Validate session spans
			gotSessionSpans := debugTelemetry.GetSpansBySessionID(tt.querySessionID)
			if diff := cmp.Diff(tt.wantSessionSpans, gotSessionSpans, cmpOpts...); diff != "" {
				t.Errorf("GetSpansBySessionID() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestDebugTelemetryGetSpansByEventID(t *testing.T) {
	ctx := t.Context()

	type testCase struct {
		name           string
		testSetup      func(ctx context.Context, tracer trace.Tracer, logger log.Logger)
		queryEventID   string
		wantEventSpans []DebugSpan
	}

	tests := []testCase{
		{
			name: "single span and log",
			testSetup: func(ctx context.Context, tracer trace.Tracer, logger log.Logger) {
				ctx, span := tracer.Start(ctx, "root-1", trace.WithAttributes(
					attribute.String("gcp.vertex.agent.event_id", "event-1"),
					attribute.String("genai.operation.name", "generate_content"),
				))
				defer span.End()

				var r log.Record
				r.SetBody(attribute.StringValue("test body"))
				r.SetEventName("test_event")
				r.SetTimestamp(time.Now())

				logger.Emit(ctx, r)
			},
			queryEventID: "event-1",
			wantEventSpans: []DebugSpan{
				{
					Name:         "root-1",
					ParentSpanID: trace.SpanID{}.String(),
					Attributes: map[string]any{
						"gcp.vertex.agent.event_id": "event-1",
						"genai.operation.name":      "generate_content",
					},
					Logs: []DebugLog{
						{
							Body:      "test body",
							EventName: "test_event",
						},
					},
				},
			},
		},
		{
			name: "multiple spans",
			testSetup: func(span1Ctx context.Context, tracer trace.Tracer, logger log.Logger) {
				span1Ctx, span1 := tracer.Start(span1Ctx, "root-1", trace.WithAttributes(
					attribute.String("gcp.vertex.agent.event_id", "event-1"),
					attribute.String("genai.operation.name", "generate_content"),
				))
				defer span1.End()

				_, span2 := tracer.Start(span1Ctx, "root-2", trace.WithAttributes(
					attribute.String("gcp.vertex.agent.event_id", "event-1"),
					attribute.String("genai.operation.name", "execute_tool"),
				))
				defer span2.End()
			},
			queryEventID: "event-1",
			wantEventSpans: []DebugSpan{
				{
					Name:         "root-1",
					ParentSpanID: trace.SpanID{}.String(),
					Attributes: map[string]any{
						"gcp.vertex.agent.event_id": "event-1",
						"genai.operation.name":      "generate_content",
					},
				},
				{
					Name:         "root-2",
					ParentSpanID: trace.SpanID{}.String(),
					Attributes: map[string]any{
						"gcp.vertex.agent.event_id": "event-1",
						"genai.operation.name":      "execute_tool",
					},
				},
			},
		},
		{
			name: "no matching span",
			testSetup: func(ctx context.Context, tracer trace.Tracer, logger log.Logger) {
				_, span := tracer.Start(ctx, "root-1", trace.WithAttributes(
					attribute.String("gcp.vertex.agent.event_id", "event-1"),
					attribute.String("genai.operation.name", "generate_content"),
				))
				span.End()
			},
			queryEventID:   "non-existent-event",
			wantEventSpans: nil,
		},
		{
			name: "log without span",
			testSetup: func(ctx context.Context, tracer trace.Tracer, logger log.Logger) {
				var r log.Record
				r.SetBody(attribute.StringValue("test body"))
				r.SetEventName("test_event")
				r.SetTimestamp(time.Now())

				logger.Emit(ctx, r)
			},
			queryEventID:   "event-1",
			wantEventSpans: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			debugTelemetry, tp, lp := setup(t)

			if tt.testSetup != nil {
				tt.testSetup(ctx, tp.Tracer("test-tracer"), lp.Logger("test-logger"))
			}
			if err := tp.ForceFlush(ctx); err != nil {
				t.Fatalf("Failed to flush spans: %v", err)
			}
			if err := lp.ForceFlush(ctx); err != nil {
				t.Fatalf("Failed to flush logs: %v", err)
			}

			cmpOpts := []cmp.Option{
				cmpopts.IgnoreUnexported(attribute.Value{}),
				cmpopts.IgnoreFields(DebugSpan{}, "StartTime", "EndTime", "ParentSpanID", "TraceID", "SpanID"),
				cmpopts.IgnoreFields(DebugLog{}, "ObservedTimestamp", "TraceID", "SpanID"),
				cmpopts.SortSlices(compareDebugSpans),
				cmpopts.EquateEmpty(),
			}

			// Validate event spans
			gotEventSpans := debugTelemetry.GetSpansByEventID(tt.queryEventID)
			if diff := cmp.Diff(tt.wantEventSpans, gotEventSpans, cmpOpts...); diff != "" {
				t.Errorf("GetSpansByEventID() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestDebugTelemetrySkipsUnsampledSpanLogs(t *testing.T) {
	t.Setenv("OTEL_TRACES_SAMPLER", "always_off")
	debugTelemetry, tp, lp := setup(t)

	emitSpanWithLog(t.Context(), "test", "session", "gen_ai.user.message",
		attribute.StringValue("hello"), tp, lp)

	if got := len(debugTelemetry.store.recordsBySpanID); got != 0 {
		t.Errorf("len(recordsBySpanID) = %d, want 0 for an unsampled span", got)
	}
}

func TestDebugTelemetryLRU(t *testing.T) {
	ctx := t.Context()

	debugTelemetry, tp, lp := setupWithConfig(t, &DebugTelemetryConfig{TraceCapacity: 2})
	tracer := tp.Tracer("test-tracer")

	// 1. Add Trace 1.
	_, span1 := tracer.Start(ctx, "root-1", trace.WithAttributes(
		semconv.GenAIConversationID("session-1"),
		attribute.String("gcp.vertex.agent.event_id", "event-1"),
	))
	span1.End()

	// 2. Add Trace 2.
	_, span2 := tracer.Start(ctx, "root-2", trace.WithAttributes(
		semconv.GenAIConversationID("session-2"),
		attribute.String("gcp.vertex.agent.event_id", "event-2"),
	))
	span2.End()

	_ = tp.ForceFlush(ctx)
	_ = lp.ForceFlush(ctx)

	// 3. Verify both traces are present.
	if gotSpans := len(debugTelemetry.GetSpansBySessionID("session-1")); gotSpans != 1 {
		t.Errorf("expected 1 span for session-1, got %d", gotSpans)
	}
	if gotSpans := len(debugTelemetry.GetSpansBySessionID("session-2")); gotSpans != 1 {
		t.Errorf("expected 1 span for session-2, got %d", gotSpans)
	}

	// 4. Access session-2 making it the most recently used.
	_ = debugTelemetry.GetSpansBySessionID("session-2")

	// 5. Add Trace 3 - should evict Trace 1 because it's the least recently used.
	_, span3 := tracer.Start(ctx, "root-3", trace.WithAttributes(
		semconv.GenAIConversationID("session-3"),
		attribute.String("gcp.vertex.agent.event_id", "event-3"),
	))
	span3.End()

	// 6. Verify Trace 1 is evicted, Trace 2 and 3 are present.
	if gotSpans := len(debugTelemetry.GetSpansBySessionID("session-1")); gotSpans != 0 {
		t.Errorf("expected 0 spans for session-1, got %d", gotSpans)
	}
	if gotSpans := len(debugTelemetry.GetSpansBySessionID("session-2")); gotSpans != 1 {
		t.Errorf("expected 1 span for session-2, got %d", gotSpans)
	}
	if gotSpans := len(debugTelemetry.GetSpansBySessionID("session-3")); gotSpans != 1 {
		t.Errorf("expected 1 span for session-3, got %d", gotSpans)
	}

	// 7. Verify Trace 1 spans are removed from event index.
	if gotSpans := len(debugTelemetry.GetSpansByEventID("event-1")); gotSpans != 0 {
		t.Errorf("expected 0 spans for event-1, got %d", gotSpans)
	}

	// 8. Access Trace 2 via GetSpansByEventID, making it the most recently used.
	_ = debugTelemetry.GetSpansByEventID("event-2")

	// 9. Add Trace 4 - should evict Trace 3 because it's the least recently used.
	_, span4 := tracer.Start(ctx, "root-4", trace.WithAttributes(
		semconv.GenAIConversationID("session-4"),
		attribute.String("gcp.vertex.agent.event_id", "event-4"),
	))
	span4.End()

	// 10. Verify Trace 3 is evicted, Trace 2 and 4 are present.
	if gotSpans := len(debugTelemetry.GetSpansBySessionID("session-2")); gotSpans != 1 {
		t.Errorf("expected 1 span for session-2, got %d", gotSpans)
	}
	if gotSpans := len(debugTelemetry.GetSpansBySessionID("session-4")); gotSpans != 1 {
		t.Errorf("expected 1 span for session-4, got %d", gotSpans)
	}
	if gotSpans := len(debugTelemetry.GetSpansBySessionID("session-3")); gotSpans != 0 {
		t.Errorf("expected 0 spans for session-3, got %d", gotSpans)
	}
}

func setupWithConfig(t *testing.T, cfg *DebugTelemetryConfig) (*DebugTelemetry, *sdktrace.TracerProvider, *sdklog.LoggerProvider) {
	debugTelemetry, err := NewDebugTelemetryWithConfig(cfg)
	if err != nil {
		t.Fatalf("Failed to create debug telemetry: %v", err)
	}
	tp := sdktrace.NewTracerProvider(
		sdktrace.WithSpanProcessor(debugTelemetry.SpanProcessor()),
	)
	lp := sdklog.NewLoggerProvider(sdklog.WithProcessor(debugTelemetry.LogProcessor()))

	return debugTelemetry, tp, lp
}

func setup(t *testing.T) (*DebugTelemetry, *sdktrace.TracerProvider, *sdklog.LoggerProvider) {
	return setupWithConfig(t, nil)
}

func compareDebugSpans(a, b DebugSpan) bool {
	if a.Name != b.Name {
		return a.Name < b.Name
	}
	if a.ParentSpanID != b.ParentSpanID {
		return a.ParentSpanID < b.ParentSpanID
	}
	for _, key := range []string{string(semconv.GenAIConversationIDKey), eventIDKey, "genai.operation.name"} {
		aValue, _ := a.Attributes[key].(string)
		bValue, _ := b.Attributes[key].(string)
		if aValue != bValue {
			return aValue < bValue
		}
	}
	return false
}

// TestConvertRecordsBuildsEmptyContainersNotNil asserts on the raw serialized bytes.
//
// A Go nil slice marshals to JSON null and a nil map to null too. The ADK web UI
// validates the trace response against array and object schemas, so a null makes it
// discard the response and render an empty Traces panel. Decoding into Go values
// hides exactly that difference, so the check is on the JSON bytes.
func TestConvertRecordsBuildsEmptyContainersNotNil(t *testing.T) {
	validContext := trace.NewSpanContext(trace.SpanContextConfig{
		TraceID: trace.TraceID{0x01},
		SpanID:  trace.SpanID{0x02},
	})

	tests := []struct {
		name    string
		records []*spanRecord
		want    string
	}{
		{
			name: "record with nil logs and nil attributes",
			records: []*spanRecord{
				{Name: "span", Context: validContext},
			},
			want: `[{"name":"span","start_time":-6795364578871345152,"end_time":-6795364578871345152,"span_id":"0200000000000000","trace_id":"01000000000000000000000000000000","parent_span_id":"0000000000000000","attributes":{},"logs":[]}]`,
		},
		{
			name:    "no records",
			records: nil,
			want:    `[]`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := json.Marshal(convertRecords(tt.records))
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			if string(got) != tt.want {
				t.Errorf("convertRecords JSON =\n%s\nwant\n%s", got, tt.want)
			}
		})
	}
}

// emitSpanWithLog records a span for sessionID carrying one log record with the
// given event name and body.
func emitSpanWithLog(ctx context.Context, spanName, sessionID, eventName string, body attribute.Value, tp *sdktrace.TracerProvider, lp *sdklog.LoggerProvider) {
	ctx, span := tp.Tracer("test-tracer").Start(ctx, spanName, trace.WithAttributes(
		semconv.GenAIConversationID(sessionID),
	))
	var r log.Record
	r.SetEventName(eventName)
	r.SetBody(body)
	r.SetTimestamp(time.Now())
	r.SetObservedTimestamp(time.Now())
	lp.Logger("test-logger").Emit(ctx, r)
	span.End()
}

// mapValue builds a log body map, the shape the gen_ai log records use.
func mapValue(kvs ...attribute.KeyValue) attribute.Value {
	return attribute.MapValue(kvs...)
}

// TestMessageLogBodySerializesContentAsObject asserts on the raw serialized bytes.
//
// With OpenTelemetry content capture off — the default — the server records
// body.content as the string "<elided>". The ADK web UI requires an object with
// a "parts" array for gen_ai.user.message and gen_ai.choice records, rejects the
// whole span array when one record fails, and so renders an empty Traces panel.
// Decoding into Go values hides a string that should be an object, so the checks
// read the JSON bytes. Note that encoding/json escapes "<" and ">", hence the
// \u003c and \u003e in the wanted bytes.
func TestMessageLogBodySerializesContentAsObject(t *testing.T) {
	tests := []struct {
		name      string
		eventName string
		body      attribute.Value
		want      string
	}{
		{
			name:      "elided user message content becomes an object",
			eventName: "gen_ai.user.message",
			body:      mapValue(attribute.String("content", "<elided>")),
			want:      `"body":{"content":{"parts":[{"text":"\u003celided\u003e"}],"role":"user"}}`,
		},
		{
			name:      "elided choice content becomes an object and keeps its other fields",
			eventName: "gen_ai.choice",
			body: mapValue(
				attribute.String("content", "<elided>"),
				attribute.Int("index", 0),
				attribute.String("finish_reason", "STOP"),
			),
			want: `"body":{"content":{"parts":[{"text":"\u003celided\u003e"}],"role":"model"},"finish_reason":"STOP","index":0}`,
		},
		{
			name:      "captured user message content is unchanged",
			eventName: "gen_ai.user.message",
			body: mapValue(attribute.KeyValue{Key: "content", Value: mapValue(
				attribute.KeyValue{Key: "parts", Value: attribute.SliceValue(
					mapValue(attribute.String("text", "hello")),
				)},
				attribute.String("role", "user"),
			)}),
			want: `"body":{"content":{"parts":[{"text":"hello"}],"role":"user"}}`,
		},
		{
			name:      "elided system message keeps its string content",
			eventName: "gen_ai.system.message",
			body:      mapValue(attribute.String("content", "<elided>")),
			want:      `"body":{"content":"\u003celided\u003e"}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			const sessionID = "session-1"
			debugTelemetry, tp, lp := setup(t)
			emitSpanWithLog(t.Context(), "span", sessionID, tt.eventName, tt.body, tp, lp)

			got, err := json.Marshal(debugTelemetry.GetSpansBySessionID(sessionID))
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			if !strings.Contains(string(got), tt.want) {
				t.Errorf("spans JSON does not contain\n%s\ngot\n%s", tt.want, got)
			}
		})
	}
}

// TestUnrepresentableLogBodyDoesNotPoisonOtherSpans asserts on the raw serialized
// bytes.
//
// The handler encodes every span of a session in a single call, so a body that
// encoding/json refuses — a NaN float, for instance — truncates the response and
// empties the Traces panel for every trace, not just its own row. The bad body is
// repaired into a placeholder instead.
func TestUnrepresentableLogBodyDoesNotPoisonOtherSpans(t *testing.T) {
	// Guard: the test is only meaningful while this body really is unmarshalable.
	if _, err := json.Marshal(math.NaN()); err == nil {
		t.Fatal("json.Marshal(NaN) succeeded, pick another unrepresentable body")
	}

	tests := []struct {
		name      string
		eventName string
		body      attribute.Value
		want      string
	}{
		{
			name:      "message record with an unmarshalable field",
			eventName: "gen_ai.choice",
			body: mapValue(
				attribute.String("content", "<elided>"),
				attribute.Float64("index", math.NaN()),
			),
			want: `"body":{"content":{"parts":[{"text":"\u003cunrepresentable\u003e"}],"role":"model"}}`,
		},
		{
			name:      "other record with an unmarshalable body",
			eventName: "gen_ai.system.message",
			body:      attribute.Float64Value(math.NaN()),
			want:      `"body":{"content":"\u003cunrepresentable\u003e"}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			const sessionID = "session-1"
			debugTelemetry, tp, lp := setup(t)
			ctx := t.Context()
			emitSpanWithLog(ctx, "good-span", sessionID, "gen_ai.user.message",
				mapValue(attribute.String("content", "<elided>")), tp, lp)
			emitSpanWithLog(ctx, "bad-span", sessionID, tt.eventName, tt.body, tp, lp)

			got, err := json.Marshal(debugTelemetry.GetSpansBySessionID(sessionID))
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			raw := string(got)

			wantGood := `"body":{"content":{"parts":[{"text":"\u003celided\u003e"}],"role":"user"}}`
			if !strings.Contains(raw, wantGood) {
				t.Errorf("the good span lost its body: want\n%s\ngot\n%s", wantGood, raw)
			}
			if !strings.Contains(raw, tt.want) {
				t.Errorf("the bad span was not repaired: want\n%s\ngot\n%s", tt.want, raw)
			}
			for _, name := range []string{`"name":"good-span"`, `"name":"bad-span"`} {
				if !strings.Contains(raw, name) {
					t.Errorf("spans JSON is missing %s:\n%s", name, raw)
				}
			}
		})
	}
}

// TestConvertRecordsSynthesizesEventIDForFailedGenerateContent pins the
// event-id stand-in. Without it the UI's schema rejects the whole span array
// and the Traces panel is blank for exactly the turn that failed.
func TestConvertRecordsSynthesizesEventIDForFailedGenerateContent(t *testing.T) {
	spanContext := func(b byte) trace.SpanContext {
		return trace.NewSpanContext(trace.SpanContextConfig{
			TraceID: trace.TraceID{b},
			SpanID:  trace.SpanID{b},
		})
	}

	t.Run("failed generate_content keeps its span and gains an event id", func(t *testing.T) {
		records := []*spanRecord{{Name: "generate_content gemini", Context: spanContext(0x02)}}
		got := convertRecords(records)
		if len(got) != 1 {
			t.Fatalf("convertRecords returned %d spans, want 1: the span must be kept, not dropped", len(got))
		}
		if id := got[0].Attributes[eventIDAttribute]; id != got[0].SpanID {
			t.Errorf("%s = %q, want the span id %q", eventIDAttribute, id, got[0].SpanID)
		}
		// The stored record must not be touched: it is shared with the store.
		if _, ok := records[0].Attributes[eventIDAttribute]; ok {
			t.Errorf("the stored record gained %s; convertRecords must not write to shared records", eventIDAttribute)
		}
	})

	t.Run("a real event id is left alone", func(t *testing.T) {
		records := []*spanRecord{{
			Name:       "generate_content gemini",
			Context:    spanContext(0x03),
			Attributes: map[string]any{eventIDAttribute: "event-1"},
		}}
		got := convertRecords(records)
		if id := got[0].Attributes[eventIDAttribute]; id != "event-1" {
			t.Errorf("%s = %q, want it unchanged as %q", eventIDAttribute, id, "event-1")
		}
	})

	t.Run("other spans do not gain the attribute", func(t *testing.T) {
		records := []*spanRecord{{Name: "invoke_agent weather", Context: spanContext(0x04)}}
		got := convertRecords(records)
		if _, ok := got[0].Attributes[eventIDAttribute]; ok {
			t.Errorf("invoke_agent gained %s; the UI only requires it on generate_content", eventIDAttribute)
		}
	})
}

func TestInferenceDetailsPartsMatchWebUI(t *testing.T) {
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "otel_semconv_1_44")
	t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "EVENT_ONLY")
	telemetry.ApplyEnv()
	const sessionID = "session-1"
	debugTelemetry, tp, lp := setup(t)
	telemetry.OverrideLoggerForTesting(t, lp)

	telemetry.OverrideTracerForTesting(t, tp)
	params := telemetry.GenerateContentParams{Request: &model.LLMRequest{
		Config: &genai.GenerateContentConfig{SystemInstruction: &genai.Content{Parts: []*genai.Part{
			{FileData: &genai.FileData{FileURI: "gs://b/rules", MIMEType: "text/plain"}},
		}}},
		Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{
			{InlineData: &genai.Blob{Data: []byte("x")}},
			{FileData: &genai.FileData{FileURI: "gs://b/o", MIMEType: "image/png"}},
		}}, {Role: genai.RoleUser, Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{Name: "f", Response: map[string]any{"nan": math.NaN()}}},
		}}},
	}}
	resp := &model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
		{Text: "thinking", Thought: true},
		{FunctionCall: &genai.FunctionCall{Name: "f", Args: map[string]any{"nan": math.NaN()}}},
		{FunctionCall: &genai.FunctionCall{Name: "g"}},
	}}}

	ctx, span := tp.Tracer("test").Start(t.Context(), "invoke_agent", trace.WithAttributes(semconv.GenAIConversationID(sessionID)))
	call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
		return func(yield func(*model.LLMResponse, error) bool) { yield(resp, nil) }
	}
	for _, err := range telemetry.InstrumentGenerateContent(ctx, params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) {
		if err != nil {
			t.Fatalf("InstrumentGenerateContent() error = %v", err)
		}
	}
	span.End()

	var logs []DebugLog
	for _, s := range debugTelemetry.GetSpansBySessionID(sessionID) {
		if strings.HasPrefix(s.Name, "generate_content") {
			logs = s.Logs
		}
	}
	if len(logs) != 1 {
		t.Fatalf("expected 1 log, got %d", len(logs))
	}
	want := map[string]any{
		"gen_ai.system_instructions": []any{
			map[string]any{"type": "file_data", "mime_type": "text/plain", "uri": "gs://b/rules"},
		},
		"gen_ai.input.messages": []any{map[string]any{"role": "user", "parts": []any{
			map[string]any{"type": "blob", "mime_type": "", "data": "eA=="},
			map[string]any{"type": "file_data", "mime_type": "image/png", "uri": "gs://b/o"},
		}}, map[string]any{"role": "tool", "parts": []any{
			map[string]any{"type": "tool_call_response", "name": "f", "response": map[string]any{"value": "<unserializable>"}},
		}}},
		"gen_ai.output.messages": []any{map[string]any{"role": "assistant", "finish_reason": "", "parts": []any{
			map[string]any{"type": "text", "content": "thinking"},
			map[string]any{"type": "tool_call", "name": "f", "arguments": map[string]any{"value": "<unserializable>"}},
			map[string]any{"type": "tool_call", "name": "g", "arguments": nil},
		}}},
	}
	got := map[string]any{}
	for k := range want {
		got[k] = logs[0].Attributes[k]
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("message attributes mismatch (-want +got):\n%s", diff)
	}
}

// An unmarshalable attribute would break the response for every span.
func TestUnrepresentableLogAttributesAreDropped(t *testing.T) {
	const sessionID = "session-1"
	debugTelemetry, tp, lp := setup(t)
	ctx, span := tp.Tracer("test").Start(t.Context(), "span", trace.WithAttributes(semconv.GenAIConversationID(sessionID)))
	var r log.Record
	r.SetEventName("some.event")
	r.AddAttributes(attribute.Float64("nan", math.NaN()))
	lp.Logger("test").Emit(ctx, r)
	span.End()

	spans := debugTelemetry.GetSpansBySessionID(sessionID)
	if _, err := json.Marshal(spans); err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if got := spans[0].Logs[0].Attributes; got != nil {
		t.Errorf("attributes = %v, want none", got)
	}
}

// hookSpan records whether its attributes were read, and runs onAttrs while
// they are.
type hookSpan struct {
	sdktrace.ReadOnlySpan
	onAttrs     func()
	attrsCalled atomic.Bool
}

func (h *hookSpan) Attributes() []attribute.KeyValue {
	h.attrsCalled.Store(true)
	if h.onAttrs != nil {
		h.onAttrs()
	}
	return h.ReadOnlySpan.Attributes()
}

func testSpanContext(spanID trace.SpanID, flags trace.TraceFlags) trace.SpanContext {
	return trace.NewSpanContext(trace.SpanContextConfig{TraceID: trace.TraceID{1}, SpanID: spanID, TraceFlags: flags})
}

// testSpan returns an ended span of session "s1".
func testSpan(spanID trace.SpanID, flags trace.TraceFlags) *hookSpan {
	return &hookSpan{ReadOnlySpan: tracetest.SpanStub{
		Name:        "span",
		SpanContext: testSpanContext(spanID, flags),
		Attributes:  []attribute.KeyValue{semconv.GenAIConversationID("s1")},
	}.Snapshot()}
}

func testLogRecord(spanID trace.SpanID, flags trace.TraceFlags) *sdklog.Record {
	var r sdklog.Record
	r.SetTraceID(trace.TraceID{1})
	r.SetSpanID(spanID)
	r.SetTraceFlags(flags)
	return &r
}

// whileStoreLocked runs f with the store lock held, and fails the test if f
// waits for it.
func whileStoreLocked(t *testing.T, dt *DebugTelemetry, f func()) {
	t.Helper()
	dt.store.mu.Lock()
	defer dt.store.mu.Unlock()
	done := make(chan struct{})
	go func() {
		defer close(done)
		f()
	}()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("the call waited for the store lock")
	}
}

func TestDebugSpanProcessorOnEnd(t *testing.T) {
	t.Run("unsampled span is skipped without the store lock", func(t *testing.T) {
		dt, _, _ := setup(t)
		sp := dt.SpanProcessor()
		// What a RecordOnly sampling decision hands to OnEnd.
		span := testSpan(trace.SpanID{1}, 0)

		whileStoreLocked(t, dt, func() { sp.OnEnd(span) })

		if span.attrsCalled.Load() {
			t.Error("OnEnd() read the attributes of an unsampled span")
		}
		if got := len(dt.store.recordsBySpanID); got != 0 {
			t.Errorf("len(recordsBySpanID) = %d, want 0 for an unsampled span", got)
		}
	})

	t.Run("sampled span is converted outside the store lock", func(t *testing.T) {
		dt, _, _ := setup(t)
		span := testSpan(trace.SpanID{1}, trace.FlagsSampled)
		span.onAttrs = func() {
			if !dt.store.mu.TryLock() {
				t.Error("OnEnd() read the span attributes while holding the store lock")
				return
			}
			dt.store.mu.Unlock()
		}

		dt.SpanProcessor().OnEnd(span)

		if got := len(dt.GetSpansBySessionID("s1")); got != 1 {
			t.Errorf("len(GetSpansBySessionID()) = %d, want 1", got)
		}
	})
}

func TestDebugLogProcessorEnabled(t *testing.T) {
	tests := []struct {
		name     string
		spanID   trace.SpanID
		flags    trace.TraceFlags
		shutdown bool
		want     bool
	}{
		{name: "unsampled valid span ID", spanID: trace.SpanID{1}},
		{name: "zero span ID with sampled flag", flags: trace.FlagsSampled},
		{name: "sampled valid span ID", spanID: trace.SpanID{1}, flags: trace.FlagsSampled, want: true},
		{name: "after shutdown", spanID: trace.SpanID{1}, flags: trace.FlagsSampled, shutdown: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dt, _, _ := setup(t)
			lp := dt.LogProcessor()
			if tt.shutdown {
				if err := lp.Shutdown(t.Context()); err != nil {
					t.Fatalf("Shutdown() error = %v, want nil", err)
				}
			}
			ctx := trace.ContextWithSpanContext(t.Context(), testSpanContext(tt.spanID, tt.flags))
			if got := lp.Enabled(ctx, sdklog.EnabledParameters{}); got != tt.want {
				t.Errorf("Enabled() = %t, want %t", got, tt.want)
			}
		})
	}
}

func TestDebugLogProcessorOnEmit(t *testing.T) {
	tests := []struct {
		name       string
		spanID     trace.SpanID
		flags      trace.TraceFlags
		wantStored bool
	}{
		{name: "zero span ID with sampled flag", flags: trace.FlagsSampled},
		{name: "unsampled valid span ID", spanID: trace.SpanID{1}},
		// The context carries no span: the record decides, not the context.
		{name: "sampled record", spanID: trace.SpanID{1}, flags: trace.FlagsSampled, wantStored: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dt, _, _ := setup(t)
			lp := dt.LogProcessor()
			emit := func() {
				if err := lp.OnEmit(t.Context(), testLogRecord(tt.spanID, tt.flags)); err != nil {
					t.Errorf("OnEmit() error = %v, want nil", err)
				}
			}
			if tt.wantStored {
				emit()
			} else {
				whileStoreLocked(t, dt, emit)
			}
			if got := len(dt.store.recordsBySpanID) == 1; got != tt.wantStored {
				t.Errorf("record stored = %t, want %t", got, tt.wantStored)
			}
		})
	}
}

func TestDebugProcessorsShutdownAndForceFlush(t *testing.T) {
	canceled, cancel := context.WithCancel(t.Context())
	cancel()

	dt, _, _ := setup(t)
	sp, lp := dt.SpanProcessor(), dt.LogProcessor()
	// A processor obtained separately keeps running when sp stops.
	other := dt.SpanProcessor()

	for _, p := range []struct {
		name      string
		processor interface {
			Shutdown(context.Context) error
			ForceFlush(context.Context) error
		}
	}{
		{name: "span", processor: sp},
		{name: "log", processor: lp},
	} {
		if err := p.processor.ForceFlush(t.Context()); err != nil {
			t.Errorf("%s: ForceFlush() error = %v, want nil", p.name, err)
		}
		if err := p.processor.ForceFlush(canceled); !errors.Is(err, context.Canceled) {
			t.Errorf("%s: ForceFlush(canceled) error = %v, want %v", p.name, err, context.Canceled)
		}
		if err := p.processor.Shutdown(canceled); !errors.Is(err, context.Canceled) {
			t.Errorf("%s: first Shutdown(canceled) error = %v, want %v", p.name, err, context.Canceled)
		}
		if err := p.processor.Shutdown(canceled); err != nil {
			t.Errorf("%s: repeated Shutdown(canceled) error = %v, want nil", p.name, err)
		}
		if err := p.processor.ForceFlush(canceled); err != nil {
			t.Errorf("%s: ForceFlush(canceled) after Shutdown error = %v, want nil", p.name, err)
		}
	}

	span := testSpan(trace.SpanID{1}, trace.FlagsSampled)
	sp.OnEnd(span)
	if span.attrsCalled.Load() {
		t.Error("OnEnd() after Shutdown read the span attributes")
	}
	whileStoreLocked(t, dt, func() {
		if err := lp.OnEmit(t.Context(), testLogRecord(trace.SpanID{1}, trace.FlagsSampled)); err != nil {
			t.Errorf("OnEmit() after Shutdown error = %v, want nil", err)
		}
	})
	if got := len(dt.store.recordsBySpanID); got != 0 {
		t.Errorf("len(recordsBySpanID) = %d, want 0 after Shutdown", got)
	}

	other.OnEnd(testSpan(trace.SpanID{2}, trace.FlagsSampled))
	if got := len(dt.GetSpansBySessionID("s1")); got != 1 {
		t.Errorf("len(GetSpansBySessionID()) = %d, want 1 from the processor that was not shut down", got)
	}
}

func TestDebugProcessorsConcurrent(t *testing.T) {
	dt, _, _ := setup(t)
	// The same sampled span is stored again and again, so the store hands the
	// readers records that the writers are still appending to.
	ctx := trace.ContextWithSpanContext(t.Context(), testSpanContext(trace.SpanID{1}, trace.FlagsSampled))

	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			sp, lp := dt.SpanProcessor(), dt.LogProcessor()
			for i := range 50 {
				flags := trace.TraceFlags(i % 2)
				lp.Enabled(ctx, sdklog.EnabledParameters{})
				_ = lp.OnEmit(ctx, testLogRecord(trace.SpanID{1}, flags))
				sp.OnEnd(testSpan(trace.SpanID{1}, flags))
				dt.GetSpansBySessionID("s1")
				dt.GetSpansByEventID("e1")
				_ = lp.ForceFlush(ctx)
			}
			_ = sp.Shutdown(ctx)
			_ = lp.Shutdown(ctx)
		})
	}
	wg.Wait()

	if got := len(dt.GetSpansBySessionID("s1")); got == 0 {
		t.Error("len(GetSpansBySessionID()) = 0, want the sampled spans")
	}
}

// BenchmarkDebugTelemetry measures the processors on the paths a model call
// takes. Span and log IDs rotate over a fixed ring, so nothing in the store
// grows with b.N: a trace is evicted before its ID comes round again, and logs
// whose span never ends, which eviction does not reach, are cleared.
func BenchmarkDebugTelemetry(b *testing.B) {
	const ring = 128
	attrs := make([]attribute.KeyValue, 10)
	for i := range attrs {
		attrs[i] = attribute.String("key"+strconv.Itoa(i), "value")
	}
	contexts := func(flags trace.TraceFlags) []context.Context {
		ctxs := make([]context.Context, ring)
		for i := range ctxs {
			ctxs[i] = trace.ContextWithSpanContext(b.Context(), trace.NewSpanContext(trace.SpanContextConfig{
				TraceID:    trace.TraceID{1, byte(i)},
				SpanID:     trace.SpanID{1, byte(i)},
				TraceFlags: flags,
			}))
		}
		return ctxs
	}
	sampled, unsampled := contexts(trace.FlagsSampled), contexts(0)
	newDebugTelemetry := func(b *testing.B) *DebugTelemetry {
		dt, err := NewDebugTelemetryWithConfig(&DebugTelemetryConfig{TraceCapacity: ring / 2})
		if err != nil {
			b.Fatalf("NewDebugTelemetryWithConfig() error = %v", err)
		}
		return dt
	}

	b.Run("SpanOnEnd_Sampled_Parallel", func(b *testing.B) {
		sp := newDebugTelemetry(b).SpanProcessor()
		spans := make([]sdktrace.ReadOnlySpan, ring)
		for i := range spans {
			spans[i] = tracetest.SpanStub{
				Name:        "span",
				SpanContext: trace.SpanContextFromContext(sampled[i]),
				Attributes:  attrs,
			}.Snapshot()
		}
		// One index for every worker, so that they walk the ring together.
		var next atomic.Uint64
		b.ReportAllocs()
		b.RunParallel(func(pb *testing.PB) {
			for pb.Next() {
				sp.OnEnd(spans[next.Add(1)%ring])
			}
		})
	})

	const eventName = "gen_ai.client.inference.operation.details"
	// guarded is how instrumentation emits: it asks Enabled first, and builds
	// the record only for a logger that takes it.
	logBenchmark := func(name string, ctxs []context.Context, guarded bool) {
		b.Run(name, func(b *testing.B) {
			dt := newDebugTelemetry(b)
			logger := sdklog.NewLoggerProvider(sdklog.WithProcessor(dt.LogProcessor())).Logger("bench")
			b.ReportAllocs()
			for i := 0; b.Loop(); i++ {
				ctx := ctxs[i%ring]
				if !guarded || logger.Enabled(ctx, log.EnabledParameters{EventName: eventName}) {
					var r log.Record
					r.SetEventName(eventName)
					r.AddAttributes(attrs...)
					logger.Emit(ctx, r)
				}
				if i%1024 == 0 {
					dt.store.mu.Lock()
					clear(dt.store.recordsBySpanID)
					dt.store.mu.Unlock()
				}
			}
		})
	}
	logBenchmark("LogEmit_Sampled", sampled, false)
	logBenchmark("LogEmit_Unsampled", unsampled, false)
	logBenchmark("LogEnabledEmit_Sampled", sampled, true)
	logBenchmark("LogEnabledEmit_Unsampled", unsampled, true)
}
