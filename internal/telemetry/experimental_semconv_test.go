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
	"iter"
	"testing"

	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel/attribute"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

func TestOperationDetailsNoteLLMRequest(t *testing.T) {
	setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44", captureMessageContentEnvVar: "SPAN_AND_EVENT"})
	setupTestTracer(t)
	OverrideLoggerForTesting(t, sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(&inMemoryExporter{}))))
	_, span := tracer().Start(t.Context(), "generate_content")
	defer span.End()
	req := &model.LLMRequest{Contents: []*genai.Content{genai.NewContentFromText("original", genai.RoleUser)}}
	d := newOperationDetails(t.Context(), span)
	d.noteLLMRequest(req)
	first := d.eventRequest

	d.noteLLMRequest(req)
	if &d.eventRequest[0] != &first[0] {
		t.Error("noting an unchanged request encoded its messages again")
	}

	req.Contents[0].Parts[0].Text = "edited by the model"
	d.noteLLMRequest(req)
	want := []goKeyValue{{Key: "gen_ai.input.messages", Value: []any{map[string]any{
		"role":  "user",
		"parts": []any{map[string]any{"type": "text", "content": "edited by the model"}},
	}}}}
	if diff := cmp.Diff(want, toGoKeyValues(d.eventRequest)); diff != "" {
		t.Errorf("event messages after an in-place edit (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(want, toGoKeyValues(span.(sdktrace.ReadOnlySpan).Attributes())); diff != "" {
		t.Errorf("span messages after an in-place edit (-want +got):\n%s", diff)
	}
}

func TestOperationDetailsNoteLLMRequestToolEditsAndNoContentLazyParams(t *testing.T) {
	t.Run("in-place tool edit updates span and event without re-encoding unchanged request", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{
			adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44",
			captureMessageContentEnvVar:    "SPAN_AND_EVENT",
		})
		setupTestTracer(t)
		OverrideLoggerForTesting(t, sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(&inMemoryExporter{}))))
		_, span := tracer().Start(t.Context(), "generate_content")
		defer span.End()

		req := &model.LLMRequest{
			Config: &genai.GenerateContentConfig{
				Tools: []*genai.Tool{{
					FunctionDeclarations: []*genai.FunctionDeclaration{{
						Name:                 "lookup",
						Description:          "original",
						ParametersJsonSchema: map[string]any{"type": "object"},
					}},
				}},
			},
		}
		d := newOperationDetails(t.Context(), span)
		d.noteLLMRequest(req)
		first := d.eventRequest

		d.noteLLMRequest(req)
		if &d.eventRequest[0] != &first[0] {
			t.Error("noting an unchanged request encoded its tool definitions again")
		}

		req.Config.Tools[0].FunctionDeclarations[0].Description = "edited"
		d.noteLLMRequest(req)
		want := []goKeyValue{{
			Key: "gen_ai.tool.definitions",
			Value: []any{map[string]any{
				"type":        "function",
				"name":        "lookup",
				"description": "edited",
				"parameters":  map[string]any{"type": "object"},
			}},
		}}
		if diff := cmp.Diff(want, toGoKeyValues(d.eventRequest)); diff != "" {
			t.Errorf("event tool definitions after edit (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(want, toGoKeyValues(span.(sdktrace.ReadOnlySpan).Attributes())); diff != "" {
			t.Errorf("span tool definitions after edit (-want +got):\n%s", diff)
		}
	})

	t.Run("NO_CONTENT does not marshal tool parameters or conversation payloads", func(t *testing.T) {
		setEnvForTesting(t, map[string]string{
			adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44",
			captureMessageContentEnvVar:    "",
		})
		setupTestTracer(t)
		OverrideLoggerForTesting(t, sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(&inMemoryExporter{}))))
		_, span := tracer().Start(t.Context(), "generate_content")
		defer span.End()

		var encoded int
		m := countingMarshaler{&encoded}
		req := &model.LLMRequest{
			Contents: []*genai.Content{{
				Role:  genai.RoleModel,
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "lookup", Args: map[string]any{"v": m}}}},
			}},
			Config: &genai.GenerateContentConfig{
				Tools: []*genai.Tool{{
					FunctionDeclarations: []*genai.FunctionDeclaration{{
						Name:                 "lookup",
						Description:          "Look up data.",
						ParametersJsonSchema: map[string]any{"v": m},
					}},
				}},
			},
		}
		d := newOperationDetails(t.Context(), span)
		d.noteLLMRequest(req)
		if encoded != 0 {
			t.Errorf("NO_CONTENT encoded %d payload/parameter values, want 0", encoded)
		}
	})
}

func TestOperationDetailsToolDefinitionsCaptureModes(t *testing.T) {
	noParams := []any{
		map[string]any{"type": "function", "name": "lookup", "description": "Look up data."},
		map[string]any{"type": "google_search", "name": "google_search"},
	}
	withParams := []any{
		map[string]any{
			"type":        "function",
			"name":        "lookup",
			"description": "Look up data.",
			"parameters":  map[string]any{"type": "object"},
		},
		map[string]any{"type": "google_search", "name": "google_search"},
	}

	for _, tc := range []struct {
		name           string
		schema         string
		capture        string
		wantSpanDefs   any
		wantEventDefs  any
		wantSpanInput  bool
		wantEventInput bool
	}{
		{"NO_CONTENT", "otel_semconv_1_44", "", noParams, noParams, false, false},
		{"EVENT_ONLY", "otel_semconv_1_44", "EVENT_ONLY", noParams, withParams, false, true},
		{"SPAN_ONLY", "otel_semconv_1_44", "SPAN_ONLY", withParams, noParams, true, false},
		{"SPAN_AND_EVENT", "otel_semconv_1_44", "SPAN_AND_EVENT", withParams, withParams, true, true},
		{"legacy schema omits tool definitions", otelSemconv136, "SPAN_AND_EVENT", nil, nil, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setEnvForTesting(t, map[string]string{
				adkTelemetrySchemaVersionOptIn: tc.schema,
				captureMessageContentEnvVar:    tc.capture,
			})
			spanExp := setupTestTracer(t)
			logExp := &inMemoryExporter{}
			OverrideLoggerForTesting(t, sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(logExp))))

			req := &model.LLMRequest{
				Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
				Config: &genai.GenerateContentConfig{
					Tools: []*genai.Tool{
						{FunctionDeclarations: []*genai.FunctionDeclaration{{
							Name:                 "lookup",
							Description:          "Look up data.",
							ParametersJsonSchema: map[string]any{"type": "object"},
						}}},
						{GoogleSearch: &genai.GoogleSearch{}},
					},
				},
			}
			resp := &model.LLMResponse{
				Content:      genai.NewContentFromText("ok", genai.RoleModel),
				FinishReason: genai.FinishReasonStop,
			}
			gen := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) { yield(resp, nil) }
			}
			for _, err := range InstrumentGenerateContent(
				t.Context(),
				GenerateContentParams{ModelName: "m", InvocationID: "inv", Request: req, Provider: "gcp.gemini"},
				func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "e1" },
				gen,
			) {
				if err != nil {
					t.Fatal(err)
				}
			}

			spans := spanExp.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("got %d spans, want 1", len(spans))
			}
			spanAttrs := map[attribute.Key]any{}
			for _, kv := range spans[0].Attributes {
				spanAttrs[kv.Key] = FromLogValue(kv.Value)
			}
			if diff := cmp.Diff(tc.wantSpanDefs, spanAttrs[genAIToolDefinitions]); diff != "" {
				t.Errorf("span gen_ai.tool.definitions mismatch (-want +got):\n%s", diff)
			}
			if _, has := spanAttrs[genAIInputMessages]; has != tc.wantSpanInput {
				t.Errorf("span has gen_ai.input.messages = %t, want %t", has, tc.wantSpanInput)
			}

			if tc.schema == otelSemconv136 {
				return
			}
			var foundEvent bool
			for _, r := range logExp.records {
				if r.EventName() != inferenceOperationDetailsEventName {
					continue
				}
				foundEvent = true
				eventAttrs := map[attribute.Key]any{}
				r.WalkAttributes(func(kv attribute.KeyValue) bool {
					eventAttrs[kv.Key] = FromLogValue(kv.Value)
					return true
				})
				if diff := cmp.Diff(tc.wantEventDefs, eventAttrs[genAIToolDefinitions]); diff != "" {
					t.Errorf("event gen_ai.tool.definitions mismatch (-want +got):\n%s", diff)
				}
				if _, has := eventAttrs[genAIInputMessages]; has != tc.wantEventInput {
					t.Errorf("event has gen_ai.input.messages = %t, want %t", has, tc.wantEventInput)
				}
			}
			if !foundEvent {
				t.Fatalf("missing %s log record", inferenceOperationDetailsEventName)
			}
		})
	}
}
