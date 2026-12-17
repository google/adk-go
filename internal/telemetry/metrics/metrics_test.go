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

package metrics

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel/attribute"
	metricnoop "go.opentelemetry.io/otel/metric/noop"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/version"
)

func TestInstruments(t *testing.T) {
	reader := setupTestMeter(t)
	ctx := t.Context()
	inst().inferenceDuration.Record(ctx, 1)
	inst().inferenceInputTokens.Record(ctx, 1)
	inst().inferenceOutputTokens.Record(ctx, 1)
	inst().usageInputTokens.Add(ctx, 1)
	inst().usageOutputTokens.Add(ctx, 1)
	inst().usageCacheReadInputTokens.Add(ctx, 1)
	inst().usageCacheWriteInputTokens.Add(ctx, 1)
	inst().usageReasoningOutputTokens.Add(ctx, 1)
	inst().timeToFirstChunk.Record(ctx, 1)
	inst().timePerOutputChunk.Record(ctx, 1)
	inst().executeToolDuration.Record(ctx, 1)
	inst().invokeAgentDuration.Record(ctx, 1)
	inst().invokeWorkflowDuration.Record(ctx, 1)
	inst().invokeAgentInferenceCalls.Record(ctx, 1)
	inst().invokeAgentToolCalls.Record(ctx, 1)
	inst().invokeAgentTokens.input.Record(ctx, 1)
	inst().invokeAgentTokens.output.Record(ctx, 1)
	inst().invokeAgentTokens.total.Record(ctx, 1)
	inst().invokeAgentTokens.cacheReadInput.Record(ctx, 1)
	inst().invokeAgentTokens.reasoningOutput.Record(ctx, 1)
	inst().invokeAgentTokens.toolInput.Record(ctx, 1)
	inst().invokeWorkflowTokens.input.Record(ctx, 1)
	inst().invokeWorkflowTokens.output.Record(ctx, 1)
	inst().invokeWorkflowTokens.total.Record(ctx, 1)
	inst().invokeWorkflowTokens.cacheReadInput.Record(ctx, 1)
	inst().invokeWorkflowTokens.reasoningOutput.Record(ctx, 1)
	inst().invokeWorkflowTokens.toolInput.Record(ctx, 1)
	inst().invokeWorkflowInferenceCalls.Record(ctx, 1)
	inst().invokeWorkflowToolCalls.Record(ctx, 1)
	inst().invokeWorkflowCompactions.Record(ctx, 1)

	type instrument struct {
		Kind, Unit, Description string
		Bounds                  []float64
	}
	seconds := []float64{0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92}
	tokens := []float64{1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864}
	agentSeconds := []float64{0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6, 51.2, 102.4, 204.8, 409.6}
	workflowSeconds := []float64{1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600, 7200}
	calls := []float64{1, 2, 4, 8, 16, 32, 64, 128}
	expInputTokens := []float64{0, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576}
	expOutputTokens := []float64{0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072}
	expCalls := []float64{0, 1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 64, 128, 256, 512}
	want := map[string]instrument{
		"gen_ai.client.inference.duration":                         {"float64 histogram", "s", "GenAI client inference operation duration.", seconds},
		"gen_ai.client.inference.operation.input_tokens":           {"int64 histogram", "{token}", "The number of input (prompt) tokens used per inference operation.", tokens},
		"gen_ai.client.inference.operation.output_tokens":          {"int64 histogram", "{token}", "The number of output (completion) tokens used per inference operation.", tokens},
		"gen_ai.client.inference.usage.input_tokens":               {"int64 counter", "{token}", "The number of input (prompt) tokens used, including cached tokens.", nil},
		"gen_ai.client.inference.usage.output_tokens":              {"int64 counter", "{token}", "The number of output (completion) tokens used, including reasoning tokens.", nil},
		"gen_ai.client.inference.usage.cache_read.input_tokens":    {"int64 counter", "{token}", "The number of input tokens served from a provider-managed cache.", nil},
		"gen_ai.client.inference.usage.cache_write.input_tokens":   {"int64 counter", "{token}", "The number of input tokens written to a provider-managed cache.", nil},
		"gen_ai.client.inference.usage.reasoning.output_tokens":    {"int64 counter", "{token}", "The number of output tokens used for reasoning (e.g. chain-of-thought, extended thinking).", nil},
		"gen_ai.client.inference.time_to_first_chunk":              {"float64 histogram", "s", "Time from the start of a logical inference operation to the first chunk in its streaming response.", seconds},
		"gen_ai.client.inference.time_per_output_chunk":            {"float64 histogram", "s", "Time per output chunk, recorded for each chunk received after the first one, measured as the time elapsed from the end of the previous chunk to the end of the current chunk.", seconds},
		"gen_ai.execute_tool.duration":                             {"float64 histogram", "s", "The duration of a single tool execution.", seconds},
		"gen_ai.invoke_agent.duration":                             {"float64 histogram", "s", "The end-to-end duration of a single in-process agent invocation, from the moment the invocation starts until the agent emits the last chunk of its final response or terminates with an error.", agentSeconds},
		"gen_ai.invoke_workflow.duration":                          {"float64 histogram", "s", "Records duration of GenAI workflow.", workflowSeconds},
		"gen_ai.invoke_agent.inference_calls":                      {"int64 histogram", "{inference_call}", "The number of inference (model) calls a GenAI agent makes during a single invocation.", calls},
		"gen_ai.invoke_agent.tool_calls":                           {"int64 histogram", "{tool_call}", "The number of tool calls a GenAI agent makes during a single invocation.", calls},
		"adk.experimental.invoke_agent.input_tokens":               {"int64 histogram", "{token}", "Input (prompt) tokens, summing the prompt itself and the results of server-side tool calls. Prompt tokens served from a cache are part of the prompt count, so they are included here too. Summed over one agent invocation.", expInputTokens},
		"adk.experimental.invoke_agent.output_tokens":              {"int64 histogram", "{token}", "Output (completion) tokens, summing candidate and reasoning tokens. The tokens a model spends emitting a tool call are candidate tokens, so they count here. Summed over one agent invocation.", expOutputTokens},
		"adk.experimental.invoke_agent.total_tokens":               {"int64 histogram", "{token}", "Input plus output tokens, derived from those two rather than taken from the model-reported total. Summed over one agent invocation.", expInputTokens},
		"adk.experimental.invoke_agent.cache_read.input_tokens":    {"int64 histogram", "{token}", "Input tokens served from a provider-managed cache. Summed over one agent invocation.", expInputTokens},
		"adk.experimental.invoke_agent.reasoning.output_tokens":    {"int64 histogram", "{token}", "Output tokens spent on reasoning (chain-of-thought / extended thinking). Summed over one agent invocation.", expOutputTokens},
		"adk.experimental.invoke_agent.tool.input_tokens":          {"int64 histogram", "{token}", "Input tokens from server-side tool results the model fed back to itself within one request, such as code execution or search grounding. Zero for client-side function tools, whose responses arrive as ordinary content on the next request and bill as plain prompt tokens. Summed over one agent invocation.", expInputTokens},
		"adk.experimental.invoke_workflow.input_tokens":            {"int64 histogram", "{token}", "Input (prompt) tokens, summing the prompt itself and the results of server-side tool calls. Prompt tokens served from a cache are part of the prompt count, so they are included here too. Summed over one workflow invocation, across every agent that ran in it.", expInputTokens},
		"adk.experimental.invoke_workflow.output_tokens":           {"int64 histogram", "{token}", "Output (completion) tokens, summing candidate and reasoning tokens. The tokens a model spends emitting a tool call are candidate tokens, so they count here. Summed over one workflow invocation, across every agent that ran in it.", expOutputTokens},
		"adk.experimental.invoke_workflow.total_tokens":            {"int64 histogram", "{token}", "Input plus output tokens, derived from those two rather than taken from the model-reported total. Summed over one workflow invocation, across every agent that ran in it.", expInputTokens},
		"adk.experimental.invoke_workflow.cache_read.input_tokens": {"int64 histogram", "{token}", "Input tokens served from a provider-managed cache. Summed over one workflow invocation, across every agent that ran in it.", expInputTokens},
		"adk.experimental.invoke_workflow.reasoning.output_tokens": {"int64 histogram", "{token}", "Output tokens spent on reasoning (chain-of-thought / extended thinking). Summed over one workflow invocation, across every agent that ran in it.", expOutputTokens},
		"adk.experimental.invoke_workflow.tool.input_tokens":       {"int64 histogram", "{token}", "Input tokens from server-side tool results the model fed back to itself within one request, such as code execution or search grounding. Zero for client-side function tools, whose responses arrive as ordinary content on the next request and bill as plain prompt tokens. Summed over one workflow invocation, across every agent that ran in it.", expInputTokens},
		"adk.experimental.invoke_workflow.inference_calls":         {"int64 histogram", "1", "Number of inference (model) calls over one workflow invocation, across every agent that ran in it.", expCalls},
		"adk.experimental.invoke_workflow.tool_calls":              {"int64 histogram", "1", "Number of tool calls over one workflow invocation, across every agent that ran in it. Includes the `transfer_to_agent` calls that route between them.", expCalls},
		"adk.experimental.invoke_workflow.compactions":             {"int64 histogram", "1", "Number of conversation compactions over one workflow invocation, across every agent that ran in it. Counts every summary produced, including one the runner then discards because a newer turn changed the session meanwhile. Recorded whether or not the workflow compacted, so the share of turns that do is readable off the unnested datapoints.", expCalls},
	}

	var rm metricdata.ResourceMetrics
	if err := reader.Collect(ctx, &rm); err != nil {
		t.Fatal(err)
	}
	if len(rm.ScopeMetrics) != 1 {
		t.Fatalf("got %d scopes, want 1", len(rm.ScopeMetrics))
	}
	scope := rm.ScopeMetrics[0].Scope
	if scope.Name != "gcp.vertex.agent" || scope.Version != version.Version || scope.SchemaURL != "" {
		t.Errorf("scope = %+v, want gcp.vertex.agent at version %s without a schema URL", scope, version.Version)
	}
	got := map[string]instrument{}
	for _, m := range rm.ScopeMetrics[0].Metrics {
		i := instrument{Unit: m.Unit, Description: m.Description}
		switch d := m.Data.(type) {
		case metricdata.Histogram[float64]:
			i.Kind, i.Bounds = "float64 histogram", d.DataPoints[0].Bounds
		case metricdata.Histogram[int64]:
			i.Kind, i.Bounds = "int64 histogram", d.DataPoints[0].Bounds
		case metricdata.Sum[int64]:
			if d.IsMonotonic {
				i.Kind = "int64 counter"
			}
		}
		got[m.Name] = i
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("instruments mismatch (-want +got):\n%s", diff)
	}
}

func TestErrorType(t *testing.T) {
	apiErr := genai.APIError{Code: 429}
	for _, tc := range []struct {
		name string
		err  error
		want string
	}{
		{"api error", apiErr, "429"},
		{"wrapped api error", fmt.Errorf("model call: %w", apiErr), "429"},
		{"other error", errors.New("boom"), "*errors.errorString"},
		{"explicit error type", WithErrorType(errors.New("not found"), "SKILL_NOT_FOUND"), "SKILL_NOT_FOUND"},
		{"wrapped explicit error type", fmt.Errorf("outer: %w", WithErrorType(errors.New("not found"), "RESOURCE_NOT_FOUND")), "RESOURCE_NOT_FOUND"},
		{"explicit error type wins over APIError", WithErrorType(genai.APIError{Code: 404, Message: "missing"}, "SKILL_NOT_FOUND"), "SKILL_NOT_FOUND"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := ErrorType(tc.err).Value.AsString(); got != tc.want {
				t.Errorf("ErrorType() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestWithErrorType(t *testing.T) {
	sentinel := errors.New("not found")
	if got := WithErrorType(nil, "SKILL_NOT_FOUND"); got != nil {
		t.Fatalf("WithErrorType(nil, ...) = %v, want nil", got)
	}
	if got := WithErrorType(sentinel, ""); got != sentinel {
		t.Fatalf("WithErrorType(err, \"\") = %v, want original err", got)
	}
	wrapped := fmt.Errorf("outer: %w", WithErrorType(fmt.Errorf("inner: %w", sentinel), "SKILL_NOT_FOUND"))
	if !errors.Is(wrapped, sentinel) {
		t.Fatalf("errors.Is(%v, sentinel) = false, want true", wrapped)
	}
	if got, want := wrapped.Error(), "outer: inner: not found"; got != want {
		t.Errorf("Error() = %q, want %q", got, want)
	}
}

func TestOverrideMeterConcurrentWithUse(t *testing.T) {
	stop := make(chan struct{})
	var wg sync.WaitGroup
	wg.Go(func() {
		for {
			select {
			case <-stop:
				return
			default:
			}
			inst().inferenceDuration.Record(context.Background(), 1)
		}
	})
	for range 100 {
		t.Run("override", func(t *testing.T) {
			OverrideMeterForTesting(t, metricnoop.NewMeterProvider())
		})
	}
	close(stop)
	wg.Wait()
}

func TestOverrideMeterRestoresPrevious(t *testing.T) {
	outerMP, innerMP := sdkmetric.NewMeterProvider(), sdkmetric.NewMeterProvider()
	var outerInst, innerInst *instruments
	t.Run("outer", func(t *testing.T) {
		OverrideMeterForTesting(t, outerMP)
		outerInst = inst()
		if outerInst == &defaultInstruments {
			t.Fatal("outer override did not replace defaultInstruments")
		}
		t.Run("inner", func(t *testing.T) {
			OverrideMeterForTesting(t, innerMP)
			innerInst = inst()
			if innerInst == outerInst || innerInst == &defaultInstruments {
				t.Fatal("inner override did not install a distinct instrument set")
			}
		})
		if inst() != outerInst {
			t.Error("after inner test: inst() was not restored to outer instrument set")
		}
	})
	if inst() != &defaultInstruments {
		t.Error("after outer test: inst() was not restored to defaultInstruments")
	}
}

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
					out[m.Name] = append(out[m.Name], metricPoint{attrsToMap(p.Attributes.ToSlice()), p.Sum, p.Count})
				}
			case metricdata.Histogram[int64]:
				for _, p := range d.DataPoints {
					out[m.Name] = append(out[m.Name], metricPoint{attrsToMap(p.Attributes.ToSlice()), float64(p.Sum), p.Count})
				}
			case metricdata.Sum[int64]:
				for _, p := range d.DataPoints {
					out[m.Name] = append(out[m.Name], metricPoint{attrsToMap(p.Attributes.ToSlice()), float64(p.Value), 0})
				}
			default:
				t.Fatalf("%s: unexpected data type %T", m.Name, m.Data)
			}
		}
	}
	return out
}

func attrsToMap(attrs []attribute.KeyValue) map[attribute.Key]string {
	m := make(map[attribute.Key]string, len(attrs))
	for _, attr := range attrs {
		m[attr.Key] = attr.Value.Emit()
	}
	return m
}
