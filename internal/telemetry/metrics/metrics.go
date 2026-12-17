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

// Package metrics encapsulates OpenTelemetry GenAI metric instruments and
// recording logic for ADK.
package metrics

import (
	"context"
	"errors"
	"strconv"
	"sync/atomic"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/telemetry/tokenusage"
	"google.golang.org/adk/v2/internal/version"
)

// meterName matches systemName in internal/telemetry/telemetry.go.
const meterName = "gcp.vertex.agent"

var (
	// inferenceDurationBuckets are in seconds. The chunk timings and tool
	// execution duration use them too.
	inferenceDurationBuckets = []float64{0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92}
	inferenceTokenBuckets    = []float64{1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864}
	agentDurationBuckets     = []float64{0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6, 51.2, 102.4, 204.8, 409.6}
	workflowDurationBuckets  = []float64{1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600, 7200}
	callCountBuckets         = []float64{1, 2, 4, 8, 16, 32, 64, 128}
	// Leading 0 isolates exact zeros in OTel's upper-inclusive buckets.
	experimentalInputTokenBuckets  = []float64{0, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576}
	experimentalOutputTokenBuckets = []float64{0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072}
	experimentalCallCountBuckets   = []float64{0, 1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 64, 128, 256, 512}
)

type tokenHistograms struct {
	input           metric.Int64Histogram
	output          metric.Int64Histogram
	total           metric.Int64Histogram
	cacheReadInput  metric.Int64Histogram
	reasoningOutput metric.Int64Histogram
	toolInput       metric.Int64Histogram
}

func newTokenHistograms(m metric.Meter, prefix, scopeDesc string) tokenHistograms {
	hist := func(suffix, desc string, bounds []float64) metric.Int64Histogram {
		return created(m.Int64Histogram(prefix+"."+suffix,
			metric.WithUnit("{token}"),
			metric.WithDescription(desc+" Summed over "+scopeDesc+"."),
			metric.WithExplicitBucketBoundaries(bounds...)))
	}
	return tokenHistograms{
		input: hist("input_tokens",
			"Input (prompt) tokens, summing the prompt itself and the results of server-side tool calls. Prompt tokens served from a cache are part of the prompt count, so they are included here too.",
			experimentalInputTokenBuckets),
		output: hist("output_tokens",
			"Output (completion) tokens, summing candidate and reasoning tokens. The tokens a model spends emitting a tool call are candidate tokens, so they count here.",
			experimentalOutputTokenBuckets),
		total: hist("total_tokens",
			"Input plus output tokens, derived from those two rather than taken from the model-reported total.",
			experimentalInputTokenBuckets),
		cacheReadInput: hist("cache_read.input_tokens",
			"Input tokens served from a provider-managed cache.",
			experimentalInputTokenBuckets),
		reasoningOutput: hist("reasoning.output_tokens",
			"Output tokens spent on reasoning (chain-of-thought / extended thinking).",
			experimentalOutputTokenBuckets),
		toolInput: hist("tool.input_tokens",
			"Input tokens from server-side tool results the model fed back to itself within one request, such as code execution or search grounding. Zero for client-side function tools, whose responses arrive as ordinary content on the next request and bill as plain prompt tokens.",
			experimentalInputTokenBuckets),
	}
}

func (h *tokenHistograms) record(ctx context.Context, totals tokenusage.Usage, opt metric.MeasurementOption) {
	h.input.Record(ctx, totals.Input, opt)
	h.output.Record(ctx, totals.Output, opt)
	h.total.Record(ctx, totals.Total(), opt)
	h.cacheReadInput.Record(ctx, totals.CacheRead, opt)
	h.reasoningOutput.Record(ctx, totals.Reasoning, opt)
	h.toolInput.Record(ctx, totals.ToolInput, opt)
}

// defaultInstruments are created on the global provider at package
// initialization. They forward to the first provider the application installs
// later, so this works before telemetry setup runs. The global delegates only
// once: a later otel.SetMeterProvider does not move them.
var defaultInstruments = newInstruments(otel.GetMeterProvider())

// instrumentsOverride is atomic because goroutines a test leaves behind can
// still be recording when the next test swaps the provider.
var instrumentsOverride atomic.Pointer[instruments]

// inst returns every instrument ADK records into.
func inst() *instruments {
	if i := instrumentsOverride.Load(); i != nil {
		return i
	}
	return &defaultInstruments
}

type instruments struct {
	inferenceDuration            metric.Float64Histogram
	inferenceInputTokens         metric.Int64Histogram
	inferenceOutputTokens        metric.Int64Histogram
	usageInputTokens             metric.Int64Counter
	usageOutputTokens            metric.Int64Counter
	usageCacheReadInputTokens    metric.Int64Counter
	usageCacheWriteInputTokens   metric.Int64Counter
	usageReasoningOutputTokens   metric.Int64Counter
	timeToFirstChunk             metric.Float64Histogram
	timePerOutputChunk           metric.Float64Histogram
	executeToolDuration          metric.Float64Histogram
	invokeAgentDuration          metric.Float64Histogram
	invokeWorkflowDuration       metric.Float64Histogram
	invokeAgentInferenceCalls    metric.Int64Histogram
	invokeAgentToolCalls         metric.Int64Histogram
	invokeAgentTokens            tokenHistograms
	invokeWorkflowTokens         tokenHistograms
	invokeWorkflowInferenceCalls metric.Int64Histogram
	invokeWorkflowToolCalls      metric.Int64Histogram
	invokeWorkflowCompactions    metric.Int64Histogram
}

// newInstruments creates every instrument on one meter of the given provider.
func newInstruments(mp metric.MeterProvider) instruments {
	m := mp.Meter(meterName, metric.WithInstrumentationVersion(version.Version))
	return instruments{
		inferenceDuration: created(m.Float64Histogram("gen_ai.client.inference.duration",
			metric.WithUnit("s"),
			metric.WithDescription("GenAI client inference operation duration."),
			metric.WithExplicitBucketBoundaries(inferenceDurationBuckets...))),
		inferenceInputTokens: created(m.Int64Histogram("gen_ai.client.inference.operation.input_tokens",
			metric.WithUnit("{token}"),
			metric.WithDescription("The number of input (prompt) tokens used per inference operation."),
			metric.WithExplicitBucketBoundaries(inferenceTokenBuckets...))),
		inferenceOutputTokens: created(m.Int64Histogram("gen_ai.client.inference.operation.output_tokens",
			metric.WithUnit("{token}"),
			metric.WithDescription("The number of output (completion) tokens used per inference operation."),
			metric.WithExplicitBucketBoundaries(inferenceTokenBuckets...))),
		usageInputTokens: created(m.Int64Counter("gen_ai.client.inference.usage.input_tokens",
			metric.WithUnit("{token}"),
			metric.WithDescription("The number of input (prompt) tokens used, including cached tokens."))),
		usageOutputTokens: created(m.Int64Counter("gen_ai.client.inference.usage.output_tokens",
			metric.WithUnit("{token}"),
			metric.WithDescription("The number of output (completion) tokens used, including reasoning tokens."))),
		usageCacheReadInputTokens: created(m.Int64Counter("gen_ai.client.inference.usage.cache_read.input_tokens",
			metric.WithUnit("{token}"),
			metric.WithDescription("The number of input tokens served from a provider-managed cache."))),
		usageCacheWriteInputTokens: created(m.Int64Counter("gen_ai.client.inference.usage.cache_write.input_tokens",
			metric.WithUnit("{token}"),
			metric.WithDescription("The number of input tokens written to a provider-managed cache."))),
		usageReasoningOutputTokens: created(m.Int64Counter("gen_ai.client.inference.usage.reasoning.output_tokens",
			metric.WithUnit("{token}"),
			metric.WithDescription("The number of output tokens used for reasoning (e.g. chain-of-thought, extended thinking)."))),
		timeToFirstChunk: created(m.Float64Histogram("gen_ai.client.inference.time_to_first_chunk",
			metric.WithUnit("s"),
			metric.WithDescription("Time from the start of a logical inference operation to the first chunk in its streaming response."),
			metric.WithExplicitBucketBoundaries(inferenceDurationBuckets...))),
		timePerOutputChunk: created(m.Float64Histogram("gen_ai.client.inference.time_per_output_chunk",
			metric.WithUnit("s"),
			metric.WithDescription("Time per output chunk, recorded for each chunk received after the first one, measured as the time elapsed from the end of the previous chunk to the end of the current chunk."),
			metric.WithExplicitBucketBoundaries(inferenceDurationBuckets...))),
		executeToolDuration: created(m.Float64Histogram("gen_ai.execute_tool.duration",
			metric.WithUnit("s"),
			metric.WithDescription("The duration of a single tool execution."),
			metric.WithExplicitBucketBoundaries(inferenceDurationBuckets...))),
		invokeAgentDuration: created(m.Float64Histogram("gen_ai.invoke_agent.duration",
			metric.WithUnit("s"),
			metric.WithDescription("The end-to-end duration of a single in-process agent invocation, from the moment the invocation starts until the agent emits the last chunk of its final response or terminates with an error."),
			metric.WithExplicitBucketBoundaries(agentDurationBuckets...))),
		invokeWorkflowDuration: created(m.Float64Histogram("gen_ai.invoke_workflow.duration",
			metric.WithUnit("s"),
			metric.WithDescription("Records duration of GenAI workflow."),
			metric.WithExplicitBucketBoundaries(workflowDurationBuckets...))),
		invokeAgentInferenceCalls: created(m.Int64Histogram("gen_ai.invoke_agent.inference_calls",
			metric.WithUnit("{inference_call}"),
			metric.WithDescription("The number of inference (model) calls a GenAI agent makes during a single invocation."),
			metric.WithExplicitBucketBoundaries(callCountBuckets...))),
		invokeAgentToolCalls: created(m.Int64Histogram("gen_ai.invoke_agent.tool_calls",
			metric.WithUnit("{tool_call}"),
			metric.WithDescription("The number of tool calls a GenAI agent makes during a single invocation."),
			metric.WithExplicitBucketBoundaries(callCountBuckets...))),
		invokeAgentTokens:    newTokenHistograms(m, "adk.experimental.invoke_agent", "one agent invocation"),
		invokeWorkflowTokens: newTokenHistograms(m, "adk.experimental.invoke_workflow", "one workflow invocation, across every agent that ran in it"),
		invokeWorkflowInferenceCalls: created(m.Int64Histogram("adk.experimental.invoke_workflow.inference_calls",
			metric.WithUnit("1"),
			metric.WithDescription("Number of inference (model) calls over one workflow invocation, across every agent that ran in it."),
			metric.WithExplicitBucketBoundaries(experimentalCallCountBuckets...))),
		invokeWorkflowToolCalls: created(m.Int64Histogram("adk.experimental.invoke_workflow.tool_calls",
			metric.WithUnit("1"),
			metric.WithDescription("Number of tool calls over one workflow invocation, across every agent that ran in it. Includes the `transfer_to_agent` calls that route between them."),
			metric.WithExplicitBucketBoundaries(experimentalCallCountBuckets...))),
		invokeWorkflowCompactions: created(m.Int64Histogram("adk.experimental.invoke_workflow.compactions",
			metric.WithUnit("1"),
			metric.WithDescription("Number of conversation compactions over one workflow invocation, across every agent that ran in it. Counts every summary produced, including one the runner then discards because a newer turn changed the session meanwhile. Recorded whether or not the workflow compacted, so the share of turns that do is readable off the unnested datapoints."),
			metric.WithExplicitBucketBoundaries(experimentalCallCountBuckets...))),
	}
}

// created reports a failure to create an instrument to the OpenTelemetry
// error handler, and keeps the instrument the meter returned with the error,
// so that a metric that fails to register never fails the agent. The
// OpenTelemetry SDK returns a usable instrument alongside such an error.
func created[T any](instrument T, err error) T {
	if err != nil {
		otel.Handle(err)
	}
	return instrument
}

// OverrideMeterForTesting makes metrics record into the given provider until
// the test ends.
func OverrideMeterForTesting(t interface{ Cleanup(func()) }, mp metric.MeterProvider) {
	i := newInstruments(mp)
	original := instrumentsOverride.Swap(&i)
	t.Cleanup(func() { instrumentsOverride.Store(original) })
}

type typedError struct {
	err  error
	code string
}

func (e *typedError) Error() string { return e.err.Error() }
func (e *typedError) Unwrap() error { return e.err }

// WithErrorType annotates err with a low-cardinality error.type value while
// preserving its message and unwrap chain.
func WithErrorType(err error, code string) error {
	if err == nil || code == "" {
		return err
	}
	return &typedError{err: err, code: code}
}

// ErrorType returns the semconv error.type attribute for err, preferring an
// explicit error type annotation, then an API status code when err wraps a
// genai.APIError, else the Go error type name. Mirrors ADK Python:
// https://github.com/google/adk-python/blob/ed030cbf431ef6c12a2b3a75dcc7aff08378cb82/src/google/adk/telemetry/tracing.py#L183-L198
func ErrorType(err error) attribute.KeyValue {
	if typed, ok := errors.AsType[*typedError](err); ok {
		return semconv.ErrorTypeKey.String(typed.code)
	}
	if apiErr, ok := errors.AsType[genai.APIError](err); ok {
		return semconv.ErrorTypeKey.String(strconv.Itoa(apiErr.Code))
	}
	return semconv.ErrorType(err)
}
