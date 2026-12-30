// Copyright 2025 Google LLC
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

// Package telemetry implements telemetry for ADK.
//
// WARNING: telemetry provided by ADK (internal/telemetry package) may change (e.g. attributes and their names)
// because we're in process to standardize and unify telemetry across all ADKs.
package telemetry

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"sync/atomic"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/metric"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"
	tracenoop "go.opentelemetry.io/otel/trace/noop"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/modelmetadata"
	"google.golang.org/adk/v2/internal/telemetry/errortype"
	"google.golang.org/adk/v2/internal/telemetry/metrics"
	"google.golang.org/adk/v2/internal/telemetry/skilltelemetry"
	"google.golang.org/adk/v2/internal/telemetry/telemetryenv"
	"google.golang.org/adk/v2/internal/telemetry/toolscope"
	"google.golang.org/adk/v2/internal/telemetry/tooltype"
	"google.golang.org/adk/v2/internal/telemetry/workflowscope"
	"google.golang.org/adk/v2/internal/version"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

const (
	// systemName matches meterName in internal/telemetry/metrics/metrics.go.
	systemName = "gcp.vertex.agent"

	executeToolName = "execute_tool"
	mergeToolName   = "(merged tools)"

	// emptyToolContent replaces legacy tool arguments and results when content
	// capture on spans is off. The keys stay because the web UI reads them, as
	// in adk-python.
	emptyToolContent = "{}"
)

var (
	gcpVertexAgentToolCallArgsName  = attribute.Key("gcp.vertex.agent.tool_call_args")
	gcpVertexAgentEventID           = attribute.Key("gcp.vertex.agent.event_id")
	gcpVertexAgentToolResponseName  = attribute.Key("gcp.vertex.agent.tool_response")
	gcpVertexAgentInvocationID      = attribute.Key("gcp.vertex.agent.invocation_id")
	genAIUsageCacheReadInputTokens  = attribute.Key("gen_ai.usage.cache_read.input_tokens")
	genAIUsageCacheWriteInputTokens = attribute.Key("gen_ai.usage.cache_write.input_tokens")
	genAIUsageReasoningOutputTokens = attribute.Key("gen_ai.usage.reasoning.output_tokens")
	genAIToolCallArguments          = attribute.Key("gen_ai.tool.call.arguments")
	genAIToolCallResult             = attribute.Key("gen_ai.tool.call.result")
)

var defaultTracerProvider = otel.GetTracerProvider()

// tracerOverride is atomic because goroutines a test leaves behind, such as a
// live session's tool calls, can still be starting spans when the next test
// swaps the provider.
var tracerOverride atomic.Pointer[trace.TracerProvider]

func tracerProvider() trace.TracerProvider {
	if evalsToTrue(os.Getenv(telemetryenv.TracingDisabled)) {
		return tracenoop.NewTracerProvider()
	}
	if tp := tracerOverride.Load(); tp != nil {
		return *tp
	}
	return defaultTracerProvider
}

// tracer is looked up per use, since the schema URL follows the env.
func tracer() trace.Tracer {
	return tracerProvider().Tracer(
		systemName,
		trace.WithInstrumentationVersion(version.Version),
		trace.WithSchemaURL(schemaURL()),
	)
}

func schemaURL() string {
	if useLegacySchema() {
		return semconv.SchemaURL
	}
	// TODO(maxind): use semconv/v1.44.0 SchemaURL once otel-go ships it.
	return "https://opentelemetry.io/schemas/1.44.0"
}

// OverrideTracerForTesting makes tracing use tp until the test ends.
func OverrideTracerForTesting(t interface{ Cleanup(func()) }, tp trace.TracerProvider) {
	original := tracerOverride.Swap(&tp)
	t.Cleanup(func() { tracerOverride.Store(original) })
}

type GenerateContentParams struct {
	// ModelName is the name of the model being used for generation.
	ModelName string
	// InvocationID is the ID of the invocation.
	InvocationID string
	// Request is required.
	Request *model.LLMRequest
	Backend genai.Backend
	// Provider is the gen_ai.provider.name of the call, from
	// [genaiprovider.Resolve].
	Provider string
	// Stream reports whether the model was asked to stream. A call that is not
	// streamed ends at its one response, whether or not it reports a finish
	// reason. Unlike adk-python, which waits for the generator to finish, so
	// the tool a model without finish reasons asks for is not traced inside
	// the inference.
	Stream bool
}

// elapsed is the ended span's duration from its own timestamps, or
// fallbackEnd minus fallbackStart when the span does not expose them.
func elapsed(span trace.Span, fallbackStart, fallbackEnd time.Time) time.Duration {
	if s, ok := span.(interface {
		StartTime() time.Time
		EndTime() time.Time
	}); ok {
		// From wall-clock readings, without the monotonic one, so the result
		// equals the duration exporters compute from the span's timestamps
		// even when the system clock is adjusted while the span is open.
		return s.EndTime().Round(0).Sub(s.StartTime().Round(0))
	}
	return fallbackEnd.Sub(fallbackStart)
}

// startGenerateContentSpan starts a new semconv generate_content span.
func startGenerateContentSpan(ctx context.Context, params GenerateContentParams) (context.Context, trace.Span) {
	modelName := params.ModelName
	attrs := []attribute.KeyValue{
		// Used by adk-web, can be removed once it reads the invocation id from invoke_agent span.
		gcpVertexAgentInvocationID.String(params.InvocationID),
		semconv.GenAIOperationNameGenerateContent,
		semconv.GenAIRequestModel(modelName),
	}
	if !useLegacySchema() {
		attrs = append(attrs, genAIProviderName.String(params.Provider))
	}
	spanCtx, span := tracer().Start(ctx, fmt.Sprintf("generate_content %s", modelName), trace.WithAttributes(attrs...))
	// After the sampling decision, not before: converting a whole conversation
	// costs milliseconds, and on a span the sampler drops it buys nothing. The
	// conventions list the attributes worth having at span creation for
	// sampling, and content is not among them. Still before the model call, so
	// the prompt is on the span even when the call fails and no response is
	// ever traced. The experimental schema records it through [operationDetails].
	if useLegacySchema() && span.IsRecording() && captureContentOnSpans() {
		span.SetAttributes(spanContentAttributes(requestContent(params.Request))...)
	}
	return spanCtx, span
}

type generateContentResult struct {
	// Response is the latest response of the call.
	Response *model.LLMResponse
	EventID  string
	Error    error
	// Canceled reports that the call was canceled. A cancellation is not an
	// Error, but the call still reports finish reason error.
	Canceled bool
	// Responses are every response of the call, in order, ending with
	// Response. Nil means Response alone. The legacy schema reads only Response.
	Responses []*model.LLMResponse
	// RequestModel is the model name requested for the call, used as a
	// fallback for gen_ai.response.model when no response reports ModelVersion.
	RequestModel string
}

// finishErr is the error the finish reason reflects: Error, or a cancellation.
func (r generateContentResult) finishErr() error {
	if r.Error == nil && r.Canceled {
		return context.Canceled
	}
	return r.Error
}

func (r generateContentResult) responses() []*model.LLMResponse {
	if r.Responses == nil && r.Response != nil {
		return []*model.LLMResponse{r.Response}
	}
	return r.Responses
}

// responseModel returns the latest non-empty ModelVersion reported by the
// response(s), falling back to RequestModel when none is reported, matching
// adk-python's _response_model.
func (r generateContentResult) responseModel() string {
	if useLegacySchema() {
		if r.Response != nil && r.Response.ModelVersion != "" {
			return r.Response.ModelVersion
		}
		return r.RequestModel
	}
	for _, response := range slices.Backward(r.responses()) {
		if response.ModelVersion != "" {
			return response.ModelVersion
		}
	}
	return r.RequestModel
}

// usageResponse is the latest response that reports token usage, as a stream
// may repeat it on every chunk or put it on one.
func (r generateContentResult) usageResponse() *model.LLMResponse {
	if useLegacySchema() {
		if r.Response.UsageMetadata == nil {
			return nil
		}
		return r.Response
	}
	responses := r.responses()
	for _, response := range slices.Backward(responses) {
		if response.UsageMetadata != nil {
			return response
		}
	}
	return nil
}

// traceGenerateContentResult records the result of the generate_content operation, including token usage and finish reason.
func traceGenerateContentResult(span trace.Span, params generateContentResult) {
	if !span.IsRecording() {
		return
	}
	RecordError(span, params.Error)
	span.SetAttributes(generateContentResultAttributes(params)...)
	if captureContentOnSpans() {
		span.SetAttributes(spanContentAttributes(responseContent(params))...)
	}
}

// generateContentResultAttributes returns content-free result attributes.
func generateContentResultAttributes(params generateContentResult) []attribute.KeyValue {
	var attrs []attribute.KeyValue
	// Record a finish reason when the call produced a response or an error; a
	// nil response and nil error means there is no result to describe.
	if err := params.finishErr(); params.Response != nil || err != nil {
		finishReason := schemaFinishReason(params.Response, err)
		if !useLegacySchema() {
			// Omitted rather than guessed when the model reported none, as in
			// adk-python's _to_finish_reason.
			finishReason = reportedFinishReason(params.Response, err)
			// A stream can report STOP in a chunk of its own, after the chunks
			// that hold the tool calls, as Gemini 3 models do.
			if finishReason == finishStop && slices.ContainsFunc(params.Responses, func(r *model.LLMResponse) bool {
				return hasFunctionCall(r.Content)
			}) {
				finishReason = finishToolCall
			}
		}
		if finishReason != "" {
			attrs = append(attrs, semconv.GenAIResponseFinishReasons(finishReason))
		}
	}
	if params.Response == nil {
		return attrs
	}
	if params.EventID != "" {
		attrs = append(attrs, gcpVertexAgentEventID.String(params.EventID))
	}
	if model := params.responseModel(); model != "" {
		attrs = append(attrs, semconv.GenAIResponseModel(model))
	}
	if resp := params.usageResponse(); resp != nil {
		u := resp.UsageMetadata
		attrs = append(attrs,
			// Tool-use prompt tokens are reported separately from PromptTokenCount and
			// are billed as input, so they belong in gen_ai.usage.input_tokens. This
			// matches the semantic-conventions reference implementation for google-genai:
			// https://github.com/open-telemetry/semantic-conventions-genai/blob/main/reference/scenarios/google-genai/scenario.py
			semconv.GenAIUsageInputTokens(int(u.PromptTokenCount+u.ToolUsePromptTokenCount)),
			// According to OpenTelemetry Semantic Conventions:
			// https://github.com/open-telemetry/semantic-conventions/blob/v1.41.0/docs/registry/attributes/gen-ai.md
			// gen_ai.usage.reasoning.output_tokens (ThoughtsTokenCount) SHOULD be included in gen_ai.usage.output_tokens.
			semconv.GenAIUsageOutputTokens(int(u.CandidatesTokenCount+u.ThoughtsTokenCount)),
			genAIUsageCacheReadInputTokens.Int(int(u.CachedContentTokenCount)),
			genAIUsageReasoningOutputTokens.Int(int(u.ThoughtsTokenCount)),
		)
		if n, _ := resp.CustomMetadata[modelmetadata.AnthropicCacheCreationInputTokens].(int64); n > 0 {
			attrs = append(attrs, genAIUsageCacheWriteInputTokens.Int64(n))
		}
	}
	return attrs
}

// StartExecuteToolSpanParams contains parameters for [StartExecuteToolSpan].
type StartExecuteToolSpanParams struct {
	// ToolName is the name of the tool being executed.
	ToolName string
	// Args is the arguments of the tool call.
	Args map[string]any
	// AgentName is the name of the agent executing the tool.
	AgentName string
	// Tool is the tool being executed, or nil if no tool has the name.
	Tool any
}

// ExecuteToolSpan tracks an active execute_tool span, applies any attached
// skill span telemetry, and records gen_ai.execute_tool.duration when ended.
type ExecuteToolSpan struct {
	timed     timedSpan
	toolName  string
	toolType  tooltype.Type
	agentName string
	scope     *toolscope.Scope
}

// RecordError records a non-canceled error on the span and notes the first
// such error for gen_ai.execute_tool.duration.
func (s *ExecuteToolSpan) RecordError(err error) {
	s.timed.recordError(err)
}

// End applies any attached skill span attributes, ends the span, counts the
// tool call (and any skill load) against the enclosing agent and workflow
// scopes, and records gen_ai.execute_tool.duration and
// adk.experimental.skill.loads.
func (s *ExecuteToolSpan) End(options ...trace.SpanEndOption) {
	sk := s.scope.Skill()
	if s.timed.span.IsRecording() {
		if attrs := skilltelemetry.SpanAttributes(sk); len(attrs) > 0 {
			s.timed.span.SetAttributes(attrs...)
		}
	}
	if d, err, ok := s.timed.end(options...); ok {
		metrics.CountToolCall(s.timed.ctx)
		metrics.RecordExecuteToolDuration(s.timed.ctx, metrics.ExecuteToolParams{
			ToolName:  s.toolName,
			ToolType:  s.toolType,
			AgentName: s.agentName,
			Duration:  d,
			Err:       err,
		})
		if sk.Kind == toolscope.SkillKindLoad {
			metrics.CountSkillLoad(s.timed.ctx)
			metrics.RecordSkillLoad(s.timed.ctx, s.agentName, sk.Name, err)
		}
	}
}

// StartExecuteToolSpan starts a new semconv execute_tool span.
func StartExecuteToolSpan(ctx context.Context, params StartExecuteToolSpanParams) (context.Context, *ExecuteToolSpan) {
	fallbackStart := platform.Now(ctx)
	toolName := params.ToolName
	typ := tooltype.Resolve(params.Tool)
	attrs := []attribute.KeyValue{
		semconv.GenAIOperationNameExecuteTool,
		semconv.GenAIToolName(toolName),
	}
	legacy := useLegacySchema()
	if legacy {
		args := emptyToolContent
		if captureContentOnSpans() {
			args = safeSerialize(params.Args)
		}
		attrs = append(attrs, gcpVertexAgentToolCallArgsName.String(args))
	} else {
		if params.AgentName != "" {
			attrs = append(attrs, semconv.GenAIAgentName(params.AgentName))
		}
		if typ != "" {
			attrs = append(attrs, semconv.GenAIToolType(string(typ)))
		}
	}
	spanCtx, span := tracer().Start(ctx, fmt.Sprintf("execute_tool %s", toolName), trace.WithAttributes(attrs...))
	if !legacy && params.Args != nil && span.IsRecording() && captureContentOnSpans() {
		span.SetAttributes(spanContentAttributes([]contentAttr{{genAIToolCallArguments, toolPayload(params.Args)}})...)
	}
	scope := toolscope.New()
	spanCtx = toolscope.NewContext(spanCtx, scope)
	return spanCtx, &ExecuteToolSpan{
		timed:     timedSpan{span: span, ctx: spanCtx, fallbackStart: fallbackStart},
		toolName:  toolName,
		toolType:  typ,
		agentName: params.AgentName,
		scope:     scope,
	}
}

type TraceToolResultParams struct {
	// ToolDescription is a brief description of the tool's purpose.
	Description   string
	ResponseEvent *session.Event
	Error         error
}

// TraceToolResult records the tool execution events.
func TraceToolResult(span *ExecuteToolSpan, params TraceToolResultParams) {
	span.RecordError(params.Error)
	// A span that does not record drops all of it, the serialized response
	// included.
	if !span.timed.span.IsRecording() {
		return
	}

	attributes := []attribute.KeyValue{
		semconv.GenAIOperationNameKey.String(executeToolName),
		semconv.GenAIToolDescriptionKey.String(params.Description),
	}

	var functionResponse *genai.FunctionResponse
	if params.ResponseEvent != nil {
		if params.ResponseEvent.ID != "" {
			attributes = append(attributes, gcpVertexAgentEventID.String(params.ResponseEvent.ID))
		}
		if c := params.ResponseEvent.LLMResponse.Content; c != nil && len(c.Parts) > 0 {
			functionResponse = c.Parts[0].FunctionResponse
		}
	}

	if !useLegacySchema() {
		if functionResponse != nil {
			if functionResponse.ID != "" {
				attributes = append(attributes, semconv.GenAIToolCallID(functionResponse.ID))
			}
			if captureContentOnSpans() && functionResponse.Response != nil && params.Error == nil {
				attributes = append(attributes, spanContentAttributes([]contentAttr{{genAIToolCallResult, toolPayload(functionResponse.Response)}})...)
			}
		}
		span.timed.span.SetAttributes(attributes...)
		return
	}

	capture := captureContentOnSpans()
	toolCallID := "<not specified>"
	toolResponse := emptyToolContent
	if capture {
		toolResponse = "<not specified>"
	}
	if functionResponse != nil {
		if functionResponse.ID != "" {
			toolCallID = functionResponse.ID
		}
		if capture && functionResponse.Response != nil {
			toolResponse = safeSerialize(functionResponse.Response)
		}
	}
	attributes = append(attributes,
		semconv.GenAIToolCallID(toolCallID),
		gcpVertexAgentToolResponseName.String(toolResponse))
	span.timed.span.SetAttributes(attributes...)
}

// RecordError marks span failed with err, and in the experimental schema adds
// error.type. A nil or canceled err records nothing. Every span set to ERROR
// goes through it.
func RecordError(span trace.Span, err error) {
	if err = notCanceledError(err); err == nil {
		return
	}
	span.RecordError(err)
	span.SetStatus(codes.Error, err.Error())
	if !useLegacySchema() {
		span.SetAttributes(errortype.Attribute(err))
	}
}

// RecordPanic records err, the error for a recovered panic, as an exception on
// span when content capture on spans is enabled. Otherwise it records nothing,
// because the text of err carries the panic value, which may be user data, and
// the goroutine stack.
func RecordPanic(span trace.Span, err error) {
	if captureContentOnSpans() {
		span.RecordError(err)
	}
}

// OverrideMeterForTesting makes metrics record into the given provider until
// the test ends.
func OverrideMeterForTesting(t interface{ Cleanup(func()) }, mp metric.MeterProvider) {
	metrics.OverrideMeterForTesting(t, mp)
}

// CountCompaction records one produced compaction summary against every
// enclosing workflow scope when experimental workflow compaction metrics are
// enabled.
func CountCompaction(ctx context.Context) {
	workflowscope.FromContext(ctx).AddCompaction()
}

// StartTrace starts a new span with the given name.
func StartTrace(ctx context.Context, traceName string) (context.Context, trace.Span) {
	return tracer().Start(ctx, traceName)
}

// TraceMergedToolCallsResult records the result of the merged tool calls, including status and tool execution events.
func TraceMergedToolCallsResult(span trace.Span, fnResponseEvent *session.Event, err error) {
	// A span that does not record drops all of it, the serialized event
	// included.
	if !span.IsRecording() {
		return
	}
	RecordError(span, err)
	attributes := []attribute.KeyValue{
		semconv.GenAIOperationNameKey.String(executeToolName),
		semconv.GenAIToolNameKey.String(mergeToolName),
		semconv.GenAIToolDescriptionKey.String(mergeToolName),
	}
	if useLegacySchema() {
		toolResponse := emptyToolContent
		if captureContentOnSpans() {
			toolResponse = safeSerialize(fnResponseEvent)
		}
		attributes = append(attributes,
			gcpVertexAgentToolCallArgsName.String("N/A"),
			gcpVertexAgentToolResponseName.String(toolResponse))
	}
	if fnResponseEvent != nil {
		attributes = append(attributes, gcpVertexAgentEventID.String(fnResponseEvent.ID))
	}
	span.SetAttributes(attributes...)
}

func safeSerialize(obj any) string {
	dump, err := json.Marshal(obj)
	if err != nil {
		return "<not serializable>"
	}
	return string(dump)
}
