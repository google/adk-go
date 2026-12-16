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
	"sync"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"

	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/telemetry/tooltype"
	"google.golang.org/adk/v2/platform"
)

// timedSpan holds the state shared by metric-bearing spans: the underlying
// trace span, fallback clock timing, first non-canceled error capture, and
// concurrent-safe idempotent End.
type timedSpan struct {
	span          trace.Span
	ctx           context.Context
	fallbackStart time.Time
	mu            sync.Mutex
	err           error
	ended         bool
}

func (s *timedSpan) recordError(err error) {
	if err = notCanceledError(err); err == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ended || s.err != nil {
		return
	}
	s.err = err
	RecordError(s.span, err)
}

func (s *timedSpan) end(options ...trace.SpanEndOption) (time.Duration, error, bool) {
	s.mu.Lock()
	if s.ended {
		s.mu.Unlock()
		return 0, nil, false
	}
	s.ended = true
	err := s.err
	s.mu.Unlock()
	s.span.End(options...)
	return elapsed(s.span, s.fallbackStart, platform.Now(s.ctx)), err, true
}

func countInferenceCall(ctx context.Context) {
	if s, ok := ctx.Value(agentScopeKey{}).(*agentInvocationScope); ok {
		s.inferenceCalls.Add(1)
	}
}

func countToolCall(ctx context.Context) {
	if s, ok := ctx.Value(agentScopeKey{}).(*agentInvocationScope); ok {
		s.toolCalls.Add(1)
	}
}

// agentEmitsCallCounts reports whether an invocation of a should emit
// gen_ai.invoke_agent.{inference_calls,tool_calls}, including zero counts.
// Pure orchestrators and remote agents only delegate and never issue direct
// calls, so they omit call-count metrics.
func agentEmitsCallCounts(a AgentLike) bool {
	internal, ok := a.(agentinternal.Agent)
	if !ok {
		return true
	}
	switch agentinternal.Reveal(internal).AgentType {
	case agentinternal.TypeSequentialAgent,
		agentinternal.TypeLoopAgent,
		agentinternal.TypeParallelAgent,
		agentinternal.TypeRemoteAgent:
		return false
	default:
		return true
	}
}

func recordExecuteToolDuration(ctx context.Context, toolName string, typ tooltype.Type, agentName string, d time.Duration, err error) {
	attrs := []attribute.KeyValue{semconv.GenAIToolName(toolName)}
	if agentName != "" {
		attrs = append(attrs, semconv.GenAIAgentName(agentName))
	}
	if typ != "" {
		attrs = append(attrs, semconv.GenAIToolType(string(typ)))
	}
	if err != nil {
		attrs = append(attrs, errorType(err))
	}
	inst().executeToolDuration.Record(ctx, d.Seconds(), metric.WithAttributes(attrs...))
}

func recordInvokeAgentMetrics(ctx context.Context, agentName string, emitsCallCounts bool, d time.Duration, err error, scope *agentInvocationScope) {
	attrs := []attribute.KeyValue{semconv.GenAIOperationNameInvokeAgent}
	if agentName != "" {
		attrs = append(attrs, semconv.GenAIAgentName(agentName))
	}
	i := inst()
	if emitsCallCounts {
		var infCalls, toolCalls int64
		if scope != nil {
			infCalls = scope.inferenceCalls.Load()
			toolCalls = scope.toolCalls.Load()
		}
		callOpt := metric.WithAttributes(attrs...)
		i.invokeAgentInferenceCalls.Record(ctx, infCalls, callOpt)
		i.invokeAgentToolCalls.Record(ctx, toolCalls, callOpt)
	}
	if err != nil {
		attrs = append(attrs, errorType(err))
	}
	i.invokeAgentDuration.Record(ctx, d.Seconds(), metric.WithAttributes(attrs...))
}

func recordInvokeWorkflowDuration(ctx context.Context, workflowName string, nested bool, d time.Duration, err error) {
	attrs := []attribute.KeyValue{
		semconv.GenAIOperationNameKey.String(invokeWorkflowOperationName),
	}
	if workflowName != "" {
		attrs = append(attrs, genAIWorkflowName.String(workflowName))
	}
	if nested && !useLegacySchema() {
		attrs = append(attrs, genAIWorkflowNested.Bool(true))
	}
	if err != nil {
		attrs = append(attrs, errorType(err))
	}
	inst().invokeWorkflowDuration.Record(ctx, d.Seconds(), metric.WithAttributes(attrs...))
}
