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
	"sync"
	"sync/atomic"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"

	"google.golang.org/adk/v2/internal/telemetry/tokenusage"
	"google.golang.org/adk/v2/internal/telemetry/tooltype"
)

const invokeWorkflowOperationName = "invoke_workflow"

var (
	genAIWorkflowName   = attribute.Key("gen_ai.workflow.name")
	genAIWorkflowNested = attribute.Key("gen_ai.workflow.nested")
)

// tokenTotals holds the five token counters rolled up by experimental metrics.
type tokenTotals struct {
	input     int64
	output    int64
	cacheRead int64
	reasoning int64
	toolInput int64
}

func (t tokenTotals) total() int64   { return t.input + t.output }
func (t tokenTotals) reported() bool { return t.input != 0 || t.output != 0 }

// tokenAccumulator sums reported token usage across concurrent calls in one scope.
type tokenAccumulator struct {
	mu     sync.Mutex
	totals tokenTotals
}

func (a *tokenAccumulator) add(u tokenusage.Usage) {
	a.mu.Lock()
	a.totals.input += u.Input
	a.totals.output += u.Output
	a.totals.cacheRead += u.CacheRead
	a.totals.reasoning += u.Reasoning
	a.totals.toolInput += u.ToolInput
	a.mu.Unlock()
}

func (a *tokenAccumulator) snapshot() (tokenTotals, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.totals, a.totals.reported()
}

type agentScopeKey struct{}

// AgentScope holds direct inference, tool, and token accumulators for one
// active invoke_agent span. Safe for concurrent use across parallel tool calls.
type AgentScope struct {
	inferenceCalls atomic.Int64
	toolCalls      atomic.Int64
	tokens         tokenAccumulator
	features       experimentalFeatures
}

// WithAgentScope attaches a fresh AgentScope to ctx so direct inference, tool,
// and token usage inside it are attributed to this agent invocation.
func WithAgentScope(ctx context.Context) (context.Context, *AgentScope) {
	scope := &AgentScope{features: readExperimentalFeatures()}
	return context.WithValue(ctx, agentScopeKey{}, scope), scope
}

// ClearAgentScope removes any enclosing AgentScope from ctx so nested workflows
// and nested runners do not attribute calls to an outer agent.
func ClearAgentScope(ctx context.Context) context.Context {
	return context.WithValue(ctx, agentScopeKey{}, nil)
}

// CountInferenceCall increments the direct inference call count on the active
// AgentScope in ctx, if any.
func CountInferenceCall(ctx context.Context) {
	if s, ok := ctx.Value(agentScopeKey{}).(*AgentScope); ok {
		s.inferenceCalls.Add(1)
	}
}

// CountToolCall increments the direct tool call count on the active AgentScope
// in ctx, if any.
func CountToolCall(ctx context.Context) {
	if s, ok := ctx.Value(agentScopeKey{}).(*AgentScope); ok {
		s.toolCalls.Add(1)
	}
}

func accumulateTokens(ctx context.Context, usage tokenusage.Usage) {
	if !usage.Reported() {
		return
	}
	if s, ok := ctx.Value(agentScopeKey{}).(*AgentScope); ok && s.features.has(featureTokenUsage) {
		s.tokens.add(usage)
	}
}

// ExecuteToolParams describes one completed tool execution for
// RecordExecuteToolDuration.
type ExecuteToolParams struct {
	ToolName  string
	ToolType  tooltype.Type
	AgentName string
	Duration  time.Duration
	Err       error
}

// RecordExecuteToolDuration records gen_ai.execute_tool.duration.
func RecordExecuteToolDuration(ctx context.Context, params ExecuteToolParams) {
	attrs := []attribute.KeyValue{semconv.GenAIToolName(params.ToolName)}
	if params.AgentName != "" {
		attrs = append(attrs, semconv.GenAIAgentName(params.AgentName))
	}
	if params.ToolType != "" {
		attrs = append(attrs, semconv.GenAIToolType(string(params.ToolType)))
	}
	if params.Err != nil {
		attrs = append(attrs, ErrorType(params.Err))
	}
	inst().executeToolDuration.Record(ctx, params.Duration.Seconds(), metric.WithAttributes(attrs...))
}

// InvokeAgentParams describes one completed agent invocation for
// RecordInvokeAgent.
type InvokeAgentParams struct {
	AgentName       string
	EmitsCallCounts bool
	Scope           *AgentScope
	Duration        time.Duration
	Err             error
}

// RecordInvokeAgent records gen_ai.invoke_agent.duration,
// gen_ai.invoke_agent.{inference_calls,tool_calls} when enabled, and
// experimental per-agent token histograms when opted in.
func RecordInvokeAgent(ctx context.Context, params InvokeAgentParams) {
	attrs := []attribute.KeyValue{semconv.GenAIOperationNameInvokeAgent}
	if params.AgentName != "" {
		attrs = append(attrs, semconv.GenAIAgentName(params.AgentName))
	}
	i := inst()
	if params.EmitsCallCounts {
		var infCalls, toolCalls int64
		if params.Scope != nil {
			infCalls = params.Scope.inferenceCalls.Load()
			toolCalls = params.Scope.toolCalls.Load()
		}
		callOpt := metric.WithAttributes(attrs...)
		i.invokeAgentInferenceCalls.Record(ctx, infCalls, callOpt)
		i.invokeAgentToolCalls.Record(ctx, toolCalls, callOpt)
	}
	if params.Err != nil {
		attrs = append(attrs, ErrorType(params.Err))
	}
	i.invokeAgentDuration.Record(ctx, params.Duration.Seconds(), metric.WithAttributes(attrs...))

	if params.Scope != nil && params.Scope.features.has(featureTokenUsage) {
		if totals, ok := params.Scope.tokens.snapshot(); ok {
			var tokenAttrs []attribute.KeyValue
			if params.AgentName != "" {
				tokenAttrs = append(tokenAttrs, semconv.GenAIAgentName(params.AgentName))
			}
			i.invokeAgentTokens.record(ctx, totals, metric.WithAttributes(tokenAttrs...))
		}
	}
}

// InvokeWorkflowParams describes one completed workflow invocation for
// RecordInvokeWorkflowDuration.
type InvokeWorkflowParams struct {
	WorkflowName string
	Nested       bool
	Duration     time.Duration
	Err          error
}

// RecordInvokeWorkflowDuration records gen_ai.invoke_workflow.duration.
func RecordInvokeWorkflowDuration(ctx context.Context, params InvokeWorkflowParams) {
	attrs := []attribute.KeyValue{
		semconv.GenAIOperationNameKey.String(invokeWorkflowOperationName),
	}
	if params.WorkflowName != "" {
		attrs = append(attrs, genAIWorkflowName.String(params.WorkflowName))
	}
	if params.Nested {
		attrs = append(attrs, genAIWorkflowNested.Bool(true))
	}
	if params.Err != nil {
		attrs = append(attrs, ErrorType(params.Err))
	}
	inst().invokeWorkflowDuration.Record(ctx, params.Duration.Seconds(), metric.WithAttributes(attrs...))
}
