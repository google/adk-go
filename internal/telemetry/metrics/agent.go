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
	"sync/atomic"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"

	"google.golang.org/adk/v2/internal/telemetry/experimental"
	"google.golang.org/adk/v2/internal/telemetry/tokenusage"
	"google.golang.org/adk/v2/internal/telemetry/tooltype"
)

const invokeWorkflowOperationName = "invoke_workflow"

var (
	genAIWorkflowName            = attribute.Key("gen_ai.workflow.name")
	genAIWorkflowNested          = attribute.Key("gen_ai.workflow.nested")
	adkExperimentalRootAgentName = attribute.Key("adk.experimental.root_agent.name")
)

type workflowScopeKey struct{}

// WorkflowScope holds inclusive totals for one active invoke_workflow span and
// links to any enclosing workflow so nested activity rolls up to every
// ancestor. Nested scopes inherit their root's feature snapshot. Safe for
// concurrent use across parallel branches.
type WorkflowScope struct {
	parent         *WorkflowScope
	rootAgentName  string
	workflowName   string
	features       experimental.Features
	inferenceCalls atomic.Int64
	toolCalls      atomic.Int64
	tokens         tokenusage.Accumulator
}

func workflowScopeFromContext(ctx context.Context) *WorkflowScope {
	s, _ := ctx.Value(workflowScopeKey{}).(*WorkflowScope)
	return s
}

// HasWorkflowScope reports whether ctx is running inside an active workflow
// scope.
func HasWorkflowScope(ctx context.Context) bool {
	return workflowScopeFromContext(ctx) != nil
}

// WithWorkflowScope attaches a fresh WorkflowScope to ctx, inheriting the
// enclosing workflow's rootAgentName and experimental feature snapshot when
// nested.
func WithWorkflowScope(ctx context.Context, workflowName string) (context.Context, *WorkflowScope) {
	enclosing := workflowScopeFromContext(ctx)
	rootAgentName := workflowName
	var features experimental.Features
	if enclosing != nil {
		rootAgentName = enclosing.rootAgentName
		features = enclosing.features
	} else {
		features = experimental.Read()
	}
	scope := &WorkflowScope{
		parent:        enclosing,
		rootAgentName: rootAgentName,
		workflowName:  workflowName,
		features:      features,
	}
	return context.WithValue(ctx, workflowScopeKey{}, scope), scope
}

type agentScopeKey struct{}

// AgentScope holds direct inference, tool, and token accumulators for one
// active invoke_agent span. Safe for concurrent use across parallel tool calls.
type AgentScope struct {
	inferenceCalls atomic.Int64
	toolCalls      atomic.Int64
	tokens         tokenusage.Accumulator
	features       experimental.Features
}

// WithAgentScope attaches a fresh AgentScope to ctx so direct inference, tool,
// and token usage inside it are attributed to this agent invocation. When
// running inside a WorkflowScope, it inherits that workflow's experimental
// feature snapshot so mid-turn env changes cannot split one run.
func WithAgentScope(ctx context.Context) (context.Context, *AgentScope) {
	var features experimental.Features
	if ws := workflowScopeFromContext(ctx); ws != nil {
		features = ws.features
	} else {
		features = experimental.Read()
	}
	scope := &AgentScope{features: features}
	return context.WithValue(ctx, agentScopeKey{}, scope), scope
}

// ClearAgentScope removes any enclosing AgentScope from ctx so nested workflows
// and nested runners do not attribute calls to an outer agent.
func ClearAgentScope(ctx context.Context) context.Context {
	return context.WithValue(ctx, agentScopeKey{}, nil)
}

// CountInferenceCall increments the direct inference call count on the active
// AgentScope in ctx and, when experimental workflow metrics are enabled, every
// enclosing WorkflowScope.
func CountInferenceCall(ctx context.Context) {
	if s, ok := ctx.Value(agentScopeKey{}).(*AgentScope); ok {
		s.inferenceCalls.Add(1)
	}
	if ws := workflowScopeFromContext(ctx); ws != nil && ws.features.Has(experimental.Workflow) {
		for ; ws != nil; ws = ws.parent {
			ws.inferenceCalls.Add(1)
		}
	}
}

// CountToolCall increments the direct tool call count on the active AgentScope
// in ctx and, when experimental workflow metrics are enabled, every enclosing
// WorkflowScope.
func CountToolCall(ctx context.Context) {
	if s, ok := ctx.Value(agentScopeKey{}).(*AgentScope); ok {
		s.toolCalls.Add(1)
	}
	if ws := workflowScopeFromContext(ctx); ws != nil && ws.features.Has(experimental.Workflow) {
		for ; ws != nil; ws = ws.parent {
			ws.toolCalls.Add(1)
		}
	}
}

func accumulateTokens(ctx context.Context, usage tokenusage.Usage) {
	if !usage.Reported() {
		return
	}
	if s, ok := ctx.Value(agentScopeKey{}).(*AgentScope); ok && s.features.Has(experimental.TokenUsage) {
		s.tokens.Add(usage)
	}
	if ws := workflowScopeFromContext(ctx); ws != nil && ws.features.Has(experimental.Workflow|experimental.TokenUsage) {
		for ; ws != nil; ws = ws.parent {
			ws.tokens.Add(usage)
		}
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

	if params.Scope != nil && params.Scope.features.Has(experimental.TokenUsage) {
		if totals, ok := params.Scope.tokens.Snapshot(); ok {
			var tokenAttrs []attribute.KeyValue
			if params.AgentName != "" {
				tokenAttrs = append(tokenAttrs, semconv.GenAIAgentName(params.AgentName))
			}
			i.invokeAgentTokens.record(ctx, totals, metric.WithAttributes(tokenAttrs...))
		}
	}
}

func experimentalWorkflowAttrs(scope *WorkflowScope) []attribute.KeyValue {
	attrs := make([]attribute.KeyValue, 0, 3)
	if scope.rootAgentName != "" {
		attrs = append(attrs, adkExperimentalRootAgentName.String(scope.rootAgentName))
	}
	if scope.workflowName != "" {
		attrs = append(attrs, genAIWorkflowName.String(scope.workflowName))
	}
	// Always mark nested workflows so outer rollups stay separable regardless of schema.
	if scope.parent != nil {
		attrs = append(attrs, genAIWorkflowNested.Bool(true))
	}
	return attrs
}

// InvokeWorkflowParams describes one completed workflow invocation for
// RecordInvokeWorkflow.
type InvokeWorkflowParams struct {
	WorkflowName string
	// Nested sets gen_ai.workflow.nested on gen_ai.invoke_workflow.duration
	// (caller gates this on the active telemetry schema).
	Nested bool
	// Scope carries experimental workflow rollups; experimental metrics always
	// mark nested from Scope's parent chain regardless of Nested.
	Scope    *WorkflowScope
	Duration time.Duration
	Err      error
}

// RecordInvokeWorkflow records gen_ai.invoke_workflow.duration and, when opted
// in via Scope, experimental per-workflow token and call-count rollups.
func RecordInvokeWorkflow(ctx context.Context, params InvokeWorkflowParams) {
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
	i := inst()
	i.invokeWorkflowDuration.Record(ctx, params.Duration.Seconds(), metric.WithAttributes(attrs...))

	if params.Scope == nil || !params.Scope.features.Has(experimental.Workflow) {
		return
	}
	expOpt := metric.WithAttributes(experimentalWorkflowAttrs(params.Scope)...)
	if params.Scope.features.Has(experimental.TokenUsage) {
		if totals, ok := params.Scope.tokens.Snapshot(); ok {
			i.invokeWorkflowTokens.record(ctx, totals, expOpt)
		}
	}
	i.invokeWorkflowInferenceCalls.Record(ctx, params.Scope.inferenceCalls.Load(), expOpt)
	i.invokeWorkflowToolCalls.Record(ctx, params.Scope.toolCalls.Load(), expOpt)
}
