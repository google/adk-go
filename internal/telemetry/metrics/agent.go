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

	"google.golang.org/adk/v2/internal/telemetry/errortype"
	"google.golang.org/adk/v2/internal/telemetry/experimental"
	"google.golang.org/adk/v2/internal/telemetry/tokenusage"
	"google.golang.org/adk/v2/internal/telemetry/toolscope"
	"google.golang.org/adk/v2/internal/telemetry/tooltype"
	"google.golang.org/adk/v2/internal/telemetry/workflowscope"
)

const invokeWorkflowOperationName = "invoke_workflow"

var (
	genAIWorkflowName            = attribute.Key("gen_ai.workflow.name")
	genAIWorkflowNested          = attribute.Key("gen_ai.workflow.nested")
	genAISkillName               = attribute.Key("gen_ai.skill.name")
	adkExperimentalRootAgentName = attribute.Key("adk.experimental.root_agent.name")
)

type agentScopeKey struct{}

// AgentScope holds direct inference, tool, skill-load, and token accumulators
// for one active invoke_agent span. Safe for concurrent use across parallel
// tool calls.
type AgentScope struct {
	inferenceCalls atomic.Int64
	toolCalls      atomic.Int64
	skillLoads     atomic.Int64
	tokens         tokenusage.Accumulator
	features       experimental.Features
}

func workflowOrEnvFeatures(ctx context.Context) experimental.Features {
	if ws := workflowscope.FromContext(ctx); ws != nil {
		return ws.Features()
	}
	return experimental.Read()
}

// WithAgentScope attaches a fresh AgentScope to ctx so direct inference, tool,
// skill-load, and token usage inside it are attributed to this agent invocation.
// When running inside a workflow scope, it inherits that workflow's experimental
// feature snapshot so mid-turn env changes cannot split one run.
func WithAgentScope(ctx context.Context) (context.Context, *AgentScope) {
	scope := &AgentScope{features: workflowOrEnvFeatures(ctx)}
	return context.WithValue(ctx, agentScopeKey{}, scope), scope
}

// ClearAgentScope removes any enclosing AgentScope from ctx so nested workflows
// and nested runners do not attribute calls to an outer agent.
func ClearAgentScope(ctx context.Context) context.Context {
	return context.WithValue(ctx, agentScopeKey{}, nil)
}

// CountInferenceCall increments the direct inference call count on the active
// AgentScope in ctx and, when experimental workflow metrics are enabled, every
// enclosing workflow scope.
func CountInferenceCall(ctx context.Context) {
	if s, ok := ctx.Value(agentScopeKey{}).(*AgentScope); ok {
		s.inferenceCalls.Add(1)
	}
	workflowscope.FromContext(ctx).AddInferenceCall()
}

// CountToolCall increments the direct tool call count on the active AgentScope
// in ctx and, when experimental workflow metrics are enabled, every enclosing
// workflow scope.
func CountToolCall(ctx context.Context) {
	if s, ok := ctx.Value(agentScopeKey{}).(*AgentScope); ok {
		s.toolCalls.Add(1)
	}
	workflowscope.FromContext(ctx).AddToolCall()
}

// CountSkillLoad increments the direct skill load count on the active
// AgentScope in ctx (when experimental skill metrics are enabled) and every
// enclosing workflow scope (when workflow and skill metrics are enabled).
func CountSkillLoad(ctx context.Context) {
	if s, ok := ctx.Value(agentScopeKey{}).(*AgentScope); ok && s.features.Has(experimental.Skills) {
		s.skillLoads.Add(1)
	}
	workflowscope.FromContext(ctx).AddSkillLoad()
}

func activeExperimentalFeatures(ctx context.Context) experimental.Features {
	if s, ok := ctx.Value(agentScopeKey{}).(*AgentScope); ok {
		return s.features
	}
	return workflowOrEnvFeatures(ctx)
}

// RecordSkillLoad increments adk.experimental.skill.loads when experimental
// skill metrics are enabled. Unconfirmed loads record "<hallucinated>" via
// [toolscope.MaybeHallucinated.Bounded] to keep metric cardinality bounded
// (including canceled loads, which omit error.type per ADK Go's cancellation
// convention).
func RecordSkillLoad(ctx context.Context, agentName string, skillName toolscope.MaybeHallucinated, err error) {
	if !activeExperimentalFeatures(ctx).Has(experimental.Skills) {
		return
	}
	attrs := make([]attribute.KeyValue, 0, 3)
	if agentName != "" {
		attrs = append(attrs, semconv.GenAIAgentName(agentName))
	}
	attrs = append(attrs, genAISkillName.String(skillName.Bounded()))
	if err != nil {
		attrs = append(attrs, errortype.Attribute(err))
	}
	inst().skillLoads.Add(ctx, 1, metric.WithAttributes(attrs...))
}

func accumulateTokens(ctx context.Context, usage tokenusage.Usage) {
	if !usage.Reported() {
		return
	}
	if s, ok := ctx.Value(agentScopeKey{}).(*AgentScope); ok && s.features.Has(experimental.TokenUsage) {
		s.tokens.Add(usage)
	}
	workflowscope.FromContext(ctx).AddTokens(usage)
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
		attrs = append(attrs, errortype.Attribute(params.Err))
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
// experimental per-agent token and skill-load histograms when opted in.
// Pure-delegating agents (EmitsCallCounts == false) omit invoke_agent.skill.loads
// to match gen_ai.invoke_agent.{inference_calls,tool_calls}, diverging from
// adk-python which emits 0 for every agent.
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
		attrs = append(attrs, errortype.Attribute(params.Err))
	}
	i.invokeAgentDuration.Record(ctx, params.Duration.Seconds(), metric.WithAttributes(attrs...))

	if params.Scope == nil {
		return
	}
	if params.Scope.features.Has(experimental.TokenUsage) {
		if totals, ok := params.Scope.tokens.Snapshot(); ok {
			i.invokeAgentTokens.record(ctx, totals, agentNameOpt(params.AgentName))
		}
	}
	if params.EmitsCallCounts && params.Scope.features.Has(experimental.Skills) {
		i.invokeAgentSkillLoads.Record(ctx, params.Scope.skillLoads.Load(), agentNameOpt(params.AgentName))
	}
}

func agentNameOpt(agentName string) metric.MeasurementOption {
	if agentName == "" {
		return metric.WithAttributes()
	}
	return metric.WithAttributes(semconv.GenAIAgentName(agentName))
}

func experimentalWorkflowAttrs(scope *workflowscope.Scope) []attribute.KeyValue {
	attrs := make([]attribute.KeyValue, 0, 3)
	if root := scope.RootAgentName(); root != "" {
		attrs = append(attrs, adkExperimentalRootAgentName.String(root))
	}
	if name := scope.WorkflowName(); name != "" {
		attrs = append(attrs, genAIWorkflowName.String(name))
	}
	// Always mark nested workflows so outer rollups stay separable regardless of schema.
	if scope.Nested() {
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
	// EmitCompactions records adk.experimental.invoke_workflow.compactions when
	// compaction metrics are enabled. Callers leave this false under the legacy
	// schema, where post-invocation compactions run outside any workflow scope.
	EmitCompactions bool
	// Scope carries experimental workflow rollups; experimental metrics always
	// mark nested from Scope's parent chain regardless of Nested.
	Scope    *workflowscope.Scope
	Duration time.Duration
	Err      error
}

// RecordInvokeWorkflow records gen_ai.invoke_workflow.duration and, when opted
// in via Scope, experimental per-workflow token, call-count, compaction, and
// skill-load rollups.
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
		attrs = append(attrs, errortype.Attribute(params.Err))
	}
	i := inst()
	i.invokeWorkflowDuration.Record(ctx, params.Duration.Seconds(), metric.WithAttributes(attrs...))

	if !params.Scope.Features().Has(experimental.Workflow) {
		return
	}
	expOpt := metric.WithAttributes(experimentalWorkflowAttrs(params.Scope)...)
	if totals, ok := params.Scope.Tokens(); ok {
		i.invokeWorkflowTokens.record(ctx, totals, expOpt)
	}
	i.invokeWorkflowInferenceCalls.Record(ctx, params.Scope.InferenceCalls(), expOpt)
	i.invokeWorkflowToolCalls.Record(ctx, params.Scope.ToolCalls(), expOpt)
	if params.EmitCompactions && params.Scope.Features().Has(experimental.Compaction) {
		i.invokeWorkflowCompactions.Record(ctx, params.Scope.Compactions(), expOpt)
	}
	if params.Scope.Features().Has(experimental.Skills) {
		i.invokeWorkflowSkillLoads.Record(ctx, params.Scope.SkillLoads(), expOpt)
	}
}
