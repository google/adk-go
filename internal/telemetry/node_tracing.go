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
	"fmt"
	"sync/atomic"

	"go.opentelemetry.io/otel/attribute"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"

	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

// gen_ai.operation.name attribute values for the agent / workflow /
// node spans. These mirror the values set by adk-python's
// node_tracing module.
const (
	invokeWorkflowOperationName = "invoke_workflow"
	invokeNodeOperationName     = "invoke_node"
)

// Attribute keys not yet in the Go semconv package; the string
// literals match the keys used by adk-python.
var (
	genAIWorkflowName   = attribute.Key("gen_ai.workflow.name")
	genAINodeName       = attribute.Key("gen_ai.node.name")
	genAIWorkflowNested = attribute.Key("gen_ai.workflow.nested")
)

// workflowScopeKey marks a context as running inside an invoke_workflow span.
type workflowScopeKey struct{}

type invocationScopeKey struct{}

// invocationScope identifies the span owned by this runner and, for workflow
// roots, the agent that runs within it without starting a second span.
type invocationScope struct {
	span     trace.Span
	workflow *agentinternal.State
}

// agentScopeKey stores the active agent invocation's direct call counters.
// Nested invoke_agent spans install a new scope; invoke_workflow spans clear it.
type agentScopeKey struct{}

// agentInvocationScope holds direct inference/tool call counters for an active
// invoke_agent span. Fields are atomic because parallel tool calls run
// concurrently.
type agentInvocationScope struct {
	inferenceCalls atomic.Int64
	toolCalls      atomic.Int64
}

// Operation is the internal sum-type which describes what can be used to start a span.
type Operation interface {
	isOperation()
}

// AgentLike is the minimal contract telemetry needs to describe a BaseAgent.
type AgentLike interface {
	Name() string
	Description() string
}

// WorkflowNodeLike is the minimal contract telemetry needs to describe a workflow BaseNode.
type WorkflowNodeLike interface {
	Name() string
}

// OperationAgent is the [Operation] variant for an agent invocation.
// concrete span name (invoke_agent vs invoke_workflow) is decided
// inside [StartNodeSpan] by peeking at the agent's internal
// State.AgentType.
type OperationAgent struct {
	Agent AgentLike
}

func (OperationAgent) isOperation() {}

// OperationNode is the [Operation] variant for a workflow BaseNode activation.
type OperationNode struct {
	Node WorkflowNodeLike
}

func (OperationNode) isOperation() {}

// InvocationContext is the minimal copy of agent.InvocationContext necessary for telemetry.
type InvocationContext interface {
	Session() session.Session
	InvocationID() string
}

// StartNodeSpan emits an OpenTelemetry span and returns a derived context with the new Span.
// Emits:
// - invoke_workflow <workflow_name> if provided with a workflow agent.
// - invoke_agent <agent_name> if provided with non-workflow agent.
// - invoke_node <node_name> if provided with a generic node.
// - otherwise doesn't start any new span and returns the input context unchanged.
func StartNodeSpan(ctx context.Context, ictx InvocationContext, op Operation) (context.Context, trace.Span) {
	switch o := op.(type) {
	case OperationAgent:
		if state := workflowState(o.Agent); state != nil {
			if scope, ok := ctx.Value(invocationScopeKey{}).(*invocationScope); ok && scope.workflow == state {
				// The runner ends this span after its callbacks and compaction.
				return context.WithValue(ctx, invocationScopeKey{}, nil), noop.Span{}
			}
			return startInvokeWorkflowSpan(ctx, o.Agent.Name(), sessionID(ictx))
		}
		return startInvokeAgentSpan(ctx, ictx, o.Agent)
	case OperationNode:
		return startInvokeNodeSpan(ctx, ictx, o.Node)
	default:
		return ctx, noop.Span{}
	}
}

func workflowState(a AgentLike) *agentinternal.State {
	internal, ok := a.(agentinternal.Agent)
	if !ok {
		return nil
	}
	state := agentinternal.Reveal(internal)
	if state.AgentType == agentinternal.TypeWorkflowAgent {
		return state
	}
	return nil
}

// sessionID returns ictx.Session().ID() or "" if the
// InvocationContext has no session attached. Tolerates nil
// sessions because workflow tests construct mock invocation
// contexts without one.
func sessionID(ictx InvocationContext) string {
	s := ictx.Session()
	if s == nil {
		return ""
	}
	return s.ID()
}

// metricErrorRecorder is implemented by span wrappers that carry an error to
// their corresponding duration metric when ended.
type metricErrorRecorder interface {
	recordMetricError(error)
}

// agentSpan wraps an invoke_agent span so End records its duration and call counts.
type agentSpan struct {
	timedSpan
	name            string
	emitsCallCounts bool
	scope           *agentInvocationScope
}

func (s *agentSpan) End(options ...trace.SpanEndOption) {
	if d, err, ok := s.end(options...); ok {
		recordInvokeAgentMetrics(s.ctx, s.name, s.emitsCallCounts, d, err, s.scope)
	}
}

// workflowSpan wraps an invoke_workflow span so End records its duration metric.
type workflowSpan struct {
	timedSpan
	name   string
	nested bool
}

func (s *workflowSpan) End(options ...trace.SpanEndOption) {
	if d, err, ok := s.end(options...); ok {
		recordInvokeWorkflowDuration(s.ctx, s.name, s.nested, d, err)
	}
}

func startInvokeAgentSpan(ctx context.Context, ictx InvocationContext, a AgentLike) (context.Context, trace.Span) {
	fallbackStart := platform.Now(ctx)
	spanCtx, span := tracer().Start(ctx, fmt.Sprintf("invoke_agent %s", a.Name()), trace.WithAttributes(
		gcpVertexAgentInvocationID.String(ictx.InvocationID()), // used by adk-web
		semconv.GenAIOperationNameInvokeAgent,
		semconv.GenAIAgentDescription(a.Description()),
		semconv.GenAIAgentName(a.Name()),
		semconv.GenAIConversationID(sessionID(ictx)),
	))
	scope := &agentInvocationScope{}
	spanCtx = context.WithValue(spanCtx, agentScopeKey{}, scope)
	return spanCtx, &agentSpan{
		timedSpan:       timedSpan{Span: span, ctx: spanCtx, fallbackStart: fallbackStart},
		name:            a.Name(),
		emitsCallCounts: agentEmitsCallCounts(a),
		scope:           scope,
	}
}

// startInvokeWorkflowSpan starts an invoke_workflow span, marked nested inside another one.
func startInvokeWorkflowSpan(ctx context.Context, name, conversationID string) (context.Context, trace.Span) {
	fallbackStart := platform.Now(ctx)
	nested := ctx.Value(workflowScopeKey{}) != nil
	attrs := []attribute.KeyValue{
		semconv.GenAIOperationNameKey.String(invokeWorkflowOperationName),
		genAIWorkflowName.String(name),
		semconv.GenAIConversationID(conversationID),
	}
	if nested && !useLegacySchema() {
		attrs = append(attrs, genAIWorkflowNested.Bool(true))
	}
	spanCtx, span := tracer().Start(ctx, fmt.Sprintf("invoke_workflow %s", name), trace.WithAttributes(attrs...))
	spanCtx = context.WithValue(spanCtx, workflowScopeKey{}, true)
	// Clear any enclosing agent scope so nested workflows do not count calls
	// against the caller agent.
	spanCtx = context.WithValue(spanCtx, agentScopeKey{}, nil)
	return spanCtx, &workflowSpan{
		timedSpan: timedSpan{Span: span, ctx: spanCtx, fallbackStart: fallbackStart},
		name:      name,
		nested:    nested,
	}
}

func startInvokeNodeSpan(ctx context.Context, ictx InvocationContext, n WorkflowNodeLike) (context.Context, trace.Span) {
	return tracer().Start(ctx, fmt.Sprintf("invoke_node %s", n.Name()), trace.WithAttributes(
		semconv.GenAIOperationNameKey.String(invokeNodeOperationName),
		genAINodeName.String(n.Name()),
		semconv.GenAIConversationID(sessionID(ictx)),
	))
}

// RecordPanicSpan opens a short dedicated node_panic span for a recovered
// panic, and ends it immediately. err is the generic error the panic is
// reported as, and panicErr the error carrying the panic value and the
// stack: the span is marked failed with err, and panicErr is recorded
// through RecordPanic, so only when content capture on spans is enabled.
// The span already on ctx is not a safe place for the record: it can be a
// no-op (a direct Run with a plain context, or a root the legacy schema
// opens no invoke_workflow span for), and when it is real it outlives the
// failed attempt, so an Error status there would mark a later-successful
// run failed. A fresh child span — a root span when ctx carries none —
// is exported under every supported configuration and owns its status.
func RecordPanicSpan(ctx context.Context, err, panicErr error) {
	_, span := tracer().Start(ctx, "node_panic")
	RecordPanic(span, panicErr)
	RecordError(span, err)
	span.End()
}
