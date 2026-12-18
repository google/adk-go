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
	"sync"
	"time"

	"go.opentelemetry.io/otel/attribute"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"

	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/telemetry/metrics"
	"google.golang.org/adk/v2/internal/telemetry/toolscope"
	"google.golang.org/adk/v2/internal/telemetry/workflowscope"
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

type invocationScopeKey struct{}

// invocationScope identifies the span owned by this runner and, for workflow
// roots, the agent that runs within it without starting a second span.
type invocationScope struct {
	span     trace.Span
	workflow *agentinternal.State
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

// StartNodeSpan emits an OpenTelemetry invoke_node span and returns a derived
// context with the new Span.
func StartNodeSpan(ctx context.Context, ictx InvocationContext, op Operation) (context.Context, trace.Span) {
	switch o := op.(type) {
	case OperationNode:
		return startInvokeNodeSpan(ctx, ictx, o.Node)
	default:
		return ctx, noop.Span{}
	}
}

func startAgentSpan(ctx context.Context, ictx InvocationContext, a AgentLike) (context.Context, *InvocationSpan) {
	if state := workflowState(a); state != nil {
		if scope, ok := ctx.Value(invocationScopeKey{}).(*invocationScope); ok && scope.workflow == state {
			// The runner ends this span after its callbacks and compaction.
			return context.WithValue(ctx, invocationScopeKey{}, nil), &InvocationSpan{timed: timedSpan{span: noop.Span{}}}
		}
		return startInvokeWorkflowSpan(ctx, a.Name(), sessionID(ictx))
	}
	return startInvokeAgentSpan(ctx, ictx, a)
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

// InvocationSpan tracks an active invocation, agent, or workflow span and
// records its duration and any enabled rollup metrics when ended.
type InvocationSpan struct {
	timed timedSpan
	onEnd func(d time.Duration, err error)
}

// RecordError records a non-canceled error on the span and notes the first
// such error for the invocation's duration metric.
func (s *InvocationSpan) RecordError(err error) {
	s.timed.recordError(err)
}

// End ends the span and records the matching invocation metric once.
func (s *InvocationSpan) End(options ...trace.SpanEndOption) {
	if d, err, ok := s.timed.end(options...); ok && s.onEnd != nil {
		s.onEnd(d, err)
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

func startInvokeAgentSpan(ctx context.Context, ictx InvocationContext, a AgentLike) (context.Context, *InvocationSpan) {
	fallbackStart := platform.Now(ctx)
	name := a.Name()
	spanCtx, span := tracer().Start(ctx, fmt.Sprintf("invoke_agent %s", name), trace.WithAttributes(
		gcpVertexAgentInvocationID.String(ictx.InvocationID()), // used by adk-web
		semconv.GenAIOperationNameInvokeAgent,
		semconv.GenAIAgentDescription(a.Description()),
		semconv.GenAIAgentName(name),
		semconv.GenAIConversationID(sessionID(ictx)),
	))
	spanCtx, scope := metrics.WithAgentScope(spanCtx)
	spanCtx = toolscope.NewContext(spanCtx, nil)
	emitsCallCounts := agentEmitsCallCounts(a)
	return spanCtx, &InvocationSpan{
		timed: timedSpan{span: span, ctx: spanCtx, fallbackStart: fallbackStart},
		onEnd: func(d time.Duration, err error) {
			metrics.RecordInvokeAgent(spanCtx, metrics.InvokeAgentParams{
				AgentName:       name,
				EmitsCallCounts: emitsCallCounts,
				Scope:           scope,
				Duration:        d,
				Err:             err,
			})
		},
	}
}

// startInvokeWorkflowSpan starts an invoke_workflow span, marked nested inside another one.
func startInvokeWorkflowSpan(ctx context.Context, name, conversationID string) (context.Context, *InvocationSpan) {
	fallbackStart := platform.Now(ctx)
	parent := workflowscope.FromContext(ctx)
	nested := parent != nil
	attrs := []attribute.KeyValue{
		semconv.GenAIOperationNameKey.String(invokeWorkflowOperationName),
		genAIWorkflowName.String(name),
		semconv.GenAIConversationID(conversationID),
	}
	if nested && !useLegacySchema() {
		attrs = append(attrs, genAIWorkflowNested.Bool(true))
	}
	spanCtx, span := tracer().Start(ctx, fmt.Sprintf("invoke_workflow %s", name), trace.WithAttributes(attrs...))
	scope := workflowscope.New(parent, name)
	spanCtx = workflowscope.NewContext(spanCtx, scope)
	spanCtx = metrics.ClearAgentScope(spanCtx)
	spanCtx = toolscope.NewContext(spanCtx, nil)
	return spanCtx, &InvocationSpan{
		timed: timedSpan{span: span, ctx: spanCtx, fallbackStart: fallbackStart},
		onEnd: func(d time.Duration, err error) {
			metrics.RecordInvokeWorkflow(spanCtx, metrics.InvokeWorkflowParams{
				WorkflowName:    name,
				Nested:          nested && !useLegacySchema(),
				EmitCompactions: !useLegacySchema(),
				Scope:           scope,
				Duration:        d,
				Err:             err,
			})
		},
	}
}

func startInvokeNodeSpan(ctx context.Context, ictx InvocationContext, n WorkflowNodeLike) (context.Context, trace.Span) {
	spanCtx, span := tracer().Start(ctx, fmt.Sprintf("invoke_node %s", n.Name()), trace.WithAttributes(
		semconv.GenAIOperationNameKey.String(invokeNodeOperationName),
		genAINodeName.String(n.Name()),
		semconv.GenAIConversationID(sessionID(ictx)),
	))
	return toolscope.NewContext(spanCtx, nil), span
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
