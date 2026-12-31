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
	"errors"
	"iter"
	"time"

	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"

	"google.golang.org/adk/v2/internal/telemetry/metrics"
	"google.golang.org/adk/v2/internal/telemetry/toolscope"
	"google.golang.org/adk/v2/internal/telemetry/workflowscope"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

// StartInvocationSpan starts the runner's span before its plugin callbacks.
// The caller must end it after callbacks and post-invocation work finish.
// The legacy schema uses invocation; the default schema uses invoke_workflow.
// Nested invocations in the default schema reuse their enclosing workflow
// context and return a no-op span, so ending it cannot end the enclosing span.
func StartInvocationSpan(ctx context.Context, root AgentLike, sessionID string) (context.Context, *InvocationSpan) {
	// A nested runner must not update or claim its caller's invocation span,
	// nor attribute its calls or skill telemetry to an enclosing scope.
	ctx = context.WithValue(ctx, invocationScopeKey{}, nil)
	ctx = metrics.ClearAgentScope(ctx)
	ctx = toolscope.NewContext(ctx, nil)
	if useLegacySchema() {
		ctx, span := StartTrace(ctx, "invocation")
		return ctx, &InvocationSpan{timed: timedSpan{span: span}}
	}
	// Unlike ADK Python, a nested runner adds no wrapper invoke_workflow span
	// or scope, preserving Go's convention of omitting nested-runner wrapper
	// spans (a WorkflowAgent inside it still opens its own nested scope;
	// otherwise activity rolls straight into the enclosing workflow).
	if workflowscope.FromContext(ctx) != nil {
		return ctx, &InvocationSpan{timed: timedSpan{span: noop.Span{}}}
	}
	ctx, span := startInvokeWorkflowSpan(ctx, root.Name(), sessionID)
	ctx = context.WithValue(ctx, invocationScopeKey{}, &invocationScope{span: span.timed.span, workflow: workflowState(root)})
	return ctx, span
}

// SetInvocationSessionID records the resolved session ID on the span owned by
// this runner. It leaves legacy spans and enclosing invocations unchanged.
func SetInvocationSessionID(ctx context.Context, sessionID string) {
	if scope, ok := ctx.Value(invocationScopeKey{}).(*invocationScope); ok {
		scope.span.SetAttributes(semconv.GenAIConversationID(sessionID))
	}
}

// WrapInvocationIter drives seq under an already-started invocation span,
// recording the first non-canceled error or an unrecovered panic and ending
// span when iteration finishes.
func WrapInvocationIter(span *InvocationSpan, seq iter.Seq2[*session.Event, error]) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		t := invocationTracker{span: span, panicErr: ErrWorkflowPanicked}
		defer t.end()
		seq(t.wrapYield(yield))
		t.completed = true
	}
}

type invocationTracker struct {
	span      *InvocationSpan
	panicErr  error
	firstErr  error
	completed bool
	inYield   bool
}

func (t *invocationTracker) wrapYield(yield func(*session.Event, error) bool) func(*session.Event, error) bool {
	return func(ev *session.Event, err error) bool {
		if err != nil && t.firstErr == nil {
			if nonCanceled := notCanceledError(err); nonCanceled != nil {
				t.firstErr = nonCanceled
			}
		}
		t.inYield = true
		more := yield(ev, err)
		t.inYield = false
		return more
	}
}

func (t *invocationTracker) end() {
	// A panic or runtime.Goexit skips setting completed. Only one raised by
	// the invocation counts as a failed run, not one raised by the caller
	// while handling an event.
	if !t.completed && !t.inYield && t.firstErr == nil {
		t.firstErr = t.panicErr
	}
	t.span.RecordError(t.firstErr)
	t.span.End()
}

// InstrumentInvocation keeps the runner's span open through event iteration,
// including callbacks and deferred compaction.
func InstrumentInvocation(ctx context.Context, root AgentLike, sessionID string, run func(context.Context) iter.Seq2[*session.Event, error]) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		ctx, span := StartInvocationSpan(ctx, root, sessionID)
		t := invocationTracker{span: span, panicErr: ErrWorkflowPanicked}
		defer t.end()
		run(ctx)(t.wrapYield(yield))
		t.completed = true
	}
}

// InstrumentAgent wraps an agent (or workflow agent) invocation in its span,
// recording the first non-canceled error or an unrecovered panic.
//
// Inlining InstrumentAgent into (*agent).Run causes Go 1.26 to prefix the
// returned closure's stack frame with agent.(*agent).Run., which breaks
// plugin/agentanalytics's stack inspection (attemptSiteOfTrace expects a single
// (*agent).Run frame). Keep this uninlined while targeting Go < 1.27.
//
//go:noinline
func InstrumentAgent(ctx context.Context, ictx InvocationContext, a AgentLike, run func(spanCtx context.Context, yield func(*session.Event, error) bool)) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		panicErr := errAgentPanicked
		if workflowState(a) != nil {
			panicErr = ErrWorkflowPanicked
		}
		spanCtx, span := startAgentSpan(ctx, ictx, a)
		t := invocationTracker{span: span, panicErr: panicErr}
		defer t.end()
		run(spanCtx, t.wrapYield(yield))
		t.completed = true
	}
}

// InstrumentGenerateContent wraps a model call in its span, log records and
// client inference metrics.
// The span ends before the response that ends the call is yielded: an error,
// a response reporting a finish reason, or the one response of a call that is
// not streamed. The legacy schema ends it at the first response not marked
// partial instead.
func InstrumentGenerateContent[T any](ctx context.Context, params GenerateContentParams, response func(T) (*model.LLMResponse, string), call func(context.Context) iter.Seq2[T, error]) iter.Seq2[T, error] {
	return func(yield func(T, error) bool) {
		// The tracer chooses the span's times. When they cannot be read, the
		// duration is timed on the context's clock instead.
		fallbackStart := platform.Now(ctx)
		ctx, span := startGenerateContentSpan(ctx, params)
		// Chunks are timed on the wall clock, from the span's start when it
		// can be read.
		start := time.Now()
		if s, ok := span.(interface{ StartTime() time.Time }); ok {
			start = s.StartTime()
		}
		logRequest(ctx, params.Request, params.Backend)
		c := &generateContentCall[T]{
			params:   params,
			response: response,
			span:     span,
			details:  newOperationDetails(ctx, span),
			metrics: metrics.NewInference(metrics.InferenceParams{
				Provider:  params.Provider,
				ModelName: params.ModelName,
				Stream:    params.Stream,
			}, start),
			fallbackStart: fallbackStart,
			result:        generateContentResult{RequestModel: params.ModelName},
		}
		c.details.noteLLMRequest(params.Request)
		completed := false
		// The metrics count responses that arrive after the span ended, such
		// as an aggregate carrying usage, so they wait for the whole call.
		defer func() {
			// A panic or runtime.Goexit skips setting completed. Only one
			// raised by the model counts as a failed call, not one raised by
			// the caller while it handled a response.
			if !completed && !c.inYield && !c.ended {
				c.reportError(errInferencePanicked)
			}
			c.end(ctx)
			c.metrics.Record(ctx, c.duration)
			metrics.CountInferenceCall(ctx)
		}()
		c.relay(ctx, call, yield)
		completed = true
	}
}

// generateContentCall is the state of one model call that
// [InstrumentGenerateContent] instruments.
type generateContentCall[T any] struct {
	params   GenerateContentParams
	response func(T) (*model.LLMResponse, string)
	span     trace.Span
	details  operationDetails
	metrics  *metrics.Inference
	// fallbackStart times the call when the span's times cannot be read.
	fallbackStart time.Time
	result        generateContentResult
	duration      time.Duration
	ended         bool
	// inYield reports that the caller is handling a response.
	inYield bool
}

// end records the result on the span and its event and ends the span. Only
// the first call does anything.
func (c *generateContentCall[T]) end(ctx context.Context) {
	if c.ended {
		return
	}
	c.ended = true
	traceGenerateContentResult(c.span, c.result)
	c.details.noteLLMRequest(c.params.Request)
	c.details.emit(ctx, c.params, c.result)
	c.span.End()
	c.duration = elapsed(c.span, c.fallbackStart, platform.Now(ctx))
}

// reportError hands an error of the call to every signal: the span and its
// event, which record it if they have not ended, and the metrics, which record
// the first one. A cancellation reaches none of them, and only sets the finish
// reason to error.
func (c *generateContentCall[T]) reportError(err error) {
	if err = notCanceledError(err); err == nil {
		c.result.Canceled = true
		return
	}
	c.result.Error = err
	c.metrics.RecordError(err)
}

// relay passes the model's responses to yield and ends the span when the call
// is over. It returns when the model is done or yield asks to stop.
func (c *generateContentCall[T]) relay(ctx context.Context, call func(context.Context) iter.Seq2[T, error], yield func(T, error) bool) {
	callerYield := yield
	yield = func(v T, err error) bool {
		c.inYield = true
		more := callerYield(v, err)
		c.inYield = false
		return more
	}
	legacy := useLegacySchema()
	for v, err := range call(ctx) {
		resp, eventID := c.response(v)
		c.metrics.Observe(ctx, resp, err, !c.ended)
		if err != nil {
			c.reportError(err)
		}
		switch {
		case c.ended || (resp == nil && err == nil):
			// After the end, what an aggregator assembles from the chunks
			// already recorded.
		case legacy:
			c.result.Response, c.result.EventID = resp, eventID
			if err != nil {
				c.end(ctx)
			} else if !resp.Partial {
				logResponse(ctx, resp, c.params.Backend)
				c.end(ctx)
			}
		default:
			if resp != nil {
				c.result.Response, c.result.EventID = resp, eventID
				c.result.Responses = append(c.result.Responses, resp)
			}
			// Partial is set by ADK's aggregator rather than the model, and a
			// model.LLM may leave it unset; the finish reason comes from the
			// model.
			if err != nil || reportedFinishReason(resp, nil) != "" || !c.params.Stream {
				c.end(ctx)
			}
		}
		if !yield(v, err) {
			return
		}
	}
}

// Sentinel errors for a panic or runtime.Goexit that unwound an instrumented
// call while its span was open.
var (
	errInferencePanicked = errors.New("model call panicked")
	errAgentPanicked     = errors.New("agent invocation panicked")
	// ErrWorkflowPanicked is recorded on an invocation span when a workflow or
	// Runner.RunLive setup unwinds via an unrecovered panic or runtime.Goexit.
	ErrWorkflowPanicked = errors.New("workflow invocation panicked")
)

// notCanceledError returns nil when err is a context cancellation, and err
// otherwise. A canceled operation did not fail, so spans, events and metrics
// keep an unset status and omit error.type.
func notCanceledError(err error) error {
	if errors.Is(err, context.Canceled) {
		return nil
	}
	return err
}
