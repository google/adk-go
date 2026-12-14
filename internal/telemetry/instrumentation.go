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

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

// StartInvocationSpan starts the runner's span before its plugin callbacks.
// The caller must end it after callbacks and post-invocation work finish.
// The legacy schema uses invocation; the default schema uses invoke_workflow.
// Nested invocations in the default schema reuse their enclosing workflow
// context and return a no-op span, so ending it cannot end the enclosing span.
func StartInvocationSpan(ctx context.Context, root AgentLike, sessionID string) (context.Context, trace.Span) {
	// A nested runner must not update or claim its caller's invocation span.
	ctx = context.WithValue(ctx, invocationScopeKey{}, nil)
	if useLegacySchema() {
		return StartTrace(ctx, "invocation")
	}
	// Unlike ADK Python, nested invocations add no span, preserving the
	// existing Go convention of omitting implementation details.
	if ctx.Value(workflowScopeKey{}) != nil {
		return ctx, noop.Span{}
	}
	ctx, span := startInvokeWorkflowSpan(ctx, root.Name(), sessionID)
	ctx = context.WithValue(ctx, invocationScopeKey{}, &invocationScope{span: span, workflow: workflowState(root)})
	return ctx, span
}

// SetInvocationSessionID records the resolved session ID on the span owned by
// this runner. It leaves legacy spans and enclosing invocations unchanged.
func SetInvocationSessionID(ctx context.Context, sessionID string) {
	if scope, ok := ctx.Value(invocationScopeKey{}).(*invocationScope); ok {
		scope.span.SetAttributes(semconv.GenAIConversationID(sessionID))
	}
}

// InstrumentInvocation keeps the runner's span open through event iteration,
// including callbacks and deferred compaction.
func InstrumentInvocation(ctx context.Context, root AgentLike, sessionID string, run func(context.Context) iter.Seq2[*session.Event, error]) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		ctx, span := StartInvocationSpan(ctx, root, sessionID)
		var firstErr error
		defer func() {
			RecordError(span, firstErr)
			span.End()
		}()
		for ev, err := range run(ctx) {
			if err != nil && firstErr == nil {
				firstErr = err
			}
			if !yield(ev, err) {
				return
			}
		}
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
			params:        params,
			response:      response,
			span:          span,
			details:       newOperationDetails(ctx, span),
			metrics:       newClientInference(params, start),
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
			c.metrics.record(ctx, c.duration)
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
	metrics  *clientInference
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
	if c.metrics.err == nil {
		c.metrics.err = err
	}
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
		c.metrics.observe(ctx, resp, err, !c.ended)
		if err != nil {
			c.reportError(err)
		}
		switch {
		case legacy:
			c.result.Response, c.result.EventID = resp, eventID
			if err != nil {
				c.end(ctx)
			} else if !resp.Partial {
				logResponse(ctx, resp, c.params.Backend)
				c.end(ctx)
			}
		case c.ended || (resp == nil && err == nil):
			// After the end, what an aggregator assembles from the chunks
			// already recorded.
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

// errInferencePanicked stands for a panic or runtime.Goexit in the model that
// unwound a model call while its span was open.
var errInferencePanicked = errors.New("model call panicked")

// notCanceledError is the error the inference span, its event and its metrics
// record for a model error. A canceled call did not fail, so it records none:
// the span keeps an unset status and nothing gets an error type.
func notCanceledError(err error) error {
	if errors.Is(err, context.Canceled) {
		return nil
	}
	return err
}
