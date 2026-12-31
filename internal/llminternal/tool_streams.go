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

package llminternal

import (
	"context"
	"fmt"
	"iter"
	"runtime/debug"
	"strings"
	"sync"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/adkcontext"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/toolerror"
	"google.golang.org/adk/v2/internal/toolinternal"
)

type toolStream struct {
	wireID   string
	toolName string
	cancel   context.CancelFunc
	pending  <-chan struct{}
}

// toolStreams tracks and runs active streaming tool invocations for a live run.
type toolStreams struct {
	sendFn func(context.Context, agent.LiveRequest) error
	done   <-chan struct{}
	// The live loop sets pending before dispatch. Each registration captures
	// its own batch so delayed workers cannot wait on the next batch.
	pending chan struct{}
	mu      sync.Mutex
	streams map[*toolStream]struct{}
}

func newToolStreams(send func(context.Context, agent.LiveRequest) error) *toolStreams {
	return &toolStreams{sendFn: send}
}

// start registers streamTool and launches its background stream goroutine.
// Registration completes synchronously before start returns so an immediate
// cancelAllFor call finds the stream even before its goroutine is scheduled.
func (ts *toolStreams) start(invocation agent.InvocationContext, wireID string, toolCtx agent.Context, streamTool toolinternal.StreamingFunctionTool, args map[string]any) {
	// The dispatch task may end while its stream is still running.
	cancelCtx, cancel := context.WithCancel(invocation)
	cancelToolCtx := &cancelledToolContext{
		Context:   toolCtx,
		cancelCtx: cancelCtx,
	}
	stream := ts.register(streamTool.Name(), cancel)
	stream.wireID = wireID
	go ts.run(stream, cancelToolCtx, streamTool, args)
}

func (ts *toolStreams) register(toolName string, cancel context.CancelFunc) *toolStream {
	stream := &toolStream{toolName: toolName, cancel: cancel, pending: ts.pending}
	ts.mu.Lock()
	defer ts.mu.Unlock()
	if ts.streams == nil {
		ts.streams = make(map[*toolStream]struct{})
	}
	ts.streams[stream] = struct{}{}
	return stream
}

func (ts *toolStreams) finish(stream *toolStream) {
	if stream == nil {
		return
	}
	ts.mu.Lock()
	delete(ts.streams, stream)
	ts.mu.Unlock()
	if stream.cancel != nil {
		stream.cancel()
	}
}

func (ts *toolStreams) cancelAllFor(toolName string) bool {
	ts.mu.Lock()
	var toCancel []*toolStream
	for stream := range ts.streams {
		if stream.toolName == toolName {
			toCancel = append(toCancel, stream)
			delete(ts.streams, stream)
		}
	}
	ts.mu.Unlock()
	if len(toCancel) == 0 {
		return false
	}
	for _, stream := range toCancel {
		if stream.cancel != nil {
			stream.cancel()
		}
	}
	return true
}

func (ts *toolStreams) beginBatch() chan struct{} {
	ts.pending = make(chan struct{})
	return ts.pending
}

func (ts *toolStreams) waitPendingSent(ctx context.Context, pending <-chan struct{}) bool {
	if pending != nil {
		select {
		case <-pending:
		case <-ctx.Done():
			return false
		case <-ts.done:
			return false
		}
	}
	// A stop or close may have arrived before the worker was scheduled.
	select {
	case <-ctx.Done():
		return false
	case <-ts.done:
		return false
	default:
		return true
	}
}

func (ts *toolStreams) run(stream *toolStream, toolCtx agent.Context, streamTool toolinternal.StreamingFunctionTool, args map[string]any) {
	defer ts.finish(stream)
	// A stream may hold a lock across yield that a sibling needs to finish
	// the batch. Wait before entering the iterator.
	if !ts.waitPendingSent(toolCtx, stream.pending) {
		return
	}
	for chunk, err := range recoverStreamPanic(streamTool, toolCtx, args) {
		select {
		case <-toolCtx.Done():
			return
		default:
		}
		if err != nil {
			// This goroutine outlives the call that started it, so the tool's
			// span has usually ended by now, and an ended span records
			// nothing. RecordPanicSpan opens a span for the panic instead.
			if panicErr, ok := err.(*toolinternal.PanicError); ok {
				telemetry.RecordPanicSpan(toolCtx, panicErr.Redacted(), panicErr)
			}
			if ts.sendFn != nil {
				errorContent := &genai.Content{
					Role: "user",
					Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
						ID: stream.wireID, Name: streamTool.Name(),
						Response: map[string]any{"error": streamingToolErrorMessage(streamTool.Name(), toolCtx.FunctionCallID(), err)},
					}}},
				}
				// A failed send means the session is already closing.
				_ = ts.sendFn(toolCtx, agent.LiveRequest{Content: errorContent})
			}
			return
		}
		if ts.sendFn == nil {
			continue
		}
		updatedContent := &genai.Content{
			Role: "user",
			Parts: []*genai.Part{
				{
					Text: fmt.Sprintf("Function %s returned: %s", streamTool.Name(), chunk),
				},
			},
		}
		if err := ts.sendFn(toolCtx, agent.LiveRequest{Content: updatedContent}); err != nil {
			fmt.Printf("Failed to send content from streaming tool %s: %v\n", streamTool.Name(), err) //nolint:forbidigo // pre-slog call site
			return
		}
	}
}

// streamingToolErrorMessage preserves schema validation and confirmation
// messages; other live failures use the same generic response as adk-python.
// Unlike Python, Go does not log raw failures because tools may return private data.
func streamingToolErrorMessage(toolName, callID string, err error) string {
	if before, ok := err.(*toolerror.BeforeHandler); ok && before.ToolName == toolName && before.CallID == callID {
		return before.Error()
	}
	return streamingToolInternalError(toolName)
}

func streamingToolInternalError(toolName string) string {
	return fmt.Sprintf("Invoking `%s()` failed with an internal error.", toolName)
}

// collectStream runs streamTool synchronously for a non-live turn, aggregating
// its emitted chunks into a single result map.
func collectStream(toolCtx agent.Context, streamTool toolinternal.StreamingFunctionTool, args map[string]any) (map[string]any, error) {
	var sb strings.Builder
	for chunk, err := range recoverStreamPanic(streamTool, toolCtx, args) {
		if err != nil {
			// The stream reports a panic as an error rather than raising it,
			// whether the tool recovered it or recoverStreamPanic did, so it
			// never reaches recoverToolPanic.
			recordRecoveredToolPanic(toolCtx, err)
			return nil, err
		}
		sb.WriteString(chunk)
	}
	return map[string]any{"result": sb.String()}, nil
}

// recoverStreamPanic returns the stream of streamTool with a panic in it turned
// into the error a panicking streaming function tool yields.
func recoverStreamPanic(streamTool toolinternal.StreamingFunctionTool, toolCtx agent.Context, args any) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		// Consumer panics must propagate, and a stopped consumer cannot receive errors.
		canYield := true
		callerYield := yield
		yield = func(chunk string, err error) bool {
			canYield = false
			canYield = callerYield(chunk, err)
			return canYield
		}
		defer func() {
			if r := recover(); r != nil {
				if !canYield {
					panic(r)
				}
				yield("", toolinternal.NewPanicError(streamTool.Name(), r, debug.Stack()))
			}
		}()
		streamTool.RunStream(toolCtx, args)(yield)
	}
}

type cancelledToolContext struct {
	agent.Context
	// Marker: this is one of ADK's own context types, so the identity procedure
	// asks it rather than reading a session it does not have. Without it the
	// procedure would fall back to the embedded tool context's Session(), which
	// is nil by design, and a streaming tool that re-derives its context would
	// lose the acting user.
	adkcontext.Marker
	cancelCtx context.Context
}

func (c *cancelledToolContext) Done() <-chan struct{} {
	return c.cancelCtx.Done()
}

func (c *cancelledToolContext) Err() error {
	return c.cancelCtx.Err()
}

func (c *cancelledToolContext) Deadline() (deadline time.Time, ok bool) {
	return c.cancelCtx.Deadline()
}

func (c *cancelledToolContext) Value(key any) any {
	// Fails closed rather than dereferencing: this type carries the identity
	// marker, so the identity procedure asks it directly, and that ask can arrive
	// from inside http.RoundTripper where net/http does not recover.
	if c == nil || c.cancelCtx == nil {
		return nil
	}
	if c.Context != nil {
		if v := context.WithoutCancel(c.Context).Value(key); v != nil {
			return v
		}
	}
	return c.cancelCtx.Value(key)
}

// Asserted rather than left to the [adkcontext.Marker] embed: dropping the embed
// would also drop the import, breaking the build for an unrelated reason. This
// fails on the type.
var _ adkcontext.Source = (*cancelledToolContext)(nil)

// Child contexts follow the stream lifetime rather than the dispatch task.
func (c *cancelledToolContext) WithAgentCancel() (agent.Context, context.CancelFunc) {
	ctx, cancel := context.WithCancel(c)
	return &cancelledToolContext{Context: c.Context, cancelCtx: ctx}, cancel
}

func (c *cancelledToolContext) WithAgentTimeout(timeout time.Duration) (agent.Context, context.CancelFunc) {
	ctx, cancel := context.WithTimeout(c, timeout)
	return &cancelledToolContext{Context: c.Context, cancelCtx: ctx}, cancel
}
