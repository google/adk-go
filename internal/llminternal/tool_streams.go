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
	"iter"
	"runtime/debug"
	"strings"
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/adkcontext"
	"google.golang.org/adk/v2/internal/toolinternal"
)

// collectStream runs streamTool synchronously for a non-live turn, aggregating
// its emitted chunks into a single result map.
func collectStream(toolCtx agent.Context, streamTool toolinternal.StreamingFunctionTool, args map[string]any) (map[string]any, error) {
	var sb strings.Builder
	for chunk, err := range recoverStreamPanic(streamTool, toolCtx, args) {
		if err != nil {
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
	return c.cancelCtx.Value(key)
}

// Asserted rather than left to the [adkcontext.Marker] embed: dropping the embed
// would also drop the import, breaking the build for an unrelated reason. This
// fails on the type.
var _ adkcontext.Source = (*cancelledToolContext)(nil)
