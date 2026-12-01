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

package remoteagent

import (
	"context"
	"maps"

	"google.golang.org/adk/v2/agent"
)

// ClientCallContext is the per-send state that before-request callbacks may
// edit and an A2A client may read.
//
// The agent built by [NewA2A] creates one for each message send, after the
// request is built and before the first [BeforeA2ARequestCallback], and puts
// it on the context each before-request callback receives and on the context
// of the A2AClient's SendMessage or SendStreamingMessage call. The callbacks
// edit it in place, in list order: they may assign State or change its
// entries, and the send receives what the last one left. A callback that
// short-circuits the request discards it.
//
// ADK never reads State itself, never turns it into HTTP headers or
// a2aclient.ServiceParams, and never sends it to the peer: only a client from
// [A2AConfig.ClientProvider] can use it. It is not on the context of the
// cleanup CancelTask, of a card fetch, or of an [AfterA2ARequestCallback].
//
// A ClientCallContext belongs to one send and is not safe for concurrent use.
// Do not keep it past the call that received it.
type ClientCallContext struct {
	// State starts as a shallow copy of the session state. Never nil in a
	// value ADK hands out.
	//
	// The copy is shallow: a nested map or slice is the session's own value,
	// so change the top-level entries only.
	State map[string]any
}

// clientCallContextKey is the context key of a send's *ClientCallContext.
type clientCallContextKey struct{}

// ClientCallContextFrom returns the call context of the send whose context is
// ctx, or nil when ctx belongs to no send. It has no side effects.
func ClientCallContextFrom(ctx context.Context) *ClientCallContext {
	cc, _ := ctx.Value(clientCallContextKey{}).(*ClientCallContext)
	return cc
}

// newClientCallContext returns the call context of one send of ctx's
// invocation, its State a shallow copy of the session state.
func newClientCallContext(ctx agent.InvocationContext) *ClientCallContext {
	state := maps.Collect(ctx.Session().State().All())
	if state == nil {
		state = map[string]any{}
	}
	return &ClientCallContext{State: state}
}

// withClientCallContext returns ctx carrying cc.
func withClientCallContext(ctx context.Context, cc *ClientCallContext) context.Context {
	return context.WithValue(ctx, clientCallContextKey{}, cc)
}
