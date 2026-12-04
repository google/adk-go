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
	"net/http"
	"time"
)

// CardRequest is what a remote agent tells a built-in agent card provider
// about one card resolution it makes. Like [WithCardFetchClient], it is a
// context value because the provider is built before, and independently of,
// the agent that calls it.
type CardRequest struct {
	// AgentName is the name of the agent that resolves the card. It is the
	// agent part of the key under which the provider keeps a per-invocation
	// card.
	AgentName string
	// Headers returns the merged headers of the agent's card request
	// interceptors. It is nil when the agent has none, and non-nil when it
	// has at least one, even if every one is nil, which makes a URL
	// resolution per invocation.
	Headers func() (http.Header, error)
	// Timeout is the agent's CardFetchTimeout as configured: zero means the
	// default, a negative value means no deadline.
	Timeout time.Duration
}

type cardRequestKey struct{}

// WithCardRequest returns ctx carrying r.
func WithCardRequest(ctx context.Context, r *CardRequest) context.Context {
	return context.WithValue(ctx, cardRequestKey{}, r)
}

// CardRequestFrom returns the CardRequest ctx carries, or nil when it carries
// none.
func CardRequestFrom(ctx context.Context) *CardRequest {
	r, _ := ctx.Value(cardRequestKey{}).(*CardRequest)
	return r
}
