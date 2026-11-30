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
	"sync"
)

// CardResolution says how a built-in agent card provider obtained a card. The
// zero value means "no built-in provider reported": a static card, or a custom
// provider that did not delegate to a built-in one.
type CardResolution struct {
	// FromSource reports that a built-in provider returned the card, so the
	// caller owes it the RPC URL check before building a client from it.
	FromSource bool
	// Shared reports that the provider stored the card, which it does only
	// for a card that passed the RPC URL check, and returns it to every later
	// call.
	Shared bool
	// FromNetwork reports that the card came from a URL, not from a file.
	FromNetwork bool
}

type cardResolutionKey struct{}

// cardResolutionCollector serializes reports, so a custom provider that calls
// several built-in providers on goroutines of its own does not race on out.
type cardResolutionCollector struct {
	mu  sync.Mutex
	out *CardResolution
}

// WithCardResolution returns ctx carrying a collector that writes each
// [ReportCardResolution] made on the returned context, or a context derived
// from it, to out. The last report wins. Read out only after the provider
// that received the context has returned. Like [WithCardFetchClient], it is a
// context value because the provider is built before, and independently of,
// the agent that calls it.
func WithCardResolution(ctx context.Context, out *CardResolution) context.Context {
	return context.WithValue(ctx, cardResolutionKey{}, &cardResolutionCollector{out: out})
}

// ReportCardResolution writes r to the collector ctx carries. It does nothing
// when ctx carries none, so a caller that does not ask how a card was obtained
// pays nothing.
func ReportCardResolution(ctx context.Context, r CardResolution) {
	c, ok := ctx.Value(cardResolutionKey{}).(*cardResolutionCollector)
	if !ok {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	*c.out = r
}
