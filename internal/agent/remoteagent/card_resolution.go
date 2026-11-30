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
// several built-in providers on goroutines of its own does not race, and
// ignores reports arriving after the caller has collected the result.
type cardResolutionCollector struct {
	mu     sync.Mutex
	res    CardResolution
	closed bool
}

// WithCardResolution returns a derived context carrying a collector that
// records each [ReportCardResolution] made on it, along with a finish function
// that reads the last recorded report and seals the collector so later reports
// are ignored. Like [WithCardFetchClient], it is a context value because the
// provider is built before, and independently of, the agent that calls it.
func WithCardResolution(ctx context.Context) (context.Context, func() CardResolution) {
	c := &cardResolutionCollector{}
	take := func() CardResolution {
		c.mu.Lock()
		defer c.mu.Unlock()
		c.closed = true
		return c.res
	}
	return context.WithValue(ctx, cardResolutionKey{}, c), take
}

// ReportCardResolution writes r to the collector ctx carries. It does nothing
// when ctx carries none or the collector has already been sealed, so a caller
// that does not ask how a card was obtained pays nothing and late background
// calls cannot race with the caller.
func ReportCardResolution(ctx context.Context, r CardResolution) {
	c, ok := ctx.Value(cardResolutionKey{}).(*cardResolutionCollector)
	if !ok {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return
	}
	c.res = r
}
