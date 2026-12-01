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
	"maps"
	"net/http"
	"slices"

	"google.golang.org/adk/v2/agent"
)

// CardRequestInterceptor returns extra HTTP headers for one fetch of an agent
// card from a URL.
//
// ADK calls it only before a card GET from an http(s) URL source of a built-in
// provider ([NewAgentCardProvider], [NewAgentCardProviderWithFetcher]), after
// the source passed the https-or-loopback check and before any request. A
// static card, a file source and a provider of your own never call it. It is
// called once per card GET, in the order of
// [A2AConfig.CardRequestInterceptors], one at a time. A card GET happens on
// the remote agent's own run and when a parent builds its transfer
// instruction and needs the remote agent's description.
//
// ctx is the context of the remote agent that fetches the card: its Agent() is
// that agent, never the parent asking for its description, and its session is
// the invocation's, readable through ctx.ReadonlyState(). An interceptor
// should not write state: no event carries a write made here.
//
// It returns the headers to add, or nil for none. A non-nil error aborts the
// fetch before any request: the card resolution fails with an error that wraps
// it and reads "Failed to resolve AgentCard from URL <url>: <cause>", and the
// interceptors after it are not called. ADK copies the returned header, so the
// interceptor may reuse it.
//
// It may be called from several goroutines at once (one agent run in two
// invocations at once), so it must be safe for concurrent use. A nil CardRequestInterceptor adds no headers and is skipped,
// but still makes the agent's URL card per invocation; see
// [A2AConfig.CardRequestInterceptors].
type CardRequestInterceptor func(ctx agent.Context) (http.Header, error)

// mergeCardHeaders runs the non-nil hooks in order with ctx and merges their
// headers on the canonical name, a later hook replacing every value of a name
// an earlier one set. Within one hook's header the raw keys are taken in
// ascending order, so two spellings of one name give the same result on every
// call. It returns nil when no hook set a name, and the first hook error as
// it is, without calling the hooks after it.
func mergeCardHeaders(ctx agent.Context, hooks []CardRequestInterceptor) (http.Header, error) {
	var merged http.Header
	for _, hook := range hooks {
		if hook == nil {
			continue
		}
		h, err := hook(ctx)
		if err != nil {
			return nil, err
		}
		set := make(http.Header, len(h))
		for _, key := range slices.Sorted(maps.Keys(h)) {
			set[http.CanonicalHeaderKey(key)] = slices.Clone(h[key])
		}
		for name, values := range set {
			if merged == nil {
				merged = make(http.Header)
			}
			merged[name] = values
		}
	}
	return merged, nil
}
