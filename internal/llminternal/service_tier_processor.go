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
	"errors"
	"iter"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// errDeferredServiceTierWithSSE is the error of a run whose RunConfig asks for
// both ServiceTierDeferred and StreamingModeSSE.
var errDeferredServiceTierWithSSE = errors.New(`service tier "deferred" cannot be used with streaming mode SSE: a deferred request returns an interaction ID instead of a result, so there is nothing to stream`)

// serviceTierRequestProcessor ends the run with an error when the run config
// combines ServiceTierDeferred with StreamingModeSSE. The check does not depend
// on the model, so a run fails the same way whichever model the agent uses.
func serviceTierRequestProcessor(ctx agent.InvocationContext, _ *model.LLMRequest, _ *Flow) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		rc := ctx.RunConfig()
		if rc != nil && rc.ServiceTier == model.ServiceTierDeferred && rc.StreamingMode == agent.StreamingModeSSE {
			yield(nil, errDeferredServiceTierWithSSE)
		}
	}
}
