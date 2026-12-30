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
	"maps"
	"slices"

	"google.golang.org/adk/v2/tool"
)

// LiveOverlay carries per-invocation tool and instruction additions for a live
// run (such as SequentialAgent's task_completed tool and completion suffix).
//
// Carrying live-only additions on the invocation context rather than mutating
// State.Tools or State.Instruction keeps State immutable after agent
// construction, so concurrent Run and RunLive invocations on the same agent
// tree do not race and non-live runs never inherit live-only additions.
type LiveOverlay struct {
	Tools             []tool.Tool
	InstructionSuffix string
}

type liveOverlayKey struct{}

// WithLiveOverlay returns ctx carrying overlay for each target *State in
// targets. Existing bindings on ctx are preserved and take precedence for any
// state already bound, so nested live orchestrators (such as nested
// SequentialAgents) do not duplicate injections for the same sub-agent.
//
// The map stored in the context is immutable after construction so concurrent
// readers require no synchronization.
func WithLiveOverlay(ctx context.Context, targets []*State, overlay LiveOverlay) context.Context {
	if ctx == nil || len(targets) == 0 || (len(overlay.Tools) == 0 && overlay.InstructionSuffix == "") {
		return ctx
	}
	existing, _ := ctx.Value(liveOverlayKey{}).(map[*State]LiveOverlay)
	cloned := LiveOverlay{
		Tools:             slices.Clone(overlay.Tools),
		InstructionSuffix: overlay.InstructionSuffix,
	}
	merged := make(map[*State]LiveOverlay, len(existing)+len(targets))
	maps.Copy(merged, existing)
	added := false
	for _, s := range targets {
		if s == nil {
			continue
		}
		if _, ok := merged[s]; ok {
			continue
		}
		merged[s] = cloned
		added = true
	}
	if !added {
		return ctx
	}
	return context.WithValue(ctx, liveOverlayKey{}, merged)
}

// LiveOverlayFor returns the per-invocation LiveOverlay bound to state on ctx,
// if any. It returns (LiveOverlay{}, false) when ctx is nil or has no binding
// for state.
func LiveOverlayFor(ctx context.Context, state *State) (LiveOverlay, bool) {
	if ctx == nil || state == nil {
		return LiveOverlay{}, false
	}
	m, _ := ctx.Value(liveOverlayKey{}).(map[*State]LiveOverlay)
	ov, ok := m[state]
	return ov, ok
}

// activeLiveOverlayFor returns the overlay bound to state when ctx is inside
// f's RunLive preprocessing pass. Non-live runs (including tools or sub-agents
// invoked via Flow.Run from inside a live session) never observe it.
func activeLiveOverlayFor(ctx context.Context, state *State, f *Flow) (LiveOverlay, bool) {
	if !isLivePreprocess(ctx, f) {
		return LiveOverlay{}, false
	}
	return LiveOverlayFor(ctx, state)
}
