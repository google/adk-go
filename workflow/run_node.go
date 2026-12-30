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

package workflow

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/typeutil"
)

// RunNodeOption configures a single RunNode call.
type RunNodeOption func(*runNodeOptions)

type runNodeOptions struct {
	customRunID            string
	useSubBranch           bool
	overrideBranch         string
	useAsOutput            bool
	overrideIsolationScope string
	scopeFromNodePath      bool
	raiseOnWait            bool

	// replayed is set by the sub-scheduler, when not nil, to whether the
	// output was read from the session. A session service that stores
	// events as JSON gives a struct back as a map and an int as a float64.
	replayed *bool
}

// WithRunID overrides the auto-generated counter with a stable
// user-supplied identifier — useful for reorderable lists keyed by
// e.g. an order id. id must be non-empty, contain at least one
// non-digit character (purely numeric ids collide with the
// auto-counter), and exclude the composite-path separators '/' and
// '@'. Violations surface as ErrInvalidRunID from RunNode.
//
// A stable id deduplicates calls within one activation of the enclosing
// dynamic node: a repeat returns the first run's output without
// re-running the child, and calls that overlap in time share one
// execution and its outcome. A failed or interrupted run is not
// retained, so a later call runs the child again. Do not rely on this
// across a HITL pause: the resume turn re-executes the dynamic node's
// body, and a child that completed before the pause can run again.
//
// A child that is not a dynamic node must not call RunNode with its own
// name and id from inside its own run. The inner call resolves to the run
// already in progress, waits for it to finish, and so waits on itself
// until the invocation is canceled. A dynamic node can recurse this way,
// because its body schedules children under its own path.
//
// Mirrors adk-python's run_id kwarg
// (https://adk.dev/graphs/dynamic/#custom-execution-ids).
func WithRunID(id string) RunNodeOption {
	return func(o *runNodeOptions) { o.customRunID = id }
}

// WithUseSubBranch derives a per-child sub-branch of the form
// "<parentBranch>.<childName>@<runID>" (or just "<childName>@<runID>"
// at root) for the child activation.
//
// Use this when the caller runs multiple concurrent or independent
// children that should not see each other's events in their LLM
// prompt history. Without it, every RunNode child inherits the
// orchestrator's branch and an LlmAgent child would see sibling
// events through the LLM flow's history filter.
//
// Combinable with WithOverrideBranch: the override sets the base,
// and the sub-branch segment is appended to it.
func WithUseSubBranch() RunNodeOption {
	return func(o *runNodeOptions) { o.useSubBranch = true }
}

// WithUseAsOutput promotes this child's output to the parent
// dynamic node's terminal Output, discarding the value returned by
// the orchestrator body. At most one delegating child per parent
// activation; a second one fails with ErrOutputAlreadyDelegated.
func WithUseAsOutput() RunNodeOption {
	return func(o *runNodeOptions) { o.useAsOutput = true }
}

// WithOverrideBranch replaces the inherited branch verbatim,
// regardless of WithUseSubBranch. Useful for nested dispatch
// patterns (e.g. chat coordinator → task agent) where the parent
// assigns a specific branch label by convention.
//
// Combinable with WithUseSubBranch: the override sets the base,
// and the sub-branch segment "<childName>@<runID>" is appended.
//
// Empty branch is treated as "no override". To force root, pass
// WithUseSubBranch() alone, which derives a fresh sub-branch off
// root.
func WithOverrideBranch(branch string) RunNodeOption {
	return func(o *runNodeOptions) { o.overrideBranch = branch }
}

// WithIsolationScope tags the child and its emitted events with scope,
// restricting the child's LLM history to matching events (see
// session.Event.IsolationScope). Empty means no scope.
func WithIsolationScope(scope string) RunNodeOption {
	return func(o *runNodeOptions) { o.overrideIsolationScope = scope }
}

// WithIsolationScopeFromNodePath scopes the child under its own node
// path. The full path (not just "<name>@<run_id>") keeps scopes unique
// across nested workflows and reused node names. This is the task-mode
// LlmAgent case. WithIsolationScope, if also set, takes precedence.
func WithIsolationScopeFromNodePath() RunNodeOption {
	return func(o *runNodeOptions) { o.scopeFromNodePath = true }
}

// WithRaiseOnWait makes RunNode treat a child that finishes its
// iteration with an unresolved long-running tool call as an interruption rather than a
// normal completion.
//
// Use this when the caller (e.g. a chat-mode coordinator
// dispatching a task sub-agent via a FunctionCall) MUST distinguish
// "child paused waiting for HITL" from "child finished cleanly
// with no output".
func WithRaiseOnWait() RunNodeOption {
	return func(o *runNodeOptions) { o.raiseOnWait = true }
}

// RunNode schedules child as a sub-node of the currently-executing
// dynamic node and returns its typed output. ctx must be the
// context passed into the enclosing dynamic node's body (it carries
// the sub-scheduler used to schedule the child).
//
// On failure:
//   - errors.Is(err, ErrNodeInterrupted): child paused for HITL.
//   - errors.Is(err, ErrNodeFailed): child errored after retries;
//     errors.As recovers *NodeRunError with diagnostics.
//   - ErrInvalidRunNodeContext, ErrInvalidRunID: misuse.
//   - ctx.Err(): parent cancellation.
func RunNode[OUT any](ctx agent.Context, child Node, input any, opts ...RunNodeOption) (OUT, error) {
	var zero OUT

	ss := ctx.SubScheduler()
	if ss == nil {
		return zero, ErrInvalidRunNodeContext
	}

	var o runNodeOptions
	for _, opt := range opts {
		opt(&o)
	}

	var replayed bool
	o.replayed = &replayed

	rawOut, err := ss.RunNode(child, input, o)
	if err != nil {
		return zero, err
	}
	if rawOut == nil {
		return zero, nil
	}
	if typed, ok := rawOut.(OUT); ok {
		return typed, nil
	}
	if replayed {
		typed, err := decodeReplayedOutput[OUT](rawOut)
		if err != nil {
			return zero, fmt.Errorf("workflow.RunNode: child %q output type %T, replayed from the session, does not satisfy expected %T: %w",
				child.Name(), rawOut, zero, err)
		}
		return typed, nil
	}
	return zero, fmt.Errorf("workflow.RunNode: child %q output type %T does not satisfy expected %T",
		child.Name(), rawOut, zero)
}

// decodeReplayedOutput converts an output that was stored as JSON back to the
// type the child returned.
func decodeReplayedOutput[OUT any](stored any) (OUT, error) {
	if hasInexactInt(stored) {
		var zero OUT
		return zero, errors.New("it holds a number of 2^53 or more, which may have lost digits")
	}
	return typeutil.ConvertToWithJSONSchema[any, OUT](stored, nil)
}

// hasInexactInt reports whether decoded JSON holds a number from 2^53 up.
// float64 cannot hold every integer there, so an id may have lost its last
// digits, and an error is better than a wrong id.
func hasInexactInt(v any) bool {
	switch v := v.(type) {
	case float64:
		return math.Abs(v) >= 1<<53
	case []any:
		return slices.ContainsFunc(v, hasInexactInt)
	case map[string]any:
		for _, elem := range v {
			if hasInexactInt(elem) {
				return true
			}
		}
	}
	return false
}
