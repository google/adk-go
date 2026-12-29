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

import "github.com/google/jsonschema-go/jsonschema"

// NodeStatus is the lifecycle status of a node in the workflow graph.
//
// The status is the engine's single source of truth for what a node
// is doing. It mediates between the trigger buffer (what wants to
// run), the in-process task table (what is currently running), and
// the persisted node history (what has run).
type NodeStatus uint8

const (
	// NodeInactive means the node has not been touched yet. This is
	// the zero value.
	NodeInactive NodeStatus = iota

	// NodePending means the node is ready to run. It may be queued
	// because its input has arrived (consumed from the trigger
	// buffer) or because it is being retried after a failure. The
	// scheduler may keep a NodePending node from starting if the
	// engine's max-concurrency cap is reached.
	NodePending

	// NodeRunning means the engine has started a task for this node.
	// The task is in flight in the current process. A NodeRunning
	// entry that has no live task in the run state (e.g. after a
	// process restart) must be re-scheduled.
	NodeRunning

	// NodeCompleted means the node finished and produced its output.
	// This is a terminal status for normal execution, but a node in
	// NodeCompleted may still be re-triggered by a fresh entry in
	// the trigger buffer (this is what enables loops as graph
	// cycles).
	NodeCompleted

	// NodeWaiting means the node is paused. Two cases share this
	// status:
	//
	//   1. Human-in-the-loop: the node yielded a RequestInput and
	//      is blocked until a function-response payload resumes it.
	//   2. Fan-in (WaitForOutput=true, e.g. JoinNode): the node ran
	//      but did not yet produce its final output because not all
	//      predecessors have triggered it.
	//
	// While any node is NodeWaiting the workflow does not finalize.
	NodeWaiting

	// NodeFailed means the node returned an error and the retry
	// policy (if any) has been exhausted. Terminal.
	NodeFailed

	// NodeCancelled means the node was canceled: either because a
	// sibling node failed and the engine canceled all running tasks,
	// or because the invocation context was canceled from outside the
	// engine. Terminal in both cases — the two are told apart by
	// whether the run reports an error, not by this status.
	NodeCancelled
)

// NodeState is the per-node lifecycle record. A RunState holds one
// of these for every node the engine has touched.
//
// JSON-marshallable: the parts of a NodeState that survive a pause
// are rebuilt from session event history on the next turn (see
// ReconstructRunState in persistence.go). The Input, Output and
// ResumedInputs fields are typed any and must therefore be
// JSON-encodable for that round-trip to work. Nodes that need to
// carry binary data across a pause should store the bytes via
// agent.Artifacts and stash a URI string in place of the bytes.
type NodeState struct {
	// Status is the current lifecycle position. See NodeStatus.
	Status NodeStatus `json:"status"`

	// Input is the value most recently handed to the node's Run
	// method. It is set when the node is scheduled.
	Input any `json:"input,omitempty"`

	// Output is the value the node emitted via
	// Event.Output. Set when Status transitions
	// to NodeCompleted.
	Output any `json:"output,omitempty"`

	// TriggeredBy is the name of the upstream node that produced
	// the current Input. Empty for the initial START activation.
	TriggeredBy string `json:"triggeredBy,omitempty"`

	// Branch is the composite branch string assigned to this
	// activation at scheduling time. Empty for nodes that inherit
	// the root branch (single-successor chains); populated for
	// nodes scheduled after a fan-out and for JoinNodes resolving
	// the common branch prefix of their predecessors.
	//
	// Persisted so resume can reconstruct the same branch tree on
	// re-entry, which is required for JoinNode's common-prefix
	// derivation to remain stable across pause/resume turns.
	Branch string `json:"branch,omitempty"`

	// Interrupts holds the long-running tool call IDs the node is
	// waiting on; lets resume match a human's FunctionResponse to the
	// node. Mirrors adk-python NodeState.interrupts.
	//
	// It is non-empty for a node waiting on long-running interrupts,
	// and also while Status is NodePending for a partially resumed
	// re-entry node, where some interrupts are resolved and others are
	// not and the node runs again to re-interrupt for the rest. A node
	// parked by WaitForOutput also reaches NodeWaiting, but with this
	// field empty: that park creates no interrupt ID, so there is
	// nothing here to match a response against.
	Interrupts []string `json:"interrupts,omitempty"`

	// interruptSchemas maps an interrupt ID to its declared response
	// schema, re-extracted from the pause event during rehydration.
	// Not persisted: the schema lives only in the events and is
	// rebuilt each turn (matching adk-python, which keeps no schema
	// on NodeState). Consumed by Resume to validate the payload.
	interruptSchemas map[string]*jsonschema.Schema

	// answeredThisTurn is true when this node's interrupt was
	// resolved by a user response that appeared in history for the
	// first time on the current resume turn (resolvedCount == 1), as
	// opposed to a duplicate resume that replays an already-consumed
	// response. Not persisted; rebuilt each turn from event history.
	// Lets Resume count a terminal handoff asker (no successors) as
	// an effective resume on its first turn while staying a no-op on
	// duplicates (idempotency).
	answeredThisTurn bool

	// resolvedAt is the session-event index of the latest user response
	// that resolved an interrupt on this node. Not persisted; rebuilt
	// each turn by ReconstructRunState so Resume can distinguish a
	// successor that already ran for a duplicate answer from one that
	// ran on an earlier turn before a held trigger paused the node again.
	resolvedAt int

	// deferredTriggers holds activations that arrived while this node
	// was paused on an interrupt and have not yet been dispatched.
	// Rebuilt each turn by ReconstructRunState from session history and
	// re-queued on the scheduler by Resume. Not persisted directly.
	deferredTriggers []deferredTrigger

	// Attempt is the number of times this node has been failed.
	Attempt int `json:"attempt,omitempty"`

	// ResumedInputs accumulates response payloads for re-entry-mode
	// nodes that yield RequestInput more than once during a single
	// activation lifecycle. Each Resume call adds the new response
	// keyed by its InterruptID. The map is exposed to the node via
	// ctx.ResumedInput on every re-entry activation, so the node
	// can observe responses to all prior requests, not only the
	// most recent one.
	//
	// Cleared when the node transitions to NodeCompleted; absent
	// for handoff-mode nodes (where successors receive the response
	// as input and the asker never re-runs).
	ResumedInputs map[string]any `json:"resumedInputs,omitempty"`
}

// deferredTrigger is a held activation for a node paused on an
// interrupt, rebuilt by ReconstructRunState from session history and
// re-queued on the scheduler by Resume once the paused activation finishes.
type deferredTrigger struct {
	input       any
	triggeredBy string
	branch      string
}

// RunState is the per-invocation lifecycle state for a workflow
// run. It is not carried across turns as a stored value: a resume
// turn rebuilds it by scanning session event history (see
// ReconstructRunState), which is how the workflow picks up where a
// previous turn left off.
type RunState struct {
	// Nodes is the per-node lifecycle map. Absent entries are
	// inactive.
	Nodes map[string]*NodeState `json:"nodes,omitempty"`

	// completed is the set of node names that already produced an
	// output in session history. Reconstructed by ReconstructRunState
	// and used by Resume to avoid re-triggering a handoff successor
	// that already ran on a prior turn (idempotency). Not persisted.
	completed map[string]bool

	// completedAt records the last session-event index at which each
	// node in completed emitted a completion/output event. Not persisted.
	completedAt map[string]int

	// eventCount is the number of events scanned by ReconstructRunState.
	// Not persisted.
	eventCount int
}

// NewRunState returns an empty state with the Nodes map
// initialized so callers can write to it without a nil check.
func NewRunState() *RunState {
	return &RunState{Nodes: map[string]*NodeState{}}
}

// EnsureNode returns the NodeState for the given node name,
// creating an inactive entry if none exists. The returned pointer
// is owned by the state and may be mutated in place.
func (s *RunState) EnsureNode(name string) *NodeState {
	if s.Nodes == nil {
		s.Nodes = map[string]*NodeState{}
	}
	ns, ok := s.Nodes[name]
	if !ok {
		ns = &NodeState{Status: NodeInactive}
		s.Nodes[name] = ns
	}
	return ns
}
