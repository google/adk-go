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
	"encoding/json"
	"fmt"
	"iter"
	"slices"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/session"
)

// A successful activation without output needs its own history record.
// Unlike Python's replay of a no-output dynamic node, this records proven
// success so a later resume does not repeat the node's side effects.
const workflowNodeCompletedKey = "adk.workflow.node_completed"

// An output event does not show that the activation completed. The node
// can still pause again or fail after it. An activation that was resumed
// with user responses and completed with output gets this record, so
// rehydration can tell that the responses were used up. It has its own
// key because readers take workflowNodeCompletedKey to mean a completion
// without output and set the node's output to nil.
//
// adk-python does not need it: it gives every run of a node its own run
// ID (ask@1, ask@2, ...) and scans each run separately. Go stamps every
// visit of a static node as @1, so this record stands in for per-visit
// run IDs and can go once Go assigns them.
const workflowNodeResumeCompletedKey = "adk.workflow.node_resume_completed"

const workflowBasePathPrefix = "adk.workflow.base_path."

const workflowFailedChildPathsKey = "adk.workflow.failed_child_paths"

// The scheduler of workflow W stores under workflowNodeTriggerPrefix+W the
// name of the node it set as TriggeredBy for a node's activation. It adds
// it to the node's pause events and to its failure and cancellation
// records, which is where a resume picks the node up again. History
// cannot tell which edge fired, so without it the input of a rerun node
// has to be guessed. The workflow name in the key keeps the records of
// nested workflows apart, as with workflowBasePathPrefix.
//
// Only the name is stored, never the input. Custom metadata is forwarded
// to A2A clients, and the input can be a node output that never leaves
// the server. The input is rebuilt from history instead (see
// resolveTriggerInputs).
const workflowNodeTriggerPrefix = "adk.workflow.trigger."

// The scheduler of workflow W records a trigger held for a node paused on
// an interrupt under workflowDeferredTriggerPrefix+W (storing only the
// triggering node's name, never its input, for the same A2A privacy reason
// as workflowNodeTriggerPrefix). Once that held activation is released and
// emits its first event on a resume turn, that event carries
// workflowDeferredConsumedPrefix+W = true so later resumes pop the consumed
// entry instead of running it again.
const (
	workflowDeferredTriggerPrefix  = "adk.workflow.deferred_trigger."
	workflowDeferredConsumedPrefix = "adk.workflow.deferred_consumed."
)

func deferredTriggerFrom(ev *session.Event, workflowName string) (string, bool) {
	from, ok := ev.CustomMetadata[workflowDeferredTriggerPrefix+workflowName].(string)
	return from, ok
}

// nodeTrigger is a trigger record read back from history: the recorded
// node, the position of the event that carried the record, the branch
// assigned to the activation (for held triggers), and the input rebuilt
// for it.
type nodeTrigger struct {
	from     string
	at       int
	branch   string
	input    any
	hasInput bool
}

// eventsBefore is the part of events before position n.
type eventsBefore struct {
	events session.Events
	n      int
}

func (e eventsBefore) Len() int                { return e.n }
func (e eventsBefore) At(i int) *session.Event { return e.events.At(i) }
func (e eventsBefore) All() iter.Seq[*session.Event] {
	return func(yield func(*session.Event) bool) {
		for i := range e.n {
			if !yield(e.events.At(i)) {
				return
			}
		}
	}
}

// resolveTriggerInputs sets the input of each recorded trigger to the
// output its node had in history just before the record, which is the
// output the scheduler passed on. A node triggered over START gets the
// workflow input later, in predecessorInput.
func (w *Workflow) resolveTriggerInputs(scans map[string]*nodeScanState, events session.Events, nodesByName map[string]Node, invocationID string) {
	resolve := func(t *nodeTrigger) {
		if t == nil || t.hasInput || t.from == Start.Name() {
			return
		}
		outputs, _ := collectNodeOutputs(eventsBefore{events, t.at}, nodesByName, invocationID, w.name)
		t.input, t.hasInput = outputs[t.from]
	}
	for _, scan := range scans {
		resolve(scan.trigger)
		for _, t := range scan.deferred {
			resolve(t)
		}
	}
}

// raisesInterrupt reports whether ev pauses its node.
func raisesInterrupt(ev *session.Event) bool {
	return slices.ContainsFunc(ev.LongRunningToolIDs, func(id string) bool { return id != "" })
}

const (
	workflowNodeOutcomeKey     = "adk.workflow.node_outcome"
	workflowDelegatedOutputKey = "adk.workflow.delegated_output"
)

const (
	workflowNodeFailureOutcome   = "failed"
	workflowNodeCancelledOutcome = "cancelled"
)

// Read markers recorded by the earlier PR revision as well as real
// error events. New attempt records use metadata, not terminal errors.
const (
	workflowNodeFailureCode   = "WorkflowNodeFailed"
	workflowNodeCancelledCode = "WorkflowNodeCancelled"
)

func workflowNodeOutcome(ev *session.Event) string {
	if outcome, ok := ev.CustomMetadata[workflowNodeOutcomeKey].(string); ok {
		if outcome == workflowNodeFailureOutcome || outcome == workflowNodeCancelledOutcome {
			return outcome
		}
	}
	if ev.ErrorCode == workflowNodeCancelledCode {
		return workflowNodeCancelledOutcome
	}
	if ev.ErrorCode != "" {
		return workflowNodeFailureOutcome
	}
	return ""
}

// completionRecorded reports whether the scheduler recorded on ev that
// an activation of the node completed. A dynamic node writes its
// delegated output under workflowNodeCompletedKey before the scheduler
// has seen the activation end, so that record alone is not one.
func completionRecorded(ev *session.Event) bool {
	if ev.CustomMetadata[workflowNodeResumeCompletedKey] == true {
		return true
	}
	if ev.CustomMetadata[workflowNodeCompletedKey] != true {
		return false
	}
	_, delegated := completedDelegatedOutput(ev)
	return !delegated
}

func completedDelegatedOutput(ev *session.Event) (any, bool) {
	if ev.CustomMetadata[workflowNodeCompletedKey] != true {
		return nil, false
	}
	value, ok := ev.CustomMetadata[workflowDelegatedOutputKey]
	return value, ok
}

// nodeScanState accumulates, per node, what the session history says
// about a paused run. Mirrors adk-python's _ChildScanState.
type nodeScanState struct {
	// interrupts are the long-running tool IDs the node raised
	// (insertion-ordered for stable reconstruction).
	interrupts []string
	seen       map[string]struct{}
	// Keep the last raw reply for each interrupt until schema validation.
	resolved map[string]map[string]any
	// resolvedCount maps an interrupt ID to how many user
	// FunctionResponse events in history resolved it. 1 means the
	// response arrived this turn for the first time; >1 means a
	// duplicate resume replayed an already-consumed response. Lets
	// Resume tell a genuine first resume from an idempotent no-op.
	resolvedCount map[string]int
	// schemas maps an interrupt ID to its declared response schema,
	// re-extracted from the pause FunctionCall args.
	schemas map[string]*jsonschema.Schema
	// consumed holds the answered interrupts of activations that have
	// since completed. Their responses went to those activations and
	// must not be handed to a later visit of the node (reached via
	// loop-back routing), and a repeated answer to one of them resumes
	// nothing.
	consumed map[string]struct{}
	branch   string
	finished bool
	failed   bool
	// trigger is the trigger record on the event of the node's latest
	// pause, failure or cancellation, nil if that event has none, as in
	// history written before the scheduler recorded triggers.
	trigger *nodeTrigger
	// deferred is the FIFO queue of triggers held while the node was
	// paused on an interrupt and not yet consumed by a subsequent resume.
	deferred []*nodeTrigger
	// resolvedAt is the index of the latest user FunctionResponse event
	// that resolved an interrupt belonging to this node.
	resolvedAt int
}

// consumeResolved marks every answered interrupt as consumed. Called
// when history records that an activation of the node completed. Output
// alone does not count: until the activation completes, a rerun after
// its next pause or after a failure still needs the answers.
func (s *nodeScanState) consumeResolved() {
	for id := range s.resolved {
		if s.consumed == nil {
			s.consumed = map[string]struct{}{}
		}
		s.consumed[id] = struct{}{}
	}
}

// reopen forgets the answer to an interrupt that the node raises again
// under the same ID, so the new pause waits for its own answer. The
// count goes too: the next answer is the first one for this pause.
// Mirrors adk-python _reconstruct_node_states, which drops the resolved
// response whenever an interrupt ID shows up again.
func (s *nodeScanState) reopen(id string) {
	delete(s.consumed, id)
	delete(s.resolved, id)
	delete(s.resolvedCount, id)
}

func (s *nodeScanState) addInterrupt(id string) {
	if s.seen == nil {
		s.seen = map[string]struct{}{}
	}
	if _, ok := s.seen[id]; ok {
		return
	}
	s.seen[id] = struct{}{}
	s.interrupts = append(s.interrupts, id)
}

// ReconstructRunState rebuilds the paused RunState by scanning session
// history instead of loading a persisted blob, mirroring adk-python's
// rehydration (workflow/utils/_rehydration_utils.py:
// _reconstruct_node_states + _workflow.py:_infer_node_state).
//
// For each node it collects the long-running interrupts it raised
// (Event.LongRunningToolIDs, attributed by event node path), the user
// FunctionResponses that resolved them, and each interrupt's declared
// response schema. inferNodeState then maps that scan to a NodeState
// (WAITING / PENDING+ResumedInputs / COMPLETED+Output). Failed
// activations are reconstructed for retry on a valid resume. Returns
// (nil, nil) when no node has interrupt or failure history.
//
// invocationID scopes the scan to a single logical run: events from
// other invocations are skipped, so a fresh run started in a session
// that already holds a completed run does not collide with it (a stable
// InterruptID reused across runs would otherwise rehydrate against the
// prior, already-resolved interrupt). The runner reuses the paused
// run's invocation ID for the resume turn, so the pause and its reply
// share it. Empty invocationID disables the filter (scan all history).
// Mirrors adk-python _reconstruct_node_states' invocation_id gate.
func (w *Workflow) ReconstructRunState(sess session.Session, invocationID string) (*RunState, error) {
	if sess == nil {
		return nil, nil
	}
	nodesByName := buildNodesByName(w.graph)
	events := sess.Events()

	// Stage 1: scan history into a per-node view of the pause
	// (interrupts raised, responses that resolved them, schemas).
	scans := w.scanHistory(events, nodesByName, invocationID)
	w.resolveTriggerInputs(scans, events, nodesByName, invocationID)

	// Stage 2: gather the inputs inferNodeState needs to rebuild a
	// re-entry node's input: every node's cached output, the set of
	// nodes that ran, and the workflow's seed input.
	nodeOutputs, completed, completedAt := collectNodeOutputsWithPositions(events, nodesByName, invocationID, w.name)
	workflowInput := firstUserInput(events, invocationID)

	// Stage 3: turn each interrupted node's scan into a NodeState.
	state, err := w.buildRunState(scans, nodesByName, nodeOutputs, workflowInput)
	if err != nil {
		return nil, err
	}
	if state == nil {
		return nil, nil
	}
	// Restore completed predecessors as well as interrupted nodes. Join
	// barriers consult Nodes, not the completed set used to skip replayed
	// successors, and need the predecessors' outputs after a resume.
	for name, output := range nodeOutputs {
		if _, exists := state.Nodes[name]; !exists {
			ns := &NodeState{Status: NodeCompleted, Output: output}
			if scan := scans[name]; scan != nil {
				ns.Branch = scan.branch
			}
			state.Nodes[name] = ns
		}
	}

	// Pending, failed and waiting nodes cannot suppress replay of a
	// successor. In particular, a failed attempt may already have emitted
	// output, but that output is not a completed result.
	for name, ns := range state.Nodes {
		if ns.Status != NodeCompleted {
			delete(completed, name)
			delete(completedAt, name)
		}
	}
	state.completed = completed
	state.completedAt = completedAt
	state.eventCount = events.Len()
	return state, nil
}

// scanHistory walks session events once and returns, per static graph
// node, what history says about a paused run: the long-running
// interrupts it raised, the user responses that resolved them, and
// each interrupt's declared response schema, and the latest result or
// failure. invocationID, when non-empty,
// restricts the scan to that invocation's events.
func (w *Workflow) scanHistory(events session.Events, nodesByName map[string]Node, invocationID string) map[string]*nodeScanState {
	scans := map[string]*nodeScanState{}
	interruptOwner := map[string]string{} // interrupt ID -> node name
	scanFor := func(name string) *nodeScanState {
		s := scans[name]
		if s == nil {
			s = &nodeScanState{
				resolved:      map[string]map[string]any{},
				resolvedCount: map[string]int{},
				schemas:       map[string]*jsonschema.Schema{},
			}
			scans[name] = s
		}
		return s
	}

	// A handoff forwards a reply without emitting an output event. Capture
	// it before a later visit or another reply changes the predecessor.
	recordedTriggerFrom := func(from string, at int, branch string) *nodeTrigger {
		t := &nodeTrigger{from: from, at: at, branch: branch}
		if prior := scans[from]; prior != nil {
			ns, err := w.inferNodeState(nodesByName[from], prior, nil, nil)
			if err == nil && ns.Status == NodeCompleted && len(ns.ResumedInputs) > 0 {
				t.input, t.hasInput = ns.Output, true
			}
		}
		return t
	}
	recordedTrigger := func(ev *session.Event, at int) *nodeTrigger {
		from, ok := ev.CustomMetadata[workflowNodeTriggerPrefix+w.name].(string)
		if !ok {
			return nil
		}
		return recordedTriggerFrom(from, at, ev.Branch)
	}

	for i := range events.Len() {
		ev := events.At(i)
		if ev == nil {
			continue
		}
		if invocationID != "" && ev.InvocationID != invocationID {
			continue
		}
		if ev.Partial {
			continue
		}
		ev = graphHistoryEvent(ev, w.name)

		// A user FunctionResponse resolves an interrupt — not the
		// tool's own initial "pending" response (authored by the
		// node). Mirrors adk-python's event.author == 'user' gate.
		// Last response per interrupt wins, so a retry after a
		// rejected payload supersedes the earlier one.
		if ev.Author == "user" && ev.Content != nil {
			for _, p := range ev.Content.Parts {
				fr := frPart(p)
				if fr == nil {
					continue
				}
				owner, ok := interruptOwner[fr.ID]
				if !ok {
					continue
				}
				sf := scanFor(owner)
				// A repeated answer must not reopen work that completed after
				// its first answer. A first answer invalidates pre-resume output.
				if sf.resolvedCount[fr.ID] == 0 || sf.failed {
					sf.finished = false
					sf.resolvedAt = i
				}
				sf.resolved[fr.ID] = fr.Response
				sf.resolvedCount[fr.ID]++
			}
			continue
		}

		// Interrupts the node raised, attributed to the static graph
		// node that emitted the event (NodeInfo.Path; dynamic children
		// fold into their static ancestor — see eventNodeName).
		owner := eventNodeName(ev, nodesByName)
		if _, ok := nodesByName[owner]; !ok {
			continue
		}
		// A held-trigger bookkeeping record enqueues onto the node's
		// deferred trigger FIFO without altering its current status.
		if from, ok := deferredTriggerFrom(ev, w.name); ok {
			s := scanFor(owner)
			s.deferred = append(s.deferred, recordedTriggerFrom(from, i, ev.Branch))
			continue
		}
		trigger := recordedTrigger(ev, i)
		s := scanFor(owner)
		if ev.CustomMetadata[workflowDeferredConsumedPrefix+w.name] == true && len(s.deferred) > 0 {
			s.deferred = s.deferred[1:]
			// A deferred activation starts only after the previous
			// activation has completed, so any earlier resolved
			// interrupts (including handoffs without a completion record)
			// are consumed and must not bleed into this activation.
			s.consumeResolved()
		}
		for _, name := range eventOutputOwners(ev, nodesByName) {
			sf := scanFor(name)
			sf.branch = ev.Branch
		}
		if own := ownEventNodeName(ev, nodesByName); own != "" {
			sf := scanFor(own)
			_, hasOutput := childEventOutput(ev)
			if hasOutput || ev.CustomMetadata[workflowNodeCompletedKey] == true {
				sf.branch = ev.Branch
				sf.finished, sf.failed = true, false
			} else if outcome := workflowNodeOutcome(ev); outcome != "" {
				sf.branch = ev.Branch
				sf.trigger = trigger
				sf.finished = false
				// A sibling failure may cancel an asker just after its
				// pause was persisted. Its interrupt still owns the resume;
				// cancellation must not replace that pause with a failure.
				sf.failed = outcome != workflowNodeCancelledOutcome || len(unresolvedInterrupts(sf)) == 0
			}
			if completionRecorded(ev) {
				sf.consumeResolved()
			}
		}
		if raisesInterrupt(ev) {
			s.trigger = trigger
		}
		for _, id := range ev.LongRunningToolIDs {
			if id == "" {
				continue
			}
			s.reopen(id)
			s.addInterrupt(id)
			s.finished = false
			if s.branch == "" {
				s.branch = ev.Branch
			}
			interruptOwner[id] = owner
			if sc := schemaFromEvent(ev, id); sc != nil {
				s.schemas[id] = sc
			}
		}
	}
	return scans
}

// collectNodeOutputs walks history once and returns each graph node's
// last own or explicitly delegated output, plus the set of nodes that
// emitted an event without a subsequent failure. Completion records
// allow a successful node with no output to contribute nil.
// The outputs feed predecessor-input reconstruction for re-entry
// nodes; completed lets Resume skip already-run successors. When
// invocationID is non-empty, events from other invocations are skipped
// so a prior run's completed nodes do not suppress the current run.
func collectNodeOutputs(events session.Events, nodesByName map[string]Node, invocationID, workflowName string) (outputs map[string]any, completed map[string]bool) {
	outputs, completed, _ = collectNodeOutputsWithPositions(events, nodesByName, invocationID, workflowName)
	return outputs, completed
}

func collectNodeOutputsWithPositions(events session.Events, nodesByName map[string]Node, invocationID, workflowName string) (outputs map[string]any, completed map[string]bool, completedAt map[string]int) {
	outputs = map[string]any{}
	completed = map[string]bool{}
	completedAt = map[string]int{}
	interruptOwner := map[string]string{}
	resolved := map[string]bool{}
	for i := range events.Len() {
		ev := events.At(i)
		if ev == nil {
			continue
		}
		if invocationID != "" && ev.InvocationID != invocationID {
			continue
		}
		if ev.Partial {
			continue
		}
		ev = graphHistoryEvent(ev, workflowName)
		if ev.Author == "user" && ev.Content != nil {
			for _, part := range ev.Content.Parts {
				if fr := frPart(part); fr != nil {
					if owner, ok := interruptOwner[fr.ID]; ok && !resolved[fr.ID] {
						delete(outputs, owner)
						delete(completed, owner)
						delete(completedAt, owner)
						resolved[fr.ID] = true
					}
				}
			}
			continue
		}
		// Held-trigger records do not indicate that the target node ran or completed.
		if _, ok := deferredTriggerFrom(ev, workflowName); ok {
			continue
		}
		name := eventNodeName(ev, nodesByName)
		if _, ok := nodesByName[name]; !ok {
			continue
		}
		completed[name] = true
		completedAt[name] = i
		for _, id := range ev.LongRunningToolIDs {
			if id != "" {
				interruptOwner[id] = name
				// Raised again, the ID waits for a new answer, and
				// that first answer clears output emitted before it.
				delete(resolved, id)
			}
		}
		if own := ownEventNodeName(ev, nodesByName); own != "" {
			if ev.CustomMetadata[workflowNodeCompletedKey] == true {
				if value, delegated := completedDelegatedOutput(ev); delegated {
					if _, exists := outputs[own]; value != nil || !exists {
						outputs[own] = value
					}
				} else {
					outputs[own] = nil
				}
			} else if _, hasOutput := childEventOutput(ev); !hasOutput && workflowNodeOutcome(ev) != "" {
				delete(outputs, own)
				delete(completed, own)
				delete(completedAt, own)
			}
		}
		// Prefer an explicit Output; otherwise derive it from the
		// model message when the event is flagged MessageAsOutput,
		// so a message-as-output node recovers its output on resume
		// (mirrors adk-python _reconstruct_node_states'
		// use_message_as_output branch).
		out, ok := childEventOutput(ev)
		if !ok {
			continue
		}
		for _, owner := range eventOutputOwners(ev, nodesByName) {
			outputs[owner] = out
		}
	}
	return outputs, completed, completedAt
}

// Workflows and graph nodes may share a name. Record the actual graph
// base rather than guessing which known path segment is the graph node.
// Older history has no base metadata; Run's conventional prefix is the
// best available fallback, while Resume and RunNode can be unprefixed.
func graphHistoryEvent(ev *session.Event, workflowName string) *session.Event {
	if ev.NodeInfo == nil {
		return ev
	}
	base, known := ev.CustomMetadata[workflowBasePathPrefix+workflowName].(string)
	if !known && workflowName != "" {
		base = workflowName + "@1"
	}
	if base == "" {
		return ev
	}
	copy := *ev
	info := *ev.NodeInfo
	info.Path = strings.TrimPrefix(info.Path, base+"/")
	info.OutputFor = make([]string, len(ev.NodeInfo.OutputFor))
	for i, path := range ev.NodeInfo.OutputFor {
		info.OutputFor[i] = strings.TrimPrefix(path, base+"/")
	}
	copy.NodeInfo = &info
	return &copy
}

// buildRunState maps interrupted or failed nodes' scans to NodeStates.
// Returns (nil, nil) when there is no interrupt or failure history.
func (w *Workflow) buildRunState(scans map[string]*nodeScanState, nodesByName map[string]Node, nodeOutputs map[string]any, workflowInput any) (*RunState, error) {
	var state *RunState
	for nodeName, scan := range scans {
		if len(scan.interrupts) == 0 && !scan.failed && len(scan.deferred) == 0 {
			continue
		}
		ns, err := w.inferNodeState(nodesByName[nodeName], scan, nodeOutputs, workflowInput)
		if err != nil {
			return nil, err
		}
		if ns == nil {
			continue
		}
		if state == nil {
			state = NewRunState()
		}
		state.Nodes[nodeName] = ns
	}
	return state, nil
}

// unresolvedInterrupts returns the interrupts the node raised that no
// user response has resolved yet, preserving insertion order.
func unresolvedInterrupts(scan *nodeScanState) []string {
	unresolved := make([]string, 0, len(scan.interrupts))
	for _, id := range scan.interrupts {
		if _, done := scan.resolved[id]; !done {
			unresolved = append(unresolved, id)
		}
	}
	return unresolved
}

// rerunsOnResume reports whether the node opted into re-entry mode
// (NodeConfig.RerunOnResume), in which Resume re-runs the node with
// the user responses rather than handing off to its successors.
func rerunsOnResume(node Node) bool {
	if node == nil {
		return false
	}
	r := node.Config().RerunOnResume
	return r != nil && *r
}

// validateResolved validates each surviving (last-wins) response
// against its declared schema and returns the responses keyed by
// interrupt ID. A superseded invalid payload never reaches here, and
// neither does a response that a completed activation of the node
// consumed.
func validateResolved(scan *nodeScanState) (map[string]any, error) {
	resumed := map[string]any{}
	for id, data := range scan.resolved {
		if _, done := scan.consumed[id]; done {
			continue
		}
		resp, err := validateStoredResponse(data, scan.schemas[id])
		if err != nil {
			return nil, fmt.Errorf("%w: interrupt %q: %w", ErrInvalidResumeResponse, id, err)
		}
		resumed[id] = resp
	}
	return resumed, nil
}

// inferNodeState maps a node's scan to a NodeState, mirroring
// adk-python _infer_node_state.
//
// Status priority:
//   - unresolved interrupts, re-run + some resolved -> NodePending
//     (partial resume: re-run with the resolved responses)
//   - unresolved interrupts otherwise               -> NodeWaiting
//   - latest attempt failed                         -> NodeFailed
//   - latest attempt produced a result              -> NodeCompleted
//   - all resolved, re-run                           -> NodePending (re-entry)
//   - all resolved, handoff                          -> NodeCompleted
//     with Output = the response (forwarded to successors by Resume)
func (w *Workflow) inferNodeState(node Node, scan *nodeScanState, nodeOutputs map[string]any, workflowInput any) (*NodeState, error) {
	unresolved := unresolvedInterrupts(scan)
	reenter := rerunsOnResume(node)

	resumed, err := validateResolved(scan)
	if err != nil {
		return nil, err
	}

	ns := &NodeState{
		Branch:           scan.branch,
		interruptSchemas: scan.schemas,
		resolvedAt:       scan.resolvedAt,
		deferredTriggers: buildDeferredTriggers(scan.deferred, nodeOutputs, workflowInput),
	}

	switch {
	case len(unresolved) > 0 && reenter && len(resumed) > 0:
		// Partial resume: re-run with resolved responses so the node
		// can proceed or re-interrupt.
		ns.Status = NodePending
		ns.ResumedInputs = resumed
		ns.Interrupts = unresolved
		ns.Input, ns.TriggeredBy = w.predecessorInput(node, scan.trigger, nodeOutputs, workflowInput)
	case len(unresolved) > 0:
		// Still waiting for the remaining interrupts.
		ns.Status = NodeWaiting
		ns.Interrupts = unresolved
		// A direct caller can pass the reply to Resume without ever
		// reconstructing the state again with the reply in history.
		if reenter {
			ns.Input, ns.TriggeredBy = w.predecessorInput(node, scan.trigger, nodeOutputs, workflowInput)
		}
		if len(resumed) > 0 {
			ns.ResumedInputs = resumed
		}
	case scan.failed:
		ns.Status = NodeFailed
		ns.ResumedInputs = resumed
		ns.Input, ns.TriggeredBy = w.predecessorInput(node, scan.trigger, nodeOutputs, workflowInput)
	case scan.finished:
		// A re-entry node may have finished on an earlier resume turn.
		// Its consumed interrupt must not turn it back into Pending.
		ns.Status = NodeCompleted
		ns.Output = nodeOutputs[node.Name()]
	case reenter:
		// All resolved, re-entry: re-run with the responses.
		ns.Status = NodePending
		ns.ResumedInputs = resumed
		ns.Input, ns.TriggeredBy = w.predecessorInput(node, scan.trigger, nodeOutputs, workflowInput)
	default:
		// All resolved, handoff: the node is done; its output is the
		// response, which Resume forwards to successors. Keep the
		// resolved responses so Resume can gate the idempotent
		// successor trigger on this turn's responses.
		ns.Status = NodeCompleted
		ns.Output = resumeOutput(resumed)
		ns.ResumedInputs = resumed
		// A response seen for the first time this turn (count == 1)
		// marks a genuine first resume; a duplicate turn replays an
		// already-counted response (>= 2) and must stay a no-op.
		for id := range resumed {
			if scan.resolvedCount[id] == 1 {
				ns.answeredThisTurn = true
				break
			}
		}
	}
	return ns, nil
}

func buildDeferredTriggers(triggers []*nodeTrigger, nodeOutputs map[string]any, workflowInput any) []deferredTrigger {
	if len(triggers) == 0 {
		return nil
	}
	out := make([]deferredTrigger, 0, len(triggers))
	for _, t := range triggers {
		if t == nil {
			continue
		}
		var input any
		switch {
		case t.from == Start.Name():
			input = workflowInput
		case t.hasInput:
			input = t.input
		default:
			input = nodeOutputs[t.from]
		}
		out = append(out, deferredTrigger{
			input:       input,
			triggeredBy: t.from,
			branch:      t.branch,
		})
	}
	return out
}

// predecessorInput returns the input and TriggeredBy for a node that
// resumes by running again, either because it reruns on resume or
// because its latest attempt failed and is retried.
//
// When the scheduler recorded which node triggered the last activation
// (see workflowNodeTriggerPrefix), TriggeredBy names that node, START
// included, and the input is that node's output just before the record
// (see resolveTriggerInputs), or the workflow input for START. adk-python
// gets the same result by replaying the graph on resume: START's
// successors get the workflow input (_seed_start_triggers in
// workflow/_workflow.py) and every other node gets the trigger.input of
// the edge that fired into it. A record is only used while the node it
// names is still a predecessor and, unless it is START, has output in
// history before the record.
//
// Otherwise, as in history written before triggers were recorded, the
// input is a guess from cached outputs: the first declared predecessor
// other than START that produced output, then the workflow input for a
// START successor. That predecessor need not be the one whose edge fired.
func (w *Workflow) predecessorInput(node Node, trigger *nodeTrigger, nodeOutputs map[string]any, workflowInput any) (any, string) {
	if node == nil {
		return nil, ""
	}
	incoming := w.graph.predecessorsOf(node)
	if len(incoming) == 0 {
		return nil, ""
	}
	if trigger != nil && slices.ContainsFunc(incoming, func(e Edge) bool { return e.From.Name() == trigger.from }) {
		if trigger.from == Start.Name() {
			return workflowInput, Start.Name()
		}
		if trigger.hasInput {
			return trigger.input, trigger.from
		}
	}
	for _, e := range incoming {
		from := e.From.Name()
		if from != Start.Name() {
			if out, ok := nodeOutputs[from]; ok {
				return out, from
			}
		}
	}
	for _, e := range incoming {
		if e.From.Name() == Start.Name() {
			return workflowInput, Start.Name()
		}
	}
	return nodeOutputs[incoming[0].From.Name()], incoming[0].From.Name()
}

// firstUserInput returns the seed workflow input: the text of the
// first user event in history (the original prompt), used as the
// START successor's input on re-entry. Resume turns (user
// FunctionResponses) are skipped. When invocationID is non-empty, only
// that invocation's user events are considered, so the seed is the
// current run's prompt rather than an earlier run's.
func firstUserInput(events session.Events, invocationID string) any {
	for i := range events.Len() {
		ev := events.At(i)
		if ev == nil || ev.Author != "user" || ev.Content == nil {
			continue
		}
		if invocationID != "" && ev.InvocationID != invocationID {
			continue
		}
		var text strings.Builder
		hasFR := false
		for _, p := range ev.Content.Parts {
			if p == nil {
				continue
			}
			if p.FunctionResponse != nil {
				hasFR = true
			}
			text.WriteString(p.Text)
		}
		if hasFR {
			continue
		}
		if text.String() != "" {
			return text.String()
		}
	}
	return nil
}

// eventNodeName returns the name of the static graph node that owns
// ev, for attribution during rehydration.
//
// Static node events are stamped with NodeInfo.Path == node name. A
// dynamic child invoked via RunNode carries a hierarchical path like
// "parent/child@1"; its interrupt is owned by the nearest static
// ancestor (the first path segment). Falls back to Author for the
// LlmAgent node path, where Author == node name and no path is set.
func eventNodeName(ev *session.Event, nodesByName map[string]Node) string {
	if ev.NodeInfo != nil && ev.NodeInfo.Path != "" {
		for name := range strings.SplitSeq(ev.NodeInfo.Path, "/") {
			if idx := strings.LastIndexByte(name, '@'); idx >= 0 {
				name = name[:idx]
			}
			if _, ok := nodesByName[name]; ok {
				return name
			}
		}
	}
	return ev.Author
}

// ownPathNodeName distinguishes a graph node's own events from events
// it forwards for dynamic descendants. Interrupt ownership deliberately
// uses eventNodeName's broader ancestor attribution instead.
func ownPathNodeName(path string, nodesByName map[string]Node) string {
	segments := strings.Split(path, "/")
	for i, segment := range segments {
		name := segment
		if idx := strings.LastIndexByte(segment, '@'); idx >= 0 {
			name = segment[:idx]
		}
		if _, known := nodesByName[name]; known {
			if i == len(segments)-1 {
				return name
			}
			return ""
		}
	}
	return ""
}

func ownEventNodeName(ev *session.Event, nodesByName map[string]Node) string {
	if ev.NodeInfo != nil && ev.NodeInfo.Path != "" {
		return ownPathNodeName(ev.NodeInfo.Path, nodesByName)
	}
	if _, known := nodesByName[ev.Author]; known {
		return ev.Author
	}
	return ""
}

// Only an emitter's own output or an explicit OutputFor delegation is
// a graph node's result. Folding a child path into its static ancestor
// would manufacture output for an orchestrator that discarded the result.
func eventOutputOwners(ev *session.Event, nodesByName map[string]Node) []string {
	if _, hasOutput := childEventOutput(ev); !hasOutput {
		return nil
	}
	var owners []string
	if own := ownEventNodeName(ev, nodesByName); own != "" {
		owners = append(owners, own)
	}
	if ev.NodeInfo != nil {
		for _, path := range ev.NodeInfo.OutputFor {
			if own := ownPathNodeName(path, nodesByName); own != "" {
				owners = append(owners, own)
			}
		}
	}
	return owners
}

// frPart returns the FunctionResponse on a part if present and keyed.
func frPart(p *genai.Part) *genai.FunctionResponse {
	if p == nil || p.FunctionResponse == nil || p.FunctionResponse.ID == "" {
		return nil
	}
	return p.FunctionResponse
}

// schemaFromEvent re-extracts the response schema for interrupt id
// from the pause event (RequestedInput or the adk_request_input
// FunctionCall args), mirroring adk-python _extract_schema_from_event.
// The schema lives only in the events; it is not persisted.
func schemaFromEvent(ev *session.Event, id string) *jsonschema.Schema {
	if ev.RequestedInput != nil && ev.RequestedInput.InterruptID == id {
		return ev.RequestedInput.ResponseSchema
	}
	if ev.Content == nil {
		return nil
	}
	for _, p := range ev.Content.Parts {
		if p == nil {
			continue
		}
		fc := p.FunctionCall
		if fc == nil || fc.Name != WorkflowInputFunctionCallName || fc.ID != id {
			continue
		}
		if raw, ok := fc.Args["responseSchema"]; ok {
			if sc, ok := raw.(*jsonschema.Schema); ok {
				return sc
			}
		}
	}
	return nil
}

// validateStoredResponse distinguishes a result field from a FunctionResponse wrapper.
func validateStoredResponse(data map[string]any, schema *jsonschema.Schema) (any, error) {
	unwrapped := unwrapResponse(data)
	result, ok := data["result"]
	if schema == nil || len(data) != 1 || !ok || !declaresResponseField(schema, "result") {
		return validateResumeResponse(unwrapped, schema)
	}

	// Validating the unwrapped object first can silently drop an optional result.
	// Prefer a complete answer entered as JSON text as in adk-python, but
	// keep the literal string if the decoded object fails validation.
	first, fallback := any(data), unwrapped
	if _, text := result.(string); text && isObjectAnswer(unwrapped, schema) {
		first, fallback = unwrapped, data
	}
	if valid, err := validateResumeResponse(first, schema); err == nil {
		return valid, nil
	}
	// Go clients can also wrap an entire object with its own result field.
	return validateResumeResponse(fallback, schema)
}

func isObjectAnswer(value any, schema *jsonschema.Schema) bool {
	object, _ := value.(map[string]any)
	if len(object) == 0 {
		return false
	}
	for key := range object {
		if !declaresResponseField(schema, key) {
			return false
		}
	}
	return true
}

// Resolved.Schema keeps the original root, so check direct references to
// local definitions when looking up the fields of an answer.
func declaresResponseField(schema *jsonschema.Schema, key string) bool {
	if schema.Properties[key] != nil {
		return true
	}
	var def *jsonschema.Schema
	if name, ok := strings.CutPrefix(schema.Ref, "#/$defs/"); ok {
		def = schema.Defs[name]
	} else if name, ok := strings.CutPrefix(schema.Ref, "#/definitions/"); ok {
		def = schema.Definitions[name]
	}
	return def != nil && def.Properties[key] != nil
}

// unwrapResponse extracts the original value from a FunctionResponse
// payload. A sole single-key wrapper — {"result": v} (adk-python),
// {"response": v} or {"payload": v} (adk-go) — is unwrapped, with
// string values JSON-parsed when possible; anything else passes
// through. Mirrors adk-python _unwrap_response, extended with the
// adk-go keys for cross-runtime sessions.
func unwrapResponse(data map[string]any) any {
	if len(data) != 1 {
		return data
	}
	for _, key := range []string{"result", "response", "payload"} {
		v, ok := data[key]
		if !ok {
			continue
		}
		if s, isStr := v.(string); isStr {
			var parsed any
			if err := json.Unmarshal([]byte(s), &parsed); err == nil {
				return parsed
			}
			return s
		}
		return v
	}
	return data
}
