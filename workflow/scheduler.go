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
	"context"
	"errors"
	"fmt"
	"maps"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

// defaultEventQueueCapacity bounds the buffered channel between
// node-runner goroutines and the consumer. A small fixed capacity
// keeps backpressure tight without serializing producers.
const defaultEventQueueCapacity = 16

var (
	// ErrMultipleOutputs is returned when a node yields more than
	// one event with Event.Output set. A node activation may emit
	// at most one output value.
	ErrMultipleOutputs = errors.New("workflow: node produced multiple events with output values; only one event per execution can carry output")

	// ErrMultipleRoutingEvents is returned when a node yields more
	// than one event whose Routes field is set. A node activation
	// may emit at most one routing decision.
	ErrMultipleRoutingEvents = errors.New("workflow: node produced multiple events with route tags; only one event per execution can specify routes")

	// ErrMultipleTerminalOutputs is returned when more than one
	// terminal node produced output in a run, making the workflow's
	// output ambiguous. See scheduler.finalize for the exact rule.
	ErrMultipleTerminalOutputs = errors.New("workflow: multiple terminal nodes produced output; a workflow must have at most one terminal output")
)

// scheduler drives a single Workflow.Run invocation. It owns the
// per-node task table, the event channel, lifecycle counters, and
// the parent invocation context — none of which survive across
// processes. The persistable view of the same run (node statuses,
// inputs, triggers) lives on the embedded *RunState.
//
// Concurrency model: producer-consumer over eventQueue.
//
//   - Producers are the per-node goroutines started by scheduleNode.
//     They only send to eventQueue (events and a final completion);
//     they never read from it and never touch any other scheduler
//     field.
//   - The consumer is the single goroutine running scheduler.run
//     (the caller of Workflow.Run). It is the only reader of
//     eventQueue and the only mutator of runsByName, runCancels,
//     state.Nodes, and per-node accumulators.
//
// Because producers and the consumer share only eventQueue (a
// channel — already safe for concurrent use), the consumer-only
// fields below need no mutex.
type scheduler struct {
	state       *RunState       // persisted lifecycle state
	graph       *graph          // adjacency, terminal lookup
	nodesByName map[string]Node // built once at construction; lets handleCompletion resolve a completion's name back to its Node in O(1)
	terminals   map[string]bool // terminal graph nodes (designated use_as_output)

	// Per-node accumulators, created when a node is scheduled and
	// deleted on its completion. Owned by the consumer goroutine.
	runsByName map[string]*nodeRun

	// Per-node cancel funcs. Owned by the consumer goroutine.
	runCancels map[string]context.CancelFunc

	// nodesCtx is the parent of every per-node context, and cancelNodes
	// cancels it. A detached RunNode child runs under its node's context
	// after the node completed, so cancelAll cancels this rather than
	// only the running nodes. Set by the first startNode.
	nodesCtx    agent.Context
	cancelNodes context.CancelFunc

	// Timers for scheduled retries. Owned by the consumer goroutine.
	retryTimers map[string]*time.Timer

	// eventQueue carries events and completions from producer
	// goroutines to the consumer.
	eventQueue chan queueItem
	wg         sync.WaitGroup

	// detached tracks the RunNode children that dynamic nodes of this
	// workflow did not wait for; run keeps going until they finish.
	detached *detachedRuns

	parentCtx    agent.Context
	workflowName string

	// maxConcurrency caps len(runsByName); 0 disables the cap.
	// When at the cap, scheduleResumedNode enqueues into
	// pendingQueue (status NodePending) and the consumer drains
	// pendingQueue via tryDispatchPending on each completion.
	// Set once at construction; immutable thereafter.
	maxConcurrency int

	// pendingQueue holds activations queued while the
	// concurrency cap is saturated. FIFO; nodes are dispatched
	// in arrival order as in-flight nodes complete. Owned by the
	// consumer goroutine.
	pendingQueue []pendingActivation

	// deferred holds, per node name, activations that arrived while
	// that node was busy (see isBusy), in arrival order. Activations
	// of one node never overlap: runsByName and runCancels hold one
	// entry per name, so a second concurrent activation would
	// overwrite the first. Each completion releases the next one.
	// Mirrors adk-python's per-node trigger_buffer. Owned by the
	// consumer goroutine.
	deferred map[string][]pendingActivation
}

// pendingActivation is a deferred scheduleResumedNode call, kept on
// the consumer-owned pendingQueue while the concurrency cap is
// saturated, or on deferred while its node is busy.
type pendingActivation struct {
	node         Node
	input        any
	triggeredBy  string
	branch       string
	resumeInputs map[string]any // nil for non-resume schedules
	persisted    bool           // true once recorded in session history as a held trigger
}

// nodeRun accumulates mid-flight state for a running node goroutine.
// Owned exclusively by the consumer goroutine: mutations happen on
// eventItem delivery and reads happen on completionItem arrival.
//
// Duplicate outputs or routing events record an error on the struct
// without overwriting the first value, and the consumer surfaces
// the error at completion.
type nodeRun struct {
	routingEvent *session.Event // at most one; multiple is an error
	output       any            // single Event.Output; nil if hasOutput is false
	hasOutput    bool           // distinguishes "no output yet" from "output was nil"
	err          error          // set on duplicate output or duplicate routing event
	branch       string         // composite branch assigned at scheduling; used to stamp Event.Branch when the node leaves it empty
	nodePath     string         // hierarchical path assigned at scheduling (e.g. "parent/child@1" or "child@1")

	// interruptIDs are unresolved long-running tool call IDs raised by
	// the node's events. A non-empty set at completion parks the node
	// in NodeWaiting. Mirrors adk-python's Context._interrupt_ids.
	interruptIDs map[string]struct{}

	// usedResponses is set at completion when the activation held user
	// responses from a resume. completionEvent records that completion
	// so rehydration stops offering the responses to later visits.
	usedResponses bool

	// fromDeferred is true when this activation was dispatched from a
	// persisted held trigger. Cleared once the activation's first yielded
	// event (or completionEvent) stamps workflowDeferredConsumedPrefix.
	fromDeferred bool

	// end is the node's state as this activation left it, saved before
	// its successors are scheduled. A successor can be the node itself:
	// starting or queueing it resets the node's NodeState before
	// completionEvent reads it.
	end *NodeState
}

// recordErr stores err as the accumulator's first error. Subsequent
// calls are no-ops, preserving the first failure for handleCompletion
// to surface.
func (nr *nodeRun) recordErr(err error) {
	if nr.err == nil {
		nr.err = err
	}
}

// setRoutingEvent stores ev as the node's single routing event. A
// second call records ErrMultipleRoutingEvents instead of overwriting.
func (nr *nodeRun) setRoutingEvent(ev *session.Event, nodeName string) {
	if nr.routingEvent != nil {
		nr.recordErr(fmt.Errorf("%w: node %q", ErrMultipleRoutingEvents, nodeName))
		return
	}
	nr.routingEvent = ev
}

// trackInterrupts accumulates the node's long-running tool call IDs.
//
// It does NOT resolve an interrupt from a FunctionResponse seen in the
// same run: that is the tool's own initial "pending" response, not the
// reply. The real reply arrives on a later turn — a fresh run that does
// not re-raise the call, so its interrupt set is empty and the node
// completes. Mirrors adk-python: the long-running call ends the turn
// and the pause persists until a new invocation answers it.
func (nr *nodeRun) trackInterrupts(ev *session.Event) {
	if ev == nil {
		return
	}
	for _, id := range ev.LongRunningToolIDs {
		if id == "" {
			continue
		}
		if nr.interruptIDs == nil {
			nr.interruptIDs = map[string]struct{}{}
		}
		nr.interruptIDs[id] = struct{}{}
	}
}

// setOutput stores out as the node's single output value. A second
// call records ErrMultipleOutputs instead of overwriting.
func (nr *nodeRun) setOutput(out any, nodeName string) {
	if nr.hasOutput {
		nr.recordErr(fmt.Errorf("%w: node %q", ErrMultipleOutputs, nodeName))
		return
	}
	nr.output = out
	nr.hasOutput = true
}

// queueItem is sealed: only types in this package can satisfy it.
// The unexported sentinel method enforces the seal at compile time.
type queueItem interface{ isQueueItem() }

// eventItem carries one event from a node-runner goroutine to the
// consumer. nodeName is required so the consumer can correlate the
// event with the right nodeRun without relying on channel-FIFO-
// per-task semantics (which Go channels do not provide).
//
// processed, when non-nil, is a back-pressure handshake: the producing
// goroutine blocks until the consumer closes it (after the event is
// yielded and persisted), so a non-partial function-response is in the
// session before the node's flow rebuilds the next model request.
// Mirrors adk-python's enqueue_event/processed_signal handshake. Nil
// for partial events, which are fire-and-forget.
type eventItem struct {
	nodeName  string
	ev        *session.Event
	processed chan struct{}
}

func (eventItem) isQueueItem() {}

// completionItem signals that a node-runner goroutine has finished.
// err is nil on success; non-nil errors are classified by the
// consumer via errors.Is (currently: context.Canceled,
// context.DeadlineExceeded, anything else → NodeFailed).
type completionItem struct {
	nodeName  string
	err       error
	inventory failureInventory
}

func (completionItem) isQueueItem() {}

// retryItem signals that a node should be retried after a delay.
type retryItem struct {
	node        Node
	input       any
	triggeredBy string
	branch      string
}

func (retryItem) isQueueItem() {}

// newScheduler returns an initialized scheduler ready for the
// consumer to drive. The caller is responsible for seeding the
// initial trigger (typically Start with the user input).
//
// maxConcurrency caps len(runsByName) at any point in time:
// scheduleResumedNode enqueues into pendingQueue when the cap is
// reached, and the consumer drains the queue via
// tryDispatchPending as in-flight nodes complete. 0 disables the
// cap (unlimited).
func newScheduler(parent agent.Context, g *graph, maxConcurrency int) *scheduler {
	eventQueue := make(chan queueItem, defaultEventQueueCapacity)
	return &scheduler{
		state:          NewRunState(),
		graph:          g,
		nodesByName:    buildNodesByName(g),
		terminals:      g.terminalNodeNames(),
		runsByName:     map[string]*nodeRun{},
		runCancels:     map[string]context.CancelFunc{},
		retryTimers:    map[string]*time.Timer{},
		deferred:       map[string][]pendingActivation{},
		eventQueue:     eventQueue,
		detached:       &detachedRuns{queue: eventQueue},
		parentCtx:      parent,
		maxConcurrency: maxConcurrency,
	}
}

// buildNodesByName walks the graph's edges and returns the name→Node
// lookup. Lets handleCompletion resolve a completion's node name to
// its instance in O(1) instead of scanning the full table.
func buildNodesByName(g *graph) map[string]Node {
	nodesByName := map[string]Node{}
	for n, edges := range g.successors {
		nodesByName[n.Name()] = n
		for _, e := range edges {
			nodesByName[e.To.Name()] = e.To
		}
	}
	return nodesByName
}

// scheduleNode launches a per-node goroutine for n with the given
// input. The node's lifecycle status transitions to NodeRunning, and
// the node is registered in runsByName and runCancels. The goroutine
// wrapper is responsible for pushing exactly one completionItem when
// it returns (success, error, panic, or cancellation).
//
// branch is the composite branch string this activation runs under;
// empty means inherit the workflow's root branch. Branch scopes
// LLM history visibility (via the flow processor's branch-prefix
// filter) and gets stamped onto every emitted event when the node
// leaves Event.Branch empty.
//
// When the engine's max-concurrency cap is reached, the activation
// is enqueued instead of started; the node enters NodePending and
// the scheduler dispatches it as in-flight nodes complete.
//
// scheduleNode runs only on the consumer goroutine.
func (s *scheduler) scheduleNode(n Node, input any, triggeredBy, branch string) {
	s.scheduleResumedNode(n, input, triggeredBy, branch, nil)
}

// atConcurrencyLimit reports whether the number of in-flight
// activations has reached the configured cap. Always false when
// maxConcurrency is 0 (unlimited).
func (s *scheduler) atConcurrencyLimit() bool {
	return s.maxConcurrency > 0 && len(s.runsByName) >= s.maxConcurrency
}

// tryDispatchPending starts as many queued activations as the
// current concurrency budget allows. FIFO over pendingQueue;
// stops when the queue is empty or the cap is reached again.
//
// Called after every completion (and after retry-timer expiry)
// to make room-becoming-available immediately observable.
func (s *scheduler) tryDispatchPending() {
	for len(s.pendingQueue) > 0 && !s.atConcurrencyLimit() {
		next := s.pendingQueue[0]
		s.pendingQueue = s.pendingQueue[1:]
		s.startNode(next.node, next.input, next.triggeredBy, next.branch, next.resumeInputs, next.persisted)
	}
}

// scheduleResumedNode is like scheduleNode but additionally
// injects resumeInputs into the per-node context, so re-entry
// nodes can read the user-supplied response payload via
// ctx.ResumedInput(interruptID). resumeInputs is keyed by
// InterruptID; nil disables re-entry semantics and yields the same
// behavior as scheduleNode.
//
// When n is busy (see isBusy), or earlier activations of n are
// still deferred, the activation is deferred behind them without
// touching n's NodeState; releaseDeferred dispatches it once n is
// idle. Two activations of one node therefore never overlap, and
// they start in the order they were scheduled.
//
// When the engine's max-concurrency cap is reached, the
// activation is enqueued onto pendingQueue and the node enters
// NodePending instead of starting immediately. tryDispatchPending
// drains the queue as in-flight nodes complete.
//
// scheduleResumedNode runs only on the consumer goroutine.
func (s *scheduler) scheduleResumedNode(n Node, input any, triggeredBy, branch string, resumeInputs map[string]any) {
	act := pendingActivation{
		node:         n,
		input:        input,
		triggeredBy:  triggeredBy,
		branch:       branch,
		resumeInputs: resumeInputs,
	}
	if name := n.Name(); s.isBusy(name) || len(s.deferred[name]) > 0 {
		s.deferred[name] = append(s.deferred[name], act)
		return
	}
	s.dispatch(act)
}

// dispatch starts act, or enqueues it onto pendingQueue when the
// concurrency cap is reached. It does not check isBusy: callers
// either have, or are continuing the node's current activation (a
// retry).
func (s *scheduler) dispatch(act pendingActivation) {
	if s.atConcurrencyLimit() {
		ns := s.state.EnsureNode(act.node.Name())
		ns.Status = NodePending
		ns.Input = act.input
		ns.TriggeredBy = act.triggeredBy
		ns.Branch = act.branch
		s.pendingQueue = append(s.pendingQueue, act)
		return
	}
	s.startNode(act.node, act.input, act.triggeredBy, act.branch, act.resumeInputs, act.persisted)
}

// isWaitingOnInterrupt reports whether the named node is currently parked
// in NodeWaiting on at least one open interrupt (as opposed to a
// WaitForOutput park such as JoinNode, which has no interrupts).
func (s *scheduler) isWaitingOnInterrupt(name string) bool {
	ns := s.state.Nodes[name]
	return ns != nil && ns.Status == NodeWaiting && len(ns.Interrupts) > 0
}

// isBusy reports whether an activation of the named node is in
// flight: running, waiting for a retry, queued behind the
// concurrency cap, or paused on an interrupt. Mirrors the RUNNING and
// WAITING-with-interrupts checks in adk-python's
// Workflow._schedule_ready_nodes, adk-js's scheduleReadyNodes, and
// adk-java's Scheduler.scheduleReady.
//
// Triggers held while a node is paused on an interrupt are recorded in
// session history (see flushHeldTriggerEvents) so ReconstructRunState
// restores them and Resume dispatches them in arrival order once the
// paused activation finishes.
func (s *scheduler) isBusy(name string) bool {
	if _, ok := s.runsByName[name]; ok {
		return true
	}
	if _, ok := s.retryTimers[name]; ok {
		return true
	}
	if slices.ContainsFunc(s.pendingQueue, func(a pendingActivation) bool {
		return a.node.Name() == name
	}) {
		return true
	}
	return s.isWaitingOnInterrupt(name)
}

// releaseDeferred dispatches the oldest activation deferred for the
// named node, if the node is no longer busy.
func (s *scheduler) releaseDeferred(name string) {
	queue := s.deferred[name]
	if len(queue) == 0 || s.isBusy(name) {
		return
	}
	if len(queue) == 1 {
		delete(s.deferred, name)
	} else {
		s.deferred[name] = queue[1:]
	}
	s.syncDeferredTriggers(name)
	s.dispatch(queue[0])
}

// syncDeferredTriggers mirrors s.deferred[name] onto NodeState.deferredTriggers
// so callers passing an in-memory RunState directly to Resume observe the same
// held triggers as ReconstructRunState.
func (s *scheduler) syncDeferredTriggers(name string) {
	ns := s.state.Nodes[name]
	if ns == nil {
		return
	}
	queue := s.deferred[name]
	if len(queue) == 0 {
		ns.deferredTriggers = nil
		return
	}
	triggers := make([]deferredTrigger, len(queue))
	for i, act := range queue {
		triggers[i] = deferredTrigger{
			input:       act.input,
			triggeredBy: act.triggeredBy,
			branch:      act.branch,
		}
	}
	ns.deferredTriggers = triggers
}

// heldTriggerEvent builds the history bookkeeping event that records a
// trigger held while the target node is paused on an interrupt. Only the
// triggering node's name is written to CustomMetadata; the input is
// reconstructed from session history on resume.
func (s *scheduler) heldTriggerEvent(name string, act pendingActivation) *session.Event {
	if name == Start.Name() || s.graph.isRootWrapper {
		return nil
	}
	ev := session.NewEvent(s.parentCtx, s.parentCtx.InvocationID())
	ev.Branch = act.branch
	nodePath := name + "@1"
	if p := s.parentCtx.Path(); p != "" {
		nodePath = p + "/" + name + "@1"
	}
	ev.NodeInfo = &session.NodeInfo{Path: nodePath}
	ev.CustomMetadata = map[string]any{
		workflowBasePathPrefix + s.workflowName:        s.parentCtx.Path(),
		workflowDeferredTriggerPrefix + s.workflowName: act.triggeredBy,
	}
	return ev
}

// flushHeldTriggerEvents yields a bookkeeping event for every newly held
// activation queued behind a node paused on an interrupt. Returns false if
// yield asked to stop iteration.
func (s *scheduler) flushHeldTriggerEvents(yield func(*session.Event, error) bool) bool {
	if len(s.deferred) == 0 {
		return true
	}
	names := slices.Sorted(maps.Keys(s.deferred))
	for _, name := range names {
		if !s.isWaitingOnInterrupt(name) {
			continue
		}
		queue := s.deferred[name]
		s.syncDeferredTriggers(name)
		for i := range queue {
			if queue[i].persisted {
				continue
			}
			queue[i].persisted = true
			if ev := s.heldTriggerEvent(name, queue[i]); ev != nil {
				if !yield(ev, nil) {
					return false
				}
			}
		}
	}
	return true
}

// startNode is the unguarded core of scheduleResumedNode: it
// creates the per-node context, registers bookkeeping, and
// launches the runner goroutine. Always honors the call; the
// busy and concurrency-cap checks are done by scheduleResumedNode
// and dispatch before reaching here.
func (s *scheduler) startNode(n Node, input any, triggeredBy, branch string, resumeInputs map[string]any, fromDeferred bool) {
	name := n.Name()

	// Per-node context: WithTimeout when Config().Timeout > 0,
	// WithCancel otherwise. Either way it inherits from parentCtx,
	// so an ambient deadline on the workflow invocation still
	// applies.
	cfg := n.Config()
	var cancel context.CancelFunc

	nodePath := name + "@1"
	if p := s.parentCtx.Path(); p != "" {
		nodePath = p + "/" + name + "@1"
	} else if s.graph.isRootWrapper {
		nodePath = ""
	}

	runID := "1"
	ofa := s.terminalAncestors(name)
	var dss agent.DynamicSubScheduler
	if s.nodesCtx == nil {
		s.nodesCtx, s.cancelNodes = s.parentCtx.WithAgentCancel()
	}
	perNodeCtx := s.nodesCtx.WithDelta(&agent.CommonContextDelta{
		ResumeInputs: &resumeInputs,
		InvocationContextDelta: &agent.InvocationContextDelta{
			Branch: &branch,
		},
		Path:               &nodePath,
		RunID:              &runID,
		SubScheduler:       &dss,
		OutputForAncestors: &ofa,
	})

	if cfg.Timeout > 0 {
		perNodeCtx, cancel = perNodeCtx.WithAgentTimeout(cfg.Timeout)
	} else {
		perNodeCtx, cancel = perNodeCtx.WithAgentCancel()
	}
	perNodeCtx = withDetachedRuns(perNodeCtx, s.detached)

	ns := s.state.EnsureNode(name)
	ns.Status = NodeRunning
	ns.Output = nil
	ns.Input = input
	ns.TriggeredBy = triggeredBy
	ns.Branch = branch
	s.runsByName[name] = &nodeRun{branch: branch, nodePath: nodePath, fromDeferred: fromDeferred}

	s.runCancels[name] = cancel
	s.wg.Add(1)

	go runNode(s.eventQueue, &s.wg, name, n, perNodeCtx, input)
}

// scheduleRetry schedules a retry for node n after the given delay.
// branch is preserved across attempts so retries do not silently
// move the node to a different branch.
func (s *scheduler) scheduleRetry(n Node, input any, triggeredBy, branch string, delay time.Duration) {
	timer := time.AfterFunc(delay, func() {
		select {
		case s.eventQueue <- retryItem{node: n, input: input, triggeredBy: triggeredBy, branch: branch}:
		case <-s.parentCtx.Done():
		}
	})
	s.retryTimers[n.Name()] = timer
}

// runNode is the per-node goroutine wrapper. It drives the node's
// iter.Seq2, pushes events into the queue, and ends with exactly
// one completionItem. A panic in the node body is recovered and
// reported as a completion error so the consumer never deadlocks
// waiting for a vanished goroutine.
//
// Event sends select on ctx.Done(): if the scheduler has canceled
// this node, an in-progress send to a full eventQueue does not
// deadlock — the goroutine drops the pending event and proceeds to
// completion. The completion send is unconditional because the
// consumer's runsByName bookkeeping relies on it.
func runNode(
	out chan<- queueItem,
	wg *sync.WaitGroup,
	name string,
	n Node,
	ctx agent.Context,
	input any,
) {
	defer wg.Done()

	span, ctx := startNodeSpan(ctx, n)
	defer span.end()

	// completion holds the final completionItem. It is sent in the
	// outer defer so panic recovery, normal exit, and cancellation
	// all funnel through the same send path.
	completion := completionItem{nodeName: name}
	defer func() {
		if r := recover(); r != nil {
			// The panic value can carry anything the node held, and the run
			// error can reach REST clients and models: send a generic error
			// out, and leave the value and the stack to recordPanic, which
			// records them on a span only when content capture allows it.
			completion.err = fmt.Errorf("node %q panicked", name)
			span.recordPanic(completion.err, fmt.Errorf("node %q panicked: %v\nstack: %s", name, r, debug.Stack()))
			completion.inventory = failureInventory{}
			out <- completion
			return
		}
		span.recordError(completion.err, nil)
		out <- completion
	}()

	validated, err := n.ValidateInput(input)
	if err != nil {
		completion.err = fmt.Errorf("%w for node %q: %w", ErrInputValidation, name, err)
		return
	}
	ctx, inventoryRecorder := withFailureInventory(ctx, n)

	for ev, err := range n.Run(ctx, validated) {
		if err != nil {
			completion.err = err
			completion.inventory = inventoryRecorder.snapshot()
			return
		}
		// Block on non-partial events until the consumer has persisted
		// them (see eventItem.processed). Partial events are
		// fire-and-forget.
		var processed chan struct{}
		if ev != nil && !ev.LLMResponse.Partial {
			processed = make(chan struct{})
		}
		select {
		case out <- eventItem{nodeName: name, ev: ev, processed: processed}:
		case <-ctx.Done():
			completion.err = ctx.Err()
			return
		}
		if processed != nil {
			select {
			case <-processed:
			case <-ctx.Done():
				completion.err = ctx.Err()
				return
			}
		}
	}
	// If the node's iter returned cleanly but the context was
	// canceled or its deadline elapsed, surface that as the
	// completion error: the node likely returned because it observed
	// ctx.Done(), and the consumer needs to classify it.
	if ctxErr := ctx.Err(); ctxErr != nil {
		completion.err = ctxErr
	}
}

// echoesCancellation reports whether err is the dying invocation
// context reflected back by a node rather than a failure the node
// determined for itself. runNode sets completion.err to ctx.Err() when
// a node returns because its context died, so the echo takes three
// shapes: the parent's own error (context.DeadlineExceeded for a
// request timeout), its cause (set via context.WithCancelCause), or a
// plain context.Canceled from the per-node cancel that cancelAll fires
// in response — a node can observe that before the parent's deadline.
//
// Only meaningful once s.parentCtx has failed; context.Cause returns
// nil for a live context and errors.Is(err, nil) is never true.
func (s *scheduler) echoesCancellation(err error) bool {
	return errors.Is(err, context.Canceled) ||
		errors.Is(err, s.parentCtx.Err()) ||
		errors.Is(err, context.Cause(s.parentCtx))
}

// cancelAll cancels every running task. Idempotent: canceled
// goroutines may still push events that already left the producer
// before observing ctx.Done(); the consumer continues draining
// until runsByName is empty.
//
// Also drops the pendingQueue so queued (NodePending) activations
// do not start after cancellation. Their NodeState is left as
// NodePending — the surrounding RunState snapshot preserves the
// fact that they were ready-but-not-yet-started. Deferred
// activations are not released while the run drains.
//
// cancelAll runs only on the consumer goroutine.
func (s *scheduler) cancelAll() {
	for _, cancel := range s.runCancels {
		cancel()
	}
	if s.cancelNodes != nil {
		s.cancelNodes()
	}
	for _, t := range s.retryTimers {
		t.Stop()
	}
	s.retryTimers = nil
	s.pendingQueue = nil
}

// cleanup ends a run, however run returned, the consumer's yield
// panicking included. It cancels every node context, completed nodes'
// too, so none stays attached to a long-lived invocation context;
// drains whatever is still running, which only a run that did not
// finish leaves; and waits for the node goroutines.
func (s *scheduler) cleanup() {
	s.cancelAll()
	if len(s.runsByName) > 0 || !s.detached.closeIfIdle() {
		s.run(nil, true)
	}
	s.wg.Wait()
}

// run is the single-consumer loop. It drains the eventQueue, applies
// state-side effects, yields events to the caller, and schedules
// successor nodes when a node completes. Returns when all running
// tasks have signaled completion.
// Start with draining=true only after canceling tasks for a caller that
// has already stopped consuming. In that mode yield is never called.
//
// On non-nil yield-return-false (caller broke from the range loop)
// or on a non-retryable node error, run cancels all in-flight
// tasks and continues draining until runsByName is empty, then
// surfaces the original error (if any) via yield.
//
// run runs on the caller's goroutine (the goroutine that called
// Workflow.Run); it is the only mutator of state.Nodes and the
// node-side accumulators.
func (s *scheduler) run(yield func(*session.Event, error) bool, draining bool) {
	var pendingErr error // first non-nil node error; surfaced after drain
	var pendingInventory failureInventory
	var cancelErr error      // cause of an external cancellation; surfaced only when no node reported an error
	consumerGone := draining // no further yield is allowed after consumer exit, including initial cleanup

	doneChan := s.parentCtx.Done()

	for len(s.runsByName) > 0 || len(s.retryTimers) > 0 || !s.detached.closeIfIdle() {
		var item queueItem
		select {
		case item = <-s.eventQueue:
		case <-doneChan:
			doneChan = nil // Disable this case so we don't busy loop
		}

		// Cancellation of the invocation context is external to the
		// scheduler: cancelAll only cancels the per-node contexts, so
		// parentCtx stays live through sibling cancellation. Record the
		// cause and start draining here rather than in the doneChan case
		// alone, because a ready doneChan does not have to win the select
		// — a queued completion can be picked ahead of it, and the loop
		// can exit before it is ever selected (e.g. cancelAll stops the
		// last pending retry timer). Either way the run must not report
		// success.
		if cancelErr == nil && s.parentCtx.Err() != nil {
			cancelErr = context.Cause(s.parentCtx)
			if !draining {
				draining = true
				s.cancelAll()
			}
		}

		switch it := item.(type) {
		case eventItem:
			s.handleEvent(it)
			if !draining {
				if !yield(it.ev, nil) {
					draining = true
					consumerGone = true
					s.cancelAll()
				}
			}
			// Release the producer's handshake now that the event is
			// yielded and persisted. Always signal — even when
			// draining — so a blocked producer does not leak.
			if it.processed != nil {
				close(it.processed)
			}
		case completionItem:
			nr := s.runsByName[it.nodeName]
			err := s.handleCompletion(it, !draining)
			if !consumerGone {
				if ev := s.completionEvent(it.nodeName, nr, it.inventory); ev != nil && !yield(ev, nil) {
					consumerGone = true
					draining = true
					s.cancelAll()
				}
			}
			if err != nil && pendingErr == nil {
				pendingErr = err
				if it.err != nil {
					pendingInventory = it.inventory.clone()
				}
				if !draining {
					draining = true
					s.cancelAll()
				}
			}
			// A slot just freed up; promote any queued
			// activations to running, then release the node's next
			// deferred activation if it is now idle.
			if !draining {
				s.tryDispatchPending()
				s.releaseDeferred(it.nodeName)
				if !consumerGone && !s.flushHeldTriggerEvents(yield) {
					consumerGone = true
					draining = true
					s.cancelAll()
				}
			}
		case retryItem:
			delete(s.retryTimers, it.node.Name())
			if !draining {
				// A retry continues the activation that failed, so it
				// goes ahead of any activation deferred behind it.
				s.dispatch(pendingActivation{node: it.node, input: it.input, triggeredBy: it.triggeredBy, branch: it.branch})
			}
		case detachedEventItem:
			// The child's node has completed, so the event updates no
			// activation's output, routes or interrupts; the child's
			// outcome arrives as a detachedDoneItem.
			s.stampEvent(it.ev, it.branch)
			if !draining && !yield(it.ev, nil) {
				draining = true
				consumerGone = true
				s.cancelAll()
			}
			if it.processed != nil {
				close(it.processed)
			}
		case detachedDoneItem:
			s.detached.handled()
			err := detachedOutcome(it)
			if err != nil && s.parentCtx.Err() != nil && s.echoesCancellation(err) {
				// The invocation's own cancellation, echoed back by the
				// child: run reports it as cancelErr below.
				err = nil
			}
			if err != nil && pendingErr == nil {
				pendingErr = err
				if !draining {
					draining = true
					s.cancelAll()
				}
			}
		}
	}

	// All goroutines have returned and pushed their final events.
	// Surface the first error to the caller — but not if the caller
	// already broke the range loop, since yielding after a false return
	// panics the iterator.
	//
	// A node's own error outranks the cancellation cause: when a caller
	// cancels because a node failed, "context canceled" alone would hide
	// the reason the run stopped.
	runErr := pendingErr
	if runErr == nil {
		runErr = cancelErr
	}
	if runErr != nil && !consumerGone {
		// A WorkflowNode forwards this error unchanged. Bridge its recovery
		// evidence to the enclosing activation without wrapping that error.
		publishFailureInventory(s.parentCtx, s.graph, pendingInventory)
		yield(nil, runErr)
		return
	}

	// Skip finalize when draining (canceled, consumer gone, or a node
	// errored): the run did not complete normally.
	if !draining {
		if !consumerGone && !s.flushHeldTriggerEvents(yield) {
			return
		}
		if err := s.finalize(); err != nil {
			yield(nil, err)
		}
	}
}

// Output events alone cannot distinguish success from a partial result
// followed by failure, or record successful completion with no output.
// Keep those outcomes in history without persisting the node's error text.
//
// A completion with output is recorded only for an activation that used
// resume responses. Nothing else reads such a record, and one per node
// would add an event to every step of every run.
func (s *scheduler) completionEvent(name string, nr *nodeRun, inventory failureInventory) *session.Event {
	if name == Start.Name() || s.graph.isRootWrapper || nr == nil {
		return nil
	}
	ns := s.state.Nodes[name]
	if nr.end != nil {
		ns = nr.end
	}
	if ns == nil {
		return nil
	}
	var outcome string
	completedKey := workflowNodeCompletedKey
	emitCompletion := false
	switch ns.Status {
	case NodeFailed, NodePending:
		outcome = workflowNodeFailureOutcome
		emitCompletion = true
	case NodeCancelled:
		outcome = workflowNodeCancelledOutcome
		emitCompletion = true
	case NodeCompleted:
		if ns.Output == nil {
			emitCompletion = true
		} else if nr.usedResponses {
			completedKey = workflowNodeResumeCompletedKey
			emitCompletion = true
		}
	}
	if !emitCompletion && !nr.fromDeferred {
		return nil
	}
	ev := session.NewEvent(s.parentCtx, s.parentCtx.InvocationID())
	ev.Branch = ns.Branch
	path := nr.nodePath
	if path == "" {
		path = name
	}
	ev.NodeInfo = &session.NodeInfo{Path: path}
	ev.CustomMetadata = map[string]any{workflowBasePathPrefix + s.workflowName: s.parentCtx.Path()}
	if nr.fromDeferred {
		ev.CustomMetadata[workflowDeferredConsumedPrefix+s.workflowName] = true
		nr.fromDeferred = false
	}
	if outcome != "" {
		// A failed attempt can still recover through retries or a parent
		// fallback. ErrorCode would terminate AgentTool/A2A consumers.
		ev.CustomMetadata[workflowNodeOutcomeKey] = outcome
		s.recordTrigger(ev.CustomMetadata, name)
		recordFailedChildPaths(ev.CustomMetadata, inventory)
	} else if emitCompletion {
		ev.CustomMetadata[completedKey] = true
	}
	return ev
}

// recordTrigger stores in metadata the node that triggered the node's
// current activation (see workflowNodeTriggerPrefix). It stores the name
// only: metadata reaches A2A clients, and the input may not.
func (s *scheduler) recordTrigger(metadata map[string]any, name string) {
	ns := s.state.Nodes[name]
	if ns == nil {
		return
	}
	metadata[workflowNodeTriggerPrefix+s.workflowName] = ns.TriggeredBy
}

// finalize errors if more than one terminal node (no outgoing edges,
// excluding START) produced output in this run. It counts actual
// outputs, not graph shape, so fan-out and conditional-routing graphs
// with several terminal branches are fine as long as at most one yields
// output. No-op while a node is interrupted: the run has not finished.
// Mirrors adk-python's Workflow._finalize.
func (s *scheduler) finalize() error {
	for _, ns := range s.state.Nodes {
		if ns.Status == NodeWaiting {
			return nil
		}
	}

	var producers []string
	for name := range s.graph.terminalNodeNames() {
		ns, ok := s.state.Nodes[name]
		if !ok || ns.Status != NodeCompleted {
			continue
		}
		if ns.Output != nil {
			producers = append(producers, name)
		}
	}

	if len(producers) > 1 {
		slices.Sort(producers)
		return fmt.Errorf("%w: %s", ErrMultipleTerminalOutputs, strings.Join(producers, ", "))
	}
	return nil
}

// defaultContentRole picks the role for node Content that left it
// empty: a FunctionResponse part is app-authored and takes RoleUser;
// everything else is model-authored.
func defaultContentRole(c *genai.Content) string {
	for _, p := range c.Parts {
		if p != nil && p.FunctionResponse != nil {
			return genai.RoleUser
		}
	}
	return genai.RoleModel
}

// terminalAncestors returns the ancestor paths for a terminal node's output,
// or nil if nodeName is not terminal or the workflow is running at root level.
func (s *scheduler) terminalAncestors(nodeName string) []string {
	if !s.terminals[nodeName] || s.parentCtx.Path() == "" {
		return nil
	}
	return append([]string{s.parentCtx.Path()}, s.parentCtx.OutputForAncestors()...)
}

// handleEvent updates the per-node accumulator. The event has
// already been read from the queue and will be yielded to the
// caller by the consumer loop.
//
// Descendant events (NodeInfo.Path != it.nodeName) are dynamic-node
// children forwarded by the sub-scheduler. Their Output/Routes
// belong to the child, not the parent — skip the parent accumulator.
//
// RequestedInput is the exception: the child's pause unwinds the
// orchestrator (dynamic_scheduler.go runNode), and Workflow.Resume
// matches InterruptID against the parent's NodeState.Interrupts,
// so the parent must transition to NodeWaiting on a descendant pause.
func (s *scheduler) handleEvent(it eventItem) {
	nr := s.runsByName[it.nodeName]
	if nr == nil {
		// Defensive: completion already processed for this node;
		// shouldn't happen if producer goroutines preserve send order.
		return
	}
	if it.ev == nil {
		return
	}
	// Before the descendant short-circuit so dynamic children are
	// covered too.
	s.stampEvent(it.ev, nr.branch)
	// A dynamic child's pause pauses the node too, so it gets the
	// node's record as well. stampEvent has already cloned the metadata.
	if !s.graph.isRootWrapper && nr.fromDeferred {
		it.ev.CustomMetadata[workflowDeferredConsumedPrefix+s.workflowName] = true
		nr.fromDeferred = false
	}
	if !s.graph.isRootWrapper && raisesInterrupt(it.ev) {
		s.recordTrigger(it.ev.CustomMetadata, it.nodeName)
	}
	expectedPath := nr.nodePath
	if expectedPath == "" {
		expectedPath = it.nodeName
	}
	var path string
	if it.ev.NodeInfo != nil {
		path = it.ev.NodeInfo.Path
	}
	isDescendant := path != "" && path != expectedPath && path != it.nodeName
	// Track long-running interrupts before the descendant
	// short-circuit so a dynamic child's pause is promoted to the
	// parent node (a RequestInput pause rides on LongRunningToolIDs).
	nr.trackInterrupts(it.ev)
	if isDescendant {
		return
	}
	// Stamp the node name onto the event so history rehydration can
	// attribute it back to this node. Static nodes leave Path empty
	// (the node name is not otherwise on the event — Author is the
	// workflow agent, not the node). Matches adk-python, which sets
	// node_info.path on every event and attributes by it.
	if path == "" {
		if it.ev.NodeInfo == nil {
			it.ev.NodeInfo = &session.NodeInfo{}
		}
		it.ev.NodeInfo.Path = expectedPath
		path = expectedPath
	}
	if value, delegated := completedDelegatedOutput(it.ev); delegated {
		if value == nil {
			return
		}
		// The dynamic body completed with a delegated (possibly cached)
		// result. It is now safe to use it as this activation's output.
		validated, err := validateAndStampOutput(s.nodesByName[it.nodeName], value, it.ev)
		if err != nil {
			nr.recordErr(err)
			return
		}
		it.ev.CustomMetadata[workflowDelegatedOutputKey] = validated
		nr.setOutput(validated, it.nodeName)
		return
	}
	if it.ev.Routes != nil {
		nr.setRoutingEvent(it.ev, it.nodeName)
	}
	if out, ok := childEventOutput(it.ev); ok {
		n := s.nodesByName[it.nodeName]
		if n == nil {
			// handleEvent only runs for registered nodes; a miss means
			// the registry is out of sync. Fail rather than forward
			// unvalidated.
			nr.recordErr(fmt.Errorf("%w: output validation: node %q not found in graph", ErrNodeFailed, it.nodeName))
			return
		}
		validated, err := validateAndStampOutput(n, out, it.ev)
		if err != nil {
			nr.recordErr(err)
			return
		}
		nr.setOutput(validated, it.nodeName)
		outputFor := append([]string{path}, s.terminalAncestors(it.nodeName)...)
		if it.ev.NodeInfo == nil {
			it.ev.NodeInfo = &session.NodeInfo{}
		}
		it.ev.NodeInfo.OutputFor = outputFor
	}
}

// stampEvent fills in what every event this workflow yields carries:
// the workflow's base path, the activation's branch when the event left
// Event.Branch empty (nodes that set one keep it), and a default
// Content.Role for nodes that left it empty (FunctionNode/BaseNode set
// Parts but not Role), which clients like the web UI rely on.
func (s *scheduler) stampEvent(ev *session.Event, branch string) {
	if !s.graph.isRootWrapper {
		metadata := maps.Clone(ev.CustomMetadata)
		if metadata == nil {
			metadata = map[string]any{}
		}
		metadata[workflowBasePathPrefix+s.workflowName] = s.parentCtx.Path()
		ev.CustomMetadata = metadata
	}
	if ev.Branch == "" && branch != "" {
		ev.Branch = branch
	}
	if ev.Content != nil && ev.Content.Role == "" {
		ev.Content.Role = defaultContentRole(ev.Content)
	}
}

// handleCompletion finalizes a node's run: transitions its lifecycle
// status, removes the live task, and (if scheduleNewWork is true)
// schedules retries or successors. When the consumer is draining (caller
// stopped or a node failed), pass scheduleNewWork=false so the workflow
// does not keep dispatching new nodes after cancellation.
//
// The returned error is the node's own error (NodeFailed); nil on
// clean success or sibling cancellation.
//
// # Human-input waiting branch
//
// When an activation completes cleanly having raised at least one
// long-running interrupt (the nodeRun collects these from
// Event.LongRunningToolIDs), the node transitions to NodeWaiting
// instead of NodeCompleted, the interrupt IDs are recorded on
// NodeState.Interrupts, and successors are not scheduled. The
// scheduler's main loop terminates naturally when every live node
// has either completed or moved into NodeWaiting,
// at which point Workflow.Run's iterator exhausts and the caller
// observes the pause by inspecting RunState.
//
// The waiting branch is checked after the error/cancel branches,
// so a node that fails for any reason (returned error, panic,
// context cancel, multiple-output, multiple-routing-event,
// multiple-input-request) does not silently park in NodeWaiting:
// failures take precedence and surface as NodeFailed.
func (s *scheduler) handleCompletion(it completionItem, scheduleNewWork bool) error {
	ns := s.state.EnsureNode(it.nodeName)
	nr := s.runsByName[it.nodeName]
	// For retryable nodes still delete them from run variables. If the node is retried,
	// it will get a fresh accumulator in scheduleNode to avoid ErrMultipleOutputs
	// from partial results of this failed run.
	delete(s.runsByName, it.nodeName)
	delete(s.runCancels, it.nodeName)

	// A dead invocation context means the cancellation came from outside
	// the scheduler, so this completion is not the benign sibling
	// cancellation handled below — cancelAll never touches parentCtx.
	// Classified before the retry block: ShouldRetry's default predicate
	// does not exclude cancellation, and re-running a node under a dead
	// context only re-fails.
	//
	// run surfaces the cancellation cause on its own, so a node that has
	// nothing of its own to report returns nil here. One that failed for
	// its own reason keeps that error, which says more than "canceled".
	if s.parentCtx.Err() != nil {
		if it.err != nil && !s.echoesCancellation(it.err) {
			ns.Status = NodeFailed
			return it.err
		}
		// Matches adk-python, which marks every task it reaps during
		// shutdown CANCELLED regardless of who canceled it //nolint:misspell
		// (_workflow.py _cleanup_all_tasks, run from a finally).
		ns.Status = NodeCancelled
		return nil
	}
	if errors.Is(it.err, context.Canceled) {
		ns.Status = NodeCancelled
		return nil // sibling cancellation; not the original error
	}
	// WaitForOutput park: a pause, not a failure, and with no interrupt
	// ID. Mirrors adk-python's wait_for_output WAITING state.
	if errors.Is(it.err, ErrNodeWaitingForOutput) {
		ns.Status = NodeWaiting
		return nil
	}
	if it.err != nil {
		currentNode := s.nodesByName[it.nodeName]
		if scheduleNewWork && currentNode != nil {
			cfg := currentNode.Config()
			if cfg.RetryConfig != nil {
				ns.Attempt = ns.Attempt + 1

				if ShouldRetry(cfg.RetryConfig, it.err, ns.Attempt) {
					delay := CalculateDelay(cfg.RetryConfig, ns.Attempt)
					ns.Status = NodePending
					s.scheduleRetry(currentNode, ns.Input, ns.TriggeredBy, ns.Branch, delay)
					// Return nil to continue the scheduler loop. Successors will
					// be scheduled only when a retry attempt eventually succeeds
					// and reaches the bottom of this function.
					return nil // Don't fail the workflow
				}
			}
		}
		ns.Status = NodeFailed
		return it.err
	}
	if nr != nil && nr.err != nil {
		ns.Status = NodeFailed
		return nr.err
	}

	// Happy path: decide between NodeWaiting (an open interrupt) or
	// NodeCompleted. The waiting branch fires regardless of the
	// scheduleNewWork flag — an interrupt that survived the run
	// must be observable in RunState even when the consumer is
	// draining.
	//
	// Long-running-tool pause (incl. RequestInput, which rides on
	// LongRunningToolIDs): park WAITING with the open interrupt IDs
	// so resume can match a human's FunctionResponse back to this
	// node. Mirrors adk-python _handle_completion.
	if nr != nil && len(nr.interruptIDs) > 0 {
		ns.Status = NodeWaiting
		ns.Interrupts = ns.Interrupts[:0]
		for id := range nr.interruptIDs {
			ns.Interrupts = append(ns.Interrupts, id)
		}
		return nil
	}

	ns.Status = NodeCompleted
	ns.Attempt = 0
	ns.Interrupts = nil
	if nr != nil && nr.hasOutput {
		ns.Output = nr.output
	}
	// Release the accumulated re-entry response history; the node
	// has finished and a future activation (if any, e.g. via
	// loop-back routing) starts a fresh lifecycle.
	if nr != nil {
		nr.usedResponses = len(ns.ResumedInputs) > 0
	}
	ns.ResumedInputs = nil
	if nr != nil {
		end := *ns
		nr.end = &end
	}

	if !scheduleNewWork {
		return nil
	}

	// Schedule successors. Find them via the routing-aware helper,
	// which reads any routing event off this completion's accumulator.
	currentNode := s.nodesByName[it.nodeName]
	if currentNode == nil {
		return nil
	}
	var input any
	var routingEv *session.Event
	if nr != nil {
		input = nr.output
		routingEv = nr.routingEvent
	}
	// START's own output is empty by definition; for START we
	// propagate the workflow's seed input (carried as the START
	// node's NodeState.Input).
	if currentNode == Start {
		input = ns.Input
	}

	for _, succ := range findSuccessors(s.graph, s.state, currentNode, input, routingEv, ns.Branch) {
		s.scheduleNode(succ.node, succ.input, succ.triggeredBy, succ.branch)
	}
	return nil
}

// successor is the per-target dispatch tuple produced by
// findSuccessors. The triggeredBy field carries the upstream
// node's name for persistence on NodeState (used by Resume to
// reconstruct the activation chain across pause/resume turns).
// The branch field carries the composite branch string the
// successor should run under — empty for chains that inherit the
// parent's branch, populated when fan-out derives a sub-branch or
// when JoinNode resolves its common predecessor prefix.
type successor struct {
	node        Node
	input       any
	triggeredBy string
	branch      string
}

// findSuccessors evaluates the outgoing edges of currentNode against
// the optional routing event and returns the dispatch list:
//
//   - Edges with no Route always fire (and do not suppress Default).
//   - Edges with a concrete Route fire only if Route.Matches(event) is true.
//   - Duplicate To targets are deduplicated (same target node may not
//     be queued twice for one parent activation).
//   - The Default edge fires when no concrete Route matched. An
//     unconditional edge does not count as a "match" for this
//     purpose, so a graph with one unconditional edge and one
//     Default edge fans out to both targets.
//   - If every outgoing edge has a concrete Route and none matched,
//     and no Default is present, the workflow silently dead-ends at
//     this node. The absence of a matching route is treated as a
//     deliberate decision not to continue, not an error.
//
// JoinNode successors are gated by appendSuccessor; see its docs.
//
// Branch derivation:
//
//   - When this activation fans out to >1 successor, each non-Join
//     successor is given a sub-branch
//     "<parentBranch>.<successorName>@1" (run_id "1" because the
//     static scheduler does not auto-counter activations of the
//     same name within one fan-out; loop-back routing re-enters the
//     same node and the sub-branch stays stable).
//   - When this activation has a single successor, the successor
//     inherits parentBranch unchanged.
//   - JoinNode successors compute their own branch in
//     appendSuccessor as the common dot-prefix of the branches of
//     all completed predecessors — see aggregatePredecessorBranches.
func findSuccessors(g *graph, state *RunState, currentNode Node, input any, event *session.Event, parentBranch string) []successor {
	succs := g.successorsOf(currentNode)
	if len(succs) == 0 {
		return nil
	}
	from := currentNode.Name()
	concreteMatched := false // any concrete Route fired (controls Default)
	out := []successor{}
	added := map[Node]struct{}{}
	var defaultRouteNode Node
	for _, edge := range succs {
		if _, ok := added[edge.To]; ok {
			continue
		}
		if edge.Route == nil {
			out = appendSuccessor(out, g, state, edge.To, input, from, parentBranch)
			added[edge.To] = struct{}{}
			continue
		}
		if edge.Route == Default {
			defaultRouteNode = edge.To
			continue
		}
		if event != nil && edge.Route.Matches(event) {
			out = appendSuccessor(out, g, state, edge.To, input, from, parentBranch)
			added[edge.To] = struct{}{}
			concreteMatched = true
		}
	}
	if !concreteMatched && defaultRouteNode != nil {
		out = appendSuccessor(out, g, state, defaultRouteNode, input, from, parentBranch)
	}
	// Second pass: if we fanned out to more than one successor,
	// stamp a sub-branch onto each non-Join entry whose branch is
	// still the inherited parentBranch. JoinNode entries already
	// carry their common-prefix branch from appendSuccessor and
	// must not be re-derived.
	if len(out) > 1 {
		for i, s := range out {
			if _, isJoin := s.node.(*JoinNode); isJoin {
				continue
			}
			if s.branch != parentBranch {
				continue
			}
			out[i].branch = deriveSubBranch(parentBranch, s.node.Name()+"@1")
		}
	}
	return out
}

// appendSuccessor records a routing match in the dispatch list.
// Non-JoinNode targets are recorded with parentBranch as their
// initial branch; findSuccessors may upgrade to a sub-branch in a
// second pass if this activation fanned out.
//
// A *JoinNode target is recorded only when every declared
// predecessor has completed; its input is replaced with the
// aggregated predecessor outputs, and its branch is the common
// dot-prefix of all predecessor branches. A barrier-blocked
// JoinNode is silently skipped — a later predecessor completion
// re-evaluates the barrier.
func appendSuccessor(out []successor, g *graph, state *RunState, target Node, input any, triggeredBy, parentBranch string) []successor {
	if _, isJoin := target.(*JoinNode); !isJoin {
		return append(out, successor{
			node:        target,
			input:       input,
			triggeredBy: triggeredBy,
			branch:      parentBranch,
		})
	}
	aggregated, ok := aggregatePredecessorOutputs(g, state, target)
	if !ok {
		return out
	}
	joinBranch := commonBranchPrefix(aggregatePredecessorBranches(g, state, target))
	return append(out, successor{
		node:        target,
		input:       aggregated,
		triggeredBy: triggeredBy,
		branch:      joinBranch,
	})
}

// aggregatePredecessorOutputs returns a map of predecessor name to
// recorded Output for every predecessor of target. Returns
// (nil, false) if any predecessor is not yet NodeCompleted; a
// predecessor that completed without an output contributes a nil
// value (same as the absence the predecessor itself emitted).
func aggregatePredecessorOutputs(g *graph, state *RunState, target Node) (map[string]any, bool) {
	predEdges := g.predecessorsOf(target)
	aggregated := make(map[string]any, len(predEdges))
	for _, edge := range predEdges {
		name := edge.From.Name()
		ns := state.Nodes[name]
		if ns == nil || ns.Status != NodeCompleted {
			return nil, false
		}
		aggregated[name] = ns.Output
	}
	return aggregated, true
}

// aggregatePredecessorBranches returns the branch strings recorded
// for every predecessor of target. Order is the graph's
// predecessor-edge order, which is deterministic per construction.
// Callers feed the result into commonBranchPrefix to compute the
// join's own branch.
//
// Assumes appendSuccessor's caller has already verified all
// predecessors are NodeCompleted (via aggregatePredecessorOutputs
// returning ok); a missing entry contributes "" which conservatively
// short-circuits the common-prefix to root.
func aggregatePredecessorBranches(g *graph, state *RunState, target Node) []string {
	predEdges := g.predecessorsOf(target)
	branches := make([]string, 0, len(predEdges))
	for _, edge := range predEdges {
		name := edge.From.Name()
		var br string
		if ns := state.Nodes[name]; ns != nil {
			br = ns.Branch
		}
		branches = append(branches, br)
	}
	return branches
}
