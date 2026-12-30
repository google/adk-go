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
	"iter"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/jsonschema-go/jsonschema"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/session"
)

// TestScheduler_LinearChain verifies that a linear graph
// Start → A → B → C runs to completion in the expected order and
// that each node's lifecycle ends at NodeCompleted.
func TestScheduler_LinearChain(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	a := newRecordingNode("A")
	b := newRecordingNode("B")
	c := newRecordingNode("C")
	a.release()
	b.release()
	c.release()

	w := mustNew(t, Chain(Start, a, b, c))

	gotEvents := drain(t, w.Run(mockCtx))

	// Each recording node yields exactly one event with output =
	// "<input>:<name>". The chain accumulates: A sees "seed", B sees
	// "seed:A", C sees "seed:A:B".
	wantOutputs := []string{"seed:A", "seed:A:B", "seed:A:B:C"}
	gotOutputs := outputsOf(gotEvents)
	if diff := cmp.Diff(wantOutputs, gotOutputs); diff != "" {
		t.Errorf("outputs mismatch (-want +got):\n%s", diff)
	}
}

// TestScheduler_MessageAsOutput_FeedsSuccessor verifies that a node
// whose message IS its output (NodeInfo.MessageAsOutput, no explicit
// Event.Output) has its model text derived as the node output and fed
// to the successor as input.
func TestScheduler_MessageAsOutput_FeedsSuccessor(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	a := newMessageAsOutputNode("A", "hello")
	b := newRecordingNode("B")
	b.release()

	w := mustNew(t, Chain(Start, a, b))

	gotEvents := drain(t, w.Run(mockCtx))

	// B echoes "<input>:B"; the input must be A's derived output.
	got := outputsOf(gotEvents)
	if len(got) != 1 || got[0] != "hello:B" {
		t.Errorf("outputs = %v, want [\"hello:B\"] (A's message text fed to B)", got)
	}
}

// TestScheduler_FanOutConcurrency verifies that three nodes
// downstream of START are mid-Run simultaneously, not serialized by
// the legacy BFS. Each node blocks on its release channel until the
// test signals.
func TestScheduler_FanOutConcurrency(t *testing.T) {
	const fanOut = 3

	mockCtx := newSeededMockCtx(t)

	var concurrent atomic.Int32
	var peakConcurrent atomic.Int32

	// Make N nodes that each bump a "currently running" counter on
	// entry and decrement on exit. Track the peak. They block on a
	// shared barrier so they can all be observed mid-flight together.
	barrier := make(chan struct{})
	nodes := make([]Node, fanOut)
	for i := range fanOut {
		name := fmt.Sprintf("N%d", i)
		nodes[i] = newBlockingNode(name, func() {
			nowConcurrent := concurrent.Add(1)
			for {
				peak := peakConcurrent.Load()
				if nowConcurrent <= peak || peakConcurrent.CompareAndSwap(peak, nowConcurrent) {
					break
				}
			}
			<-barrier
			concurrent.Add(-1)
		})
	}

	// Fan out to a single JoinNode; the N blocking nodes still run
	// concurrently.
	join := NewJoinNode("join")
	edges := make([]Edge, 0, 2*fanOut)
	for _, n := range nodes {
		edges = append(edges, Edge{From: Start, To: n})
		edges = append(edges, Edge{From: n, To: join})
	}
	w := mustNew(t, edges)

	// Release the barrier once we observe peak == fanOut, or fail
	// after a generous timeout.
	done := make(chan struct{})
	go func() {
		defer close(done)
		drain(t, w.Run(mockCtx))
	}()

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if peakConcurrent.Load() == fanOut {
			break
		}
		time.Sleep(time.Millisecond)
	}

	close(barrier)
	<-done

	if got := peakConcurrent.Load(); got != fanOut {
		t.Errorf("peak concurrent nodes = %d, want %d (fan-out children should run in parallel)", got, fanOut)
	}
}

// TestScheduler_FailedSiblingsCancelled verifies that when one
// node returns an error, the consumer cancels every sibling, the
// final yielded error is the failing node's own error, and the
// lifecycle map ends up with the right mix of statuses.
func TestScheduler_FailedSiblingsCancelled(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	failErr := errors.New("B failed intentionally")

	// A and C block until their context is canceled. B errors
	// immediately. After B's failure, A and C should observe ctx.Done.
	a := newCancelObservingNode("A")
	b := newErroringNode("B", failErr)
	c := newCancelObservingNode("C")

	edges := []Edge{
		{From: Start, To: a},
		{From: Start, To: b},
		{From: Start, To: c},
	}
	w := mustNew(t, edges)

	gotErr := drainErr(t, w.Run(mockCtx))
	if !errors.Is(gotErr, failErr) {
		t.Errorf("Run error = %v, want it to wrap %v", gotErr, failErr)
	}
	if got := a.cancelObserved.Load(); !got {
		t.Errorf("node A: ctx.Done() not observed (sibling cancellation broken)")
	}
	if got := c.cancelObserved.Load(); !got {
		t.Errorf("node C: ctx.Done() not observed (sibling cancellation broken)")
	}
}

// TestScheduler_DrainingDoesNotRetryFailedSibling verifies that a sibling
// returning its own retryable error after cancellation does not schedule a
// retry while the workflow is draining.
func TestScheduler_DrainingDoesNotRetryFailedSibling(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	primaryErr := errors.New("primary node failed")
	siblingErr := errors.New("cancelled sibling failed during cleanup")
	primary := newErroringNode("primary", primaryErr)
	var siblingCalls atomic.Int32
	sibling := NewFunctionNode("sibling", func(ctx agent.Context, _ any) (any, error) {
		siblingCalls.Add(1)
		<-ctx.Done()
		return nil, siblingErr
	}, NodeConfig{
		RetryConfig: &RetryConfig{
			MaxAttempts:   3,
			InitialDelay:  time.Hour,
			BackoffFactor: 1.0,
			ShouldRetry:   func(error) bool { return true },
		},
	})
	w := mustNew(t, []Edge{
		{From: Start, To: primary},
		{From: Start, To: sibling},
	})

	gotErr := drainErr(t, w.Run(mockCtx))
	if !errors.Is(gotErr, primaryErr) {
		t.Errorf("Run error = %v, want it to wrap %v", gotErr, primaryErr)
	}
	if got := siblingCalls.Load(); got != 1 {
		t.Errorf("sibling calls = %d, want 1 (draining must suppress retries)", got)
	}
}

// TestScheduler_ExternalCancellationFailsRun verifies that cancellation of
// the workflow's invocation context is surfaced to the caller, rather than
// being mistaken for scheduler-initiated sibling cancellation.
func TestScheduler_ExternalCancellationFailsRun(t *testing.T) {
	mockCtx := newSeededMockCtx(t)
	ctx, cancel := context.WithCancel(mockCtx.Context)
	mockCtx = mockCtx.WithContext(ctx).(*MockInvocationContext)

	n := newCancelObservingNode("n")
	w := mustNew(t, []Edge{{From: Start, To: n}})

	errCh := make(chan error, 1)
	go func() {
		var firstErr error
		for _, err := range w.Run(mockCtx) {
			if err != nil && firstErr == nil {
				firstErr = err
			}
		}
		errCh <- firstErr
	}()

	select {
	case <-n.started:
	case <-time.After(time.Second):
		t.Fatal("timeout waiting for node to start")
	}
	cancel()

	select {
	case err := <-errCh:
		if err == nil {
			t.Fatal("Workflow.Run ended cleanly after external cancellation")
		}
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Run error = %v, want context.Canceled", err)
		}
	case <-time.After(time.Second):
		t.Fatal("timeout waiting for workflow to finish")
	}
}

// TestScheduler_ExternalCancellationDuringPendingRetry covers the ordering
// in which no completion is left to classify: the node's activation has
// already been handled and rescheduled as a retry, so the only thing
// keeping the loop alive is the retry timer. Canceling here makes
// cancelAll stop that timer and empty retryTimers, ending the loop without
// another trip through handleCompletion. The cancellation has to be
// recorded when it is observed, or the run reports success with the graph
// half-executed.
func TestScheduler_ExternalCancellationDuringPendingRetry(t *testing.T) {
	mockCtx := newSeededMockCtx(t)
	ctx, cancel := context.WithCancel(mockCtx.Context)
	mockCtx = mockCtx.WithContext(ctx).(*MockInvocationContext)

	// The delay only has to outlast the test: the retry must still be
	// pending when the context is canceled, and must never fire.
	n := newRetryTestNode("flaky", 100, NodeConfig{
		RetryConfig: &RetryConfig{
			MaxAttempts:   5,
			InitialDelay:  time.Hour,
			BackoffFactor: 1.0,
			ShouldRetry:   func(error) bool { return true },
		},
	})
	w := mustNew(t, []Edge{{From: Start, To: n}})

	errCh := make(chan error, 1)
	go func() {
		var firstErr error
		for _, err := range w.Run(mockCtx) {
			if err != nil && firstErr == nil {
				firstErr = err
			}
		}
		errCh <- firstErr
	}()

	// Wait for the first attempt to fail, then give the consumer a moment
	// to process that completion and arm the retry timer. If the sleep is
	// too short the cancel merely lands on a different ordering, one the
	// test above already covers -- it cannot make this test flaky.
	waitForCalls(t, n, 1)
	time.Sleep(50 * time.Millisecond)
	cancel()

	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Run error = %v, want context.Canceled", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timeout waiting for workflow to finish")
	}
	if got := n.calls.Load(); got != 1 {
		t.Errorf("node attempts = %d, want 1 (the retry must not run under a dead context)", got)
	}
}

// TestScheduler_ExternalCancellationPrefersNodeError verifies that a node
// that failed for its own reason keeps that error even though the
// invocation context is dead. Reporting a bare context.Canceled here would
// hide the reason the run stopped, which matters most when the caller
// canceled *because* something went wrong.
func TestScheduler_ExternalCancellationPrefersNodeError(t *testing.T) {
	mockCtx := newSeededMockCtx(t)
	ctx, cancel := context.WithCancel(mockCtx.Context)
	mockCtx = mockCtx.WithContext(ctx).(*MockInvocationContext)

	nodeErr := errors.New("node failed on its own terms")
	n := newReleasableErroringNode("n", nodeErr)
	w := mustNew(t, []Edge{{From: Start, To: n}})

	errCh := make(chan error, 1)
	go func() {
		var firstErr error
		for _, err := range w.Run(mockCtx) {
			if err != nil && firstErr == nil {
				firstErr = err
			}
		}
		errCh <- firstErr
	}()

	select {
	case <-n.started:
	case <-time.After(time.Second):
		t.Fatal("timeout waiting for node to start")
	}
	// Cancel first, then let the node fail: its completion is classified
	// with parentCtx already dead.
	cancel()
	close(n.release)

	select {
	case err := <-errCh:
		if !errors.Is(err, nodeErr) {
			t.Fatalf("Run error = %v, want it to wrap %v", err, nodeErr)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timeout waiting for workflow to finish")
	}
}

// TestScheduler_ExternalCancellationMarksNodeCancelled pins the lifecycle
// status of an externally canceled node. adk-python marks every task it
// reaps during shutdown CANCELLED whether the engine or the caller //nolint:misspell
// canceled it (_workflow.py _cleanup_all_tasks, run from a finally), and
// leaving the node at NodeRunning here would instead claim it still has a
// task in flight.
// Both flavors of a dying context are covered: on a deadline runNode
// reports context.DeadlineExceeded, which must still read as the context
// dying rather than as a failure the node decided on by itself.
func TestScheduler_ExternalCancellationMarksNodeCancelled(t *testing.T) {
	tests := []struct {
		name string
		kill func(context.Context) (context.Context, func())
	}{
		{
			name: "cancel",
			kill: func(parent context.Context) (context.Context, func()) {
				return context.WithCancel(parent)
			},
		},
		{
			name: "deadline",
			kill: func(parent context.Context) (context.Context, func()) {
				ctx, cancel := context.WithTimeout(parent, 100*time.Millisecond)
				return ctx, func() {
					// The deadline does the killing; waiting on Done makes
					// the ordering explicit, and cancel only frees the timer.
					<-ctx.Done()
					cancel()
				}
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mockCtx := newSeededMockCtx(t)
			ctx, kill := tt.kill(mockCtx.Context)
			mockCtx = mockCtx.WithContext(ctx).(*MockInvocationContext)

			n := newCancelObservingNode("n")
			w := mustNew(t, []Edge{{From: Start, To: n}})

			// Drive the scheduler directly, as Workflow.RunNode does, so
			// the RunState survives the run and can be inspected.
			c := agent.Promote(mockCtx)
			s := newScheduler(c, w.graph, w.maxConcurrency)
			s.state.EnsureNode(Start.Name()).Input = nil
			s.scheduleNode(Start, nil, "", c.Branch())

			done := make(chan struct{})
			go func() {
				defer close(done)
				s.run(func(*session.Event, error) bool { return true }, false)
				s.wg.Wait()
			}()

			select {
			case <-n.started:
			case <-time.After(time.Second):
				t.Fatal("timeout waiting for node to start")
			}
			kill()

			select {
			case <-done:
			case <-time.After(5 * time.Second):
				t.Fatal("timeout waiting for scheduler to finish")
			}

			ns := s.state.Nodes[n.Name()]
			if ns == nil {
				t.Fatalf("no NodeState recorded for %q", n.Name())
			}
			if ns.Status != NodeCancelled {
				t.Errorf("node status = %v, want NodeCancelled", ns.Status)
			}
		})
	}
}

// TestScheduler_ExternalDeadlineSurfacesCause covers the other way an
// invocation context dies. The run must report the cause rather than a
// blanket context.Canceled, so a caller can tell a request timeout apart
// from a deliberate cancellation.
func TestScheduler_ExternalDeadlineSurfacesCause(t *testing.T) {
	mockCtx := newSeededMockCtx(t)
	ctx, cancel := context.WithTimeout(mockCtx.Context, 50*time.Millisecond)
	defer cancel()
	mockCtx = mockCtx.WithContext(ctx).(*MockInvocationContext)

	n := newCancelObservingNode("n")
	w := mustNew(t, []Edge{{From: Start, To: n}})

	errCh := make(chan error, 1)
	go func() {
		var firstErr error
		for _, err := range w.Run(mockCtx) {
			if err != nil && firstErr == nil {
				firstErr = err
			}
		}
		errCh <- firstErr
	}()

	select {
	case err := <-errCh:
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("Run error = %v, want context.DeadlineExceeded", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timeout waiting for workflow to finish")
	}
}

// TestScheduler_CallerBreakStopsScheduling verifies that when the
// caller breaks out of the event range loop, the scheduler stops
// dispatching new successor nodes — not just stops yielding events.
// Without this guarantee, an early caller break would leave the rest
// of the workflow running silently in the background.
func TestScheduler_CallerBreakStopsScheduling(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	var bRan, cRan atomic.Bool

	a := NewFunctionNode("A", func(ctx agent.Context, input any) (string, error) {
		return "a-out", nil
	}, defaultNodeConfig)
	b := NewFunctionNode("B", func(ctx agent.Context, input any) (string, error) {
		bRan.Store(true)
		return "b-out", nil
	}, defaultNodeConfig)
	c := NewFunctionNode("C", func(ctx agent.Context, input any) (string, error) {
		cRan.Store(true)
		return "c-out", nil
	}, defaultNodeConfig)

	w := mustNew(t, []Edge{
		{From: Start, To: a},
		{From: a, To: b},
		{From: b, To: c},
	})

	// Caller breaks immediately after the first event.
	for _, err := range w.Run(mockCtx) {
		if err != nil {
			t.Fatalf("run failed: %v", err)
		}
		break
	}

	if bRan.Load() {
		t.Error("node B ran after caller break; draining should stop further scheduling")
	}
	if cRan.Load() {
		t.Error("node C ran after caller break; draining should stop further scheduling")
	}
}

// TestScheduler_NodeTimeout verifies that a node with
// Config().Timeout set is killed after the timeout and the resulting
// completion is treated as a failure (deadline exceeded). Sibling
// nodes without a timeout are not affected.
func TestScheduler_NodeTimeout(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	slow := newCancelObservingNode("slow")
	slow.config = NodeConfig{Timeout: 50 * time.Millisecond}

	w := mustNew(t, []Edge{{From: Start, To: slow}})

	gotErr := drainErr(t, w.Run(mockCtx))
	if !errors.Is(gotErr, context.DeadlineExceeded) {
		t.Errorf("Run error = %v, want context.DeadlineExceeded", gotErr)
	}
	if !slow.cancelObserved.Load() {
		t.Error("slow node: ctx.Done() not observed (timeout cancellation broken)")
	}
}

// TestScheduler_MultipleOutputsFailNode verifies that a node which
// yields more than one event carrying Output fails
// the workflow with ErrMultipleOutputs (matching adk-python's
// "single output per node" contract). The first output value is
// preserved; subsequent ones trip the accumulator error.
func TestScheduler_MultipleOutputsFailNode(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	bad := newMultiOutputNode("bad", []string{"first", "second"})
	w := mustNew(t, []Edge{{From: Start, To: bad}})

	gotErr := drainErr(t, w.Run(mockCtx))
	if !errors.Is(gotErr, ErrMultipleOutputs) {
		t.Errorf("Run error = %v, want it to wrap ErrMultipleOutputs", gotErr)
	}
}

// TestScheduler_ProgressEventsThenSingleOutputSucceed verifies
// that events with no Output (progress / status
// events) do not consume the single-output budget. A node may
// yield many such events followed by exactly one output event
// without violating the contract.
func TestScheduler_ProgressEventsThenSingleOutputSucceed(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	n := newProgressThenOutputNode("n", 3 /*progress events*/, "final")
	w := mustNew(t, []Edge{{From: Start, To: n}})

	events := drain(t, w.Run(mockCtx))

	// Expect 3 progress events + 1 output event = 4 events total,
	// and the last one carries the output value.
	if got, want := len(events), 4; got != want {
		t.Fatalf("event count = %d, want %d", got, want)
	}
	last := events[len(events)-1]
	if got, want := fmt.Sprint(last.Output), "final"; got != want {
		t.Errorf("last event Output = %q, want %q", got, want)
	}
}

// --- test fixtures: helper nodes and drain helpers below this line ---

// drain consumes all events from an iter.Seq2 and returns the
// successful events. The first error fails the test.
func drain(t *testing.T, seq iter.Seq2[*session.Event, error]) []*session.Event {
	t.Helper()
	var out []*session.Event
	for ev, err := range seq {
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		out = append(out, ev)
	}
	return out
}

// drainErr consumes all events and returns the first error. Fails
// the test if no error was produced.
func drainErr(t *testing.T, seq iter.Seq2[*session.Event, error]) error {
	t.Helper()
	var firstErr error
	for _, err := range seq {
		if err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if firstErr == nil {
		t.Fatal("expected an error from Run, got none")
	}
	return firstErr
}

// outputsOf extracts the Output string from each event,
// sorted to make assertions order-independent across concurrent runs.
func outputsOf(events []*session.Event) []string {
	out := make([]string, 0, len(events))
	for _, ev := range events {
		if ev == nil || ev.Output == nil {
			continue
		}
		out = append(out, fmt.Sprint(ev.Output))
	}
	slices.Sort(out)
	return out
}

// recordingNode emits one event with output = "<input>:<name>".
// Used in chains to verify per-step input propagation.
type recordingNode struct {
	BaseNode
	released chan struct{}
}

func newRecordingNode(name string) *recordingNode {
	return &recordingNode{
		BaseNode: NewBaseNode(name, "", NodeConfig{}),
		released: make(chan struct{}),
	}
}

func (n *recordingNode) release() { close(n.released) }

func (n *recordingNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		<-n.released
		ev := session.NewEvent(ctx, ctx.InvocationID())
		out := fmt.Sprintf("%v:%s", input, n.Name())
		ev.Output = out
		yield(ev, nil)
	}
}

// blockingNode runs the supplied work function (which typically
// touches an external counter and waits on a barrier). Yields one
// empty event after the work returns so the scheduler can record
// completion.
type blockingNode struct {
	BaseNode
	work func()
}

func newBlockingNode(name string, work func()) *blockingNode {
	return &blockingNode{
		BaseNode: NewBaseNode(name, "", NodeConfig{}),
		work:     work,
	}
}

func (n *blockingNode) Run(ctx agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		n.work()
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = n.Name()
		yield(ev, nil)
	}
}

// erroringNode returns the supplied error immediately.
type erroringNode struct {
	BaseNode
	err error
}

func newErroringNode(name string, err error) *erroringNode {
	return &erroringNode{
		BaseNode: NewBaseNode(name, "", NodeConfig{}),
		err:      err,
	}
}

func (n *erroringNode) Run(_ agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		yield(nil, n.err)
	}
}

// releasableErroringNode signals when it has started and then blocks
// until release is closed before failing. It lets a test order the
// node's failure after some other event, such as the cancellation of
// the invocation context.
type releasableErroringNode struct {
	BaseNode
	started chan struct{}
	release chan struct{}
	err     error
}

func newReleasableErroringNode(name string, err error) *releasableErroringNode {
	return &releasableErroringNode{
		BaseNode: NewBaseNode(name, "", NodeConfig{}),
		started:  make(chan struct{}),
		release:  make(chan struct{}),
		err:      err,
	}
}

func (n *releasableErroringNode) Run(_ agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		close(n.started)
		<-n.release
		yield(nil, n.err)
	}
}

// waitForCalls blocks until the node has been activated at least want
// times, so a test can order an action after a given attempt without
// reaching into scheduler state.
func waitForCalls(t *testing.T, n *retryTestNode, want int32) {
	t.Helper()
	deadline := time.Now().Add(time.Second)
	for n.calls.Load() < want {
		if time.Now().After(deadline) {
			t.Fatalf("timeout waiting for %d node attempts, got %d", want, n.calls.Load())
		}
		time.Sleep(time.Millisecond)
	}
}

// cancelObservingNode blocks until its context is canceled, then
// records that fact via cancelObserved. Used to verify sibling
// cancellation and timeout behavior.
type cancelObservingNode struct {
	BaseNode
	started        chan struct{}
	cancelObserved atomic.Bool
}

func newCancelObservingNode(name string) *cancelObservingNode {
	return &cancelObservingNode{
		BaseNode: NewBaseNode(name, "", NodeConfig{}),
		started:  make(chan struct{}),
	}
}

func (n *cancelObservingNode) Run(ctx agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		close(n.started)
		<-ctx.Done()
		n.cancelObserved.Store(true)
	}
}

// multiOutputNode yields one event per supplied output value, each
// carrying Output. Used to exercise the
// single-output-per-node constraint.
type multiOutputNode struct {
	BaseNode
	outputs []string
}

func newMultiOutputNode(name string, outputs []string) *multiOutputNode {
	return &multiOutputNode{
		BaseNode: NewBaseNode(name, "", NodeConfig{}),
		outputs:  outputs,
	}
}

func (n *multiOutputNode) Run(ctx agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for _, out := range n.outputs {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Output = out
			if !yield(ev, nil) {
				return
			}
		}
	}
}

// progressThenOutputNode yields N events with no output (progress
// events) followed by exactly one output event. Used to verify
// that progress events do not consume the single-output budget.
type progressThenOutputNode struct {
	BaseNode
	progressCount int
	finalOutput   string
}

func newProgressThenOutputNode(name string, progressCount int, finalOutput string) *progressThenOutputNode {
	return &progressThenOutputNode{
		BaseNode:      NewBaseNode(name, "", NodeConfig{}),
		progressCount: progressCount,
		finalOutput:   finalOutput,
	}
}

func (n *progressThenOutputNode) Run(ctx agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for range n.progressCount {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			if !yield(ev, nil) {
				return
			}
		}
		final := session.NewEvent(ctx, ctx.InvocationID())
		final.Output = n.finalOutput
		yield(final, nil)
	}
}

// TestScheduler_RetryNode verifies that a node with RetryConfig
// is retried on failure and eventually succeeds if the failure is transient.
func TestScheduler_RetryNode(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	cfg := NodeConfig{
		RetryConfig: &RetryConfig{
			MaxAttempts:   3,
			InitialDelay:  1 * time.Millisecond,
			BackoffFactor: 1.0,
			Jitter:        0.0,
			ShouldRetry:   func(err error) bool { return true },
		},
	}

	n := newRetryTestNode("retryNode", 2, cfg)
	w := mustNew(t, []Edge{{From: Start, To: n}})

	events := drain(t, w.Run(mockCtx))

	if got := n.calls.Load(); got != 3 {
		t.Errorf("node calls = %d, want 3", got)
	}

	if len(events) != 3 {
		t.Fatalf("expected 2 failure records and 1 result, got %d events", len(events))
	}

	for _, ev := range events[:2] {
		if ev.CustomMetadata[workflowNodeOutcomeKey] != workflowNodeFailureOutcome || ev.ErrorCode != "" || ev.Output != nil || ev.ErrorMessage != "" {
			t.Fatal("retry failure record has an unexpected outcome, output or error text")
		}
	}
	out := fmt.Sprint(events[2].Output)
	if out != "seed:retryNode" {
		t.Errorf("output = %q, want %q", out, "seed:retryNode")
	}
}

// TestScheduler_RetryNodeExhausted verifies that a node with RetryConfig
// eventually fails the workflow after MaxAttempts are exhausted.
func TestScheduler_RetryNodeExhausted(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	cfg := NodeConfig{
		RetryConfig: &RetryConfig{
			MaxAttempts:   3,
			InitialDelay:  1 * time.Millisecond,
			BackoffFactor: 1.0,
			Jitter:        0.0,
			ShouldRetry:   func(err error) bool { return true },
		},
	}

	n := newRetryTestNode("retryNode", 10, cfg)
	w := mustNew(t, []Edge{{From: Start, To: n}})

	gotErr := drainErr(t, w.Run(mockCtx))

	if got := n.calls.Load(); got != 3 {
		t.Errorf("node calls = %d, want 3", got)
	}

	if gotErr == nil {
		t.Fatal("expected error, got nil")
	}
}

// retryTestNode fails failCount times and then succeeds.
type retryTestNode struct {
	BaseNode
	failCount int
	calls     atomic.Int32
}

func newRetryTestNode(name string, failCount int, cfg NodeConfig) *retryTestNode {
	return &retryTestNode{
		BaseNode:  NewBaseNode(name, "", cfg),
		failCount: failCount,
	}
}

func (n *retryTestNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		calls := n.calls.Add(1)
		if int(calls) <= n.failCount {
			yield(nil, fmt.Errorf("fail attempt %d", calls))
			return
		}
		ev := session.NewEvent(ctx, ctx.InvocationID())
		out := fmt.Sprintf("%v:%s", input, n.Name())
		ev.Output = out
		yield(ev, nil)
	}
}

// TestScheduler_RetryInChain verifies that a node in a chain can retry
// and successfully propagate data to downstream nodes.
func TestScheduler_RetryInChain(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	a := newRecordingNode("A")
	a.release()

	cfg := NodeConfig{
		RetryConfig: &RetryConfig{
			MaxAttempts:   3,
			InitialDelay:  1 * time.Millisecond,
			BackoffFactor: 1.0,
			Jitter:        0.0,
			ShouldRetry:   func(err error) bool { return true },
		},
	}
	b := newRetryTestNode("B", 2, cfg) // Fails twice

	c := newRecordingNode("C")
	c.release()

	w := mustNew(t, Chain(Start, a, b, c))

	gotEvents := drain(t, w.Run(mockCtx))

	wantOutputs := []string{"seed:A", "seed:A:B", "seed:A:B:C"}
	gotOutputs := outputsOf(gotEvents)
	if diff := cmp.Diff(wantOutputs, gotOutputs); diff != "" {
		t.Errorf("outputs mismatch (-want +got):\n%s", diff)
	}

	if got := b.calls.Load(); got != 3 {
		t.Errorf("node B calls = %d, want 3", got)
	}
}

// TestScheduler_RetryCancelled verifies that a node waiting for retry
// does not run if the workflow is canceled.
func TestScheduler_RetryCancelled(t *testing.T) {
	mockCtx := newSeededMockCtx(t)
	ctx, cancel := context.WithCancel(mockCtx.Context)
	mockCtx = mockCtx.WithContext(ctx).(*MockInvocationContext)

	cfg := NodeConfig{
		RetryConfig: &RetryConfig{
			MaxAttempts:   3,
			InitialDelay:  100 * time.Millisecond,
			BackoffFactor: 1.0,
			Jitter:        0.0,
			ShouldRetry:   func(err error) bool { return true },
		},
	}

	n := newRetryTestNode("retryNode", 2, cfg)
	w := mustNew(t, []Edge{{From: Start, To: n}})

	errCh := make(chan error, 1)
	go func() {
		var firstErr error
		for _, err := range w.Run(mockCtx) {
			if err != nil && firstErr == nil {
				firstErr = err
			}
		}
		errCh <- firstErr
	}()

	deadline := time.Now().Add(1 * time.Second)
	for time.Now().Before(deadline) {
		if n.calls.Load() == 1 {
			break
		}
		time.Sleep(1 * time.Millisecond)
	}

	if n.calls.Load() != 1 {
		t.Fatalf("node calls = %d, want 1 before cancellation", n.calls.Load())
	}

	cancel()

	select {
	case err := <-errCh:
		if err != nil && !errors.Is(err, context.Canceled) {
			t.Errorf("unexpected error: %v", err)
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatal("timeout waiting for workflow to finish")
	}

	if got := n.calls.Load(); got != 1 {
		t.Errorf("node calls = %d, want 1 (retry should not have triggered)", got)
	}
}

func TestScheduler_InputValidationSuccess(t *testing.T) {
	intSchema, err := (&jsonschema.Schema{Type: "integer"}).Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve schema: %v", err)
	}

	mockCtx := newMockCtx(t)
	mockCtx.userContent = &genai.Content{Parts: []*genai.Part{{Text: "123"}}}
	node := &validationTestNode{
		BaseNode: NewBaseNodeWithSchemas("val_node", "", NodeConfig{}, intSchema, nil),
	}
	w := mustNew(t, []Edge{{From: Start, To: node}})
	events := drain(t, w.Run(mockCtx))

	if len(events) != 1 {
		t.Fatalf("expected 1 event, got %d", len(events))
	}
	// JSON numbers unmarshal as float64 when unmarshaled into any
	if got, ok := node.runInput.(float64); !ok || got != 123.0 {
		t.Errorf("expected node to receive validated float64(123.0), got %T(%v)", node.runInput, node.runInput)
	}
}

func TestScheduler_InputValidationFailure(t *testing.T) {
	intSchema, err := (&jsonschema.Schema{Type: "integer"}).Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve schema: %v", err)
	}

	mockCtx := newMockCtx(t)
	mockCtx.userContent = &genai.Content{Parts: []*genai.Part{{Text: "not-an-integer"}}}
	node := &validationTestNode{
		BaseNode: NewBaseNodeWithSchemas("val_node", "", NodeConfig{
			RetryConfig: &RetryConfig{
				MaxAttempts:   3,
				InitialDelay:  1 * time.Millisecond,
				BackoffFactor: 1.0,
				Jitter:        0.0,
			},
		}, intSchema, nil),
	}
	w := mustNew(t, []Edge{{From: Start, To: node}})

	var runErr error
	for _, err := range w.Run(mockCtx) {
		if err != nil {
			runErr = err
			break
		}
	}

	if runErr == nil {
		t.Fatal("expected validation error, got none")
	}
	if !errors.Is(runErr, ErrInputValidation) {
		t.Errorf("expected run error to wrap ErrInputValidation, got: %v", runErr)
	}

	if got := node.calls.Load(); got != 0 {
		t.Errorf("node calls = %d, want 0", got)
	}

	if got := node.validates.Load(); got != 1 {
		t.Errorf("node validates = %d, want 1 (meaning no retries)", got)
	}
}

type validationTestNode struct {
	BaseNode
	runInput  any
	calls     atomic.Int32
	validates atomic.Int32
}

func (n *validationTestNode) ValidateInput(input any) (any, error) {
	n.validates.Add(1)
	return n.BaseNode.ValidateInput(input)
}

func (n *validationTestNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		n.calls.Add(1)
		n.runInput = input
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = "ok"
		yield(ev, nil)
	}
}

// roleTestNode emits an event whose Content has Parts but no Role,
// like FunctionNode / BaseNode-derived nodes that build Content directly.
type roleTestNode struct {
	BaseNode
}

func (n *roleTestNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = "hi"
		// Content with Parts but deliberately no Role.
		ev.Content = &genai.Content{Parts: []*genai.Part{{Text: "hi"}}}
		yield(ev, nil)
	}
}

// TestScheduler_ValidateOutput_ValidPasses verifies that a node whose
// yielded output conforms to its output_schema is forwarded unchanged.
func TestScheduler_ValidateOutput_ValidPasses(t *testing.T) {
	mockCtx := newSeededMockCtx(t)
	schema := resolveTestSchema[testSchemaInput](t)
	n := newSchemaValidatedNode("n", schema, map[string]any{"value": "hello"})

	w := mustNew(t, []Edge{{From: Start, To: n}})

	events := drain(t, w.Run(mockCtx))
	if got, want := len(events), 1; got != want {
		t.Fatalf("event count = %d, want %d", got, want)
	}
	gotMap, ok := events[0].Output.(map[string]any)
	if !ok {
		t.Fatalf("Output type = %T, want map[string]any", events[0].Output)
	}
	if gotMap["value"] != "hello" {
		t.Errorf("Output[value] = %v, want %q", gotMap["value"], "hello")
	}
}

// TestScheduler_ValidateOutput_InvalidEndsActivation verifies that
// output failing the schema fails the node with an ErrNodeFailed
// (same wrapping as the dynamic scheduler).
func TestScheduler_ValidateOutput_InvalidEndsActivation(t *testing.T) {
	mockCtx := newSeededMockCtx(t)
	schema := resolveTestSchema[testSchemaInput](t)
	n := newSchemaValidatedNode("n", schema, map[string]any{"value": 123})

	w := mustNew(t, []Edge{{From: Start, To: n}})

	gotErr := drainErr(t, w.Run(mockCtx))
	if gotErr == nil {
		t.Fatal("expected validation error, got nil")
	}
	if !errors.Is(gotErr, ErrNodeFailed) {
		t.Errorf("err = %v, want errors.Is(err, ErrNodeFailed)", gotErr)
	}
	if wantSubstr := `output validation failed for node "n"`; !strings.Contains(gotErr.Error(), wantSubstr) {
		t.Errorf("error = %q, want substring %q", gotErr.Error(), wantSubstr)
	}
}

// TestScheduler_ValidateOutput_NoOutputSkipsValidation verifies that
// events without Output (progress events) are forwarded without
// invoking ValidateOutput, even under a schema that would reject nil.
func TestScheduler_ValidateOutput_NoOutputSkipsValidation(t *testing.T) {
	mockCtx := newSeededMockCtx(t)
	schema := resolveTestSchema[testSchemaInput](t)
	n := &progressThenSchemaOutputNode{
		BaseNode: NewBaseNodeWithSchemas("n", "", NodeConfig{}, nil, schema),
		progress: 3,
		output:   map[string]any{"value": "hello"},
	}

	w := mustNew(t, []Edge{{From: Start, To: n}})

	events := drain(t, w.Run(mockCtx))
	if got, want := len(events), 4; got != want {
		t.Fatalf("event count = %d, want %d", got, want)
	}
	for i := range 3 {
		if events[i].Output != nil {
			t.Errorf("event %d Output = %v, want nil (progress)", i, events[i].Output)
		}
	}
	if events[3].Output == nil {
		t.Errorf("last event Output = nil, want validated map")
	}
}

// schemaValidatedNode yields one event whose Output is the supplied
// value; its BaseNode carries an output schema so the scheduler runs
// ValidateOutput on the yielded value.
type schemaValidatedNode struct {
	BaseNode
	output any
}

func newSchemaValidatedNode(name string, schema *jsonschema.Resolved, output any) *schemaValidatedNode {
	return &schemaValidatedNode{
		BaseNode: NewBaseNodeWithSchemas(name, "", NodeConfig{}, nil, schema),
		output:   output,
	}
}

func (n *schemaValidatedNode) Run(ctx agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = n.output
		yield(ev, nil)
	}
}

// TestScheduler_StampsContentRole verifies the scheduler fills
// Content.Role with "model" for node events that left it empty,
// while leaving an explicitly-set role untouched.
func TestScheduler_StampsContentRole(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	node := &roleTestNode{BaseNode: NewBaseNode("emitter", "", defaultNodeConfig)}
	w := mustNew(t, []Edge{{From: Start, To: node}})

	var sawContent bool
	for _, ev := range drain(t, w.Run(mockCtx)) {
		if ev == nil || ev.Content == nil {
			continue
		}
		sawContent = true
		if ev.Content.Role != genai.RoleModel {
			t.Errorf("Content.Role = %q, want %q", ev.Content.Role, genai.RoleModel)
		}
	}
	if !sawContent {
		t.Fatal("no event with Content observed")
	}
}

// preRoledNode sets an explicit non-model role to confirm the
// scheduler does not overwrite a role the node already chose.
type preRoledNode struct {
	BaseNode
}

func (n *preRoledNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Content = &genai.Content{Role: "user", Parts: []*genai.Part{{Text: "x"}}}
		yield(ev, nil)
	}
}

func TestScheduler_PreservesExplicitContentRole(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	node := &preRoledNode{BaseNode: NewBaseNode("preroled", "", defaultNodeConfig)}
	w := mustNew(t, []Edge{{From: Start, To: node}})

	for _, ev := range drain(t, w.Run(mockCtx)) {
		if ev != nil && ev.Content != nil && ev.Content.Role != "user" {
			t.Errorf("Content.Role = %q, want it preserved as %q", ev.Content.Role, "user")
		}
	}
}

// funcResponseNode emits an event whose Content carries a
// FunctionResponse part but no Role, like a node forwarding a tool
// result built directly.
type funcResponseNode struct {
	BaseNode
}

func (n *funcResponseNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Content = &genai.Content{Parts: []*genai.Part{{
			FunctionResponse: &genai.FunctionResponse{Name: "f", Response: map[string]any{"ok": true}},
		}}}
		yield(ev, nil)
	}
}

// TestScheduler_StampsFunctionResponseRoleUser verifies that Content
// carrying a FunctionResponse part defaults to "user" (app/tool
// authored), not "model".
func TestScheduler_StampsFunctionResponseRoleUser(t *testing.T) {
	mockCtx := newSeededMockCtx(t)

	node := &funcResponseNode{BaseNode: NewBaseNode("fr", "", defaultNodeConfig)}
	w := mustNew(t, []Edge{{From: Start, To: node}})

	var sawContent bool
	for _, ev := range drain(t, w.Run(mockCtx)) {
		if ev == nil || ev.Content == nil {
			continue
		}
		sawContent = true
		if ev.Content.Role != genai.RoleUser {
			t.Errorf("Content.Role = %q, want %q", ev.Content.Role, genai.RoleUser)
		}
	}
	if !sawContent {
		t.Fatal("no event with Content observed")
	}
}

// progressThenSchemaOutputNode yields `progress` output-less events
// followed by one carrying `output`, to verify the scheduler skips
// ValidateOutput on output-less events.
type progressThenSchemaOutputNode struct {
	BaseNode
	progress int
	output   any
}

func (n *progressThenSchemaOutputNode) Run(ctx agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for range n.progress {
			if !yield(session.NewEvent(ctx, ctx.InvocationID()), nil) {
				return
			}
		}
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = n.output
		yield(ev, nil)
	}
}

// outputFnNode returns a FunctionNode that emits the given string as
// its Event.Output. Used by the finalize tests as an
// output-producing terminal.
func outputFnNode(name, out string) *FunctionNode {
	return NewFunctionNode(name,
		func(ctx agent.Context, _ any) (string, error) {
			return out, nil
		}, defaultNodeConfig)
}

// noOutputNode records nothing and emits an event without Output. Used
// by the finalize tests as a terminal that does not produce output.
type noOutputNode struct {
	BaseNode
}

func (n *noOutputNode) Run(ctx agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		yield(session.NewEvent(ctx, ctx.InvocationID()), nil)
	}
}

// TestScheduler_Finalize_SingleTerminalOutput verifies the runtime
// single-terminal-output invariant enforced by scheduler.finalize:
//
//   - exactly one terminal node producing output -> success;
//   - several terminal nodes but at most one producing output (fan-out
//     where only one leaf yields output) -> success;
//   - more than one terminal node producing output -> error naming the
//     offending terminals.
//
// Mirrors adk-python's Workflow._finalize, which counts terminal nodes
// that actually produced output rather than rejecting the topology.
func TestScheduler_Finalize_SingleTerminalOutput(t *testing.T) {
	t.Run("single terminal output succeeds", func(t *testing.T) {
		mockCtx := newMockCtx(t)
		a := outputFnNode("a", "A")
		w := mustNew(t, []Edge{{From: Start, To: a}})
		drain(t, w.Run(mockCtx))
	})

	t.Run("multiple terminals but only one produces output succeeds", func(t *testing.T) {
		mockCtx := newMockCtx(t)
		// a, b, c all terminal; only a yields output.
		a := outputFnNode("a", "A")
		b := &noOutputNode{BaseNode: NewBaseNode("b", "", defaultNodeConfig)}
		c := &noOutputNode{BaseNode: NewBaseNode("c", "", defaultNodeConfig)}
		w := mustNew(t, []Edge{
			{From: Start, To: a},
			{From: Start, To: b},
			{From: Start, To: c},
		})
		drain(t, w.Run(mockCtx))
	})

	t.Run("zero terminals producing output succeeds", func(t *testing.T) {
		mockCtx := newMockCtx(t)
		a := &noOutputNode{BaseNode: NewBaseNode("a", "", defaultNodeConfig)}
		b := &noOutputNode{BaseNode: NewBaseNode("b", "", defaultNodeConfig)}
		w := mustNew(t, []Edge{
			{From: Start, To: a},
			{From: Start, To: b},
		})
		drain(t, w.Run(mockCtx))
	})

	t.Run("multiple terminals producing output errors", func(t *testing.T) {
		mockCtx := newMockCtx(t)
		a := outputFnNode("a", "A")
		b := outputFnNode("b", "B")
		c := outputFnNode("c", "C")
		w := mustNew(t, []Edge{
			{From: Start, To: a},
			{From: Start, To: b},
			{From: Start, To: c},
		})
		err := drainErr(t, w.Run(mockCtx))
		if !errors.Is(err, ErrMultipleTerminalOutputs) {
			t.Fatalf("got error %v, want ErrMultipleTerminalOutputs", err)
		}
		// The error names all offending terminals.
		for _, name := range []string{"a", "b", "c"} {
			if !strings.Contains(err.Error(), name) {
				t.Errorf("error %q does not name terminal %q", err.Error(), name)
			}
		}
	})

	t.Run("conditional routing to one of two output terminals succeeds", func(t *testing.T) {
		// router conditionally activates a OR b; both are
		// output-producing terminals, but only the routed branch runs,
		// so exactly one terminal produces output. Mirrors adk-python's
		// test_run_async_with_edge_routes.
		mockCtx := newMockCtx(t)
		router := &CustomRouteNode{
			BaseNode: NewBaseNode("router", "", defaultNodeConfig),
			route:    []string{"branchA"},
		}
		a := outputFnNode("a", "A")
		b := outputFnNode("b", "B")
		w := mustNew(t, []Edge{
			{From: Start, To: router},
			{From: router, To: a, Route: StringRoute("branchA")},
			{From: router, To: b, Route: StringRoute("branchB")},
		})
		drain(t, w.Run(mockCtx))
	})

	// A terminal that carries Output but is not NodeCompleted (e.g. a
	// re-entering node that kept its rehydrated Output while parked in
	// NodePending) must not count as a producer. Without the status
	// check, a + b would both count and trip ErrMultipleTerminalOutputs.
	t.Run("non-completed terminal with leftover output is not counted", func(t *testing.T) {
		a := outputFnNode("a", "A")
		b := outputFnNode("b", "B")
		s := &scheduler{
			state: NewRunState(),
			graph: newGraph([]Edge{{From: Start, To: a}, {From: Start, To: b}}),
		}
		s.state.Nodes["a"] = &NodeState{Status: NodeCompleted, Output: "A"}
		s.state.Nodes["b"] = &NodeState{Status: NodePending, Output: "B"}

		if err := s.finalize(); err != nil {
			t.Fatalf("finalize: unexpected error %v", err)
		}
	})
}

// A node's own panic must not put the panic value into the completion error
// the run reports (#2153). The node's invoke_node span — or, for a node that
// emits its own span, whose invoke_node stand-in is a no-op that would
// discard the record, a short dedicated node_panic span — is marked failed
// with that generic error under every configuration. The panic value and the
// stack are recorded there only when content capture on spans is enabled,
// because the value may be user data. The dedicated span must be exported
// even when the context carries no span at all (a direct Run with a plain
// context, or a root the legacy telemetry schema opens no invoke_workflow
// span for), and the record must not flip the status of any other span: a
// retry can still complete the run after a panicked attempt.
func TestScheduler_RunNodePanicDetailOnSpanOnly(t *testing.T) {
	tests := []struct {
		name          string
		config        NodeConfig
		withEnclosing bool
		wantSpan      string
	}{
		{"plain node records on its invoke_node span", defaultNodeConfig, true, "invoke_node boom"},
		{"EmitsOwnSpan node records on a dedicated node_panic span", NodeConfig{EmitsOwnSpan: true}, true, "node_panic"},
		{"EmitsOwnSpan node with no span on the context still records", NodeConfig{EmitsOwnSpan: true}, false, "node_panic"},
	}
	for _, capture := range []string{"", "EVENT_ONLY", "SPAN_ONLY"} {
		for _, tc := range tests {
			t.Run(fmt.Sprintf("capture=%q/%s", capture, tc.name), func(t *testing.T) {
				setSpanContentCapture(t, capture)
				spanExp := tracetest.NewInMemoryExporter()
				tp := sdktrace.NewTracerProvider(sdktrace.WithSyncer(spanExp))
				telemetry.OverrideTracerForTesting(t, tp)

				node := NewFunctionNode("boom", func(agent.Context, map[string]any) (map[string]any, error) {
					panic("secret-user-data-123")
				}, tc.config)

				// With the default schema a workflow root puts an
				// invoke_workflow span on the context; recreate it to pin that
				// the record must not mark it failed. The legacy schema and a
				// direct Run leave the context span-less — the third case.
				ctx := agent.NewContext(newMockCtx(t))
				var enclosing trace.Span
				if tc.withEnclosing {
					var spanCtx context.Context
					spanCtx, enclosing = tp.Tracer("test").Start(ctx, "invoke_workflow")
					ctx = ctx.WithAgentContext(spanCtx)
				}

				out := make(chan queueItem, 1)
				var wg sync.WaitGroup
				wg.Add(1)
				runNode(out, &wg, "boom", node, ctx, map[string]any{})
				wg.Wait()
				if enclosing != nil {
					enclosing.End()
				}

				completion, ok := (<-out).(completionItem)
				if !ok {
					t.Fatal("expected a completionItem")
				}
				if completion.err == nil {
					t.Fatal("expected the panicking node to fail its completion")
				}
				const wantErr = `node "boom" panicked`
				if completion.err.Error() != wantErr {
					t.Errorf("completion error = %.200q, want %q", completion.err.Error(), wantErr)
				}

				found := false
				for _, s := range spanExp.GetSpans() {
					if s.Name != tc.wantSpan {
						if s.Status.Code == codes.Error {
							t.Errorf("span %q has status Error; the panic record owns only %q", s.Name, tc.wantSpan)
						}
						continue
					}
					found = true
					if s.Status.Code != codes.Error || s.Status.Description != wantErr {
						t.Errorf("span %q status = %v %.200q, want Error %q", s.Name, s.Status.Code, s.Status.Description, wantErr)
					}
				}
				if !found {
					t.Fatalf("no exported span named %q", tc.wantSpan)
				}
				checkPanicDetailOnSpans(t, spanExp.GetSpans(), "secret-user-data-123", capture == "SPAN_ONLY")
			})
		}
	}
}

// setSpanContentCapture sets OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT
// to mode for the test, and restores the telemetry package's view of it after.
func setSpanContentCapture(t *testing.T, mode string) {
	t.Helper()
	// Runs after t.Setenv restores the environment.
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", mode)
	telemetry.ApplyEnv()
}

// checkPanicDetailOnSpans checks that a panic's value (secret) and goroutine
// stack are on the exported spans exactly when want is true: in span events,
// and never in a span status, whose description is exported under every
// configuration.
func checkPanicDetailOnSpans(t *testing.T, spans tracetest.SpanStubs, secret string, want bool) {
	t.Helper()
	valueOnSpan, stackOnSpan := false, false
	for _, s := range spans {
		if strings.Contains(s.Status.Description, secret) || strings.Contains(s.Status.Description, "goroutine") {
			t.Errorf("span %q status description carries the panic detail: %.200q", s.Name, s.Status.Description)
		}
		for _, ev := range s.Events {
			for _, at := range ev.Attributes {
				v := at.Value.Emit()
				if strings.Contains(v, secret) {
					valueOnSpan = true
				}
				if strings.Contains(v, "goroutine") {
					stackOnSpan = true
				}
			}
		}
	}
	if valueOnSpan != want || stackOnSpan != want {
		t.Errorf("panic value on an exported span = %v, stack = %v; want both %v", valueOnSpan, stackOnSpan, want)
	}
}

// TestScheduler_RetryPreservesResumedInputs verifies that retrying a resumed
// re-entry node keeps the user responses delivered by Workflow.Resume across
// retry attempts, while fresh activations retrying alongside stale node-level
// ResumedInputs do not inherit responses from an earlier activation.
func TestScheduler_RetryPreservesResumedInputs(t *testing.T) {
	t.Run("single interrupt retry completes without re-interrupting", func(t *testing.T) {
		var resumeAttempts atomic.Int32
		var downstreamInput atomic.Value

		ask := NewEmittingFunctionNode("ask", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
			reply, err := ResumeOrRequestInput(ctx, emit, session.RequestInput{
				InterruptID: "approval",
				Message:     "Please approve",
			})
			if err != nil {
				return nil, err
			}
			if resumeAttempts.Add(1) == 1 {
				return nil, errors.New("transient failure after approval")
			}
			return fmt.Sprintf("done:%v", reply), nil
		}, NodeConfig{
			RerunOnResume: new(true),
			RetryConfig: &RetryConfig{
				MaxAttempts:   3,
				InitialDelay:  1 * time.Millisecond,
				BackoffFactor: 1.0,
				Jitter:        0.0,
				ShouldRetry:   func(error) bool { return true },
			},
		})
		downstream := NewFunctionNode("downstream", func(_ agent.Context, input any) (any, error) {
			if input != nil {
				downstreamInput.Store(input)
			}
			return input, nil
		}, NodeConfig{})

		w := mustNew(t, []Edge{
			{From: Start, To: ask},
			{From: ask, To: downstream},
		})

		// First run pauses for human approval.
		initialEvents := drain(t, w.Run(newSeededMockCtx(t)))
		if _, reqCount := findRequestedInputEvent(initialEvents); reqCount != 1 {
			t.Fatalf("initial run RequestedInput count = %d, want 1", reqCount)
		}
		if downstreamInput.Load() != nil {
			t.Fatal("downstream ran before approval")
		}

		// Resume with the approval; attempt 1 fails transiently and attempt 2
		// must still see the approval and complete cleanly.
		state := NewRunState()
		state.Nodes["ask"] = &NodeState{
			Status:     NodeWaiting,
			Interrupts: []string{"approval"},
		}
		resumedEvents := drain(t, w.Resume(agent.Promote(newMockCtx(t)), state, map[string]any{
			"approval": "approved",
		}))

		if _, reqCount := findRequestedInputEvent(resumedEvents); reqCount != 0 {
			t.Fatalf("resumed run re-emitted %d RequestedInput event(s); retry dropped resumed input", reqCount)
		}
		if got := resumeAttempts.Load(); got != 2 {
			t.Errorf("resume attempts = %d, want 2", got)
		}
		if got := downstreamInput.Load(); got != "done:approved" {
			t.Errorf("downstream input matched expected value = false (type %T)", got)
		}
		if got := state.Nodes["ask"].Status; got != NodeCompleted {
			t.Errorf("ask status = %v, want NodeCompleted", got)
		}
		if got := len(state.Nodes["ask"].ResumedInputs); got != 0 {
			t.Errorf("ask ResumedInputs len after completion = %d, want 0", got)
		}
	})

	t.Run("accumulated resumed inputs survive multiple retries", func(t *testing.T) {
		var attempts atomic.Int32

		node := NewFunctionNode("multi", func(ctx agent.Context, _ any) (string, error) {
			step1, ok1 := ctx.ResumedInput("step1")
			step2, ok2 := ctx.ResumedInput("step2")
			if !ok1 || !ok2 {
				return "", fmt.Errorf("missing resumed inputs on attempt %d: step1_present=%t step2_present=%t",
					attempts.Load()+1, ok1, ok2)
			}
			if attempts.Add(1) < 3 {
				return "", errors.New("transient failure")
			}
			return fmt.Sprintf("%v+%v", step1, step2), nil
		}, NodeConfig{
			RerunOnResume: new(true),
			RetryConfig: &RetryConfig{
				MaxAttempts:   3,
				InitialDelay:  1 * time.Millisecond,
				BackoffFactor: 1.0,
				Jitter:        0.0,
				ShouldRetry:   func(error) bool { return true },
			},
		})

		w := mustNew(t, []Edge{{From: Start, To: node}})
		state := NewRunState()
		state.Nodes["multi"] = &NodeState{
			Status:        NodeWaiting,
			Interrupts:    []string{"step2"},
			ResumedInputs: map[string]any{"step1": "first"},
		}

		resumedEvents := drain(t, w.Resume(agent.Promote(newMockCtx(t)), state, map[string]any{
			"step2": "second",
		}))

		if got := attempts.Load(); got != 3 {
			t.Errorf("attempts = %d, want 3", got)
		}
		var gotOutput any
		for _, ev := range resumedEvents {
			if ev != nil && ev.Output != nil {
				gotOutput = ev.Output
			}
		}
		if gotOutput != "first+second" {
			t.Errorf("output matched expected value = false (type %T)", gotOutput)
		}
	})

	t.Run("resumed retry queued behind max concurrency preserves resumed inputs", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			var attempts atomic.Int32
			blockerStarted := make(chan struct{})
			releaseBlocker := make(chan struct{})
			var releaseOnce sync.Once
			release := func() { releaseOnce.Do(func() { close(releaseBlocker) }) }
			defer release()

			ask := NewEmittingFunctionNode("ask", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
				reply, err := ResumeOrRequestInput(ctx, emit, session.RequestInput{
					InterruptID: "approval",
					Message:     "Please approve",
				})
				if err != nil {
					return nil, err
				}
				if attempts.Add(1) == 1 {
					return nil, errors.New("transient failure")
				}
				return fmt.Sprintf("done:%v", reply), nil
			}, NodeConfig{
				RerunOnResume: new(true),
				RetryConfig: &RetryConfig{
					MaxAttempts:   3,
					InitialDelay:  10 * time.Millisecond,
					BackoffFactor: 1.0,
					Jitter:        0.0,
					ShouldRetry:   func(error) bool { return true },
				},
			})
			blocker := NewFunctionNode("blocker", func(_ agent.Context, _ any) (string, error) {
				close(blockerStarted)
				<-releaseBlocker
				return "blocker-done", nil
			}, NodeConfig{})

			join := NewJoinNode("join")
			w, err := New("", []Edge{
				{From: Start, To: ask},
				{From: Start, To: blocker},
				{From: ask, To: join},
				{From: blocker, To: join},
			}, WithMaxConcurrency(1))
			if err != nil {
				t.Fatalf("New: %v", err)
			}

			// Resume schedules ask first (taking the 1 concurrency slot) and queues
			// failed sibling blocker behind it. When ask fails attempt 1, blocker
			// takes the slot while ask's retry timer fires, forcing the retry through
			// pendingQueue and tryDispatchPending.
			state := NewRunState()
			state.Nodes["ask"] = &NodeState{
				Status:     NodeWaiting,
				Interrupts: []string{"approval"},
			}
			state.Nodes["blocker"] = &NodeState{
				Status: NodeFailed,
			}

			var (
				events []*session.Event
				runErr error
			)
			done := make(chan struct{})
			go func() {
				defer close(done)
				for ev, err := range w.Resume(agent.Promote(newMockCtx(t)), state, map[string]any{
					"approval": "approved",
				}) {
					if err != nil {
						runErr = err
						return
					}
					events = append(events, ev)
				}
			}()

			<-blockerStarted
			time.Sleep(20 * time.Millisecond)
			synctest.Wait()
			if got := attempts.Load(); got != 1 {
				release()
				<-done
				t.Fatalf("ask attempts while blocker holds concurrency slot = %d, want 1", got)
			}

			release()
			<-done

			if runErr != nil {
				t.Fatalf("Resume error = %v", runErr)
			}
			if _, reqCount := findRequestedInputEvent(events); reqCount != 0 {
				t.Fatalf("resumed run re-emitted %d RequestedInput event(s); queued retry dropped resumed input", reqCount)
			}
			if got := attempts.Load(); got != 2 {
				t.Errorf("ask attempts = %d, want 2", got)
			}
			if got := state.Nodes["ask"].Status; got != NodeCompleted {
				t.Errorf("ask status = %v, want NodeCompleted", got)
			}
			if got := state.Nodes["ask"].Output; got != "done:approved" {
				t.Errorf("ask output matched expected value = false (type %T)", got)
			}
		})
	})

	t.Run("fresh activation retry ignores stale node-level ResumedInputs", func(t *testing.T) {
		var attempts atomic.Int32
		var sawStale atomic.Bool

		a := NewFunctionNode("a", func(_ agent.Context, _ any) (string, error) {
			return "from-a", nil
		}, NodeConfig{})
		b := NewEmittingFunctionNode("b", func(_ agent.Context, _ any, emit func(*session.Event) error) (any, error) {
			if err := emit(&session.Event{Routes: []string{"go"}}); err != nil {
				return nil, err
			}
			return "from-b", nil
		}, NodeConfig{RerunOnResume: new(true)})
		ask := NewEmittingFunctionNode("ask", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
			if _, ok := ctx.ResumedInput("step1"); ok {
				sawStale.Store(true)
			}
			if attempts.Add(1) == 1 {
				return nil, errors.New("transient failure on fresh activation")
			}
			return ResumeOrRequestInput(ctx, emit, session.RequestInput{
				InterruptID: "step1",
				Message:     "Approve item B",
			})
		}, NodeConfig{
			RerunOnResume: new(true),
			RetryConfig: &RetryConfig{
				MaxAttempts:   3,
				InitialDelay:  1 * time.Millisecond,
				BackoffFactor: 1.0,
				Jitter:        0.0,
				ShouldRetry:   func(error) bool { return true },
			},
		})

		w := mustNew(t, []Edge{
			{From: Start, To: a},
			{From: Start, To: b},
			{From: a, To: ask, Route: StringRoute("go")},
			{From: b, To: ask, Route: StringRoute("go")},
		})

		// ask is parked in NodeWaiting on step2 with step1 retained on its
		// NodeState from an earlier routed activation. Resuming b routes into
		// ask as a fresh activation (resumeInputs == nil); retrying that fresh
		// activation must not read ask's stale node-level ResumedInputs.
		state := NewRunState()
		state.Nodes["a"] = &NodeState{Status: NodeCompleted, Output: "from-a"}
		state.Nodes["b"] = &NodeState{Status: NodeWaiting, Interrupts: []string{"go_b"}}
		state.Nodes["ask"] = &NodeState{
			Status:        NodeWaiting,
			Interrupts:    []string{"step2"},
			ResumedInputs: map[string]any{"step1": "approved-a"},
		}

		events := drain(t, w.Resume(agent.Promote(newMockCtx(t)), state, map[string]any{
			"go_b": "proceed",
		}))

		if sawStale.Load() {
			t.Fatal("fresh activation retry observed stale node-level ResumedInputs")
		}
		reqEv, reqCount := findRequestedInputEvent(events)
		if reqCount != 1 {
			t.Fatalf("RequestedInput count = %d, want 1", reqCount)
		}
		if got := reqEv.RequestedInput.InterruptID; got != "step1" {
			t.Fatalf("RequestedInput InterruptID = %q, want %q", got, "step1")
		}
		if got := attempts.Load(); got != 2 {
			t.Errorf("attempts = %d, want 2", got)
		}
		if got := state.Nodes["ask"].Status; got != NodeWaiting {
			t.Errorf("ask status = %v, want NodeWaiting", got)
		}
	})
}
