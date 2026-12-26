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
	"iter"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

// The tests in this file port adk-python's detached dynamic node tests
// (tests/unittests/workflow/test_workflow_dynamic_nodes.py:1095-1230 at
// v2.12.0). A parent dynamic node starts a child with RunNode on a
// goroutine it does not wait for, then returns; the child finishes
// after a delay, so it is still running when the graph finishes.
//
// adk-python's parent awaits asyncio.sleep(0) so that the detached
// run starts before the parent returns: only a started run is tracked.
// Here the parent waits until the child is running.

// detachedParent returns a dynamic node that starts child on a
// goroutine it does not wait for, with input, and returns "parent
// done" once the child is running, which child reports by closing
// started. The child's RunNode result goes to result, when non-nil.
func detachedParent(child Node, started <-chan struct{}, input any, result chan<- error) Node {
	return NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
		go func() {
			_, err := RunNode[any](ctx, child, input)
			if result != nil {
				result <- err
			}
		}()
		<-started
		return "parent done", nil
	}, NodeConfig{})
}

// delayedNode returns a node that closes the returned channel when it
// starts, waits delay, then emits ev(ctx) or fails with err.
func delayedNode(name string, delay time.Duration, ev func(agent.Context) *session.Event, err error) (Node, <-chan struct{}) {
	started := make(chan struct{})
	return newCustomNode(name, func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
		close(started)
		time.Sleep(delay)
		if err != nil {
			yield(nil, err)
			return
		}
		yield(ev(ctx), nil)
	}), started
}

func outputEvent(out any) func(agent.Context) *session.Event {
	return func(ctx agent.Context) *session.Event {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = out
		return ev
	}
}

// runDetached runs a workflow START -> parent and returns its outputs
// and first error.
func runDetached(t *testing.T, parent Node) ([]string, error) {
	t.Helper()
	w := mustNew(t, []Edge{{From: Start, To: parent}})
	var events []*session.Event
	var runErr error
	for ev, err := range w.Run(newSeededMockCtx(t)) {
		if err != nil {
			if runErr == nil {
				runErr = err
			}
			continue
		}
		events = append(events, ev)
	}
	return outputsOf(events), runErr
}

func TestDetachedDynamicNode_FailureSurfaces(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		boom := errors.New("detached boom")
		child, started := delayedNode("failing_child", 50*time.Millisecond, nil, boom)

		_, err := runDetached(t, detachedParent(child, started, "fail", nil))

		if !errors.Is(err, boom) {
			t.Errorf("workflow error = %v, want %v", err, boom)
		}
	})
}

// delegatingAgent is an agent that runs nodes itself, as LLM agents do.
type delegatingAgent struct {
	agent.Agent
	run func(agent.Context) error
}

func (a delegatingAgent) RunNode(ctx agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		if err := a.run(ctx); err != nil {
			yield(nil, err)
		}
	}
}

// A child that an agent leaves running ends like one of a dynamic node.
func TestDetachedAgentNode(t *testing.T) {
	boom := errors.New("detached boom")
	for _, tc := range []struct {
		name string
		// agentErr is what the agent returns while the child is running.
		agentErr, wantChild, wantWorkflow error
	}{
		{name: "agent succeeds", wantChild: boom, wantWorkflow: boom},
		{name: "agent pauses", agentErr: ErrNodeInterrupted, wantChild: boom, wantWorkflow: boom},
		{name: "agent fails", agentErr: errors.New("agent failed"), wantChild: context.Canceled},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				result := make(chan error, 1)
				child := newCustomNode("child", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
					select {
					case <-ctx.Done():
						yield(nil, ctx.Err())
					case <-time.After(time.Second):
						yield(nil, boom)
					}
				})
				base, err := agent.New(agent.Config{Name: "delegator"})
				if err != nil {
					t.Fatal(err)
				}
				node, err := NewAgentNode(delegatingAgent{Agent: base, run: func(ctx agent.Context) error {
					go func() {
						_, err := RunNode[any](ctx, child, nil)
						result <- err
					}()
					synctest.Wait() // the child is running
					return tc.agentErr
				}}, NodeConfig{})
				if err != nil {
					t.Fatal(err)
				}
				// The parent handles the agent's own error.
				parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
					_, err := RunNode[any](ctx, node, nil)
					if !errors.Is(err, tc.agentErr) {
						t.Errorf("RunNode() error = %v, want %v", err, tc.agentErr)
					}
					return "parent done", nil
				}, NodeConfig{})

				_, err = runDetached(t, parent)

				if !errors.Is(err, tc.wantWorkflow) {
					t.Errorf("workflow error = %v, want %v", err, tc.wantWorkflow)
				}
				if err := <-result; !errors.Is(err, tc.wantChild) {
					t.Errorf("child error = %v, want %v", err, tc.wantChild)
				}
			})
		})
	}
}

func TestDetachedDynamicNode_InterruptSurfaces(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		child, started := delayedNode("interrupting_child", 50*time.Millisecond, func(ctx agent.Context) *session.Event {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Content = &genai.Content{Parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{Name: "approve", ID: "fc-det"}},
			}}
			ev.LongRunningToolIDs = []string{"fc-det"}
			return ev
		}, nil)

		_, err := runDetached(t, detachedParent(child, started, nil, nil))

		if !errors.Is(err, errDetachedInterrupted) {
			t.Errorf("workflow error = %v, want errDetachedInterrupted", err)
		}
	})
}

func TestDetachedDynamicNode_SuccessKeepsWorkflowSucceeding(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		result := make(chan error, 1)
		child, started := delayedNode("clean_child", 50*time.Millisecond, outputEvent("child done"), nil)

		outputs, err := runDetached(t, detachedParent(child, started, nil, result))
		if err != nil {
			t.Fatalf("workflow error: %v", err)
		}

		// adk-python yields the detached child's events as well, on the
		// invocation's event queue.
		if diff := cmp.Diff([]string{"child done", "parent done"}, outputs); diff != "" {
			t.Errorf("workflow outputs mismatch (-want +got):\n%s", diff)
		}
		if err := <-result; err != nil {
			t.Errorf("detached RunNode error: %v", err)
		}
	})
}

// A child that finishes before its parent body returns was never
// detached: its failure goes to the body, which here ignores it, and
// the workflow succeeds. adk-python's version of this test pins a wider
// limitation, that no detached run finished before the graph ends is
// inspected; Go reports a detached child's failure whenever it happens.
func TestDetachedDynamicNode_AwaitedChildFailureIsHandledByBody(t *testing.T) {
	boom := errors.New("early boom")
	child, _ := delayedNode("early_failing_child", 0, nil, boom)
	parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
		done := make(chan error, 1)
		go func() {
			_, err := RunNode[any](ctx, child, "fail")
			done <- err
		}()
		// Let the child finish while the graph is still running.
		if err := <-done; !errors.Is(err, boom) {
			return "", err
		}
		return "parent done", nil
	}, NodeConfig{})

	outputs, err := runDetached(t, parent)
	if err != nil {
		t.Fatalf("workflow error: %v", err)
	}
	if diff := cmp.Diff([]string{"parent done"}, outputs); diff != "" {
		t.Errorf("workflow outputs mismatch (-want +got):\n%s", diff)
	}
}

// A detached child that waits for output and finishes without one is
// not a failure: adk-python checks only a detached child's error and
// interrupt IDs (Workflow._surface_detached_dynamic_outcome).
func TestDetachedDynamicNode_WaitForOutputWithoutOutputIsNotAnError(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		started := make(chan struct{})
		child := &customNodeFunc{
			BaseNode: NewBaseNode("waiting_child", "", NodeConfig{WaitForOutput: new(true)}),
			run: func(agent.Context, any, func(*session.Event, error) bool) {
				close(started)
				time.Sleep(50 * time.Millisecond)
			},
		}

		outputs, err := runDetached(t, detachedParent(child, started, nil, nil))
		if err != nil {
			t.Fatalf("workflow error: %v", err)
		}
		if diff := cmp.Diff([]string{"parent done"}, outputs); diff != "" {
			t.Errorf("workflow outputs mismatch (-want +got):\n%s", diff)
		}
	})
}

// A RunNode started after its parent body returned, while the workflow
// still runs, is detached from the start: the workflow waits for it and
// fails with its error. Here a second node keeps the workflow running
// until the late child has started.
func TestDetachedDynamicNode_StartedAfterBodyReturnsIsTracked(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		boom := errors.New("late boom")
		child, childStarted := delayedNode("late_child", 50*time.Millisecond, nil, boom)
		release := make(chan struct{})
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() {
				<-release
				_, _ = RunNode[any](ctx, child, nil)
			}()
			return "parent done", nil
		}, NodeConfig{})
		// next releases the late RunNode once the parent has completed,
		// and returns only after the child has started.
		next := newFnNode("next", func(agent.Context) (any, error) {
			close(release)
			<-childStarted
			return "next done", nil
		})
		w := mustNew(t, []Edge{{From: Start, To: parent}, {From: parent, To: next}})

		var runErr error
		for _, err := range w.Run(newSeededMockCtx(t)) {
			if err != nil && runErr == nil {
				runErr = err
			}
		}
		if !errors.Is(runErr, boom) {
			t.Errorf("workflow error = %v, want %v", runErr, boom)
		}
	})
}

// A child that fails while its parent is yielding its own output is
// detached by then: the parent body has returned. Its failure must
// still fail the workflow, not be lost between the body returning and
// the node's iterator ending.
func TestDetachedDynamicNode_ChildFailingDuringParentYieldSurfaces(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		boom := errors.New("boom during yield")
		failNow := make(chan struct{})
		child := newCustomNode("child", func(_ agent.Context, _ any, yield func(*session.Event, error) bool) {
			<-failNow
			yield(nil, boom)
		})
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() { _, _ = RunNode[any](ctx, child, nil) }()
			synctest.Wait() // the child is running, blocked on failNow
			return "parent done", nil
		}, NodeConfig{})
		w := mustNew(t, []Edge{{From: Start, To: parent}})

		var runErr error
		for ev, err := range w.Run(newSeededMockCtx(t)) {
			if err != nil && runErr == nil {
				runErr = err
			}
			if ev != nil && ev.Output == "parent done" {
				// The parent's yield waits for this loop body: let the
				// child fail and finish before the parent's iterator ends.
				close(failNow)
				synctest.Wait()
			}
		}
		if !errors.Is(runErr, boom) {
			t.Errorf("workflow error = %v, want %v", runErr, boom)
		}
	})
}

// Once the workflow fails, it cancels its detached children, and an
// event emitted through a completed node after that is refused rather
// than yielded. The detached child holds the workflow open after the
// cancellation until the parent's own emit has been called late.
func TestDetachedDynamicNode_EmitAfterWorkflowFailedIsRefused(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		boom := errors.New("sibling boom")
		var parentEmit func(*session.Event) error
		var lateErr error
		child := newCustomNode("child", func(ctx agent.Context, _ any, _ func(*session.Event, error) bool) {
			<-ctx.Done() // the workflow failed and canceled its nodes
			lateErr = parentEmit(outputEvent("too late")(ctx))
		})
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, emit func(*session.Event) error) (string, error) {
			parentEmit = emit
			go func() { _, _ = RunNode[any](ctx, child, nil) }()
			synctest.Wait() // the child is running
			return "parent done", nil
		}, NodeConfig{})
		failing := newFnNode("failing", func(agent.Context) (any, error) { return nil, boom })
		w := mustNew(t, []Edge{{From: Start, To: parent}, {From: parent, To: failing}})

		var outputs []any
		var runErr error
		for ev, err := range w.Run(newSeededMockCtx(t)) {
			if err != nil && runErr == nil {
				runErr = err
			}
			if ev != nil && ev.Output != nil {
				outputs = append(outputs, ev.Output)
			}
		}

		if !errors.Is(runErr, boom) {
			t.Errorf("workflow error = %v, want %v", runErr, boom)
		}
		if !errors.Is(lateErr, context.Canceled) {
			t.Errorf("late emit error = %v, want context.Canceled", lateErr)
		}
		if diff := cmp.Diff([]any{"parent done"}, outputs); diff != "" {
			t.Errorf("workflow outputs mismatch (-want +got):\n%s", diff)
		}
	})
}

// When one detached child fails, the workflow cancels the others
// rather than waiting for them to finish on their own.
func TestDetachedDynamicNode_FailureCancelsOtherDetachedChildren(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		boom := errors.New("detached boom")
		failing, failingStarted := delayedNode("failing_child", 50*time.Millisecond, nil, boom)
		blockedErr := make(chan error, 1)
		blocked := newCustomNode("blocked_child", func(ctx agent.Context, _ any, _ func(*session.Event, error) bool) {
			<-ctx.Done()
			blockedErr <- ctx.Err()
		})
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() { _, _ = RunNode[any](ctx, blocked, nil) }()
			go func() { _, _ = RunNode[any](ctx, failing, nil) }()
			<-failingStarted
			return "parent done", nil
		}, NodeConfig{})

		_, err := runDetached(t, parent)

		if !errors.Is(err, boom) {
			t.Errorf("workflow error = %v, want %v", err, boom)
		}
		if err := <-blockedErr; !errors.Is(err, context.Canceled) {
			t.Errorf("blocked child's context error = %v, want context.Canceled", err)
		}
	})
}

// An invocation deadline that expires while a detached child runs is
// reported as the deadline, as for any other node, not wrapped in the
// child's echo of it.
func TestDetachedDynamicNode_InvocationDeadlineIsReportedAsIs(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		baseCtx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		child := newCustomNode("child", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
			<-ctx.Done()
			yield(nil, ctx.Err())
		})
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() { _, _ = RunNode[any](ctx, child, nil) }()
			synctest.Wait() // the child is running
			return "parent done", nil
		}, NodeConfig{})
		w := mustNew(t, []Edge{{From: Start, To: parent}})
		ictx := newSeededMockCtx(t)
		ictx.Context = baseCtx

		var runErr error
		for _, err := range w.Run(ictx) {
			if err != nil && runErr == nil {
				runErr = err
			}
		}
		if runErr != context.DeadlineExceeded { //nolint:errorlint // the deadline itself, not an error wrapping it
			t.Errorf("workflow error = %v, want context.DeadlineExceeded itself", runErr)
		}
	})
}

// Two overlapping calls sharing one WithRunID each lead a run of the
// same child path when the first fails: the second does not share a
// failure, and runs the child again. Each detached run must still
// report its own outcome, or the workflow waits forever.
func TestDetachedDynamicNode_SharedRunIDRunsEachReportOutcome(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		boom := errors.New("first attempt")
		var attempts int
		child := newCustomNode("child", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
			attempts++
			time.Sleep(50 * time.Millisecond)
			if attempts == 1 {
				yield(nil, boom)
				return
			}
			yield(outputEvent("second")(ctx), nil)
		})
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			for range 2 {
				go func() {
					if _, err := RunNode[any](ctx, child, nil, WithRunID("x")); err != nil {
						_, _ = RunNode[any](ctx, child, nil, WithRunID("x"))
					}
				}()
			}
			synctest.Wait() // the first run leads; the other caller waits on it
			return "parent done", nil
		}, NodeConfig{})

		_, err := runDetached(t, parent)

		if !errors.Is(err, boom) {
			t.Errorf("workflow error = %v, want %v", err, boom)
		}
	})
}

// After the consumer breaks, a detached child's event must not be
// yielded to it again: calling yield after the consumer's range loop
// ended panics. A sibling failing first makes the workflow drain while
// the child's event is still on its way; the consumer has broken by
// then. The event is taken but not yielded.
func TestDetachedDynamicNode_DrainingStopsYielding(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		send := make(chan struct{})
		child := newCustomNode("child", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
			<-send
			yield(outputEvent("while draining")(ctx), nil)
		})
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() { _, _ = RunNode[any](ctx, child, nil) }()
			synctest.Wait() // the child is running
			return "parent done", nil
		}, NodeConfig{})
		w := mustNew(t, []Edge{{From: Start, To: parent}})

		for ev, err := range w.Run(newSeededMockCtx(t)) {
			if err != nil {
				t.Fatalf("workflow error: %v", err)
			}
			if ev.Output == "parent done" {
				close(send)
				synctest.Wait() // the child's event waits on the queue
				break
			}
		}
	})
}

// A panicking emitting function node closes its emit too: an event its
// goroutine emits afterwards must not run the finished iterator's loop
// body, where it would be credited to the node's retry and fail it with
// ErrMultipleOutputs.
func TestEmittingFunctionNode_PanicClosesEmit(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var attempts int
		lateErr := make(chan error, 1)
		node := NewEmittingFunctionNode("flaky", func(ctx agent.Context, _ any, emit func(*session.Event) error) (string, error) {
			attempts++
			if attempts == 1 {
				go func() {
					time.Sleep(time.Second) // the retry is running
					lateErr <- emit(outputEvent("late")(ctx))
				}()
				panic("first attempt")
			}
			time.Sleep(2 * time.Second)
			return "retried", nil
		}, NodeConfig{RetryConfig: &RetryConfig{MaxAttempts: 2, InitialDelay: time.Millisecond, MaxDelay: time.Millisecond, BackoffFactor: 1}})

		outputs, err := runDetached(t, node)
		if err != nil {
			t.Fatalf("workflow error: %v", err)
		}
		if diff := cmp.Diff([]string{"retried"}, outputs); diff != "" {
			t.Errorf("workflow outputs mismatch (-want +got):\n%s", diff)
		}
		if err := <-lateErr; !errors.Is(err, errEmitAfterReturn) {
			t.Errorf("late emit error = %v, want errEmitAfterReturn", err)
		}
	})
}

// A ParallelWorker cancels its context once its items are done, which
// cancels a child the wrapped dynamic node detached. That is not a
// failure: adk-python skips a canceled detached task.
func TestDetachedDynamicNode_CanceledByParallelWorkerIsNotAnError(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		// Once canceled, the child reports an error of its own, as one
		// cleaning up might: still not a failure, as adk-python skips a
		// canceled task whatever it raised.
		child := newCustomNode("child", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
			select {
			case <-ctx.Done():
				yield(nil, errors.New("cleanup failed"))
			case <-time.After(50 * time.Millisecond):
				yield(outputEvent("child done")(ctx), nil)
			}
		})
		dyn := NewDynamicNode("dyn", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
			go func() { _, _ = RunNode[any](ctx, child, nil) }()
			synctest.Wait() // the child is running
			return in, nil
		}, NodeConfig{})
		seed := newFnNode("seed", func(agent.Context) (any, error) { return []any{1}, nil })
		pw, err := NewParallelWorker("pw", dyn, 0, NodeConfig{})
		if err != nil {
			t.Fatalf("NewParallelWorker: %v", err)
		}
		w := mustNew(t, []Edge{{From: Start, To: seed}, {From: seed, To: pw}})

		for _, err := range w.Run(newSeededMockCtx(t)) {
			if err != nil {
				t.Errorf("workflow error: %v", err)
			}
		}
	})
}

// TestDetachedEmitAfterBodyReturns hands emit, or RunNode, to a
// goroutine the node body does not wait for, and returns or panics. The
// goroutine calls it only after the workflow has finished. That event
// used to reach the node's yield after the scheduler's range loop over
// the node had ended, which panicked the goroutine ("range function
// continued iteration after whole loop exit") and with it the process.
// The call now fails instead, here with the cancellation of the node's
// context, which the workflow cancels when it finishes: a node's emit
// always refuses an event once its body has returned, and RunNode
// refuses to start a child under an ended context.
func TestDetachedEmitAfterBodyReturns(t *testing.T) {
	child := newFnNode("child", func(agent.Context) (any, error) { return "child out", nil })
	for _, tc := range []struct {
		name string
		// late runs on a goroutine of the body's, once the workflow has
		// finished.
		late    func(ctx agent.Context, emit func(*session.Event) error) error
		panics  bool
		wantErr error
	}{
		{
			name: "RunNode",
			late: func(ctx agent.Context, _ func(*session.Event) error) error {
				_, err := RunNode[any](ctx, child, nil)
				return err
			},
			wantErr: context.Canceled,
		},
		{
			name: "RunNode, body panics",
			late: func(ctx agent.Context, _ func(*session.Event) error) error {
				_, err := RunNode[any](ctx, child, nil)
				return err
			},
			panics:  true,
			wantErr: context.Canceled,
		},
		{
			name: "emit",
			late: func(_ agent.Context, emit func(*session.Event) error) error {
				return emit(&session.Event{Output: "late"})
			},
			wantErr: context.Canceled,
		},
		{
			name: "emit, body panics",
			late: func(_ agent.Context, emit func(*session.Event) error) error {
				return emit(&session.Event{Output: "late"})
			},
			panics: true,
			// The failed node's context is canceled.
			wantErr: context.Canceled,
		},
	} {
		for _, kind := range []string{"dynamic node", "emitting function node"} {
			if kind == "emitting function node" && strings.HasPrefix(tc.name, "RunNode") {
				continue // RunNode needs a dynamic node's context
			}
			t.Run(kind+", "+tc.name, func(t *testing.T) {
				release := make(chan struct{})
				lateErr := make(chan error, 1)
				body := func(ctx agent.Context, _ any, emit func(*session.Event) error) (string, error) {
					go func() {
						<-release
						lateErr <- tc.late(ctx, emit)
					}()
					if tc.panics {
						panic("body failed")
					}
					return "parent done", nil
				}
				parent := NewDynamicNode("parent", body, NodeConfig{})
				if kind == "emitting function node" {
					parent = NewEmittingFunctionNode("parent", body, NodeConfig{})
				}

				outputs, runErr := runDetached(t, parent)
				close(release)

				if (runErr != nil) != tc.panics {
					t.Errorf("workflow error = %v, want error: %t", runErr, tc.panics)
				}
				if err := <-lateErr; !errors.Is(err, tc.wantErr) {
					t.Errorf("late call error = %v, want %v", err, tc.wantErr)
				}
				var want []string
				if !tc.panics {
					want = []string{"parent done"}
				}
				if diff := cmp.Diff(want, outputs, cmpopts.EquateEmpty()); diff != "" {
					t.Errorf("workflow outputs mismatch (-want +got):\n%s", diff)
				}
			})
		}
	}
}

// TestDetachedChildEventsAreYielded has a detached child emit an event
// mid-run and then an output, while the workflow waits for it. Both
// are yielded, after the parent's output, and the child's RunNode
// succeeds.
func TestDetachedChildEventsAreYielded(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		result := make(chan error, 1)
		child := NewEmittingFunctionNode("child", func(ctx agent.Context, _ any, emit func(*session.Event) error) (string, error) {
			time.Sleep(50 * time.Millisecond)
			if err := emit(outputEvent("progress")(ctx)); err != nil {
				return "", err
			}
			return "child out", nil
		}, NodeConfig{})
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() {
				_, err := RunNode[any](ctx, child, nil)
				result <- err
			}()
			synctest.Wait() // the child is running, asleep
			return "parent done", nil
		}, NodeConfig{})

		w, err := New("wf", []Edge{{From: Start, To: parent}})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		var outputs []any
		for ev, err := range w.Run(newSeededMockCtx(t)) {
			if err != nil {
				t.Fatalf("workflow error: %v", err)
			}
			if ev.Output == nil {
				continue
			}
			outputs = append(outputs, ev.Output)
			// The workflow stamps a detached child's events as it does
			// every event it yields.
			if _, ok := ev.CustomMetadata[workflowBasePathPrefix+"wf"]; !ok {
				t.Errorf("event with output %v has no workflow base path; metadata %v", ev.Output, ev.CustomMetadata)
			}
		}

		if diff := cmp.Diff([]any{"parent done", "progress", "child out"}, outputs); diff != "" {
			t.Errorf("workflow outputs in order mismatch (-want +got):\n%s", diff)
		}
		if err := <-result; err != nil {
			t.Errorf("detached RunNode error: %v", err)
		}
	})
}

// A child that finishes while its parent body is still running must
// still wake a workflow that, by the time the child reports, waits only
// on it. The body returns between the child reading that it was not
// detached and reporting so; reporting through the queue, rather than
// only uncounting the child, is what wakes the workflow.
func TestDetachedRuns_UndetachedChildWakesWaitingWorkflow(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		queue := make(chan queueItem, 1)
		d := &detachedRuns{queue: queue}
		ctx := withDetachedRuns(agent.Promote(newMockCtx(t)), d)
		s := newDynamicSubScheduler(ctx, "parent@1", func(*session.Event) error { return nil }).(*dynamicSubScheduler)

		registered, err := s.startChild()
		if !registered || err != nil {
			t.Fatalf("startChild() = %t, %v, want true, nil", registered, err)
		}
		// The workflow, with no node left running, waits for the child.
		woke := make(chan struct{})
		go func() {
			for !d.closeIfIdle() {
				if _, ok := (<-queue).(detachedDoneItem); ok {
					d.handled()
				}
			}
			close(woke)
		}()
		synctest.Wait()
		s.endChild(registered, "parent@1/child@1", nil, false)
		s.bodyReturned(false)
		synctest.Wait()
		select {
		case <-woke:
		default:
			t.Fatal("workflow still waiting after the child finished")
		}
	})
}

// A failed DynamicNode attempt's RunNode children are canceled with it,
// and neither their events nor their outcome reach the workflow: the
// retry runs on, as adk-python's NodeRunner retries the node with the
// failed attempt's tasks gone. Here attempt 1 fails when c1 does, while
// c2, which it started without waiting, would fail later.
func TestDetachedDynamicNode_FailedAttemptChildrenDoNotOutliveIt(t *testing.T) {
	retry := &RetryConfig{MaxAttempts: 2, InitialDelay: time.Millisecond, MaxDelay: time.Millisecond, BackoffFactor: 1}
	for _, tc := range []struct {
		name string
		// fail ends attempt 1 of body, which started c2; second runs
		// attempt 2.
		fail    func(ctx agent.Context) error
		timeout time.Duration
	}{
		{
			name: "body returns an error",
			fail: func(ctx agent.Context) error {
				c1, _ := delayedNode("c1", 10*time.Millisecond, nil, errors.New("c1 failed"))
				_, err := RunNode[any](ctx, c1, nil)
				return err
			},
		},
		{
			name: "body times out",
			fail: func(ctx agent.Context) error {
				<-ctx.Done()
				return ctx.Err()
			},
			timeout: 50 * time.Millisecond,
		},
		{
			name: "body panics",
			fail: func(agent.Context) error {
				time.Sleep(10 * time.Millisecond)
				panic("attempt 1 failed")
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				c2Err := make(chan error, 1)
				c2 := newCustomNode("c2", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
					select {
					case <-ctx.Done():
						c2Err <- ctx.Err()
					case <-time.After(time.Second): // outlives attempt 1 either way
						c2Err <- nil
					}
					time.Sleep(5 * time.Millisecond) // report after the retry started
					yield(outputEvent("c2 out")(ctx), errors.New("c2 failed"))
				})
				var attempts int
				parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
					attempts++
					if attempts > 1 {
						time.Sleep(20 * time.Millisecond)
						return "attempt 2 done", nil
					}
					go func() { _, _ = RunNode[any](ctx, c2, nil) }()
					return "", tc.fail(ctx)
				}, NodeConfig{RetryConfig: retry, Timeout: tc.timeout})

				outputs, err := runDetached(t, parent)
				if err != nil {
					t.Errorf("workflow error: %v", err)
				}
				if diff := cmp.Diff([]string{"attempt 2 done"}, outputs); diff != "" {
					t.Errorf("workflow outputs mismatch (-want +got):\n%s", diff)
				}
				if err := <-c2Err; err == nil {
					t.Error("c2 was not canceled with the failed attempt")
				}
			})
		})
	}
}

// A failed body's children are canceled before its emit closes, so a
// child emitting while the node yields its error is refused, not
// detached. Here the child emits from the consumer's loop body, while
// the node waits in yield.
func TestDetachedDynamicNode_FailedBodyChildEmittingDuringErrorIsRefused(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		emitNow := make(chan struct{})
		child := newCustomNode("child", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
			<-emitNow
			yield(outputEvent("child out")(ctx), nil)
		})
		boom := errors.New("body failed")
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() { _, _ = RunNode[any](ctx, child, nil) }()
			synctest.Wait() // the child is running
			return "", boom
		}, NodeConfig{})

		queue := make(chan queueItem, 4)
		ctx := withDetachedRuns(agent.Promote(newMockCtx(t)), &detachedRuns{queue: queue})
		for _, err := range parent.Run(ctx, nil) {
			if errors.Is(err, boom) {
				close(emitNow)
				synctest.Wait() // the child has emitted, or been refused
			}
		}
		synctest.Wait()
		for len(queue) > 0 {
			if it, ok := (<-queue).(detachedEventItem); ok {
				t.Errorf("the failed body's child event was detached: output %v", it.ev.Output)
			}
		}
	})
}

// A ParallelWorker retries its wrapped node itself, on one context, so
// the failed attempt's children are not canceled before the retry
// starts. Their events must still not reach the workflow, nor their
// failure fail it, and one started after the attempt failed must not
// run.
func TestDetachedDynamicNode_ParallelWorkerRetryDropsFailedAttemptChildren(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var lateRan atomic.Bool
		late := newFnNode("late", func(agent.Context) (any, error) {
			lateRan.Store(true)
			return "late out", nil
		})
		c2 := newCustomNode("c2", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
			time.Sleep(30 * time.Millisecond)
			if yield(outputEvent("c2 out")(ctx), nil) {
				yield(nil, errors.New("c2 failed"))
			}
		})
		var attempts atomic.Int32
		dyn := NewDynamicNode("dyn", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
			if attempts.Add(1) > 1 {
				time.Sleep(100 * time.Millisecond)
				return in, nil
			}
			go func() { _, _ = RunNode[any](ctx, c2, nil) }()
			go func() {
				time.Sleep(20 * time.Millisecond) // attempt 1 has failed
				_, _ = RunNode[any](ctx, late, nil)
			}()
			c1, _ := delayedNode("c1", 10*time.Millisecond, nil, errors.New("c1 failed"))
			_, err := RunNode[any](ctx, c1, nil)
			return nil, err
		}, NodeConfig{})
		seed := newFnNode("seed", func(agent.Context) (any, error) { return []any{1}, nil })
		pw, err := NewParallelWorker("pw", dyn, 0, NodeConfig{RetryConfig: &RetryConfig{MaxAttempts: 2, InitialDelay: time.Millisecond, MaxDelay: time.Millisecond, BackoffFactor: 1}})
		if err != nil {
			t.Fatalf("NewParallelWorker: %v", err)
		}
		w := mustNew(t, []Edge{{From: Start, To: seed}, {From: seed, To: pw}})

		for ev, err := range w.Run(newSeededMockCtx(t)) {
			if err != nil {
				t.Errorf("workflow error: %v", err)
			}
			if ev != nil && ev.Output == "c2 out" {
				t.Error("workflow yielded an event of the failed attempt's child")
			}
		}
		if lateRan.Load() {
			t.Error("a child started after its attempt failed ran")
		}
	})
}

// The children an inner dynamic node detached belong to the attempt of
// the outer dynamic node that ran it: when that attempt fails, they end
// with it and do not fail the retry, whether the scheduler retries the
// outer node or a ParallelWorker does.
func TestDetachedDynamicNode_NestedDetachedChildEndsWithOuterAttempt(t *testing.T) {
	retry := &RetryConfig{MaxAttempts: 2, InitialDelay: time.Millisecond, MaxDelay: time.Millisecond, BackoffFactor: 1}
	for _, inWorker := range []bool{false, true} {
		t.Run(map[bool]string{false: "scheduler retry", true: "ParallelWorker retry"}[inWorker], func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				// c2 reports a failure of its own once canceled, as a child
				// cleaning up might, after the retry started.
				c2 := newCustomNode("c2", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
					select {
					case <-ctx.Done():
					case <-time.After(30 * time.Millisecond):
					}
					time.Sleep(5 * time.Millisecond)
					yield(nil, errors.New("c2 cleanup failed"))
				})
				inner := NewDynamicNode("inner", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
					go func() { _, _ = RunNode[any](ctx, c2, nil) }()
					synctest.Wait() // c2 is running
					return "inner done", nil
				}, NodeConfig{})
				var attempts atomic.Int32
				outerCfg := NodeConfig{RetryConfig: retry}
				if inWorker {
					outerCfg = NodeConfig{}
				}
				outer := NewDynamicNode("outer", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
					if attempts.Add(1) > 1 {
						time.Sleep(100 * time.Millisecond)
						return "attempt 2 done", nil
					}
					if _, err := RunNode[any](ctx, inner, nil); err != nil {
						return nil, err
					}
					return nil, errors.New("attempt 1 failed")
				}, outerCfg)
				edges := []Edge{{From: Start, To: outer}}
				if inWorker {
					seed := newFnNode("seed", func(agent.Context) (any, error) { return []any{1}, nil })
					pw, err := NewParallelWorker("pw", outer, 0, NodeConfig{RetryConfig: retry})
					if err != nil {
						t.Fatalf("NewParallelWorker: %v", err)
					}
					edges = []Edge{{From: Start, To: seed}, {From: seed, To: pw}}
				}
				w := mustNew(t, edges)

				for ev, err := range w.Run(newSeededMockCtx(t)) {
					if err != nil {
						t.Errorf("workflow error: %v", err)
					}
					if ev != nil && ev.Output == "c2 out" {
						t.Error("workflow yielded an event of the failed attempt's child")
					}
				}
			})
		})
	}
}

// The children an inner dynamic node detached also end with an outer
// attempt that its Timeout ends: the deadline they inherit is the outer
// attempt's failure, which the retry gets past, not theirs.
func TestDetachedDynamicNode_NestedDetachedChildEndsWithOuterTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c2 := newCustomNode("c2", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
			<-ctx.Done()
			yield(nil, ctx.Err())
		})
		inner := NewDynamicNode("inner", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() { _, _ = RunNode[any](ctx, c2, nil) }()
			synctest.Wait() // c2 is running
			return "inner done", nil
		}, NodeConfig{})
		var attempts int
		outer := NewDynamicNode("outer", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			attempts++
			if attempts > 1 {
				time.Sleep(20 * time.Millisecond)
				return "attempt 2 done", nil
			}
			if _, err := RunNode[any](ctx, inner, nil); err != nil {
				return "", err
			}
			<-ctx.Done()
			return "", ctx.Err()
		}, NodeConfig{
			Timeout:     50 * time.Millisecond,
			RetryConfig: &RetryConfig{MaxAttempts: 2, InitialDelay: time.Millisecond, MaxDelay: time.Millisecond, BackoffFactor: 1},
		})

		if _, err := runDetached(t, outer); err != nil {
			t.Errorf("workflow error: %v", err)
		}
	})
}

// RunNode refuses a child once its parent activation's context has
// ended, even when its own body succeeded: an enclosing attempt failed,
// or a ParallelWorker finished the item.
func TestDetachedDynamicNode_LateRunNodeUnderEndedContextIsRefused(t *testing.T) {
	retry := &RetryConfig{MaxAttempts: 2, InitialDelay: time.Millisecond, MaxDelay: time.Millisecond, BackoffFactor: 1}
	for _, tc := range []struct {
		name string
		// edges builds the workflow around inner, which starts the late
		// call 20ms after it returns.
		edges func(t *testing.T, inner Node) []Edge
	}{
		{
			name: "enclosing attempt failed",
			edges: func(t *testing.T, inner Node) []Edge {
				var attempts atomic.Int32
				outer := NewDynamicNode("outer", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
					if attempts.Add(1) > 1 {
						time.Sleep(100 * time.Millisecond)
						return "attempt 2 done", nil
					}
					if _, err := RunNode[any](ctx, inner, nil); err != nil {
						return "", err
					}
					return "", errors.New("attempt 1 failed")
				}, NodeConfig{RetryConfig: retry})
				return []Edge{{From: Start, To: outer}}
			},
		},
		{
			name: "ParallelWorker finished the item",
			edges: func(t *testing.T, inner Node) []Edge {
				seed := newFnNode("seed", func(agent.Context) (any, error) { return []any{1}, nil })
				pw, err := NewParallelWorker("pw", inner, 0, NodeConfig{})
				if err != nil {
					t.Fatalf("NewParallelWorker: %v", err)
				}
				// Keeps the workflow running past the late call.
				slow := newFnNode("slow", func(agent.Context) (any, error) {
					time.Sleep(100 * time.Millisecond)
					return nil, nil
				})
				return []Edge{{From: Start, To: seed}, {From: seed, To: pw}, {From: Start, To: slow}}
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var lateRan atomic.Bool
				late := newFnNode("late", func(agent.Context) (any, error) {
					lateRan.Store(true)
					return nil, nil
				})
				lateErr := make(chan error, 1)
				inner := NewDynamicNode("inner", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
					go func() {
						time.Sleep(20 * time.Millisecond)
						_, err := RunNode[any](ctx, late, nil)
						lateErr <- err
					}()
					return in, nil
				}, NodeConfig{})

				for _, err := range mustNew(t, tc.edges(t, inner)).Run(newSeededMockCtx(t)) {
					if err != nil {
						t.Errorf("workflow error: %v", err)
					}
				}
				if lateRan.Load() {
					t.Error("a child started under an ended context ran")
				}
				if err := <-lateErr; !errors.Is(err, context.Canceled) {
					t.Errorf("late RunNode error = %v, want context.Canceled", err)
				}
			})
		})
	}
}

// An inner dynamic node's detached child that fails while the outer
// body is still running fails the workflow, as at the top level: that
// the outer body has not returned yet does not make the failure the
// outer attempt's.
func TestDetachedDynamicNode_NestedDetachedFailureWhileOuterRunsSurfaces(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		boom := errors.New("detached boom")
		child, started := delayedNode("failing_child", 10*time.Millisecond, nil, boom)
		inner := NewDynamicNode("inner", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() { _, _ = RunNode[any](ctx, child, nil) }()
			<-started
			return "inner done", nil
		}, NodeConfig{})
		outer := NewDynamicNode("outer", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			if _, err := RunNode[any](ctx, inner, nil); err != nil {
				return "", err
			}
			time.Sleep(100 * time.Millisecond) // the child fails meanwhile
			return "outer done", nil
		}, NodeConfig{})

		_, err := runDetached(t, outer)

		if !errors.Is(err, boom) {
			t.Errorf("workflow error = %v, want %v", err, boom)
		}
	})
}

// A node's Timeout that passes after its body and every body it runs
// within succeeded is the detached child's own failure, and fails the
// workflow: the deadline ended no failed attempt.
func TestDetachedDynamicNode_TimeoutAfterSuccessFailsWorkflow(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		child := newCustomNode("child", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
			<-ctx.Done()
			yield(nil, ctx.Err())
		})
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() { _, _ = RunNode[any](ctx, child, nil) }()
			synctest.Wait() // the child is running
			return "parent done", nil
		}, NodeConfig{Timeout: 50 * time.Millisecond})

		_, err := runDetached(t, parent)

		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("workflow error = %v, want context.DeadlineExceeded", err)
		}
	})
}

// Outside a workflow nothing can take a detached child's events, so a
// RunNode started after the body returned is refused while the node's
// context is still live.
func TestDetachedDynamicNode_LateRunNodeOutsideWorkflowIsRefused(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var childRan atomic.Bool
		child := newFnNode("child", func(agent.Context) (any, error) {
			childRan.Store(true)
			return nil, nil
		})
		release := make(chan struct{})
		lateErr := make(chan error, 1)
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() {
				<-release
				_, err := RunNode[any](ctx, child, nil)
				lateErr <- err
			}()
			return "parent done", nil
		}, NodeConfig{})

		for _, err := range parent.Run(agent.Promote(newMockCtx(t)), nil) {
			if err != nil {
				t.Fatalf("parent error: %v", err)
			}
		}
		close(release)

		if err := <-lateErr; !errors.Is(err, errDetachedUndeliverable) {
			t.Errorf("late RunNode error = %v, want errDetachedUndeliverable", err)
		}
		if childRan.Load() {
			t.Error("a child started outside a workflow after its body returned ran")
		}
	})
}

// A body that returns no error after its node's Timeout expired has
// still timed out: the children it left running end with it rather
// than failing the retry with their deadline.
func TestDetachedDynamicNode_BodyReturningAfterTimeoutDoesNotDetach(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c2 := newCustomNode("c2", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
			<-ctx.Done()
			time.Sleep(5 * time.Millisecond) // report after the retry started
			yield(nil, ctx.Err())
		})
		var attempts int
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			attempts++
			if attempts > 1 {
				time.Sleep(20 * time.Millisecond)
				return "attempt 2 done", nil
			}
			go func() { _, _ = RunNode[any](ctx, c2, nil) }()
			<-ctx.Done()
			return "too late", nil
		}, NodeConfig{
			Timeout:     50 * time.Millisecond,
			RetryConfig: &RetryConfig{MaxAttempts: 2, InitialDelay: time.Millisecond, MaxDelay: time.Millisecond, BackoffFactor: 1},
		})

		// Whether the timed-out attempt's own late output is yielded too
		// races its timeout on main as well; only the workflow's error
		// is pinned here.
		if _, err := runDetached(t, parent); err != nil {
			t.Errorf("workflow error: %v", err)
		}
	})
}

// A body that pauses for human input has not failed. As in adk-python,
// whose Workflow surfaces its detached tasks' outcomes whether or not a
// node paused, a child it left running is detached, and its failure
// fails the workflow.
func TestDetachedDynamicNode_PausedBodyDetachesChildren(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		boom := errors.New("detached boom")
		child, started := delayedNode("failing_child", 50*time.Millisecond, nil, boom)
		ask := newRequestInputNode("ask", "approve?")
		parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
			go func() { _, _ = RunNode[any](ctx, child, nil) }()
			<-started
			_, err := RunNode[any](ctx, ask, nil)
			return "", err
		}, NodeConfig{})

		_, err := runDetached(t, parent)

		if !errors.Is(err, boom) {
			t.Errorf("workflow error = %v, want %v", err, boom)
		}
	})
}

// A dynamic node whose output its schema rejects has failed, however
// the output reached the schema: the children it left running end with
// it, even when the node running it handles the rejection and carries
// on.
func TestDetachedDynamicNode_RejectedOutputDoesNotDetach(t *testing.T) {
	for _, tc := range []struct {
		name string
		// finish ends inner's body with an output the schema rejects.
		finish func(ctx agent.Context, emit func(*session.Event) error) (any, error)
		// history, if set, is in the session before the run.
		history *session.Event
	}{
		{
			name: "returned",
			finish: func(agent.Context, func(*session.Event) error) (any, error) {
				return "not-an-integer", nil
			},
		},
		{
			name: "emitted",
			finish: func(ctx agent.Context, emit func(*session.Event) error) (any, error) {
				_ = emit(outputEvent("not-an-integer")(ctx))
				return nil, nil
			},
		},
		{
			name: "delegated",
			finish: func(ctx agent.Context, _ func(*session.Event) error) (any, error) {
				bad := newFnNode("bad", func(agent.Context) (any, error) { return "not-an-integer", nil })
				_, _ = RunNode[any](ctx, bad, nil, WithUseAsOutput())
				return nil, nil
			},
		},
		{
			// Served from the session's history, the delegated output
			// reaches the consumer only on the node's own last event.
			name: "delegated from cache",
			finish: func(ctx agent.Context, _ func(*session.Event) error) (any, error) {
				bad := newFnNode("bad", func(agent.Context) (any, error) { return 7, nil })
				_, _ = RunNode[any](ctx, bad, nil, WithRunID("k"), WithUseAsOutput())
				return nil, nil
			},
			history: &session.Event{Output: "not-an-integer", NodeInfo: &session.NodeInfo{Path: "outer@1/inner@1/bad@k"}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				c2 := newCustomNode("c2", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
					select {
					case <-ctx.Done():
						return
					case <-time.After(30 * time.Millisecond):
					}
					if yield(outputEvent("c2 out")(ctx), nil) {
						yield(nil, errors.New("c2 failed"))
					}
				})
				inner, err := NewDynamicNodeWithSchema("inner", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
					go func() { _, _ = RunNode[any](ctx, c2, nil) }()
					synctest.Wait() // c2 is running
					return tc.finish(ctx, emit)
				}, nil, &jsonschema.Schema{Type: "integer"}, NodeConfig{})
				if err != nil {
					t.Fatalf("NewDynamicNodeWithSchema: %v", err)
				}
				var innerErr error
				outer := NewDynamicNode("outer", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
					_, innerErr = RunNode[any](ctx, inner, nil)
					time.Sleep(100 * time.Millisecond) // c2 would have reported
					return "outer done", nil
				}, NodeConfig{})
				ictx := newSeededMockCtx(t)
				if tc.history != nil {
					tc.history.InvocationID = ictx.InvocationID()
					ictx.sess = &eventsSession{events: sliceEvents{tc.history}}
				}

				for ev, err := range mustNew(t, []Edge{{From: Start, To: outer}}).Run(ictx) {
					if err != nil {
						t.Errorf("workflow error: %v", err)
					}
					if ev != nil && ev.Output == "c2 out" {
						t.Error("workflow yielded an event of the rejected node's child")
					}
				}
				if !errors.Is(innerErr, ErrNodeFailed) {
					t.Errorf("inner error = %v, want the output validation failure", innerErr)
				}
			})
		})
	}
}

// A delegating body's own return value is discarded, so its schema
// judges the delegated output instead: the node succeeds with it, and
// the children it left running stay detached.
func TestDetachedDynamicNode_DelegatingBodyReturnIsNotValidated(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		child, started := delayedNode("child", 50*time.Millisecond, outputEvent("child out"), nil)
		good := newFnNode("good", func(agent.Context) (any, error) { return 7, nil })
		parent, err := NewDynamicNodeWithSchema("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (any, error) {
			go func() { _, _ = RunNode[any](ctx, child, nil) }()
			<-started
			if _, err := RunNode[any](ctx, good, nil, WithUseAsOutput()); err != nil {
				return nil, err
			}
			return "discarded", nil
		}, nil, &jsonschema.Schema{Type: "integer"}, NodeConfig{})
		if err != nil {
			t.Fatalf("NewDynamicNodeWithSchema: %v", err)
		}

		outputs, err := runDetached(t, parent)
		if err != nil {
			t.Errorf("workflow error: %v", err)
		}
		if !slices.Contains(outputs, "child out") {
			t.Errorf("workflow outputs = %v, want the detached child's output among them", outputs)
		}
	})
}

// Inside a WorkflowNode, a detached child's output is the child's own,
// not its terminal ancestor's: the sub-workflow's output is what the
// terminal node returned, and a terminal that returned nothing has none.
func TestDetachedDynamicNode_NestedWorkflowOutputIsTheTerminals(t *testing.T) {
	for _, tc := range []struct {
		name string
		// edges builds the sub-workflow; started is closed once the
		// detached child is running.
		edges func(child Node, started <-chan struct{}) []Edge
		want  any
	}{
		{
			name: "terminal returns output",
			edges: func(child Node, started <-chan struct{}) []Edge {
				return []Edge{{From: Start, To: detachedParent(child, started, nil, nil)}}
			},
			want: "parent done",
		},
		{
			name: "terminal returns nil beside another terminal",
			edges: func(child Node, started <-chan struct{}) []Edge {
				b1 := NewDynamicNode("b1", func(ctx agent.Context, _ any, _ func(*session.Event) error) (any, error) {
					go func() { _, _ = RunNode[any](ctx, child, nil) }()
					<-started
					return nil, nil
				}, NodeConfig{})
				b2 := NewFunctionNode("b2", func(agent.Context, any) (string, error) { return "b2 out", nil }, NodeConfig{})
				return []Edge{{From: Start, To: b1}, {From: Start, To: b2}}
			},
			want: "b2 out",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				child, started := delayedNode("clean_child", 50*time.Millisecond, outputEvent("child done"), nil)
				sub, err := NewWorkflowNode("sub", tc.edges(child, started))
				if err != nil {
					t.Fatalf("NewWorkflowNode: %v", err)
				}
				var got any
				after := NewFunctionNode("after", func(_ agent.Context, in any) (string, error) {
					got = in
					return "after done", nil
				}, NodeConfig{})
				w := mustNew(t, []Edge{{From: Start, To: sub}, {From: sub, To: after}})

				for _, err := range w.Run(newSeededMockCtx(t)) {
					if err != nil {
						t.Errorf("workflow error: %v", err)
					}
				}
				if got != tc.want {
					t.Errorf("after received %v, want %v", got, tc.want)
				}
			})
		})
	}
}

// A detached WaitForOutput child that emits a long-running call and no
// output has requested human input, which a detached child cannot get:
// adk-python records its interrupt IDs either way
// (NodeRunner._track_event_in_context).
func TestDetachedDynamicNode_WaitForOutputInterruptSurfaces(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		started := make(chan struct{})
		child := &customNodeFunc{
			BaseNode: NewBaseNode("waiting_child", "", NodeConfig{WaitForOutput: new(true)}),
			run: func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
				close(started)
				time.Sleep(50 * time.Millisecond)
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.LongRunningToolIDs = []string{"fc-det"}
				yield(ev, nil)
			},
		}

		_, err := runDetached(t, detachedParent(child, started, nil, nil))

		if !errors.Is(err, errDetachedInterrupted) {
			t.Errorf("workflow error = %v, want errDetachedInterrupted", err)
		}
	})
}

// A consumer whose loop body panics on a detached child's event leaves
// that child waiting for the event to be handled. Run and Resume cancel
// the child and wait for it as they unwind.
func TestDetachedDynamicNode_ConsumerPanicReleasesChild(t *testing.T) {
	for _, tc := range []struct {
		name string
		run  func(t *testing.T, parent Node) iter.Seq2[*session.Event, error]
	}{
		{
			name: "Run",
			run: func(t *testing.T, parent Node) iter.Seq2[*session.Event, error] {
				return mustNew(t, []Edge{{From: Start, To: parent}}).Run(newSeededMockCtx(t))
			},
		},
		{
			name: "Resume",
			run: func(t *testing.T, parent Node) iter.Seq2[*session.Event, error] {
				state := NewRunState()
				state.Nodes[parent.Name()] = &NodeState{Status: NodeFailed, ResumedInputs: map[string]any{"approval": "no"}}
				w := mustNew(t, []Edge{{From: Start, To: parent}})
				return w.Resume(agent.Promote(newMockCtx(t)), state, map[string]any{"approval": "yes"})
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				childDone := make(chan struct{})
				child := newCustomNode("child", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
					defer close(childDone)
					time.Sleep(10 * time.Millisecond)
					yield(outputEvent("child out")(ctx), nil)
				})
				parent := NewDynamicNode("parent", func(ctx agent.Context, _ any, _ func(*session.Event) error) (string, error) {
					go func() { _, _ = RunNode[any](ctx, child, nil) }()
					synctest.Wait() // the child is running
					return "parent done", nil
				}, NodeConfig{})

				func() {
					defer func() { _ = recover() }()
					for ev, err := range tc.run(t, parent) {
						if err != nil {
							t.Errorf("workflow error: %v", err)
						}
						if ev != nil && ev.Output == "child out" {
							panic("consumer fails")
						}
					}
				}()

				select {
				case <-childDone:
				default:
					t.Error("detached child still running after the workflow returned")
				}
			})
		})
	}
}

// A workflow that finishes cleanly cancels its nodes' contexts, as it
// does when it fails: a context nobody cancels stays attached to a
// long-lived invocation context until that ends.
func TestWorkflow_CleanFinishCancelsNodeContexts(t *testing.T) {
	var nodeCtx context.Context
	n := NewFunctionNode("n", func(ctx agent.Context, _ any) (string, error) {
		nodeCtx = ctx
		return "ok", nil
	}, NodeConfig{})
	w := mustNew(t, []Edge{{From: Start, To: n}})

	for _, err := range w.Run(newSeededMockCtx(t)) {
		if err != nil {
			t.Fatalf("workflow error: %v", err)
		}
	}

	if nodeCtx.Err() == nil {
		t.Error("node context still live after the workflow finished")
	}
}

// customNodeFunc adapts a function to a Node, for nodes whose events a
// test controls directly.
type customNodeFunc struct {
	BaseNode
	run func(ctx agent.Context, input any, yield func(*session.Event, error) bool)
}

func newCustomNode(name string, run func(ctx agent.Context, input any, yield func(*session.Event, error) bool)) Node {
	return &customNodeFunc{BaseNode: NewBaseNode(name, "", NodeConfig{}), run: run}
}

func (n *customNodeFunc) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) { n.run(ctx, input, yield) }
}
