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
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

func TestRunNode_ErrInvalidRunNodeContext_OnStaticContext(t *testing.T) {
	ctx := agent.NewContext(newMockCtx(t)) // no subScheduler attached
	_, err := RunNode[string](ctx, newStubNode("c", "x"), nil)
	if !errors.Is(err, ErrInvalidRunNodeContext) {
		t.Errorf("err = %v, want ErrInvalidRunNodeContext", err)
	}
}

// TestRunNode_DynamicNodeUnderScheduler checks that a dynamic node run
// by the main scheduler receives a RunNode-capable agent.Context
// (carrying the sub-scheduler) so its body can schedule a child via
// RunNode.
func TestRunNode_DynamicNodeUnderScheduler(t *testing.T) {
	child := newStubNode("c", "ok")

	var (
		gotOut string
		gotErr error
	)
	// orch is a static graph node that is itself a dynamic node,
	// mirroring an AgentNode run by the main scheduler.
	orch := NewDynamicNode[string, string]("orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			gotOut, gotErr = RunNode[string](ctx, child, nil)
			return gotOut, gotErr
		},
		NodeConfig{},
	)

	w, err := New("root", Chain(Start, orch))
	if err != nil {
		t.Fatalf("workflow.New: %v", err)
	}
	for _, err := range w.Run(newMockCtx(t)) {
		if err != nil {
			t.Fatalf("workflow.Run error: %v", err)
		}
	}

	if gotErr != nil {
		t.Fatalf("RunNode err = %v, want nil", gotErr)
	}
	if gotOut != "ok" {
		t.Errorf("RunNode output = %q, want %q", gotOut, "ok")
	}
}

func TestRunNode_ReturnsTypedOutput(t *testing.T) {
	child := newStubNode("c", "hello")
	got := runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil)
	})
	if got != "hello" {
		t.Errorf("RunNode output = %q, want %q", got, "hello")
	}
}

func TestRunNode_OutputTypeMismatch(t *testing.T) {
	child := newStubNode("c", 42) // emits int
	_, err := runInOrchestratorWithErr[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil) // expects string
	})
	if err == nil {
		t.Fatal("expected error for type mismatch, got nil")
	}
	if !strings.Contains(err.Error(), "does not satisfy expected") {
		t.Errorf("err = %v, want type-mismatch message", err)
	}
}

// Only an output that was read from the session is converted. A child that
// returns another Go type than the caller asks for is still a mistake.
func TestRunNode_LiveOutputNotConverted(t *testing.T) {
	type order struct {
		ID int64 `json:"id"`
	}
	for name, run := range map[string]func(agent.Context) error{
		"int_as_float":     func(ctx agent.Context) error { return runNodeErr[float64](ctx, 42) },
		"float_as_int":     func(ctx agent.Context) error { return runNodeErr[int](ctx, 3.0) },
		"string_as_bytes":  func(ctx agent.Context) error { return runNodeErr[[]byte](ctx, "test") },
		"map_as_struct":    func(ctx agent.Context) error { return runNodeErr[order](ctx, map[string]any{"error": "none"}) },
		"slice_as_structs": func(ctx agent.Context) error { return runNodeErr[[]order](ctx, []any{}) },
	} {
		t.Run(name, func(t *testing.T) {
			_, err := runInOrchestratorWithErr[any](t, func(ctx agent.Context) (any, error) { return nil, run(ctx) })
			if err == nil || !strings.Contains(err.Error(), "does not satisfy expected") {
				t.Errorf("err = %v, want type-mismatch message", err)
			}
		})
	}
}

func runNodeErr[OUT any](ctx agent.Context, output any) error {
	_, err := RunNode[OUT](ctx, newStubNode("c", output), nil)
	return err
}

func TestDecodeReplayedOutput_RefusesNumbersThatMayHaveLostDigits(t *testing.T) {
	type order struct {
		ID int64 `json:"id"`
	}
	const limit = 1 << 53
	if got, err := decodeReplayedOutput[order](map[string]any{"id": float64(limit - 1)}); err != nil || got.ID != limit-1 {
		t.Errorf("got %v, %v, want the largest exact id", got, err)
	}
	for name, decode := range map[string]func() (any, error){
		"int":          func() (any, error) { return decodeReplayedOutput[int64](float64(limit)) },
		"negative_int": func() (any, error) { return decodeReplayedOutput[int64](float64(-limit)) },
		"struct":       func() (any, error) { return decodeReplayedOutput[order](map[string]any{"id": float64(limit)}) },
		"slice":        func() (any, error) { return decodeReplayedOutput[[]int64]([]any{float64(limit)}) },
	} {
		t.Run(name, func(t *testing.T) {
			if got, err := decode(); err == nil {
				t.Errorf("got %v, want an error", got)
			}
		})
	}
}

func TestRunNode_PropagatesErrNodeInterrupted(t *testing.T) {
	asker := newRequestInputNode("asker", "approve?")
	_, err := runInOrchestratorWithErr[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, asker, nil)
	})
	if !errors.Is(err, ErrNodeInterrupted) {
		t.Errorf("err = %v, want errors.Is ErrNodeInterrupted", err)
	}
}

func TestRunNode_WaitForOutputChildWithNoOutput_ParksParent(t *testing.T) {
	// A WaitForOutput child that finishes without producing output must
	// park the parent (ErrNodeInterrupted), not falsely complete it with
	// the zero value. Mirrors adk-python ctx.run_node(raise_on_wait=True).
	child := newWaitForOutputNode("waiter")
	_, err := runInOrchestratorWithErr[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil)
	})
	if !errors.Is(err, ErrNodeInterrupted) {
		t.Errorf("err = %v, want errors.Is ErrNodeInterrupted", err)
	}
}

func TestRunNode_WaitForOutputChildWithOutput_Completes(t *testing.T) {
	// A WaitForOutput child that does produce output completes normally;
	// the gate must only fire on missing output.
	child := newWaitForOutputWithValueNode("waiter", "done")
	got := runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil)
	})
	if got != "done" {
		t.Errorf("RunNode output = %q, want %q", got, "done")
	}
}

func TestRunNode_NoWaitForOutputChildWithNoOutput_ReturnsZero(t *testing.T) {
	// Without WaitForOutput, a child that emits no output still completes
	// and yields the zero value — the gate must not change this default.
	child := newStubNode("c", nil)
	got, err := runInOrchestratorWithErr[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil)
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "" {
		t.Errorf("RunNode output = %q, want zero value", got)
	}
}

func TestRunNode_PropagatesErrNodeFailed(t *testing.T) {
	failer := newFailingNode("failer", errors.New("boom"))
	_, err := runInOrchestratorWithErr[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, failer, nil)
	})
	if !errors.Is(err, ErrNodeFailed) {
		t.Errorf("err = %v, want errors.Is ErrNodeFailed", err)
	}
}

func TestRunNode_WithRunID_AppearsInChildPath(t *testing.T) {
	child := newStubNode("processor", "")
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil, WithRunID("order-42"))
	})
	if got, want := child.lastPath, "orch/processor@order-42"; got != want {
		t.Errorf("child Path() = %q, want %q", got, want)
	}
}

func TestRunNode_WithRunID_InvalidRejected(t *testing.T) {
	child := newStubNode("c", "")
	_, err := runInOrchestratorWithErr[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil, WithRunID("123")) // purely numeric
	})
	if !errors.Is(err, ErrInvalidRunID) {
		t.Errorf("err = %v, want errors.Is ErrInvalidRunID", err)
	}
}

func TestRunNode_NilChildOutput_ReturnsZero(t *testing.T) {
	child := newStubNode("c", nil)
	got := runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil)
	})
	if got != "" {
		t.Errorf("nil child output → OUT = %q, want \"\" (zero)", got)
	}
}

func TestRunNode_DefaultInheritsParentBranch(t *testing.T) {
	child := newStubNode("c", "x")
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil)
	})
	// MockInvocationContext yields Branch() == "", and the
	// orchestrator inherits it, so the child must also see "".
	if got := child.lastBranch; got != "" {
		t.Errorf("child Branch() = %q, want \"\" (inherits parent at root)", got)
	}
}

func TestRunNode_WithUseSubBranch_AppendsSegment(t *testing.T) {
	child := newStubNode("c", "x")
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil, WithUseSubBranch())
	})
	// Parent branch is "" (root); sub-branch is bare "<name>@<runID>".
	// Auto-counter assigns runID "1" for the first call.
	if got, want := child.lastBranch, "c@1"; got != want {
		t.Errorf("child Branch() = %q, want %q (use_sub_branch at root)", got, want)
	}
}

func TestRunNode_WithUseSubBranch_PlusCustomRunID(t *testing.T) {
	child := newStubNode("c", "x")
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil, WithUseSubBranch(), WithRunID("order-42"))
	})
	if got, want := child.lastBranch, "c@order-42"; got != want {
		t.Errorf("child Branch() = %q, want %q", got, want)
	}
}

func TestRunNode_WithOverrideBranch_ReplacesBase(t *testing.T) {
	child := newStubNode("c", "x")
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil, WithOverrideBranch("custom_branch"))
	})
	if got, want := child.lastBranch, "custom_branch"; got != want {
		t.Errorf("child Branch() = %q, want %q", got, want)
	}
}

func TestRunNode_WithOverrideBranch_PlusUseSubBranch_AppendsToOverride(t *testing.T) {
	child := newStubNode("c", "x")
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil,
			WithOverrideBranch("base"),
			WithUseSubBranch())
	})
	if got, want := child.lastBranch, "base.c@1"; got != want {
		t.Errorf("child Branch() = %q, want %q (override is base, use_sub_branch appends)", got, want)
	}
}

func TestRunNode_WithOverrideBranch_Empty_TreatedAsNoOverride(t *testing.T) {
	// Empty WithOverrideBranch is a no-op (per WithOverrideBranch
	// godoc): even combined with WithUseSubBranch the sub-branch
	// derives off the inherited parent branch.
	child := newStubNode("c", "x")
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		return RunNode[string](ctx, child, nil,
			WithOverrideBranch(""),
			WithUseSubBranch())
	})
	if got, want := child.lastBranch, "c@1"; got != want {
		t.Errorf("child Branch() = %q, want %q (empty override is a no-op)", got, want)
	}
}

func TestRunNode_WithUseAsOutput_ChildOutputBecomesParentOutput(t *testing.T) {
	child := newStubNode("c", "child_value")
	n := NewDynamicNode[string, string](
		"orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			if _, err := RunNode[string](ctx, child, nil, WithUseAsOutput()); err != nil {
				return "", err
			}
			return "parent_value", nil
		},
		NodeConfig{},
	)
	events := drainDynamic(t, n, "")
	// Full suppression: the delegated output is carried on the child's
	// own event; the parent emits no terminal event.
	if got := outputBearingPaths(events); !reflect.DeepEqual(got, []string{"orch/c@1"}) {
		t.Errorf("paths of events with Output = %v, want exactly [\"orch/c@1\"]", got)
	}
	if got := parentTerminalOutput(t, events, "orch/c@1"); got != "child_value" {
		t.Errorf("delegated child Output = %v, want %q", got, "child_value")
	}
	// The child event is stamped OutputFor with its own path plus the
	// delegating parent, so resume attributes the output to both.
	if got := outputForAtPath(events, "orch/c@1"); !reflect.DeepEqual(got, []string{"orch/c@1", "orch"}) {
		t.Errorf("OutputFor = %v, want [orch/c@1 orch]", got)
	}
}

func TestRunNode_WithUseAsOutput_MultiLevelStampsAllAncestors(t *testing.T) {
	// grandchild delegates up through child to the top orchestrator;
	// the single output event is stamped for the whole chain.
	grandchild := newStubNode("gc", "deep_value")
	child := NewDynamicNode[string, string](
		"mid",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			return RunNode[string](ctx, grandchild, nil, WithUseAsOutput())
		},
		NodeConfig{},
	)
	top := NewDynamicNode[string, string](
		"top",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			return RunNode[string](ctx, child, nil, WithUseAsOutput())
		},
		NodeConfig{},
	)
	events := drainDynamic(t, top, "")
	// One output event, carried on the grandchild, suppressing both
	// delegating ancestors.
	if got := outputBearingPaths(events); !reflect.DeepEqual(got, []string{"top/mid@1/gc@1"}) {
		t.Errorf("output-bearing paths = %v, want [top/mid@1/gc@1]", got)
	}
	if got := outputForAtPath(events, "top/mid@1/gc@1"); !reflect.DeepEqual(got, []string{"top/mid@1/gc@1", "top/mid@1", "top"}) {
		t.Errorf("OutputFor = %v, want [top/mid@1/gc@1 top/mid@1 top]", got)
	}
}

func TestRunNode_WithUseAsOutput_MessageAsOutputChildBecomesParentOutput(t *testing.T) {
	// A delegated child whose message IS its output (NodeInfo.
	// MessageAsOutput, no explicit Output — like an LlmAgent node)
	// promotes its model text to the parent's terminal Output.
	child := newMessageAsOutputNode("c", "child_text")
	n := NewDynamicNode[string, string](
		"orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			if _, err := RunNode[string](ctx, child, nil, WithUseAsOutput()); err != nil {
				return "", err
			}
			return "parent_value", nil
		},
		NodeConfig{},
	)
	events := drainDynamic(t, n, "")
	// Full suppression: the child's own event carries the output (via
	// MessageAsOutput); the parent emits nothing.
	if got, ok := derivedOutputAtPath(events, "orch/c@1"); !ok || got != "child_text" {
		t.Errorf("delegated child derived output = %v (ok=%v), want %q", got, ok, "child_text")
	}
}

func TestRunNode_WithUseAsOutput_MessageAsOutputEmptyTextIsValidOutput(t *testing.T) {
	// Empty model text under MessageAsOutput is a valid output ("",
	// not "no output"), matching adk-python. The parent's terminal
	// Output must be the empty string, not nil.
	child := newMessageAsOutputNode("c", "")
	n := NewDynamicNode[string, string](
		"orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			if _, err := RunNode[string](ctx, child, nil, WithUseAsOutput()); err != nil {
				return "", err
			}
			return "parent_value", nil
		},
		NodeConfig{},
	)
	events := drainDynamic(t, n, "")
	if got, ok := derivedOutputAtPath(events, "orch/c@1"); !ok || got != "" {
		t.Errorf("delegated child derived output = %#v (ok=%v), want empty string", got, ok)
	}
}

func TestRunNode_WithUseAsOutput_SecondDelegationReturnsError(t *testing.T) {
	c1 := newStubNode("c1", "v1")
	c2 := newStubNode("c2", "v2")
	_, err := runInOrchestratorWithErr[string](t, func(ctx agent.Context) (string, error) {
		if _, err := RunNode[string](ctx, c1, nil, WithUseAsOutput()); err != nil {
			return "", err
		}
		_, err := RunNode[string](ctx, c2, nil, WithUseAsOutput())
		return "", err
	})
	if !errors.Is(err, ErrOutputAlreadyDelegated) {
		t.Errorf("err = %v, want errors.Is ErrOutputAlreadyDelegated", err)
	}
}

func TestRunNode_WithRunID_IdempotentReplay(t *testing.T) {
	child := newCountingStubNode("c", "the_value")
	got1, got2 := "", ""
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		var err error
		got1, err = RunNode[string](ctx, child, nil, WithRunID("stable-id"))
		if err != nil {
			return "", err
		}
		got2, err = RunNode[string](ctx, child, nil, WithRunID("stable-id"))
		return "", err
	})
	if got1 != "the_value" || got2 != "the_value" {
		t.Errorf("RunNode outputs = (%q, %q), want both %q", got1, got2, "the_value")
	}
	if got := child.runCount(); got != 1 {
		t.Errorf("child.Run invocations = %d, want 1", got)
	}
}

// gatedRunCountNode counts Run invocations and blocks until release is
// closed, so a test can hold the leader inside Run while another caller
// reaches the single-flight gate. outErr fails the run; out, when
// non-nil, is emitted as the child's output.
type gatedRunCountNode struct {
	BaseNode
	runs    atomic.Int64
	release chan struct{}
	out     any
	outErr  error
}

func (n *gatedRunCountNode) Run(ctx agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		n.runs.Add(1)
		<-n.release
		if n.outErr != nil {
			yield(nil, n.outErr)
			return
		}
		if n.out != nil {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Output = n.out
			yield(ev, nil)
		}
	}
}

// gatedInterruptNode is gatedRunCountNode's HITL counterpart: it blocks
// until release is closed, then asks for input.
type gatedInterruptNode struct {
	BaseNode
	runs    atomic.Int64
	release chan struct{}
}

func (n *gatedInterruptNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		n.runs.Add(1)
		<-n.release
		yield(&session.Event{
			RequestedInput: &session.RequestInput{InterruptID: "iid", Message: "ask"},
		}, nil)
	}
}

// runConcurrentDup issues two RunNode calls sharing one WithRunID against
// child, holding the leader inside Run until the second caller is durably
// parked on the gate, then releases both. Results are indexed leader-first.
// synctest.Wait is what makes the overlap a rendezvous instead of a race
// against a deadline.
func runConcurrentDup(t *testing.T, child *gatedRunCountNode) (outs [2]string, errs [2]error) {
	t.Helper()
	n := NewDynamicNode[string, string](
		"orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			var wg sync.WaitGroup
			wg.Go(func() {
				outs[0], errs[0] = RunNode[string](ctx, child, "x", WithRunID("dup"))
			})
			synctest.Wait() // leader is inside child.Run, parked on release

			wg.Go(func() {
				outs[1], errs[1] = RunNode[string](ctx, child, "x", WithRunID("dup"))
			})
			synctest.Wait() // second caller is parked on the gate, not merely started

			close(child.release)
			wg.Wait()
			return "", nil
		},
		NodeConfig{},
	)
	if _, err := drainDynamicWithErr(t, n, ""); err != nil {
		t.Fatalf("orchestrator Run error: %v", err)
	}
	return outs, errs
}

// TestRunNode_WithRunID_ConcurrentSingleFlight: two concurrent RunNode
// calls sharing one WithRunID resolve the same childPath, so the child
// runs once and both callers receive its output.
func TestRunNode_WithRunID_ConcurrentSingleFlight(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		child := &gatedRunCountNode{
			BaseNode: NewBaseNode("dupchild", "", NodeConfig{}),
			release:  make(chan struct{}),
			out:      "shared_value",
		}
		outs, errs := runConcurrentDup(t, child)

		if got := child.runs.Load(); got != 1 {
			t.Errorf("child ran %d times, want exactly 1", got)
		}
		for i := range outs {
			if errs[i] != nil {
				t.Errorf("caller %d: unexpected error: %v", i, errs[i])
			}
			if outs[i] != "shared_value" {
				t.Errorf("caller %d: output = %q, want %q", i, outs[i], "shared_value")
			}
		}
	})
}

// TestRunNode_WithRunID_ConcurrentSharesInterrupt: concurrent callers of
// one HITL child produce a single RequestedInput, so the user is asked to
// approve once rather than once per caller.
func TestRunNode_WithRunID_ConcurrentSharesInterrupt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		child := &gatedInterruptNode{
			BaseNode: NewBaseNode("dupchild", "", NodeConfig{}),
			release:  make(chan struct{}),
		}
		var errs [2]error
		n := NewDynamicNode[string, string](
			"orch",
			func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
				var wg sync.WaitGroup
				wg.Go(func() {
					_, errs[0] = RunNode[string](ctx, child, "x", WithRunID("dup"))
				})
				synctest.Wait()

				wg.Go(func() {
					_, errs[1] = RunNode[string](ctx, child, "x", WithRunID("dup"))
				})
				synctest.Wait()

				close(child.release)
				wg.Wait()
				return "", nil
			},
			NodeConfig{},
		)
		events, _ := drainDynamicWithErr(t, n, "")

		if got := child.runs.Load(); got != 1 {
			t.Errorf("child ran %d times, want exactly 1 (an interrupt is shared, not re-run)", got)
		}
		var asks int
		for _, ev := range events {
			if ev.RequestedInput != nil {
				asks++
			}
		}
		if asks != 1 {
			t.Errorf("emitted %d RequestedInput events, want exactly 1", asks)
		}
		for i, err := range errs {
			if !errors.Is(err, ErrNodeInterrupted) {
				t.Errorf("caller %d: error = %v, want ErrNodeInterrupted", i, err)
			}
		}
	})
}

// TestRunNode_WithRunID_ConcurrentSharesFailure: a caller waiting on a
// leader whose child fails receives the leader's error instead of running
// the child again, so side effects are not repeated on the failure path.
func TestRunNode_WithRunID_ConcurrentSharesFailure(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		child := &gatedRunCountNode{
			BaseNode: NewBaseNode("dupchild", "", NodeConfig{}),
			release:  make(chan struct{}),
			outErr:   errors.New("boom"),
		}
		_, errs := runConcurrentDup(t, child)

		if got := child.runs.Load(); got != 1 {
			t.Errorf("child ran %d times, want exactly 1 (a failure is shared, not re-run)", got)
		}
		for i, err := range errs {
			if !errors.Is(err, ErrNodeFailed) {
				t.Errorf("caller %d: error = %v, want ErrNodeFailed", i, err)
			}
		}
	})
}

// TestRunNode_WithRunID_SequentialRerunAfterFailure: sharing is scoped to
// one run. A failure is not cached, so a later sequential call with
// the same WithRunID runs the child again.
func TestRunNode_WithRunID_SequentialRerunAfterFailure(t *testing.T) {
	child := &gatedRunCountNode{
		BaseNode: NewBaseNode("dupchild", "", NodeConfig{}),
		release:  make(chan struct{}),
		outErr:   errors.New("boom"),
	}
	close(child.release)

	n := NewDynamicNode[string, string](
		"orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			for range 2 {
				if _, err := RunNode[string](ctx, child, "x", WithRunID("dup")); !errors.Is(err, ErrNodeFailed) {
					t.Errorf("error = %v, want ErrNodeFailed", err)
				}
			}
			return "", nil
		},
		NodeConfig{},
	)
	if _, err := drainDynamicWithErr(t, n, ""); err != nil {
		t.Fatalf("orchestrator Run error: %v", err)
	}
	if got := child.runs.Load(); got != 2 {
		t.Errorf("child ran %d times, want 2 (a failure must not be cached)", got)
	}
}

// TestRunNode_WithRunID_WaiterUnblocksOnCancel: a caller parked on the gate
// is released when the invocation is canceled, rather than waiting out a
// leader whose child is still working.
func TestRunNode_WithRunID_WaiterUnblocksOnCancel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		child := &gatedRunCountNode{
			BaseNode: NewBaseNode("dupchild", "", NodeConfig{}),
			release:  make(chan struct{}),
			out:      "shared_value",
		}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		var waiterErr error
		n := NewDynamicNode[string, string](
			"orch",
			func(nc agent.Context, _ string, _ func(*session.Event) error) (string, error) {
				var wg sync.WaitGroup
				wg.Go(func() {
					_, _ = RunNode[string](nc, child, "x", WithRunID("dup"))
				})
				synctest.Wait()

				wg.Go(func() {
					_, waiterErr = RunNode[string](nc, child, "x", WithRunID("dup"))
				})
				synctest.Wait()

				cancel()
				synctest.Wait() // the waiter returns without the leader finishing

				if !errors.Is(waiterErr, context.Canceled) {
					t.Errorf("waiter error = %v, want context.Canceled", waiterErr)
				}
				close(child.release)
				wg.Wait()
				return "", nil
			},
			NodeConfig{},
		)
		for range n.Run(agent.NewContext(&MockInvocationContext{Context: ctx}), "") { //nolint:errcheck // the node body holds the assertions and cancels its own context
		}
	})
}

// gatedPanicNode blocks until release is closed, then panics. out, when
// non-nil, is emitted as an output event before the panic, so a test can
// check that a partial output is not mistaken for a completed run.
type gatedPanicNode struct {
	BaseNode
	runs    atomic.Int64
	release chan struct{}
	out     any
}

func (n *gatedPanicNode) Run(ctx agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		n.runs.Add(1)
		<-n.release
		if n.out != nil {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Output = n.out
			yield(ev, nil)
		}
		panic("child exploded")
	}
}

// TestRunNode_WithRunID_PanicNotCachedAsSuccess: a child that panics did
// not complete, so nothing is cached for its childPath and a later call
// with the same WithRunID runs it again. The outcome is published from a
// defer, which a panic also runs, so a guard is what stops a partial
// output being replayed as a finished run.
func TestRunNode_WithRunID_PanicNotCachedAsSuccess(t *testing.T) {
	child := &gatedPanicNode{
		BaseNode: NewBaseNode("boom", "", NodeConfig{}),
		release:  make(chan struct{}),
		out:      "partial_value",
	}
	close(child.release)

	var (
		secondOut      string
		secondErr      error
		secondPanicked bool
	)
	n := NewDynamicNode[string, string](
		"orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			func() {
				defer func() { _ = recover() }()
				_, _ = RunNode[string](ctx, child, "x", WithRunID("dup"))
			}()
			func() {
				defer func() {
					if r := recover(); r != nil {
						secondPanicked = true
					}
				}()
				secondOut, secondErr = RunNode[string](ctx, child, "x", WithRunID("dup"))
			}()
			return "", nil
		},
		NodeConfig{},
	)
	if _, err := drainDynamicWithErr(t, n, ""); err != nil {
		t.Fatalf("orchestrator Run error: %v", err)
	}
	if got := child.runs.Load(); got != 2 {
		t.Errorf("child ran %d times, want 2 (a panic must not be cached)", got)
	}
	// The re-run panics again, so the second call never returns.
	if !secondPanicked {
		t.Errorf("second call returned (%q, %v) instead of re-running the child", secondOut, secondErr)
	}
}

// TestRunNode_WithRunID_ConcurrentSharesPanicAsFailure: a caller waiting
// on a leader whose child panics is handed a failure. Without the guard
// it receives the leader's named results as they stood when the panic
// hit, and reports success with the partial output.
func TestRunNode_WithRunID_ConcurrentSharesPanicAsFailure(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		child := &gatedPanicNode{
			BaseNode: NewBaseNode("boom", "", NodeConfig{}),
			release:  make(chan struct{}),
			out:      "partial_value",
		}
		var (
			waiterOut string
			waiterErr error
		)
		n := NewDynamicNode[string, string](
			"orch",
			func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
				var wg sync.WaitGroup
				wg.Go(func() {
					defer func() { _ = recover() }()
					_, _ = RunNode[string](ctx, child, "x", WithRunID("dup"))
				})
				synctest.Wait() // leader is inside child.Run, parked on release

				wg.Go(func() {
					waiterOut, waiterErr = RunNode[string](ctx, child, "x", WithRunID("dup"))
				})
				synctest.Wait() // waiter is parked on the gate

				close(child.release)
				wg.Wait()
				return "", nil
			},
			NodeConfig{},
		)
		if _, err := drainDynamicWithErr(t, n, ""); err != nil {
			t.Fatalf("orchestrator Run error: %v", err)
		}
		if got := child.runs.Load(); got != 1 {
			t.Errorf("child ran %d times, want exactly 1", got)
		}
		if !errors.Is(waiterErr, ErrNodeFailed) {
			t.Errorf("waiter got (%q, %v), want an ErrNodeFailed outcome", waiterOut, waiterErr)
		}
	})
}

func TestRunNode_WithRunID_AndUseAsOutput_IdempotentReplay(t *testing.T) {
	child := newCountingStubNode("c", "delegated_value")
	n := NewDynamicNode[string, string](
		"orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			if _, err := RunNode[string](ctx, child, nil,
				WithRunID("stable-id"), WithUseAsOutput()); err != nil {
				return "", err
			}
			if _, err := RunNode[string](ctx, child, nil,
				WithRunID("stable-id"), WithUseAsOutput()); err != nil {
				return "", err
			}
			return "parent_value", nil
		},
		NodeConfig{},
	)
	events := drainDynamic(t, n, "")
	if got := child.runCount(); got != 1 {
		t.Errorf("child.Run invocations = %d, want 1", got)
	}
	// Full suppression: the child's event carries the delegated output;
	// the cached replay re-emits nothing and the parent stays silent.
	if got, ok := derivedOutputAtPath(events, "orch/c@stable-id"); !ok || got != "delegated_value" {
		t.Errorf("delegated child output = %v (ok=%v), want %q", got, ok, "delegated_value")
	}
}

func TestRunNode_SequentialFanOut_PerSibling_DistinctBranches(t *testing.T) {
	// Two children scheduled sequentially with WithUseSubBranch get
	// distinct sub-branches via the auto-counter — child name + "@1",
	// child name + "@2", etc. (counter is per child name, not global).
	c1 := newStubNode("c", "first")
	// re-use the same node twice to exercise the per-name counter.
	var got []string
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		if _, err := RunNode[string](ctx, c1, nil, WithUseSubBranch()); err != nil {
			return "", err
		}
		got = append(got, c1.lastBranch)
		if _, err := RunNode[string](ctx, c1, nil, WithUseSubBranch()); err != nil {
			return "", err
		}
		got = append(got, c1.lastBranch)
		return "", nil
	})
	if len(got) != 2 {
		t.Fatalf("got %d branches, want 2 (orchestrator may have errored mid-loop)", len(got))
	}
	want := []string{"c@1", "c@2"}
	if got[0] != want[0] || got[1] != want[1] {
		t.Errorf("observed branches = %v, want %v "+
			"(per-(name) auto-counter must produce distinct sub-branches)",
			got, want)
	}
}

func TestRunNode_IsolationScopeFromNodePath(t *testing.T) {
	// WithIsolationScopeFromNodePath scopes the child under its full
	// node path on both the child context and its emitted events, so a
	// task-mode node is isolated from peers (b/514866119).
	child := newStubNode("c", "v")
	events := drainDynamic(t, NewDynamicNode[string, string](
		"orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			if _, err := RunNode[string](ctx, child, nil, WithIsolationScopeFromNodePath()); err != nil {
				return "", err
			}
			return "", nil
		},
		NodeConfig{},
	), "")

	if got, want := child.lastScope, "orch/c@1"; got != want {
		t.Errorf("child ctx IsolationScope = %q, want %q", got, want)
	}
	if got := isolationScopeAtPath(events, "orch/c@1"); got != "orch/c@1" {
		t.Errorf("emitted event IsolationScope = %q, want %q", got, "orch/c@1")
	}
}

func TestRunNode_IsolationScope_Explicit(t *testing.T) {
	child := newStubNode("c", "v")
	events := drainDynamic(t, NewDynamicNode[string, string](
		"orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			if _, err := RunNode[string](ctx, child, nil, WithIsolationScope("fc-123")); err != nil {
				return "", err
			}
			return "", nil
		},
		NodeConfig{},
	), "")

	if got, want := child.lastScope, "fc-123"; got != want {
		t.Errorf("child ctx IsolationScope = %q, want %q", got, want)
	}
	if got := isolationScopeAtPath(events, "orch/c@1"); got != "fc-123" {
		t.Errorf("emitted event IsolationScope = %q, want %q", got, "fc-123")
	}
}

func TestRunNode_ExplicitScopeTakesPrecedenceOverNodePath(t *testing.T) {
	child := newStubNode("c", "v")
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		_, err := RunNode[string](ctx, child, nil,
			WithIsolationScope("fc-123"), WithIsolationScopeFromNodePath())
		return "", err
	})
	if got, want := child.lastScope, "fc-123"; got != want {
		t.Errorf("child ctx IsolationScope = %q, want %q (explicit must win)", got, want)
	}
}

func TestRunNode_NoIsolationScope_InheritsParent(t *testing.T) {
	// Without a scope option the child inherits the parent's scope,
	// which is empty for an unscoped orchestrator.
	child := newStubNode("c", "v")
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		_, err := RunNode[string](ctx, child, nil)
		return "", err
	})
	if got := child.lastScope; got != "" {
		t.Errorf("child ctx IsolationScope = %q, want empty (inherited)", got)
	}
}

func TestRunNode_IsolationScope_DistinctPerNodePath(t *testing.T) {
	// Two children sharing a name but at distinct run positions get
	// distinct scopes, the uniqueness guarantee from b/514866119.
	child := newStubNode("c", "v")
	var scopes []string
	runInOrchestrator[string](t, func(ctx agent.Context) (string, error) {
		if _, err := RunNode[string](ctx, child, nil, WithIsolationScopeFromNodePath()); err != nil {
			return "", err
		}
		scopes = append(scopes, child.lastScope)
		if _, err := RunNode[string](ctx, child, nil, WithIsolationScopeFromNodePath()); err != nil {
			return "", err
		}
		scopes = append(scopes, child.lastScope)
		return "", nil
	})
	if want := []string{"orch/c@1", "orch/c@2"}; !reflect.DeepEqual(scopes, want) {
		t.Errorf("scopes = %v, want %v", scopes, want)
	}
}

// --- test helpers ---

// isolationScopeAtPath returns the IsolationScope of the last event
// stamped with nodePath.
func isolationScopeAtPath(events []*session.Event, nodePath string) string {
	for _, ev := range slices.Backward(events) {
		if ev.NodeInfo != nil && ev.NodeInfo.Path == nodePath {
			return ev.IsolationScope
		}
	}
	return ""
}

// runInOrchestrator drives orchestratorFn inside a dynamic node so that
// the RunNode calls inside have a valid agent.Context + sub-scheduler.
func runInOrchestrator[OUT any](t *testing.T, orchestratorFn func(agent.Context) (OUT, error)) OUT {
	t.Helper()
	got, err := runInOrchestratorWithErr[OUT](t, orchestratorFn)
	if err != nil {
		t.Fatalf("orchestrator error: %v", err)
	}
	return got
}

func runInOrchestratorWithErr[OUT any](t *testing.T, orchestratorFn func(agent.Context) (OUT, error)) (OUT, error) {
	t.Helper()
	var (
		got    OUT
		gotErr error
	)
	n := NewDynamicNode[string, OUT](
		"orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (OUT, error) {
			got, gotErr = orchestratorFn(ctx)
			if gotErr != nil {
				return got, gotErr
			}
			return got, nil
		},
		NodeConfig{},
	)
	_, runErr := drainDynamicWithErr(t, n, "")
	if runErr != nil {
		return got, runErr
	}
	return got, gotErr
}

// outputBearingPaths returns NodeInfo.Path of every event whose
// Output is non-nil, preserving order.
func outputBearingPaths(events []*session.Event) []string {
	var paths []string
	for _, ev := range events {
		if ev.Output == nil {
			continue
		}
		var path string
		if ev.NodeInfo != nil {
			path = ev.NodeInfo.Path
		}
		paths = append(paths, path)
	}
	return paths
}

// parentTerminalOutput returns the Output of the last event
// stamped with parentPath.
// outputForAtPath returns NodeInfo.OutputFor of the event at nodePath.
func outputForAtPath(events []*session.Event, nodePath string) []string {
	for _, ev := range slices.Backward(events) {
		if ev.NodeInfo != nil && ev.NodeInfo.Path == nodePath {
			return ev.NodeInfo.OutputFor
		}
	}
	return nil
}

// derivedOutputAtPath returns the output the event at nodePath carries,
// via childEventOutput (explicit Output or MessageAsOutput-derived).
func derivedOutputAtPath(events []*session.Event, nodePath string) (any, bool) {
	for _, ev := range slices.Backward(events) {
		if ev.NodeInfo != nil && ev.NodeInfo.Path == nodePath {
			return childEventOutput(ev)
		}
	}
	return nil, false
}

func parentTerminalOutput(t *testing.T, events []*session.Event, parentPath string) any {
	t.Helper()
	for _, ev := range slices.Backward(events) {
		if ev.NodeInfo != nil && ev.NodeInfo.Path == parentPath {
			return ev.Output
		}
	}
	t.Fatalf("no event with NodeInfo.Path == %q found among %d events", parentPath, len(events))
	return nil
}

// countingStubNode is a stubNode that counts Run invocations so
// cache-hit tests can assert the child was not re-executed.
type countingStubNode struct {
	*stubNode
	mu    sync.Mutex
	calls int
}

func newCountingStubNode(name string, out any) *countingStubNode {
	return &countingStubNode{stubNode: newStubNode(name, out)}
}

func (n *countingStubNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	n.mu.Lock()
	n.calls++
	n.mu.Unlock()
	return n.stubNode.Run(ctx, input)
}

func (n *countingStubNode) runCount() int {
	n.mu.Lock()
	defer n.mu.Unlock()
	return n.calls
}

// TestRunNode_ConcurrentChildren_NoRace runs several children from
// separate goroutines (the WithUseSubBranch pattern). They all emit
// through one shared yield, so without serialization this races the
// range-over-func loop state and panics the iterator. A start gate
// releases the goroutines together to maximize the overlap. Each
// goroutine recovers its panic so the failure is reported even without
// -race; -race is the reliable signal.
func TestRunNode_ConcurrentChildren_NoRace(t *testing.T) {
	const n = 8

	var (
		mu     sync.Mutex
		panics []any
	)
	errs := make([]error, n)

	orch := NewDynamicNode[string, string](
		"orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			start := make(chan struct{})
			var wg sync.WaitGroup
			for i := range n {
				// Distinct run-id per goroutine so every child actually
				// runs and the only shared mutable state is the parent
				// yield path; a shared run-id would collapse the goroutines
				// into one execution.
				child := newStubNode("child", "out")
				wg.Go(func() {
					defer func() {
						if r := recover(); r != nil {
							mu.Lock()
							panics = append(panics, r)
							mu.Unlock()
						}
					}()
					<-start
					_, errs[i] = RunNode[string](ctx, child, nil,
						WithUseSubBranch(), WithRunID("c"+strconv.Itoa(i)))
				})
			}
			close(start)
			wg.Wait()
			return "done", errors.Join(errs...)
		},
		NodeConfig{},
	)

	events, err := drainDynamicWithErr(t, orch, "")

	mu.Lock()
	gotPanics := append([]any(nil), panics...)
	mu.Unlock()
	if len(gotPanics) > 0 {
		t.Fatalf("%d recovered panic(s) from concurrent children sharing one yield; first: %v",
			len(gotPanics), gotPanics[0])
	}
	if err != nil {
		t.Fatalf("orchestrator error: %v", err)
	}

	// n child outputs forwarded up + the parent's own terminal output.
	outputs := 0
	for _, ev := range events {
		if ev.Output != nil {
			outputs++
		}
	}
	if want := n + 1; outputs != want {
		t.Errorf("output-bearing events = %d, want %d", outputs, want)
	}
}

// waitForOutputNode has WaitForOutput=true and emits a state-only event
// (no Output), modeling an LlmAgent task/chat node that has not yet
// produced its final output.
type waitForOutputNode struct{ BaseNode }

func newWaitForOutputNode(name string) *waitForOutputNode {
	return &waitForOutputNode{BaseNode: NewBaseNode(name, "", NodeConfig{WaitForOutput: new(true)})}
}

func (n *waitForOutputNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		yield(&session.Event{}, nil) // state-only: no Output, no RequestedInput
	}
}

// waitForOutputWithValueNode has WaitForOutput=true and does emit an
// Output, so RunNode must complete it normally.
type waitForOutputWithValueNode struct {
	BaseNode
	out any
}

func newWaitForOutputWithValueNode(name string, out any) *waitForOutputWithValueNode {
	return &waitForOutputWithValueNode{
		BaseNode: NewBaseNode(name, "", NodeConfig{WaitForOutput: new(true)}),
		out:      out,
	}
}

func (n *waitForOutputWithValueNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] {
	out := n.out
	return func(yield func(*session.Event, error) bool) {
		yield(&session.Event{Output: out}, nil)
	}
}

// TestRunNode_DynamicChildRecoversOwnContext is an end-to-end check that a
// child of a dynamic-node activation can recover its own agent.Context — the
// path runnable tools rely on to reach the sub-scheduler from the context.
func TestRunNode_DynamicChildRecoversOwnContext(t *testing.T) {
	var captured agent.Context

	inner := newFnNode("inner", func(ctx agent.Context) (any, error) {
		captured = ctx
		return "ok", nil
	})

	orchestrator := NewDynamicNode[string, string]("orch",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			return RunNode[string](ctx, inner, nil)
		},
		NodeConfig{},
	)

	if _, err := drainDynamicWithErr(t, orchestrator, ""); err != nil {
		t.Fatalf("orchestrator error: %v", err)
	}
	if captured == nil {
		t.Fatal("inner did not recover any agent.Context")
	}
}

// fnNode adapts a func(agent.Context) callback into a Node that emits
// a single Output event on success.
type fnNode struct {
	BaseNode
	fn func(agent.Context) (any, error)
}

func newFnNode(name string, fn func(agent.Context) (any, error)) *fnNode {
	return &fnNode{
		BaseNode: NewBaseNode(name, "", NodeConfig{}),
		fn:       fn,
	}
}

func (n *fnNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		out, err := n.fn(ctx)
		if err != nil {
			yield(nil, err)
			return
		}
		yield(&session.Event{Output: out}, nil)
	}
}
