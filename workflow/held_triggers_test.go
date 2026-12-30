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
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

func userInterruptReply(invID, interruptID string, payload any) *session.Event {
	ev := &session.Event{
		InvocationID: invID,
		Author:       "user",
	}
	ev.LLMResponse.Content = &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{
			{
				FunctionResponse: &genai.FunctionResponse{
					ID:       interruptID,
					Name:     WorkflowInputFunctionCallName,
					Response: map[string]any{"result": payload},
				},
			},
		},
	}
	return ev
}

func collectInterruptIDs(events []*session.Event) []string {
	var ids []string
	for _, ev := range events {
		if ev == nil {
			continue
		}
		for _, id := range ev.LongRunningToolIDs {
			if id != "" {
				ids = append(ids, id)
			}
		}
	}
	return ids
}

// TestWorkflow_ParallelNodesTriggerSameHITLNode ports adk-python's
// test_parallel_nodes_trigger_same_hitl_node acceptance test across both
// arrival orders (second trigger arrives while the HITL node is already
// paused, vs. while it is still running before pausing) and both resume modes
// (re-entry and handoff).
func TestWorkflow_ParallelNodesTriggerSameHITLNode(t *testing.T) {
	for _, tc := range []struct {
		name               string
		rerunOnResume      bool
		deferWhileRunning  bool
		wantNoInputInMeta  bool
		secretInputPayload string
	}{
		{
			name:               "reentry_arrives_while_waiting",
			rerunOnResume:      true,
			deferWhileRunning:  false,
			wantNoInputInMeta:  true,
			secretInputPayload: "secret-B-payload",
		},
		{
			name:               "reentry_arrives_while_running",
			rerunOnResume:      true,
			deferWhileRunning:  true,
			wantNoInputInMeta:  true,
			secretInputPayload: "secret-B-payload",
		},
		{
			name:               "handoff_arrives_while_waiting",
			rerunOnResume:      false,
			deferWhileRunning:  false,
			wantNoInputInMeta:  true,
			secretInputPayload: "secret-B-payload",
		},
		{
			name:               "handoff_arrives_while_running",
			rerunOnResume:      false,
			deferWhileRunning:  true,
			wantNoInputInMeta:  true,
			secretInputPayload: "secret-B-payload",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				releaseB := make(chan struct{})
				aRunning := make(chan struct{})
				releaseC := make(chan struct{})

				var mu sync.Mutex
				var seenInputs []string
				var downstreamSeen []any

				rerun := tc.rerunOnResume
				var c Node
				if tc.rerunOnResume {
					c = NewDynamicNode("c", func(ctx agent.Context, in any, emit func(*session.Event) error) (any, error) {
						s := fmt.Sprintf("%v", in)
						mu.Lock()
						seenInputs = append(seenInputs, s)
						mu.Unlock()
						if _, resumed := ctx.ResumedInput("ask-A"); tc.deferWhileRunning && s == "A" && !resumed {
							close(aRunning)
							<-releaseC
						}
						ans, err := ResumeOrRequestInput(ctx, emit, session.RequestInput{
							InterruptID: "ask-" + s,
							Message:     "approve " + s,
						})
						if err != nil {
							return nil, err
						}
						return fmt.Sprintf("resolved(%s=%v)", s, ans), nil
					}, NodeConfig{RerunOnResume: &rerun})
				} else {
					c = newHitlNode("c", func(ctx agent.Context, in any, yield func(*session.Event, error) bool) {
						s := fmt.Sprintf("%v", in)
						mu.Lock()
						seenInputs = append(seenInputs, s)
						mu.Unlock()
						if tc.deferWhileRunning && s == "A" {
							close(aRunning)
							<-releaseC
						}
						yield(NewRequestInputEvent(ctx, session.RequestInput{
							InterruptID: "ask-" + s,
							Message:     "approve " + s,
						}), nil)
					})
					c.(*hitlNode).BaseNode = NewBaseNode("c", "", NodeConfig{RerunOnResume: &rerun})
				}

				a := newTrackedNode("a", NodeConfig{}, fixedOutput("A", "go"))
				b := newTrackedNode("b", NodeConfig{}, fixedOutput(tc.secretInputPayload, "go"))
				if tc.deferWhileRunning {
					b.gateFor = gateFirstCall(aRunning)
				} else {
					b.gateFor = gateFirstCall(releaseB)
				}
				d := NewDynamicNode("d", func(_ agent.Context, in any, _ func(*session.Event) error) (any, error) {
					mu.Lock()
					downstreamSeen = append(downstreamSeen, in)
					mu.Unlock()
					return in, nil
				}, NodeConfig{})

				w, err := New("wf", []Edge{
					{From: Start, To: a},
					{From: Start, To: b},
					{From: a, To: c, Route: StringRoute("go")},
					{From: b, To: c, Route: StringRoute("go")},
					{From: c, To: d},
				})
				if err != nil {
					t.Fatalf("workflow.New: %v", err)
				}

				const invID = "inv-1"
				var history sliceEvents
				var turn1 []*session.Event
				done := make(chan struct{})
				go func() {
					defer close(done)
					ctx := newSeededMockCtx(t)
					for ev, err := range w.Run(ctx) {
						if err != nil {
							t.Errorf("turn 1 error: %v", err)
						}
						if ev != nil {
							ev.InvocationID = invID
							turn1 = append(turn1, ev)
							history = append(history, ev)
						}
					}
				}()

				synctest.Wait()
				if tc.deferWhileRunning {
					// c("A") is parked before pausing; b has already finished and
					// deferred its activation behind running c("A"). Now let c("A") pause.
					close(releaseC)
				} else {
					// c("A") is already WAITING; now let b complete and trigger c.
					close(releaseB)
				}
				<-done

				// Verify only ask-A was raised in Turn 1 (ask-secret-B-payload was held).
				if diff := cmp.Diff([]string{"ask-A"}, collectInterruptIDs(turn1)); diff != "" {
					t.Fatalf("turn 1 interrupts mismatch (-want +got):\n%s", diff)
				}

				// Verify no held-trigger event leaked the raw input payload in CustomMetadata.
				if tc.wantNoInputInMeta {
					for _, ev := range turn1 {
						for k, v := range ev.CustomMetadata {
							if strings.Contains(fmt.Sprintf("%v", v), tc.secretInputPayload) {
								t.Fatalf("CustomMetadata[%q] leaked raw input payload %q", k, tc.secretInputPayload)
							}
						}
					}
				}

				// Turn 2: answer ask-A via session history + ReconstructRunState + Resume.
				history = append(history, userInterruptReply(invID, "ask-A", "ok-A"))
				state, err := w.ReconstructRunState(fakeSession{events: history}, invID)
				if err != nil {
					t.Fatalf("ReconstructRunState turn 2: %v", err)
				}
				var turn2 []*session.Event
				for ev, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{"ask-A": "ok-A"}) {
					if err != nil {
						t.Fatalf("Resume turn 2: %v", err)
					}
					if ev != nil {
						ev.InvocationID = invID
						turn2 = append(turn2, ev)
						history = append(history, ev)
					}
				}
				// Now c("secret-B-payload") should have been released and asked its question.
				if diff := cmp.Diff([]string{"ask-" + tc.secretInputPayload}, collectInterruptIDs(turn2)); diff != "" {
					t.Fatalf("turn 2 interrupts mismatch (-want +got):\n%s", diff)
				}

				// Turn 3: answer ask-secret-B-payload.
				history = append(history, userInterruptReply(invID, "ask-"+tc.secretInputPayload, "ok-B"))
				state, err = w.ReconstructRunState(fakeSession{events: history}, invID)
				if err != nil {
					t.Fatalf("ReconstructRunState turn 3: %v", err)
				}
				var turn3 []*session.Event
				for ev, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{"ask-" + tc.secretInputPayload: "ok-B"}) {
					if err != nil {
						t.Fatalf("Resume turn 3: %v", err)
					}
					if ev != nil {
						ev.InvocationID = invID
						turn3 = append(turn3, ev)
						history = append(history, ev)
					}
				}
				if got := collectInterruptIDs(turn3); len(got) != 0 {
					t.Fatalf("turn 3 raised unexpected interrupts: %v", got)
				}

				var wantDownstream []any
				if tc.rerunOnResume {
					wantDownstream = []any{
						"resolved(A=ok-A)",
						fmt.Sprintf("resolved(%s=ok-B)", tc.secretInputPayload),
					}
				} else {
					wantDownstream = []any{"ok-A", "ok-B"}
				}
				if diff := cmp.Diff(wantDownstream, downstreamSeen); diff != "" {
					t.Fatalf("downstream outputs mismatch (-want +got):\n%s", diff)
				}

				// Turn 4: duplicate resume of ask-secret-B-payload must be a no-op (ErrNothingToResume).
				history = append(history, userInterruptReply(invID, "ask-"+tc.secretInputPayload, "ok-B"))
				state, err = w.ReconstructRunState(fakeSession{events: history}, invID)
				if err != nil {
					t.Fatalf("ReconstructRunState turn 4: %v", err)
				}
				var dupErr error
				for _, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{"ask-" + tc.secretInputPayload: "ok-B"}) {
					if err != nil {
						dupErr = err
					}
				}
				if !errors.Is(dupErr, ErrNothingToResume) {
					t.Fatalf("duplicate resume error = %v, want ErrNothingToResume", dupErr)
				}
			})
		})
	}
}

// TestWorkflow_HeldTriggers_MultipleQueuedInFIFOOrder verifies that three
// parallel predecessors triggering the same HITL node release in strict
// arrival order across three resume turns, without running any trigger twice.
func TestWorkflow_HeldTriggers_MultipleQueuedInFIFOOrder(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		releaseB := make(chan struct{})
		releaseD := make(chan struct{})

		c := NewDynamicNode("c", func(ctx agent.Context, in any, emit func(*session.Event) error) (any, error) {
			s := fmt.Sprintf("%v", in)
			return ResumeOrRequestInput(ctx, emit, session.RequestInput{
				InterruptID: "q-" + s,
				Message:     "answer " + s,
			})
		}, NodeConfig{})
		a := newTrackedNode("a", NodeConfig{}, fixedOutput("A", "go"))
		b := newTrackedNode("b", NodeConfig{}, fixedOutput("B", "go"))
		b.gateFor = gateFirstCall(releaseB)
		d := newTrackedNode("d", NodeConfig{}, fixedOutput("D", "go"))
		d.gateFor = gateFirstCall(releaseD)

		w, err := New("fifo", []Edge{
			{From: Start, To: a},
			{From: Start, To: b},
			{From: Start, To: d},
			{From: a, To: c, Route: StringRoute("go")},
			{From: b, To: c, Route: StringRoute("go")},
			{From: d, To: c, Route: StringRoute("go")},
		})
		if err != nil {
			t.Fatalf("New: %v", err)
		}

		const invID = "inv-fifo"
		var history sliceEvents
		var turn1 []*session.Event
		done := make(chan struct{})
		go func() {
			defer close(done)
			for ev, err := range w.Run(newSeededMockCtx(t)) {
				if err != nil {
					t.Errorf("turn 1 error: %v", err)
				}
				if ev != nil {
					ev.InvocationID = invID
					turn1 = append(turn1, ev)
					history = append(history, ev)
				}
			}
		}()

		synctest.Wait() // a finished, c("A") paused; b and d parked
		close(releaseB)
		synctest.Wait() // b finished and queued behind c("A")
		close(releaseD)
		<-done // d finished and queued behind b

		if diff := cmp.Diff([]string{"q-A"}, collectInterruptIDs(turn1)); diff != "" {
			t.Fatalf("turn 1 interrupts mismatch (-want +got):\n%s", diff)
		}

		// Resume q-A -> q-B asked; resume q-B -> q-D asked; resume q-D -> done.
		steps := []struct {
			answerID   string
			answerVal  string
			wantNextID []string
		}{
			{answerID: "q-A", answerVal: "ans-A", wantNextID: []string{"q-B"}},
			{answerID: "q-B", answerVal: "ans-B", wantNextID: []string{"q-D"}},
			{answerID: "q-D", answerVal: "ans-D", wantNextID: nil},
		}
		for idx, step := range steps {
			history = append(history, userInterruptReply(invID, step.answerID, step.answerVal))
			state, err := w.ReconstructRunState(fakeSession{events: history}, invID)
			if err != nil {
				t.Fatalf("step %d ReconstructRunState: %v", idx, err)
			}
			var turnEvents []*session.Event
			for ev, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{step.answerID: step.answerVal}) {
				if err != nil {
					t.Fatalf("step %d Resume: %v", idx, err)
				}
				if ev != nil {
					ev.InvocationID = invID
					turnEvents = append(turnEvents, ev)
					history = append(history, ev)
				}
			}
			if diff := cmp.Diff(step.wantNextID, collectInterruptIDs(turnEvents)); diff != "" {
				t.Fatalf("step %d interrupts mismatch (-want +got):\n%s", idx, diff)
			}
		}
	})
}

// TestWorkflow_HeldTriggers_UnrelatedSiblingResumedWhileHeld verifies that
// resuming an unrelated sibling node while c is still waiting on its interrupt
// keeps c's held trigger queued without emitting duplicate held-trigger records
// or releasing it early.
func TestWorkflow_HeldTriggers_UnrelatedSiblingResumedWhileHeld(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		releaseB := make(chan struct{})
		var cCalls atomic.Int32

		x := NewDynamicNode("x", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
			if _, err := ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "ask-X", Message: "x"}); err != nil {
				return nil, err
			}
			return nil, nil
		}, NodeConfig{})
		c := NewDynamicNode("c", func(ctx agent.Context, in any, emit func(*session.Event) error) (any, error) {
			cCalls.Add(1)
			s := fmt.Sprintf("%v", in)
			return ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "ask-" + s, Message: s})
		}, NodeConfig{})
		a := newTrackedNode("a", NodeConfig{}, fixedOutput("A", "go"))
		b := newTrackedNode("b", NodeConfig{}, fixedOutput("B", "go"))
		b.gateFor = gateFirstCall(releaseB)

		w, err := New("sibling", []Edge{
			{From: Start, To: x},
			{From: Start, To: a},
			{From: Start, To: b},
			{From: a, To: c, Route: StringRoute("go")},
			{From: b, To: c, Route: StringRoute("go")},
		})
		if err != nil {
			t.Fatalf("New: %v", err)
		}

		const invID = "inv-sib"
		var history sliceEvents
		done := make(chan struct{})
		go func() {
			defer close(done)
			for ev, err := range w.Run(newSeededMockCtx(t)) {
				if err != nil {
					t.Errorf("turn 1 error: %v", err)
				}
				if ev != nil {
					ev.InvocationID = invID
					history = append(history, ev)
				}
			}
		}()
		synctest.Wait()
		close(releaseB)
		<-done

		// Turn 2: answer ONLY ask-X; c stays paused and b stays held (no duplicate record).
		history = append(history, userInterruptReply(invID, "ask-X", "ok-X"))
		state, err := w.ReconstructRunState(fakeSession{events: history}, invID)
		if err != nil {
			t.Fatalf("ReconstructRunState turn 2: %v", err)
		}
		var turn2 []*session.Event
		for ev, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{"ask-X": "ok-X"}) {
			if err != nil {
				t.Fatalf("Resume turn 2: %v", err)
			}
			if ev != nil {
				ev.InvocationID = invID
				turn2 = append(turn2, ev)
				history = append(history, ev)
			}
		}
		for _, ev := range turn2 {
			if _, ok := deferredTriggerFrom(ev, "sibling"); ok {
				t.Fatalf("turn 2 emitted duplicate held-trigger record for already-persisted trigger")
			}
		}
		if got := collectInterruptIDs(turn2); len(got) != 0 {
			t.Fatalf("turn 2 raised unexpected interrupts: %v", got)
		}

		// Turn 3: answer ask-A -> releases b once -> asks ask-B.
		history = append(history, userInterruptReply(invID, "ask-A", "ok-A"))
		state, err = w.ReconstructRunState(fakeSession{events: history}, invID)
		if err != nil {
			t.Fatalf("ReconstructRunState turn 3: %v", err)
		}
		var turn3 []*session.Event
		for ev, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{"ask-A": "ok-A"}) {
			if err != nil {
				t.Fatalf("Resume turn 3: %v", err)
			}
			if ev != nil {
				ev.InvocationID = invID
				turn3 = append(turn3, ev)
				history = append(history, ev)
			}
		}
		if diff := cmp.Diff([]string{"ask-B"}, collectInterruptIDs(turn3)); diff != "" {
			t.Fatalf("turn 3 interrupts mismatch (-want +got):\n%s", diff)
		}

		// Turn 4: answer ask-B -> completes cleanly with no second release of b.
		history = append(history, userInterruptReply(invID, "ask-B", "ok-B"))
		state, err = w.ReconstructRunState(fakeSession{events: history}, invID)
		if err != nil {
			t.Fatalf("ReconstructRunState turn 4: %v", err)
		}
		var turn4 []*session.Event
		for ev, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{"ask-B": "ok-B"}) {
			if err != nil {
				t.Fatalf("Resume turn 4: %v", err)
			}
			if ev != nil {
				ev.InvocationID = invID
				turn4 = append(turn4, ev)
				history = append(history, ev)
			}
		}
		if got := collectInterruptIDs(turn4); len(got) != 0 {
			t.Fatalf("turn 4 raised unexpected interrupts: %v", got)
		}
	})
}

// TestWorkflow_HeldTriggers_PartialResumeKeepsTriggerHeld verifies that when a
// re-entry node asks two interrupts in one activation, answering only the first
// re-pauses the node on the second interrupt and keeps its held trigger queued
// until the first activation finishes.
func TestWorkflow_HeldTriggers_PartialResumeKeepsTriggerHeld(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		releaseB := make(chan struct{})
		rerun := true
		c := NewDynamicNode("c", func(ctx agent.Context, in any, emit func(*session.Event) error) (any, error) {
			s := fmt.Sprintf("%v", in)
			r1, err := ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: s + "-1", Message: "first"})
			if err != nil {
				return nil, err
			}
			r2, err := ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: s + "-2", Message: "second"})
			if err != nil {
				return nil, err
			}
			return fmt.Sprintf("%s:%v:%v", s, r1, r2), nil
		}, NodeConfig{RerunOnResume: &rerun})
		a := newTrackedNode("a", NodeConfig{}, fixedOutput("A", "go"))
		b := newTrackedNode("b", NodeConfig{}, fixedOutput("B", "go"))
		b.gateFor = gateFirstCall(releaseB)

		w, err := New("partial", []Edge{
			{From: Start, To: a},
			{From: Start, To: b},
			{From: a, To: c, Route: StringRoute("go")},
			{From: b, To: c, Route: StringRoute("go")},
		})
		if err != nil {
			t.Fatalf("New: %v", err)
		}

		const invID = "inv-partial"
		var history sliceEvents
		done := make(chan struct{})
		go func() {
			defer close(done)
			for ev, err := range w.Run(newSeededMockCtx(t)) {
				if err != nil {
					t.Errorf("turn 1 error: %v", err)
				}
				if ev != nil {
					ev.InvocationID = invID
					history = append(history, ev)
				}
			}
		}()
		synctest.Wait()
		close(releaseB)
		<-done

		// Turn 2: answer A-1 -> c("A") re-pauses on A-2; B must stay held.
		history = append(history, userInterruptReply(invID, "A-1", "v1"))
		state, err := w.ReconstructRunState(fakeSession{events: history}, invID)
		if err != nil {
			t.Fatalf("ReconstructRunState turn 2: %v", err)
		}
		var turn2 []*session.Event
		for ev, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{"A-1": "v1"}) {
			if err != nil {
				t.Fatalf("Resume turn 2: %v", err)
			}
			if ev != nil {
				ev.InvocationID = invID
				turn2 = append(turn2, ev)
				history = append(history, ev)
			}
		}
		if diff := cmp.Diff([]string{"A-2"}, collectInterruptIDs(turn2)); diff != "" {
			t.Fatalf("turn 2 interrupts mismatch (-want +got):\n%s", diff)
		}

		// Turn 3: answer A-2 -> c("A") completes -> held B releases and asks B-1.
		history = append(history, userInterruptReply(invID, "A-2", "v2"))
		state, err = w.ReconstructRunState(fakeSession{events: history}, invID)
		if err != nil {
			t.Fatalf("ReconstructRunState turn 3: %v", err)
		}
		var turn3 []*session.Event
		for ev, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{"A-2": "v2"}) {
			if err != nil {
				t.Fatalf("Resume turn 3: %v", err)
			}
			if ev != nil {
				ev.InvocationID = invID
				turn3 = append(turn3, ev)
				history = append(history, ev)
			}
		}
		if diff := cmp.Diff([]string{"B-1"}, collectInterruptIDs(turn3)); diff != "" {
			t.Fatalf("turn 3 interrupts mismatch (-want +got):\n%s", diff)
		}
	})
}

// TestWorkflow_HeldTriggers_LoopPreservesOriginalTriggerInput verifies that if
// a predecessor triggers a paused HITL node and later runs again in a loop with
// a new output, the held trigger still receives the output that triggered it.
func TestWorkflow_HeldTriggers_LoopPreservesOriginalTriggerInput(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		releaseB := make(chan struct{})
		var bRuns atomic.Int32

		c := NewDynamicNode("c", func(ctx agent.Context, in any, emit func(*session.Event) error) (any, error) {
			s := fmt.Sprintf("%v", in)
			return ResumeOrRequestInput(ctx, emit, session.RequestInput{
				InterruptID: "ask-" + s,
				Message:     s,
			})
		}, NodeConfig{})
		a := newTrackedNode("a", NodeConfig{}, fixedOutput("A"))
		b := newTrackedNode("b", NodeConfig{}, func(any) (any, []string, error) {
			if bRuns.Add(1) == 1 {
				return "B-first", []string{"to_c", "loop"}, nil
			}
			return "B-second", nil, nil
		})
		b.gateFor = gateFirstCall(releaseB)

		w, err := New("loop", []Edge{
			{From: Start, To: a},
			{From: Start, To: b},
			{From: a, To: c},
			{From: b, To: c, Route: StringRoute("to_c")},
			{From: b, To: b, Route: StringRoute("loop")},
		})
		if err != nil {
			t.Fatalf("New: %v", err)
		}

		const invID = "inv-loop"
		var history sliceEvents
		done := make(chan struct{})
		go func() {
			defer close(done)
			for ev, err := range w.Run(newSeededMockCtx(t)) {
				if err != nil {
					t.Errorf("turn 1 error: %v", err)
				}
				if ev != nil {
					ev.InvocationID = invID
					history = append(history, ev)
				}
			}
		}()
		synctest.Wait()
		close(releaseB)
		<-done

		// b ran twice ("B-first" triggered c, then "B-second" overwrote b's latest output).
		if got := bRuns.Load(); got != 2 {
			t.Fatalf("b ran %d times, want 2", got)
		}

		// Turn 2: answer ask-A -> held trigger from b must get "B-first", NOT "B-second"!
		history = append(history, userInterruptReply(invID, "ask-A", "ok-A"))
		state, err := w.ReconstructRunState(fakeSession{events: history}, invID)
		if err != nil {
			t.Fatalf("ReconstructRunState turn 2: %v", err)
		}
		var turn2 []*session.Event
		for ev, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{"ask-A": "ok-A"}) {
			if err != nil {
				t.Fatalf("Resume turn 2: %v", err)
			}
			if ev != nil {
				ev.InvocationID = invID
				turn2 = append(turn2, ev)
				history = append(history, ev)
			}
		}
		if diff := cmp.Diff([]string{"ask-B-first"}, collectInterruptIDs(turn2)); diff != "" {
			t.Fatalf("turn 2 interrupts mismatch (-want +got):\n%s", diff)
		}
	})
}

// TestWorkflow_HeldTriggers_DynamicChildInterrupt verifies held triggers work
// when the paused node is a DynamicNode whose interrupt is raised by a child
// invoked via RunNode.
func TestWorkflow_HeldTriggers_DynamicChildInterrupt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		releaseB := make(chan struct{})
		child := NewDynamicNode("child", func(ctx agent.Context, in any, emit func(*session.Event) error) (any, error) {
			s := fmt.Sprintf("%v", in)
			return ResumeOrRequestInput(ctx, emit, session.RequestInput{
				InterruptID: "child-" + s,
				Message:     s,
			})
		}, NodeConfig{})
		parent := NewDynamicNode("parent", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
			return RunNode[any](ctx, child, in)
		}, NodeConfig{})
		a := newTrackedNode("a", NodeConfig{}, fixedOutput("A", "go"))
		b := newTrackedNode("b", NodeConfig{}, fixedOutput("B", "go"))
		b.gateFor = gateFirstCall(releaseB)

		w, err := New("dyn", []Edge{
			{From: Start, To: a},
			{From: Start, To: b},
			{From: a, To: parent, Route: StringRoute("go")},
			{From: b, To: parent, Route: StringRoute("go")},
		})
		if err != nil {
			t.Fatalf("New: %v", err)
		}

		const invID = "inv-dyn"
		var history sliceEvents
		var turn1 []*session.Event
		done := make(chan struct{})
		go func() {
			defer close(done)
			for ev, err := range w.Run(newSeededMockCtx(t)) {
				if err != nil {
					t.Errorf("turn 1 error: %v", err)
				}
				if ev != nil {
					ev.InvocationID = invID
					turn1 = append(turn1, ev)
					history = append(history, ev)
				}
			}
		}()
		synctest.Wait()
		close(releaseB)
		<-done

		if diff := cmp.Diff([]string{"child-A"}, collectInterruptIDs(turn1)); diff != "" {
			t.Fatalf("turn 1 interrupts mismatch (-want +got):\n%s", diff)
		}

		history = append(history, userInterruptReply(invID, "child-A", "ok-A"))
		state, err := w.ReconstructRunState(fakeSession{events: history}, invID)
		if err != nil {
			t.Fatalf("ReconstructRunState turn 2: %v", err)
		}
		var turn2 []*session.Event
		for ev, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{"child-A": "ok-A"}) {
			if err != nil {
				t.Fatalf("Resume turn 2: %v", err)
			}
			if ev != nil {
				ev.InvocationID = invID
				turn2 = append(turn2, ev)
				history = append(history, ev)
			}
		}
		if diff := cmp.Diff([]string{"child-B"}, collectInterruptIDs(turn2)); diff != "" {
			t.Fatalf("turn 2 interrupts mismatch (-want +got):\n%s", diff)
		}

		history = append(history, userInterruptReply(invID, "child-B", "ok-B"))
		state, err = w.ReconstructRunState(fakeSession{events: history}, invID)
		if err != nil {
			t.Fatalf("ReconstructRunState turn 3: %v", err)
		}
		var turn3 []*session.Event
		for ev, err := range w.Resume(agent.NewContext(newSeededMockCtx(t)), state, map[string]any{"child-B": "ok-B"}) {
			if err != nil {
				t.Fatalf("Resume turn 3: %v", err)
			}
			if ev != nil {
				ev.InvocationID = invID
				turn3 = append(turn3, ev)
				history = append(history, ev)
			}
		}
		if got := collectInterruptIDs(turn3); len(got) != 0 {
			t.Fatalf("turn 3 raised unexpected interrupts: %v", got)
		}
	})
}

// TestWorkflow_HeldTriggers_JoinNodeWaitForOutputNotBlocked ensures that a
// JoinNode parked in NodeWaiting without interrupts is NOT treated as busy
// by isWaitingOnInterrupt and still accepts all predecessor triggers.
func TestWorkflow_HeldTriggers_JoinNodeWaitForOutputNotBlocked(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		releaseB := make(chan struct{})
		a := newTrackedNode("a", NodeConfig{}, fixedOutput("A"))
		b := newTrackedNode("b", NodeConfig{}, fixedOutput("B"))
		b.gateFor = gateFirstCall(releaseB)
		join := NewJoinNode("join")

		w, err := New("join-wf", []Edge{
			{From: Start, To: a},
			{From: Start, To: b},
			{From: a, To: join},
			{From: b, To: join},
		})
		if err != nil {
			t.Fatalf("New: %v", err)
		}

		var got any
		done := make(chan struct{})
		go func() {
			defer close(done)
			for ev, err := range w.Run(newSeededMockCtx(t)) {
				if err != nil {
					t.Errorf("workflow error: %v", err)
				}
				if ev != nil && ev.Output != nil {
					got = ev.Output
				}
			}
		}()
		synctest.Wait() // a ran and parked join in NodeWaiting (no interrupts)
		close(releaseB)
		<-done

		want := map[string]any{"a": "A", "b": "B"}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatalf("join output mismatch (-want +got):\n%s", diff)
		}
	})
}
