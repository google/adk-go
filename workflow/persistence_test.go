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
	"errors"
	"iter"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

// sliceEvents adapts a []*session.Event to session.Events for tests.
type sliceEvents []*session.Event

func (e sliceEvents) Len() int                { return len(e) }
func (e sliceEvents) At(i int) *session.Event { return e[i] }
func (e sliceEvents) All() iter.Seq[*session.Event] {
	return func(yield func(*session.Event) bool) {
		for _, ev := range e {
			if !yield(ev) {
				return
			}
		}
	}
}

func TestCollectNodeOutputs_Ownership(t *testing.T) {
	nodes := map[string]Node{"p": newDummyNode("p"), "q": newDummyNode("q")}
	for _, tc := range []struct {
		name         string
		path         string
		outputFor    []string
		partial      bool
		workflowName string
		basePath     *string
		want         map[string]any
	}{
		{name: "own", path: "root@1/p@1", want: map[string]any{"p": "result"}},
		{name: "discarded_child", path: "root@1/p@1/q@1", outputFor: []string{"root@1/p@1/q@1"}, want: map[string]any{}},
		{name: "delegated_child", path: "root@1/p@1/q@1", outputFor: []string{"root@1/p@1/q@1", "root@1/p@1"}, want: map[string]any{"p": "result"}},
		{name: "legacy_author", want: map[string]any{"p": "result"}},
		{name: "partial", path: "root@1/p@1", partial: true, want: map[string]any{}},
		{name: "same_workflow_and_node_name", path: "p@1/p@1", workflowName: "p", want: map[string]any{"p": "result"}},
		{name: "unprefixed_dynamic_child", path: "p@1/q@1", workflowName: "p", basePath: new(string), want: map[string]any{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ev := &session.Event{Author: "p", Output: "result", NodeInfo: &session.NodeInfo{Path: tc.path, OutputFor: tc.outputFor}}
			ev.Partial = tc.partial
			if tc.basePath != nil {
				ev.CustomMetadata = map[string]any{workflowBasePathPrefix + tc.workflowName: *tc.basePath}
			}
			outputs, _ := collectNodeOutputs(sliceEvents{ev}, nodes, "", tc.workflowName)
			if !reflect.DeepEqual(outputs, tc.want) {
				t.Fatal("output was attributed to the wrong graph node")
			}
		})
	}
}

func TestReconstructRunState_WorkflowNameMatchesNode(t *testing.T) {
	ask := NewDynamicNode("ask", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		return ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "approval", Message: "approve"})
	}, NodeConfig{})
	done := NewFunctionNode("done", func(agent.Context, any) (string, error) { return "result", nil }, NodeConfig{})
	wf, err := New("done", []Edge{{From: Start, To: ask}, {From: Start, To: done}})
	if err != nil {
		t.Fatal(err)
	}
	for _, prefixed := range []bool{false, true} {
		t.Run(map[bool]string{false: "RunNode", true: "Run"}[prefixed], func(t *testing.T) {
			ctx := newMockCtx(t)
			seq := wf.RunNode(agent.Promote(ctx), nil)
			if prefixed {
				seq = wf.Run(ctx)
			}
			var events sliceEvents
			for ev, err := range seq {
				if err != nil {
					t.Fatal(err)
				}
				events = append(events, ev)
			}
			state, err := wf.ReconstructRunState(fakeSession{events: events}, "")
			if err != nil {
				t.Fatal(err)
			}
			if nodeState(t, state, "ask").Status != NodeWaiting || nodeState(t, state, "done").Output != "result" {
				t.Fatal("workflow name shadowed a graph node's event ownership")
			}
		})
	}
}

func TestReconstructRunState_LatestOutcome(t *testing.T) {
	ask, sibling := newDummyNode("ask"), newDummyNode("sibling")
	wf, err := New("root", []Edge{{From: Start, To: ask}, {From: Start, To: sibling}})
	if err != nil {
		t.Fatal(err)
	}
	output := func() *session.Event {
		return &session.Event{Author: "sibling", Output: "result", Branch: "root.sibling"}
	}
	failure := func() *session.Event {
		ev := &session.Event{Author: "sibling", Branch: "root.sibling"}
		ev.ErrorCode = workflowNodeFailureCode
		return ev
	}
	completed := func() *session.Event {
		ev := &session.Event{Author: "sibling", Branch: "root.sibling"}
		ev.CustomMetadata = map[string]any{workflowNodeCompletedKey: true}
		return ev
	}
	for _, tc := range []struct {
		name   string
		events sliceEvents
		status NodeStatus
		output any
	}{
		{name: "output_then_failure", events: sliceEvents{output(), failure()}, status: NodeFailed},
		{name: "failure_then_result", events: sliceEvents{failure(), output()}, status: NodeCompleted, output: "result"},
		{name: "failure_then_nil_success", events: sliceEvents{failure(), completed()}, status: NodeCompleted},
		{name: "nil_success", events: sliceEvents{completed()}, status: NodeCompleted},
		{name: "later_nil_success_clears_old_output", events: sliceEvents{output(), completed()}, status: NodeCompleted},
	} {
		t.Run(tc.name, func(t *testing.T) {
			events := append(sliceEvents{&session.Event{Author: "ask", LongRunningToolIDs: []string{"approval"}}}, tc.events...)
			// Session services round-trip event metadata through JSON.
			data, err := json.Marshal(events)
			if err != nil {
				t.Fatal(err)
			}
			var stored sliceEvents
			if err := json.Unmarshal(data, &stored); err != nil {
				t.Fatal(err)
			}
			state, err := wf.ReconstructRunState(fakeSession{events: stored}, "")
			if err != nil {
				t.Fatal(err)
			}
			ns := nodeState(t, state, "sibling")
			if ns.Status != tc.status || ns.Output != tc.output || ns.Branch != "root.sibling" {
				t.Fatal("latest outcome was not reconstructed with its output and branch")
			}
			if tc.status == NodeFailed && state.completed["sibling"] {
				t.Fatal("failed node would suppress a later retry")
			}
		})
	}
}

func TestResume_ReconstructBeforeReply(t *testing.T) {
	for _, tc := range []struct {
		name        string
		directStart bool
		reenter     bool
		wantTrigger string
		wantOutput  string
		wantCalls   int32
	}{
		{name: "re-entry", reenter: true, wantTrigger: "prepare", wantOutput: "draft", wantCalls: 2},
		{name: "start_input", directStart: true, reenter: true, wantTrigger: Start.Name(), wantOutput: "seed", wantCalls: 2},
		{name: "handoff", wantOutput: "yes", wantCalls: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			ask := NewEmittingFunctionNode("ask", func(ctx agent.Context, input any, emit func(*session.Event) error) (any, error) {
				calls.Add(1)
				reply, err := ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "approval"})
				if err != nil {
					return nil, err
				}
				if reply != "yes" {
					t.Error("re-entry did not receive the reply")
				}
				return input, nil
			}, NodeConfig{RerunOnResume: &tc.reenter})
			edges := Chain(Start, ask)
			if !tc.directStart {
				edges = Chain(Start, constNode("prepare", "draft"), ask)
			}
			wf := mustNew(t, edges)
			ctx := newSeededMockCtx(t)
			// Run emits the pause, but the original user event belongs to the session.
			seed := &session.Event{Author: "user"}
			seed.Content = ctx.UserContent()
			events := append(sliceEvents{seed}, drain(t, wf.Run(ctx))...)

			// Restore before the reply arrives. Only Resume sees the reply.
			state, err := wf.ReconstructRunState(fakeSession{events: events}, "")
			if err != nil {
				t.Fatal(err)
			}
			ns := nodeState(t, state, "ask")
			if ns.Status != NodeWaiting || ns.TriggeredBy != tc.wantTrigger {
				t.Error("unexpected waiting state or trigger")
			}
			if tc.reenter && ns.Input != tc.wantOutput {
				t.Error("waiting node lost its original input before the reply")
			}
			drain(t, wf.Resume(agent.Promote(newMockCtx(t)), state, map[string]any{"approval": "yes"}))
			if got := calls.Load(); got != tc.wantCalls {
				t.Errorf("ask called %d times, want %d", got, tc.wantCalls)
			}
			if ns.Status != NodeCompleted || ns.Output != tc.wantOutput {
				t.Error("expected the original input on re-entry and the reply on handoff")
			}
		})
	}
}

func TestReconstructRunState_PreviouslyResumedReentry(t *testing.T) {
	c := NewFunctionNode("c", func(agent.Context, any) (string, error) { return "result", nil }, NodeConfig{RerunOnResume: new(true)})
	wf, err := New("root", []Edge{{From: Start, To: c}})
	if err != nil {
		t.Fatal(err)
	}
	raised := &session.Event{Author: "c", LongRunningToolIDs: []string{"approval"}}
	resolved := &session.Event{Author: "user"}
	resolved.Content = genai.NewContentFromFunctionResponse(WorkflowInputFunctionCallName, map[string]any{"response": "approved"}, genai.RoleUser)
	resolved.Content.Parts[0].FunctionResponse.ID = "approval"
	for _, outcome := range []string{"not_rerun_yet", "already_finished", "partial_result"} {
		t.Run(outcome, func(t *testing.T) {
			events := sliceEvents{raised, resolved}
			want := NodePending
			if outcome != "not_rerun_yet" {
				ev := &session.Event{Author: "c", Output: "result"}
				ev.Partial = outcome == "partial_result"
				events = append(events, ev)
				if !ev.Partial {
					want = NodeCompleted
				}
			}
			state, err := wf.ReconstructRunState(fakeSession{events: events}, "")
			if err != nil {
				t.Fatal(err)
			}
			if nodeState(t, state, "c").Status != want {
				t.Fatal("previously resolved interrupt changed the latest node outcome")
			}
		})
	}
}

// A re-entry node with several incoming edges must rerun with the input it
// ran with. The scheduler records that on the node's pause and failure events.
// History without the record resumes as it did before the record existed.
func TestReconstructRunState_RerunInputFromTrigger(t *testing.T) {
	a, b, c, p := newDummyNode("a"), newDummyNode("b"), newDummyNode("c"), newDummyNode("p")
	ask := NewFunctionNode("ask", func(agent.Context, any) (any, error) { return nil, nil }, NodeConfig{RerunOnResume: new(true)})
	// The events are stamped the way the scheduler stamps them: the node
	// path on every event, and on an output event the emitter's own path
	// in OutputFor too.
	nodeEvent := func(node string) *session.Event {
		return &session.Event{NodeInfo: &session.NodeInfo{Path: node + "@1"}}
	}
	finished := func(node, output string, routes ...string) *session.Event {
		ev := nodeEvent(node)
		ev.Output, ev.Routes = output, routes
		ev.NodeInfo.OutputFor = []string{ev.NodeInfo.Path}
		return ev
	}
	routed := func(node string, routes ...string) *session.Event {
		ev := nodeEvent(node)
		ev.Routes = routes
		return ev
	}
	failed := func(node string) *session.Event {
		ev := nodeEvent(node)
		ev.CustomMetadata = map[string]any{workflowNodeOutcomeKey: workflowNodeFailureOutcome}
		return ev
	}
	raised := func(node, id string) *session.Event {
		ev := nodeEvent(node)
		ev.LongRunningToolIDs = []string{id}
		return ev
	}
	answered := func(id string) *session.Event {
		ev := &session.Event{Author: "user"}
		ev.Content = genai.NewContentFromFunctionResponse(WorkflowInputFunctionCallName, map[string]any{"response": "approved"}, genai.RoleUser)
		ev.Content.Parts[0].FunctionResponse.ID = id
		return ev
	}
	nullReply := answered("choice")
	nullReply.Content.Parts[0].FunctionResponse.Response["response"] = nil
	quantity := raised("b", "quantity")
	quantity.RequestedInput = &session.RequestInput{InterruptID: "quantity", ResponseSchema: &jsonschema.Schema{Type: "integer"}}
	corrected := answered("quantity")
	corrected.Content.Parts[0].FunctionResponse.Response["response"] = 2
	// recorded adds the scheduler's trigger record for workflow "wf".
	recorded := func(ev *session.Event, from string) *session.Event {
		if ev.CustomMetadata == nil {
			ev.CustomMetadata = map[string]any{}
		}
		ev.CustomMetadata[workflowNodeTriggerPrefix+"wf"] = from
		return ev
	}
	// stored passes the event's metadata through JSON, as a database
	// session service does.
	stored := func(ev *session.Event) *session.Event {
		data, err := json.Marshal(ev.CustomMetadata)
		if err != nil {
			t.Fatal(err)
		}
		ev.CustomMetadata = nil
		if err := json.Unmarshal(data, &ev.CustomMetadata); err != nil {
			t.Fatal(err)
		}
		return ev
	}
	// routedElsewhere is the graph of the reported case: a comes first
	// among the edges into ask but routes around it through b.
	routedElsewhere := []Edge{
		{From: Start, To: a},
		{From: a, To: ask, Route: StringRoute("go")},
		{From: a, To: b, Route: StringRoute("skip")},
		{From: b, To: ask},
	}
	for _, tc := range []struct {
		name    string
		edges   []Edge
		history []*session.Event
		// pause is what ask itself recorded. By default it raised
		// "approval", recorded as triggered by b, and got the answer.
		pause       []*session.Event
		wantStatus  NodeStatus
		wantTrigger string
		wantInput   any
	}{
		{
			name:        "recorded_trigger",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip"), finished("b", "B")},
			wantTrigger: "b",
			wantInput:   "B",
		},
		{
			// b handed off a reply without emitting an output. Its later
			// visit must not change what ask received at the pause.
			name:        "handoff_before_record",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip"), raised("b", "choice"), answered("choice")},
			pause:       []*session.Event{recorded(raised("ask", "approval"), "b"), finished("b", "later")},
			wantStatus:  NodeWaiting,
			wantTrigger: "b",
			wantInput:   "approved",
		},
		{
			// A null reply is still an input when retrying a failed successor.
			name:        "null_handoff_before_failure",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip"), raised("b", "choice"), nullReply},
			pause:       []*session.Event{recorded(failed("ask"), "b")},
			wantStatus:  NodeFailed,
			wantTrigger: "b",
		},
		{
			// A later correction makes the final history valid, but cannot
			// supply an input that was invalid at the trigger.
			name:        "invalid_at_trigger",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip"), quantity, answered("quantity")},
			pause:       []*session.Event{recorded(raised("ask", "approval"), "b"), corrected, answered("approval")},
			wantTrigger: "a",
			wantInput:   "A",
		},
		{
			// An answered interrupt does not imply a handoff when another
			// interrupt is still open. Keep the missing-output fallback.
			name:        "incomplete_handoff",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip"), raised("b", "first"), raised("b", "second"), answered("first")},
			wantTrigger: "a",
			wantInput:   "A",
		},
		{
			name:        "waiting_before_direct_resume",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip"), finished("b", "B")},
			pause:       []*session.Event{recorded(raised("ask", "approval"), "b")},
			wantStatus:  NodeWaiting,
			wantTrigger: "b",
			wantInput:   "B",
		},
		{
			// a has output and is declared first, but ask was triggered
			// over its START edge and gets the workflow input.
			name: "recorded_start",
			edges: []Edge{
				{From: Start, To: a},
				{From: a, To: ask, Route: StringRoute("go")},
				{From: a, To: b, Route: StringRoute("skip")},
				{From: Start, To: ask},
			},
			history:     []*session.Event{finished("a", "A", "skip")},
			pause:       []*session.Event{recorded(raised("ask", "approval"), Start.Name()), answered("approval")},
			wantTrigger: Start.Name(),
			wantInput:   "seed",
		},
		{
			// b ran again after ask paused. ask gets the output b had
			// when ask recorded its pause, not b's latest one.
			name: "output_after_record",
			edges: []Edge{
				{From: Start, To: b},
				{From: b, To: ask},
				{From: ask, To: c, Route: StringRoute("again")},
				{From: c, To: b, Route: Default},
			},
			history:     []*session.Event{finished("b", "B1")},
			pause:       []*session.Event{recorded(raised("ask", "approval"), "b"), finished("b", "B2"), answered("approval")},
			wantTrigger: "b",
			wantInput:   "B1",
		},
		{
			// The recorded node has no output before the record, so the
			// input cannot be rebuilt and ask resumes the way history
			// without records does.
			name:        "recorded_node_without_output",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip")},
			wantTrigger: "a",
			wantInput:   "A",
		},
		{
			// The pause came from a dynamic child of ask. The scheduler
			// records ask's trigger on it as well.
			name:        "recorded_on_child_pause",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip"), finished("b", "B")},
			pause:       []*session.Event{recorded(raised("ask@1/child", "approval"), "b"), answered("approval")},
			wantTrigger: "b",
			wantInput:   "B",
		},
		{
			// Two interrupts and only one answered: ask reruns with the
			// answer it has and must get the same input again.
			name:        "partial_resume",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip"), finished("b", "B")},
			pause:       []*session.Event{recorded(raised("ask", "approval"), "b"), recorded(raised("ask", "second"), "b"), answered("approval")},
			wantTrigger: "b",
			wantInput:   "B",
		},
		{
			// The rerun after the answer failed. The failure record
			// carries the trigger for the retry.
			name:        "failed_after_answer",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip"), finished("b", "B")},
			pause:       []*session.Event{raised("ask", "approval"), answered("approval"), recorded(failed("ask"), "b")},
			wantStatus:  NodeFailed,
			wantTrigger: "b",
			wantInput:   "B",
		},
		{
			// A database session service returns the metadata as plain
			// JSON values.
			name:        "recorded_after_json_round_trip",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip"), finished("b", "B")},
			pause:       []*session.Event{stored(recorded(raised("ask", "approval"), "b")), answered("approval")},
			wantTrigger: "b",
			wantInput:   "B",
		},
		{
			// Only the latest pause counts. Here it has no record, so ask
			// resumes the way history without records does.
			name:    "latest_pause_without_record",
			edges:   routedElsewhere,
			history: []*session.Event{finished("a", "A", "skip"), finished("b", "B")},
			pause: []*session.Event{
				recorded(raised("ask", "first"), "b"), answered("first"), finished("ask", "done"),
				raised("ask", "approval"), answered("approval"),
			},
			wantTrigger: "a",
			wantInput:   "A",
		},
		{
			// An empty interrupt ID pauses nothing, so its event does not
			// replace the record of the real pause.
			name:    "empty_interrupt_id",
			edges:   routedElsewhere,
			history: []*session.Event{finished("a", "A", "skip"), finished("b", "B")},
			pause: []*session.Event{
				recorded(raised("ask", "approval"), "b"), raised("ask", ""), answered("approval"),
			},
			wantTrigger: "b",
			wantInput:   "B",
		},
		{
			// The recorded node is still in the graph, with output, but its
			// edge into ask is gone.
			name: "recorded_node_not_a_predecessor",
			edges: []Edge{
				{From: Start, To: a},
				{From: a, To: ask, Route: StringRoute("go")},
				{From: a, To: b, Route: StringRoute("skip")},
				{From: b, To: ask},
				{From: b, To: c, Route: StringRoute("other")},
			},
			history:     []*session.Event{finished("a", "A", "skip"), finished("b", "B"), finished("c", "C")},
			pause:       []*session.Event{recorded(raised("ask", "approval"), "c"), answered("approval")},
			wantTrigger: "a",
			wantInput:   "A",
		},
		{
			// A record of an enclosing or nested workflow is not about
			// this one.
			name:    "record_of_another_workflow",
			edges:   routedElsewhere,
			history: []*session.Event{finished("a", "A", "skip"), finished("b", "B")},
			pause: func() []*session.Event {
				ev := raised("ask", "approval")
				ev.CustomMetadata = map[string]any{workflowNodeTriggerPrefix + "outer": "b"}
				return []*session.Event{ev, answered("approval")}
			}(),
			wantTrigger: "a",
			wantInput:   "A",
		},
		// History written before the scheduler recorded triggers resumes
		// as before: the first declared predecessor with output, else the
		// workflow input over a START edge.
		{
			name:        "unrecorded_routed_elsewhere",
			edges:       routedElsewhere,
			history:     []*session.Event{finished("a", "A", "skip"), finished("b", "B")},
			pause:       []*session.Event{raised("ask", "approval"), answered("approval")},
			wantTrigger: "a",
			wantInput:   "A",
		},
		{
			// A sibling that routed elsewhere finishes between b's output
			// and b's own pause.
			name: "unrecorded_sibling_before_predecessor_pause",
			edges: []Edge{
				{From: Start, To: c},
				{From: Start, To: b},
				{From: Start, To: p},
				{From: c, To: ask},
				{From: b, To: ask, Route: Default},
				{From: p, To: b, Route: StringRoute("x")},
			},
			history:     []*session.Event{finished("c", "C"), finished("b", "B"), finished("p", "P", "done"), raised("b", "other")},
			pause:       []*session.Event{raised("ask", "approval"), answered("approval")},
			wantTrigger: "c",
			wantInput:   "C",
		},
		{
			// The same before a failure outcome.
			name: "unrecorded_sibling_before_predecessor_failure",
			edges: []Edge{
				{From: Start, To: a},
				{From: Start, To: c},
				{From: Start, To: ask},
				{From: c, To: a, Route: StringRoute("back")},
				{From: a, To: ask, Route: Default},
			},
			history:     []*session.Event{finished("a", "A1"), finished("c", "C", "on"), failed("a")},
			pause:       []*session.Event{raised("ask", "approval"), answered("approval")},
			wantTrigger: Start.Name(),
			wantInput:   "seed",
		},
		{
			// A node on a Default self-loop emits its route on its own
			// event.
			name: "unrecorded_route_after_output_on_self_loop",
			edges: []Edge{
				{From: Start, To: a},
				{From: Start, To: ask},
				{From: a, To: a, Route: Default},
				{From: a, To: ask, Route: StringRoute("go")},
			},
			history:     []*session.Event{finished("a", "A"), routed("a", "go")},
			pause:       []*session.Event{raised("ask", "approval"), answered("approval")},
			wantTrigger: "a",
			wantInput:   "A",
		},
		{
			// A sibling finishes between a node's output and its own
			// route.
			name: "unrecorded_sibling_before_predecessor_route",
			edges: []Edge{
				{From: Start, To: a},
				{From: Start, To: c},
				{From: Start, To: ask},
				{From: a, To: ask, Route: StringRoute("go")},
				{From: c, To: a, Route: StringRoute("back")},
			},
			history:     []*session.Event{finished("a", "A"), finished("c", "C", "on"), routed("a", "go")},
			pause:       []*session.Event{raised("ask", "approval"), answered("approval")},
			wantTrigger: "a",
			wantInput:   "A",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wf, err := New("wf", tc.edges)
			if err != nil {
				t.Fatal(err)
			}
			seed := &session.Event{Author: "user"}
			seed.Content = genai.NewContentFromText("seed", genai.RoleUser)
			pause := tc.pause
			if pause == nil {
				pause = []*session.Event{recorded(raised("ask", "approval"), "b"), answered("approval")}
			}
			events := append(sliceEvents{seed}, tc.history...)
			events = append(events, pause...)
			for _, ev := range events {
				if ev.InvocationID == "" {
					ev.InvocationID = "current"
				}
			}

			state, err := wf.ReconstructRunState(fakeSession{events: events}, "current")
			if err != nil {
				t.Fatal(err)
			}
			wantStatus := tc.wantStatus
			if wantStatus == 0 {
				wantStatus = NodePending
			}
			ns := nodeState(t, state, "ask")
			if ns.Status != wantStatus || ns.TriggeredBy != tc.wantTrigger || !reflect.DeepEqual(ns.Input, tc.wantInput) {
				t.Errorf("ask = status %v, triggered by %q with input %v, want status %v, triggered by %q with input %v",
					ns.Status, ns.TriggeredBy, ns.Input, wantStatus, tc.wantTrigger, tc.wantInput)
			}
		})
	}
}

// The scheduler records the node that triggered a node, keyed by the workflow
// name, on the node's pause events and failure and cancellation records, and
// nowhere else. A dynamic child's pause gets the record of the node it pauses.
// Only the name is recorded: the input is not copied into the metadata.
func TestScheduler_RecordsTrigger(t *testing.T) {
	records := func(events []*session.Event) map[string]any {
		got := map[string]any{}
		for _, ev := range events {
			for key, value := range ev.CustomMetadata {
				if strings.HasPrefix(key, workflowNodeTriggerPrefix) {
					got[key+" on "+ev.NodeInfo.Path] = value
				}
			}
		}
		return got
	}
	a := NewFunctionNode("a", func(agent.Context, any) (string, error) { return "A", nil }, NodeConfig{})
	asks := func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		return ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "approval"})
	}
	for _, tc := range []struct {
		name  string
		edges func() []Edge
		want  map[string]any
	}{
		{
			name: "pause",
			edges: func() []Edge {
				return []Edge{{From: Start, To: a}, {From: a, To: NewDynamicNode("ask", asks, NodeConfig{})}}
			},
			want: map[string]any{workflowNodeTriggerPrefix + "wf on wf@1/ask@1": "a"},
		},
		{
			name: "dynamic_child_pause",
			edges: func() []Edge {
				child := NewDynamicNode("child", asks, NodeConfig{})
				ask := NewDynamicNode("ask", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
					return RunNode[any](ctx, child, in)
				}, NodeConfig{})
				return []Edge{{From: Start, To: a}, {From: a, To: ask}}
			},
			want: map[string]any{workflowNodeTriggerPrefix + "wf on wf@1/ask@1/child@1": "a"},
		},
		{
			name: "failure",
			edges: func() []Edge {
				f := NewFunctionNode("f", func(agent.Context, any) (any, error) { return nil, errors.New("scripted failure") }, NodeConfig{})
				return []Edge{{From: Start, To: a}, {From: a, To: f}}
			},
			want: map[string]any{workflowNodeTriggerPrefix + "wf on wf@1/f@1": "a"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wf, err := New("wf", tc.edges())
			if err != nil {
				t.Fatal(err)
			}
			var events []*session.Event
			for ev, err := range wf.Run(newSeededMockCtx(t)) {
				if err == nil {
					events = append(events, ev)
				}
			}
			if got := records(events); !reflect.DeepEqual(got, tc.want) {
				t.Errorf("trigger records %v, want %v", got, tc.want)
			}
		})
	}
}

func TestResume_FailedSiblingRequiresMatchedInterrupt(t *testing.T) {
	var attempts atomic.Int32
	ask := newDummyNode("ask")
	failed := NewFunctionNode("failed", func(agent.Context, any) (string, error) {
		attempts.Add(1)
		return "retried", nil
	}, NodeConfig{})
	wf, err := New("root", []Edge{{From: Start, To: ask}, {From: Start, To: failed}})
	if err != nil {
		t.Fatal(err)
	}
	state := NewRunState()
	state.Nodes["ask"] = &NodeState{Status: NodeWaiting, Interrupts: []string{"approval"}}
	state.Nodes["failed"] = &NodeState{Status: NodeFailed}
	var runErr error
	for _, err := range wf.Resume(agent.Promote(newMockCtx(t)), state, map[string]any{"unknown": "response"}) {
		if err != nil {
			runErr = err
		}
	}
	if !errors.Is(runErr, ErrNothingToResume) || attempts.Load() != 0 {
		t.Fatal("unmatched response retried a failed sibling")
	}
}

func TestReconstructRunState_CancellationAfterInterrupt(t *testing.T) {
	ask := newDummyNode("ask")
	wf := mustNew(t, []Edge{{From: Start, To: ask}})
	raised := &session.Event{Author: "ask", LongRunningToolIDs: []string{"approval"}}
	resolved := &session.Event{Author: "user"}
	resolved.Content = genai.NewContentFromFunctionResponse(WorkflowInputFunctionCallName, map[string]any{"response": "approved"}, genai.RoleUser)
	resolved.Content.Parts[0].FunctionResponse.ID = "approval"
	cancelled := &session.Event{Author: "ask"}
	cancelled.ErrorCode = workflowNodeCancelledCode
	for _, answered := range []bool{false, true} {
		t.Run(map[bool]string{false: "pause_not_consumed", true: "reentry_cancelled"}[answered], func(t *testing.T) {
			events := sliceEvents{raised}
			want := NodeWaiting
			if answered {
				events = append(events, resolved)
				want = NodeFailed
			}
			events = append(events, cancelled)
			state, err := wf.ReconstructRunState(fakeSession{events: events}, "")
			if err != nil {
				t.Fatal(err)
			}
			if nodeState(t, state, "ask").Status != want {
				t.Fatal("cancellation confused an outstanding pause with failed re-entry")
			}
		})
	}
}

// A re-entry node on a loop can pause once per visit. An answer belongs to
// the activation that got it. Once history records that the activation
// completed, the answer must not count for the next pause of the node.
// Until then the node still needs it.
func TestReconstructRunState_AnswerConsumedByCompletedActivation(t *testing.T) {
	count := newDummyNode("count")
	ask := NewFunctionNode("ask", func(agent.Context, any) (any, error) { return nil, nil }, NodeConfig{RerunOnResume: new(true)})
	wf := mustNew(t, []Edge{
		{From: Start, To: count},
		{From: count, To: ask},
		{From: ask, To: count, Route: StringRoute("again")},
	})
	// The events of ask are stamped the way the scheduler stamps them.
	askEvent := func() *session.Event {
		return &session.Event{NodeInfo: &session.NodeInfo{Path: "ask@1"}}
	}
	raised := func(id string) *session.Event {
		ev := askEvent()
		ev.LongRunningToolIDs = []string{id}
		return ev
	}
	answered := func(id, payload string) *session.Event {
		ev := &session.Event{Author: "user"}
		ev.Content = genai.NewContentFromFunctionResponse(WorkflowInputFunctionCallName, map[string]any{"response": payload}, genai.RoleUser)
		ev.Content.Parts[0].FunctionResponse.ID = id
		return ev
	}
	output := func() *session.Event {
		ev := askEvent()
		ev.Output, ev.Routes = "again", []string{"again"}
		ev.NodeInfo.OutputFor = []string{ev.NodeInfo.Path}
		return ev
	}
	record := func(key string, value any) *session.Event {
		ev := askEvent()
		ev.CustomMetadata = map[string]any{key: value}
		return ev
	}
	// completed is the record of a resumed activation that completed
	// with output, and completedEmpty the one of an activation that
	// completed without. failed is the record of a failed attempt.
	completed := func() *session.Event { return record(workflowNodeResumeCompletedKey, true) }
	completedEmpty := func() *session.Event { return record(workflowNodeCompletedKey, true) }
	failed := func() *session.Event { return record(workflowNodeOutcomeKey, workflowNodeFailureOutcome) }
	delegated := func() *session.Event {
		ev := completedEmpty()
		ev.CustomMetadata[workflowDelegatedOutputKey] = "again"
		return ev
	}
	for _, tc := range []struct {
		name           string
		history        sliceEvents
		wantStatus     NodeStatus
		wantInterrupts []string
		wantResumed    map[string]any
		// wantNoOutput checks that history keeps no output of ask, the
		// output it emitted having been cleared by an answer.
		wantNoOutput bool
	}{
		{
			name:           "second_pause_under_a_new_id",
			history:        sliceEvents{raised("ask-1"), answered("ask-1", "again"), output(), completed(), raised("ask-2")},
			wantStatus:     NodeWaiting,
			wantInterrupts: []string{"ask-2"},
		},
		{
			name:           "repeated_answer_to_the_first_pause",
			history:        sliceEvents{raised("ask-1"), answered("ask-1", "again"), output(), completed(), raised("ask-2"), answered("ask-1", "again")},
			wantStatus:     NodeWaiting,
			wantInterrupts: []string{"ask-2"},
		},
		{
			name:        "second_pause_answered",
			history:     sliceEvents{raised("ask-1"), answered("ask-1", "again"), output(), completed(), raised("ask-2"), answered("ask-2", "stop")},
			wantStatus:  NodePending,
			wantResumed: map[string]any{"ask-2": "stop"},
		},
		{
			name:           "second_pause_under_the_same_id",
			history:        sliceEvents{raised("ask"), answered("ask", "again"), output(), completed(), raised("ask")},
			wantStatus:     NodeWaiting,
			wantInterrupts: []string{"ask"},
		},
		{
			name:        "second_pause_under_the_same_id_answered",
			history:     sliceEvents{raised("ask"), answered("ask", "again"), output(), completed(), raised("ask"), answered("ask", "stop")},
			wantStatus:  NodePending,
			wantResumed: map[string]any{"ask": "stop"},
		},
		{
			// The first visit completed without output, which the
			// scheduler records for every activation.
			name:           "first_visit_completed_without_output",
			history:        sliceEvents{raised("ask-1"), answered("ask-1", "again"), completedEmpty(), raised("ask-2")},
			wantStatus:     NodeWaiting,
			wantInterrupts: []string{"ask-2"},
		},
		{
			// Output is not the end of the activation. Here the node
			// emitted output and paused again in the same run, so the
			// rerun needs the first answer. A loop stored before the
			// scheduler wrote completion records looks the same and
			// keeps the behavior it had.
			name:           "output_then_second_pause",
			history:        sliceEvents{raised("ask-1"), answered("ask-1", "again"), output(), raised("ask-2")},
			wantStatus:     NodePending,
			wantInterrupts: []string{"ask-2"},
			wantResumed:    map[string]any{"ask-1": "again"},
		},
		{
			name:        "output_then_second_pause_answered",
			history:     sliceEvents{raised("ask-1"), answered("ask-1", "again"), output(), raised("ask-2"), answered("ask-2", "stop")},
			wantStatus:  NodePending,
			wantResumed: map[string]any{"ask-1": "again", "ask-2": "stop"},
		},
		{
			// A failed re-entry is retried with the answer it had.
			name:        "output_then_failure",
			history:     sliceEvents{raised("ask-1"), answered("ask-1", "again"), output(), failed()},
			wantStatus:  NodeFailed,
			wantResumed: map[string]any{"ask-1": "again"},
		},
		{
			// A dynamic node records its delegated output before the
			// activation is over. That is not a completion yet.
			name:        "delegated_output_then_failure",
			history:     sliceEvents{raised("ask-1"), answered("ask-1", "again"), delegated(), failed()},
			wantStatus:  NodeFailed,
			wantResumed: map[string]any{"ask-1": "again"},
		},
		{
			// A node that raises an ID again waits for a new answer,
			// completed or not. Same as adk-python.
			name:           "asked_again_before_completing",
			history:        sliceEvents{raised("ask"), answered("ask", "again"), raised("ask")},
			wantStatus:     NodeWaiting,
			wantInterrupts: []string{"ask"},
		},
		{
			name:        "asked_again_before_completing_answered",
			history:     sliceEvents{raised("ask"), answered("ask", "again"), raised("ask"), answered("ask", "stop")},
			wantStatus:  NodePending,
			wantResumed: map[string]any{"ask": "stop"},
		},
		{
			// The answer to a pause raised again is the first answer to
			// that pause. Like any first answer it discards output the
			// node emitted while it waited, in the scan and in the
			// outputs kept for successors.
			name:         "output_during_second_pause_under_the_same_id",
			history:      sliceEvents{raised("ask"), answered("ask", "again"), output(), completed(), raised("ask"), output(), answered("ask", "stop")},
			wantStatus:   NodePending,
			wantResumed:  map[string]any{"ask": "stop"},
			wantNoOutput: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			state, err := wf.ReconstructRunState(fakeSession{events: tc.history}, "")
			if err != nil {
				t.Fatal(err)
			}
			ns := nodeState(t, state, "ask")
			if ns.Status != tc.wantStatus || !reflect.DeepEqual(ns.Interrupts, tc.wantInterrupts) || !reflect.DeepEqual(ns.ResumedInputs, tc.wantResumed) {
				t.Errorf("ask = status %v, interrupts %v, resumed inputs %v, want status %v, interrupts %v, resumed inputs %v",
					ns.Status, ns.Interrupts, ns.ResumedInputs, tc.wantStatus, tc.wantInterrupts, tc.wantResumed)
			}
			if tc.wantNoOutput {
				outputs, _ := collectNodeOutputs(tc.history, buildNodesByName(wf.graph), "", wf.name)
				if out, ok := outputs["ask"]; ok {
					t.Errorf("history keeps output %v of ask, want none", out)
				}
			}
		})
	}
}

// A resumed re-entry node that completes with output gets one record that
// says so. Nodes that were not resumed get none, since nothing reads it there.
func TestScheduler_ResumeCompletionRecord(t *testing.T) {
	records := func(events []*session.Event) []string {
		var paths []string
		for _, ev := range events {
			if ev.CustomMetadata[workflowNodeResumeCompletedKey] == true {
				paths = append(paths, ev.NodeInfo.Path)
			}
		}
		return paths
	}
	t.Run("not_resumed", func(t *testing.T) {
		a := NewFunctionNode("a", func(agent.Context, any) (string, error) { return "A", nil }, NodeConfig{})
		b := NewFunctionNode("b", func(agent.Context, string) (string, error) { return "B", nil }, NodeConfig{})
		wf := mustNew(t, []Edge{{From: Start, To: a}, {From: a, To: b}})
		if got := records(drain(t, wf.Run(newSeededMockCtx(t)))); len(got) != 0 {
			t.Errorf("records on %v, want none", got)
		}
	})
	t.Run("resumed", func(t *testing.T) {
		ask := NewFunctionNode("ask", func(ctx agent.Context, _ any) (string, error) {
			if _, ok := ctx.ResumedInput("approval"); !ok {
				return "", errors.New("no answer")
			}
			return "done", nil
		}, NodeConfig{RerunOnResume: new(true)})
		next := NewFunctionNode("next", func(agent.Context, string) (string, error) { return "next", nil }, NodeConfig{})
		wf := mustNew(t, []Edge{{From: Start, To: ask}, {From: ask, To: next}})
		state := NewRunState()
		state.Nodes["ask"] = &NodeState{Status: NodeWaiting, Interrupts: []string{"approval"}}
		got := records(drain(t, wf.Resume(agent.Promote(newMockCtx(t)), state, map[string]any{"approval": "yes"})))
		if want := []string{"ask@1"}; !slices.Equal(got, want) {
			t.Errorf("records on %v, want %v", got, want)
		}
	})
}

// A node that routes back to itself and to another node is queued behind
// that node under a concurrency cap. Queueing it must not turn the run that
// just completed into a failed one in history.
func TestScheduler_SelfLoopUnderConcurrencyCapRecordsNoFailure(t *testing.T) {
	visits := 0
	loop := NewEmittingFunctionNode("loop", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		visits++
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = visits
		if visits == 1 {
			ev.Routes = []string{"again"}
		}
		return nil, emit(ev)
	}, NodeConfig{})
	side := NewFunctionNode("side", func(agent.Context, any) (any, error) { return nil, nil }, NodeConfig{})
	wf, err := New("", []Edge{
		{From: Start, To: loop},
		{From: loop, To: side, Route: StringRoute("again")},
		{From: loop, To: loop, Route: StringRoute("again")},
	}, WithMaxConcurrency(1))
	if err != nil {
		t.Fatal(err)
	}
	events := drain(t, wf.Run(newSeededMockCtx(t)))
	for _, ev := range events {
		if outcome := workflowNodeOutcome(ev); outcome != "" {
			t.Errorf("%s recorded as %s", ev.NodeInfo.Path, outcome)
		}
	}
	if visits != 2 {
		t.Errorf("loop ran %d times, want 2", visits)
	}
}

func TestResume_FailedRequesterReceivesResponse(t *testing.T) {
	var called atomic.Bool
	ask := NewFunctionNode("ask", func(ctx agent.Context, _ any) (string, error) {
		called.Store(true)
		if value, ok := ctx.ResumedInput("approval"); !ok || value != "corrected" {
			t.Error("failed requester did not receive its response on retry")
		}
		return "result", nil
	}, NodeConfig{})
	wf := mustNew(t, []Edge{{From: Start, To: ask}})
	state := NewRunState()
	state.Nodes["ask"] = &NodeState{Status: NodeFailed, ResumedInputs: map[string]any{"approval": "approved"}}
	for _, err := range wf.Resume(agent.Promote(newMockCtx(t)), state, map[string]any{"approval": "corrected"}) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if !called.Load() {
		t.Fatal("matched response did not retry the failed requester")
	}
}

func TestResume_InvalidFailedResponseDoesNotRetry(t *testing.T) {
	var called atomic.Bool
	ask := newDummyNode("ask")
	failed := NewFunctionNode("failed", func(agent.Context, any) (any, error) {
		called.Store(true)
		return nil, nil
	}, NodeConfig{})
	wf := mustNew(t, []Edge{{From: Start, To: ask}, {From: Start, To: failed}})
	state := NewRunState()
	state.Nodes["ask"] = &NodeState{Status: NodeWaiting, Interrupts: []string{"ask"}}
	state.Nodes["failed"] = &NodeState{Status: NodeFailed, ResumedInputs: map[string]any{"approval": 1}, interruptSchemas: map[string]*jsonschema.Schema{"approval": {Type: "integer"}}}
	var rejected bool
	for _, err := range wf.Resume(agent.Promote(newMockCtx(t)), state, map[string]any{"ask": "approved", "approval": "invalid"}) {
		if errors.Is(err, ErrInvalidResumeResponse) {
			rejected = true
		}
	}
	if !rejected || called.Load() {
		t.Fatal("invalid corrected response retried a failed requester")
	}
}

func TestScheduler_NoOutputCompletionConsumerExit(t *testing.T) {
	n := NewDynamicNode("silent", func(agent.Context, any, func(*session.Event) error) (any, error) { return nil, nil }, NodeConfig{})
	wf := mustNew(t, []Edge{{From: Start, To: n}})
	sawCompletion := false
	for ev, err := range wf.Run(newMockCtx(t)) {
		if err != nil {
			t.Fatal(err)
		}
		sawCompletion = ev.CustomMetadata[workflowNodeCompletedKey] == true
		break
	}
	if !sawCompletion {
		t.Fatal("silent node did not produce a completion record")
	}
}

func TestScheduler_NoOutputActivationClearsPreviousResult(t *testing.T) {
	n := NewDynamicNode("silent", func(agent.Context, any, func(*session.Event) error) (any, error) { return nil, nil }, NodeConfig{})
	wf := mustNew(t, []Edge{{From: Start, To: n}})
	s := newScheduler(agent.Promote(newMockCtx(t)), wf.graph, 0)
	s.state.Nodes["silent"] = &NodeState{Status: NodeCompleted, Output: "old result"}
	s.scheduleNode(n, nil, "", "")
	var sawCompletion bool
	s.run(func(ev *session.Event, err error) bool {
		if err != nil {
			t.Error(err)
		}
		if ev != nil && ev.CustomMetadata[workflowNodeCompletedKey] == true {
			sawCompletion = true
		}
		return true
	}, false)
	s.wg.Wait()
	if ns := s.state.Nodes["silent"]; !sawCompletion || ns.Status != NodeCompleted || ns.Output != nil {
		t.Fatal("silent activation retained a previous activation's result")
	}
}

func TestWorkflow_CancelledDynamicChildDoesNotReplayOutput(t *testing.T) {
	for _, tc := range []struct {
		name         string
		nested       bool
		contextError bool
	}{
		{name: "child"},
		{name: "nested_child", nested: true},
		{name: "nested_context_error", nested: true, contextError: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			paused, childEmitted := make(chan struct{}), make(chan struct{})
			var attempts, failures, stableAttempts atomic.Int32
			stable := NewFunctionNode("stable", func(agent.Context, any) (string, error) {
				stableAttempts.Add(1)
				return "stable", nil
			}, NodeConfig{})
			q := NewDynamicNode("q", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
				if attempts.Add(1) > 1 {
					return "retried", nil
				}
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Output = "partial"
				if err := emit(ev); err != nil {
					return nil, err
				}
				close(childEmitted)
				<-ctx.Done()
				return nil, nil
			}, NodeConfig{})
			if tc.nested {
				leaf := q
				q = NewDynamicNode("mid", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
					out, err := RunNode[any](ctx, leaf, in)
					if tc.contextError && ctx.Err() != nil {
						return nil, ctx.Err()
					}
					return out, err
				}, NodeConfig{})
			}
			c := NewDynamicNode("c", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
				if _, err := RunNode[string](ctx, stable, in); err != nil {
					return nil, err
				}
				return RunNode[any](ctx, q, in)
			}, NodeConfig{})
			b := NewDynamicNode("b", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
				return ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "b", Message: "approve"})
			}, NodeConfig{})
			failure := errors.New("scripted failure")
			f := NewDynamicNode("f", func(agent.Context, any, func(*session.Event) error) (any, error) {
				if failures.Add(1) > 1 {
					return nil, nil
				}
				<-paused
				<-childEmitted
				return nil, failure
			}, NodeConfig{})
			join := NewJoinNode("join")
			wf, err := New("root", []Edge{{From: Start, To: b}, {From: Start, To: c}, {From: Start, To: f}, {From: b, To: join}, {From: c, To: join}})
			if err != nil {
				t.Fatal(err)
			}
			ctx := newMockCtx(t)
			var events sliceEvents
			var sawFailure bool
			for ev, err := range wf.Run(ctx) {
				if err != nil {
					sawFailure = errors.Is(err, failure)
					continue
				}
				events = append(events, ev)
				if ev.RequestedInput != nil {
					close(paused)
				}
			}
			if !sawFailure {
				t.Fatal("fixture did not cancel the dynamic child")
			}
			ctx.sess = &eventsSession{events: events}
			state, err := wf.ReconstructRunState(ctx.sess, ctx.InvocationID())
			if err != nil {
				t.Fatal(err)
			}
			resumeCtx := agent.PromoteWithDelta(ctx, &agent.CommonContextDelta{Path: new("root@1")})
			var sawJoin bool
			for ev, err := range wf.Resume(resumeCtx, state, map[string]any{"b": "approved"}) {
				if err != nil {
					t.Fatal(err)
				}
				if out, ok := ev.Output.(map[string]any); ok {
					sawJoin = true
					if !reflect.DeepEqual(out, map[string]any{"b": "approved", "c": "retried"}) {
						t.Error("cancelled child output was replayed as a successful result")
					}
				}
			}
			if !sawJoin || attempts.Load() != 2 || stableAttempts.Load() != 1 {
				t.Fatal("cancelled child was not executed again on resume")
			}
		})
	}
}

// fakeSession backs ReconstructRunState, which reads only Events(); the
// rest are stubs.
type fakeSession struct {
	events session.Events
}

func (s fakeSession) ID() string                { return "test-session" }
func (s fakeSession) AppName() string           { return "test-app" }
func (s fakeSession) UserID() string            { return "test-user" }
func (s fakeSession) State() session.State      { return nil }
func (s fakeSession) Events() session.Events    { return s.events }
func (s fakeSession) LastUpdateTime() time.Time { return time.Time{} }

func modelEvent(path, text string, messageAsOutput bool) *session.Event {
	ev := &session.Event{
		NodeInfo: &session.NodeInfo{Path: path, MessageAsOutput: messageAsOutput},
	}
	ev.LLMResponse.Content = &genai.Content{
		Role:  "model",
		Parts: []*genai.Part{{Text: text}},
	}
	return ev
}

// Resume derives output from the model message when an event is
// flagged MessageAsOutput with no explicit Output (adk-python parity).
func TestCollectNodeOutputs_MessageAsOutput(t *testing.T) {
	nodes := map[string]Node{"talky": newDummyNode("talky")}

	events := sliceEvents{modelEvent("talky", "Hello, world!", true)}

	outputs, completed := collectNodeOutputs(events, nodes, "", "")

	if got, want := outputs["talky"], "Hello, world!"; got != want {
		t.Errorf("outputs[talky] = %#v, want %q", got, want)
	}
	if !completed["talky"] {
		t.Errorf("completed[talky] = false, want true")
	}
}

func TestCollectNodeOutputs_MessageNotFlagged(t *testing.T) {
	nodes := map[string]Node{"talky": newDummyNode("talky")}

	events := sliceEvents{modelEvent("talky", "Hello, world!", false)}

	outputs, _ := collectNodeOutputs(events, nodes, "", "")

	if _, ok := outputs["talky"]; ok {
		t.Errorf("outputs[talky] = %#v, want absent", outputs["talky"])
	}
}

func TestCollectNodeOutputs_ExplicitOutputWins(t *testing.T) {
	nodes := map[string]Node{"talky": newDummyNode("talky")}

	ev := modelEvent("talky", "from message", true)
	ev.Output = "explicit"
	events := sliceEvents{ev}

	outputs, _ := collectNodeOutputs(events, nodes, "", "")

	if got, want := outputs["talky"], "explicit"; got != want {
		t.Errorf("outputs[talky] = %#v, want %q", got, want)
	}
}

// A delegated child's output is attributed on resume to the static
// owners of every path in OutputFor, so a delegating ancestor recovers
// it without re-emitting (adk-python output_for parity).
func TestCollectNodeOutputs_OutputForAttributesAncestors(t *testing.T) {
	nodes := map[string]Node{
		"child": newDummyNode("child"),
		"outer": newDummyNode("outer"),
	}

	ev := &session.Event{
		Output: "delegated",
		NodeInfo: &session.NodeInfo{
			Path:      "child/gc@1",
			OutputFor: []string{"child/gc@1", "child", "outer"},
		},
	}

	outputs, _ := collectNodeOutputs(sliceEvents{ev}, nodes, "", "")

	if got, want := outputs["child"], "delegated"; got != want {
		t.Errorf("outputs[child] = %#v, want %q", got, want)
	}
	if got, want := outputs["outer"], "delegated"; got != want {
		t.Errorf("outputs[outer] = %#v, want %q (ancestor not attributed)", got, want)
	}
}

func TestEventNodeName(t *testing.T) {
	nodes := map[string]Node{
		"nodeA":  newDummyNode("nodeA"),
		"parent": newDummyNode("parent"),
		"child":  newDummyNode("child"),
	}

	tests := []struct {
		name string
		ev   *session.Event
		want string
	}{
		{
			name: "nil NodeInfo falls back to Author",
			ev:   &session.Event{Author: "authorNode"},
			want: "authorNode",
		},
		{
			name: "empty Path falls back to Author",
			ev:   &session.Event{Author: "authorNode", NodeInfo: &session.NodeInfo{Path: ""}},
			want: "authorNode",
		},
		{
			name: "static node path",
			ev:   &session.Event{Author: "authorNode", NodeInfo: &session.NodeInfo{Path: "nodeA"}},
			want: "nodeA",
		},
		{
			name: "node path with invocation ID",
			ev:   &session.Event{Author: "authorNode", NodeInfo: &session.NodeInfo{Path: "nodeA@1"}},
			want: "nodeA",
		},
		{
			name: "hierarchical path matches static parent",
			ev:   &session.Event{Author: "authorNode", NodeInfo: &session.NodeInfo{Path: "parent/child@1"}},
			want: "parent",
		},
		{
			name: "hierarchical path matches child when parent unknown",
			ev:   &session.Event{Author: "authorNode", NodeInfo: &session.NodeInfo{Path: "unknown/child@2"}},
			want: "child",
		},
		{
			name: "path segments not in nodes map falls back to Author",
			ev:   &session.Event{Author: "authorNode", NodeInfo: &session.NodeInfo{Path: "unknown/other@1"}},
			want: "authorNode",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := eventNodeName(tc.ev, nodes)
			if got != tc.want {
				t.Errorf("eventNodeName() = %q, want %q", got, tc.want)
			}
		})
	}
}

// TestReconstructRunState_InvocationScope verifies rehydration is scoped
// to one logical run: a stable interrupt ID resolved in an earlier
// invocation must not shadow the same ID freshly raised in the current
// invocation (the examples/workflow/hitl_simple re-run bug). It drives
// the public ReconstructRunState so the production resume path is
// exercised end to end, not just the internal scan helper.
func TestReconstructRunState_InvocationScope(t *testing.T) {
	ask := newDummyNode("ask")
	wf, err := New("hitl-rerun", []Edge{{From: Start, To: ask}})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}

	raise := func(invID string) *session.Event {
		return &session.Event{
			Author:             "ask",
			InvocationID:       invID,
			LongRunningToolIDs: []string{"iid"},
		}
	}
	resolve := func(invID string) *session.Event {
		ev := &session.Event{Author: "user", InvocationID: invID}
		ev.Content = &genai.Content{Parts: []*genai.Part{{
			FunctionResponse: &genai.FunctionResponse{
				ID:       "iid",
				Response: map[string]any{"payload": "first"},
			},
		}}}
		return ev
	}

	// Both runs reuse interrupt ID "iid": run 1 (inv1) raised and
	// resolved, run 2 (inv2) freshly raised.
	sess := fakeSession{events: sliceEvents{raise("inv1"), resolve("inv1"), raise("inv2")}}

	// Scanning inv2, the prior run's resolution is out of scope, so the
	// reused ID counts as unresolved and "ask" rehydrates as still waiting.
	state, err := wf.ReconstructRunState(sess, "inv2")
	if err != nil {
		t.Fatalf("ReconstructRunState(inv2) error = %v", err)
	}
	if ns := nodeState(t, state, "ask"); ns.Status != NodeWaiting ||
		len(ns.Interrupts) != 1 || ns.Interrupts[0] != "iid" {
		t.Errorf("inv2 ask = %+v, want NodeWaiting on interrupt [iid]", ns)
	}

	// inv1's own resolution is in scope, so the same node resolves —
	// proving the scope isolates runs rather than merely hiding history.
	state, err = wf.ReconstructRunState(sess, "inv1")
	if err != nil {
		t.Fatalf("ReconstructRunState(inv1) error = %v", err)
	}
	if ns := nodeState(t, state, "ask"); ns.Status != NodeCompleted || len(ns.Interrupts) != 0 {
		t.Errorf("inv1 ask = %+v, want NodeCompleted with no pending interrupts", ns)
	}
}

func nodeState(t *testing.T, state *RunState, name string) *NodeState {
	t.Helper()
	if state == nil {
		t.Fatalf("ReconstructRunState returned nil state, want node %q", name)
	}
	ns := state.Nodes[name]
	if ns == nil {
		t.Fatalf("no NodeState for %q; nodes = %+v", name, state.Nodes)
	}
	return ns
}

// A completed sibling must retain its output and branch for a join after
// another node pauses. Historical runs and unfinished siblings must not
// become completed predecessors of the current invocation.
func TestReconstructRunState_CompletedJoinPredecessors(t *testing.T) {
	ask, done, old, streaming := newDummyNode("ask"), newDummyNode("done"), newDummyNode("old"), newDummyNode("streaming")
	join := NewJoinNode("join")
	wf, err := New("root", []Edge{{From: Start, To: ask}, {From: Start, To: done}, {From: Start, To: old}, {From: Start, To: streaming}, {From: ask, To: join}, {From: done, To: join}})
	if err != nil {
		t.Fatal(err)
	}
	for _, messageOutput := range []bool{false, true} {
		t.Run(map[bool]string{false: "explicit_output", true: "message_output"}[messageOutput], func(t *testing.T) {
			completed := modelEvent("done", "saved", messageOutput)
			completed.InvocationID, completed.Branch = "current", "outer@1.done@1"
			if !messageOutput {
				completed.Output = "saved"
			}
			pending := &session.Event{Author: "ask", InvocationID: "current", Output: "intermediate", LongRunningToolIDs: []string{"approval"}}
			previous := &session.Event{Author: "old", InvocationID: "previous", Output: "obsolete"}
			unfinished := modelEvent("streaming", "partial", false)
			unfinished.InvocationID = "current"
			state, err := wf.ReconstructRunState(fakeSession{events: sliceEvents{previous, completed, unfinished, pending}}, "current")
			if err != nil {
				t.Fatal(err)
			}
			ns := nodeState(t, state, "done")
			if ns.Status != NodeCompleted || ns.Output != "saved" || ns.Branch != completed.Branch {
				t.Fatal("completed sibling lost its output, branch or completed status")
			}
			if nodeState(t, state, "ask").Status != NodeWaiting {
				t.Fatal("interrupted node was marked completed")
			}
			for _, name := range []string{"old", "streaming"} {
				if _, exists := state.Nodes[name]; exists {
					t.Fatalf("%s incorrectly restored as completed", name)
				}
			}
		})
	}
}

func TestReconstructRunState_ReopenClearsSchema(t *testing.T) {
	ask := newDummyNode("ask")
	wf, err := New("root", []Edge{{From: Start, To: ask}})
	if err != nil {
		t.Fatal(err)
	}

	firstAsk := &session.Event{
		Author:             "ask",
		InvocationID:       "inv-1",
		LongRunningToolIDs: []string{"q"},
		RequestedInput: &session.RequestInput{
			InterruptID:    "q",
			ResponseSchema: &jsonschema.Schema{Type: "integer"},
		},
	}
	firstReply := &session.Event{
		Author:       "user",
		InvocationID: "inv-1",
	}
	firstReply.Content = genai.NewContentFromParts([]*genai.Part{
		{FunctionResponse: &genai.FunctionResponse{ID: "q", Name: WorkflowInputFunctionCallName, Response: map[string]any{"value": 2}}},
	}, genai.RoleUser)
	reopenAsk := &session.Event{
		Author:             "ask",
		InvocationID:       "inv-1",
		LongRunningToolIDs: []string{"q"},
		RequestedInput: &session.RequestInput{
			InterruptID: "q",
		},
	}
	secondReply := &session.Event{
		Author:       "user",
		InvocationID: "inv-1",
	}
	secondReply.Content = genai.NewContentFromParts([]*genai.Part{
		{FunctionResponse: &genai.FunctionResponse{ID: "q", Name: WorkflowInputFunctionCallName, Response: map[string]any{"value": "done"}}},
	}, genai.RoleUser)

	state, err := wf.ReconstructRunState(fakeSession{events: sliceEvents{firstAsk, firstReply, reopenAsk, secondReply}}, "inv-1")
	if err != nil {
		t.Fatalf("ReconstructRunState() error = %v", err)
	}
	ns := nodeState(t, state, "ask")
	if got := ns.ResumedInputs["q"]; !reflect.DeepEqual(got, map[string]any{"value": "done"}) {
		t.Fatalf("ResumedInputs[q] = %#v, want map[string]any{\"value\": \"done\"}", got)
	}
	if ns.interruptSchemas["q"] != nil {
		t.Fatalf("interruptSchemas[q] = %v, want nil", ns.interruptSchemas["q"])
	}
}

