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

package workflowagent

import (
	"context"
	"errors"
	"iter"
	"maps"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// =============================================================================
// Tests
// =============================================================================

func TestWorkflowAgent_Resume_JoinAfterParallelHandoffs(t *testing.T) {
	for _, tc := range []struct {
		name    string
		batched bool
	}{
		{name: "batched", batched: true},
		{name: "separate turns"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var publishes, audits atomic.Int32
			svc := session.InMemoryService()
			ask := func(name string) workflow.Node {
				return newHitlNode(name, func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
					yield(workflow.NewRequestInputEvent(ctx, session.RequestInput{InterruptID: name}), nil)
				})
			}
			run := func(content *genai.Content) int {
				t.Helper()
				left, right := ask("left"), ask("right")
				join := workflow.NewJoinNode("join")
				audit := newCountingHandlerNode("audit", &audits)
				publish := workflow.NewFunctionNode("publish", func(_ agent.Context, answers map[string]any) (any, error) {
					publishes.Add(1)
					if !maps.Equal(answers, map[string]any{"left": "yes", "right": "no"}) {
						t.Errorf("publish input = %v, want both review answers", answers)
					}
					return nil, nil
				}, workflow.NodeConfig{})
				a := makeAgent(t, []workflow.Edge{
					{From: workflow.Start, To: left},
					{From: workflow.Start, To: right},
					{From: left, To: join},
					{From: right, To: join},
					{From: left, To: audit, Route: workflow.Default},
					{From: right, To: audit, Route: workflow.Default},
					{From: join, To: publish},
				})
				r, err := runner.New(runner.Config{AppName: "test", Agent: a, SessionService: svc, AutoCreateSession: true})
				if err != nil {
					t.Fatal(err)
				}
				pauses := 0
				for ev, err := range r.Run(t.Context(), "user", "session", content, agent.RunConfig{}) {
					if err != nil {
						t.Fatal(err)
					}
					if ev.RequestedInput != nil {
						pauses++
					}
				}
				return pauses
			}
			pauses := run(genai.NewContentFromText("draft", genai.RoleUser))
			if pauses != 2 {
				t.Fatalf("review requests = %d, want 2", pauses)
			}
			left, right := resumeMessage("left", "yes"), resumeMessage("right", "no")
			if tc.batched {
				left.Parts = append(left.Parts, right.Parts...)
				run(left)
			} else {
				run(left)
				if got := publishes.Load(); got != 0 {
					t.Errorf("publish calls after one reply = %d, want 0", got)
				}
				run(right)
			}
			t.Logf("pauses=%d publish_calls=%d audit_calls=%d", pauses, publishes.Load(), audits.Load())
			if got := publishes.Load(); got != 1 {
				t.Errorf("publish calls = %d, want 1", got)
			}
			if tc.batched {
				if got := audits.Load(); got != 2 {
					t.Errorf("audit calls = %d, want 2", got)
				}
			}
		})
	}
}

func TestWorkflowAgent_Resume_ReentryAfterHandoff(t *testing.T) {
	svc := session.InMemoryService()
	var calls, approvals atomic.Int32
	run := func(content *genai.Content) string {
		t.Helper()
		// Recreate the graph and runner each turn so only session history survives.
		choose := newAskerNode("destination", "Where to ship?", nil)
		confirm := workflow.NewEmittingFunctionNode("confirm", func(ctx agent.Context, input any, emit func(*session.Event) error) (any, error) {
			calls.Add(1)
			if input != "Paris" {
				t.Error("confirm lost the destination from the handoff")
			}
			reply, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "approval"})
			if err != nil {
				return nil, err
			}
			if reply != "yes" {
				t.Error("confirm did not receive the approval")
			}
			approvals.Add(1)
			return input, nil
		}, workflow.NodeConfig{RerunOnResume: new(true)})
		a := makeAgent(t, workflow.Chain(workflow.Start, choose, confirm))
		r, err := runner.New(runner.Config{AppName: "test", Agent: a, SessionService: svc, AutoCreateSession: true})
		if err != nil {
			t.Fatal(err)
		}
		var request string
		for ev, err := range r.Run(t.Context(), "user", "session", content, agent.RunConfig{}) {
			if err != nil {
				t.Fatal(err)
			}
			if ev.RequestedInput != nil {
				request = ev.RequestedInput.InterruptID
			}
		}
		return request
	}

	if run(genai.NewContentFromText("ship", genai.RoleUser)) != "destination" {
		t.Fatal("expected a destination request")
	}
	if run(resumeMessage("destination", "Paris")) != "approval" {
		t.Fatal("expected an approval request")
	}
	if run(resumeMessage("approval", "yes")) != "" || calls.Load() != 2 || approvals.Load() != 1 {
		t.Fatal("expected confirm to pause once and then finish once")
	}
}

// TestWorkflowAgent_RunThenResume_Handoff exercises the canonical
// round-trip: a fresh Run pauses on a node that requested input,
// and a follow-up Resume turn delivers the response which flows
// to the asker's successor as its input.
func TestWorkflowAgent_RunThenResume_Handoff(t *testing.T) {
	var handlerInput atomic.Value
	asker := newAskerNode("approve_or_reject", "Please decide", nil)
	handler := newStringHandlerNode("handler", &handlerInput)

	a := makeAgent(t, workflow.Chain(workflow.Start, asker, handler))
	sess := newFakeSession()

	// Turn 1: fresh Run; should pause with a RequestedInput.
	turn1 := runFreshTurn(t, sess, a, "draft")
	if got := findRequest(turn1); got != "approve_or_reject" {
		t.Fatalf("turn 1 RequestedInput = %q, want %q", got, "approve_or_reject")
	}
	if v := handlerInput.Load(); v != nil {
		t.Errorf("handler ran during turn 1; got input %v, want it not to run", v)
	}

	// Turn 2: resume with a payload; handler should run and
	// receive the payload as its input.
	turn2 := drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approve_or_reject", "approve"))), nil)
	if findRequest(turn2) != "" {
		t.Errorf("turn 2 unexpectedly emitted a RequestedInput")
	}
	if got, want := handlerInput.Load(), "approve"; got != want {
		t.Errorf("handler input = %v, want %q", got, want)
	}
}

// TestWorkflowAgent_Resume_RestoresStateFromSession verifies that
// the run state survives between agent instances backed by the
// same session: after Run, a fresh agent built from the same
// edges (simulating a process restart) can still Resume.
func TestWorkflowAgent_Resume_RestoresStateFromSession(t *testing.T) {
	var handlerCalled atomic.Bool

	// makeNodes returns fresh node instances per agent so the test
	// proves resume works from session event history, not through any
	// shared in-memory references between a1 and a2.
	makeNodes := func() (workflow.Node, workflow.Node) {
		return newAskerNode("human_approval", "approve?", nil),
			newFlagHandlerNode("handler", &handlerCalled)
	}

	sess := newFakeSession()

	// First agent instance: Run → pause.
	asker1, handler1 := makeNodes()
	a1 := makeAgent(t, workflow.Chain(workflow.Start, asker1, handler1))
	turn1 := runFreshTurn(t, sess, a1, "draft")
	if findRequest(turn1) != "human_approval" {
		t.Fatalf("first agent did not pause as expected")
	}

	// Second agent instance, same session: Resume.
	asker2, handler2 := makeNodes()
	a2 := makeAgent(t, workflow.Chain(workflow.Start, asker2, handler2))
	drainAgent(t, sess, a2.Run(newMockCtx(sess, a2, resumeMessage("human_approval", "yes"))), nil)
	if !handlerCalled.Load() {
		t.Error("handler did not run after resume on a fresh agent instance")
	}
}

// TestWorkflowAgent_Resume_Idempotent verifies that two Resume
// calls with the same payload run the handler only once.
func TestWorkflowAgent_Resume_Idempotent(t *testing.T) {
	var handlerRuns atomic.Int32
	asker := newAskerNode("approve", "?", nil)
	handler := newCountingHandlerNode("handler", &handlerRuns)

	a := makeAgent(t, workflow.Chain(workflow.Start, asker, handler))
	sess := newFakeSession()

	runFreshTurn(t, sess, a, "x")
	// First resume: matches the waiting node, runs the handler.
	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approve", "yes"))), nil)
	// Second resume with the same payload: nothing from the first
	// call carries over, because RunState is rebuilt from event
	// history on every turn. The response it replays has already been
	// consumed, so no waiting node matches and Resume yields
	// ErrNothingToResume rather than re-running.
	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approve", "yes"))), workflow.ErrNothingToResume)

	if got := handlerRuns.Load(); got != 1 {
		t.Errorf("handler runs = %d, want 1 (duplicate Resume must not re-run the handler)", got)
	}
}

// TestWorkflowAgent_Resume_NoMatchingResponse verifies the
// stale-response signal: a Resume turn that carries a
// FunctionResponse for an InterruptID that does not match any
// waiting node yields ErrNothingToResume so the caller can
// distinguish a no-op resume from a real one (e.g. show "your
// reply targets a stale request" in the UI).
func TestWorkflowAgent_Resume_NoMatchingResponse(t *testing.T) {
	asker := newAskerNode("real_id", "?", nil)

	a := makeAgent(t, workflow.Chain(workflow.Start, asker))
	sess := newFakeSession()

	// Pause once.
	runFreshTurn(t, sess, a, "x")

	// Submit a FunctionResponse for an unknown ID. detectResume
	// will see the magic name, load state, build a responses map,
	// but no waiting node will match — Resume yields
	// ErrNothingToResume so the caller can distinguish the
	// successful-but-no-effect case from a real resume.
	turn := drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("unknown_id", "x"))), workflow.ErrNothingToResume)
	if findRequest(turn) != "" {
		t.Errorf("unmatched resume produced a new RequestedInput; got %v", turn)
	}
}

// TestWorkflowAgent_Resume_SchemaValidation_Pass verifies that a
// response payload conforming to ResponseSchema is delivered to
// the handler unchanged (the validator coerces but here the
// shape already matches).
func TestWorkflowAgent_Resume_SchemaValidation_Pass(t *testing.T) {
	var handlerInput atomic.Value
	asker := newAskerNode("approval", "decide", approvalSchema())
	handler := newMapHandlerNode("handler", &handlerInput)

	a := makeAgent(t, workflow.Chain(workflow.Start, asker, handler))
	sess := newFakeSession()

	runFreshTurn(t, sess, a, "x")
	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approval", map[string]any{"approved": true}))), nil)

	got, ok := handlerInput.Load().(map[string]any)
	if !ok || got["approved"] != true {
		t.Errorf("handler input = %v, want map with approved=true", handlerInput.Load())
	}
}

func TestWorkflowAgent_Resume_StringAnswer(t *testing.T) {
	text := &jsonschema.Schema{Type: "string"}
	nullable, err := jsonschema.For[*string](nil)
	if err != nil {
		t.Fatal(err)
	}
	null := &jsonschema.Schema{Type: "null"}
	number := &jsonschema.Schema{Type: "integer"}
	for _, tc := range []struct {
		name   string
		schema *jsonschema.Schema
		reply  map[string]any
		want   any
	}{
		{name: "digits", schema: text, reply: map[string]any{"result": "94103"}, want: "94103"},
		{name: "boolean word", schema: text, reply: map[string]any{"result": "true"}, want: "true"},
		{name: "null word", schema: text, reply: map[string]any{"result": "null"}, want: "null"},
		{name: "JSON object", schema: text, reply: map[string]any{"result": `{"a":1}`}, want: `{"a":1}`},
		{name: "quoted text", schema: text, reply: map[string]any{"result": `"abc"`}, want: `"abc"`},
		{name: "plain text", schema: text, reply: map[string]any{"result": "abc"}, want: "abc"},
		{name: "response wrapper", schema: text, reply: map[string]any{"response": "94103"}, want: "94103"},
		{name: "payload wrapper", schema: text, reply: map[string]any{"payload": "94103"}, want: "94103"},
		{name: "nullable string", schema: nullable, reply: map[string]any{"result": "null"}, want: "null"},
		{
			name:   "anyOf string or null",
			schema: &jsonschema.Schema{AnyOf: []*jsonschema.Schema{text, null}},
			reply:  map[string]any{"result": "94103"},
			want:   "94103",
		},
		{
			name:   "oneOf string or null",
			schema: &jsonschema.Schema{OneOf: []*jsonschema.Schema{text, null}},
			reply:  map[string]any{"result": "94103"},
			want:   "94103",
		},
		{
			name:   "anyOf string type list or null",
			schema: &jsonschema.Schema{AnyOf: []*jsonschema.Schema{{Types: []string{"string"}}, null}},
			reply:  map[string]any{"result": "94103"},
			want:   "94103",
		},
		{
			name:   "oneOf string type list or null",
			schema: &jsonschema.Schema{OneOf: []*jsonschema.Schema{{Types: []string{"string"}}, null}},
			reply:  map[string]any{"result": "94103"},
			want:   "94103",
		},
		{
			name:   "anyOf nullable string type list",
			schema: &jsonschema.Schema{AnyOf: []*jsonschema.Schema{{Types: []string{"string", "null"}}}},
			reply:  map[string]any{"result": "94103"},
			want:   "94103",
		},
		{
			name:   "anyOf type list with integer is decoded",
			schema: &jsonschema.Schema{AnyOf: []*jsonschema.Schema{{Types: []string{"string", "integer"}}, null}},
			reply:  map[string]any{"result": "94103"},
			want:   float64(94103),
		},
		{
			name:   "anyOf string or integer is decoded",
			schema: &jsonschema.Schema{AnyOf: []*jsonschema.Schema{text, number}},
			reply:  map[string]any{"result": "94103"},
			want:   float64(94103),
		},
		{
			name:   "string or integer type is decoded",
			schema: &jsonschema.Schema{Types: []string{"string", "integer"}},
			reply:  map[string]any{"result": "94103"},
			want:   float64(94103),
		},
		{
			name:   "anyOf option without a type is decoded",
			schema: &jsonschema.Schema{AnyOf: []*jsonschema.Schema{text, {Minimum: new(1.0)}}},
			reply:  map[string]any{"result": "94103"},
			want:   float64(94103),
		},
		{name: "integer is decoded", schema: number, reply: map[string]any{"result": "94103"}, want: float64(94103)},
		{name: "no schema is decoded", reply: map[string]any{"result": "94103"}, want: float64(94103)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got any
			asker := newAskerNode("zip", "ZIP code?", tc.schema)
			handler := workflow.NewFunctionNode("handler",
				func(_ agent.Context, input any) (any, error) {
					got = input
					return nil, nil
				}, workflow.NodeConfig{})
			a := makeAgent(t, workflow.Chain(workflow.Start, asker, handler))
			sess := newFakeSession()

			runFreshTurn(t, sess, a, "start")
			reply := resumeMessage("zip", nil)
			reply.Parts[0].FunctionResponse.Response = tc.reply
			drainAgent(t, sess, a.Run(newMockCtx(sess, a, reply)), nil)

			if !cmp.Equal(got, tc.want) {
				t.Errorf("handler input = %#v, want %#v", got, tc.want)
			}
		})
	}
}

func TestWorkflowAgent_Resume_ResultField(t *testing.T) {
	type decision struct {
		Result string `json:"result"`
	}
	nullable, err := jsonschema.For[*decision](nil)
	if err != nil {
		t.Fatal(err)
	}
	resultSchema := func(field *jsonschema.Schema) *jsonschema.Schema {
		return &jsonschema.Schema{
			Type:       "object",
			Properties: map[string]*jsonschema.Schema{"result": field},
			Required:   []string{"result"},
		}
	}
	text := resultSchema(&jsonschema.Schema{Type: "string"})
	optionalText := &jsonschema.Schema{Type: "object", Properties: text.Properties}
	objectField := resultSchema(&jsonschema.Schema{Type: "object"})
	approved := map[string]any{"result": "approved"}
	object := map[string]any{"approved": true}
	objectReply := map[string]any{"result": object}
	nested := map[string]any{"result": objectReply}
	for _, tc := range []struct {
		name    string
		schema  *jsonschema.Schema
		reply   map[string]any
		want    any
		wantErr error
	}{
		{name: "string field", schema: text, reply: approved, want: approved},
		{name: "nullable object", schema: nullable, reply: approved, want: approved},
		{name: "object field", schema: objectField, reply: objectReply, want: objectReply},
		{name: "both objects valid", schema: objectField, reply: nested, want: nested},
		{
			name:   "optional object field",
			schema: &jsonschema.Schema{Type: "object", Properties: objectField.Properties},
			reply:  objectReply,
			want:   objectReply,
		},
		{
			name:   "optional string field with literal empty object",
			schema: optionalText,
			reply:  map[string]any{"result": "{}"},
			want:   map[string]any{"result": "{}"},
		},
		{
			name: "root ref declares result",
			schema: &jsonschema.Schema{
				Ref:  "#/$defs/Decision",
				Defs: map[string]*jsonschema.Schema{"Decision": text},
			},
			reply: approved,
			want:  approved,
		},
		{
			name: "root ref to an optional result field",
			schema: &jsonschema.Schema{
				Ref:         "#/definitions/Decision",
				Definitions: map[string]*jsonschema.Schema{"Decision": optionalText},
			},
			reply: map[string]any{"result": "{}"},
			want:  map[string]any{"result": "{}"},
		},
		{name: "literal empty object", schema: text, reply: map[string]any{"result": "{}"}, want: map[string]any{"result": "{}"}},
		{name: "literal JSON null", schema: text, reply: map[string]any{"result": "null"}, want: map[string]any{"result": "null"}},
		{
			name:   "literal JSON object",
			schema: text,
			reply:  map[string]any{"result": `{"result":true}`},
			want:   map[string]any{"result": `{"result":true}`},
		},
		{name: "wrapped object", schema: text, reply: map[string]any{"result": approved}, want: approved},
		{name: "wrapper without a result field", schema: approvalSchema(), reply: map[string]any{"result": object}, want: object},
		{name: "encoded object", schema: text, reply: map[string]any{"result": `{"result":"approved"}`}, want: approved},
		{
			name:   "JSON text with an undeclared field stays literal",
			schema: text,
			reply:  map[string]any{"result": `{"result":"approved","extra":true}`},
			want:   map[string]any{"result": `{"result":"approved","extra":true}`},
		},
		{
			name:    "neither the field nor the wrapped value is valid",
			schema:  text,
			reply:   map[string]any{"result": true},
			wantErr: workflow.ErrInvalidResumeResponse,
		},
		{
			name:    "undeclared result is a wrapper",
			schema:  &jsonschema.Schema{Type: "object"},
			reply:   approved,
			wantErr: workflow.ErrInvalidResumeResponse,
		},
		{
			name:    "payload is a wrapper even with a result field",
			schema:  optionalText,
			reply:   map[string]any{"payload": "approved"},
			wantErr: workflow.ErrInvalidResumeResponse,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var handlerInput atomic.Value
			asker := newAskerNode("approval", "decide", tc.schema)
			handler := newMapHandlerNode("handler", &handlerInput)
			a := makeAgent(t, workflow.Chain(workflow.Start, asker, handler))
			sess := newFakeSession()

			runFreshTurn(t, sess, a, "start")
			reply := resumeMessage("approval", nil)
			reply.Parts[0].FunctionResponse.Response = tc.reply
			drainAgent(t, sess, a.Run(newMockCtx(sess, a, reply)), tc.wantErr)

			if got := handlerInput.Load(); !cmp.Equal(got, tc.want) {
				t.Errorf("handler input (%T) does not match the expected reply object", got)
			}
		})
	}
}

// TestWorkflowAgent_Resume_SchemaValidation_Fail verifies that a
// response payload that violates ResponseSchema surfaces
// ErrInvalidResumeResponse and leaves the node parked, so a
// follow-up turn with a corrected payload still works.
func TestWorkflowAgent_Resume_SchemaValidation_Fail(t *testing.T) {
	var handlerRuns atomic.Int32
	asker := newAskerNode("approval", "decide", approvalSchema())
	handler := newCountingHandlerNode("handler", &handlerRuns)

	a := makeAgent(t, workflow.Chain(workflow.Start, asker, handler))
	sess := newFakeSession()

	// Pause.
	runFreshTurn(t, sess, a, "x")

	// Submit invalid payload (string instead of {approved: bool}).
	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approval", "not an object"))), workflow.ErrInvalidResumeResponse)
	if handlerRuns.Load() != 0 {
		t.Fatal("handler ran despite schema validation failure")
	}

	// Retry with valid payload — should succeed.
	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approval", map[string]any{"approved": true}))), nil)
	if handlerRuns.Load() != 1 {
		t.Errorf("handler runs after retry = %d, want 1", handlerRuns.Load())
	}
}

// TestWorkflowAgent_Resume_FanOut verifies that a handoff resume
// from an asker with multiple successors fans out the response
// to every successor, exactly as a normal output would.
func TestWorkflowAgent_Resume_FanOut(t *testing.T) {
	var hits atomic.Int32
	asker := newAskerNode("fan", "?", nil)
	h1 := newCountingHandlerNode("h1", &hits)
	h2 := newCountingHandlerNode("h2", &hits)
	h3 := newCountingHandlerNode("h3", &hits)

	a := makeAgent(t, []workflow.Edge{
		{From: workflow.Start, To: asker},
		{From: asker, To: h1},
		{From: asker, To: h2},
		{From: asker, To: h3},
	})
	sess := newFakeSession()

	runFreshTurn(t, sess, a, "x")
	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("fan", "go"))), nil)

	if got := hits.Load(); got != 3 {
		t.Errorf("successor hits = %d, want 3", got)
	}
}

// TestWorkflowAgent_FreshTurn_NotMistakenForResume verifies the
// detectResume guard: a fresh user message that happens to have
// no FunctionResponse part does NOT trip the resume path even if
// a RunState is persisted (e.g. from a paused or completed prior
// workflow). Important because session.State may carry leftover
// state from previous runs.
func TestWorkflowAgent_FreshTurn_NotMistakenForResume(t *testing.T) {
	var firstRun atomic.Bool
	var secondRun atomic.Bool

	// Custom asker (not newAskerNode) because each instance must
	// flip its own flag before the request is yielded, so the
	// test can detect that the asker truly re-ran on turn 2.
	makeAsker := func(flag *atomic.Bool) workflow.Node {
		return newHitlNode("asker", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
			flag.Store(true)
			yield(workflow.NewRequestInputEvent(ctx, session.RequestInput{
				InterruptID: "ask",
				Message:     "?",
			}), nil)
		})
	}

	a := makeAgent(t, workflow.Chain(workflow.Start, makeAsker(&firstRun)))
	sess := newFakeSession()

	// Turn 1: fresh; pauses.
	runFreshTurn(t, sess, a, "x")
	if !firstRun.Load() {
		t.Fatal("asker did not run on turn 1")
	}

	// Turn 2: another fresh user message (no FunctionResponse).
	// detectResume should return false; Workflow.Run is invoked.
	a2 := makeAgent(t, workflow.Chain(workflow.Start, makeAsker(&secondRun)))
	runFreshTurn(t, sess, a2, "fresh")
	if !secondRun.Load() {
		t.Error("a fresh user message was misinterpreted as a resume; asker did not run on turn 2")
	}
}

// TestWorkflowAgent_RunThenResume_DynamicNodeOrchestrator verifies
// that a child RequestedInput inside a dynamic-node orchestrator
// (called via workflow.RunNode) transitions the orchestrator to
// NodeWaiting, so Workflow.Resume matches by InterruptID and the
// orchestrator re-enters to produce the final output.
func TestWorkflowAgent_RunThenResume_DynamicNodeOrchestrator(t *testing.T) {
	const interruptID = "ask_name_dyn"

	asker := newHitlNode("ask_name", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
		if resp, ok := ctx.ResumedInput(interruptID); ok {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Output = resp
			yield(ev, nil)
			return
		}
		yield(workflow.NewRequestInputEvent(ctx, session.RequestInput{
			InterruptID: interruptID,
			Message:     "What's your name?",
		}), nil)
	})

	orchestrator := workflow.NewDynamicNode[string, string]("hitl_demo",
		func(nc agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			out, err := workflow.RunNode[any](nc, asker, nil)
			if err != nil {
				// Pause: err is ErrNodeInterrupted (swallowed by dynamicNode.Run).
				// Resume: err is nil and out is the child's response.
				return "", err
			}
			name, _ := out.(string)
			if name == "" {
				name = "stranger"
			}
			return "Hello, " + name + "!", nil
		},
		workflow.NodeConfig{},
	)

	a := makeAgent(t, workflow.Chain(workflow.Start, orchestrator))
	sess := newFakeSession()

	// Turn 1: fresh Run; orchestrator schedules asker; asker pauses.
	turn1 := runFreshTurn(t, sess, a, "start")
	if got := findRequest(turn1); got != interruptID {
		t.Fatalf("turn 1 RequestedInput = %q, want %q", got, interruptID)
	}

	// Turn 2: resume with the reply.
	turn2 := drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage(interruptID, "Wolo"))), nil)
	if got := findRequest(turn2); got != "" {
		t.Errorf("turn 2 unexpectedly emitted a RequestedInput: %q", got)
	}

	var got any
	for _, ev := range turn2 {
		if ev.Output != nil && ev.NodeInfo != nil && strings.Contains(ev.NodeInfo.Path, "hitl_demo") {
			got = ev.Output
		}
	}
	if want := "Hello, Wolo!"; got != want {
		t.Errorf("orchestrator output = %v, want %q", got, want)
	}
}

// =============================================================================
// Test fixtures and helpers
// =============================================================================

// fakeSession is a minimal session.Session that records appended
// events, as the real session services do. HITL resume reconstructs
// paused state from this event history (Workflow.ReconstructRunState),
// so the test must append every yielded event — and the inbound user
// FunctionResponse on a resume turn — into the session.
//
// drainAgent (this file) appends every event the agent yields, and
// appendUserMessage records the inbound resume message, together
// simulating what the runner does in production.
type fakeSession struct {
	session.Session
	state  *fakeSessionState
	mu     sync.Mutex
	events []*session.Event
}

func newFakeSession() *fakeSession {
	return &fakeSession{state: &fakeSessionState{m: map[string]any{}}}
}

func (s *fakeSession) ID() string           { return "test-session-id" }
func (s *fakeSession) State() session.State { return s.state }

func (s *fakeSession) Events() session.Events {
	s.mu.Lock()
	defer s.mu.Unlock()
	return fakeEvents(append([]*session.Event(nil), s.events...))
}

// appendEvent records an event in history (the test analog of
// session.Service.AppendEvent) and applies any StateDelta.
func (s *fakeSession) appendEvent(ev *session.Event) {
	if ev == nil {
		return
	}
	s.mu.Lock()
	s.events = append(s.events, ev)
	s.mu.Unlock()
	if len(ev.Actions.StateDelta) > 0 {
		s.state.mu.Lock()
		maps.Copy(s.state.m, ev.Actions.StateDelta)
		s.state.mu.Unlock()
	}
}

// appendUserMessage records an inbound user message as a "user"
// event so a resume turn's FunctionResponse is visible to
// ReconstructRunState, mirroring the runner appending the user turn.
func (s *fakeSession) appendUserMessage(msg *genai.Content) {
	if msg == nil {
		return
	}
	ev := session.NewEvent(context.Background(), "test-invocation-id")
	ev.Author = "user"
	ev.LLMResponse = model.LLMResponse{Content: msg}
	s.appendEvent(ev)
}

// fakeEvents is a session.Events over a fixed slice.
type fakeEvents []*session.Event

func (e fakeEvents) Len() int                { return len(e) }
func (e fakeEvents) At(i int) *session.Event { return e[i] }
func (e fakeEvents) All() iter.Seq[*session.Event] {
	return func(yield func(*session.Event) bool) {
		for _, ev := range e {
			if !yield(ev) {
				return
			}
		}
	}
}

// fakeSessionState exposes session.State semantics with one subtle
// constraint compared to the real services: callers that bypass
// the runner cannot mutate state via Set; they must construct an
// event with Actions.StateDelta and route it through
// fakeSession.applyStateDelta instead. Get reflects the
// AppendEvent-applied view.
type fakeSessionState struct {
	mu sync.Mutex
	m  map[string]any
}

func (s *fakeSessionState) Get(key string) (any, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	v, ok := s.m[key]
	if !ok {
		return nil, session.ErrStateKeyNotExist
	}
	return v, nil
}

// Set is a no-op writer in this mock to surface accidental direct
// modification. Production code must route state changes through
// Event.Actions.StateDelta. Tests that need to pre-seed state can
// write directly to the underlying map via the fakeSession
// constructor.
func (s *fakeSessionState) Set(key string, value any) error {
	// Intentionally not persisted: real session services do not
	// propagate direct Set from inside an invocation either.
	// Returning nil keeps the call non-fatal so production code
	// that defensively writes through State.Set still compiles
	// and runs.
	return nil
}

func (s *fakeSessionState) All() iter.Seq2[string, any] {
	s.mu.Lock()
	defer s.mu.Unlock()
	snapshot := maps.Clone(s.m)
	return func(yield func(string, any) bool) {
		for k, v := range snapshot {
			if !yield(k, v) {
				return
			}
		}
	}
}

// hitlNode is a custom Node used by the HITL resume tests. The
// Run callback is supplied per test so each scenario can shape
// its own emission pattern.
type hitlNode struct {
	workflow.BaseNode
	run func(ctx agent.Context, input any, yield func(*session.Event, error) bool)
}

func newHitlNode(name string, run func(ctx agent.Context, input any, yield func(*session.Event, error) bool)) *hitlNode {
	return &hitlNode{
		BaseNode: workflow.NewBaseNode(name, "", workflow.NodeConfig{}),
		run:      run,
	}
}

func (n *hitlNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		n.run(ctx, input, yield)
	}
}

// makeAgent builds a workflowagent with the given edges and the
// canonical "test_workflow" name (the name is what
// session.State persistence is keyed by).
func makeAgent(t *testing.T, edges []workflow.Edge) agent.Agent {
	t.Helper()
	a, err := New(Config{Name: "test_workflow", Edges: edges})
	if err != nil {
		t.Fatalf("workflowagent.New: %v", err)
	}
	return a
}

// newMockCtx returns an InvocationContext suitable for driving the
// workflow agent. The same session is reused across calls so
// pause/resume round-trips through fakeSessionState as they would
// in production.
func newMockCtx(sess session.Session, agt agent.Agent, msg *genai.Content) *MockInvocationContext {
	// Append the inbound user turn to history first, as the runner
	// does in production, so a resume turn's FunctionResponse is
	// visible to ReconstructRunState.
	if fs, ok := sess.(*fakeSession); ok {
		fs.appendUserMessage(msg)
	}
	return &MockInvocationContext{
		Context:     context.TODO(),
		sess:        sess,
		userContent: msg,
		myAgent:     agt,
	}
}

// drainAgent consumes the agent's iter.Seq2, collecting events and
// appending each to sess. The append step is the test analog of
// the runner's AppendEvent: it builds the session history that the
// next turn's ReconstructRunState reads. Fails the test if the
// iterator yields a non-nil error the test did not opt into.
func drainAgent(t *testing.T, sess *fakeSession, seq iter.Seq2[*session.Event, error], wantErr error) []*session.Event {
	t.Helper()
	var got []*session.Event
	var sawErr error
	for ev, err := range seq {
		if err != nil {
			if sawErr == nil {
				sawErr = err
			}
			continue
		}
		got = append(got, ev)
		sess.appendEvent(ev)
	}
	switch {
	case wantErr == nil && sawErr != nil:
		t.Fatalf("unexpected error from agent: %v", sawErr)
	case wantErr != nil && sawErr == nil:
		t.Fatalf("expected error %v, got none", wantErr)
	case wantErr != nil && !errors.Is(sawErr, wantErr):
		t.Fatalf("expected error %v, got %v", wantErr, sawErr)
	}
	return got
}

// findRequest scans events for the first one carrying a
// RequestedInput and returns the InterruptID it carried, or "" if
// none was found.
func findRequest(events []*session.Event) string {
	for _, ev := range events {
		if ev != nil && ev.RequestedInput != nil {
			return ev.RequestedInput.InterruptID
		}
	}
	return ""
}

// resumeMessage builds a user message carrying a FunctionResponse
// that targets a previously-emitted RequestInput.
func resumeMessage(interruptID string, payload any) *genai.Content {
	return &genai.Content{
		Parts: []*genai.Part{{
			FunctionResponse: &genai.FunctionResponse{
				ID:   interruptID,
				Name: workflow.WorkflowInputFunctionCallName,
				Response: map[string]any{
					"payload": payload,
				},
			},
		}},
	}
}

// newAskerNode returns a hitlNode whose Run yields a single
// RequestInput event carrying the given InterruptID, message, and
// optional schema, then exits. This is the canonical "asker"
// pattern: a node that pauses the workflow waiting for human input.
func newAskerNode(interruptID, message string, schema *jsonschema.Schema) *hitlNode {
	return newHitlNode("asker", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
		yield(workflow.NewRequestInputEvent(ctx, session.RequestInput{
			InterruptID:    interruptID,
			Message:        message,
			ResponseSchema: schema,
		}), nil)
	})
}

// runFreshTurn drives the agent through a single turn whose
// inbound user content is plain text (no FunctionResponse). Used
// to seed the canonical "first turn" of pause/resume tests where
// the actual text payload does not matter.
func runFreshTurn(t *testing.T, sess *fakeSession, a agent.Agent, text string) []*session.Event {
	t.Helper()
	return drainAgent(t, sess, a.Run(newMockCtx(sess, a, &genai.Content{
		Parts: []*genai.Part{{Text: text}},
	})), nil)
}

// newStringHandlerNode returns a FunctionNode that stores its
// string input into dst and returns "handled:<input>".
func newStringHandlerNode(name string, dst *atomic.Value) workflow.Node {
	return workflow.NewFunctionNode(
		name,
		func(_ agent.Context, input string) (string, error) {
			dst.Store(input)
			return "handled:" + input, nil
		},
		workflow.NodeConfig{},
	)
}

// newMapHandlerNode returns a FunctionNode that stores its
// map[string]any input into dst and returns nil.
func newMapHandlerNode(name string, dst *atomic.Value) workflow.Node {
	return workflow.NewFunctionNode(
		name,
		func(_ agent.Context, input map[string]any) (any, error) {
			dst.Store(input)
			return nil, nil
		},
		workflow.NodeConfig{},
	)
}

// newCountingHandlerNode returns a FunctionNode that increments counter
// each time it runs. Input is typed any so the helper accepts
// payloads of any shape without coercion.
func newCountingHandlerNode(name string, counter *atomic.Int32) workflow.Node {
	return workflow.NewFunctionNode(
		name,
		func(_ agent.Context, _ any) (any, error) {
			counter.Add(1)
			return nil, nil
		},
		workflow.NodeConfig{},
	)
}

// newFlagHandlerNode returns a FunctionNode that sets flag to true
// each time it runs. Input is typed any so the helper accepts
// payloads of any shape without coercion.
func newFlagHandlerNode(name string, flag *atomic.Bool) workflow.Node {
	return workflow.NewFunctionNode(
		name,
		func(_ agent.Context, _ any) (any, error) {
			flag.Store(true)
			return nil, nil
		},
		workflow.NodeConfig{},
	)
}

// approvalSchema returns the canonical schema for an "approval"
// payload: an object with a single required boolean field named
// "approved". Shared across the SchemaValidation tests.
func approvalSchema() *jsonschema.Schema {
	return &jsonschema.Schema{
		Type: "object",
		Properties: map[string]*jsonschema.Schema{
			"approved": {Type: "boolean"},
		},
		Required: []string{"approved"},
	}
}
