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
	"encoding/json"
	"sync/atomic"
	"testing"

	"github.com/google/jsonschema-go/jsonschema"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// strictApprovalSchema is an approval contract whose only admitted
// response is {"approved": true}. Unlike approvalSchema, it rejects
// the well-formed but unapproved payload {"approved": false}.
func strictApprovalSchema() *jsonschema.Schema {
	trueVal := any(true)
	return &jsonschema.Schema{
		Type: "object",
		Properties: map[string]*jsonschema.Schema{
			"approved": {Type: "boolean", Const: &trueVal},
		},
		Required: []string{"approved"},
	}
}

// rehomeAsCrossRuntime rewrites the recorded events into the wire
// shape a session has after it round-trips through a JSON session
// store, or after adk-python wrote it: the Go-only requestedInput
// field is dropped and the responseSchema in the adk_request_input
// FunctionCall args is decoded into a plain JSON value.
func rehomeAsCrossRuntime(t *testing.T, sess *fakeSession) {
	t.Helper()
	sess.mu.Lock()
	defer sess.mu.Unlock()
	out := make([]*session.Event, 0, len(sess.events))
	for _, ev := range sess.events {
		raw := *ev
		raw.RequestedInput = nil
		b, err := json.Marshal(&raw)
		if err != nil {
			t.Fatalf("marshal event: %v", err)
		}
		var back session.Event
		if err := json.Unmarshal(b, &back); err != nil {
			t.Fatalf("unmarshal event: %v", err)
		}
		out = append(out, &back)
	}
	sess.events = out
}

// overwriteResponseSchema replaces the responseSchema carried in the
// adk_request_input FunctionCall args for interrupt id.
func overwriteResponseSchema(t *testing.T, sess *fakeSession, id string, value any) {
	t.Helper()
	sess.mu.Lock()
	defer sess.mu.Unlock()
	found := false
	for _, ev := range sess.events {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p == nil || p.FunctionCall == nil {
				continue
			}
			if p.FunctionCall.ID != id || p.FunctionCall.Name != workflow.WorkflowInputFunctionCallName {
				continue
			}
			p.FunctionCall.Args["responseSchema"] = value
			found = true
		}
	}
	if !found {
		t.Fatalf("no adk_request_input FunctionCall for interrupt %q", id)
	}
}

// dropTypedSchema keeps the Go-only requestedInput field but clears
// its schema, the way a store that persists the prompt fields but not
// the typed schema would. The adk_request_input args still carry it.
func dropTypedSchema(t *testing.T, sess *fakeSession, id string) {
	t.Helper()
	sess.mu.Lock()
	defer sess.mu.Unlock()
	found := false
	for _, ev := range sess.events {
		if ev.RequestedInput == nil || ev.RequestedInput.InterruptID != id {
			continue
		}
		ev.RequestedInput.ResponseSchema = nil
		found = true
	}
	if !found {
		t.Fatalf("no requestedInput for interrupt %q", id)
	}
}

// TestWorkflowAgent_Resume_CrossRuntimeSchema_RejectsInvalidPayload
// covers a paused run whose session record was read back from a JSON
// store (or written by another ADK runtime): the declared
// ResponseSchema is only present in the adk_request_input args. The
// schema must still be enforced, so a payload it rejects must not
// reach the gated successor.
func TestWorkflowAgent_Resume_CrossRuntimeSchema_RejectsInvalidPayload(t *testing.T) {
	var handlerRuns atomic.Int32
	asker := newAskerNode("approval", "decide", strictApprovalSchema())
	handler := newCountingHandlerNode("handler", &handlerRuns)

	a := makeAgent(t, workflow.Chain(workflow.Start, asker, handler))
	sess := newFakeSession()

	// Pause, then re-home the paused run in a session that carries the
	// cross-runtime wire shape.
	runFreshTurn(t, sess, a, "x")
	rehomeAsCrossRuntime(t, sess)

	// The schema admits only approved=true; this must be refused.
	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approval", map[string]any{"approved": false}))), workflow.ErrInvalidResumeResponse)
	if got := handlerRuns.Load(); got != 0 {
		t.Fatalf("handler ran %d time(s) despite schema validation failure, want 0", got)
	}

	// The schema is still usable: a payload it admits resumes the run.
	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approval", map[string]any{"approved": true}))), nil)
	if got := handlerRuns.Load(); got != 1 {
		t.Errorf("handler runs after valid retry = %d, want 1", got)
	}
}

// TestWorkflowAgent_Resume_UndecodableResponseSchema_FailsClosed
// covers a pause event that declares a response schema which cannot
// be recovered. That is not the same as declaring no schema: no allow
// decision can be made for the payload, so the resume must be refused
// instead of resuming the gated branch unchecked.
func TestWorkflowAgent_Resume_UndecodableResponseSchema_FailsClosed(t *testing.T) {
	var handlerRuns atomic.Int32
	asker := newAskerNode("approval", "decide", strictApprovalSchema())
	handler := newCountingHandlerNode("handler", &handlerRuns)

	a := makeAgent(t, workflow.Chain(workflow.Start, asker, handler))
	sess := newFakeSession()

	runFreshTurn(t, sess, a, "x")
	rehomeAsCrossRuntime(t, sess)
	// A value that parses as JSON but is not a schema document.
	overwriteResponseSchema(t, sess, "approval", "not-a-schema")

	// Even a payload the declared contract would admit cannot be
	// checked against it, so the resume is refused.
	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approval", map[string]any{"approved": true}))), workflow.ErrInvalidResumeResponse)
	if got := handlerRuns.Load(); got != 0 {
		t.Fatalf("handler ran %d time(s) with an unrecoverable schema, want 0", got)
	}
}

// TestWorkflowAgent_Resume_TypedSchemaLost_WireSchemaEnforced covers a
// record that kept the Go-only requestedInput field but lost its
// schema. The declared schema is still carried by the args, so it must
// still gate the payload instead of being read as "no schema declared".
func TestWorkflowAgent_Resume_TypedSchemaLost_WireSchemaEnforced(t *testing.T) {
	var handlerRuns atomic.Int32
	asker := newAskerNode("approval", "decide", strictApprovalSchema())
	handler := newCountingHandlerNode("handler", &handlerRuns)

	a := makeAgent(t, workflow.Chain(workflow.Start, asker, handler))
	sess := newFakeSession()

	runFreshTurn(t, sess, a, "x")
	dropTypedSchema(t, sess, "approval")

	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approval", map[string]any{"approved": false}))), workflow.ErrInvalidResumeResponse)
	if got := handlerRuns.Load(); got != 0 {
		t.Fatalf("handler ran %d time(s) despite schema validation failure, want 0", got)
	}

	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approval", map[string]any{"approved": true}))), nil)
	if got := handlerRuns.Load(); got != 1 {
		t.Errorf("handler runs after valid retry = %d, want 1", got)
	}
}

// TestWorkflowAgent_Resume_StaleCorruptPauseDoesNotBlockLaterInterrupt
// covers a session whose old, already-answered pause event declared a
// schema that can no longer be decoded. That interrupt is consumed, so
// its unreadable contract must not block a later, unrelated resume.
func TestWorkflowAgent_Resume_StaleCorruptPauseDoesNotBlockLaterInterrupt(t *testing.T) {
	var handlerRuns atomic.Int32
	first := newNamedAskerNode("first_asker", "first", strictApprovalSchema())
	second := newNamedAskerNode("second_asker", "second", strictApprovalSchema())
	handler := newCountingHandlerNode("handler", &handlerRuns)

	a := makeAgent(t, workflow.Chain(workflow.Start, first, second, handler))
	sess := newFakeSession()

	// Pause at "first", answer it, and run to the "second" pause.
	runFreshTurn(t, sess, a, "x")
	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("first", map[string]any{"approved": true}))), nil)

	// Corrupt the already-answered "first" schema, leaving the pending
	// "second" interrupt untouched.
	dropTypedSchema(t, sess, "first")
	overwriteResponseSchema(t, sess, "first", "not-a-schema")

	// The stale corrupt record must not block the pending interrupt.
	drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("second", map[string]any{"approved": true}))), nil)
	if got := handlerRuns.Load(); got != 1 {
		t.Fatalf("handler runs after the pending resume = %d, want 1", got)
	}
}

// newNamedAskerNode is newAskerNode with a caller-chosen node name so a
// workflow can hold two independent askers.
func newNamedAskerNode(name, interruptID string, schema *jsonschema.Schema) *hitlNode {
	return newHitlNode(name, func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
		yield(workflow.NewRequestInputEvent(ctx, session.RequestInput{
			InterruptID:    interruptID,
			Message:        "decide",
			ResponseSchema: schema,
		}), nil)
	})
}
