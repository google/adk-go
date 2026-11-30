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
	"sync/atomic"
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// newRawAskerNode returns a node that raises an adk_request_input call with ID
// interruptID whose arguments hold schema under key, and no RequestedInput, as
// a session stored by a session service or by another runtime holds it.
func newRawAskerNode(interruptID, key string, schema any) *hitlNode {
	return newHitlNode("asker", func(ctx agent.Context, _ any, yield func(*session.Event, error) bool) {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Content = &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
			ID:   interruptID,
			Name: workflow.WorkflowInputFunctionCallName,
			Args: map[string]any{"interruptId": interruptID, "message": "decide", "payload": nil, key: schema},
		}}}}
		ev.LongRunningToolIDs = []string{interruptID}
		yield(ev, nil)
	})
}

// approvalSchemaMap is approvalSchema in the JSON form a session service
// decodes it to.
func approvalSchemaMap() map[string]any {
	return map[string]any{
		"type":       "object",
		"properties": map[string]any{"approved": map[string]any{"type": "boolean"}},
		"required":   []any{"approved"},
	}
}

// TestWorkflowAgent_Resume_StoredSchemaUnderEitherKey checks that an answer
// is validated against the schema in the arguments of a stored
// adk_request_input call, whether the call holds it under "response_schema"
// or "responseSchema", and as a map or as a *jsonschema.Schema: an answer the
// schema rejects fails the turn with ErrInvalidResumeResponse and runs no
// successor, and a valid answer then reaches the successor.
//
// Fails if the reader reads only one of the two keys, or ignores the map form
// a schema takes after a session service encodes it.
func TestWorkflowAgent_Resume_StoredSchemaUnderEitherKey(t *testing.T) {
	for _, tc := range []struct {
		name   string
		key    string
		schema any
	}{
		{name: "response_schema map", key: workflow.ResponseSchemaArg, schema: approvalSchemaMap()},
		{name: "response_schema struct", key: workflow.ResponseSchemaArg, schema: approvalSchema()},
		{name: "responseSchema map", key: "responseSchema", schema: approvalSchemaMap()},
		{name: "responseSchema struct", key: "responseSchema", schema: approvalSchema()},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var handlerRuns atomic.Int32
			var handlerInput atomic.Value
			handler := workflow.NewFunctionNode("handler", func(_ agent.Context, input map[string]any) (any, error) {
				handlerRuns.Add(1)
				handlerInput.Store(input)
				return nil, nil
			}, workflow.NodeConfig{})
			a := makeAgent(t, workflow.Chain(workflow.Start, newRawAskerNode("approval", tc.key, tc.schema), handler))
			sess := newFakeSession()
			runFreshTurn(t, sess, a, "x")

			drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approval", map[string]any{"approved": "yes"}))), workflow.ErrInvalidResumeResponse)
			if got := handlerRuns.Load(); got != 0 {
				t.Fatalf("handler runs after the rejected answer = %d, want 0", got)
			}

			drainAgent(t, sess, a.Run(newMockCtx(sess, a, resumeMessage("approval", map[string]any{"approved": true}))), nil)
			got, ok := handlerInput.Load().(map[string]any)
			if !ok || got["approved"] != true {
				t.Errorf("handler input = %v, want map with approved=true", handlerInput.Load())
			}
		})
	}
}

// TestNewRequestInputEvent_SchemaArg checks that a request with a response
// schema puts the schema under ResponseSchemaArg and the message as text.
//
// Fails if the schema is written under another key or the message is dropped.
func TestNewRequestInputEvent_SchemaArg(t *testing.T) {
	sess := newFakeSession()
	a := makeAgent(t, workflow.Chain(workflow.Start, newAskerNode("approval", "decide", approvalSchema())))
	events := runFreshTurn(t, sess, a, "x")

	var args map[string]any
	for _, ev := range events {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == workflow.WorkflowInputFunctionCallName {
				args = p.FunctionCall.Args
			}
		}
	}
	if args == nil {
		t.Fatal("no adk_request_input call in the first turn")
	}
	if sc, ok := args[workflow.ResponseSchemaArg].(*jsonschema.Schema); !ok || sc.Type != "object" {
		t.Errorf("args[%q] = %#v, want the approval schema", workflow.ResponseSchemaArg, args[workflow.ResponseSchemaArg])
	}
	if _, ok := args["responseSchema"]; ok {
		t.Errorf("args hold %q, want only %q", "responseSchema", workflow.ResponseSchemaArg)
	}
	if args["message"] != "decide" {
		t.Errorf(`args["message"] = %#v, want "decide"`, args["message"])
	}
}
