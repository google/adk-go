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

package workflow_test

import (
	"encoding/json"
	"testing"

	"github.com/google/go-cmp/cmp"

	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// TestNewRequestInputEvent_ArgsWithoutMessageOrSchema checks that the
// adk_request_input call of a request with no message and no response schema
// carries all four keys, each absent value as null.
//
// Fails if message is written as "" instead of nil, the schema key is left
// out when there is no schema, or it is spelled "responseSchema".
func TestNewRequestInputEvent_ArgsWithoutMessageOrSchema(t *testing.T) {
	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{InvocationID: "inv-1"})

	ev := workflow.NewRequestInputEvent(ctx, session.RequestInput{InterruptID: "r1"})

	if ev.Content == nil || len(ev.Content.Parts) != 1 || ev.Content.Parts[0].FunctionCall == nil {
		t.Fatalf("NewRequestInputEvent() content = %+v, want one function call", ev.Content)
	}
	args := ev.Content.Parts[0].FunctionCall.Args
	want := map[string]any{"interruptId": "r1", "message": nil, "payload": nil, "response_schema": nil}
	if diff := cmp.Diff(want, args); diff != "" {
		t.Errorf("call args (-want +got):\n%s", diff)
	}
	got, err := json.Marshal(args)
	if err != nil {
		t.Fatalf("json.Marshal(args) error = %v", err)
	}
	if wantJSON := `{"interruptId":"r1","message":null,"payload":null,"response_schema":null}`; string(got) != wantJSON {
		t.Errorf("json.Marshal(args) = %s, want %s", got, wantJSON)
	}
}
