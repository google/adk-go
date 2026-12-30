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

package context

import (
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/logctx"
	"google.golang.org/adk/v2/internal/testutil/logtest"
	"google.golang.org/adk/v2/session"
)

// TestInvocationLogger pins the attributes NewInvocationContext attaches, and
// that WithICDelta replaces the agent and branch rather than appending to
// them, for code that holds the invocation context itself.
func TestInvocationLogger(t *testing.T) {
	logger, rec := logtest.New(nil)
	root, err := agent.New(agent.Config{Name: "root"})
	if err != nil {
		t.Fatal(err)
	}
	child, err := agent.New(agent.Config{Name: "child"})
	if err != nil {
		t.Fatal(err)
	}
	svc := session.InMemoryService()
	resp, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s-1"})
	if err != nil {
		t.Fatal(err)
	}
	ic := NewInvocationContext(logctx.NewContext(t.Context(), logger), InvocationContextParams{
		Session:      resp.Session,
		Agent:        root,
		InvocationID: "e-1",
	})
	branch := "root.child"
	next := ic.WithICDelta(&agent.InvocationContextDelta{Agent: &child, Branch: &branch})

	logctx.Logger(ic).WarnContext(ic, "root")
	logctx.Logger(next).WarnContext(next, "child")

	want := map[string]map[string]any{
		"root":  {"adk_app_name": "app", "adk_invocation_id": "e-1", "gen_ai.conversation.id": "s-1", "gen_ai.agent.name": "root"},
		"child": {"adk_app_name": "app", "adk_invocation_id": "e-1", "gen_ai.conversation.id": "s-1", "gen_ai.agent.name": "child", "adk_branch": "root.child"},
	}
	for _, r := range rec.Records() {
		got := r.Values()
		for k, v := range want[r.Message] {
			if got[k] != v || r.Count(k) != 1 {
				t.Errorf("%q: %s = %v (%d times), want %v once", r.Message, k, got[k], r.Count(k), v)
			}
		}
		delete(want, r.Message)
	}
	if len(want) != 0 {
		t.Errorf("missing records: %v", want)
	}
}

// TestInvocationLoggerWithoutSessionOrAgent pins that an invocation context
// built with neither, as many tests build one, still works.
func TestInvocationLoggerWithoutSessionOrAgent(t *testing.T) {
	logger, rec := logtest.New(nil)
	ic := NewInvocationContext(logctx.NewContext(t.Context(), logger), InvocationContextParams{InvocationID: "e-1"})

	logctx.Logger(ic).WarnContext(ic, "probe")

	records := rec.Records()
	if len(records) != 1 || records[0].Values()["adk_invocation_id"] != "e-1" {
		t.Errorf("records = %+v, want one with adk_invocation_id=e-1", records)
	}
}

// TestWithContextKeepsAttributesAddedInside pins that attributes added inside
// the invocation survive WithContext, which ADK calls with a context derived
// from the invocation.
func TestWithContextKeepsAttributesAddedInside(t *testing.T) {
	logger, rec := logtest.New(nil)
	ic := NewInvocationContext(logctx.NewContext(t.Context(), logger), InvocationContextParams{InvocationID: "e-1"})

	next := ic.WithContext(logctx.With(ic, "step", 1))
	logctx.Logger(next).WarnContext(next, "probe")

	records := rec.Records()
	if len(records) != 1 {
		t.Fatalf("got %d records, want 1", len(records))
	}
	if v := records[0].Values(); v["step"] != int64(1) || v["adk_invocation_id"] != "e-1" {
		t.Errorf("attributes = %v, want step=1 and adk_invocation_id=e-1", v)
	}
}
