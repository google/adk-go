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

package runner

import (
	"context"
	"iter"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/adklog"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/logctx"
	"google.golang.org/adk/v2/internal/testutil/logtest"
	"google.golang.org/adk/v2/session"
)

// logAgent returns an agent that writes a record named after itself, then
// runs each of subs in turn.
func logAgent(t *testing.T, name string, subs ...agent.Agent) agent.Agent {
	t.Helper()
	return must(agent.New(agent.Config{
		Name:      name,
		SubAgents: subs,
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{func(ctx agent.Context) (*genai.Content, error) {
			adklog.Warn(ctx, name+" callback")
			return nil, nil
		}},
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				adklog.Warn(ctx, name)
				for _, sub := range subs {
					for ev, err := range sub.Run(ctx) {
						if !yield(ev, err) {
							return
						}
					}
				}
			}
		},
	}))
}

func newLogRunner(t *testing.T, appName string, root agent.Agent) *Runner {
	t.Helper()
	r, err := New(Config{
		AppName:           appName,
		Agent:             root,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	return r
}

func runAll(t *testing.T, ctx context.Context, r *Runner, sessionID string) {
	t.Helper()
	for _, err := range r.Run(ctx, "u", sessionID, genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}
}

// invocationKeys are the attributes every record of an invocation carries
// exactly once.
var invocationKeys = []string{"adk_app_name", "adk_invocation_id", "gen_ai.conversation.id", "gen_ai.agent.name"}

// checkRecord fails t unless r carries each of invocationKeys and request_id
// exactly once, with the app, session and agent given, and returns its
// invocation ID.
func checkRecord(t *testing.T, r logtest.Record, appName, sessionID, agentName string) string {
	t.Helper()
	for _, key := range append(invocationKeys, "request_id") {
		if n := r.Count(key); n != 1 {
			t.Errorf("%q: %s appears %d times, want once", r.Message, key, n)
		}
	}
	v := r.Values()
	got := map[string]any{"adk_app_name": v["adk_app_name"], "gen_ai.conversation.id": v["gen_ai.conversation.id"], "gen_ai.agent.name": v["gen_ai.agent.name"]}
	want := map[string]any{"adk_app_name": appName, "gen_ai.conversation.id": sessionID, "gen_ai.agent.name": agentName}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("%q attributes mismatch (-want +got):\n%s", r.Message, diff)
	}
	if r.Count("adk_branch") != 0 {
		t.Errorf("%q carries adk_branch, want none for an empty branch", r.Message)
	}
	id, _ := v["adk_invocation_id"].(string)
	return id
}

// TestRunLoggerAttributes pins the invocation attributes on records an agent
// writes, in its run and in its callbacks, as the agent changes. Each record
// carries the running agent's name once, and the attribute the caller added
// before Run.
func TestRunLoggerAttributes(t *testing.T) {
	logger, rec := logtest.New(nil)
	ctx := adklog.With(logctx.NewContext(t.Context(), logger), "request_id", "r-1")
	root := logAgent(t, "root", logAgent(t, "child", logAgent(t, "grandchild")))

	runAll(t, ctx, newLogRunner(t, "app", root), "s-1")

	wantAgents := map[string]string{
		"root callback": "root", "root": "root",
		"child callback": "child", "child": "child",
		"grandchild callback": "grandchild", "grandchild": "grandchild",
	}
	records := rec.Records()
	if len(records) != len(wantAgents) {
		t.Fatalf("got records %q, want one per agent and callback", rec.Messages())
	}
	invocationIDs := map[string]bool{}
	for _, r := range records {
		invocationIDs[checkRecord(t, r, "app", "s-1", wantAgents[r.Message])] = true
		if got := r.Values()["adk_logger"]; got != "adk.runner" {
			t.Errorf("%q adk_logger = %v, want adk.runner", r.Message, got)
		}
	}
	if len(invocationIDs) != 1 || invocationIDs[""] {
		t.Errorf("invocation IDs = %v, want one non-empty ID", invocationIDs)
	}
}

// TestNestedRunLoggerAttributes pins that a Run nested in another, as an agent
// tool's is, records its own invocation's attributes once, derived from the
// application logger rather than from the enclosing invocation's.
func TestNestedRunLoggerAttributes(t *testing.T) {
	logger, rec := logtest.New(nil)
	ctx := adklog.With(logctx.NewContext(t.Context(), logger), "request_id", "r-1")
	inner := newLogRunner(t, "inner_app", logAgent(t, "tool_agent"))
	outer := must(agent.New(agent.Config{
		Name: "outer",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {
				adklog.Warn(ctx, "outer")
				runAll(t, ctx, inner, "inner-session")
			}
		},
	}))

	runAll(t, ctx, newLogRunner(t, "app", outer), "s-1")

	records := rec.Records()
	if len(records) != 3 {
		t.Fatalf("got records %q, want outer, tool_agent callback and tool_agent", rec.Messages())
	}
	outerID := checkRecord(t, records[0], "app", "s-1", "outer")
	for _, r := range records[1:] {
		if innerID := checkRecord(t, r, "inner_app", "inner-session", "tool_agent"); innerID == outerID {
			t.Errorf("%q has the outer invocation's ID %q", r.Message, outerID)
		}
	}
}

// TestRunLiveLoggerAttributes pins that RunLive attaches the invocation
// attributes too.
func TestRunLiveLoggerAttributes(t *testing.T) {
	logger, rec := logtest.New(nil)
	ctx := adklog.With(logctx.NewContext(t.Context(), logger), "request_id", "r-1")
	root := &mockLiveAgent{
		Agent: logAgent(t, "root"),
		runLiveFn: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			adklog.Warn(ic, "live")
			return &dummyLiveSession{}, func(func(*session.Event, error) bool) {}, nil
		},
	}
	r := newLogRunner(t, "app", root)

	_, events, err := r.RunLive(ctx, "u", "s-1", agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive() error = %v", err)
	}
	for _, err := range events {
		if err != nil {
			t.Fatalf("RunLive events error = %v", err)
		}
	}

	records := rec.Records()
	if len(records) != 1 {
		t.Fatalf("got records %q, want the live record", rec.Messages())
	}
	checkRecord(t, records[0], "app", "s-1", "root")
}
