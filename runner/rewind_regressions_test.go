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

package runner_test

import (
	"context"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
	"google.golang.org/adk/v2/workflow"
)

type slidingEchoSummarizer struct {
	mu   sync.Mutex
	seen []string
}

func (s *slidingEchoSummarizer) SummarizeEvents(_ context.Context, events []*session.Event) (compaction.SummarizeResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var parts []string
	for _, ev := range events {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p != nil && p.Text != "" {
				parts = append(parts, p.Text)
			}
		}
	}
	joined := strings.Join(parts, " | ")
	s.seen = append(s.seen, joined)
	return compaction.SummarizeResult{
		Content: genai.NewContentFromText("SUMMARY: "+joined, genai.RoleModel),
	}, nil
}

// rewindSeed returns an event of invocation inv by author with content.
func rewindSeed(inv, author string, content *genai.Content) *session.Event {
	ev := session.NewEvent(context.Background(), inv)
	ev.Author = author
	ev.Content = content
	return ev
}

// rewindEvent returns a rewind event that removes invocation target.
func rewindEvent(target string) *session.Event {
	ev := rewindSeed("rewind-"+target, "user", nil)
	ev.Actions.RewindBeforeInvocationID = target
	return ev
}

// appendToNodeTestSession appends evs to the node test session in svc.
func appendToNodeTestSession(t *testing.T, svc session.Service, evs ...*session.Event) {
	t.Helper()
	ctx := t.Context()
	resp, err := svc.Get(ctx, &session.GetRequest{AppName: nodeTestApp, UserID: nodeTestUser, SessionID: nodeTestSession})
	if err != nil {
		t.Fatalf("Get() error = %v", err)
	}
	for _, ev := range evs {
		if err := svc.AppendEvent(ctx, resp.Session, ev); err != nil {
			t.Fatalf("AppendEvent() error = %v", err)
		}
	}
}

func TestRewind_SlidingWindowCompactionSkipsRewoundTurns(t *testing.T) {
	ctx := t.Context()
	svc := session.InMemoryService()
	newNodeTestSession(t, ctx, svc)
	appendToNodeTestSession(t, svc,
		rewindSeed("inv1", "user", genai.NewContentFromText("hello", genai.RoleUser)),
		rewindSeed("inv1", "agent", genai.NewContentFromText("hi", genai.RoleModel)),
		rewindSeed("inv_to_rewind", "user", genai.NewContentFromText("SECRET_REWOUND_CONTENT", genai.RoleUser)),
		rewindSeed("inv_to_rewind", "agent", genai.NewContentFromText("acknowledged", genai.RoleModel)),
		rewindEvent("inv_to_rewind"),
	)

	summarizer := &slidingEchoSummarizer{}
	m := &scriptedModel{responses: []*genai.Content{
		genai.NewContentFromText("turn 2 reply", genai.RoleModel),
		genai.NewContentFromText("turn 3 reply", genai.RoleModel),
	}}
	root, err := llmagent.New(llmagent.Config{Name: "agent", Model: m})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:        nodeTestApp,
		Agent:          root,
		SessionService: svc,
		Compaction: &compaction.Config{
			CompactionInterval: 2,
			OverlapSize:        0,
			Summarizer:         summarizer,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"next", "again"} {
		for _, err := range r.Run(ctx, nodeTestUser, nodeTestSession, userText(text), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run(%q) error = %v", text, err)
			}
		}
	}

	if len(summarizer.seen) == 0 {
		t.Fatal("summarizer was never called")
	}
	for _, s := range summarizer.seen {
		if strings.Contains(s, "SECRET_REWOUND_CONTENT") {
			t.Errorf("summarizer was fed rewound content: %q", s)
		}
	}
}

func TestRewind_StaleApprovalDoesNotRunWorkflowHandler(t *testing.T) {
	ctx := t.Context()
	asker := newHitlAsker("asker", "", false)
	var handlerRuns atomic.Int32
	handler := workflow.NewFunctionNode("handler", func(_ agent.Context, input string) (string, error) {
		handlerRuns.Add(1)
		return "sent:" + input, nil
	}, workflow.NodeConfig{})
	wfAgent, err := workflowagent.New(workflowagent.Config{
		Name:  workflowAgentName,
		Edges: workflow.Chain(workflow.Start, asker, handler),
	})
	if err != nil {
		t.Fatal(err)
	}
	svc := session.InMemoryService()
	newNodeTestSession(t, ctx, svc)
	r := newNodeTestRunner(t, wfAgent, svc)

	turn1 := drainRunner(t, r.Run(ctx, nodeTestUser, nodeTestSession, userText("draft"), agent.RunConfig{}))
	callID, callName := findLongRunningInterrupt(turn1)
	if callID == "" {
		t.Fatalf("no interrupt in turn 1")
	}
	appendToNodeTestSession(t, svc, rewindEvent(turn1[0].InvocationID))

	// The test asks only whether the handler ran, so an error from the
	// resume is logged rather than failed.
	for _, err := range r.Run(ctx, nodeTestUser, nodeTestSession, resumeContent(callID, callName, "approve"), agent.RunConfig{}) {
		if err != nil {
			t.Logf("resume after rewind: %v", err)
		}
	}
	if n := handlerRuns.Load(); n > 0 {
		t.Errorf("handler ran %d time(s) after its approval request was rewound", n)
	}
}
