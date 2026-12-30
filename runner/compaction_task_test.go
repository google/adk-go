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
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// TestRunner_MessageAfterFinishedTaskIsSummarized sends a message when the last
// stored event is the summary of a task that has already finished. The message
// is for the root agent, not for that task.
func TestRunner_MessageAfterFinishedTaskIsSummarized(t *testing.T) {
	var clock atomic.Int64
	ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return time.Unix(clock.Add(1), 0) })
	text := func(s string) *genai.Content { return genai.NewContentFromText(s, genai.RoleModel) }
	call := func(name, arg string) *genai.Content {
		return genai.NewContentFromFunctionCall(name, map[string]any{arg: "x"}, genai.RoleModel)
	}

	task, err := llmagent.New(llmagent.Config{
		Name:  "collector",
		Mode:  llmagent.ModeTask,
		Model: &testutil.MockModel{Responses: []*genai.Content{call("finish_task", "result")}},
	})
	if err != nil {
		t.Fatalf("llmagent.New(collector) error = %v", err)
	}
	// Only the first turn reports a prompt over the threshold. The second turn
	// then summarizes the delegation, and the third summarizes the task.
	rootModel := &testutil.MockModel{
		Responses: []*genai.Content{call("collector", "request"), text("a1"), text("a2"), text("a3"), text("a4")},
		Usage:     []*genai.GenerateContentResponseUsageMetadata{nil, {PromptTokenCount: 2000}, {PromptTokenCount: 10}, {PromptTokenCount: 10}},
	}
	root, err := llmagent.New(llmagent.Config{Name: "root", Model: rootModel, SubAgents: []agent.Agent{task}})
	if err != nil {
		t.Fatalf("llmagent.New(root) error = %v", err)
	}
	summarizer, err := compaction.NewLLMSummarizer(compaction.LLMSummarizerConfig{
		Model: &testutil.MockModel{Responses: slices.Repeat([]*genai.Content{text("summary")}, 4)},
	})
	if err != nil {
		t.Fatalf("compaction.NewLLMSummarizer() error = %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             root,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		Compaction:        &compaction.Config{CompactionInterval: 1, TokenThreshold: 1000, EventRetentionSize: 1, Summarizer: summarizer},
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	for _, msg := range []string{"q1", "q2", "q3", "q4"} {
		for _, err := range r.Run(ctx, "user", "session", genai.NewContentFromText(msg, genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run(%q) error = %v", msg, err)
			}
		}
	}
	contents := rootModel.Requests[len(rootModel.Requests)-1].Contents
	if got := contents[len(contents)-1].Parts[0].Text; got != "q4" {
		t.Errorf("last content sent to the root agent = %q, want %q", got, "q4")
	}
}
