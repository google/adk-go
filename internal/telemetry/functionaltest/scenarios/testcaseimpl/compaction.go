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

package testcaseimpl

import (
	"fmt"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	compactiondata "google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata/compaction"
	"google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata/toolcall"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
	"google.golang.org/adk/v2/workflow"
)

const (
	compactionSeedInvocations   = 3
	compactionTokenThreshold    = 300
	compactionSeedPromptTokens  = 500 // exceeds compactionTokenThreshold so compaction fires once on seeded history
	compactionUnreachableTokens = 1_000_000
)

func newCompactionScenario(t *testing.T, s compactiondata.Scenario) (*runner.Runner, session.Session, agent.RunConfig) {
	t.Helper()

	summarizerModel := &testutil.MockModel{
		Backend:   genai.BackendGeminiAPI,
		Responses: []*genai.Content{{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "a summary of the earlier turns"}}}},
	}
	summarizer, err := compaction.NewLLMSummarizer(compaction.LLMSummarizerConfig{Model: summarizerModel})
	if err != nil {
		t.Fatalf("NewLLMSummarizer: %v", err)
	}

	var cfg *compaction.Config
	switch s.Setup {
	case compactiondata.SlidingWindow:
		cfg = &compaction.Config{
			Summarizer:         summarizer,
			CompactionInterval: compactionSeedInvocations,
		}
	case compactiondata.TokenThreshold:
		cfg = &compaction.Config{
			Summarizer:     summarizer,
			TokenThreshold: compactionTokenThreshold,
			// Go's compaction.Config requires EventRetentionSize > 0 with TokenThreshold (unlike adk-python's 0).
			EventRetentionSize: 1,
		}
	case compactiondata.Untriggered:
		cfg = &compaction.Config{
			Summarizer:         summarizer,
			TokenThreshold:     compactionUnreachableTokens,
			EventRetentionSize: 1,
		}
	default:
		t.Fatalf("unknown compaction setup %q", s.Setup)
	}

	root := newToolCall(t, toolcall.Scenario{Failure: toolcall.NoFailure})
	if s.WorkflowRoot {
		someNode := workflow.NewFunctionNode("some_node", func(_ agent.Context, in string) (string, error) {
			return in, nil
		}, workflow.NodeConfig{})
		nestedWf, err := workflowagent.New(workflowagent.Config{
			Name:  "my_nested_workflow",
			Edges: workflow.Chain(workflow.Start, someNode),
		})
		if err != nil {
			t.Fatalf("workflowagent.New(nested): %v", err)
		}
		nestedNode, err := workflow.NewAgentNode(nestedWf, workflow.NodeConfig{})
		if err != nil {
			t.Fatalf("NewAgentNode(nested): %v", err)
		}
		agentNode, err := workflow.NewAgentNode(root, workflow.NodeConfig{})
		if err != nil {
			t.Fatalf("NewAgentNode(agent): %v", err)
		}
		root, err = workflowagent.New(workflowagent.Config{
			Name:  "my_workflow",
			Edges: workflow.Chain(workflow.Start, nestedNode, agentNode),
		})
		if err != nil {
			t.Fatalf("workflowagent.New(root): %v", err)
		}
	}

	sessSvc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:        appName,
		Agent:          root,
		SessionService: sessSvc,
		Compaction:     cfg,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	sess, err := sessSvc.Create(t.Context(), &session.CreateRequest{AppName: appName, UserID: userID})
	if err != nil {
		t.Fatalf("session create: %v", err)
	}
	for _, ev := range seededCompactionHistory(t) {
		if err := sessSvc.AppendEvent(t.Context(), sess.Session, ev); err != nil {
			t.Fatalf("seed event append: %v", err)
		}
	}
	return r, sess.Session, agent.RunConfig{}
}

func seededCompactionHistory(t *testing.T) []*session.Event {
	t.Helper()
	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	events := make([]*session.Event, 0, compactionSeedInvocations*2)
	for i := range compactionSeedInvocations {
		invID := fmt.Sprintf("seeded-invocation-%d", i)
		userEv := session.NewEvent(t.Context(), invID)
		userEv.Timestamp = base.Add(time.Duration(i*2+1) * time.Second)
		userEv.Author = "user"
		userEv.Content = genai.NewContentFromText(fmt.Sprintf("question %d", i), genai.RoleUser)
		events = append(events, userEv)

		modelEv := session.NewEvent(t.Context(), invID)
		modelEv.Timestamp = base.Add(time.Duration(i*2+2) * time.Second)
		modelEv.Author = "some_root_agent"
		modelEv.Content = genai.NewContentFromText(fmt.Sprintf("answer %d", i), genai.RoleModel)
		modelEv.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount: compactionSeedPromptTokens,
		}
		events = append(events, modelEv)
	}
	return events
}
