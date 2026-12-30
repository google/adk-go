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

package classifier_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// runSelfLoopingClassifier runs a workflow whose classifier node always
// routes back to itself ("technical"), so without a model-call budget the
// run never terminates on its own. The context timeout is only a guard so a
// regression fails this test instead of hanging it forever.
func runSelfLoopingClassifier(t *testing.T, node *classifier.Node, cfg agent.RunConfig, timeout time.Duration) error {
	t.Helper()
	doneNode, _ := newCapturingNode("billing", "")
	edges := []workflow.Edge{
		{From: workflow.Start, To: node},
		{From: node, To: node, Route: workflow.StringRoute("technical")},
		{From: node, To: doneNode, Route: workflow.StringRoute("billing")},
	}
	wfAgent, err := workflowagent.New(workflowagent.Config{Name: "wf", Edges: edges})
	if err != nil {
		t.Fatalf("workflowagent.New() unexpected error: %v", err)
	}
	ss := session.InMemoryService()
	createResp, err := ss.Create(t.Context(), &session.CreateRequest{
		AppName: "test_app",
		UserID:  "user_1",
	})
	if err != nil {
		t.Fatalf("ss.Create() unexpected error: %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:        "test_app",
		Agent:          wfAgent,
		SessionService: ss,
	})
	if err != nil {
		t.Fatalf("runner.New() unexpected error: %v", err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), timeout)
	defer cancel()
	for _, runErr := range r.Run(ctx, "user_1", createResp.Session.ID(), genai.NewContentFromText("loop", genai.RoleUser), cfg) {
		if runErr != nil {
			return runErr
		}
	}
	return nil
}

func TestClassifierNodeCountsAgainstMaxLLMCalls(t *testing.T) {
	fc := &fixedClassifier{answer: choiceAnswer("technical")}
	node, err := classifier.NewNode(classifier.NodeConfig{
		Name:       "triage",
		Classifier: fc,
		Question:   triageQuestion,
	})
	if err != nil {
		t.Fatalf("NewNode() unexpected error: %v", err)
	}

	err = runSelfLoopingClassifier(t, node, agent.RunConfig{MaxLLMCalls: 3}, 15*time.Second)
	if !errors.Is(err, agent.ErrLLMCallsLimitExceeded) {
		t.Fatalf("run error = %v, want it to wrap ErrLLMCallsLimitExceeded", err)
	}
	if got := len(fc.calls); got != 3 {
		t.Errorf("classifier calls = %d, want exactly the budget of 3", got)
	}
}

func TestClassifierNodeLimitErrorIsNotRetried(t *testing.T) {
	fc := &fixedClassifier{answer: choiceAnswer("technical")}
	node, err := classifier.NewNode(classifier.NodeConfig{
		Name:       "triage",
		Classifier: fc,
		Question:   triageQuestion,
		NodeConfig: workflow.NodeConfig{RetryConfig: workflow.DefaultRetryConfig()},
	})
	if err != nil {
		t.Fatalf("NewNode() unexpected error: %v", err)
	}

	start := time.Now()
	err = runSelfLoopingClassifier(t, node, agent.RunConfig{MaxLLMCalls: 2}, 15*time.Second)
	if !errors.Is(err, agent.ErrLLMCallsLimitExceeded) {
		t.Fatalf("run error = %v, want it to wrap ErrLLMCallsLimitExceeded", err)
	}
	if got := len(fc.calls); got != 2 {
		t.Errorf("classifier calls = %d, want exactly the budget of 2", got)
	}
	if elapsed := time.Since(start); elapsed > 10*time.Second {
		t.Errorf("run took %v; a limit error retried with backoff would take far longer", elapsed)
	}
}

// With no limit (MaxLLMCalls: -1) the budget check must never stop the
// loop: the run ends only when the test guard context expires.
func TestClassifierNodeUnlimitedBudgetKeepsLooping(t *testing.T) {
	fc := &fixedClassifier{answer: choiceAnswer("technical")}
	node, err := classifier.NewNode(classifier.NodeConfig{
		Name:       "triage",
		Classifier: fc,
		Question:   triageQuestion,
	})
	if err != nil {
		t.Fatalf("NewNode() unexpected error: %v", err)
	}

	err = runSelfLoopingClassifier(t, node, agent.RunConfig{MaxLLMCalls: -1}, time.Second)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("run error = %v, want the guard context deadline, not a limit error", err)
	}
	if got := len(fc.calls); got < 10 {
		t.Errorf("classifier calls = %d, want the loop to keep going past 10 with no limit", got)
	}
}
