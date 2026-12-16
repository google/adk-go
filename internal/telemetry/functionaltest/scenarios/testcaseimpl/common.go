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

// Package testcaseimpl turns a scenario from the testcasedata packages into
// the agents, models and tools it drives, and runs it through a real Runner.
// Each scenario's builder is in the file named for it.
package testcaseimpl

import (
	"slices"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata"
	compactiondata "google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata/compaction"
	"google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata/delegation"
	"google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata/dynamicworkflow"
	"google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata/streaming"
	"google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata/toolcall"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

const (
	appName = "test_app"
	userID  = "test_user"
	prompt  = "hello"
)

type scenarioSetup struct {
	root       agent.Agent
	runCfg     agent.RunConfig
	compaction *compaction.Config
	seedEvents []*session.Event
}

// Run drives s through one user turn of a real Runner, backed by an in-memory
// session service, and returns the first error the run yields. Failing to set
// the run up fails t instead.
//
// Mirrors functional_test_helpers.run_agent_scenario in adk-python.
func Run(t *testing.T, s testcasedata.Scenario) error {
	t.Helper()
	ctx := t.Context()
	setup := build(t, s)

	sessSvc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:        appName,
		Agent:          setup.root,
		SessionService: sessSvc,
		Compaction:     setup.compaction,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	sess, err := sessSvc.Create(ctx, &session.CreateRequest{AppName: appName, UserID: userID})
	if err != nil {
		t.Fatalf("session create: %v", err)
	}
	for _, ev := range setup.seedEvents {
		if err := sessSvc.AppendEvent(ctx, sess.Session, ev); err != nil {
			t.Fatalf("seed event append: %v", err)
		}
	}

	msg := genai.NewContentFromText(prompt, genai.RoleUser)
	for _, runErr := range r.Run(ctx, userID, sess.Session.ID(), msg, setup.runCfg) {
		if runErr != nil {
			return runErr
		}
	}
	return nil
}

// Token usage the mock model reports, with counts from adk-python's
// tests/unittests/telemetry/functional/scenarios/conversation.py. Within a
// scenario every count is distinct, so a golden shows which call a number
// came from.

// firstCallUsage is the usage of a scenario's first model call.
func firstCallUsage() *genai.GenerateContentResponseUsageMetadata {
	return textUsage(100, 40, 20, 5)
}

// secondCallUsage is the usage of a scenario's second model call.
func secondCallUsage() *genai.GenerateContentResponseUsageMetadata {
	return textUsage(150, 60, 35, 15)
}

// delegateCallUsage is the usage of the delegate agent's model call.
func delegateCallUsage() *genai.GenerateContentResponseUsageMetadata {
	return textUsage(70, 30, 10, 3)
}

// streamChunkUsage is the usage each streamed chunk reports.
func streamChunkUsage() *genai.GenerateContentResponseUsageMetadata {
	return textUsage(150, 60, 35, 15)
}

// textUsage is a usage report whose breakdowns mark the prompt, cached and
// candidates tokens as text. Reasoning tokens have no breakdown.
func textUsage(prompt, cached, candidates, thoughts int32) *genai.GenerateContentResponseUsageMetadata {
	text := func(n int32) []*genai.ModalityTokenCount {
		return []*genai.ModalityTokenCount{{Modality: genai.MediaModalityText, TokenCount: n}}
	}
	return &genai.GenerateContentResponseUsageMetadata{
		PromptTokenCount:        prompt,
		PromptTokensDetails:     text(prompt),
		CachedContentTokenCount: cached,
		CacheTokensDetails:      text(cached),
		CandidatesTokenCount:    candidates,
		CandidatesTokensDetails: text(candidates),
		ThoughtsTokenCount:      thoughts,
		TotalTokenCount:         prompt + candidates + thoughts,
	}
}

// Cases returns every case of every scenario build knows.
func Cases() []testcasedata.Case {
	return slices.Concat(toolcall.Matrix(), streaming.Matrix(), delegation.Matrix(), dynamicworkflow.Matrix(), compactiondata.Matrix())
}

// build returns the scenario setup s runs.
func build(t *testing.T, s testcasedata.Scenario) scenarioSetup {
	t.Helper()
	switch s := s.(type) {
	case toolcall.Scenario:
		return scenarioSetup{root: newToolCall(t, s)}
	case streaming.Scenario:
		return scenarioSetup{root: newStreaming(t), runCfg: agent.RunConfig{StreamingMode: agent.StreamingModeSSE}}
	case delegation.Scenario:
		return scenarioSetup{root: newDelegation(t)}
	case dynamicworkflow.Scenario:
		return scenarioSetup{root: newDynamicWorkflow(t, s)}
	case compactiondata.Scenario:
		return newCompactionScenario(t, s)
	}
	t.Fatalf("no scaffolding for scenario %T", s)
	return scenarioSetup{}
}
