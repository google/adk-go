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
	skilldata "google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata/skill"
	"google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata/streaming"
	"google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata/toolcall"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

const (
	appName = "test_app"
	userID  = "test_user"
	prompt  = "hello"
)

// Run drives s through one user turn of a real Runner, backed by an in-memory
// session service, and returns the first error the run yields. Failing to set
// the run up fails t instead.
//
// Mirrors functional_test_helpers.run_agent_scenario in adk-python.
func Run(t *testing.T, s testcasedata.Scenario) error {
	t.Helper()
	ctx := t.Context()
	r, sess, cfg := build(t, s)

	msg := genai.NewContentFromText(prompt, genai.RoleUser)
	for _, runErr := range r.Run(ctx, userID, sess.ID(), msg, cfg) {
		if runErr != nil {
			return runErr
		}
	}
	return nil
}

func newDefaultRunner(t *testing.T, root agent.Agent) (*runner.Runner, session.Session) {
	t.Helper()
	sessSvc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:        appName,
		Agent:          root,
		SessionService: sessSvc,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	sess, err := sessSvc.Create(t.Context(), &session.CreateRequest{AppName: appName, UserID: userID})
	if err != nil {
		t.Fatalf("session create: %v", err)
	}
	return r, sess.Session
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
	return slices.Concat(toolcall.Matrix(), streaming.Matrix(), delegation.Matrix(), dynamicworkflow.Matrix(), compactiondata.Matrix(), skilldata.Matrix())
}

// build returns the runner, session, and run config s drives.
func build(t *testing.T, s testcasedata.Scenario) (*runner.Runner, session.Session, agent.RunConfig) {
	t.Helper()
	switch s := s.(type) {
	case toolcall.Scenario:
		r, sess := newDefaultRunner(t, newToolCall(t, s))
		return r, sess, agent.RunConfig{}
	case streaming.Scenario:
		r, sess := newDefaultRunner(t, newStreaming(t))
		return r, sess, agent.RunConfig{StreamingMode: agent.StreamingModeSSE}
	case delegation.Scenario:
		r, sess := newDefaultRunner(t, newDelegation(t))
		return r, sess, agent.RunConfig{}
	case dynamicworkflow.Scenario:
		r, sess := newDefaultRunner(t, newDynamicWorkflow(t, s))
		return r, sess, agent.RunConfig{}
	case compactiondata.Scenario:
		return newCompactionScenario(t, s)
	case skilldata.Scenario:
		r, sess := newDefaultRunner(t, newSkillScenario(t, s))
		return r, sess, agent.RunConfig{}
	}
	t.Fatalf("no scaffolding for scenario %T", s)
	return nil, nil, agent.RunConfig{}
}
