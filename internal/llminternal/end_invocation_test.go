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

package llminternal_test

import (
	"errors"
	"iter"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/exp/authflow"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolauth"
)

type countingProcessToolset struct{ processCalls int }

var (
	_ tool.Toolset                  = (*countingProcessToolset)(nil)
	_ toolinternal.RequestProcessor = (*countingProcessToolset)(nil)
)

func (*countingProcessToolset) Name() string { return "counting_toolset" }

func (*countingProcessToolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) { return nil, nil }

func (t *countingProcessToolset) ProcessRequest(agent.Context, *model.LLMRequest) error {
	t.processCalls++
	return nil
}

func apiKeyAuthConfig(key string) toolauth.Config {
	return toolauth.Config{
		AuthScheme:    toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"},
		CredentialKey: key,
	}
}

func firstAuthRequestID(events []*session.Event) string {
	for _, ev := range events {
		for _, fc := range utils.FunctionCalls(ev.Content) {
			if fc.Name == toolauth.RequestCredentialFunctionCallName {
				return fc.ID
			}
		}
	}
	return ""
}

// TestAuthPreprocessorEndInvocation_SkipsLaterProcessorsAndToolsets verifies
// end-to-end that when authPreprocessor reruns a tool and that tool requests
// another credential (calling ctx.EndInvocation()), Flow.preprocess stops
// before running later processors (InstructionProvider) or toolsetPreprocess.
func TestAuthPreprocessorEndInvocation_SkipsLaterProcessorsAndToolsets(t *testing.T) {
	toolRuns := 0
	twoStepTool, err := functiontool.New(functiontool.Config{Name: "two_step_auth"}, func(ctx agent.Context, _ struct{}) (map[string]string, error) {
		toolRuns++
		cfg := apiKeyAuthConfig("cred_1")
		if toolRuns == 2 {
			cfg = apiKeyAuthConfig("cred_2")
		}
		if err := authflow.RequestCredential(ctx, &cfg); err != nil {
			return nil, err
		}
		return map[string]string{"status": "waiting"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New failed: %v", err)
	}

	instructionCalls := 0
	failInstructionOnResume := false
	toolset := &countingProcessToolset{}
	m := &testutil.MockModel{
		Responses: []*genai.Content{{
			Role:  genai.RoleModel,
			Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "fc_1", Name: "two_step_auth"}}},
		}},
	}
	root, err := llmagent.New(llmagent.Config{
		Name:     "root",
		Model:    m,
		Tools:    []tool.Tool{twoStepTool},
		Toolsets: []tool.Toolset{toolset},
		InstructionProvider: func(agent.ReadonlyContext) (string, error) {
			instructionCalls++
			if failInstructionOnResume {
				return "", errors.New("instructionsRequestProcessor should not run after authPreprocessor ended invocation")
			}
			return "Use two_step_auth.", nil
		},
	})
	if err != nil {
		t.Fatalf("llmagent.New failed: %v", err)
	}
	r := testutil.NewTestAgentRunner(t, root)

	// Turn 1: model calls two_step_auth, which requests cred_1.
	turn1, err := testutil.CollectEvents(r.Run(t, "s1", "go"))
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	firstAuthID := firstAuthRequestID(turn1)
	if firstAuthID == "" {
		t.Fatal("turn 1 did not emit adk_request_credential")
	}

	// Turn 2: answering cred_1 causes authPreprocessor to rerun two_step_auth,
	// which requests cred_2 and calls ctx.EndInvocation().
	failInstructionOnResume = true
	answer := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{{
			FunctionResponse: &genai.FunctionResponse{
				ID:       firstAuthID,
				Name:     toolauth.RequestCredentialFunctionCallName,
				Response: map[string]any{"authType": string(toolauth.CredentialTypeAPIKey), "apiKey": "secret-1"},
			},
		}},
	}
	turn2, err := testutil.CollectEvents(r.RunContent(t, "s1", answer))
	if err != nil {
		t.Fatalf("turn 2 failed: %v", err)
	}
	if firstAuthRequestID(turn2) == "" {
		t.Fatal("turn 2 did not emit second adk_request_credential")
	}
	if toolRuns != 2 || len(m.Requests) != 1 || instructionCalls != 1 || toolset.processCalls != 1 {
		t.Errorf("got (toolRuns:%d modelCalls:%d instructions:%d toolset:%d), want (2 1 1 1)",
			toolRuns, len(m.Requests), instructionCalls, toolset.processCalls)
	}
}

// TestAuthRequestEndInvocation_SkipsParallelTransferToAgent verifies that when
// a model emits a credential-requesting tool call alongside transfer_to_agent,
// ending the invocation skips the transfer target and its BeforeAgentCallbacks.
func TestAuthRequestEndInvocation_SkipsParallelTransferToAgent(t *testing.T) {
	authTool, err := functiontool.New(functiontool.Config{Name: "needs_auth"}, func(ctx agent.Context, _ struct{}) (map[string]string, error) {
		cfg := apiKeyAuthConfig("cred_1")
		if err := authflow.RequestCredential(ctx, &cfg); err != nil {
			return nil, err
		}
		return map[string]string{"status": "waiting"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New failed: %v", err)
	}

	subBeforeCalls := 0
	subAgent, err := agent.New(agent.Config{
		Name: "sub_agent",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(agent.Context) (*genai.Content, error) {
				subBeforeCalls++
				return genai.NewContentFromText("sub before callback ran", genai.RoleModel), nil
			},
		},
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatalf("agent.New failed: %v", err)
	}

	m := &testutil.MockModel{
		Responses: []*genai.Content{{
			Role: genai.RoleModel,
			Parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{ID: "fc_auth", Name: "needs_auth"}},
				{FunctionCall: &genai.FunctionCall{ID: "fc_transfer", Name: "transfer_to_agent", Args: map[string]any{"agent_name": "sub_agent"}}},
			},
		}},
	}
	root, err := llmagent.New(llmagent.Config{
		Name:      "root",
		Model:     m,
		Tools:     []tool.Tool{authTool},
		SubAgents: []agent.Agent{subAgent},
	})
	if err != nil {
		t.Fatalf("llmagent.New failed: %v", err)
	}

	events, err := testutil.CollectEvents(testutil.NewTestAgentRunner(t, root).Run(t, "s1", "go"))
	if err != nil {
		t.Fatalf("runner.Run failed: %v", err)
	}
	if firstAuthRequestID(events) == "" {
		t.Fatal("expected adk_request_credential event to be emitted")
	}
	for _, ev := range events {
		if ev.Author == "sub_agent" {
			t.Errorf("unexpected event %q authored by transfer target sub_agent", ev.ID)
		}
	}
	if subBeforeCalls != 0 {
		t.Errorf("sub_agent BeforeAgentCallbacks called %d times, want 0", subBeforeCalls)
	}
	if len(events) != 3 {
		t.Errorf("got %d events, want 3 (model calls, tool responses, adk_request_credential)", len(events))
	}
}
