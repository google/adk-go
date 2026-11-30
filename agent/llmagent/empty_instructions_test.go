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

package llmagent_test

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/testutil"
)

func newEmptyInstructionsAgent(t *testing.T, cfg llmagent.Config) agent.Agent {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q) error = %v", cfg.Name, err)
	}
	return a
}

// TestEmptyInstructions_AddNothingToSystemInstruction checks that an
// instruction or global instruction that resolves to "" leaves no empty part
// or separator in the system instruction, and no system instruction at all
// when nothing else contributes one.
func TestEmptyInstructions_AddNothingToSystemInstruction(t *testing.T) {
	t.Parallel()

	emptyProvider := func(agent.ReadonlyContext) (string, error) {
		return "", nil
	}

	tests := []struct {
		name         string
		cfg          llmagent.Config
		wantSysNil   bool
		wantSysText  string
		wantContents []*genai.Content
	}{
		{
			name: "empty_global_provider_with_agent_instruction",
			cfg: llmagent.Config{
				Name:                      "test_agent",
				GlobalInstruction:         "Ignored global fallback",
				GlobalInstructionProvider: emptyProvider,
				Instruction:               "Agent own",
				DisallowTransferToParent:  true,
				DisallowTransferToPeers:   true,
			},
			wantSysText:  "Agent own\n\nYou are an agent. Your internal name is \"test_agent\".",
			wantContents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
		},
		{
			name: "global_instruction_with_empty_agent_provider",
			cfg: llmagent.Config{
				Name:                     "test_agent",
				GlobalInstruction:        "Global own",
				Instruction:              "Ignored agent fallback",
				InstructionProvider:      emptyProvider,
				DisallowTransferToParent: true,
				DisallowTransferToPeers:  true,
			},
			wantSysText:  "Global own\n\nYou are an agent. Your internal name is \"test_agent\".",
			wantContents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
		},
		{
			name: "both_providers_empty_single_turn",
			cfg: llmagent.Config{
				Name:                      "test_agent",
				Mode:                      llmagent.ModeSingleTurn,
				GlobalInstructionProvider: emptyProvider,
				InstructionProvider:       emptyProvider,
				DisallowTransferToParent:  true,
				DisallowTransferToPeers:   true,
			},
			wantSysNil:   true,
			wantContents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			mockModel := &testutil.MockModel{
				Responses: []*genai.Content{
					genai.NewContentFromText("ok", genai.RoleModel),
				},
			}
			cfg := tc.cfg
			cfg.Model = mockModel
			runAgent := newEmptyInstructionsAgent(t, cfg)
			if cfg.Mode == llmagent.ModeSingleTurn {
				seq, err := sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{
						Name:      "seq",
						SubAgents: []agent.Agent{runAgent},
					},
				})
				if err != nil {
					t.Fatalf("sequentialagent.New() error = %v", err)
				}
				newEmptyInstructionsAgent(t, llmagent.Config{
					Name:                      "root_agent",
					Model:                     mockModel,
					GlobalInstruction:         "Ignored root fallback",
					GlobalInstructionProvider: cfg.GlobalInstructionProvider,
					SubAgents:                 []agent.Agent{seq},
				})
				runAgent = seq
			}

			tr := testutil.NewTestAgentRunner(t, runAgent)
			if _, err := testutil.CollectTextParts(tr.Run(t, "s1", "hi")); err != nil {
				t.Fatalf("Run() error = %v", err)
			}

			if len(mockModel.Requests) != 1 {
				t.Fatalf("len(Requests) = %d, want 1", len(mockModel.Requests))
			}
			req := mockModel.Requests[0]

			if tc.wantSysNil {
				if req.Config != nil && req.Config.SystemInstruction != nil {
					t.Errorf("SystemInstruction = %+v, want nil", req.Config.SystemInstruction)
				}
			} else {
				wantSys := &genai.Content{
					Role:  genai.RoleUser,
					Parts: []*genai.Part{{Text: tc.wantSysText}},
				}
				if diff := cmp.Diff(wantSys, req.Config.SystemInstruction); diff != "" {
					t.Errorf("SystemInstruction mismatch (-want +got):\n%s", diff)
				}
			}

			if diff := cmp.Diff(tc.wantContents, req.Contents); diff != "" {
				t.Errorf("Contents mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
