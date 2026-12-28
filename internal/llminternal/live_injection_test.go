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

package llminternal

import (
	"context"
	"errors"
	"iter"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

type stubOverlayToolset struct {
	name  string
	tools []tool.Tool
}

func (s *stubOverlayToolset) Name() string { return s.name }

func (s *stubOverlayToolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) {
	return s.tools, nil
}

type stubOverlayAgent struct {
	agent.Agent
	*State
}

func newStubOverlayAgent(t *testing.T, name string, state *State) agent.Agent {
	t.Helper()
	base, err := agent.New(agent.Config{Name: name})
	if err != nil {
		t.Fatalf("agent.New(%q): %v", name, err)
	}
	return &stubOverlayAgent{Agent: base, State: state}
}

func newTestOverlayTool(t *testing.T, name string) tool.Tool {
	t.Helper()
	type args struct{}
	type res struct {
		OK bool `json:"ok"`
	}
	tl, err := functiontool.New(functiontool.Config{
		Name:        name,
		Description: "test tool " + name,
	}, func(agent.Context, args) (res, error) {
		return res{OK: true}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(%q): %v", name, err)
	}
	return tl
}

func TestWithLiveOverlay_ImmutabilityAndPrecedence(t *testing.T) {
	s1 := &State{Instruction: "one"}
	s2 := &State{Instruction: "two"}
	unbound := &State{Instruction: "unbound"}

	t1 := newTestOverlayTool(t, "tool_one")
	t2 := newTestOverlayTool(t, "tool_two")

	// Empty targets or empty overlay leaves context untouched.
	base := t.Context()
	if got := WithLiveOverlay(base, nil, LiveOverlay{InstructionSuffix: "suffix"}); got != base {
		t.Error("WithLiveOverlay with nil targets should return base context")
	}
	if got := WithLiveOverlay(base, []*State{s1}, LiveOverlay{}); got != base {
		t.Error("WithLiveOverlay with empty overlay should return base context")
	}

	callerTools := []tool.Tool{t1}
	outer := WithLiveOverlay(base, []*State{s1}, LiveOverlay{
		Tools:             callerTools,
		InstructionSuffix: " outer-suffix",
	})
	// Mutating the caller's slice after binding must not affect the stored overlay.
	callerTools[0] = t2

	// Nested binding for s1 preserves outer's binding, while adding s2.
	inner := WithLiveOverlay(outer, []*State{s1, s2}, LiveOverlay{
		Tools:             []tool.Tool{t2},
		InstructionSuffix: " inner-suffix",
	})

	got1, ok := LiveOverlayFor(inner, s1)
	if !ok {
		t.Fatal("LiveOverlayFor(inner, s1) = false, want true")
	}
	if len(got1.Tools) != 1 || got1.Tools[0] != t1 || got1.InstructionSuffix != " outer-suffix" {
		t.Errorf("s1 overlay = %+v, want outer tool t1 and outer-suffix", got1)
	}

	got2, ok := LiveOverlayFor(inner, s2)
	if !ok {
		t.Fatal("LiveOverlayFor(inner, s2) = false, want true")
	}
	if len(got2.Tools) != 1 || got2.Tools[0] != t2 || got2.InstructionSuffix != " inner-suffix" {
		t.Errorf("s2 overlay = %+v, want inner tool t2 and inner-suffix", got2)
	}

	if _, ok := LiveOverlayFor(inner, unbound); ok {
		t.Error("LiveOverlayFor(inner, unbound) = true, want false")
	}
	if _, ok := LiveOverlayFor(context.Background(), s1); ok {
		t.Error("LiveOverlayFor(background, s1) = true, want false")
	}
}

func TestLiveOverlay_AppliedOnlyDuringLivePreprocess(t *testing.T) {
	const suffix = "\ncall task_completed when done"
	extraTool := newTestOverlayTool(t, "task_completed")
	errProvider := errors.New("provider boom")

	tests := []struct {
		name           string
		state          State
		livePreprocess bool
		otherFlow      bool
		wantTools      []string
		wantInst       string
		wantErr        error
	}{
		{
			name:           "non_live_ignores_overlay",
			state:          State{Instruction: "base"},
			livePreprocess: false,
			wantTools:      nil,
			wantInst:       "base",
		},
		{
			name:           "other_flow_ignores_overlay",
			state:          State{Instruction: "base"},
			livePreprocess: true,
			otherFlow:      true,
			wantTools:      nil,
			wantInst:       "base",
		},
		{
			name:           "live_appends_tool_and_static_instruction",
			state:          State{Instruction: "base {topic}"},
			livePreprocess: true,
			wantTools:      []string{"task_completed"},
			wantInst:       "base go" + suffix,
		},
		{
			name:           "live_appends_instruction_when_base_empty",
			state:          State{},
			livePreprocess: true,
			wantTools:      []string{"task_completed"},
			wantInst:       suffix,
		},
		{
			name: "live_appends_instruction_to_provider",
			state: State{
				InstructionProvider: func(agent.ReadonlyContext) (string, error) {
					return "dynamic", nil
				},
			},
			livePreprocess: true,
			wantTools:      []string{"task_completed"},
			wantInst:       "dynamic" + suffix,
		},
		{
			name: "live_propagates_provider_error",
			state: State{
				InstructionProvider: func(agent.ReadonlyContext) (string, error) {
					return "partial", errProvider
				},
			},
			livePreprocess: true,
			wantErr:        errProvider,
		},
		{
			name: "live_skips_duplicate_tool_from_toolset",
			state: State{
				Instruction: "base",
				Toolsets: []tool.Toolset{
					&stubOverlayToolset{name: "ts", tools: []tool.Tool{newTestOverlayTool(t, "task_completed")}},
				},
			},
			livePreprocess: true,
			wantTools:      []string{"task_completed"},
			wantInst:       "base" + suffix,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			state := tc.state
			origToolCount := len(state.Tools)
			origInst := state.Instruction

			llmAg := newStubOverlayAgent(t, "worker", &state)
			sessSvc := session.InMemoryService()
			created, err := sessSvc.Create(t.Context(), &session.CreateRequest{
				AppName: "app", UserID: "u", State: map[string]any{"topic": "go"},
			})
			if err != nil {
				t.Fatal(err)
			}

			overlayCtx := WithLiveOverlay(t.Context(), []*State{&state}, LiveOverlay{
				Tools:             []tool.Tool{extraTool},
				InstructionSuffix: suffix,
			})
			invCtx := icontext.NewInvocationContext(overlayCtx, icontext.InvocationContextParams{
				Session: created.Session,
				Agent:   llmAg,
			})

			flow := &Flow{
				RequestProcessors: []func(agent.InvocationContext, *model.LLMRequest, *Flow) iter.Seq2[*session.Event, error]{
					toolProcessor,
					instructionsRequestProcessor,
				},
			}
			if tc.livePreprocess {
				targetFlow := flow
				if tc.otherFlow {
					targetFlow = &Flow{}
				}
				invCtx = withLivePreprocess(invCtx, targetFlow)
			}

			req := &model.LLMRequest{Config: &genai.GenerateContentConfig{}}
			var gotErr error
			for _, err := range flow.preprocess(invCtx, req) {
				if err != nil {
					gotErr = err
					break
				}
			}
			if !errors.Is(gotErr, tc.wantErr) {
				t.Fatalf("preprocess() error = %v, want %v", gotErr, tc.wantErr)
			}
			if tc.wantErr != nil {
				return
			}

			if len(flow.Tools) != len(tc.wantTools) {
				t.Fatalf("len(flow.Tools) = %d, want %d", len(flow.Tools), len(tc.wantTools))
			}
			for i, wantName := range tc.wantTools {
				if flow.Tools[i].Name() != wantName {
					t.Errorf("flow.Tools[%d].Name() = %q, want %q", i, flow.Tools[i].Name(), wantName)
				}
			}

			var gotInst string
			if req.Config.SystemInstruction != nil {
				var sb strings.Builder
				for _, p := range req.Config.SystemInstruction.Parts {
					sb.WriteString(p.Text)
				}
				gotInst = sb.String()
			}
			if gotInst != tc.wantInst {
				t.Errorf("SystemInstruction = %q, want %q", gotInst, tc.wantInst)
			}

			// Shared agent State must remain unmutated.
			if len(state.Tools) != origToolCount {
				t.Errorf("state.Tools mutated: len = %d, want %d", len(state.Tools), origToolCount)
			}
			if state.Instruction != origInst {
				t.Errorf("state.Instruction mutated: got %q, want %q", state.Instruction, origInst)
			}
		})
	}
}
