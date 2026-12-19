// Copyright 2025 Google LLC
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
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

type mockTool struct {
	name string
}

func (m *mockTool) Name() string        { return m.name }
func (m *mockTool) Description() string { return "mock tool" }
func (m *mockTool) IsLongRunning() bool { return false }
func (m *mockTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{Name: m.name}
}
func (m *mockTool) Run(ctx agent.Context, args any) (map[string]any, error) { return nil, nil }

type mockLLM struct {
	model.LLM
	name string
	caps model.Capabilities
}

func (m *mockLLM) Name() string                     { return m.name }
func (m *mockLLM) Capabilities() model.Capabilities { return m.caps }

func TestOutputSchemaRequestProcessor(t *testing.T) {
	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"answer": {Type: genai.TypeString},
		},
		Required: []string{"answer"},
	}

	f := &Flow{}

	t.Run("InjectsToolAndInstructions", func(t *testing.T) {
		baseAgent := utils.Must(agent.New(agent.Config{Name: "SchemaAgent"}))
		mockAgent := &mockLLMAgent{
			Agent: baseAgent,
			s: &State{
				Model:        &mockLLM{name: "gemini-2.5-flash"},
				OutputSchema: schema,
				Tools:        []tool.Tool{&mockTool{name: "other_tool"}},
			},
		}

		req := &model.LLMRequest{}
		ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent: mockAgent,
		})

		events := outputSchemaRequestProcessor(ctx, req, f)
		for _, err := range events {
			t.Fatalf("outputSchemaRequestProcessor() error = %v", err)
		}

		// Verify set_model_response tool is present
		if _, ok := req.Tools["set_model_response"]; !ok {
			t.Error("req.Tools['set_model_response'] missing")
		}

		// Verify instructions
		instructions := utils.TextParts(req.Config.SystemInstruction)
		found := false
		for _, s := range instructions {
			if strings.Contains(s, "set_model_response") && strings.Contains(s, "required structured format") {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("Instruction about set_model_response not found. Instructions: %v", instructions)
		}
	})

	t.Run("LegacyComboFallbackWithEmptyToolset", func(t *testing.T) {
		baseAgent := utils.Must(agent.New(agent.Config{Name: "LegacyComboAgent"}))
		ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent: &mockLLMAgent{
				Agent: baseAgent,
				s: &State{
					Model:        &mockLLM{name: "gemini-2.5-flash"},
					OutputSchema: schema,
					Toolsets:     []tool.Toolset{&mockToolset{name: "empty"}},
				},
			},
		})
		req := &model.LLMRequest{}
		flow := &Flow{}
		for _, err := range toolProcessor(ctx, req, flow) {
			t.Fatalf("toolProcessor yielded: %v", err)
		}
		for _, err := range outputSchemaRequestProcessor(ctx, req, flow) {
			t.Fatalf("outputSchemaRequestProcessor yielded: %v", err)
		}
		if req.Config == nil || !strings.Contains(strings.Join(utils.TextParts(req.Config.SystemInstruction), " "), "other tools") {
			t.Error("legacy combo fallback should keep its other-tools instruction")
		}
	})

	t.Run("NoOpWhenNoTools", func(t *testing.T) {
		baseAgent := utils.Must(agent.New(agent.Config{Name: "SchemaAgentNoTools"}))
		mockAgent := &mockLLMAgent{
			Agent: baseAgent,
			s: &State{
				Model:        &mockLLM{name: "gemini-2.5-flash"},
				OutputSchema: schema,
				Tools:        nil, // No tools -> optimization skips processor
			},
		}

		req := &model.LLMRequest{}
		ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent: mockAgent,
		})

		events := outputSchemaRequestProcessor(ctx, req, f)
		for _, err := range events {
			t.Fatalf("outputSchemaRequestProcessor() error = %v", err)
		}

		if _, ok := req.Tools["set_model_response"]; ok {
			t.Error("set_model_response tool should NOT be added when no other tools are present")
		}
	})

	t.Run("NoOpWhenNoSchema", func(t *testing.T) {
		baseAgent := utils.Must(agent.New(agent.Config{Name: "NoSchemaAgent"}))
		mockAgent := &mockLLMAgent{
			Agent: baseAgent,
			s: &State{
				Model:        &mockLLM{name: "gemini-2.5-flash"},
				OutputSchema: nil,
				Tools:        []tool.Tool{&mockTool{name: "other_tool"}},
			},
		}

		req := &model.LLMRequest{}
		ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent: mockAgent,
		})

		events := outputSchemaRequestProcessor(ctx, req, f)
		for _, err := range events {
			t.Fatalf("outputSchemaRequestProcessor() error = %v", err)
		}

		if _, ok := req.Tools["set_model_response"]; ok {
			t.Error("set_model_response tool should NOT be added when no OutputSchema")
		}
	})

	t.Run("NoOpWhenNativeSupportAvailable", func(t *testing.T) {
		llm := &mockLLM{
			name: "gemini-2.5-flash",
			caps: model.Capabilities{AcceptsOutputSchemaAndTools: true},
		}

		baseAgent := utils.Must(agent.New(agent.Config{Name: "VertexGemini2Agent"}))
		mockAgent := &mockLLMAgent{
			Agent: baseAgent,
			s: &State{
				Model:        llm,
				OutputSchema: schema,
				Tools:        []tool.Tool{&mockTool{name: "other_tool"}},
			},
		}

		req := &model.LLMRequest{}
		ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent: mockAgent,
		})

		events := outputSchemaRequestProcessor(ctx, req, f)
		for _, err := range events {
			t.Fatalf("outputSchemaRequestProcessor() error = %v", err)
		}

		if _, ok := req.Tools["set_model_response"]; ok {
			t.Error("set_model_response tool should NOT be added when native support is available")
		}
	})
}

func TestOutputSchemaRequestProcessors_Capabilities(t *testing.T) {
	// A lowercase object schema is accepted by ADK as well as the wire format.
	schema := &genai.Schema{Type: genai.Type("object")}
	tests := []struct {
		name      string
		caps      model.Capabilities
		withTools bool
		mode      Mode
		wantTool  bool
	}{
		{name: "zero_value_with_no_tools"},
		{name: "zero_value_with_tools", withTools: true, wantTool: true},
		{name: "native_combo_with_no_tools", caps: model.Capabilities{AcceptsOutputSchemaAndTools: true}},
		{name: "native_combo_with_tools", caps: model.Capabilities{AcceptsOutputSchemaAndTools: true}, withTools: true},
		{name: "no_native_with_no_tools", caps: model.Capabilities{NoNativeOutputSchema: true}, wantTool: true},
		{name: "no_native_with_tools", caps: model.Capabilities{NoNativeOutputSchema: true}, withTools: true, wantTool: true},
		{name: "no_native_overrides_combo_with_no_tools", caps: model.Capabilities{AcceptsOutputSchemaAndTools: true, NoNativeOutputSchema: true}, wantTool: true},
		{name: "no_native_overrides_combo_with_tools", caps: model.Capabilities{AcceptsOutputSchemaAndTools: true, NoNativeOutputSchema: true}, withTools: true, wantTool: true},
		{name: "task_still_uses_finish_task", caps: model.Capabilities{NoNativeOutputSchema: true}, mode: ModeTask},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			state := &State{
				Mode:         tt.mode,
				Model:        &mockLLM{name: "custom", caps: tt.caps},
				OutputSchema: schema,
			}
			if tt.withTools {
				state.Tools = []tool.Tool{&mockTool{name: "lookup"}}
			}
			ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
				Agent: &mockLLMAgent{Agent: utils.Must(agent.New(agent.Config{Name: "SchemaAgent"})), s: state},
			})
			req := &model.LLMRequest{}
			f := &Flow{}
			for _, err := range basicRequestProcessor(ctx, req, f) {
				t.Fatalf("basicRequestProcessor unexpectedly yielded: %v", err)
			}
			for _, err := range outputSchemaRequestProcessor(ctx, req, f) {
				t.Fatalf("outputSchemaRequestProcessor unexpectedly yielded: %v", err)
			}
			if _, got := req.Tools["set_model_response"]; got != tt.wantTool {
				t.Errorf("set_model_response present = %v, want %v", got, tt.wantTool)
			}
			wantNative := !tt.wantTool && tt.mode != ModeTask
			if got := req.Config.ResponseSchema != nil; got != wantNative {
				t.Errorf("native response schema present = %v, want %v", got, wantNative)
			}
			wantMIME := ""
			if wantNative {
				wantMIME = "application/json"
			}
			if got := req.Config.ResponseMIMEType; got != wantMIME {
				t.Errorf("ResponseMIMEType = %q, want %q", got, wantMIME)
			}
		})
	}
}

func TestOutputSchemaRequestProcessor_NoNativeRejectsNonObject(t *testing.T) {
	for _, schemaType := range []genai.Type{genai.TypeArray, genai.TypeString} {
		t.Run(string(schemaType), func(t *testing.T) {
			ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
				Agent: &mockLLMAgent{
					Agent: utils.Must(agent.New(agent.Config{Name: "SchemaAgent"})),
					s: &State{
						Model:        &mockLLM{name: "custom", caps: model.Capabilities{NoNativeOutputSchema: true}},
						OutputSchema: &genai.Schema{Type: schemaType},
					},
				},
			})
			req := &model.LLMRequest{}
			var gotErr error
			for _, err := range outputSchemaRequestProcessor(ctx, req, &Flow{}) {
				gotErr = err
			}
			if gotErr == nil || !strings.Contains(gotErr.Error(), "requires an object output schema") {
				t.Errorf("outputSchemaRequestProcessor error = %v, want an object-schema error", gotErr)
			}
			if _, ok := req.Tools["set_model_response"]; ok {
				t.Error("set_model_response was packed with an unsupported schema")
			}
		})
	}
}

func TestOutputSchemaRequestProcessor_LiveAndNonLive(t *testing.T) {
	t.Parallel()

	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"city":                {Type: genai.TypeString},
			"temperature_celsius": {Type: genai.TypeNumber},
		},
		Required: []string{"city", "temperature_celsius"},
	}

	tests := []struct {
		name              string
		markLiveFlow      bool
		markDifferentFlow bool
		runCfg            *runconfig.RunConfig
		agentRunCfg       *agent.RunConfig
		wantSetModelResp  bool
	}{
		{
			name:             "live_skips_set_model_response",
			markLiveFlow:     true,
			wantSetModelResp: false,
		},
		{
			name:              "other_flow_on_live_ctx_injects_set_model_response",
			markDifferentFlow: true,
			wantSetModelResp:  true,
		},
		{
			name: "live_runconfig_without_live_preprocess_injects_set_model_response",
			runCfg: &runconfig.RunConfig{
				StreamingMode: runconfig.StreamingModeBidi,
				Live:          &agent.LiveRunConfig{},
			},
			wantSetModelResp: true,
		},
		{
			name:             "non_live_sse_injects_set_model_response",
			runCfg:           &runconfig.RunConfig{StreamingMode: runconfig.StreamingModeSSE},
			agentRunCfg:      &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
			wantSetModelResp: true,
		},
		{
			name:             "non_live_none_injects_set_model_response",
			runCfg:           &runconfig.RunConfig{StreamingMode: runconfig.StreamingModeNone},
			agentRunCfg:      &agent.RunConfig{StreamingMode: agent.StreamingModeNone},
			wantSetModelResp: true,
		},
		{
			name:             "non_live_no_runconfig_injects_set_model_response",
			wantSetModelResp: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			baseAgent := utils.Must(agent.New(agent.Config{Name: "weather_agent"}))
			mockAgent := &mockLLMAgent{
				Agent: baseAgent,
				s: &State{
					Model:        &mockLLM{name: "gemini-2.5-flash"},
					OutputSchema: schema,
					Tools:        []tool.Tool{&mockTool{name: "get_weather"}},
				},
			}

			baseCtx := t.Context()
			if tc.runCfg != nil {
				baseCtx = runconfig.ToContext(baseCtx, tc.runCfg)
			}
			ctx := icontext.NewInvocationContext(baseCtx, icontext.InvocationContextParams{
				Agent:     mockAgent,
				RunConfig: tc.agentRunCfg,
			})
			f := &Flow{}
			if tc.markLiveFlow {
				ctx = withLivePreprocess(ctx, f)
			} else if tc.markDifferentFlow {
				ctx = withLivePreprocess(ctx, &Flow{})
			}
			req := &model.LLMRequest{}
			for ev, err := range outputSchemaRequestProcessor(ctx, req, f) {
				if ev != nil || err != nil {
					t.Fatalf("outputSchemaRequestProcessor yielded (%v, %v)", ev, err)
				}
			}

			_, hasTool := req.Tools["set_model_response"]
			if hasTool != tc.wantSetModelResp {
				t.Errorf("req.Tools has set_model_response = %t, want %t", hasTool, tc.wantSetModelResp)
			}

			hasInstruction := false
			if req.Config != nil && req.Config.SystemInstruction != nil {
				for _, s := range utils.TextParts(req.Config.SystemInstruction) {
					if strings.Contains(s, "set_model_response") {
						hasInstruction = true
						break
					}
				}
			}
			if hasInstruction != tc.wantSetModelResp {
				t.Errorf("SystemInstruction mentions set_model_response = %t, want %t", hasInstruction, tc.wantSetModelResp)
			}
		})
	}
}

func TestCreateFinalModelResponseEvent(t *testing.T) {
	// Setup context
	a := utils.Must(agent.New(agent.Config{Name: "TestAgent"}))
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent: a,
	})

	jsonResp := `{"answer": "value"}`
	event := createFinalModelResponseEvent(invCtx, jsonResp)

	if event.Author != "TestAgent" {
		t.Errorf("Author = %q, want TestAgent", event.Author)
	}
	if event.Content == nil || event.Content.Role != "model" {
		t.Errorf("Content Role mismatch or nil")
	}
	if event.Branch != invCtx.Branch() {
		t.Errorf("Branch = %q, want %q", event.Branch, invCtx.Branch())
	}
	if event.InvocationID != invCtx.InvocationID() {
		t.Errorf("InvocationID = %q, want %q", event.InvocationID, invCtx.InvocationID())
	}
	if len(event.Content.Parts) != 1 {
		t.Fatalf("Content Parts length = %d, want 1", len(event.Content.Parts))
	}
	if got := event.Content.Parts[0].Text; got != jsonResp {
		t.Errorf("Content Text = %q, want %q", got, jsonResp)
	}
}

func TestGetStructuredModelResponse(t *testing.T) {
	t.Run("ExtractsResponse", func(t *testing.T) {
		event := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Parts: []*genai.Part{
						{
							FunctionResponse: &genai.FunctionResponse{
								Name: "set_model_response",
								Response: map[string]any{
									"result": 123.0,
								},
							},
						},
					},
				},
			},
		}

		got, err := retrieveStructuredModelResponse(event)
		if err != nil {
			t.Fatalf("GetStructuredModelResponse error: %v", err)
		}

		// The JSON might be formatted differently, so unmarshal to compare
		var gotMap map[string]any
		if err := json.Unmarshal([]byte(got), &gotMap); err != nil {
			t.Fatalf("Result is not valid JSON: %v", err)
		}

		wantMap := map[string]any{"result": 123.0}
		if diff := cmp.Diff(wantMap, gotMap); diff != "" {
			t.Errorf("Extracted JSON mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("NoResponseWhenNameMismatch", func(t *testing.T) {
		event := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Parts: []*genai.Part{
						{
							FunctionResponse: &genai.FunctionResponse{
								Name:     "other_tool",
								Response: map[string]any{"x": 1},
							},
						},
					},
				},
			},
		}

		got, err := retrieveStructuredModelResponse(event)
		if err != nil {
			t.Fatal("Expected nil for tool name mismatch, got error")
		}
		if got != "" {
			t.Errorf("Expected empty string, got %q", got)
		}
	})

	t.Run("NilEvent", func(t *testing.T) {
		got, err := retrieveStructuredModelResponse(nil)
		if err != nil {
			t.Fatal("Expected nil for nil event, got error")
		}
		if got != "" {
			t.Error("expected empty string")
		}
	})
}

func TestSetModelResponseTool(t *testing.T) {
	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"count": {Type: genai.TypeInteger},
		},
		Required: []string{"count"},
	}

	toolInstance := &setModelResponseTool{schema: schema}

	// Check Description
	if !strings.Contains(toolInstance.Description(), "outputting text directly") {
		t.Errorf("Description should contain explicit instruction")
	}

	t.Run("RunSuccess", func(t *testing.T) {
		invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
		toolCtx := agent.NewToolContext(invCtx, "", nil, nil)

		input := map[string]any{"count": 10.0} // JSON numbers often come as float64
		got, err := toolInstance.Run(toolCtx, input)
		if err != nil {
			t.Fatalf("Run failed: %v", err)
		}
		if diff := cmp.Diff(input, got); diff != "" {
			t.Errorf("Output mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("RunValidationFailure_Type", func(t *testing.T) {
		invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
		toolCtx := agent.NewToolContext(invCtx, "", nil, nil)

		input := map[string]any{"count": "not a number"}
		_, err := toolInstance.Run(toolCtx, input)
		if err == nil {
			t.Error("Expected validation error for invalid type, got nil")
		}
	})

	t.Run("RunValidationFailure_MissingRequired", func(t *testing.T) {
		invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
		toolCtx := agent.NewToolContext(invCtx, "", nil, nil)

		input := map[string]any{"other": 123}
		_, err := toolInstance.Run(toolCtx, input)
		if err == nil {
			t.Error("Expected validation error for missing required field, got nil")
		}
	})
}
