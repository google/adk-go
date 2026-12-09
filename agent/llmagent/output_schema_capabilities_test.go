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
	"context"
	"encoding/json"
	"iter"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/anthropicmodel"
	"google.golang.org/adk/v2/model/apigee"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/model/openaimodel"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
	"google.golang.org/adk/v2/tool/functiontool"
)

type capabilityModel struct {
	name string
	caps model.Capabilities
}

func (m *capabilityModel) Name() string                     { return m.name }
func (m *capabilityModel) Capabilities() model.Capabilities { return m.caps }

func (*capabilityModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(func(*model.LLMResponse, error) bool) {}
}

func declaresFunction(cfg *genai.GenerateContentConfig, name string) bool {
	if cfg == nil {
		return false
	}
	for _, t := range cfg.Tools {
		for _, fd := range t.FunctionDeclarations {
			if fd.Name == name {
				return true
			}
		}
	}
	return false
}

func newDummyTool(t *testing.T) tool.Tool {
	t.Helper()
	dummyTool, err := functiontool.New(functiontool.Config{
		Name:        "dummy_tool",
		Description: "does nothing",
	}, func(agent.Context, struct{}) (struct{}, error) {
		return struct{}{}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}
	return dummyTool
}

func captureFirstRequestConfig(
	t *testing.T,
	llm model.LLM,
	schema *genai.Schema,
	tools []tool.Tool,
) *genai.GenerateContentConfig {
	t.Helper()
	var requests []*model.LLMRequest
	a, err := llmagent.New(llmagent.Config{
		Name:         "schema_agent",
		Model:        llm,
		OutputSchema: schema,
		Tools:        tools,
		BeforeModelCallbacks: []llmagent.BeforeModelCallback{func(_ agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			requests = append(requests, req)
			return &model.LLMResponse{
				Content:      genai.NewContentFromText(`{"city": "Paris"}`, genai.RoleModel),
				FinishReason: genai.FinishReasonStop,
			}, nil
		}},
	})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}
	runner := testutil.NewTestAgentRunner(t, a)
	if _, err := testutil.CollectEvents(runner.Run(t, "session", "hi")); err != nil {
		t.Fatalf("run failed: %v", err)
	}
	if len(requests) == 0 {
		t.Fatal("model received no request")
	}
	if requests[0].Config == nil {
		t.Fatal("request Config is nil")
	}
	return requests[0].Config
}

func TestOutputSchemaWithTools_RespectsModelCapabilities(t *testing.T) {
	schema := &genai.Schema{
		Type:       genai.TypeObject,
		Properties: map[string]*genai.Schema{"city": {Type: genai.TypeString}},
		Required:   []string{"city"},
	}
	tests := []struct {
		name             string
		model            model.LLM
		withTool         bool
		wantSchema       *genai.Schema
		wantMIMEType     string
		wantSetModelResp bool
	}{
		{
			name:         "custom_model_declaring_support_with_tools",
			model:        &capabilityModel{name: "custom-model", caps: model.Capabilities{AcceptsOutputSchemaAndTools: true}},
			withTool:     true,
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
		{
			name:             "custom_model_declaring_no_support_with_tools",
			model:            &capabilityModel{name: "custom-model", caps: model.Capabilities{AcceptsOutputSchemaAndTools: false}},
			withTool:         true,
			wantSetModelResp: true,
		},
		{
			name:         "custom_model_declaring_no_support_without_tools",
			model:        &capabilityModel{name: "custom-model", caps: model.Capabilities{AcceptsOutputSchemaAndTools: false}},
			withTool:     false,
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var tools []tool.Tool
			if tc.withTool {
				tools = []tool.Tool{newDummyTool(t)}
			}
			cfg := captureFirstRequestConfig(t, tc.model, schema, tools)
			if diff := cmp.Diff(tc.wantSchema, cfg.ResponseSchema); diff != "" {
				t.Errorf("ResponseSchema mismatch (-want +got):\n%s", diff)
			}
			if got := cfg.ResponseMIMEType; got != tc.wantMIMEType {
				t.Errorf("ResponseMIMEType = %q, want %q", got, tc.wantMIMEType)
			}
			if got := declaresFunction(cfg, "set_model_response"); got != tc.wantSetModelResp {
				t.Errorf("request declares set_model_response = %t, want %t", got, tc.wantSetModelResp)
			}
		})
	}
}

func TestOutputSchemaWithTools_BuiltInModels(t *testing.T) {
	schema := &genai.Schema{
		Type:       genai.TypeObject,
		Properties: map[string]*genai.Schema{"city": {Type: genai.TypeString}},
		Required:   []string{"city"},
	}
	vertexCfg := &genai.ClientConfig{
		Backend:    genai.BackendVertexAI,
		Project:    "test-project",
		Location:   "us-central1",
		HTTPClient: &http.Client{},
	}
	geminiAPICfg := &genai.ClientConfig{
		Backend:    genai.BackendGeminiAPI,
		APIKey:     "test-key",
		HTTPClient: &http.Client{},
	}

	tests := []struct {
		name             string
		newModel         func(t *testing.T) model.LLM
		wantSchema       *genai.Schema
		wantMIMEType     string
		wantSetModelResp bool
	}{
		{
			name: "gemini_2_5_on_vertex",
			newModel: func(t *testing.T) model.LLM {
				m, err := gemini.NewModel(t.Context(), "gemini-2.5-flash", vertexCfg)
				if err != nil {
					t.Fatalf("gemini.NewModel: %v", err)
				}
				return m
			},
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
		{
			name: "gemini_1_5_on_vertex",
			newModel: func(t *testing.T) model.LLM {
				m, err := gemini.NewModel(t.Context(), "gemini-1.5-pro", vertexCfg)
				if err != nil {
					t.Fatalf("gemini.NewModel: %v", err)
				}
				return m
			},
			wantSetModelResp: true,
		},
		{
			name: "gemini_on_gemini_api",
			newModel: func(t *testing.T) model.LLM {
				m, err := gemini.NewModel(t.Context(), "gemini-2.5-flash", geminiAPICfg)
				if err != nil {
					t.Fatalf("gemini.NewModel: %v", err)
				}
				return m
			},
			wantSetModelResp: true,
		},
		{
			name: "gemma_on_vertex",
			newModel: func(t *testing.T) model.LLM {
				m, err := gemini.NewModel(t.Context(), "gemma-3-27b-it", vertexCfg)
				if err != nil {
					t.Fatalf("gemini.NewModel: %v", err)
				}
				return m
			},
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
		{
			name: "tuned_endpoint_on_vertex",
			newModel: func(t *testing.T) model.LLM {
				m, err := gemini.NewModel(t.Context(), "projects/p/locations/us-central1/endpoints/12345", vertexCfg)
				if err != nil {
					t.Fatalf("gemini.NewModel: %v", err)
				}
				return m
			},
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
		{
			name: "apigee_vertex_gemini",
			newModel: func(t *testing.T) model.LLM {
				t.Setenv("GOOGLE_API_KEY", "")
				t.Setenv("GEMINI_API_KEY", "")
				t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "")
				t.Setenv("GOOGLE_CLOUD_PROJECT", "test-project")
				t.Setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
				m, err := apigee.NewModel(t.Context(), "apigee/vertex_ai/gemini-2.5-flash",
					apigee.WithProxyURL("https://proxy.example.com"),
					apigee.WithHTTPClient(&http.Client{}))
				if err != nil {
					t.Fatalf("apigee.NewModel: %v", err)
				}
				return m
			},
			wantSetModelResp: true,
		},
		{
			name: "apigee_vertex_non_gemini",
			newModel: func(t *testing.T) model.LLM {
				t.Setenv("GOOGLE_API_KEY", "")
				t.Setenv("GEMINI_API_KEY", "")
				t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "")
				t.Setenv("GOOGLE_CLOUD_PROJECT", "test-project")
				t.Setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
				m, err := apigee.NewModel(t.Context(), "apigee/vertex_ai/gemma-3-27b-it",
					apigee.WithProxyURL("https://proxy.example.com"),
					apigee.WithHTTPClient(&http.Client{}))
				if err != nil {
					t.Fatalf("apigee.NewModel: %v", err)
				}
				return m
			},
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
		{
			name: "anthropic",
			newModel: func(t *testing.T) model.LLM {
				m, err := anthropicmodel.NewModel(t.Context(), "claude-3-7-sonnet-latest", anthropicmodel.ClientConfig{
					Backend: anthropicmodel.BackendAnthropic,
					APIKey:  "test-key",
				})
				if err != nil {
					t.Fatalf("anthropicmodel.NewModel: %v", err)
				}
				return m
			},
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
		{
			name: "openai_responses",
			newModel: func(t *testing.T) model.LLM {
				m, err := openaimodel.NewModel(t.Context(), "gpt-4o", &openaimodel.ClientConfig{
					APIKey: "test-key",
					API:    openaimodel.APIResponses,
				})
				if err != nil {
					t.Fatalf("openaimodel.NewModel: %v", err)
				}
				return m
			},
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
		{
			name: "openai_chat_completions",
			newModel: func(t *testing.T) model.LLM {
				m, err := openaimodel.NewModel(t.Context(), "gpt-4o", &openaimodel.ClientConfig{
					APIKey: "test-key",
					API:    openaimodel.APIChatCompletions,
				})
				if err != nil {
					t.Fatalf("openaimodel.NewModel: %v", err)
				}
				return m
			},
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := captureFirstRequestConfig(t, tc.newModel(t), schema, []tool.Tool{newDummyTool(t)})
			if diff := cmp.Diff(tc.wantSchema, cfg.ResponseSchema); diff != "" {
				t.Errorf("ResponseSchema mismatch (-want +got):\n%s", diff)
			}
			if got := cfg.ResponseMIMEType; got != tc.wantMIMEType {
				t.Errorf("ResponseMIMEType = %q, want %q", got, tc.wantMIMEType)
			}
			if got := declaresFunction(cfg, "set_model_response"); got != tc.wantSetModelResp {
				t.Errorf("request declares set_model_response = %t, want %t", got, tc.wantSetModelResp)
			}
		})
	}
}

func TestOutputSchema_StreamingSSEAppliesSchema(t *testing.T) {
	t.Parallel()

	schema := &genai.Schema{
		Type:       genai.TypeObject,
		Properties: map[string]*genai.Schema{"city": {Type: genai.TypeString}},
		Required:   []string{"city"},
	}
	tests := []struct {
		name             string
		model            model.LLM
		withTool         bool
		wantSchema       *genai.Schema
		wantMIMEType     string
		wantSetModelResp bool
	}{
		{
			name:         "output_schema_alone",
			model:        &capabilityModel{name: "gemini-2.5-flash"},
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
		{
			name:             "output_schema_with_tools_no_native_support",
			model:            &capabilityModel{name: "gemini-2.5-flash"},
			withTool:         true,
			wantSetModelResp: true,
		},
		{
			name:         "output_schema_with_tools_native_support",
			model:        &capabilityModel{name: "custom", caps: model.Capabilities{AcceptsOutputSchemaAndTools: true}},
			withTool:     true,
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var tools []tool.Tool
			if tc.withTool {
				tools = []tool.Tool{newDummyTool(t)}
			}
			var requests []*model.LLMRequest
			a, err := llmagent.New(llmagent.Config{
				Name:         "sse_schema_agent",
				Model:        tc.model,
				OutputSchema: schema,
				Tools:        tools,
				BeforeModelCallbacks: []llmagent.BeforeModelCallback{func(_ agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
					requests = append(requests, req)
					return &model.LLMResponse{
						Content:      genai.NewContentFromText(`{"city": "Tokyo"}`, genai.RoleModel),
						FinishReason: genai.FinishReasonStop,
					}, nil
				}},
			})
			if err != nil {
				t.Fatalf("llmagent.New: %v", err)
			}
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             a,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatalf("runner.New: %v", err)
			}
			for _, runErr := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{
				StreamingMode: agent.StreamingModeSSE,
			}) {
				if runErr != nil {
					t.Fatalf("runner.Run(SSE): %v", runErr)
				}
			}
			if len(requests) == 0 || requests[0].Config == nil {
				t.Fatalf("captured %d requests, want at least 1 with non-nil Config", len(requests))
			}
			cfg := requests[0].Config
			if diff := cmp.Diff(tc.wantSchema, cfg.ResponseSchema); diff != "" {
				t.Errorf("ResponseSchema mismatch (-want +got):\n%s", diff)
			}
			if got := cfg.ResponseMIMEType; got != tc.wantMIMEType {
				t.Errorf("ResponseMIMEType = %q, want %q", got, tc.wantMIMEType)
			}
			if got := declaresFunction(cfg, "set_model_response"); got != tc.wantSetModelResp {
				t.Errorf("SSE request declares set_model_response = %t, want %t", got, tc.wantSetModelResp)
			}
		})
	}
}

func TestOutputSchema_RunLiveSkipsSetModelResponse(t *testing.T) {
	t.Parallel()

	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"city":                {Type: genai.TypeString},
			"temperature_celsius": {Type: genai.TypeNumber},
		},
		Required: []string{"city", "temperature_celsius"},
	}

	setupCh := make(chan []byte, 1)
	var upgrader websocket.Upgrader
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		_, frame, err := conn.ReadMessage()
		if err != nil {
			return
		}
		select {
		case setupCh <- frame:
		default:
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	}))
	t.Cleanup(ts.Close)

	client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("genai.NewClient: %v", err)
	}

	a, err := llmagent.New(llmagent.Config{
		Name:         "weather_agent",
		Model:        &liveTestModel{client: client},
		OutputSchema: schema,
		Tools:        []tool.Tool{newDummyTool(t)},
	})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	liveSess, events, err := r.RunLive(t.Context(), "u", "s", agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("runner.RunLive: %v", err)
	}

	var frame []byte
	select {
	case frame = <-setupCh:
	case <-time.After(10 * time.Second):
		_ = liveSess.Close()
		t.Fatal("no live setup frame within 10s")
	}

	if err := liveSess.Close(); err != nil {
		t.Errorf("liveSess.Close: %v", err)
	}
	for _, iterErr := range events {
		if iterErr != nil {
			t.Errorf("events error after Close: %v", iterErr)
		}
	}

	var msg struct {
		Setup struct {
			SystemInstruction *struct {
				Parts []struct {
					Text string `json:"text"`
				} `json:"parts"`
			} `json:"systemInstruction"`
			Tools []struct {
				FunctionDeclarations []struct {
					Name string `json:"name"`
				} `json:"functionDeclarations"`
			} `json:"tools"`
		} `json:"setup"`
	}
	if err := json.Unmarshal(frame, &msg); err != nil {
		t.Fatalf("unmarshal live setup frame: %v", err)
	}

	var toolNames []string
	for _, tl := range msg.Setup.Tools {
		for _, fd := range tl.FunctionDeclarations {
			toolNames = append(toolNames, fd.Name)
		}
	}
	if !slices.Contains(toolNames, "dummy_tool") {
		t.Errorf("live setup tool declarations = %v, want dummy_tool included", toolNames)
	}
	if slices.Contains(toolNames, "set_model_response") {
		t.Errorf("live setup tool declarations = %v, want set_model_response absent", toolNames)
	}
	if msg.Setup.SystemInstruction != nil {
		for _, p := range msg.Setup.SystemInstruction.Parts {
			if strings.Contains(p.Text, "set_model_response") {
				t.Error("live setup systemInstruction unexpectedly mentions set_model_response")
			}
		}
	}
}

// TestOutputSchema_RunLiveNestedNonLiveSubAgentAppliesSchema pins that a
// non-live sub-agent invoked from inside a RunLive tool call (either directly
// via subAgent.Run reusing the live tool context or through agenttool.New)
// still applies its OutputSchema normally.
func TestOutputSchema_RunLiveNestedNonLiveSubAgentAppliesSchema(t *testing.T) {
	t.Parallel()

	schema := &genai.Schema{
		Type:       genai.TypeObject,
		Properties: map[string]*genai.Schema{"city": {Type: genai.TypeString}},
		Required:   []string{"city"},
	}

	tests := []struct {
		name             string
		useAgentTool     bool
		subWithTool      bool
		wantSchema       *genai.Schema
		wantMIMEType     string
		wantSetModelResp bool
	}{
		{
			name:         "direct_subagent_run_schema_alone",
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
		{
			name:             "direct_subagent_run_schema_with_tools",
			subWithTool:      true,
			wantSetModelResp: true,
		},
		{
			name:         "agent_tool_schema_alone",
			useAgentTool: true,
			wantSchema:   schema,
			wantMIMEType: "application/json",
		},
		{
			name:             "agent_tool_schema_with_tools",
			useAgentTool:     true,
			subWithTool:      true,
			wantSetModelResp: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var subTools []tool.Tool
			if tc.subWithTool {
				subTools = []tool.Tool{newDummyTool(t)}
			}
			capturedCh := make(chan *genai.GenerateContentConfig, 1)
			subAgent, err := llmagent.New(llmagent.Config{
				Name:         "sub_schema_agent",
				Description:  "returns structured city info",
				Model:        &capabilityModel{name: "gemini-2.5-flash"},
				OutputSchema: schema,
				Tools:        subTools,
				BeforeModelCallbacks: []llmagent.BeforeModelCallback{func(_ agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
					select {
					case capturedCh <- req.Config:
					default:
					}
					return &model.LLMResponse{
						Content:      genai.NewContentFromText(`{"city": "Tokyo"}`, genai.RoleModel),
						FinishReason: genai.FinishReasonStop,
					}, nil
				}},
			})
			if err != nil {
				t.Fatalf("llmagent.New(subAgent): %v", err)
			}

			var liveTool tool.Tool
			var toolCallJSON string
			if tc.useAgentTool {
				liveTool = agenttool.New(subAgent, nil)
				toolCallJSON = `{"toolCall":{"functionCalls":[{"id":"c1","name":"sub_schema_agent","args":{"request":"hi"}}]}}`
			} else {
				subSessions := session.InMemoryService()
				created, err := subSessions.Create(t.Context(), &session.CreateRequest{
					AppName:   "nested",
					UserID:    "u",
					SessionID: "sub-s",
				})
				if err != nil {
					t.Fatalf("subSessions.Create: %v", err)
				}
				liveTool, err = functiontool.New(functiontool.Config{
					Name:        "call_sub",
					Description: "invokes subAgent.Run directly on toolCtx",
				}, func(toolCtx agent.Context, _ struct{}) (map[string]any, error) {
					// Reuse toolCtx directly so the live runconfig remains on the
					// Go context; subAgent.Run must still apply OutputSchema.
					subInvCtx := icontext.NewInvocationContext(toolCtx, icontext.InvocationContextParams{
						Agent:       subAgent,
						Session:     created.Session,
						UserContent: genai.NewContentFromText("hi", genai.RoleUser),
					})
					for _, runErr := range subAgent.Run(subInvCtx) {
						if runErr != nil {
							return nil, runErr
						}
					}
					return map[string]any{"ok": true}, nil
				})
				if err != nil {
					t.Fatalf("functiontool.New: %v", err)
				}
				toolCallJSON = `{"toolCall":{"functionCalls":[{"id":"c1","name":"call_sub","args":{}}]}}`
			}

			var upgrader websocket.Upgrader
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				conn, err := upgrader.Upgrade(w, r, nil)
				if err != nil {
					return
				}
				defer func() { _ = conn.Close() }()
				if _, _, err := conn.ReadMessage(); err != nil {
					return
				}
				if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
					return
				}
				if err := conn.WriteMessage(websocket.TextMessage, []byte(toolCallJSON)); err != nil {
					return
				}
				for {
					if _, _, err := conn.ReadMessage(); err != nil {
						return
					}
				}
			}))
			t.Cleanup(ts.Close)

			client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
				Backend:     genai.BackendGeminiAPI,
				APIKey:      "test-api-key",
				HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
			})
			if err != nil {
				t.Fatalf("genai.NewClient: %v", err)
			}

			liveAgent, err := llmagent.New(llmagent.Config{
				Name:         "live_parent",
				Model:        &liveTestModel{client: client},
				OutputSchema: schema,
				Tools:        []tool.Tool{liveTool},
			})
			if err != nil {
				t.Fatalf("llmagent.New(liveAgent): %v", err)
			}
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             liveAgent,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatalf("runner.New: %v", err)
			}

			liveSess, events, err := r.RunLive(t.Context(), "u", "s", agent.LiveRunConfig{})
			if err != nil {
				t.Fatalf("runner.RunLive: %v", err)
			}

			// Consume events in a goroutine so RunLive's unbuffered pushEvent
			// never blocks before handleFunctionCalls runs.
			doneEvents := make(chan error, 1)
			go func() {
				var firstErr error
				for _, iterErr := range events {
					if iterErr != nil && firstErr == nil {
						firstErr = iterErr
					}
				}
				doneEvents <- firstErr
			}()

			var cfg *genai.GenerateContentConfig
			select {
			case cfg = <-capturedCh:
			case <-time.After(10 * time.Second):
				_ = liveSess.Close()
				if iterErr := <-doneEvents; iterErr != nil {
					t.Fatalf("nested sub-agent did not run within 10s (events error: %v)", iterErr)
				}
				t.Fatal("nested sub-agent did not run within 10s")
			}

			if err := liveSess.Close(); err != nil {
				t.Errorf("liveSess.Close: %v", err)
			}
			if iterErr := <-doneEvents; iterErr != nil {
				t.Errorf("events error after Close: %v", iterErr)
			}

			if cfg == nil {
				t.Fatal("nested sub-agent request Config is nil")
			}
			if diff := cmp.Diff(tc.wantSchema, cfg.ResponseSchema); diff != "" {
				t.Errorf("nested ResponseSchema mismatch (-want +got):\n%s", diff)
			}
			if got := cfg.ResponseMIMEType; got != tc.wantMIMEType {
				t.Errorf("nested ResponseMIMEType = %q, want %q", got, tc.wantMIMEType)
			}
			if got := declaresFunction(cfg, "set_model_response"); got != tc.wantSetModelResp {
				t.Errorf("nested request declares set_model_response = %t, want %t", got, tc.wantSetModelResp)
			}
		})
	}
}
