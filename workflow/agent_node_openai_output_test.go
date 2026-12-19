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

package workflow_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/openaimodel"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/workflow"
)

type schemaTransport func(*http.Request) (*http.Response, error)

func (f schemaTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestAgentNode_OpenAIOutputSchemaTool(t *testing.T) {
	for _, api := range []openaimodel.API{openaimodel.APIChatCompletions, openaimodel.APIResponses} {
		for _, optIn := range []bool{false, true} {
			for _, withTools := range []bool{false, true} {
				for _, declared := range []bool{false, true} {
					t.Run(fmt.Sprintf("%s/optIn=%v/tools=%v/declared=%v", api, optIn, withTools, declared), func(t *testing.T) {
						originalSchema, err := json.Marshal(weatherSchema)
						if err != nil {
							t.Fatal(err)
						}
						calls := 0
						client := &http.Client{Transport: schemaTransport(func(r *http.Request) (*http.Response, error) {
							calls++
							var body map[string]any
							if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
								t.Fatal(err)
							}
							var native bool
							if api == openaimodel.APIChatCompletions {
								native = body["response_format"] != nil
							} else if text, ok := body["text"].(map[string]any); ok {
								native = text["format"] != nil
							}
							if native == optIn {
								t.Error("native response format does not match the opt-in")
							}
							responseTools, lookupTools := 0, 0
							if tools, ok := body["tools"].([]any); ok {
								for _, item := range tools {
									decl := item.(map[string]any)
									if api == openaimodel.APIChatCompletions {
										decl = decl["function"].(map[string]any)
									}
									if decl["name"] == "set_model_response" {
										responseTools++
										// Both OpenAI APIs require standard lower-case JSON Schema
										// types even when the source is a *genai.Schema.
										params, ok := decl["parameters"].(map[string]any)
										if !ok || params["type"] != "object" {
											t.Error("set_model_response parameters must be an object JSON Schema")
										} else if props, ok := params["properties"].(map[string]any); !ok {
											t.Error("set_model_response properties missing")
										} else {
											for name, wantType := range map[string]string{"city": "string", "temp": "integer"} {
												prop, ok := props[name].(map[string]any)
												if !ok || prop["type"] != wantType {
													t.Errorf("set_model_response %s schema has wrong type", name)
												}
											}
										}
									}
									if decl["name"] == "lookup" {
										lookupTools++
									}
								}
							}
							wantResponseTools, wantLookupTools := 0, 0
							if optIn {
								wantResponseTools = 1
							}
							if withTools {
								wantLookupTools = 1
							}
							if responseTools != wantResponseTools {
								t.Error("serialized set_model_response does not match the opt-in")
							}
							if lookupTools != wantLookupTools {
								t.Error("configured lookup tool was not preserved")
							}
							reply := `{"id":"chat_1","object":"chat.completion","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"{\"city\":\"Paris\",\"temp\":31}"}}]}`
							if api == openaimodel.APIResponses {
								reply = `{"id":"resp_1","object":"response","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"{\"city\":\"Paris\",\"temp\":31}"}]}]}`
							}
							if responseTools > 0 {
								if api == openaimodel.APIChatCompletions {
									reply = `{"id":"chat_1","object":"chat.completion","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"set_model_response","arguments":"{\"city\":\"Paris\",\"temp\":31}"}}]}}]}`
								} else {
									reply = `{"id":"resp_1","object":"response","status":"completed","output":[{"id":"fc_1","type":"function_call","call_id":"call_1","name":"set_model_response","arguments":"{\"city\":\"Paris\",\"temp\":31}"}]}`
								}
							}
							return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(reply)), Request: r}, nil
						})}
						llm, err := openaimodel.NewModel(t.Context(), "deepseek-chat", &openaimodel.ClientConfig{
							API: api, APIKey: "test", HTTPClient: client, UseOutputSchemaTool: optIn,
						})
						if err != nil {
							t.Fatal(err)
						}
						cfg := llmagent.Config{Name: "weather", Model: llm}
						if withTools {
							cfg.Tools = []tool.Tool{lookupTool(t)}
						}
						if declared {
							cfg.OutputSchema = weatherSchema
						}
						a, err := llmagent.New(cfg)
						if err != nil {
							t.Fatal(err)
						}
						node, err := workflow.NewAgentNodeTyped[string, weatherOut](a, workflow.NodeConfig{})
						if err != nil {
							t.Fatal(err)
						}
						// Reusing the same agent must not accumulate response tools or mutate its schema.
						for range 2 {
							out := runNode(t, node, a)
							got, err := node.ValidateOutput(out)
							if err != nil {
								t.Fatal(err)
							}
							if diff := cmp.Diff(map[string]any{"city": "Paris", "temp": float64(31)}, got); diff != "" {
								t.Error("structured output mismatch")
							}
						}
						finalSchema, err := json.Marshal(weatherSchema)
						if err != nil {
							t.Fatal(err)
						}
						if string(originalSchema) != string(finalSchema) {
							t.Error("agent schema changed across runs")
						}
						if calls != 2 {
							t.Errorf("HTTP calls = %d, want 2", calls)
						}
					})
				}
			}
		}
	}
}

func TestStandaloneOpenAIOutputSchemaTool_Validation(t *testing.T) {
	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"error": {Type: genai.TypeString},
		},
		Required: []string{"error"},
	}
	for _, api := range []openaimodel.API{openaimodel.APIChatCompletions, openaimodel.APIResponses} {
		t.Run(string(api), func(t *testing.T) {
			const (
				invalid = `{"error":42}`
				valid   = `{"error":"location unknown"}`
			)
			for _, tc := range []struct {
				name     string
				args     string
				optIn    bool
				recover  bool
				retry    bool
				maxCalls int
				cancel   bool
			}{
				{name: "invalid_arguments_retry", args: invalid, optIn: true, retry: true},
				{name: "retry_respects_call_limit", args: invalid, optIn: true, maxCalls: 1},
				{name: "canceled_after_invalid_arguments", args: invalid, optIn: true, cancel: true},
				{name: "valid_error_field", args: valid, optIn: true},
				{name: "callback_recovers", args: invalid, optIn: true, recover: true},
				{name: "native_default", args: valid},
			} {
				t.Run(tc.name, func(t *testing.T) {
					spans := tracetest.NewInMemoryExporter()
					telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(
						sdktrace.WithSyncer(spans), sdktrace.WithSampler(sdktrace.AlwaysSample()),
					))

					calls := 0
					client := &http.Client{Transport: schemaTransport(func(req *http.Request) (*http.Response, error) {
						calls++
						argsJSON, callID := tc.args, "call_1"
						if calls != 1 {
							if !tc.retry || calls != 2 {
								return nil, fmt.Errorf("unexpected extra model call")
							}
							checkOutputSchemaRetryRequest(t, api, req, callID)
							argsJSON, callID = valid, "call_2"
						}
						args, err := json.Marshal(argsJSON)
						if err != nil {
							return nil, err
						}
						reply := fmt.Sprintf(`{"id":"chat_1","object":"chat.completion","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{"id":%q,"type":"function","function":{"name":"set_model_response","arguments":%s}}]}}]}`, callID, args)
						if api == openaimodel.APIResponses {
							reply = fmt.Sprintf(`{"id":"resp_1","object":"response","status":"completed","output":[{"id":"fc_1","type":"function_call","call_id":%q,"name":"set_model_response","arguments":%s}]}`, callID, args)
						}
						if !tc.optIn {
							reply = fmt.Sprintf(`{"id":"chat_1","object":"chat.completion","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":%s}}]}`, args)
							if api == openaimodel.APIResponses {
								reply = fmt.Sprintf(`{"id":"resp_1","object":"response","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":%s}]}]}`, args)
							}
						}
						return &http.Response{
							StatusCode: http.StatusOK,
							Header:     http.Header{"Content-Type": {"application/json"}},
							Body:       io.NopCloser(strings.NewReader(reply)),
						}, nil
					})}
					llm, err := openaimodel.NewModel(t.Context(), "mock", &openaimodel.ClientConfig{
						APIKey: "test", API: api, BaseURL: "https://example.invalid/v1", HTTPClient: client, UseOutputSchemaTool: tc.optIn,
					})
					if err != nil {
						t.Fatal(err)
					}
					const outputKey = "weather_status"
					cfg := llmagent.Config{Name: "weather", Model: llm, OutputSchema: schema, OutputKey: outputKey}
					var beforeModelCalls int
					cfg.BeforeModelCallbacks = []llmagent.BeforeModelCallback{
						func(agent.Context, *model.LLMRequest) (*model.LLMResponse, error) {
							beforeModelCalls++
							return nil, nil
						},
					}
					if tc.recover {
						cfg.OnToolErrorCallbacks = []llmagent.OnToolErrorCallback{
							func(_ agent.Context, _ tool.Tool, _ map[string]any, _ error) (map[string]any, error) {
								return map[string]any{"error": "location unknown"}, nil
							},
						}
					}
					a, err := llmagent.New(cfg)
					if err != nil {
						t.Fatal(err)
					}
					svc := session.InMemoryService()
					const app, user, sid = "app", "u", "weather-session"
					if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: app, UserID: user, SessionID: sid}); err != nil {
						t.Fatal(err)
					}
					root := a
					if tc.cancel {
						// Run through a sequential parent so the workflow scheduler
						// doesn't stop the flow before its own cancellation check.
						root, err = sequentialagent.New(sequentialagent.Config{
							AgentConfig: agent.Config{Name: "sequence", SubAgents: []agent.Agent{a}},
						})
						if err != nil {
							t.Fatal(err)
						}
					}
					r, err := runner.New(runner.Config{AppName: app, Agent: root, SessionService: svc})
					if err != nil {
						t.Fatal(err)
					}
					runCtx, cancel := context.WithCancel(t.Context())
					defer cancel()
					var runErr error
					var toolResponses int
					var finals []string
					input := genai.NewContentFromText("Give the weather status.", genai.RoleUser)
					for ev, err := range r.Run(runCtx, user, sid, input, agent.RunConfig{MaxLLMCalls: tc.maxCalls}) {
						if err != nil {
							runErr = err
							break
						}
						if ev.Content == nil {
							continue
						}
						for _, part := range ev.Content.Parts {
							if fr := part.FunctionResponse; fr != nil && fr.Name == "set_model_response" {
								toolResponses++
								if tc.cancel {
									cancel()
								}
								if ev.IsFinalResponse() {
									t.Error("set_model_response tool event was marked final")
								}
							}
							if ev.IsFinalResponse() && ev.Content.Role == genai.RoleModel && part.Text != "" {
								finals = append(finals, part.Text)
							}
						}
					}
					wantCalls, wantToolResponses := 1, 0
					var wantStatuses []codes.Code
					if tc.optIn {
						wantToolResponses = 1
						wantStatuses = []codes.Code{codes.Unset}
					}
					if tc.retry || tc.maxCalls > 0 || tc.cancel {
						wantStatuses[0] = codes.Error
					}
					if tc.retry {
						wantCalls, wantToolResponses = 2, 2
						wantStatuses = append(wantStatuses, codes.Unset)
					}
					if calls != wantCalls || toolResponses != wantToolResponses {
						t.Errorf("model calls = %d, tool responses = %d; want %d, %d", calls, toolResponses, wantCalls, wantToolResponses)
					}
					var statuses []codes.Code
					for _, span := range spans.GetSpans() {
						if span.Name == "execute_tool set_model_response" {
							statuses = append(statuses, span.Status.Code)
						}
					}
					if diff := cmp.Diff(wantStatuses, statuses); diff != "" {
						t.Errorf("set_model_response span statuses mismatch (-want +got):\n%s", diff)
					}
					var wantRunErr error
					switch {
					case tc.cancel:
						wantRunErr = context.Canceled
						if beforeModelCalls != 1 {
							t.Errorf("before-model callback ran %d times after cancellation, want 1 total", beforeModelCalls)
						}
					case tc.maxCalls > 0:
						wantRunErr = agent.ErrLLMCallsLimitExceeded
					}
					if wantRunErr != nil {
						if !errors.Is(runErr, wantRunErr) {
							t.Errorf("run error = %v, want %v", runErr, wantRunErr)
						}
						if len(finals) != 0 {
							t.Errorf("final events = %d after invalid tool arguments, want 0", len(finals))
						}
						saved, err := svc.Get(t.Context(), &session.GetRequest{AppName: app, UserID: user, SessionID: sid})
						if err != nil {
							t.Fatal(err)
						}
						if _, err := saved.Session.State().Get(outputKey); !errors.Is(err, session.ErrStateKeyNotExist) {
							t.Error("invalid arguments persisted an OutputKey")
						}
						var callIDs, responseIDs []string
						for ev := range saved.Session.Events().All() {
							if ev.Content == nil {
								continue
							}
							for _, part := range ev.Content.Parts {
								if fc := part.FunctionCall; fc != nil && fc.Name == "set_model_response" {
									callIDs = append(callIDs, fc.ID)
								}
								if fr := part.FunctionResponse; fr != nil && fr.Name == "set_model_response" {
									responseIDs = append(responseIDs, fr.ID)
								}
							}
						}
						if len(callIDs) != 1 || len(responseIDs) != 1 || callIDs[0] == "" || callIDs[0] != responseIDs[0] {
							t.Error("session did not retain a matched function call and failure response")
						}
						return
					}
					if runErr != nil {
						t.Fatalf("valid output failed: %v", runErr)
					}
					if len(finals) != 1 || finals[0] != valid {
						t.Error("valid output containing an error field was not emitted as the final response")
					}
					saved, err := svc.Get(t.Context(), &session.GetRequest{AppName: app, UserID: user, SessionID: sid})
					if err != nil {
						t.Fatal(err)
					}
					if got, err := saved.Session.State().Get(outputKey); err != nil || got != valid {
						t.Errorf("saved output = %v, %v; want %q", got, err, valid)
					}
				})
			}
		})
	}
}

func checkOutputSchemaRetryRequest(t *testing.T, api openaimodel.API, req *http.Request, callID string) {
	t.Helper()
	// Only decode the message history; the rest of the request has non-array fields.
	var data map[string]json.RawMessage
	if err := json.NewDecoder(req.Body).Decode(&data); err != nil {
		t.Fatal(err)
	}
	historyKey, kindKey, kind, idKey, payloadKey := "messages", "role", "tool", "tool_call_id", "content"
	if api == openaimodel.APIResponses {
		historyKey, kindKey, kind, idKey, payloadKey = "input", "type", "function_call_output", "call_id", "output"
	}
	var history []map[string]any
	if err := json.Unmarshal(data[historyKey], &history); err != nil {
		t.Fatal(err)
	}
	for _, item := range history {
		if item[kindKey] != kind || item[idKey] != callID {
			continue
		}
		payload, _ := item[payloadKey].(string)
		var result map[string]string
		if err := json.Unmarshal([]byte(payload), &result); err != nil {
			t.Fatalf("retry request has invalid function response: %v", err)
		}
		if !strings.Contains(result["error"], "invalid output schema") {
			t.Errorf("retry request did not carry the schema validation error: %v", result)
		}
		return
	}
	t.Errorf("retry request missed the function response for %s", callID)
}
