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

package vertexai

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net"
	"testing"
	"time"

	aiplatformpb "cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/tool/toolconfirmation"
	"google.golang.org/adk/v2/util/vertexai"

	"google.golang.org/api/option"
	"google.golang.org/genai"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/test/bufconn"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/structpb"
	"google.golang.org/protobuf/types/known/timestamppb"
)

func TestAiplatformToGenaiContent_FunctionCallMapping(t *testing.T) {
	makeArgs := func(m map[string]any) *structpb.Struct {
		s, err := structpb.NewStruct(m)
		if err != nil {
			t.Fatalf("failed to create struct: %v", err)
		}
		return s
	}

	tests := []struct {
		name        string
		input       *aiplatformpb.SessionEvent
		wantID      string
		wantName    string
		wantArgKey  string
		wantArgVal  string
		isResponse  bool
		wantRespKey string
		wantRespVal string
	}{
		{
			name: "FunctionCall preserves ID, Name, and Args",
			input: &aiplatformpb.SessionEvent{
				Content: &aiplatformpb.Content{
					Role: "model",
					Parts: []*aiplatformpb.Part{
						{
							Data: &aiplatformpb.Part_FunctionCall{
								FunctionCall: &aiplatformpb.FunctionCall{
									Id:   "call-id-abc",
									Name: "my_tool",
									Args: makeArgs(map[string]any{"param": "value"}),
								},
							},
						},
					},
				},
			},
			wantID:     "call-id-abc",
			wantName:   "my_tool",
			wantArgKey: "param",
			wantArgVal: "value",
		},
		{
			name: "FunctionCall with empty ID is preserved as empty",
			input: &aiplatformpb.SessionEvent{
				Content: &aiplatformpb.Content{
					Role: "model",
					Parts: []*aiplatformpb.Part{
						{
							Data: &aiplatformpb.Part_FunctionCall{
								FunctionCall: &aiplatformpb.FunctionCall{
									Id:   "",
									Name: "tool_no_id",
									Args: makeArgs(map[string]any{"x": "y"}),
								},
							},
						},
					},
				},
			},
			wantID:     "",
			wantName:   "tool_no_id",
			wantArgKey: "x",
			wantArgVal: "y",
		},
		{
			name:       "FunctionResponse preserves ID, Name, and Response",
			isResponse: true,
			input: &aiplatformpb.SessionEvent{
				Content: &aiplatformpb.Content{
					Role: "user",
					Parts: []*aiplatformpb.Part{
						{
							Data: &aiplatformpb.Part_FunctionResponse{
								FunctionResponse: &aiplatformpb.FunctionResponse{
									Id:       "call-id-abc",
									Name:     "my_tool",
									Response: makeArgs(map[string]any{"result": "ok"}),
								},
							},
						},
					},
				},
			},
			wantID:      "call-id-abc",
			wantName:    "my_tool",
			wantRespKey: "result",
			wantRespVal: "ok",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := aiplatformToGenaiContent(tt.input)
			if got == nil || len(got.Parts) == 0 {
				t.Fatal("expected at least one part, got nil or empty")
			}
			if tt.isResponse {
				fr := got.Parts[0].FunctionResponse
				if fr == nil {
					t.Fatal("expected FunctionResponse part, got nil")
				}
				if fr.ID != tt.wantID {
					t.Errorf("FunctionResponse.ID = %q, want %q", fr.ID, tt.wantID)
				}
				if fr.Name != tt.wantName {
					t.Errorf("FunctionResponse.Name = %q, want %q", fr.Name, tt.wantName)
				}
				if got, ok := fr.Response[tt.wantRespKey]; !ok || got != tt.wantRespVal {
					t.Errorf("FunctionResponse.Response[%q] = %v, want %q", tt.wantRespKey, got, tt.wantRespVal)
				}
			} else {
				fc := got.Parts[0].FunctionCall
				if fc == nil {
					t.Fatal("expected FunctionCall part, got nil")
				}
				if fc.ID != tt.wantID {
					t.Errorf("FunctionCall.ID = %q, want %q", fc.ID, tt.wantID)
				}
				if fc.Name != tt.wantName {
					t.Errorf("FunctionCall.Name = %q, want %q", fc.Name, tt.wantName)
				}
				if got, ok := fc.Args[tt.wantArgKey]; !ok || got != tt.wantArgVal {
					t.Errorf("FunctionCall.Args[%q] = %v, want %q", tt.wantArgKey, got, tt.wantArgVal)
				}
			}
		})
	}
}

func TestGetReasoningEngineID(t *testing.T) {
	tests := []struct {
		name             string
		existingEngineID string // Field: c.reasoningEngine
		inputAppName     string // Argument: appName
		expectedID       string
		expectError      bool
	}{
		{
			name:             "Client already has engine ID configured",
			existingEngineID: "999",
			inputAppName:     "irrelevant-input",
			expectedID:       "999",
			expectError:      false,
		},
		{
			name:             "Input is a direct numeric ID",
			existingEngineID: "",
			inputAppName:     "123456",
			expectedID:       "123456",
			expectError:      false,
		},
		{
			name:             "Input is a valid full resource path",
			existingEngineID: "",
			inputAppName:     "projects/my-project/locations/us-central1/reasoningEngines/555123",
			expectedID:       "555123",
			expectError:      false,
		},
		{
			name:             "Input is valid path with dashes and underscores in project/location",
			existingEngineID: "",
			inputAppName:     "projects/my_project-1/locations/us_central-1/reasoningEngines/888",
			expectedID:       "888",
			expectError:      false,
		},
		{
			name:             "Input is malformed (ID is not numeric)",
			existingEngineID: "",
			inputAppName:     "projects/proj/locations/loc/reasoningEngines/abc",
			expectedID:       "",
			expectError:      true,
		},
		{
			name:             "Input is malformed (missing path components)",
			existingEngineID: "",
			inputAppName:     "locations/us-central1/reasoningEngines/123",
			expectedID:       "",
			expectError:      true,
		},
		{
			name:             "Input is random text",
			existingEngineID: "",
			inputAppName:     "some-random-app-name",
			expectedID:       "",
			expectError:      true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Setup the client with the test case state
			c := &vertexAiClient{
				agentEngineData: &vertexai.AgentEngineData{
					ReasoningEngine: tt.existingEngineID,
				},
			}

			// Execute
			got, err := c.getReasoningEngineID(tt.inputAppName)

			// Check Error Expectation
			if (err != nil) != tt.expectError {
				t.Errorf("getReasoningEngineID() error = %v, expectError %v", err, tt.expectError)
				return
			}

			// Check Returned Value
			if got != tt.expectedID {
				t.Errorf("getReasoningEngineID() got = %v, want %v", got, tt.expectedID)
			}
		})
	}
}

// TestRawEventRoundTrip pins that fields lacking a dedicated SessionEvent
// column survive a raw_event write/read round-trip — NodeInfo in
// particular, which the legacy field-based path dropped — and that the
// fields already persisted via dedicated columns are not degraded.
func TestRawEventRoundTrip(t *testing.T) {
	tests := []struct {
		name  string
		event *session.Event
	}{
		{
			name: "workflow fields",
			event: &session.Event{
				InvocationID:   "inv-1",
				Author:         "agent-x",
				Branch:         "a.b",
				IsolationScope: "scope-1",
				Routes:         []string{"approve"},
				Output:         "the-output",
				NodeInfo: &session.NodeInfo{
					Path:            "wf/child@1",
					MessageAsOutput: true,
					OutputFor:       []string{"wf/child@1", "wf"},
				},
			},
		},
		{
			name: "content with text and function call",
			event: &session.Event{
				Author: "agent-x",
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Role: string(genai.RoleModel),
						Parts: []*genai.Part{
							{Text: "hello"},
							{FunctionCall: &genai.FunctionCall{
								ID:   "call-1",
								Name: "get_weather",
								Args: map[string]any{"city": "Stockholm"},
							}},
						},
					},
				},
			},
		},
		{
			name: "structured output",
			event: &session.Event{
				Author: "agent-x",
				Output: map[string]any{"score": float64(42), "label": "ok"},
			},
		},
		{
			// Typed map[string]int64 keeps its int type (unlike any-typed
			// Output/StateDelta; see TestRawEventNumericContract).
			name: "typed int64 artifact delta preserved",
			event: &session.Event{
				Author: "agent-x",
				Output: "x",
				Actions: session.EventActions{
					ArtifactDelta: map[string]int64{"file.png": 7},
				},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			raw, err := eventToRawEvent(tc.event)
			if err != nil {
				t.Fatalf("eventToRawEvent() error = %v", err)
			}
			got, err := eventFromRawEvent(raw)
			if err != nil {
				t.Fatalf("eventFromRawEvent() error = %v", err)
			}
			if diff := cmp.Diff(tc.event, got); diff != "" {
				t.Errorf("round-trip mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestRawEventNumericContract pins the documented contract (see
// eventToRawEvent): integers in the any-typed Output and StateDelta come
// back as float64.
func TestRawEventNumericContract(t *testing.T) {
	event := &session.Event{
		Author: "agent-x",
		Output: int64(9007199254740993), // 2^53 + 1
		Actions: session.EventActions{
			StateDelta: map[string]any{"count": 3},
		},
	}
	raw, err := eventToRawEvent(event)
	if err != nil {
		t.Fatalf("eventToRawEvent() error = %v", err)
	}
	got, err := eventFromRawEvent(raw)
	if err != nil {
		t.Fatalf("eventFromRawEvent() error = %v", err)
	}
	if _, ok := got.Output.(float64); !ok {
		t.Errorf("Output type = %T, want float64", got.Output)
	}
	if v, ok := got.Actions.StateDelta["count"].(float64); !ok || v != 3 {
		t.Errorf("StateDelta[count] = %#v, want float64(3)", got.Actions.StateDelta["count"])
	}
}

// TestCacheMetadataRoundTripsThroughRawEvent guards that context cache state
// survives the raw_event blob, in the form adk-python reads from it.
func TestCacheMetadataRoundTripsThroughRawEvent(t *testing.T) {
	want := &model.CacheMetadata{
		CacheName:       "cachedContents/1",
		ExpireTime:      time.Date(2026, 1, 1, 12, 30, 0, 0, time.UTC),
		InvocationsUsed: 2,
		CreatedAt:       time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC),
		Fingerprint:     "abc",
		ContentsCount:   4,
	}
	event := &session.Event{Author: "agent", LLMResponse: model.LLMResponse{CacheMetadata: want}}

	raw, err := eventToRawEvent(event)
	if err != nil {
		t.Fatalf("eventToRawEvent() error = %v", err)
	}
	cache, ok := raw.AsMap()["cacheMetadata"].(map[string]any)
	if !ok {
		t.Fatalf("raw_event has no cacheMetadata object: %v", raw.AsMap())
	}
	if _, ok := cache["cache_name"]; !ok {
		t.Errorf("raw_event cacheMetadata = %v, want adk-python's snake_case keys", cache)
	}

	got, err := eventFromRawEvent(raw)
	if err != nil {
		t.Fatalf("eventFromRawEvent() error = %v", err)
	}
	if diff := cmp.Diff(want, got.CacheMetadata); diff != "" {
		t.Errorf("CacheMetadata mismatch after the round trip (-want +got):\n%s", diff)
	}
}

// Check the existing payload rules independently of the client ID.
func TestEventNeedsRawEvent(t *testing.T) {
	tests := []struct {
		name  string
		event *session.Event
		want  bool
	}{
		{name: "plain event", event: &session.Event{Author: "user"}, want: false},
		{name: "with content only", event: &session.Event{
			LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("hi", genai.RoleUser)},
		}, want: false},
		{name: "with output", event: &session.Event{Output: "x"}, want: true},
		{name: "with node info", event: &session.Event{NodeInfo: &session.NodeInfo{Path: "wf"}}, want: true},
		{name: "with isolation scope", event: &session.Event{IsolationScope: "s"}, want: true},
		{name: "with routes", event: &session.Event{Routes: []string{"approve"}}, want: true},
		{name: "with requested input", event: &session.Event{
			RequestedInput: &session.RequestInput{InterruptID: "i"},
		}, want: true},
		{name: "with input transcription", event: &session.Event{
			LLMResponse: model.LLMResponse{InputTranscription: &genai.Transcription{Text: "hi"}},
		}, want: true},
		{name: "with output transcription", event: &session.Event{
			LLMResponse: model.LLMResponse{OutputTranscription: &genai.Transcription{Text: "hi"}},
		}, want: true},
		{name: "with cache metadata", event: &session.Event{
			LLMResponse: model.LLMResponse{CacheMetadata: &model.CacheMetadata{Fingerprint: "abc"}},
		}, want: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := eventNeedsRawEvent(tc.event); got != tc.want {
				t.Errorf("eventNeedsRawEvent() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestAiplatformToGenaiContentPreservesFunctionIDs(t *testing.T) {
	args, err := structpb.NewStruct(map[string]any{"city": "Stockholm"})
	if err != nil {
		t.Fatalf("structpb.NewStruct(args) failed: %v", err)
	}
	response, err := structpb.NewStruct(map[string]any{"temperature": 21})
	if err != nil {
		t.Fatalf("structpb.NewStruct(response) failed: %v", err)
	}

	content := aiplatformToGenaiContent(&aiplatformpb.SessionEvent{
		Content: &aiplatformpb.Content{
			Role: string(genai.RoleModel),
			Parts: []*aiplatformpb.Part{
				{
					Data: &aiplatformpb.Part_FunctionCall{
						FunctionCall: &aiplatformpb.FunctionCall{
							Id:   "call-123",
							Name: "get_weather",
							Args: args,
						},
					},
				},
				{
					Data: &aiplatformpb.Part_FunctionResponse{
						FunctionResponse: &aiplatformpb.FunctionResponse{
							Id:       "call-123",
							Name:     "get_weather",
							Response: response,
						},
					},
				},
			},
		},
	})

	if content == nil {
		t.Fatal("aiplatformToGenaiContent() returned nil content")
	}
	if got, want := len(content.Parts), 2; got != want {
		t.Fatalf("len(content.Parts) = %d, want %d", got, want)
	}

	functionCall := content.Parts[0].FunctionCall
	if functionCall == nil {
		t.Fatal("content.Parts[0].FunctionCall is nil")
	}
	if got, want := functionCall.ID, "call-123"; got != want {
		t.Errorf("FunctionCall.ID = %q, want %q", got, want)
	}

	functionResponse := content.Parts[1].FunctionResponse
	if functionResponse == nil {
		t.Fatal("content.Parts[1].FunctionResponse is nil")
	}
	if got, want := functionResponse.ID, "call-123"; got != want {
		t.Errorf("FunctionResponse.ID = %q, want %q", got, want)
	}
}

func TestToStructPB(t *testing.T) {
	tests := []struct {
		name        string
		input       any
		expectError bool
		validate    func(t *testing.T, s *structpb.Struct)
	}{
		{
			name:        "simple map representing function call args or function response",
			input:       map[string]any{"city": "Stockholm"},
			expectError: false,
			validate: func(t *testing.T, s *structpb.Struct) {
				if got, want := s.Fields["city"].GetStringValue(), "Stockholm"; got != want {
					t.Errorf("city = %q, want %q", got, want)
				}
			},
		},
		{
			name:        "invalid input",
			input:       "hello",
			expectError: true,
		},
		{
			// A tool that takes no arguments leaves FunctionCall.Args nil, which
			// marshals to the JSON literal "null". That must convert to an empty
			// Struct rather than an error, as structpb.NewStruct(nil) did.
			name:        "nil map converts to an empty struct",
			input:       map[string]any(nil),
			expectError: false,
			validate: func(t *testing.T, s *structpb.Struct) {
				if got := len(s.GetFields()); got != 0 {
					t.Errorf("len(fields) = %d, want 0", got)
				}
			},
		},
		{
			name:        "untyped nil converts to an empty struct",
			input:       nil,
			expectError: false,
			validate: func(t *testing.T, s *structpb.Struct) {
				if got := len(s.GetFields()); got != 0 {
					t.Errorf("len(fields) = %d, want 0", got)
				}
			},
		},
		{
			name: "custom struct representing possible state delta",
			input: struct {
				StringValue string
				BoolValue   bool
				IntValue    int32
				ArrayValue  []string
			}{
				StringValue: "value",
				BoolValue:   false,
				IntValue:    123,
				ArrayValue:  []string{"value"},
			},
			expectError: false,
			validate: func(t *testing.T, s *structpb.Struct) {
				if _, exists := s.Fields["StringValue"]; !exists {
					t.Error("expected 'StringValue' field to exist")
				}
				if _, exists := s.Fields["BoolValue"]; !exists {
					t.Error("expected 'Boolvalue' field to exist")
				}
				if _, exists := s.Fields["IntValue"]; !exists {
					t.Error("expected 'IntValue' field to exist")
				}
				if _, exists := s.Fields["ArrayValue"]; !exists {
					t.Error("expected 'ArrayValue' field to exist")
				}
			},
		},
		{
			name: "custom struct representing possible state delta respects json tags and omitempty",
			input: struct {
				StringValue      string   `json:"string_value"`
				BoolValue        bool     `json:"bool_value"`
				IntValue         int32    `json:"int_value"`
				ArrayValue       []string `json:"array_value"`
				EmptyStringValue string   `json:"empty_string_value,omitempty"`
			}{
				StringValue:      "value",
				BoolValue:        false,
				IntValue:         123,
				ArrayValue:       []string{"value"},
				EmptyStringValue: "",
			},
			expectError: false,
			validate: func(t *testing.T, s *structpb.Struct) {
				if _, exists := s.Fields["string_value"]; !exists {
					t.Error("expected 'string_value' field to exist")
				}
				if _, exists := s.Fields["bool_value"]; !exists {
					t.Error("expected 'bool_value' field to exist")
				}
				if _, exists := s.Fields["int_value"]; !exists {
					t.Error("expected 'int_value' field to exist")
				}
				if _, exists := s.Fields["array_value"]; !exists {
					t.Error("expected 'array_value' field to exist")
				}
				if _, exists := s.Fields["empty_string_value"]; exists {
					t.Error("unexpected 'empty_string_value' field")
				}
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := toStructPB(tt.input)
			if (err != nil) != tt.expectError {
				t.Errorf("toStructPB() error = %v, expectError %v", err, tt.expectError)
			}
			if !tt.expectError && tt.validate != nil {
				tt.validate(t, result)
			}
		})
	}
}

func TestCreateAiplatformpbContent(t *testing.T) {
	tests := []struct {
		name        string
		event       *session.Event
		expectError bool
		wantParts   int
		wantText    string
	}{
		{
			name: "simple function call args",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Parts: []*genai.Part{
							genai.NewPartFromFunctionCall("tool", map[string]any{
								"city": "Stockholm",
							}),
						},
						Role: genai.RoleUser,
					},
				},
			},
			expectError: false,
		},
		{
			// Regression: a tool declaring no parameters yields a FunctionCall
			// with nil Args. This must persist rather than fail the AppendEvent.
			name: "function call with nil args",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Parts: []*genai.Part{
							{FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "get_time"}},
						},
						Role: genai.RoleModel,
					},
				},
			},
			expectError: false,
		},
		{
			// Regression: a tool returning no payload yields a FunctionResponse
			// with nil Response.
			name: "function response with nil response",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Parts: []*genai.Part{
							{FunctionResponse: &genai.FunctionResponse{ID: "call-1", Name: "get_time"}},
						},
						Role: genai.RoleUser,
					},
				},
			},
			expectError: false,
		},
		{
			name: "simple function response",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Parts: []*genai.Part{
							genai.NewPartFromFunctionResponse("tool", map[string]any{
								"city": "Stockholm",
							}),
						},
						Role: genai.RoleUser,
					},
				},
			},
			expectError: false,
		},
		{
			name: "executable code",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Parts: []*genai.Part{
							genai.NewPartFromExecutableCode("print('hello')", genai.LanguagePython),
						},
						Role: genai.RoleModel,
					},
				},
			},
			expectError: false,
		},
		{
			name: "code execution result",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Parts: []*genai.Part{
							genai.NewPartFromCodeExecutionResult(genai.OutcomeOK, "hello"),
						},
						Role: genai.RoleUser,
					},
				},
			},
			expectError: false,
		},
		{
			name: "file data",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Parts: []*genai.Part{
							genai.NewPartFromURI("gs://bucket/file.txt", "text/plain"),
						},
						Role: genai.RoleUser,
					},
				},
			},
			expectError: false,
		},
		{
			name: "nil part skipped",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Parts: []*genai.Part{
							nil,
							genai.NewPartFromText("hi"),
						},
						Role: genai.RoleUser,
					},
				},
			},
			expectError: false,
			wantParts:   1,
			wantText:    "hi",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := createAiplatformpbContent(tt.event)
			if (err != nil) != tt.expectError {
				t.Fatalf("createAiplatformpbContent() error = %v, expectError %v", err, tt.expectError)
			}
			if tt.wantParts > 0 {
				if got == nil || len(got.Parts) != tt.wantParts {
					t.Fatalf("createAiplatformpbContent() got %d parts, want %d", len(got.GetParts()), tt.wantParts)
				}
			}
			if tt.wantText != "" {
				if got == nil || len(got.Parts) == 0 {
					t.Fatalf("createAiplatformpbContent() returned no parts")
				}
				textPart, ok := got.Parts[0].Data.(*aiplatformpb.Part_Text)
				if !ok {
					t.Fatalf("createAiplatformpbContent() part 0 is %T, want *aiplatformpb.Part_Text", got.Parts[0].Data)
				}
				if textPart.Text != tt.wantText {
					t.Errorf("createAiplatformpbContent() part text = %q, want %q", textPart.Text, tt.wantText)
				}
			}
		})
	}
}

func TestCreateAiplatformpbMetadata(t *testing.T) {
	tests := []struct {
		name        string
		event       *session.Event
		expectError bool
	}{
		{
			name: "simple custom metadata",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					CustomMetadata: map[string]any{
						"key": "value",
					},
				},
			},
			expectError: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := createAiplatformpbMetadata(tt.event)
			if (err != nil) != tt.expectError {
				t.Errorf("createAiplatformpbMetadata() error = %v, expectError %v", err, tt.expectError)
			}
		})
	}
}

func TestEventActionsConverters(t *testing.T) {
	tests := []struct {
		name string
		run  func(t *testing.T)
	}{
		{
			name: "session to aiplatform includes artifact delta",
			run: func(t *testing.T) {
				wantStateDelta := map[string]any{"user:theme": "dark"}
				wantArtifactDelta := map[string]int32{"chart.html": 3, "table.csv": 7}
				event := &session.Event{
					Actions: session.EventActions{
						StateDelta:    wantStateDelta,
						ArtifactDelta: map[string]int64{"chart.html": 3, "table.csv": 7},
					},
				}

				actions, err := createAiplatformpbEventActions(event)
				if err != nil {
					t.Fatalf("createAiplatformpbEventActions() failed: %v", err)
				}
				if actions == nil {
					t.Fatal("createAiplatformpbEventActions() returned nil")
				}
				if actions.StateDelta == nil {
					t.Fatal("actions.StateDelta is nil")
				}
				if diff := cmp.Diff(wantStateDelta, actions.StateDelta.AsMap()); diff != "" {
					t.Errorf("actions.StateDelta mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(wantArtifactDelta, actions.ArtifactDelta); diff != "" {
					t.Errorf("actions.ArtifactDelta mismatch (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "session to aiplatform rejects artifact version outside int32",
			run: func(t *testing.T) {
				event := &session.Event{
					Actions: session.EventActions{
						ArtifactDelta: map[string]int64{"chart.html": int64(math.MaxInt32) + 1},
					},
				}

				_, err := createAiplatformpbEventActions(event)
				if err == nil {
					t.Fatal("createAiplatformpbEventActions() succeeded, want error")
				}
				want := `artifact "chart.html" version 2147483648 does not fit in int32`
				if got := err.Error(); got != want {
					t.Errorf("createAiplatformpbEventActions() error = %q, want %q", got, want)
				}
			},
		},
		{
			name: "aiplatform to session includes artifact delta",
			run: func(t *testing.T) {
				want := session.EventActions{
					StateDelta:    map[string]any{"user:theme": "dark"},
					ArtifactDelta: map[string]int64{"chart.html": 3, "table.csv": 7},
				}
				stateDelta, err := structpb.NewStruct(map[string]any{"user:theme": "dark"})
				if err != nil {
					t.Fatalf("structpb.NewStruct() failed: %v", err)
				}

				actions, err := aiplatformToSessionEventActions(&aiplatformpb.EventActions{
					StateDelta:    stateDelta,
					ArtifactDelta: map[string]int32{"chart.html": 3, "table.csv": 7},
				})
				if err != nil {
					t.Fatalf("aiplatformToSessionEventActions() failed: %v", err)
				}

				if diff := cmp.Diff(want, actions); diff != "" {
					t.Errorf("actions mismatch (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "aiplatform to session nil actions",
			run: func(t *testing.T) {
				actions, err := aiplatformToSessionEventActions(nil)
				if err != nil {
					t.Fatalf("aiplatformToSessionEventActions() failed: %v", err)
				}
				if diff := cmp.Diff(session.EventActions{}, actions); diff != "" {
					t.Errorf("actions mismatch (-want +got):\n%s", diff)
				}
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, tt.run)
	}
}

func TestVertexAiClientEventActionsRoundTrip(t *testing.T) {
	tests := []struct {
		name string
		in   session.EventActions
		want session.EventActions
	}{
		{
			name: "artifact delta only",
			in: session.EventActions{
				ArtifactDelta: map[string]int64{"chart.html": 1},
			},
			want: session.EventActions{
				StateDelta:    map[string]any{},
				ArtifactDelta: map[string]int64{"chart.html": 1},
			},
		},
		{
			name: "state delta only",
			in: session.EventActions{
				StateDelta: map[string]any{"user:theme": "dark"},
			},
			want: session.EventActions{
				StateDelta: map[string]any{"user:theme": "dark"},
			},
		},
		{
			name: "both deltas",
			in: session.EventActions{
				StateDelta:    map[string]any{"user:theme": "dark"},
				ArtifactDelta: map[string]int64{"chart.html": 1},
			},
			want: session.EventActions{
				StateDelta:    map[string]any{"user:theme": "dark"},
				ArtifactDelta: map[string]int64{"chart.html": 1},
			},
		},
		{
			name: "empty deltas",
			in: session.EventActions{
				StateDelta:    map[string]any{},
				ArtifactDelta: map[string]int64{},
			},
			want: session.EventActions{
				StateDelta: map[string]any{},
			},
		},
		{
			name: "no actions at all",
			in:   session.EventActions{},
			want: session.EventActions{
				StateDelta: map[string]any{},
			},
		},
	}

	for _, tc := range tests {
		for _, mode := range []struct{ name, id string }{
			{"with client ID", "client-id"},
			{"without client ID", ""},
		} {
			t.Run(tc.name+"/"+mode.name, func(t *testing.T) {
				event := &session.Event{ID: mode.id, Author: "agent", InvocationID: "invocation-1", Actions: tc.in}
				if !cmp.Equal(tc.want, roundTripEvent(t, event).Actions) {
					t.Error("actions changed on reload")
				}
			})
		}
	}
}

func TestVertexAiClientEventMapsRoundTrip(t *testing.T) {
	empty := map[string]any{}
	for _, tc := range []struct {
		name, id, scope              string
		input                        map[string]any
		wantMetadata, wantToolObject string
	}{
		{name: "empty", id: "client-id", input: empty, wantMetadata: "{}", wantToolObject: "{}"},
		{name: "nil", id: "client-id", wantMetadata: "null", wantToolObject: "{}"},
		{
			name: "populated", id: "client-id", input: map[string]any{"count": 1},
			wantMetadata: `{"count":1}`, wantToolObject: `{"count":1}`,
		},
		{name: "server ID", input: empty, wantMetadata: "{}", wantToolObject: "{}"},
		// IsolationScope already required raw_event, where empty maps were omitted.
		{name: "existing raw event", id: "client-id", scope: "scope", input: empty, wantMetadata: "null", wantToolObject: "null"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			event := &session.Event{ID: tc.id, Author: "agent", InvocationID: "invocation-1", IsolationScope: tc.scope}
			event.CustomMetadata = tc.input
			event.Content = &genai.Content{Parts: []*genai.Part{
				genai.NewPartFromFunctionCall("tool", tc.input),
				genai.NewPartFromFunctionResponse("tool", tc.input),
			}}
			got := roundTripEvent(t, event)
			if got.Content == nil || len(got.Content.Parts) != 2 {
				t.Fatal("expected a function call and response on reload")
			}
			call, response := got.Content.Parts[0].FunctionCall, got.Content.Parts[1].FunctionResponse
			if call == nil || response == nil {
				t.Fatal("missing function call or response on reload")
			}
			// Model adapters marshal the response map as a separate payload.
			check := func(name string, value map[string]any, want string) {
				t.Helper()
				b, err := json.Marshal(value)
				if err != nil || string(b) != want {
					t.Errorf("unexpected %s JSON on reload", name)
				}
			}
			check("metadata", got.CustomMetadata, tc.wantMetadata)
			check("function arguments", call.Args, tc.wantToolObject)
			check("function response", response.Response, tc.wantToolObject)
		})
	}
}

func roundTripEvent(t *testing.T, event *session.Event) *session.Event {
	t.Helper()
	ctx := t.Context()
	client := newFakeVertexAiClient(t, &fakeVertexAiSessionService{})
	if err := client.appendEvent(ctx, "test-app", "session-1", event); err != nil {
		t.Fatalf("appendEvent() failed: %v", err)
	}
	got, err := client.listSessionEvents(ctx, "test-app", "session-1", time.Time{}, 0)
	if err != nil {
		t.Fatalf("listSessionEvents() failed: %v", err)
	}
	if len(got) != 1 {
		t.Fatalf("got %d events, want 1", len(got))
	}
	if event.ID != "" && got[0].ID != event.ID {
		t.Error("event lost its client ID on reload")
	}
	return got[0]
}

// testAuthConfig is a credential request as a tool records it. The token
// endpoint auth method and the scopes are set, so it reads back unchanged.
func testAuthConfig() toolauth.Config {
	return toolauth.Config{
		AuthScheme: toolauth.Scheme{
			Type: toolauth.SchemeTypeOAuth2,
			Flows: &toolauth.OAuthFlows{AuthorizationCode: &toolauth.OAuthFlow{
				AuthorizationURL: "https://example.com/authorize",
				TokenURL:         "https://example.com/token",
				Scopes:           map[string]string{"read": "Read"},
			}},
		},
		RawAuthCredential: &toolauth.Credential{
			AuthType: toolauth.CredentialTypeOAuth2,
			OAuth2:   &toolauth.OAuth2Auth{ClientID: "cid", TokenEndpointAuthMethod: "client_secret_basic"},
		},
		CredentialKey: "my_tool_tokens",
	}
}

// pythonRequestedAuthConfigs is the actions.requested_auth_configs value that
// adk-python 2.12.0 writes for testAuthConfig under call-1
// (vertex_ai_session_service.py).
const pythonRequestedAuthConfigs = `{"call-1":{"authScheme":{"flows":{"authorizationCode":{"authorizationUrl":"https://example.com/authorize","scopes":{"read":"Read"},"tokenUrl":"https://example.com/token"}},"type":"oauth2"},` +
	`"credentialKey":"my_tool_tokens","rawAuthCredential":{"authType":"oauth2","oauth2":{"clientId":"cid","tokenEndpointAuthMethod":"client_secret_basic"}}}}`

func TestVertexAiClientRequestedAuthConfigsMatchPython(t *testing.T) {
	t.Run("written_as_adk-python_writes_them", func(t *testing.T) {
		ctx := t.Context()
		service := &fakeVertexAiSessionService{}
		client := newFakeVertexAiClient(t, service)

		event := session.NewEvent(ctx, "invocation-1")
		event.Author = "agent"
		event.Actions.RequestedAuthConfigs = map[string]toolauth.Config{"call-1": testAuthConfig()}
		if err := client.appendEvent(ctx, "test-app", "session-1", event); err != nil {
			t.Fatalf("appendEvent() failed: %v", err)
		}

		want := &structpb.Struct{}
		if err := want.UnmarshalJSON([]byte(pythonRequestedAuthConfigs)); err != nil {
			t.Fatalf("UnmarshalJSON() failed: %v", err)
		}
		got := service.events[0].GetActions().GetRequestedAuthConfigs()
		if diff := cmp.Diff(want.AsMap(), got.AsMap()); diff != "" {
			t.Errorf("requested_auth_configs differs from adk-python (-want +got):\n%s", diff)
		}
	})

	t.Run("read_as_adk-python_writes_them", func(t *testing.T) {
		configs := &structpb.Struct{}
		if err := configs.UnmarshalJSON([]byte(pythonRequestedAuthConfigs)); err != nil {
			t.Fatalf("UnmarshalJSON() failed: %v", err)
		}
		service := &fakeVertexAiSessionService{events: []*aiplatformpb.SessionEvent{{
			Name:    "sessions/session-1/events/event-1",
			Author:  "agent",
			Actions: &aiplatformpb.EventActions{RequestedAuthConfigs: configs},
		}}}
		client := newFakeVertexAiClient(t, service)

		got, err := client.listSessionEvents(t.Context(), "test-app", "session-1", time.Time{}, 0)
		if err != nil {
			t.Fatalf("listSessionEvents() failed: %v", err)
		}
		if len(got) != 1 {
			t.Fatalf("len(got) = %d, want 1", len(got))
		}
		want := map[string]toolauth.Config{"call-1": testAuthConfig()}
		if diff := cmp.Diff(want, got[0].Actions.RequestedAuthConfigs); diff != "" {
			t.Errorf("RequestedAuthConfigs mismatch (-want +got):\n%s", diff)
		}
	})

	// adk-python writes raw_event on every event, and Go reads raw_event in
	// preference to the actions column, so this is the path a request written
	// by adk-python takes.
	t.Run("read_from_raw_event_as_adk-python_writes_it", func(t *testing.T) {
		raw := &structpb.Struct{}
		if err := raw.UnmarshalJSON([]byte(pythonRawEventWithAuthRequest)); err != nil {
			t.Fatalf("UnmarshalJSON() failed: %v", err)
		}
		service := &fakeVertexAiSessionService{events: []*aiplatformpb.SessionEvent{{
			Name:     "sessions/session-1/events/e1",
			Author:   "agent",
			RawEvent: raw,
		}}}
		client := newFakeVertexAiClient(t, service)

		got, err := client.listSessionEvents(t.Context(), "test-app", "session-1", time.Time{}, 0)
		if err != nil {
			t.Fatalf("listSessionEvents() failed: %v", err)
		}
		if len(got) != 1 {
			t.Fatalf("len(got) = %d, want 1", len(got))
		}
		want := map[string]toolauth.Config{"call-1": {
			AuthScheme: toolauth.Scheme{
				Type: toolauth.SchemeTypeOAuth2,
				Flows: &toolauth.OAuthFlows{AuthorizationCode: &toolauth.OAuthFlow{
					AuthorizationURL: "https://example.com/authorize",
					TokenURL:         "https://example.com/token",
					Scopes:           map[string]string{"read": "Read"},
				}},
			},
			RawAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2: &toolauth.OAuth2Auth{
					ClientID:                "cid",
					RedirectURI:             "https://app.example/cb",
					TokenEndpointAuthMethod: "client_secret_basic",
				},
			},
			ExchangedAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2: &toolauth.OAuth2Auth{
					ClientID:                "cid",
					AuthURI:                 pythonAuthURI,
					State:                   "jSeMibpnQgvDzbS8Mm6d3NL2u1iv9G",
					RedirectURI:             "https://app.example/cb",
					TokenEndpointAuthMethod: "client_secret_basic",
				},
			},
			CredentialKey: "my_tool_tokens",
		}}
		if diff := cmp.Diff(want, got[0].Actions.RequestedAuthConfigs); diff != "" {
			t.Errorf("RequestedAuthConfigs mismatch (-want +got):\n%s", diff)
		}
	})
}

// pythonAuthURI is the authorization URI adk-python 2.12.0 generated for the
// request in pythonRawEventWithAuthRequest.
const pythonAuthURI = "https://example.com/authorize?response_type=code&client_id=cid&redirect_uri=https%3A%2F%2Fapp.example%2Fcb" +
	"&scope=read&state=jSeMibpnQgvDzbS8Mm6d3NL2u1iv9G&access_type=offline&prompt=consent"

// pythonRawEventWithAuthRequest is the raw_event adk-python 2.12.0 writes
// (vertex_ai_session_service.py) for an event whose tool called
// request_credential with an OAuth2 authorization code config, client secret
// included. The stored request is AuthHandler.generate_auth_request output:
// the secret is gone, and the exchanged credential carries the auth URI and
// state.
const pythonRawEventWithAuthRequest = `{"invocationId":"inv-1","author":"agent","actions":{"stateDelta":{},"artifactDelta":{},` +
	`"requestedAuthConfigs":{"call-1":{"authScheme":{"type":"oauth2","flows":{"authorizationCode":{"scopes":{"read":"Read"},` +
	`"authorizationUrl":"https://example.com/authorize","tokenUrl":"https://example.com/token"}}},` +
	`"rawAuthCredential":{"authType":"oauth2","oauth2":{"clientId":"cid","redirectUri":"https://app.example/cb","tokenEndpointAuthMethod":"client_secret_basic"}},` +
	`"exchangedAuthCredential":{"authType":"oauth2","oauth2":{"clientId":"cid","authUri":"` + pythonAuthURI + `",` +
	`"state":"jSeMibpnQgvDzbS8Mm6d3NL2u1iv9G","redirectUri":"https://app.example/cb","tokenEndpointAuthMethod":"client_secret_basic"}},` +
	`"credentialKey":"my_tool_tokens"}},"requestedToolConfirmations":{}},"nodeInfo":{"path":""},"id":"e1","timestamp":1700000000.0}`

func TestVertexAiClientRejectsRequestedAuthConfigThatDoesNotDecode(t *testing.T) {
	// Dropping a request Go cannot read would lose the pending sign-in without
	// a trace, so the read fails. adk-python fails the read the same way for a
	// request it cannot validate (Event.model_validate in _from_api_event).
	for _, tc := range []struct {
		name  string
		event func(t *testing.T) *aiplatformpb.SessionEvent
	}{
		{
			// A scheme with no type, and no field to infer one from.
			name: "actions column",
			event: func(t *testing.T) *aiplatformpb.SessionEvent {
				configs, err := structpb.NewStruct(map[string]any{"call-1": map[string]any{"authScheme": map[string]any{}}})
				if err != nil {
					t.Fatalf("structpb.NewStruct() failed: %v", err)
				}
				return &aiplatformpb.SessionEvent{
					Name:    "sessions/session-1/events/event-1",
					Author:  "agent",
					Actions: &aiplatformpb.EventActions{RequestedAuthConfigs: configs},
				}
			},
		},
		{
			// An implicit flow without authorizationUrl, as adk-python 2.12.0
			// writes it. adk-python reads this scheme back as a
			// CustomAuthScheme; toolauth rejects the flow.
			name: "raw_event",
			event: func(t *testing.T) *aiplatformpb.SessionEvent {
				raw := &structpb.Struct{}
				if err := raw.UnmarshalJSON([]byte(`{"invocationId":"inv-1","author":"agent","actions":{"stateDelta":{},"artifactDelta":{},` +
					`"requestedAuthConfigs":{"call-1":{"authScheme":{"type":"oauth2","flows":{"implicit":{"tokenUrl":"https://t"}}},"credentialKey":"k"}},` +
					`"requestedToolConfirmations":{}},"nodeInfo":{"path":""},"id":"e2","timestamp":1700000000.0}`)); err != nil {
					t.Fatalf("UnmarshalJSON() failed: %v", err)
				}
				return &aiplatformpb.SessionEvent{
					Name:     "sessions/session-1/events/e2",
					Author:   "agent",
					RawEvent: raw,
				}
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			service := &fakeVertexAiSessionService{events: []*aiplatformpb.SessionEvent{tc.event(t)}}
			client := newFakeVertexAiClient(t, service)

			if _, err := client.listSessionEvents(t.Context(), "test-app", "session-1", time.Time{}, 0); err == nil {
				t.Error("listSessionEvents() succeeded, want an error for a requested auth config that does not decode")
			}
		})
	}
}

func TestVertexAiClientRejectsRequestedAuthConfigThatDoesNotEncode(t *testing.T) {
	// Writing an event whose request cannot be encoded or decoded back would
	// either lose the request or make every later read of the session fail, so
	// the append fails.
	withNaN := testAuthConfig()
	withNaN.Extra = map[string]any{"ratio": math.NaN()}

	for _, tc := range []struct {
		name   string
		config toolauth.Config
	}{
		{
			name:   "NaN in extra",
			config: withNaN,
		},
		{
			name:   "zero scheme",
			config: toolauth.Config{CredentialKey: "k"},
		},
		{
			name: "oauth2 flow without URLs",
			config: toolauth.Config{
				AuthScheme: toolauth.Scheme{
					Type:  toolauth.SchemeTypeOAuth2,
					Flows: &toolauth.OAuthFlows{AuthorizationCode: &toolauth.OAuthFlow{}},
				},
			},
		},
		{
			name: "credential without authType",
			config: toolauth.Config{
				AuthScheme:        toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Key"},
				RawAuthCredential: &toolauth.Credential{APIKey: "k"},
			},
		},
		{
			// structpb keeps numbers as float64, and as a float64 this is
			// 2^63, which does not fit expiresAt on the way back.
			name: "expiresAt that float64 rounds out of range",
			config: toolauth.Config{
				AuthScheme: toolauth.Scheme{
					Type:  toolauth.SchemeTypeOAuth2,
					Flows: &toolauth.OAuthFlows{ClientCredentials: &toolauth.OAuthFlow{TokenURL: "https://example.com/token"}},
				},
				RawAuthCredential: &toolauth.Credential{
					AuthType: toolauth.CredentialTypeOAuth2,
					OAuth2:   &toolauth.OAuth2Auth{ClientID: "cid", ExpiresAt: math.MaxInt64},
				},
			},
		},
		{
			name: "number in extra beyond float64",
			config: toolauth.Config{
				AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Key"},
				Extra:      map[string]any{"big": json.Number("1e400")},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			client := newFakeVertexAiClient(t, &fakeVertexAiSessionService{})

			event := session.NewEvent(ctx, "invocation-1")
			event.Author = "agent"
			event.Actions.RequestedAuthConfigs = map[string]toolauth.Config{"call-1": tc.config}

			if err := client.appendEvent(ctx, "test-app", "session-1", event); err == nil {
				t.Errorf("appendEvent() succeeded, want an error")
			}
			got, err := client.listSessionEvents(ctx, "test-app", "session-1", time.Time{}, 0)
			if err != nil {
				t.Fatalf("listSessionEvents() after rejected appendEvent failed: %v", err)
			}
			if len(got) != 0 {
				t.Errorf("listSessionEvents() returned %d events, want 0", len(got))
			}
		})
	}
}

// The service half of the suite case that casesWithoutReplay skips: a refused
// event reaches neither the backend nor the caller's session.
func TestAppendEvent_requestedAuthConfigThatDoesNotDecode_leavesSessionUntouched(t *testing.T) {
	s, fake := newFakeService(t)
	sess := &localSession{appName: "123", userID: "user1", sessionID: "owned"}
	event := &session.Event{ID: "e1", Author: "agent", InvocationID: "inv1", Actions: session.EventActions{
		RequestedAuthConfigs: map[string]toolauth.Config{"call-1": {CredentialKey: "k"}},
	}}

	if err := s.AppendEvent(t.Context(), sess, event); err == nil {
		t.Fatal("AppendEvent() succeeded, want an error for a request that does not decode")
	}
	if got := fake.appends.Load(); got != 0 {
		t.Errorf("AppendEvent RPCs = %d, want 0", got)
	}
	if n := sess.Events().Len(); n != 0 {
		t.Errorf("the caller's session holds %d events after the refused append, want 0", n)
	}
}

type fakeVertexAiSessionService struct {
	aiplatformpb.UnimplementedSessionServiceServer
	events []*aiplatformpb.SessionEvent
}

func (s *fakeVertexAiSessionService) GetSession(ctx context.Context, req *aiplatformpb.GetSessionRequest) (*aiplatformpb.Session, error) {
	return &aiplatformpb.Session{
		Name:       req.GetName(),
		UserId:     "user1",
		UpdateTime: timestamppb.Now(),
	}, nil
}

func (s *fakeVertexAiSessionService) AppendEvent(ctx context.Context, req *aiplatformpb.AppendEventRequest) (*aiplatformpb.AppendEventResponse, error) {
	event, ok := proto.Clone(req.Event).(*aiplatformpb.SessionEvent)
	if !ok {
		return nil, fmt.Errorf("unexpected event type %T", req.Event)
	}
	event.Name = fmt.Sprintf("%s/events/event-%d", req.Name, len(s.events)+1)
	if event.Actions == nil {
		// Vertex AI materializes an empty Actions message on read-back.
		event.Actions = &aiplatformpb.EventActions{}
	}
	s.events = append(s.events, event)
	return &aiplatformpb.AppendEventResponse{}, nil
}

func (s *fakeVertexAiSessionService) ListEvents(ctx context.Context, req *aiplatformpb.ListEventsRequest) (*aiplatformpb.ListEventsResponse, error) {
	events := make([]*aiplatformpb.SessionEvent, 0, len(s.events))
	for _, event := range s.events {
		cloned, ok := proto.Clone(event).(*aiplatformpb.SessionEvent)
		if !ok {
			return nil, fmt.Errorf("unexpected event type %T", event)
		}
		events = append(events, cloned)
	}
	return &aiplatformpb.ListEventsResponse{SessionEvents: events}, nil
}

func newFakeVertexAiClient(t *testing.T, service aiplatformpb.SessionServiceServer) *vertexAiClient {
	t.Helper()

	listener := bufconn.Listen(1024 * 1024)
	server := grpc.NewServer()
	aiplatformpb.RegisterSessionServiceServer(server, service)
	go func() {
		_ = server.Serve(listener)
	}()
	t.Cleanup(func() {
		server.Stop()
		_ = listener.Close()
	})

	conn, err := grpc.NewClient("passthrough:///bufnet",
		grpc.WithContextDialer(func(context.Context, string) (net.Conn, error) {
			return listener.Dial()
		}),
		grpc.WithTransportCredentials(insecure.NewCredentials()),
	)
	if err != nil {
		t.Fatalf("grpc.NewClient() failed: %v", err)
	}
	t.Cleanup(func() {
		_ = conn.Close()
	})

	client, err := newVertexAiClient(t.Context(), "us-central1", "test-project", "123",
		option.WithGRPCConn(conn),
		option.WithoutAuthentication(),
	)
	if err != nil {
		t.Fatalf("newVertexAiClient() failed: %v", err)
	}
	t.Cleanup(func() {
		if err := client.Close(); err != nil {
			t.Errorf("client.Close() failed: %v", err)
		}
	})
	return client
}

// TestVertexAiClientTranscriptionRoundTrip pins that live audio
// transcriptions survive storage. RunLive appends a finished transcription as
// an event with no Content, and the contents processor turns it back into a
// user or model turn for later requests, so an event stored without it loses
// that turn from the model's history after a reload.
func TestVertexAiClientTranscriptionRoundTrip(t *testing.T) {
	tests := []struct {
		name string
		in   model.LLMResponse
	}{
		{
			name: "input transcription",
			in:   model.LLMResponse{InputTranscription: &genai.Transcription{Text: "what time is it", Finished: true}},
		},
		{
			name: "output transcription",
			in:   model.LLMResponse{OutputTranscription: &genai.Transcription{Text: "it is noon", Finished: true}},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			service := &fakeVertexAiSessionService{}
			client := newFakeVertexAiClient(t, service)

			event := session.NewEvent(ctx, "invocation-1")
			event.Author = "agent"
			event.LLMResponse = tc.in

			if err := client.appendEvent(ctx, "test-app", "session-1", event); err != nil {
				t.Fatalf("appendEvent() failed: %v", err)
			}
			got, err := client.listSessionEvents(ctx, "test-app", "session-1", time.Time{}, 0)
			if err != nil {
				t.Fatalf("listSessionEvents() failed: %v", err)
			}
			if gotLen := len(got); gotLen != 1 {
				t.Fatalf("len(got) = %d, want 1", gotLen)
			}
			if diff := cmp.Diff(tc.in.InputTranscription, got[0].InputTranscription); diff != "" {
				t.Errorf("InputTranscription mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.in.OutputTranscription, got[0].OutputTranscription); diff != "" {
				t.Errorf("OutputTranscription mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestAiplatformToGenaiContent_OtherParts(t *testing.T) {
	input := &aiplatformpb.SessionEvent{
		Content: &aiplatformpb.Content{
			Role: "model",
			Parts: []*aiplatformpb.Part{
				{
					Data: &aiplatformpb.Part_ExecutableCode{
						ExecutableCode: &aiplatformpb.ExecutableCode{
							Code:     "print('hello')",
							Language: aiplatformpb.ExecutableCode_PYTHON,
						},
					},
				},
				{
					Data: &aiplatformpb.Part_CodeExecutionResult{
						CodeExecutionResult: &aiplatformpb.CodeExecutionResult{
							Outcome: aiplatformpb.CodeExecutionResult_OUTCOME_OK,
							Output:  "hello",
						},
					},
				},
				{
					Data: &aiplatformpb.Part_FileData{
						FileData: &aiplatformpb.FileData{
							MimeType: "text/plain",
							FileUri:  "gs://bucket/file.txt",
						},
					},
				},
			},
		},
	}

	got := aiplatformToGenaiContent(input)
	want := &genai.Content{
		Role: "model",
		Parts: []*genai.Part{
			genai.NewPartFromExecutableCode("print('hello')", genai.LanguagePython),
			genai.NewPartFromCodeExecutionResult(genai.OutcomeOK, "hello"),
			genai.NewPartFromURI("gs://bucket/file.txt", "text/plain"),
		},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("aiplatformToGenaiContent() mismatch (-want +got):\n%s", diff)
	}
}

func TestEventNeedsRawEventForEventActions(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		actions session.EventActions
		want    bool
	}{
		{
			name:    "plain event stays on legacy wire format",
			actions: session.EventActions{},
			want:    false,
		},
		{
			name: "state and artifact deltas stay on legacy wire format",
			actions: session.EventActions{
				StateDelta:    map[string]any{"k": "v"},
				ArtifactDelta: map[string]int64{"a.txt": 1},
			},
			want: false,
		},
		{
			name:    "transfer to agent requires raw_event",
			actions: session.EventActions{TransferToAgent: "sub_agent"},
			want:    true,
		},
		{
			name:    "escalate requires raw_event",
			actions: session.EventActions{Escalate: true},
			want:    true,
		},
		{
			name:    "skip summarization requires raw_event",
			actions: session.EventActions{SkipSummarization: true},
			want:    true,
		},
		{
			name: "requested tool confirmations requires raw_event",
			actions: session.EventActions{
				RequestedToolConfirmations: map[string]toolconfirmation.ToolConfirmation{
					"call-1": {Hint: "confirm delete", Confirmed: false},
				},
			},
			want: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ev := &session.Event{
				Author:       "agent",
				InvocationID: "inv-1",
				Actions:      tc.actions,
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromText("ok", genai.RoleModel),
				},
			}
			if got := eventNeedsRawEvent(ev); got != tc.want {
				t.Errorf("eventNeedsRawEvent() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestEventActionsRoundTrip(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		actions session.EventActions
	}{
		{
			name:    "transfer to agent",
			actions: session.EventActions{TransferToAgent: "billing_agent"},
		},
		{
			name:    "escalate",
			actions: session.EventActions{Escalate: true},
		},
		{
			name:    "skip summarization",
			actions: session.EventActions{SkipSummarization: true},
		},
		{
			name: "requested tool confirmations",
			actions: session.EventActions{
				RequestedToolConfirmations: map[string]toolconfirmation.ToolConfirmation{
					"call-1": {Hint: "approve transfer?", Confirmed: false, Payload: map[string]any{"amount": float64(50)}},
					"call-2": {Hint: "already approved", Confirmed: true},
				},
			},
		},
		{
			name: "transfer to agent with state delta",
			actions: session.EventActions{
				StateDelta:      map[string]any{"step": "handoff"},
				TransferToAgent: "billing_agent",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			fake := &fakeVertexAiSessionService{}
			svc := &vertexAiService{client: newFakeVertexAiClient(t, fake)}
			sess := &localSession{
				appName:   "123",
				userID:    "user1",
				sessionID: "s1",
				state:     map[string]any{},
			}
			ev := &session.Event{
				ID:           "evt-1",
				Author:       "agent",
				InvocationID: "inv-1",
				Actions:      tc.actions,
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromText("done", genai.RoleModel),
				},
			}
			if err := svc.AppendEvent(t.Context(), sess, ev); err != nil {
				t.Fatalf("AppendEvent() error = %v", err)
			}

			gotResp, err := svc.Get(t.Context(), &session.GetRequest{
				AppName:   "123",
				UserID:    "user1",
				SessionID: "s1",
			})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}
			if gotResp.Session.Events().Len() != 1 {
				t.Fatalf("Events().Len() = %d, want 1", gotResp.Session.Events().Len())
			}
			gotActions := gotResp.Session.Events().At(0).Actions
			if diff := cmp.Diff(tc.actions, gotActions); diff != "" {
				t.Errorf("Actions mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// What a model reports about its reply has no SessionEvent column that ADK
// writes, so it must survive the round trip through raw_event.
func TestModelResponseMetadataRoundTrip(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		resp model.LLMResponse
	}{
		{
			name: "usage metadata",
			resp: model.LLMResponse{UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
				PromptTokenCount: 100, CandidatesTokenCount: 5, TotalTokenCount: 105,
			}},
		},
		{
			name: "citation metadata",
			resp: model.LLMResponse{CitationMetadata: &genai.CitationMetadata{
				Citations: []*genai.Citation{{Title: "test", URI: "https://example.com"}},
			}},
		},
		{
			name: "logprobs result",
			resp: model.LLMResponse{LogprobsResult: &genai.LogprobsResult{
				ChosenCandidates: []*genai.LogprobsResultCandidate{{Token: "hi", LogProbability: -0.5}},
			}},
		},
		{name: "average logprobs", resp: model.LLMResponse{AvgLogprobs: -0.5}},
		{name: "finish reason", resp: model.LLMResponse{FinishReason: genai.FinishReasonMaxTokens}},
		{name: "model version", resp: model.LLMResponse{ModelVersion: "gemini-2.5-flash-001"}},
		{name: "session resumption handle", resp: model.LLMResponse{SessionResumptionHandle: "handle-1"}},
		{
			// The response of the shared suite's with_all_fields case, which
			// has no matching replay.
			name: "with column-backed fields",
			resp: model.LLMResponse{
				TurnComplete:      true,
				Interrupted:       true,
				ErrorCode:         "error_code",
				ErrorMessage:      "error_message",
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"query1"}},
				UsageMetadata:     &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 1, CandidatesTokenCount: 1, TotalTokenCount: 2},
				CitationMetadata:  &genai.CitationMetadata{Citations: []*genai.Citation{{Title: "test", URI: "google.com"}}},
				CustomMetadata:    map[string]any{"custom_key": "custom_value"},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			svc := &vertexAiService{client: newFakeVertexAiClient(t, &fakeVertexAiSessionService{})}
			sess := &localSession{appName: "123", userID: "user1", sessionID: "s1", state: map[string]any{}}
			want := tc.resp
			want.Content = genai.NewContentFromText("hi", genai.RoleModel)
			// A client ID would trigger raw_event even if the metadata were overlooked.
			ev := &session.Event{Author: "agent", InvocationID: "inv-1", LLMResponse: want}
			if err := svc.AppendEvent(t.Context(), sess, ev); err != nil {
				t.Fatalf("AppendEvent() error = %v", err)
			}

			got, err := svc.Get(t.Context(), &session.GetRequest{AppName: "123", UserID: "user1", SessionID: "s1"})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}
			if n := got.Session.Events().Len(); n != 1 {
				t.Fatalf("Events().Len() = %d, want 1", n)
			}
			if diff := cmp.Diff(want, got.Session.Events().At(0).LLMResponse); diff != "" {
				t.Errorf("LLMResponse mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
