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

package telemetry

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"maps"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"google.golang.org/genai"

	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/telemetry/errortype"
	"google.golang.org/adk/v2/internal/telemetry/toolscope"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/anthropicmodel"
	"google.golang.org/adk/v2/session"
)

var errTest = errors.New("test error")

// fakeAgent satisfies both [AgentLike] and [agentinternal.Agent]
// by embedding [agentinternal.State] (which provides the unexported
// internal() method required by the Agent interface). Used by
// node-tracing tests to drive startAgentSpan and [InstrumentAgent]
// without spinning up a real agent.
type fakeAgent struct {
	agentinternal.State
	name        string
	description string
}

func (f *fakeAgent) Name() string        { return f.name }
func (f *fakeAgent) Description() string { return f.description }

// fakeInvocationContext satisfies [InvocationContext]. The session
// is built lazily from the in-memory service so the conversation
// ID attribute matches sessionID exactly.
type fakeInvocationContext struct {
	t            *testing.T
	sessionID    string
	invocationID string
	sess         session.Session
}

func (f *fakeInvocationContext) Session() session.Session {
	if f.sess == nil {
		svc := session.InMemoryService()
		resp, err := svc.Create(context.Background(), &session.CreateRequest{
			AppName:   "test_app",
			UserID:    "test_user",
			SessionID: f.sessionID,
		})
		if err != nil {
			f.t.Fatalf("session create: %v", err)
		}
		f.sess = resp.Session
	}
	return f.sess
}

func (f *fakeInvocationContext) InvocationID() string { return f.invocationID }

func TestInvokeAgent(t *testing.T) {
	sessionID := "test-session"
	invocationID := "test-invocation-id"
	a := &fakeAgent{
		State:       agentinternal.State{AgentType: agentinternal.TypeLLMAgent},
		name:        "test-agent",
		description: "test-agent-description",
	}
	ictx := &fakeInvocationContext{t: t, sessionID: sessionID, invocationID: invocationID}
	tests := []struct {
		name       string
		err        error
		wantName   string
		wantStatus codes.Code
		wantAttrs  map[attribute.Key]string
	}{
		{
			name:       "Success",
			wantName:   "invoke_agent test-agent",
			wantStatus: codes.Unset,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIOperationNameKey:    "invoke_agent",
				semconv.GenAIAgentNameKey:        "test-agent",
				semconv.GenAIAgentDescriptionKey: "test-agent-description",
				semconv.GenAIConversationIDKey:   "test-session",
				gcpVertexAgentInvocationID:       invocationID,
			},
		},
		{
			name:       "Error",
			err:        errTest,
			wantName:   "invoke_agent test-agent",
			wantStatus: codes.Error,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIOperationNameKey:    "invoke_agent",
				semconv.GenAIAgentNameKey:        "test-agent",
				semconv.GenAIAgentDescriptionKey: "test-agent-description",
				semconv.GenAIConversationIDKey:   "test-session",
				gcpVertexAgentInvocationID:       invocationID,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exporter := setupTestTracer(t)
			ctx := t.Context()

			_, span := startAgentSpan(ctx, ictx, a)
			span.RecordError(tc.err)
			span.End()

			spans := exporter.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("expected 1 span, got %d", len(spans))
			}
			gotSpan := spans[0]

			if gotSpan.Name != tc.wantName {
				t.Errorf("expected span name %q, got %q", tc.wantName, gotSpan.Name)
			}
			if gotSpan.Status.Code != tc.wantStatus {
				t.Errorf("expected status %v, got %v", tc.wantStatus, gotSpan.Status.Code)
			}
			if tc.err != nil {
				if gotSpan.Status.Description != tc.err.Error() {
					t.Errorf("expected status description %q, got %q", tc.err.Error(), gotSpan.Status.Description)
				}
			}

			if tc.wantAttrs != nil {
				gotAttrs := attributesToMap(gotSpan.Attributes)
				for k, v := range tc.wantAttrs {
					if gotAttrs[k] != v {
						t.Errorf("attribute %q: got %q, want %q", k, gotAttrs[k], v)
					}
				}
			}
		})
	}
}

func TestGenerateContent(t *testing.T) {
	invocationID := "test-invocation-id"
	tests := []struct {
		name         string
		startParams  GenerateContentParams
		resultParams generateContentResult
		wantName     string
		wantStatus   codes.Code
		wantAttrs    map[attribute.Key]string
	}{
		{
			name: "Success",
			startParams: GenerateContentParams{
				ModelName:    "test-model",
				InvocationID: invocationID,
			},
			resultParams: generateContentResult{
				Response: &model.LLMResponse{
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:        10,
						CandidatesTokenCount:    20,
						CachedContentTokenCount: 5,
						ThoughtsTokenCount:      15,
					},
					FinishReason: genai.FinishReasonStop,
				},
			},
			wantName:   "generate_content test-model",
			wantStatus: codes.Unset,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIOperationNameKey:         "generate_content",
				semconv.GenAIRequestModelKey:          "test-model",
				semconv.GenAIUsageInputTokensKey:      "10",
				semconv.GenAIUsageOutputTokensKey:     "35",
				genAIUsageCacheReadInputTokens:        "5",
				genAIUsageReasoningOutputTokens:       "15",
				semconv.GenAIResponseFinishReasonsKey: "[\"stop\"]",
				gcpVertexAgentInvocationID:            invocationID,
			},
		},
		{
			name: "CacheWrites",
			startParams: GenerateContentParams{
				ModelName:    "test-model",
				InvocationID: invocationID,
			},
			resultParams: generateContentResult{
				Response: &model.LLMResponse{
					UsageMetadata:  &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 10, CandidatesTokenCount: 20},
					CustomMetadata: map[string]any{anthropicmodel.CacheCreationInputTokensMetadataKey: int64(6)},
					FinishReason:   genai.FinishReasonStop,
				},
			},
			wantName:   "generate_content test-model",
			wantStatus: codes.Unset,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIUsageInputTokensKey: "10",
				genAIUsageCacheWriteInputTokens:  "6",
			},
		},
		{
			// Server-side tool use (e.g. Google Search grounding) feeds tokens back to
			// the model as input and reports them outside PromptTokenCount, so
			// input_tokens must be the sum of the two.
			name: "ToolUsePromptTokensCountAsInput",
			startParams: GenerateContentParams{
				ModelName:    "test-model",
				InvocationID: invocationID,
			},
			resultParams: generateContentResult{
				Response: &model.LLMResponse{
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:        10,
						ToolUsePromptTokenCount: 7,
						CandidatesTokenCount:    20,
						ThoughtsTokenCount:      15,
					},
					FinishReason: genai.FinishReasonStop,
				},
			},
			wantName:   "generate_content test-model",
			wantStatus: codes.Unset,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIUsageInputTokensKey:  "17",
				semconv.GenAIUsageOutputTokensKey: "35",
			},
		},
		{
			name: "Error",
			startParams: GenerateContentParams{
				ModelName:    "test-model",
				InvocationID: invocationID,
			},
			resultParams: generateContentResult{
				Error: errTest,
			},
			wantName:   "generate_content test-model",
			wantStatus: codes.Error,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIOperationNameKey:         "generate_content",
				semconv.GenAIRequestModelKey:          "test-model",
				semconv.GenAIResponseFinishReasonsKey: "[\"error\"]",
				gcpVertexAgentInvocationID:            invocationID,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exporter := setupTestTracer(t)
			ctx := t.Context()

			_, span := startGenerateContentSpan(ctx, tc.startParams)
			traceGenerateContentResult(span, tc.resultParams)
			span.End()

			spans := exporter.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("expected 1 span, got %d", len(spans))
			}
			gotSpan := spans[0]

			if gotSpan.Name != tc.wantName {
				t.Errorf("expected span name %q, got %q", tc.wantName, gotSpan.Name)
			}
			if gotSpan.Status.Code != tc.wantStatus {
				t.Errorf("expected status %v, got %v", tc.wantStatus, gotSpan.Status.Code)
			}
			if tc.resultParams.Error != nil {
				if gotSpan.Status.Description != tc.resultParams.Error.Error() {
					t.Errorf("expected status description %q, got %q", tc.resultParams.Error.Error(), gotSpan.Status.Description)
				}
			}

			if tc.wantAttrs != nil {
				gotAttrs := attributesToMap(gotSpan.Attributes)
				for k, v := range tc.wantAttrs {
					if gotAttrs[k] != v {
						t.Errorf("attribute %q: got %q, want %q", k, gotAttrs[k], v)
					}
				}
			}
		})
	}
}

func TestTraceGenerateContentResult_MapsFinishReason(t *testing.T) {
	toolCall := &genai.Content{Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "lookup"}}}}
	tests := []struct {
		name     string
		response *model.LLMResponse
		// earlier are the responses streamed before response.
		earlier     []*model.LLMResponse
		err         error
		want        string
		wantMissing bool
	}{
		{
			name:     "stop",
			response: &model.LLMResponse{FinishReason: genai.FinishReasonStop},
			want:     "stop",
		},
		{
			name: "tool call",
			response: &model.LLMResponse{
				Content:      &genai.Content{Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "lookup"}}}},
				FinishReason: genai.FinishReasonStop,
			},
			want: "tool_call",
		},
		{
			name: "tool call streamed before stop",
			earlier: []*model.LLMResponse{
				{Content: genai.NewContentFromText("looking", genai.RoleModel)},
				{Content: toolCall},
				{Content: genai.NewContentFromText("it up", genai.RoleModel)},
			},
			response: &model.LLMResponse{FinishReason: genai.FinishReasonStop},
			want:     "tool_call",
		},
		{
			name:     "text streamed before stop",
			earlier:  []*model.LLMResponse{{Content: genai.NewContentFromText("hi", genai.RoleModel)}},
			response: &model.LLMResponse{FinishReason: genai.FinishReasonStop},
			want:     "stop",
		},
		{
			name:     "tool call streamed before length",
			earlier:  []*model.LLMResponse{{Content: toolCall}},
			response: &model.LLMResponse{FinishReason: genai.FinishReasonMaxTokens},
			want:     "length",
		},
		{
			name:     "length",
			response: &model.LLMResponse{FinishReason: genai.FinishReasonMaxTokens},
			want:     "length",
		},
		{
			name:        "unreported",
			response:    &model.LLMResponse{Content: genai.NewContentFromText("mid-stream", genai.RoleModel)},
			wantMissing: true,
		},
		{
			name:        "unspecified",
			response:    &model.LLMResponse{FinishReason: genai.FinishReasonUnspecified},
			wantMissing: true,
		},
		{
			name:     "safety error code",
			response: &model.LLMResponse{FinishReason: genai.FinishReasonSafety, ErrorCode: "SAFETY"},
			want:     "error",
		},
		{
			name: "stream error",
			response: &model.LLMResponse{
				Content: &genai.Content{Parts: []*genai.Part{{Text: "partial"}}},
				Partial: true,
			},
			err:  errTest,
			want: "error",
		},
		{
			name: "stream error without response",
			err:  errTest,
			want: "error",
		},
		{
			name:        "without response or error",
			wantMissing: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exporter := setupTestTracer(t)
			_, span := startGenerateContentSpan(t.Context(), GenerateContentParams{ModelName: "test-model"})
			result := generateContentResult{Response: tc.response, Error: tc.err}
			if tc.earlier != nil {
				result.Responses = append(tc.earlier, tc.response)
			}
			traceGenerateContentResult(span, result)
			span.End()

			spans := exporter.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("expected 1 span, got %d", len(spans))
			}
			attrs := attributesToMap(spans[0].Attributes)
			if tc.wantMissing {
				if _, ok := attrs[semconv.GenAIResponseFinishReasonsKey]; ok {
					t.Errorf("finish reason is present, want it to be absent")
				}
				return
			}
			want := "[\"" + tc.want + "\"]"
			if got := attrs[semconv.GenAIResponseFinishReasonsKey]; got != want {
				t.Errorf("finish reason = %q, want %q", got, want)
			}
		})
	}
}

func TestTraceGenerateContentResult_NilResponseNilErrorLeavesSpanSuccessful(t *testing.T) {
	exporter := setupTestTracer(t)
	_, span := startGenerateContentSpan(t.Context(), GenerateContentParams{ModelName: "test-model"})

	traceGenerateContentResult(span, generateContentResult{})
	span.End()

	spans := exporter.GetSpans()
	if len(spans) != 1 {
		t.Fatalf("expected 1 span, got %d", len(spans))
	}
	if got := spans[0].Status.Code; got != codes.Unset {
		t.Fatalf("span status = %v, want %v", got, codes.Unset)
	}
	if attrs := attributesToMap(spans[0].Attributes); attrs != nil {
		if _, ok := attrs[semconv.GenAIResponseFinishReasonsKey]; ok {
			t.Fatalf("finish reason attribute is present, want it to be absent")
		}
	}
}

func TestExecuteTool(t *testing.T) {
	tests := []struct {
		name         string
		startParams  StartExecuteToolSpanParams
		resultParams TraceToolResultParams
		wantName     string
		wantStatus   codes.Code
		wantAttrs    map[attribute.Key]string
	}{
		{
			name: "Success",
			startParams: StartExecuteToolSpanParams{
				ToolName: "test-tool",
				Args:     map[string]any{"arg": "val"},
			},
			resultParams: TraceToolResultParams{
				Description:   "tool-description",
				ResponseEvent: &session.Event{ID: "test-event"},
			},
			wantName:   "execute_tool test-tool",
			wantStatus: codes.Unset,
			wantAttrs: map[attribute.Key]string{
				semconv.GenAIOperationNameKey:   "execute_tool",
				semconv.GenAIToolNameKey:        "test-tool",
				semconv.GenAIToolDescriptionKey: "tool-description",
			},
		},
		{
			name: "Error",
			startParams: StartExecuteToolSpanParams{
				ToolName: "test-tool",
			},
			resultParams: TraceToolResultParams{
				Description: "tool-description",
				Error:       errTest,
			},
			wantName:   "execute_tool test-tool",
			wantStatus: codes.Error,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exporter := setupTestTracer(t)
			ctx := t.Context()

			_, span := StartExecuteToolSpan(ctx, tc.startParams)
			TraceToolResult(span, tc.resultParams)
			span.End()

			spans := exporter.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("expected 1 span, got %d", len(spans))
			}
			gotSpan := spans[0]

			if gotSpan.Name != tc.wantName {
				t.Errorf("expected span name %q, got %q", tc.wantName, gotSpan.Name)
			}
			if gotSpan.Status.Code != tc.wantStatus {
				t.Errorf("expected status %v, got %v", tc.wantStatus, gotSpan.Status.Code)
			}
			if tc.resultParams.Error != nil {
				if gotSpan.Status.Description != tc.resultParams.Error.Error() {
					t.Errorf("expected status description %q, got %q", tc.resultParams.Error.Error(), gotSpan.Status.Description)
				}
			}

			if tc.wantAttrs != nil {
				gotAttrs := attributesToMap(gotSpan.Attributes)
				for k, v := range tc.wantAttrs {
					if gotAttrs[k] != v {
						t.Errorf("attribute %q: got %q, want %q", k, gotAttrs[k], v)
					}
				}
			}
		})
	}
}

func TestTraceMergedToolCallsResult(t *testing.T) {
	base := map[attribute.Key]string{
		semconv.GenAIOperationNameKey:   "execute_tool",
		semconv.GenAIToolNameKey:        mergeToolName,
		semconv.GenAIToolDescriptionKey: mergeToolName,
	}
	placeholder := maps.Clone(base)
	placeholder[gcpVertexAgentToolCallArgsName] = "N/A"
	placeholder[gcpVertexAgentToolResponseName] = "{}"
	withContent := maps.Clone(placeholder)
	withContent[gcpVertexAgentToolResponseName] = "null"
	for _, tc := range []struct {
		schemaVersion string
		capture       string
		want          map[attribute.Key]string
	}{
		{otelSemconv136, "", placeholder},
		{otelSemconv136, "EVENT_ONLY", placeholder},
		{otelSemconv136, "SPAN_ONLY", withContent},
		{otelSemconv136, "SPAN_AND_EVENT", withContent},
		{"otel_semconv_1_44", "SPAN_AND_EVENT", base},
	} {
		t.Run(tc.schemaVersion+"/"+tc.capture, func(t *testing.T) {
			setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: tc.schemaVersion, captureMessageContentEnvVar: tc.capture})
			exporter := setupTestTracer(t)

			_, span := StartTrace(t.Context(), "execute_tool (merged)")
			TraceMergedToolCallsResult(span, nil, nil)
			span.End()

			if diff := cmp.Diff(tc.want, attributesToMap(exporter.GetSpans()[0].Attributes)); diff != "" {
				t.Errorf("attributes mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestExecuteTool_OmitsWhatIsUnknown(t *testing.T) {
	setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: "otel_semconv_1_44", captureMessageContentEnvVar: "SPAN_ONLY"})
	exporter := setupTestTracer(t)

	_, span := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{ToolName: "t"})
	TraceToolResult(span, TraceToolResultParams{Description: "d", ResponseEvent: &session.Event{ID: "e", LLMResponse: model.LLMResponse{
		Content: &genai.Content{Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{Name: "t"}}}},
	}}})
	span.End()

	want := map[attribute.Key]string{
		semconv.GenAIOperationNameKey:   "execute_tool",
		semconv.GenAIToolNameKey:        "t",
		semconv.GenAIToolDescriptionKey: "d",
		gcpVertexAgentEventID:           "e",
	}
	if diff := cmp.Diff(want, attributesToMap(exporter.GetSpans()[0].Attributes)); diff != "" {
		t.Errorf("attributes mismatch (-want +got):\n%s", diff)
	}
}

func TestExecuteTool_LegacyToolContent(t *testing.T) {
	event := func(resp map[string]any) *session.Event {
		return &session.Event{ID: "e", LLMResponse: model.LLMResponse{
			Content: &genai.Content{Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: "c", Response: resp}}}},
		}}
	}
	for _, tc := range []struct {
		capture      string
		resp         map[string]any
		wantArgs     string
		wantResponse string
	}{
		{"", map[string]any{"r": "v"}, "{}", "{}"},
		{"EVENT_ONLY", map[string]any{"r": "v"}, "{}", "{}"},
		{"SPAN_ONLY", map[string]any{"r": "v"}, `{"a":"v"}`, `{"r":"v"}`},
		{"SPAN_ONLY", nil, `{"a":"v"}`, "<not specified>"},
	} {
		t.Run(fmt.Sprintf("%s/%v", tc.capture, tc.resp), func(t *testing.T) {
			setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: otelSemconv136, captureMessageContentEnvVar: tc.capture})
			exporter := setupTestTracer(t)

			_, span := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{ToolName: "t", Args: map[string]any{"a": "v"}})
			TraceToolResult(span, TraceToolResultParams{Description: "d", ResponseEvent: event(tc.resp)})
			span.End()

			got := attributesToMap(exporter.GetSpans()[0].Attributes)
			if got[gcpVertexAgentToolCallArgsName] != tc.wantArgs {
				t.Errorf("tool_call_args = %q, want %q", got[gcpVertexAgentToolCallArgsName], tc.wantArgs)
			}
			if got[gcpVertexAgentToolResponseName] != tc.wantResponse {
				t.Errorf("tool_response = %q, want %q", got[gcpVertexAgentToolResponseName], tc.wantResponse)
			}
			if got[semconv.GenAIToolCallIDKey] != "c" {
				t.Errorf("tool call ID = %q, want %q", got[semconv.GenAIToolCallIDKey], "c")
			}
		})
	}
}

func TestInvokeWorkflowNested(t *testing.T) {
	for _, tc := range []struct {
		schemaVersion string
		want          bool
	}{{otelSemconv136, false}, {"otel_semconv_1_44", true}} {
		t.Run(tc.schemaVersion, func(t *testing.T) {
			setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: tc.schemaVersion})
			exporter := setupTestTracer(t)

			ctx, outer := startInvokeWorkflowSpan(t.Context(), "outer", "s")
			_, inner := startInvokeWorkflowSpan(ctx, "inner", "s")
			inner.End()
			outer.End()

			for _, s := range exporter.GetSpans() {
				_, nested := attributesToMap(s.Attributes)[genAIWorkflowNested]
				if want := tc.want && s.Name == "invoke_workflow inner"; nested != want {
					t.Errorf("%s: nested = %t, want %t", s.Name, nested, want)
				}
			}
		})
	}
}

// RecordPanicSpan marks its span failed with the generic error under every
// configuration, and records the panic value and the stack only when content
// capture on spans is enabled, because the value may be user data.
func TestRecordPanicSpan(t *testing.T) {
	for _, tc := range []struct {
		capture    string
		wantDetail bool
	}{{"", false}, {"EVENT_ONLY", false}, {"SPAN_ONLY", true}, {"SPAN_AND_EVENT", true}} {
		t.Run(fmt.Sprintf("capture=%q", tc.capture), func(t *testing.T) {
			setEnvForTesting(t, map[string]string{captureMessageContentEnvVar: tc.capture})
			exporter := setupTestTracer(t)

			err := errors.New(`node "boom" panicked`)
			panicErr := errors.New("node \"boom\" panicked: secret-user-data-123\nstack: goroutine 7 [running]:")
			RecordPanicSpan(t.Context(), err, panicErr)

			spans := exporter.GetSpans()
			if len(spans) != 1 || spans[0].Name != "node_panic" {
				t.Fatalf("exported spans = %v, want one node_panic span", spans)
			}
			s := spans[0]
			if s.Status.Code != codes.Error || s.Status.Description != err.Error() {
				t.Errorf("status = %v %q, want Error %q", s.Status.Code, s.Status.Description, err.Error())
			}
			var messages []string
			for _, ev := range s.Events {
				for _, at := range ev.Attributes {
					if at.Key == "exception.message" {
						messages = append(messages, at.Value.Emit())
					}
				}
			}
			want := []string{err.Error()}
			if tc.wantDetail {
				want = []string{panicErr.Error(), err.Error()}
			}
			if diff := cmp.Diff(want, messages); diff != "" {
				t.Errorf("exception messages mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func setEnvForTesting(t *testing.T, env map[string]string) {
	t.Helper()
	// Runs after t.Setenv restores the environment.
	t.Cleanup(ApplyEnv)
	for k, v := range env {
		t.Setenv(k, v)
	}
	ApplyEnv()
}

func setupTestTracer(t *testing.T) *tracetest.InMemoryExporter {
	t.Helper()
	exporter := tracetest.NewInMemoryExporter()
	tp := sdktrace.NewTracerProvider(
		sdktrace.WithSyncer(exporter),
	)

	OverrideTracerForTesting(t, tp)
	return exporter
}

func attributesToMap(attrs []attribute.KeyValue) map[attribute.Key]string {
	m := make(map[attribute.Key]string, len(attrs))
	for _, attr := range attrs {
		m[attr.Key] = attr.Value.Emit()
	}
	return m
}

func TestSchemaURL(t *testing.T) {
	for _, tc := range []struct {
		schema string
		want   string
	}{
		{"otel_semconv_1_36", semconv.SchemaURL},
		{"otel_semconv_1_44", "https://opentelemetry.io/schemas/1.44.0"},
		{"", "https://opentelemetry.io/schemas/1.44.0"},
	} {
		t.Run(tc.schema, func(t *testing.T) {
			setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: tc.schema})
			spans := setupTestTracer(t)
			logs := &inMemoryExporter{}
			OverrideLoggerForTesting(t, sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(logs))))
			call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) { yield(&model.LLMResponse{}, nil) }
			}
			params := GenerateContentParams{ModelName: "m", Request: &model.LLMRequest{}}
			for _, err := range InstrumentGenerateContent(t.Context(), params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }, call) {
				if err != nil {
					t.Fatalf("InstrumentGenerateContent() error = %v", err)
				}
			}

			if len(spans.GetSpans()) != 1 {
				t.Fatalf("got %d spans, want 1", len(spans.GetSpans()))
			}
			if got := spans.GetSpans()[0].InstrumentationScope.SchemaURL; got != tc.want {
				t.Errorf("span schema URL = %q, want %q", got, tc.want)
			}
			if len(logs.records) == 0 {
				t.Fatal("no log records emitted")
			}
			for _, r := range logs.records {
				if got := r.InstrumentationScope().SchemaURL; got != tc.want {
					t.Errorf("log record %s schema URL = %q, want %q", r.EventName(), got, tc.want)
				}
			}
		})
	}
}

func TestTraceGenerateContentResult_ResponseModel(t *testing.T) {
	tests := []struct {
		name       string
		schema     string
		result     generateContentResult
		want       string
		wantAbsent bool
	}{
		{
			name:   "default schema uses response ModelVersion over RequestModel",
			schema: "otel_semconv_1_44",
			result: generateContentResult{
				RequestModel: "requested-model",
				Response:     &model.LLMResponse{ModelVersion: "served-model-v2", FinishReason: genai.FinishReasonStop},
			},
			want: "served-model-v2",
		},
		{
			name:   "legacy schema uses response ModelVersion over RequestModel",
			schema: "otel_semconv_1_36",
			result: generateContentResult{
				RequestModel: "requested-model",
				Response:     &model.LLMResponse{ModelVersion: "served-legacy"},
			},
			want: "served-legacy",
		},
		{
			name:   "falls back to RequestModel when ModelVersion is empty",
			schema: "otel_semconv_1_44",
			result: generateContentResult{
				RequestModel: "requested-model",
				Response:     &model.LLMResponse{FinishReason: genai.FinishReasonStop},
			},
			want: "requested-model",
		},
		{
			name:   "omits attribute when both ModelVersion and RequestModel are empty",
			schema: "otel_semconv_1_44",
			result: generateContentResult{
				Response: &model.LLMResponse{FinishReason: genai.FinishReasonStop},
			},
			wantAbsent: true,
		},
		{
			name:   "omits attribute on error with nil response",
			schema: "otel_semconv_1_44",
			result: generateContentResult{
				RequestModel: "requested-model",
				Error:        errTest,
			},
			wantAbsent: true,
		},
		{
			name:   "default schema selects latest non-empty ModelVersion across streamed chunks",
			schema: "otel_semconv_1_44",
			result: generateContentResult{
				RequestModel: "requested-model",
				Response:     &model.LLMResponse{FinishReason: genai.FinishReasonStop},
				Responses: []*model.LLMResponse{
					{ModelVersion: "served-v1", Partial: true},
					{ModelVersion: "served-v2", Partial: true},
					{FinishReason: genai.FinishReasonStop},
				},
			},
			want: "served-v2",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: tc.schema})
			exporter := setupTestTracer(t)

			_, span := startGenerateContentSpan(t.Context(), GenerateContentParams{ModelName: tc.result.RequestModel})
			traceGenerateContentResult(span, tc.result)
			span.End()

			attrs := attributesToMap(exporter.GetSpans()[0].Attributes)
			got, ok := attrs[semconv.GenAIResponseModelKey]
			if tc.wantAbsent {
				if ok {
					t.Fatalf("gen_ai.response.model = %q, want absent", got)
				}
				return
			}
			if !ok || got != tc.want {
				t.Fatalf("gen_ai.response.model = %q (present=%v), want %q", got, ok, tc.want)
			}
		})
	}
}

func TestRecordError(t *testing.T) {
	tests := []struct {
		name          string
		schema        string
		err           error
		wantStatus    codes.Code
		wantEvent     bool
		wantErrorType string
	}{
		{
			name:       "nil error",
			schema:     "otel_semconv_1_44",
			wantStatus: codes.Unset,
		},
		{
			name:       "context.Canceled is not an error",
			schema:     "otel_semconv_1_44",
			err:        context.Canceled,
			wantStatus: codes.Unset,
		},
		{
			name:       "wrapped context.Canceled is not an error",
			schema:     "otel_semconv_1_44",
			err:        fmt.Errorf("aborted: %w", context.Canceled),
			wantStatus: codes.Unset,
		},
		{
			name:       "context.Canceled is not an error in legacy schema",
			schema:     "otel_semconv_1_36",
			err:        context.Canceled,
			wantStatus: codes.Unset,
		},
		{
			name:          "context.DeadlineExceeded is an error",
			schema:        "otel_semconv_1_44",
			err:           context.DeadlineExceeded,
			wantStatus:    codes.Error,
			wantEvent:     true,
			wantErrorType: "context.deadlineExceededError",
		},
		{
			name:          "regular error in default schema",
			schema:        "otel_semconv_1_44",
			err:           errTest,
			wantStatus:    codes.Error,
			wantEvent:     true,
			wantErrorType: "*errors.errorString",
		},
		{
			name:       "regular error in legacy schema omits error.type",
			schema:     "otel_semconv_1_36",
			err:        errTest,
			wantStatus: codes.Error,
			wantEvent:  true,
		},
		{
			name:          "APIError records status code as error.type",
			schema:        "otel_semconv_1_44",
			err:           fmt.Errorf("call: %w", genai.APIError{Code: 429}),
			wantStatus:    codes.Error,
			wantEvent:     true,
			wantErrorType: "429",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			setEnvForTesting(t, map[string]string{adkTelemetrySchemaVersionOptIn: tc.schema})
			exporter := setupTestTracer(t)

			_, span := StartTrace(t.Context(), "test-op")
			RecordError(span, tc.err)
			span.End()

			spans := exporter.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("got %d spans, want 1", len(spans))
			}
			got := spans[0]
			if got.Status.Code != tc.wantStatus {
				t.Errorf("Status.Code = %v, want %v", got.Status.Code, tc.wantStatus)
			}
			if gotEvent := len(got.Events) > 0; gotEvent != tc.wantEvent {
				t.Errorf("has exception event = %v (events=%v), want %v", gotEvent, got.Events, tc.wantEvent)
			}
			attrs := attributesToMap(got.Attributes)
			gotType, hasType := attrs[semconv.ErrorTypeKey]
			if tc.wantErrorType == "" {
				if hasType {
					t.Errorf("error.type = %q, want absent", gotType)
				}
			} else if !hasType || gotType != tc.wantErrorType {
				t.Errorf("error.type = %q (present=%v), want %q", gotType, hasType, tc.wantErrorType)
			}
		})
	}
}

const (
	skillNameAttr         = attribute.Key("gen_ai.skill.name")
	skillDescriptionAttr  = attribute.Key("gen_ai.skill.description")
	skillResourceNameAttr = attribute.Key("gen_ai.skill.resource.name")
)

func TestErrorTypeWith_CanceledIgnored(t *testing.T) {
	err := errortype.With(fmt.Errorf("canceled: %w", context.Canceled), "SKILL_NOT_FOUND")
	if got := notCanceledError(err); got != nil {
		t.Fatalf("notCanceledError(%v) = %v, want nil", err, got)
	}
}

func TestSkillTelemetry_Spans(t *testing.T) {
	t.Run("confirmed load_skill sets skill attributes without renaming span", func(t *testing.T) {
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		exporter := setupTestTracer(t)

		toolCtx, toolSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
			ToolName:  "load_skill",
			AgentName: "specialist",
		})
		scope := toolscope.FromContext(toolCtx)
		scope.TrackSkillLoad("weather-report")
		scope.ConfirmSkillLoad("weather-report", "Formats weather reports.")
		toolSpan.End()
		toolSpan.End() // idempotent double End

		spans := exporter.GetSpans()
		if len(spans) != 1 {
			t.Fatalf("got %d spans, want 1", len(spans))
		}
		if spans[0].Name != "execute_tool load_skill" {
			t.Errorf("span name = %q, want 'execute_tool load_skill'", spans[0].Name)
		}
		attrs := attributesToMap(spans[0].Attributes)
		if got, want := attrs[skillNameAttr], "weather-report"; got != want {
			t.Errorf("gen_ai.skill.name = %q, want %q", got, want)
		}
		if got, want := attrs[skillDescriptionAttr], "Formats weather reports."; got != want {
			t.Errorf("gen_ai.skill.description = %q, want %q", got, want)
		}
	})

	t.Run("unconfirmed failed load_skill sets raw skill name and semantic error.type on span and duration metric", func(t *testing.T) {
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		exporter := setupTestTracer(t)
		reader := setupTestMeter(t)

		toolCtx, toolSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
			ToolName:  "load_skill",
			AgentName: "specialist",
		})
		toolscope.FromContext(toolCtx).TrackSkillLoad("nonexistent-skill")
		toolSpan.RecordError(errortype.With(errors.New("not found"), "SKILL_NOT_FOUND"))
		toolSpan.End()

		spans := exporter.GetSpans()
		if len(spans) != 1 || spans[0].Name != "execute_tool load_skill" {
			t.Fatalf("unexpected spans: %v", spans)
		}
		attrs := attributesToMap(spans[0].Attributes)
		if attrs[skillNameAttr] != "nonexistent-skill" {
			t.Errorf("span gen_ai.skill.name = %q, want nonexistent-skill", attrs[skillNameAttr])
		}
		if _, hasDesc := attrs[skillDescriptionAttr]; hasDesc {
			t.Errorf("unconfirmed skill should omit gen_ai.skill.description")
		}
		if attrs[semconv.ErrorTypeKey] != "SKILL_NOT_FOUND" {
			t.Errorf("span error.type = %q, want SKILL_NOT_FOUND", attrs[semconv.ErrorTypeKey])
		}

		got := collectMetrics(t, reader)
		pts := got["gen_ai.execute_tool.duration"]
		if len(pts) != 1 {
			t.Fatalf("got %d execute_tool.duration points, want 1", len(pts))
		}
		if pts[0].Attrs[semconv.ErrorTypeKey] != "SKILL_NOT_FOUND" {
			t.Errorf("duration metric error.type = %q, want SKILL_NOT_FOUND", pts[0].Attrs[semconv.ErrorTypeKey])
		}
	})

	t.Run("load_skill_resource sets skill and resource attributes without renaming span", func(t *testing.T) {
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		exporter := setupTestTracer(t)

		toolCtx, toolSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
			ToolName:  "load_skill_resource",
			AgentName: "specialist",
		})
		toolscope.FromContext(toolCtx).TrackSkillResourceLoad("weather-report", "references/units.md")
		toolSpan.End()

		spans := exporter.GetSpans()
		if len(spans) != 1 || spans[0].Name != "execute_tool load_skill_resource" {
			t.Fatalf("unexpected spans: %v", spans)
		}
		attrs := attributesToMap(spans[0].Attributes)
		if attrs[skillNameAttr] != "weather-report" ||
			attrs[skillResourceNameAttr] != "references/units.md" {
			t.Errorf("unexpected resource span attrs: %v", attrs)
		}
	})

	t.Run("legacy schema records skill attributes without renaming span", func(t *testing.T) {
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_36")
		exporter := setupTestTracer(t)

		toolCtx, toolSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
			ToolName:  "load_skill",
			AgentName: "specialist",
		})
		scope := toolscope.FromContext(toolCtx)
		scope.TrackSkillLoad("weather-report")
		scope.ConfirmSkillLoad("weather-report", "Formats weather reports.")
		toolSpan.End()

		resCtx, resSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
			ToolName:  "load_skill_resource",
			AgentName: "specialist",
		})
		toolscope.FromContext(resCtx).TrackSkillResourceLoad("weather-report", "references/units.md")
		resSpan.End()

		spans := exporter.GetSpans()
		if len(spans) != 2 {
			t.Fatalf("got %d spans, want 2", len(spans))
		}
		if spans[0].Name != "execute_tool load_skill" {
			t.Errorf("legacy load_skill span name = %q, want 'execute_tool load_skill'", spans[0].Name)
		}
		if attributesToMap(spans[0].Attributes)[skillNameAttr] != "weather-report" {
			t.Errorf("legacy load_skill missing gen_ai.skill.name")
		}
		if spans[1].Name != "execute_tool load_skill_resource" {
			t.Errorf("legacy load_skill_resource span name = %q, want 'execute_tool load_skill_resource'", spans[1].Name)
		}
		if attributesToMap(spans[1].Attributes)[skillResourceNameAttr] != "references/units.md" {
			t.Errorf("legacy load_skill_resource missing gen_ai.skill.resource.name")
		}
	})
}

func TestSkillTelemetry_ScopeIsolation(t *testing.T) {
	if got := toolscope.FromContext(t.Context()); got != nil {
		t.Fatalf("toolscope.FromContext(plain) = %v, want nil", got)
	}

	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	exporter := setupTestTracer(t)
	ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
	a := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "sub"}

	wfCtx, wfSpan := StartInvocationSpan(t.Context(), a, "s1")
	toolCtx, toolSpan := StartExecuteToolSpan(wfCtx, StartExecuteToolSpanParams{
		ToolName:  "outer_tool",
		AgentName: "root",
	})

	agentCtx, agentSpan := startAgentSpan(toolCtx, ictx, a)
	if got := toolscope.FromContext(agentCtx); got != nil {
		t.Errorf("nested invoke_agent should clear outer tool scope, got %v", got)
	}
	agentSpan.End()

	wfAgent := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "nested_wf"}
	nestedWfCtx, nestedWfSpan := startAgentSpan(toolCtx, ictx, wfAgent)
	if got := toolscope.FromContext(nestedWfCtx); got != nil {
		t.Errorf("nested invoke_workflow should clear outer tool scope, got %v", got)
	}
	nestedWfSpan.End()

	invCtx, invSpan := StartInvocationSpan(toolCtx, a, "s1")
	if got := toolscope.FromContext(invCtx); got != nil {
		t.Errorf("nested StartInvocationSpan (inside workflow) should clear outer tool scope, got %v", got)
	}
	invSpan.End()

	nodeCtx, nodeSpan := StartNodeSpan(toolCtx, ictx, OperationNode{Node: fakeWorkflowNode("n1")})
	if got := toolscope.FromContext(nodeCtx); got != nil {
		t.Errorf("nested invoke_node should clear outer tool scope, got %v", got)
	}
	nodeSpan.End()

	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_36")
	legacyInvCtx, legacyInvSpan := StartInvocationSpan(toolCtx, a, "s1")
	if got := toolscope.FromContext(legacyInvCtx); got != nil {
		t.Errorf("legacy StartInvocationSpan should clear outer tool scope, got %v", got)
	}
	legacyInvSpan.End()

	toolSpan.End()
	wfSpan.End()

	for _, sp := range exporter.GetSpans() {
		if sp.Name == "execute_tool outer_tool" {
			if _, polluted := attributesToMap(sp.Attributes)[skillNameAttr]; polluted {
				t.Errorf("outer tool span was polluted with gen_ai.skill.name")
			}
		}
	}
}

type fakeWorkflowNode string

func (n fakeWorkflowNode) Name() string { return string(n) }

func TestSkillTelemetry_CanonicalNameUpdates(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	exporter := setupTestTracer(t)

	ctx1, span1 := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{ToolName: "load_skill", AgentName: "a"})
	s1 := toolscope.FromContext(ctx1)
	s1.TrackSkillLoad("initial")
	s1.ConfirmSkillLoad("", "desc1")
	span1.End()

	ctx2, span2 := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{ToolName: "load_skill", AgentName: "a"})
	s2 := toolscope.FromContext(ctx2)
	s2.TrackSkillLoad("alias")
	s2.ConfirmSkillLoad("canonical", "desc2")
	span2.End()

	wantSkills := []string{"initial", "canonical"}
	spans := exporter.GetSpans()
	if len(spans) != len(wantSkills) {
		t.Fatalf("got %d spans, want %d", len(spans), len(wantSkills))
	}
	for i, want := range wantSkills {
		if got := attributesToMap(spans[i].Attributes)[skillNameAttr]; got != want {
			t.Errorf("span[%d] gen_ai.skill.name = %q, want %q", i, got, want)
		}
	}
}

func TestSkillTelemetry_ConcurrentExecuteToolSpans(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	exporter := setupTestTracer(t)

	const n = 20
	var wg sync.WaitGroup
	for range n {
		wg.Go(func() {
			tCtx, tSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
				ToolName:  "load_skill",
				AgentName: "specialist",
			})
			scope := toolscope.FromContext(tCtx)
			scope.TrackSkillLoad("weather-report")
			scope.ConfirmSkillLoad("weather-report", "desc")
			tSpan.End()
		})
	}
	wg.Wait()

	var matched int
	for _, sp := range exporter.GetSpans() {
		if sp.Name == "execute_tool load_skill" && attributesToMap(sp.Attributes)[skillNameAttr] == "weather-report" {
			matched++
		}
	}
	if matched != n {
		t.Errorf("matched %d skill spans, want %d", matched, n)
	}
}
