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

package traced_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"testing"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/exp/traced"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/telemetry/genaiprovider"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// record makes ADK's tracer record into an exporter, with content on spans
// and the default schema, and returns an invocation context of the agent
// named "dice" whose context has an open parent span.
func record(t *testing.T) (*tracetest.InMemoryExporter, agent.InvocationContext, trace.Span) {
	t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "")
	t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY")
	telemetry.ApplyEnv()
	t.Cleanup(telemetry.ApplyEnv)
	exporter := tracetest.NewInMemoryExporter()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
	telemetry.OverrideTracerForTesting(t, tp)
	ctx, parent := tp.Tracer("test").Start(t.Context(), "parent")
	dice, err := agent.New(agent.Config{Name: "dice"})
	if err != nil {
		t.Fatal(err)
	}
	ic := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{InvocationID: "inv-1", Agent: dice})
	return exporter, ic, parent
}

func attr(s tracetest.SpanStub, key attribute.Key) (string, bool) {
	for _, kv := range s.Attributes {
		if kv.Key == key {
			return kv.Value.Emit(), true
		}
	}
	return "", false
}

// scriptLLM yields its responses, nil entries as empty (nil, nil) yields,
// then err when set, and keeps the span its context carried.
type scriptLLM struct {
	responses []*model.LLMResponse
	err       error
	span      trace.SpanContext
}

func (m *scriptLLM) Name() string                     { return "test-model" }
func (m *scriptLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *scriptLLM) GenerateContent(ctx context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	m.span = trace.SpanContextFromContext(ctx)
	return func(yield func(*model.LLMResponse, error) bool) {
		for _, r := range m.responses {
			if !yield(r, nil) {
				return
			}
		}
		if m.err != nil {
			yield(nil, m.err)
		}
	}
}

func text(s string, finish genai.FinishReason) *model.LLMResponse {
	return &model.LLMResponse{Content: genai.NewContentFromText(s, genai.RoleModel), FinishReason: finish}
}

func TestGenerateContent(t *testing.T) {
	for _, tc := range []struct {
		name      string
		stream    bool
		responses []*model.LLMResponse
		// wantReason is the finish reason the span records: a streamed call
		// ends at the response that reports one, an unstreamed call at its
		// first response.
		wantReason string
	}{
		{name: "unstreamed", responses: []*model.LLMResponse{text("hi", genai.FinishReasonStop)}, wantReason: `["stop"]`},
		{name: "streamed", stream: true, responses: []*model.LLMResponse{text("h", ""), nil, text("i", genai.FinishReasonMaxTokens)}, wantReason: `["length"]`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			exporter, ic, parent := record(t)
			m := &scriptLLM{responses: tc.responses}
			var got int
			for resp, err := range traced.GenerateContent(ic, m, &model.LLMRequest{}, tc.stream) {
				if err != nil || resp == nil {
					t.Fatalf("GenerateContent yielded %v, %v", resp, err)
				}
				got++
			}
			parent.End()

			if want := len(tc.responses) - countNil(tc.responses); got != want {
				t.Errorf("GenerateContent yielded %d responses, want %d without the empty ones", got, want)
			}
			spans := exporter.GetSpans()
			if len(spans) != 2 || spans[0].Name != "generate_content test-model" {
				t.Fatalf("spans = %v, want generate_content test-model, then the parent", spans.Snapshots())
			}
			call := spans[0]
			if call.Parent.SpanID() != parent.SpanContext().SpanID() {
				t.Errorf("generate_content's parent = %v, want the context's span", call.Parent.SpanID())
			}
			if m.span.SpanID() != call.SpanContext.SpanID() {
				t.Errorf("the model ran in span %v, want generate_content's", m.span.SpanID())
			}
			if v, _ := attr(call, "gen_ai.response.finish_reasons"); v != tc.wantReason {
				t.Errorf("finish_reasons = %s, want %s", v, tc.wantReason)
			}
			if v, _ := attr(call, "gcp.vertex.agent.invocation_id"); v != "inv-1" {
				t.Errorf("invocation_id = %q, want inv-1", v)
			}
			if v, ok := attr(call, "gcp.vertex.agent.event_id"); ok {
				t.Errorf("event_id = %q, want none for a call without an event id", v)
			}
		})
	}
}

func TestGenerateContentNamesTheModelOfTheRequest(t *testing.T) {
	for _, tc := range []struct {
		name string
		req  *model.LLMRequest
		want string
	}{
		{name: "request names another model", req: &model.LLMRequest{Model: "larger-model"}, want: "larger-model"},
		{name: "request names no model", req: &model.LLMRequest{}, want: "test-model"},
		{name: "nil request", want: "test-model"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			exporter, ic, _ := record(t)
			m := &scriptLLM{responses: []*model.LLMResponse{text("hi", genai.FinishReasonStop)}}
			for _, err := range traced.GenerateContent(ic, m, tc.req, false) {
				if err != nil {
					t.Fatal(err)
				}
			}
			spans := exporter.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("spans = %v, want generate_content alone", spans.Snapshots())
			}
			if want := "generate_content " + tc.want; spans[0].Name != want {
				t.Errorf("span name = %q, want %q", spans[0].Name, want)
			}
			if v, _ := attr(spans[0], "gen_ai.request.model"); v != tc.want {
				t.Errorf("gen_ai.request.model = %q, want %q", v, tc.want)
			}
		})
	}
}

func countNil(rs []*model.LLMResponse) int {
	n := 0
	for _, r := range rs {
		if r == nil {
			n++
		}
	}
	return n
}

func TestGenerateContentSkipsEmptyResponsesInTheLegacySchema(t *testing.T) {
	_, ic, _ := record(t)
	t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "1")
	m := &scriptLLM{responses: []*model.LLMResponse{nil, text("hi", genai.FinishReasonStop)}}
	for _, err := range traced.GenerateContent(ic, m, &model.LLMRequest{}, false) {
		if err != nil {
			t.Fatal(err)
		}
	}
}

func TestGenerateContentPassesOnTheModelsError(t *testing.T) {
	exporter, ic, parent := record(t)
	failed := errors.New("model failed")
	m := &scriptLLM{err: failed}
	var got []error
	for resp, err := range traced.GenerateContent(ic, m, &model.LLMRequest{}, false) {
		if resp != nil {
			t.Errorf("GenerateContent yielded response %v, want none", resp)
		}
		got = append(got, err)
	}
	parent.End()

	if len(got) != 1 || !errors.Is(got[0], failed) {
		t.Errorf("GenerateContent yielded errors %v, want the model's", got)
	}
	if spans := exporter.GetSpans(); len(spans) != 2 || spans[0].Status.Code != codes.Error {
		t.Errorf("spans = %v, want a failed generate_content, then the parent", spans.Snapshots())
	}
}

// reporterLLM reports its provider, as openaimodel does.
type reporterLLM struct {
	*scriptLLM
	provider genaiprovider.Name
}

func (m reporterLLM) GenAIProvider() genaiprovider.Name { return m.provider }

// backendLLM reports its Google backend, as the gemini model does.
type backendLLM struct {
	*scriptLLM
	backend genai.Backend
}

func (m backendLLM) GetGoogleLLMVariant() genai.Backend { return m.backend }

// wrapperLLM serves its calls with inner and names it with Unwrap.
type wrapperLLM struct {
	*scriptLLM
	inner model.LLM
}

func (m wrapperLLM) Unwrap() model.LLM { return m.inner }

func TestGenerateContentNamesTheProviderOfTheWrappedModel(t *testing.T) {
	done := []*model.LLMResponse{text("hi", genai.FinishReasonStop)}
	openai := reporterLLM{scriptLLM: &scriptLLM{responses: done}, provider: "openai"}
	vertex := backendLLM{scriptLLM: &scriptLLM{responses: done}, backend: genai.BackendVertexAI}
	for _, tc := range []struct {
		name string
		m    model.LLM
		want string
	}{
		{"wrapped reporter", wrapperLLM{scriptLLM: &scriptLLM{responses: done}, inner: openai}, "openai"},
		{"twice wrapped backend", wrapperLLM{scriptLLM: &scriptLLM{responses: done}, inner: wrapperLLM{scriptLLM: &scriptLLM{}, inner: vertex}}, "gcp.vertex_ai"},
		{"wrapper of nothing", wrapperLLM{scriptLLM: &scriptLLM{responses: done}}, genaiprovider.Resolve(&scriptLLM{}, genai.BackendUnspecified)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			exporter, ic, parent := record(t)
			for _, err := range traced.GenerateContent(ic, tc.m, &model.LLMRequest{}, false) {
				if err != nil {
					t.Fatal(err)
				}
			}
			parent.End()

			spans := exporter.GetSpans()
			if len(spans) != 2 {
				t.Fatalf("spans = %v, want generate_content, then the parent", spans.Snapshots())
			}
			if v, _ := attr(spans[0], "gen_ai.provider.name"); v != tc.want {
				t.Errorf("gen_ai.provider.name = %q, want %q", v, tc.want)
			}
		})
	}
}

func TestRunTool(t *testing.T) {
	die, err := functiontool.New(functiontool.Config{Name: "roll_die", Description: "Rolls a die."}, func(agent.Context, struct{}) (map[string]any, error) {
		return nil, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	panicked := toolinternal.NewPanicError("roll_die", "secret value", []byte("stack"))
	for _, tc := range []struct {
		name            string
		tool            tool.Tool
		result          map[string]any
		err             error
		wantStatus      codes.Code
		wantDescription string
		wantMessage     string
		wantErrorType   string
	}{
		{name: "result", tool: die, result: map[string]any{"roll": 4}, wantStatus: codes.Unset, wantDescription: "Rolls a die."},
		{name: "error", tool: die, err: errors.New("no dice"), wantStatus: codes.Error, wantDescription: "Rolls a die.", wantMessage: "no dice"},
		{name: "error string in the result", tool: die, result: map[string]any{"error": "bad sides"}, wantStatus: codes.Error, wantDescription: "Rolls a die.", wantMessage: "bad sides"},
		{name: "error value in the result", tool: die, result: map[string]any{"error": errors.New("bad sides")}, wantStatus: codes.Error, wantDescription: "Rolls a die.", wantMessage: "bad sides"},
		{name: "confirmation asked", tool: die, err: tool.ErrConfirmationRequired, wantStatus: codes.Unset, wantDescription: "Rolls a die."},
		{name: "confirmation rejected", tool: die, err: fmt.Errorf("error tool %q %w", "roll_die", tool.ErrConfirmationRejected), wantStatus: codes.Error, wantDescription: "Rolls a die.", wantMessage: `error tool "roll_die" call is rejected`, wantErrorType: "TOOL_CONFIRMATION_REJECTED"},
		{name: "canceled", tool: die, err: fmt.Errorf("roll: %w", context.Canceled), wantStatus: codes.Unset, wantDescription: "Rolls a die."},
		{name: "recovered panic", tool: die, err: panicked, wantStatus: codes.Error, wantDescription: "Rolls a die.", wantMessage: panicked.Redacted().Error()},
		{name: "no such tool", result: map[string]any{"error": "no tool"}, wantStatus: codes.Error, wantDescription: "Tool not found", wantMessage: "no tool"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			exporter, ic, parent := record(t)
			var ranIn trace.SpanContext
			call := &genai.FunctionCall{ID: "call-1", Name: "roll_die", Args: map[string]any{"sides": 6}}
			result, err := traced.RunTool(ic, tc.tool, call, func(ctx agent.InvocationContext) (map[string]any, error) {
				ranIn = trace.SpanContextFromContext(ctx)
				return tc.result, tc.err
			})
			if !errors.Is(err, tc.err) || len(result) != len(tc.result) {
				t.Errorf("RunTool = %v, %v, want run's %v, %v", result, err, tc.result, tc.err)
			}
			parent.End()

			spans := exporter.GetSpans()
			if len(spans) != 2 || spans[0].Name != "execute_tool roll_die" {
				t.Fatalf("spans = %v, want execute_tool roll_die, then the parent", spans.Snapshots())
			}
			s := spans[0]
			if s.Parent.SpanID() != parent.SpanContext().SpanID() {
				t.Errorf("execute_tool's parent = %v, want the context's span", s.Parent.SpanID())
			}
			if ranIn.SpanID() != s.SpanContext.SpanID() {
				t.Errorf("run ran in span %v, want execute_tool's", ranIn.SpanID())
			}
			want := map[attribute.Key]string{
				"gen_ai.tool.call.id":        "call-1",
				"gen_ai.tool.description":    tc.wantDescription,
				"gen_ai.agent.name":          "dice",
				"gen_ai.tool.call.arguments": `{"sides":6}`,
			}
			if tc.tool != nil {
				want["gen_ai.tool.type"] = "function"
			}
			if tc.wantErrorType != "" {
				want["error.type"] = tc.wantErrorType
			}
			if tc.wantStatus == codes.Unset && tc.result != nil {
				want["gen_ai.tool.call.result"] = `{"roll":4}`
			}
			for key, want := range want {
				if v, _ := attr(s, key); v != want {
					t.Errorf("%s = %q, want %q", key, v, want)
				}
			}
			if v, ok := attr(s, "gcp.vertex.agent.event_id"); ok {
				t.Errorf("event_id = %q, want none for a call without an event id", v)
			}
			if s.Status.Code != tc.wantStatus || s.Status.Description != tc.wantMessage {
				t.Errorf("status = %v %q, want %v %q", s.Status.Code, s.Status.Description, tc.wantStatus, tc.wantMessage)
			}
		})
	}
}

func TestRunToolEndsTheSpanOfACallThatPanics(t *testing.T) {
	exporter, ic, parent := record(t)
	func() {
		defer func() {
			if p := recover(); p != "boom" {
				t.Errorf("recovered %v, want run's panic to continue", p)
			}
		}()
		_, _ = traced.RunTool(ic, nil, &genai.FunctionCall{ID: "call-1", Name: "roll_die"}, func(agent.InvocationContext) (map[string]any, error) {
			panic("boom")
		})
	}()
	parent.End()

	spans := exporter.GetSpans()
	if len(spans) != 2 || spans[0].Name != "execute_tool roll_die" {
		t.Fatalf("spans = %v, want the ended execute_tool roll_die, then the parent", spans.Snapshots())
	}
	s := spans[0]
	if s.Status.Code != codes.Error || s.Status.Description != "tool call panicked" {
		t.Errorf("status = %v %q, want Error \"tool call panicked\"", s.Status.Code, s.Status.Description)
	}
	if v, _ := attr(s, "gen_ai.tool.call.id"); v != "call-1" {
		t.Errorf("gen_ai.tool.call.id = %q, want call-1", v)
	}
}
