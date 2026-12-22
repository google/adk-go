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

// Package traced records the model and tool calls of an agent that
// makes them itself, rather than through llmagent, with the spans, log records
// and metrics llmagent records for its own calls.
//
// Unlike llmagent's, these spans and log records carry no
// gcp.vertex.agent.event_id, since the event a call's response goes into does
// not exist yet when the call is made.
//
// EXPERIMENTAL: this package is not yet stable API. Anything here may change or
// be removed in a later version without notice.
package traced

import (
	"context"
	"errors"
	"iter"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/telemetry/errortype"
	"google.golang.org/adk/v2/internal/telemetry/genaiprovider"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

// GenerateContent calls m with req and returns its responses, without the
// empty responses some models yield. The call is recorded as llmagent records
// one: a generate_content span, a child of the span in ctx, with its log
// records and inference metrics. m gets ctx with that span.
//
// A model that wraps another, such as one that adds retries, can have an
// Unwrap() model.LLM method returning the model it wraps. The span then names
// the provider and backend of the innermost model, which a wrapper outside ADK
// cannot report itself.
func GenerateContent(ctx agent.InvocationContext, m model.LLM, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	served := innermost(m)
	backend := googlellm.GetGoogleLLMVariant(served)
	params := telemetry.GenerateContentParams{
		ModelName:    m.Name(),
		InvocationID: ctx.InvocationID(),
		Request:      req,
		Backend:      backend,
		Provider:     genaiprovider.Resolve(served, backend),
		Stream:       stream,
	}
	response := func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "" }
	return telemetry.InstrumentGenerateContent(ctx, params, response, func(spanCtx context.Context) iter.Seq2[*model.LLMResponse, error] {
		return func(yield func(*model.LLMResponse, error) bool) {
			for resp, err := range m.GenerateContent(ctx.WithContext(spanCtx), req, stream) {
				if resp == nil && err == nil {
					continue
				}
				if !yield(resp, err) {
					return
				}
			}
		}
	})
}

// innermost follows m's Unwrap methods to the model that serves its calls.
func innermost(m model.LLM) model.LLM {
	for {
		w, ok := m.(interface{ Unwrap() model.LLM })
		if !ok {
			return m
		}
		inner := w.Unwrap()
		if inner == nil {
			return m
		}
		m = inner
	}
}

// RunTool runs call, a call of t, with run and returns run's result. t is nil
// when no tool has the call's name. call must not be nil. The call is recorded
// as llmagent records one: an execute_tool span, a child of the span in ctx,
// attributed to ctx's agent, with the tool call metrics. run gets ctx with
// that span.
//
// The span records the call as failed when run returns an error, or a result
// whose "error" key holds an error or a string. It does not when that error is
// [tool.ErrConfirmationRequired] or a cancellation. When run panics, the span
// records that the call panicked, without the panic's value, and the panic
// continues.
func RunTool(ctx agent.InvocationContext, t tool.Tool, call *genai.FunctionCall, run func(agent.InvocationContext) (map[string]any, error)) (map[string]any, error) {
	params := telemetry.StartExecuteToolSpanParams{
		ToolName: call.Name,
		Args:     call.Args,
		Tool:     t,
	}
	if a := ctx.Agent(); a != nil {
		params.AgentName = a.Name()
	}
	spanCtx, span := telemetry.StartExecuteToolSpan(ctx, params)
	completed := false
	defer func() {
		if !completed {
			telemetry.TraceToolResult(span, toolResult(t, call, nil, errToolCallPanicked))
		}
		span.End()
	}()
	result, err := run(ctx.WithContext(spanCtx))
	completed = true
	telemetry.TraceToolResult(span, toolResult(t, call, result, err))
	return result, err
}

var errToolCallPanicked = errors.New("tool call panicked")

// toolResult is what an execute_tool span records for a call that returned
// result and err, as llmagent decides it.
func toolResult(t tool.Tool, call *genai.FunctionCall, result map[string]any, err error) telemetry.TraceToolResultParams {
	if err == nil {
		switch e := result["error"].(type) {
		case error:
			err = e
		case string:
			err = errors.New(e)
		}
	}
	if errors.Is(err, tool.ErrConfirmationRequired) {
		err = nil
	} else if errors.Is(err, tool.ErrConfirmationRejected) {
		err = errortype.With(err, "tool_confirmation_rejected")
	}
	// A recovered panic's own text holds the panic value and the stack.
	if p, ok := errors.AsType[*toolinternal.PanicError](err); ok {
		err = p.Redacted()
	}
	content := genai.NewContentFromFunctionResponse(call.Name, result, genai.RoleUser)
	content.Parts[0].FunctionResponse.ID = call.ID
	params := telemetry.TraceToolResultParams{
		Description:   "Tool not found",
		ResponseEvent: &session.Event{LLMResponse: model.LLMResponse{Content: content}},
		Error:         err,
	}
	if t != nil {
		params.Description = t.Description()
	}
	return params
}
