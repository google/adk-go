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
	"fmt"
	"iter"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolutils"
)

const (
	instructionForProcessor = "IMPORTANT: You have access to other tools, but you must provide " +
		"your final response using the set_model_response tool with the " +
		"required structured format. After using any other tools needed " +
		"to complete the task, always call set_model_response with your " +
		"final answer in the specified schema format."
)

// outputSchemaRequestProcessor adds the set_model_response tool to handle
// structured output in non-live runs. Live runs skip it because the Live API
// accepts no response schema and has no single final turn to structure,
// matching adk-python BaseLlmFlow._preprocess_async with live=True
// (flows/llm_flows/base_llm_flow.py:441-446).
func outputSchemaRequestProcessor(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		if isLivePreprocess(ctx, f) {
			return
		}
		llmAgent := asLLMAgent(ctx.Agent())
		if llmAgent == nil {
			return
		}

		state := llmAgent.internal()
		schema := outputSchemaFor(ctx, state)
		if schema == nil || !needOutputSchemaProcessor(state) {
			return
		}

		// Add the set_model_response tool to handle structured output
		setResponseTool := &setModelResponseTool{schema: schema}
		if err := toolutils.PackTool(req, setResponseTool); err != nil {
			yield(nil, fmt.Errorf("failed to pack set_model_response tool: %w", err))
			return
		}

		// Add instruction about using the set_model_response tool
		utils.AppendInstructions(req, instructionForProcessor)
	}
}

// createFinalModelResponseEvent creates a final model response event from set_model_response JSON.
func createFinalModelResponseEvent(invocationContext agent.InvocationContext, response string) *session.Event {
	// Create a proper model response event
	finalEvent := session.NewEvent(invocationContext, invocationContext.InvocationID())
	finalEvent.Author = invocationContext.Agent().Name()
	finalEvent.Branch = invocationContext.Branch()
	finalEvent.Content = &genai.Content{
		Role:  "model",
		Parts: []*genai.Part{{Text: response}},
	}
	return finalEvent
}

// retrieveStructuredModelResponse returns the JSON of the answer that ADK's own
// set_model_response tool in tools, the tools the calls were made with, gave in
// ev, or "" without one. Any other response of that name goes back to the model
// like that of any other tool: the error of a rejected call, or of a call the
// model made without being offered the tool.
func retrieveStructuredModelResponse(ev *session.Event, tools map[string]tool.Tool) (string, error) {
	t, ok := tools["set_model_response"].(*setModelResponseTool)
	if !ok || ev == nil || ev.LLMResponse.Content == nil {
		return "", nil
	}

	for _, part := range ev.LLMResponse.Content.Parts {
		if part.FunctionResponse != nil && part.FunctionResponse.Name == "set_model_response" && t.answered(part.FunctionResponse.ID) {
			// The stored ID alone does not prove this part is the validated
			// answer: a callback may have altered the response after Run,
			// or another call may reuse the call ID, so an error part can
			// precede the real answer under the same ID. Only return the
			// exact response settle recorded for that ID.
			if stored, ok := t.answers.Load(part.FunctionResponse.ID); ok {
				if want, ok := stored.(string); ok {
					got, err := json.Marshal(part.FunctionResponse.Response)
					if err != nil || string(got) != want {
						continue
					}
				}
			}
			bytes, err := json.Marshal(part.FunctionResponse.Response)
			if err != nil {
				return "", fmt.Errorf("failed to marshal set_model_response: %w", err)
			}
			return string(bytes), nil
		}
	}

	return "", nil
}

// NeedsOutputSchemaProcessor reports whether state requires the
// set_model_response tool workaround to combine OutputSchema with tools.
func NeedsOutputSchemaProcessor(state *State) bool {
	return state != nil && state.OutputSchema != nil && needOutputSchemaProcessor(state)
}

func needOutputSchemaProcessor(state *State) bool {
	if state == nil || state.Model == nil {
		return false
	}
	// Task-mode agents already have a structured-output mechanism:
	// the auto-injected finish_task tool whose declaration mirrors
	// the agent's OutputSchema.
	if state.Mode == ModeTask {
		return false
	}
	hasTools := len(state.Tools) > 0 || len(state.Toolsets) > 0
	return hasTools && !state.Model.Capabilities().AcceptsOutputSchemaAndTools
}

// setModelResponseTool implements tool.Tool and toolinternal.FunctionTool.
type setModelResponseTool struct {
	schema *genai.Schema
	// answers holds, per call ID, the canonical JSON of the response that
	// gave the final answer. The function response alone does not tell an
	// error from an answer, because the schema may have an "error" property
	// of its own, and a reused call ID can put an error part before the
	// answer under the same ID.
	answers sync.Map
}

// settle records the outcome of a call after its callbacks have run. A failed
// call gives no answer. An on-tool-error or before-tool callback can still
// give one, with a response that fits the schema. adk-python takes only the
// tool's own answer; here a callback could always give it, so that is kept.
func (t *setModelResponseTool) settle(callID string, response map[string]any, err error) {
	switch {
	case err != nil:
		t.answers.Delete(callID)
	case t.answerLike(response):
		if encoded, merr := json.Marshal(response); merr == nil {
			t.answers.Store(callID, string(encoded))
		} else {
			t.answers.Delete(callID)
		}
	default:
		// Schema-invalid final response with no error (e.g. altered by an
		// after-tool callback): Run may have pre-stored this ID, so clear
		// it instead of leaving a stale answered entry.
		t.answers.Delete(callID)
	}
}

// answerLike reports whether response is a final answer: schema-valid, or
// schema-valid once keys the schema lacks are dropped. The latter keeps the
// established behaviour that an after-tool callback may add a key (e.g. a
// source) to the answer, while a response missing a required key or with a
// wrong-typed known key is not an answer.
func (t *setModelResponseTool) answerLike(response map[string]any) bool {
	if utils.ValidateMapOnSchema(response, t.schema, false) == nil {
		return true
	}
	if t.schema == nil {
		return false
	}
	filtered := make(map[string]any, len(response))
	for key, value := range response {
		if _, ok := t.schema.Properties[key]; ok {
			filtered[key] = value
		}
	}
	return len(filtered) > 0 && utils.ValidateMapOnSchema(filtered, t.schema, false) == nil
}

// answered reports whether the call gave the final answer.
func (t *setModelResponseTool) answered(callID string) bool {
	_, ok := t.answers.Load(callID)
	return ok
}

func (t *setModelResponseTool) Name() string {
	return "set_model_response"
}

func (t *setModelResponseTool) Description() string {
	return "Set your final response using the required output schema. Use this tool to provide your final structured answer instead of outputting text directly."
}

func (t *setModelResponseTool) IsLongRunning() bool {
	return false
}

func (t *setModelResponseTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{
		Name:                 t.Name(),
		Description:          t.Description(),
		ParametersJsonSchema: t.schema,
	}
}

func (t *setModelResponseTool) Run(ctx agent.Context, args any) (map[string]any, error) {
	m, ok := args.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("unexpected args type for set_model_response: %T", args)
	}
	if err := utils.ValidateMapOnSchema(m, t.schema, false); err != nil {
		return nil, fmt.Errorf("invalid output schema: %w", err)
	}
	if encoded, err := json.Marshal(m); err == nil {
		t.answers.Store(ctx.FunctionCallID(), string(encoded))
	}
	return m, nil
}
