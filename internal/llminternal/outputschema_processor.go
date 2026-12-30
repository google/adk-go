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
		setResponseTool := newSetModelResponseTool(schema)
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

// retrieveStructuredModelResponse checks if function response contains set_model_response tool and extract JSON.
// tools are the tools of the request; they tell whether the answer is wrapped.
func retrieveStructuredModelResponse(ev *session.Event, tools map[string]tool.Tool) (string, error) {
	if ev == nil || ev.LLMResponse.Content == nil {
		return "", nil
	}

	for _, part := range ev.LLMResponse.Content.Parts {
		if part.FunctionResponse != nil && part.FunctionResponse.Name == "set_model_response" {
			var answer any = part.FunctionResponse.Response
			if t, ok := tools["set_model_response"].(*setModelResponseTool); ok && t.wrapped {
				// An error response has no wrapper key and is passed on as is.
				if v, ok := part.FunctionResponse.Response[responseWrapperKey]; ok {
					answer = v
				}
			}
			bytes, err := json.Marshal(answer)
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
	// schema is the schema of the tool's arguments, always an object.
	schema *genai.Schema
	// wrapped reports that the answer is the responseWrapperKey argument.
	wrapped bool
}

// responseWrapperKey is the argument that holds an answer that is not an
// object, as in the finish_task tool.
const responseWrapperKey = "result"

// newSetModelResponseTool returns the tool for an agent's output schema.
// Function arguments must be an object, so any other schema is wrapped in one.
func newSetModelResponseTool(schema *genai.Schema) *setModelResponseTool {
	if utils.IsObjectSchema(schema) {
		return &setModelResponseTool{schema: schema}
	}
	return &setModelResponseTool{
		wrapped: true,
		schema: &genai.Schema{
			Type:       genai.TypeObject,
			Properties: map[string]*genai.Schema{responseWrapperKey: schema},
			Required:   []string{responseWrapperKey},
		},
	}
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
	return m, nil
}
