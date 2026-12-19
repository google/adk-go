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
	"errors"
	"fmt"
	"iter"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolutils"
)

const (
	instructionForProcessor = "IMPORTANT: You have access to other tools, but you must provide " +
		"your final response using the set_model_response tool with the " +
		"required structured format. After using any other tools needed " +
		"to complete the task, always call set_model_response with your " +
		"final answer in the specified schema format."
	instructionForOnlyResponseTool = "IMPORTANT: You must provide your final response by " +
		"calling the set_model_response tool with the required structured format."
)

var errSetModelResponseFailed = errors.New("set_model_response failed to produce structured output")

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
		mustUseTool := state.Model.Capabilities().NoNativeOutputSchema
		if mustUseTool && !strings.EqualFold(string(schema.Type), string(genai.TypeObject)) {
			yield(nil, fmt.Errorf("set_model_response requires an object output schema for model %q; got type %q", state.Model.Name(), schema.Type))
			return
		}

		// toolProcessor has already resolved the configured tools into f.Tools;
		// preprocess packs them into the request after the request processors run.
		hasOtherTools := len(f.Tools) > 0 || len(req.Tools) > 0 ||
			(req.Config != nil && len(req.Config.Tools) > 0)

		// Add the set_model_response tool to handle structured output
		setResponseTool := &setModelResponseTool{schema: schema, requireValidOutput: mustUseTool}
		if err := toolutils.PackTool(req, setResponseTool); err != nil {
			yield(nil, fmt.Errorf("failed to pack set_model_response tool: %w", err))
			return
		}

		// Keep the existing combo-fallback prompt for models that can use
		// a native schema on its own. The opt-in prompt for no resolved
		// tools only requires the final call; later processors may add tools.
		if !mustUseTool || hasOtherTools {
			utils.AppendInstructions(req, instructionForProcessor)
		} else {
			utils.AppendInstructions(req, instructionForOnlyResponseTool)
		}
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
func retrieveStructuredModelResponse(ev *session.Event) (string, error) {
	if ev == nil || ev.LLMResponse.Content == nil {
		return "", nil
	}

	for _, part := range ev.LLMResponse.Content.Parts {
		if part.FunctionResponse != nil && part.FunctionResponse.Name == "set_model_response" {
			bytes, err := json.Marshal(part.FunctionResponse.Response)
			if err != nil {
				return "", fmt.Errorf("failed to marshal set_model_response: %w", err)
			}
			return string(bytes), nil
		}
	}

	return "", nil
}

// NeedsOutputSchemaProcessor reports whether state requires set_model_response
// instead of a native OutputSchema.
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
	caps := state.Model.Capabilities()
	// Unlike Python's combo-only capability, this opt-in also covers endpoints
	// without native structured output when no other tools are configured.
	if caps.NoNativeOutputSchema {
		return true
	}
	hasTools := len(state.Tools) > 0 || len(state.Toolsets) > 0
	return hasTools && !caps.AcceptsOutputSchemaAndTools
}

// setModelResponseTool implements tool.Tool and toolinternal.FunctionTool.
type setModelResponseTool struct {
	schema             *genai.Schema
	requireValidOutput bool // Only for models that cannot accept a native output schema.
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
