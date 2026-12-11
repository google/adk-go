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

package workflowinternal

import (
	"fmt"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolutils"
	"google.golang.org/adk/v2/workflow"
)

type SingleTurnTool struct {
	agent           agent.Agent
	funcDeclaration *genai.FunctionDeclaration
}

func NewSingleTurnTool(a agent.Agent) (tool.Tool, error) {
	s := &SingleTurnTool{
		agent:           a,
		funcDeclaration: MakeFunctionDeclaration(a),
	}

	return s, nil
}

func (t *SingleTurnTool) Name() string {
	return t.agent.Name()
}

func (t *SingleTurnTool) Description() string {
	return t.agent.Description()
}

func (t *SingleTurnTool) IsLongRunning() bool {
	return false
}

func (t *SingleTurnTool) Run(toolCtx agent.Context, args any) (map[string]any, error) {
	margs, ok := args.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("single turn tool expects map[string]any arguments, got %T", args)
	}

	var nodeInput any

	if t.funcDeclaration.Parameters != nil {
		if err := utils.ValidateMapOnSchema(margs, t.funcDeclaration.Parameters, true); err != nil {
			return nil, fmt.Errorf("argument validation failed for agent %s: %w", t.agent.Name(), err)
		}
		nodeInput = margs
	} else {
		nodeInput = margs["request"]
	}

	node, err := workflow.NewAgentNode(t.agent, workflow.NodeConfig{})
	if err != nil {
		return nil, fmt.Errorf("failed to create agent node: %w", err)
	}

	// Put the sub-agent's events on "<agent>@<function_call_id>", so the calling
	// agent's contents builder can tell them apart from a workflow node's branch.
	// Only the branch carries the id: the run id stays on the scheduler's counter,
	// so a call id the model reuses still runs the sub-agent, as in adk-python.
	opts := []workflow.RunNodeOption{workflow.WithUseSubBranch()}
	if id := toolCtx.FunctionCallID(); id != "" {
		branch := t.agent.Name() + "@" + id
		if base := toolCtx.Branch(); base != "" {
			branch = base + "." + branch
		}
		opts = []workflow.RunNodeOption{workflow.WithOverrideBranch(branch)}
	}
	result, err := workflow.RunNode[any](toolCtx, node, nodeInput, opts...)
	if err != nil {
		return nil, fmt.Errorf("failed to run agent node: %w", err)
	}

	return map[string]any{"result": result}, nil
}

// Declaration returns the function declaration for the wrapped agent.
// It generates a function declaration based on the agent's input schema.
// If the agent does not have an input schema, a default schema with a
// "request" string parameter is used.
func (t *SingleTurnTool) Declaration() *genai.FunctionDeclaration {
	return t.funcDeclaration
}

func (t *SingleTurnTool) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	return toolutils.PackTool(req, t)
}

// InputSchema returns the input schema of an LLM agent, else of the first
// sub-agent of any other agent, or nil when cur is nil or there is none.
func InputSchema(cur agent.Agent) *genai.Schema {
	if cur == nil {
		return nil
	}
	llmAgent, ok := cur.(llminternal.Agent)
	if ok && llmAgent != nil {
		return llminternal.Reveal(llmAgent).InputSchema
	}

	if len(cur.SubAgents()) > 0 {
		return InputSchema(cur.SubAgents()[0])
	}

	return nil
}

// OutputLLMAgent returns cur when it is an LLM agent, else recursively the
// last sub-agent's LLM agent for any other agent, or nil when cur is nil or
// there is none.
func OutputLLMAgent(cur agent.Agent) llminternal.Agent {
	if cur == nil {
		return nil
	}
	llmAgent, ok := cur.(llminternal.Agent)
	if ok && llmAgent != nil {
		return llmAgent
	}

	if len(cur.SubAgents()) > 0 {
		return OutputLLMAgent(cur.SubAgents()[len(cur.SubAgents())-1])
	}

	return nil
}

// OutputSchema returns the output schema of an LLM agent, else recursively of
// the last sub-agent of any other agent, or nil when cur is nil or there is
// none.
func OutputSchema(cur agent.Agent) *genai.Schema {
	if llmAgent := OutputLLMAgent(cur); llmAgent != nil {
		return llminternal.Reveal(llmAgent).OutputSchema
	}
	return nil
}

// MakeFunctionDeclaration creates a function declaration for a given agent.
func MakeFunctionDeclaration(curAgent agent.Agent) *genai.FunctionDeclaration {
	decl := &genai.FunctionDeclaration{
		Name:        curAgent.Name(),
		Description: curAgent.Description(),
	}

	agentInputSchema := InputSchema(curAgent)

	if agentInputSchema != nil {
		decl.Parameters = agentInputSchema
	} else {
		decl.Parameters = &genai.Schema{
			Type: "OBJECT",
			Properties: map[string]*genai.Schema{
				"request": {Type: "STRING"},
			},
			Required: []string{"request"},
		}
	}
	return decl
}
