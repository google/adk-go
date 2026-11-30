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

// Package agenttool provides a tool that allows an agent to call another agent.
// This enables composition of agents, which can be useful for scenarios where
// different types of `genai` tools cannot be used together.
package agenttool

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	"google.golang.org/adk/v2/internal/llminternal"
	memoryinternal "google.golang.org/adk/v2/internal/memory"
	"google.golang.org/adk/v2/internal/plugininternal"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/internal/workflowinternal"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolutils"
)

var _ toolinternal.SkipSummarizationResultDisplayer = (*agentTool)(nil)

// agentTool implements a tool that allows an agent to call another agent.
type agentTool struct {
	agent             agent.Agent
	skipSummarization bool
}

// Config holds the configuration for an agent tool.
type Config struct {
	// SkipSummarization, if true, will cause the agent to skip summarization
	// after the sub-agent finishes execution.
	SkipSummarization bool
}

// New creates a new agent tool.
// If cfg is nil, skipSummarization defaults to false.
func New(agent agent.Agent, cfg *Config) tool.Tool {
	if cfg == nil {
		return &agentTool{
			agent:             agent,
			skipSummarization: false,
		}
	}
	return &agentTool{
		agent:             agent,
		skipSummarization: cfg.SkipSummarization,
	}
}

// Name implements tool.Tool.
func (t *agentTool) Name() string {
	return t.agent.Name()
}

// Description implements tool.Tool.
func (t *agentTool) Description() string {
	return t.agent.Description()
}

// IsLongRunning implements tool.Tool.
func (t *agentTool) IsLongRunning() bool {
	return false
}

// DisplayResultOnSkipSummarization implements
// toolinternal.SkipSummarizationResultDisplayer. When SkipSummarization is
// set, the sub-agent's result is the final answer, not an internal
// acknowledgement, so it should still be shown to the user.
func (t *agentTool) DisplayResultOnSkipSummarization() bool {
	return true
}

// Declaration returns the function declaration for the wrapped agent.
// It generates a function declaration based on the agent's input schema.
// If the agent does not have an input schema, a default schema with a
// "request" string parameter is used.
func (t *agentTool) Declaration() *genai.FunctionDeclaration {
	return workflowinternal.MakeFunctionDeclaration(t.agent)
}

// Run executes the wrapped agent with the provided arguments.
// It creates a new session for the sub-agent, runs the agent, and returns
// the final result. Artifacts are accessed through the parent tool context.
// Only the nested run's non-partial events produce a result: the result comes
// from the last of them that has content, while partial streaming chunks are
// ignored unless the run ends without a closing non-partial event.
func (t *agentTool) Run(toolCtx agent.Context, args any) (map[string]any, error) {
	margs, ok := args.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("agentTool expects map[string]any arguments, got %T", args)
	}

	// The same lookup as Declaration, so that a workflow agent takes the
	// arguments of its first sub-agent's input schema.
	agentInputSchema := workflowinternal.InputSchema(t.agent)

	var content *genai.Content
	var err error
	if agentInputSchema != nil {
		if err = utils.ValidateMapOnSchema(margs, agentInputSchema, true); err != nil {
			return nil, fmt.Errorf("argument validation failed for agent %s: %w", t.agent.Name(), err)
		}
		jsonData, err := json.Marshal(margs)
		if err != nil {
			return nil, fmt.Errorf("error serializing tool arguments for agent %s: %w", t.agent.Name(), err)
		}
		content = genai.NewContentFromText(string(jsonData), genai.RoleUser)
	} else {
		input, ok := margs["request"]
		if !ok {
			return nil, fmt.Errorf("missing required argument 'request' for agent %s", t.agent.Name())
		}
		inputText, ok := input.(string)
		if !ok {
			// Try to convert to string if not already one
			inputText = fmt.Sprint(input)
		}
		content = genai.NewContentFromText(inputText, genai.RoleUser)
	}

	// Set only once the input is valid, so an argument error goes back to the
	// parent model instead of ending its turn.
	if t.skipSummarization {
		if actions := toolCtx.Actions(); actions != nil {
			actions.SkipSummarization = true
		}
	}

	sessionService := session.InMemoryService()

	// The sub-agent reads and writes the caller's memory, and gets a scratch
	// store only when the caller has none, as in adk-python
	// (src/google/adk/tools/agent_tool.py, AgentTool.run_async, 4e0ac64).
	memoryService := memory.InMemoryService()
	if parentMemory := toolCtx.Memory(); parentMemory != nil {
		memoryService = memoryinternal.NewForwardingService(parentMemory)
	}

	// Run under the caller's app, as adk-python does, so that a session the
	// sub-agent adds to the shared memory is stored where the caller can find it.
	childApp := toolCtx.AppName()
	if childApp == "" {
		childApp = t.agent.Name()
	}

	r, err := runner.New(runner.Config{
		AppName:         childApp,
		Agent:           t.agent,
		SessionService:  sessionService,
		ArtifactService: artifactinternal.NewForwardingService(toolCtx.Artifacts()),
		MemoryService:   memoryService,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create runner for agent %s: %w", t.agent.Name(), err)
	}

	stateMap := make(map[string]any)

	for k, v := range toolCtx.State().All() {
		// Filter out adk internal states.
		if !strings.HasPrefix(k, "_adk") {
			stateMap[k] = v
		}
	}

	subSession, err := sessionService.Create(toolCtx, &session.CreateRequest{
		AppName: childApp,
		UserID:  toolCtx.UserID(),
		State:   stateMap,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create session for sub-agent %s: %w", t.agent.Name(), err)
	}

	// Forward the caller's model-call budget, HTTP options and labels, as
	// adk-python forwards its run config, so that MaxLLMCalls: -1 is not
	// capped at the default inside the nested run, a small limit bounds the
	// nested run too, and the nested agent's model requests carry the run's
	// HTTP options and labels. The budget is the already resolved one: tool
	// contexts have no public run config, so all three are read from the
	// internal one. When there is none, because the calling agent was run
	// directly rather than through a runner, zero gives the nested run the
	// default budget and no HTTP options or labels.
	var maxLLMCalls int
	var httpOptions *genai.HTTPOptions
	var labels *map[string]string
	if rc := runconfig.FromContext(toolCtx); rc != nil {
		maxLLMCalls = rc.MaxLLMCalls
		httpOptions = rc.HTTPOptions
		labels = rc.Labels
	}

	// TODO(dpasiukevich): verify agent loop termination.
	// Only this sub-runner keeps the calling run's plugins, so they also see
	// the sub-agent's agents, models and tools.
	eventCh := r.Run(plugininternal.WithInheritedPlugins(toolCtx), subSession.Session.UserID(), subSession.Session.ID(), content, agent.RunConfig{
		StreamingMode: agent.StreamingModeSSE,
		MaxLLMCalls:   maxLLMCalls,
		HTTPOptions:   httpOptions,
		Labels:        labels,
	})

	var (
		lastEvent              *session.Event
		lastPartialError       *session.Event
		unclosedPartialContent bool
	)
	// Long-running calls that are never answered before the run ends (e.g. a
	// tool confirmation) leave the sub-agent paused. Its session is discarded,
	// so the pause can never be resumed.
	pendingIDs := map[string]bool{}
	for event, err := range eventCh {
		if err != nil {
			return nil, fmt.Errorf("error during execution of sub-agent %s: %w", t.agent.Name(), err)
		}
		// The nested run streams, so it yields partial chunks before each
		// aggregated event. A chunk is never committed to the nested session:
		// its content, error fields and call IDs are fragments that the
		// aggregated event replaces. Record partial errors and content only as
		// a fallback if the stream ends without a closing non-partial event.
		if event.Partial {
			if event.ErrorCode != "" || event.ErrorMessage != "" {
				lastPartialError = event
			}
			if event.LLMResponse.Content != nil {
				unclosedPartialContent = true
			}
			continue
		}
		lastPartialError = nil
		unclosedPartialContent = false
		if event.ErrorCode != "" || event.ErrorMessage != "" {
			return nil, fmt.Errorf("error from sub-agent %q (code: %q, message: %q)", t.agent.Name(), event.ErrorCode, event.ErrorMessage)
		}
		for _, id := range event.LongRunningToolIDs {
			pendingIDs[id] = true
		}
		for _, fr := range utils.FunctionResponses(event.LLMResponse.Content) {
			delete(pendingIDs, fr.ID)
		}
		if event.LLMResponse.Content != nil {
			lastEvent = event
		}
	}

	if lastPartialError != nil {
		return nil, fmt.Errorf("error from sub-agent %q (code: %q, message: %q)", t.agent.Name(), lastPartialError.ErrorCode, lastPartialError.ErrorMessage)
	}

	if len(pendingIDs) > 0 {
		// The parent model must see this error, so don't end its turn here,
		// whatever set SkipSummarization on this call.
		if actions := toolCtx.Actions(); actions != nil {
			actions.SkipSummarization = false
		}
		return nil, fmt.Errorf("sub-agent %q stopped waiting on unresolved long-running tool calls %v, which AgentTool cannot resume", t.agent.Name(), slices.Sorted(maps.Keys(pendingIDs)))
	}

	if lastEvent == nil {
		return t.emptyResult(unclosedPartialContent)
	}

	var outputSchema *genai.Schema
	if llmAgent, ok := t.agent.(llminternal.Agent); ok && llmAgent != nil {
		subState := llminternal.Reveal(llmAgent)
		// A sub-agent that saved its reply as OutputArtifact returns the
		// artifact reference as text, which is not the schema's JSON.
		if !subState.SavedOutputArtifact(lastEvent) {
			outputSchema = subState.OutputSchema
		}
	}
	lastContent := lastEvent.LLMResponse.Content
	var textParts []string
	for _, part := range lastContent.Parts {
		if part == nil || part.Thought {
			continue
		}
		var text string
		switch {
		case part.Text != "":
			text = part.Text
		case outputSchema != nil:
			// adk-python includes code artifacts in the text it validates and
			// joins parts with "\n". This port keeps only answer text (the way
			// LlmAgent selects text when saving OutputKey) and joins with "",
			// so the two ports can produce different JSON for the same reply.
			continue
		case part.CodeExecutionResult != nil && part.CodeExecutionResult.Output != "":
			text = strings.TrimRight(part.CodeExecutionResult.Output, "\n")
		case part.ExecutableCode != nil:
			text = part.ExecutableCode.Code
		}
		if text != "" {
			textParts = append(textParts, text)
		}
	}
	// A reply without text is an empty result even when the agent has an
	// output schema, because there is nothing to validate. adk-python
	// validates the empty text against the schema when the reply has parts,
	// and raises.
	if len(textParts) == 0 {
		return t.emptyResult(unclosedPartialContent)
	}
	if outputSchema != nil {
		// Reassemble JSON fragments from answer text, the way LlmAgent
		// collects text when saving OutputKey. Whitespace-only answer text is
		// an empty reply here, matching how the child skips it, not something
		// to parse.
		joined := strings.Join(textParts, "")
		if strings.TrimSpace(joined) == "" {
			return t.emptyResult(unclosedPartialContent)
		}
		parsedOutput, err := utils.ValidateOutputSchema(joined, outputSchema)
		if err != nil {
			return nil, fmt.Errorf("output validation failed for sub-agent %s: %w", t.agent.Name(), err)
		}
		return parsedOutput, nil
	}

	return map[string]any{"result": strings.Join(textParts, "\n")}, nil
}

// emptyResult returns an empty tool result when the nested run ended cleanly,
// or an error when it left unclosed partial streaming chunks without a final
// non-partial event.
func (t *agentTool) emptyResult(unclosedPartialContent bool) (map[string]any, error) {
	if unclosedPartialContent {
		return nil, fmt.Errorf("sub-agent %q ended on unclosed partial streaming chunks without a final event", t.agent.Name())
	}
	return map[string]any{"result": ""}, nil
}

// ProcessRequest adds the agent tool's function declaration to the LLM request.
func (t *agentTool) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	return toolutils.PackTool(req, t)
}
