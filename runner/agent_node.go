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

// This file is the agent-node wrapper: it turns any agent.Agent into a
// workflow node and runs its body, forwarding the agent's events.
// Loosely follows adk-python's _llm_agent_wrapper.py, but agent-agnostic.
// Runner-side orchestration lives in run_node.go.

package runner

import (
	"encoding/json"
	"slices"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

var rerunOnResume = true

// newAgentNode wraps any agent.Agent as a dynamic workflow node.
//
// Dynamic so the body gets a node context whose sub-scheduler can later
// delegate transfer_to_agent / request_task; today it forwards events
// verbatim. HITL rides on LongRunningToolIDs (matching adk-python): the
// node parks on unresolved IDs and re-runs (RerunOnResume) when the
// matching FunctionResponse arrives, continuing from history.
func newAgentNode(a agent.Agent) workflow.Node {
	cfg := workflow.NodeConfig{
		// EmitsOwnSpan: the agent's Run already emits invoke_agent, so the
		// scheduler must not add a redundant invoke_node wrapper.
		EmitsOwnSpan: true,
	}
	// RerunOnResume defaults to true only for LlmAgent (matching
	// adk-python's build_node); other kinds keep the engine default.
	if isLlmAgent(a) {
		cfg.RerunOnResume = &rerunOnResume
	}
	return workflow.NewDynamicNode(a.Name(), runAgentNodeBody(a), cfg)
}

// runAgentNodeBody returns the dynamic-node body that drives the
// wrapped agent for one activation, emitting its events through emit and
// returning the agent's final text as the node output.
//
// For an LlmAgent, the body delegates to llmagent.RunLLMAgentAsNode
// to pick up mode-aware behavior (chat-mode task delegation loop, task-mode
// finish_task sniffing, single_turn seeding + output post-processing).
// For any other agent kind, events are forwarded verbatim and HITL rides
// on LongRunningToolIDs.
func runAgentNodeBody(a agent.Agent) workflow.DynamicFn[any, any] {
	return func(ctx agent.Context, input any, emit func(*session.Event) error) (any, error) {
		// On resume, input is the ORIGINAL user text; re-feeding it would
		// loop (model calls the long-running tool again). Detect resume
		// from the current turn's FunctionResponse, not session history,
		// so that a fresh text turn following a completed resume is not
		// misclassified and still reaches the agent.
		resolved := answeredInterrupts(ctx.Session(), ctx.UserContent())
		isResume := len(resolved) > 0

		if isLlmAgent(a) {
			return runLlmAgentBody(a, ctx, input, isResume, emit)
		}
		return runGenericAgentBody(a, ctx, input, resolved, emit)
	}
}

// runLlmAgentBody drives an LlmAgent through the llmagent
// wrapper, which dispatches per Mode (chat/task/single_turn). HITL still
// pauses the node via LongRunningToolIDs (the wrapper forwards those
// events verbatim from the agent); on pause the body returns
// ErrNodeInterrupted so the node parks in NodeWaiting.
func runLlmAgentBody(
	a agent.Agent,
	ctx agent.Context,
	input any,
	isResume bool,
	emit func(*session.Event) error,
) (any, error) {
	var nodeInput any
	if !isResume {
		nodeInput = input
	}

	// Drain the wrapper's iterator. Output is set on emitted events by
	// the wrapper for single_turn (model reply) and task (finish_task FR)
	// modes; the dynamic-node return value mirrors adk-python where a
	// root chat coordinator sets no Output.
	paused := false
	var lastOutput any
	for event, err := range llmagent.RunLLMAgentAsNode(a, ctx, nodeInput) {
		if err != nil {
			// The wrapper bubbles ErrNodeInterrupted up from a task
			// delegation's RunNode call when a sub-agent paused. The
			// scheduler honors it as a HITL pause (same as the
			// LongRunningToolIDs path below) and parks the node.
			return nil, err
		}
		if event == nil {
			continue
		}
		if len(event.LongRunningToolIDs) > 0 {
			paused = true
		}
		if event.Output != nil {
			lastOutput = event.Output
		}
		if emitErr := emit(event); emitErr != nil {
			return nil, emitErr
		}
	}
	if paused {
		return nil, workflow.ErrNodeInterrupted
	}
	return lastOutput, nil
}

// runGenericAgentBody is the pre-existing agent-agnostic loop: forward
// events verbatim, park on LongRunningToolIDs, no output.
func runGenericAgentBody(
	a agent.Agent,
	ctx agent.Context,
	input any,
	resolved map[string]bool,
	emit func(*session.Event) error,
) (any, error) {
	var userContent *genai.Content
	if len(resolved) > 0 {
		userContent = resumeUserContent(ctx.UserContent(), resolved)
	} else {
		userContent = inputToUserContent(input) // fresh turn
	}
	agentCtx := newAgentContext(ctx, a, userContent)

	paused := false
	for event, err := range a.Run(agentCtx) {
		if err != nil {
			return nil, err
		}
		if len(event.LongRunningToolIDs) > 0 {
			paused = true
		}
		if emitErr := emit(event); emitErr != nil {
			return nil, emitErr
		}
	}
	if paused {
		return nil, workflow.ErrNodeInterrupted
	}
	return nil, nil
}

// answeredInterrupts returns the subset of long-running interrupt IDs that
// the current user turn's FunctionResponses reference.
// Non-empty means this activation is a HITL resume.
func answeredInterrupts(sess session.Session, userContent *genai.Content) map[string]bool {
	if sess == nil || sess.Events() == nil {
		return nil
	}
	responses := utils.FunctionResponses(userContent)
	if len(responses) == 0 {
		return nil
	}
	longRunning := map[string]struct{}{}
	for _, ev := range utils.ApplyRewinds(slices.Collect(sess.Events().All())) {
		for _, id := range ev.LongRunningToolIDs {
			longRunning[id] = struct{}{}
		}
	}

	answered := map[string]bool{}
	for _, fr := range responses {
		if fr == nil || fr.ID == "" {
			continue
		}
		if _, ok := longRunning[fr.ID]; ok {
			answered[fr.ID] = true
		}
	}
	return answered
}

// resumeUserContent keeps only the parts whose FunctionResponse ID is in
// resolved. Generic agents such as WorkflowAgent inspect ctx.UserContent
// to detect resume, but they must not see stale text input from the
// original START activation, nor responses to other interrupts. Returns
// nil when nothing survives the filter; callers reach it only with a
// non-empty resolved.
func resumeUserContent(userContent *genai.Content, resolved map[string]bool) *genai.Content {
	if userContent == nil {
		return nil
	}
	parts := make([]*genai.Part, 0, len(userContent.Parts))
	for _, part := range userContent.Parts {
		if part == nil || part.FunctionResponse == nil {
			continue
		}
		if resolved[part.FunctionResponse.ID] {
			parts = append(parts, part)
		}
	}
	if len(parts) == 0 {
		return nil
	}
	return &genai.Content{
		Role:  userContent.Role,
		Parts: parts,
	}
}

// newAgentContext builds the per-agent InvocationContext, inheriting
// everything from ctx (mirrors workflow.AgentNode). WithDelta copies the
// parent context and overrides only Agent and UserContent, while resetting
// Path/RunID/OutputForAncestors for the fresh activation. The node's
// sub-scheduler is not in the delta, so it is carried over unchanged by the
// copy — letting a tool inside the agent (e.g. SingleTurnTool) recover it
// via RunNode.
func newAgentContext(ctx agent.Context, a agent.Agent, userContent *genai.Content) agent.InvocationContext {
	path := ""
	runID := ""
	outputForAncestors := []string{}
	delta := &agent.CommonContextDelta{
		InvocationContextDelta: &agent.InvocationContextDelta{
			Agent:       &a,
			UserContent: &userContent,
		},
		RunID:              &runID,
		Path:               &path,
		OutputForAncestors: &outputForAncestors,
	}
	return ctx.WithDelta(delta)
}

// inputToUserContent converts a node input value into a user Content for
// the wrapped agent.
func inputToUserContent(input any) *genai.Content {
	switch v := input.(type) {
	case nil:
		return nil
	case *genai.Content:
		return v
	case string:
		if v == "" {
			return nil
		}
		return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: v}}}
	default:
		b, err := json.Marshal(v)
		if err != nil {
			return nil
		}
		return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: string(b)}}}
	}
}
