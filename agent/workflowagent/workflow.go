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

// Package workflowagent adapts a workflow.Workflow (a node/graph
// workflow) to the agent.Agent interface, so a graph can be run by a
// runner.Runner like any other agent.
package workflowagent

import (
	"encoding/json"
	"fmt"
	"iter"
	"slices"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// Config is the configuration for creating a new Workflow agent.
type Config struct {
	Name                 string
	Description          string
	SubAgents            []agent.Agent
	BeforeAgentCallbacks []agent.BeforeAgentCallback
	AfterAgentCallbacks  []agent.AfterAgentCallback
	Edges                []workflow.Edge
}

// New creates a new Workflow agent. A single returned agent
// instance can serve many concurrent sessions: the per-invocation
// run state is rebuilt from session event history on a resume turn
// rather than held on the agent. A paused
// workflow resumes on a follow-up turn when the user submits a
// FunctionResponse targeting the InterruptID emitted by the
// paused node.
func New(cfg Config) (agent.Agent, error) {
	w, err := workflow.New(cfg.Name, cfg.Edges)
	if err != nil {
		return nil, err
	}

	wa := &workflowAgent{workflow: w}

	wfAgent, err := agent.New(agent.Config{
		Name:                 cfg.Name,
		Description:          cfg.Description,
		SubAgents:            cfg.SubAgents,
		BeforeAgentCallbacks: cfg.BeforeAgentCallbacks,
		AfterAgentCallbacks:  cfg.AfterAgentCallbacks,
		Run:                  wa.run,
	})
	if err != nil {
		return nil, err
	}

	// Tag the agent state so the telemetry layer can emit
	// "invoke_workflow <name>" spans instead of "invoke_agent <name>"
	// for workflow-backed agents.
	internalAgent, ok := wfAgent.(agentinternal.Agent)
	if !ok {
		return nil, fmt.Errorf("internal error: failed to convert to internal agent")
	}
	state := agentinternal.Reveal(internalAgent)
	state.AgentType = agentinternal.TypeWorkflowAgent
	state.Config = cfg

	return wfAgent, nil
}

// workflowAgent is the wrapper that dispatches between
// Workflow.Run (fresh turn) and Workflow.Resume (resume turn).
// The dispatch decision is made by inspecting ctx.UserContent for
// a FunctionResponse targeting a workflow interrupt.
// The workflow's RunState is reconstructed from session event
// history on a resume turn, rather than held on this struct, so a
// single *workflowAgent safely services many concurrent sessions.
type workflowAgent struct {
	workflow *workflow.Workflow
}

// run is the agent.Config.Run callback. It dispatches between
// Workflow.Resume (when the inbound user content carries a
// FunctionResponse to a workflow interrupt) and
// Workflow.Run (every other turn).
func (a *workflowAgent) run(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		responses, state, ok, err := a.detectResume(ctx)
		if err != nil {
			yield(nil, err)
			return
		}
		if ok {
			exCtx := agent.Promote(ctx)
			for ev, err := range a.workflow.Resume(exCtx, state, responses) {
				if !yield(ev, err) {
					return
				}
			}
			return
		}
		for ev, err := range a.workflow.Run(ctx) {
			if !yield(ev, err) {
				return
			}
		}
	}
}

// detectResume inspects the inbound user message for FunctionResponses
// targeting a workflow interrupt. Returns the
// responses map keyed by InterruptID (suitable for
// Workflow.Resume), the RunState reconstructed from session history,
// and true if this turn is a resume; (nil, nil, false) for a fresh
// turn.
func (a *workflowAgent) detectResume(ctx agent.InvocationContext) (map[string]any, *workflow.RunState, bool, error) {
	frs := utils.FunctionResponses(ctx.UserContent())
	if len(frs) == 0 {
		return nil, nil, false, nil
	}

	responses := map[string]any{}
	for _, fr := range frs {
		if fr.Name != workflow.WorkflowInputFunctionCallName && !a.raisedInterrupt(ctx, fr.ID) {
			continue
		}
		responses[fr.ID] = decodeWorkflowInputResponse(fr)
	}
	if len(responses) == 0 {
		return nil, nil, false, nil
	}

	// Scope rehydration to this run's invocation (the runner reuses the
	// paused run's ID on resume) so a prior completed run in the same
	// session does not leak in.
	state, err := a.workflow.ReconstructRunState(ctx.Session(), ctx.InvocationID())
	if err != nil {
		// A bad resume (e.g. failed schema validation) must fail,
		// not silently fall through to a fresh Run.
		return nil, nil, false, err
	}
	if state == nil {
		return nil, nil, false, nil
	}
	// The runner has already persisted this turn's answers. Rehydration
	// unwraps and validates them; the ingress decoder must not replace
	// those values with a differently decoded copy of the same answer.
	for _, ns := range state.Nodes {
		for id, response := range ns.ResumedInputs {
			if _, matched := responses[id]; matched {
				responses[id] = response
			}
		}
	}

	return responses, state, true, nil
}

// raisedInterrupt matches tool replies by ID within the resumed invocation.
// The runner may already have stored this reply. Include answered IDs so a
// duplicate reaches Resume's no-op check instead of starting the graph again.
func (a *workflowAgent) raisedInterrupt(ctx agent.InvocationContext, id string) bool {
	if id == "" || ctx.Session() == nil {
		return false
	}
	// Sibling workflows can share an invocation. Only accept IDs from
	// events stamped for this graph by workflow.scheduler.stampEvent.
	// Histories without that stamp retain the existing RequestInput path.
	key := "adk.workflow.base_path." + a.workflow.Name()
	events := ctx.Session().Events()
	for i := events.Len() - 1; i >= 0; i-- {
		ev := events.At(i)
		if ev == nil || ev.Partial || ev.InvocationID != ctx.InvocationID() {
			continue
		}
		if _, own := ev.CustomMetadata[key]; own && slices.Contains(ev.LongRunningToolIDs, id) {
			return true
		}
	}
	return false
}

// decodeWorkflowInputResponse extracts the user-supplied payload
// from a FunctionResponse targeting a workflow input request.
//
// Three accepted shapes, in priority order:
//
//  1. {"response": <value>}  — when value is a string, it is
//     parsed as JSON and the result returned; if the string is
//     not valid JSON it is returned verbatim. When value is any
//     other type, it is returned as-is.
//  2. {"payload": <any>}     — value returned verbatim.
//  3. anything else           — the whole Response map is returned.
func decodeWorkflowInputResponse(fr *genai.FunctionResponse) any {
	if raw, ok := fr.Response["response"]; ok {
		if s, isStr := raw.(string); isStr {
			var decoded any
			if err := json.Unmarshal([]byte(s), &decoded); err == nil {
				return decoded
			}
			return s
		}
		return raw
	}
	if payload, ok := fr.Response["payload"]; ok {
		return payload
	}
	return fr.Response
}
