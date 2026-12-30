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

package llmagent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"maps"
	"slices"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/internal/workflowinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/workflow"
)

// RunLLMAgentAsNode runs an LlmAgent as a workflow node.
//
// The mode is the one this invocation bound for the agent, else the agent's
// own declaration, else chat. An out-of-module caller cannot bind — only the runner, the
// workflow engine, and this function once it has resolved — so an agent that
// declares nothing runs chat here, where it ran single_turn before the
// placement was made per-invocation.
//
// Per-mode behavior:
//
//   - single_turn: the wrapper binds the mode to the agent for this
//     invocation, so the contents processor scopes history to the
//     current turn — unless the agent explicitly set IncludeContents to
//     IncludeContentsDefault, which keeps the history. It seeds the agent
//     with a single user-content event derived from nodeInput, drives one
//     Agent.Run, post-processes the model reply into the terminal Output,
//     then returns.
//   - task: the wrapper drives Agent.Run and watches for the
//     finish_task FunctionCall; once the matching FinishTaskTool
//     FunctionResponse signals success, the wrapper promotes the FC
//     args (or the wrapped value) as the terminal Output and returns.
//     Non-success FRs let the LLM see the validation error and retry.
//     The agent delegates to its own task sub-agents as in chat mode.
//   - chat: nodeInput is ignored — runChat is driven from the session, so a
//     caller whose nodeInput is not also in the session sees it dropped. The
//     wrapper runs an outer dispatch loop. Before re-entering
//     Agent.Run on each iteration it scans the session for unresolved
//     task delegations (task FCs from this coordinator without a
//     matching FR), dispatches each via workflow.RunNode under a
//     stable WithRunID(fc.ID), and synthesizes a user-role FR event so
//     the LLM sees the task result on the next round. The loop ends
//     when the LLM finishes without delegating. transfer_to_agent is
//     handled in-process by llmagent.Run (forwarded through the same
//     iterator via base_flow.go:639-651) so a single runner.Run call
//     returns both the coordinator's transfer event AND the
//     transferred-to sub-agent's first response. See the package
//     comment block in runChat below for why this differs from
//     adk-python's "exit-and-re-pick-next-turn" model.
func RunLLMAgentAsNode(a agent.Agent, ctx agent.Context, nodeInput any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		llmA, ok := a.(llminternal.Agent)
		if !ok || llmA == nil {
			yield(nil, fmt.Errorf("RunLLMAgentAsNode: %q is not an LlmAgent", a.Name()))
			return
		}
		// Resolving the mode reads ctx, so a nil one has to be rejected before
		// that rather than dereferenced. Exported, and the merge base reached
		// its mode check without touching ctx at all.
		if ctx == nil {
			yield(nil, fmt.Errorf("RunLLMAgentAsNode: nil context for LlmAgent %q", a.Name()))
			return
		}
		state := llminternal.Reveal(llmA)

		// A placement binds the mode it resolved for this agent. Without one
		// the agent is a plain conversational callee (a transfer target, say),
		// which is what an undeclared mode means everywhere else.
		mode := llminternal.ResolveMode(
			llminternal.ModeFor(ctx, a.Name(), state),
			llminternal.ModeChat,
		)
		switch mode {
		case llminternal.ModeTask, llminternal.ModeSingleTurn, llminternal.ModeChat:
		default:
			yield(nil, fmt.Errorf("RunLLMAgentAsNode: LlmAgent %q only supports task, single_turn, and chat mode, got %q",
				a.Name(), mode))
			return
		}
		// Re-bind under this agent's own key — its name and its identity — so
		// the request processors downstream agree with the branch taken here,
		// and so a mode resolved for this agent never governs a peer, a child,
		// or a same-named agent nested beneath it.
		//
		// As in AgentNode.Run, the binding travels in the context passed DOWN,
		// which is what reaches the request processors.
		bound := llminternal.WithBoundMode(ctx, a.Name(), state, mode)

		// Task/single_turn modes build a per-agent InvocationContext that:
		//   - rebinds Agent to a (matching adk-python's ic.agent=agent),
		//   - threads isolation_scope so the content processor
		//     filters session events to this scope only (chat
		//     coordinators stay unscoped and see the full
		//     conversation).
		//   - overrides UserContent so the content builder has a
		//     first-turn fallback when the session does not (yet)
		//     carry one,
		//   - relies on the embedded InvocationContext for everything
		//     else (memory, run config, etc.).
		switch mode {
		case llminternal.ModeChat:
			// runChat needs the agent.Context itself, for the sub-scheduler its
			// task delegations dispatch through, so this is the one branch that
			// re-binds rather than passing `bound` down.
			//
			// WithAgentContext returns nil for a tool or callback context
			// instead of erroring, and a chat run cannot survive one anyway:
			// agent.Run calls ctx.WithContext, which those wrappers also return
			// nil from, and the flow dereferences it. So report it here rather
			// than crash several frames down.
			//
			// An undeclared agent notices the chat fallback here, where the
			// merge base stamped it single_turn and the branch below built its
			// own context. Enumerated in the PR description, along with the
			// other place it shows: a composite's undeclared child re-entered
			// by a transfer-back.
			//
			// Kept in a local rather than assigned back to ctx, this closure's
			// captured parameter: re-deriving the binding on a second range is
			// harmless, but two goroutines ranging one returned iterator would
			// be a write/write race on that parameter.
			chatCtx := ctx.WithAgentContext(bound)
			if chatCtx == nil {
				yield(nil, fmt.Errorf("RunLLMAgentAsNode: LlmAgent %q runs as chat here, which needs an agent context this one cannot produce (a tool or callback context, typically)", a.Name()))
				return
			}
			runChat(a, chatCtx, yield)
		case llminternal.ModeSingleTurn, llminternal.ModeTask:
			userContent := ctx.UserContent()
			if nodeInput != nil {
				userContent = nodeInputToContent(nodeInput)
			}
			sess := ctx.Session()
			if seed := PrepareLLMAgentInput(a, ctx, nodeInput); seed != nil {
				// A tool or callback context reports no session, and wrapping a
				// nil one panics further down in telemetry. That panic predates
				// this change; the set of callers that reach it does not. An
				// undeclared sub-agent adopted by a chat coordinator used to be
				// stamped chat, and chat ignores nodeInput and never seeds — it
				// now resolves single_turn at a node and arrives here. Measured:
				// the same call completes on the merge base. Same treatment as
				// the chat branch, then: say what is missing rather than crash
				// several frames later.
				if sess == nil {
					yield(nil, fmt.Errorf("RunLLMAgentAsNode: LlmAgent %q needs a session to seed its input, which a tool or callback context does not provide", a.Name()))
					return
				}
				sess = newWrappedSession(sess, seed)
			}
			ic := icontext.NewInvocationContext(bound, icontext.InvocationContextParams{
				Artifacts:      ctx.Artifacts(),
				Memory:         ctx.Memory(),
				Session:        sess,
				Branch:         ctx.Branch(),
				IsolationScope: ctx.IsolationScope(),
				Agent:          a,
				UserContent:    userContent,
				RunConfig:      ctx.RunConfig(),
				InvocationID:   ctx.InvocationID(),
			})
			// Keep the scheduler of the node, which runs the agent's sub-agents.
			subScheduler := ctx.SubScheduler()
			agentCtx := agent.PromoteWithDelta(ic, &agent.CommonContextDelta{SubScheduler: &subScheduler})
			if mode == llminternal.ModeSingleTurn {
				runSingleTurn(a, agentCtx, yield)
			} else {
				runTask(a, agentCtx, yield)
			}
		}
	}
}

// PrepareLLMAgentInput returns the seeded user-role event for the
// single_turn agent's first turn, and nil for any other agent.
//
// Which agents count as single_turn is decided per invocation: the mode ctx
// bound for a, else a's own declaration. Binding is internal — the
// runner, the workflow engine, and RunLLMAgentAsNode once it has resolved — so
// an out-of-module caller gets a seed whenever a declares single_turn, and
// whenever it is called with a ctx from inside a placement that bound it,
// which a callback or tool running under a graph node holds.
func PrepareLLMAgentInput(a agent.Agent, ctx agent.InvocationContext, nodeInput any) *session.Event {
	if nodeInput == nil {
		return nil
	}
	llmA, ok := a.(llminternal.Agent)
	if !ok || llmA == nil {
		return nil
	}
	// Exported, and everything below reads ctx, so return the same nil this
	// function already returns for an agent it cannot seed rather than
	// panicking. Untyped nil only: a typed-nil InvocationContext still panics,
	// as it would anywhere else in the package.
	if ctx == nil {
		return nil
	}
	if llminternal.ModeFor(ctx, a.Name(), llminternal.Reveal(llmA)) != llminternal.ModeSingleTurn {
		return nil
	}
	content := nodeInputToContent(nodeInput)
	if content == nil {
		return nil
	}
	ev := session.NewEvent(ctx, ctx.InvocationID())
	ev.Author = "user"
	ev.LLMResponse = model.LLMResponse{Content: content}
	if iso := ctx.IsolationScope(); iso != "" {
		ev.IsolationScope = iso
	}
	return ev
}

// ProcessLLMAgentOutput post-processes a model-authored event from the
// LlmAgent.
//
// On the agent's final text turn (no function calls, not partial,
// role=model) we:
//   - parse the text against the agent's OutputSchema if set, else
//     keep the raw text;
//   - record an OutputKey state-delta on the event so the runner
//     persists it (Go writes to ev.Actions.StateDelta; Python writes
//     to ctx.actions.state_delta — the runner reconciles the
//     per-event delta into session state on AppendEvent, so the two
//     paths converge);
//   - stash the parsed value on event.Output for the node's terminal
//     output;
//   - mark the message as the node's output (NodeInfo.MessageAsOutput),
//     except when the OutputSchema produced a non-null parsed value, which
//     is the output in its own right.
//
// When the agent's OutputArtifact was saved on this event, which its
// ArtifactDelta records, the text is the artifact reference: it is not
// parsed against OutputSchema, OutputKey is left as the save already wrote
// it, and event.Output is the reference text.
//
// Returns an error iff OutputSchema validation fails on a non-empty
// model reply; the caller (runSingleTurn) propagates it.
func ProcessLLMAgentOutput(a agent.Agent, ev *session.Event) error {
	if ev == nil {
		return nil
	}
	if len(utils.FunctionCalls(ev.Content)) > 0 {
		return nil
	}
	if ev.Partial {
		return nil
	}
	if ev.Content == nil || ev.Content.Role != "model" {
		return nil
	}
	llmA, ok := a.(llminternal.Agent)
	if !ok || llmA == nil {
		return nil
	}
	state := llminternal.Reveal(llmA)

	// Merge non-thought text parts; mirrors adk-python's
	// (p.text for p in parts if p.text and not p.thought) filter.
	var b strings.Builder
	for _, p := range ev.Content.Parts {
		if p == nil || p.Thought {
			continue
		}
		b.WriteString(p.Text)
	}
	text := b.String()

	var output any
	artifactSaved := state.SavedOutputArtifact(ev)
	// parsed stays false for a reply of literal null, which has no value to
	// hand on.
	var parsed bool
	if state.OutputSchema != nil && !artifactSaved {
		if strings.TrimSpace(text) == "" {
			output = nil
		} else {
			var err error
			output, err = utils.ValidateOutput(text, state.OutputSchema)
			if err != nil {
				return fmt.Errorf("LlmAgent %q output validation failed: %w", a.Name(), err)
			}
			parsed = strings.TrimSpace(text) != "null"
		}
	} else {
		output = text
	}

	if state.OutputKey != "" && output != nil && !artifactSaved {
		if ev.Actions.StateDelta == nil {
			ev.Actions.StateDelta = map[string]any{}
		}
		ev.Actions.StateDelta[state.OutputKey] = output
	}

	ev.Output = output

	// The runner drops Output from events flagged MessageAsOutput, which
	// would discard a non-null parsed value, so that case skips the flag. For a
	// null reply Output holds nil or a nil map. The database and Vertex AI session
	// services write it as JSON null and read back no output, so the flag
	// keeps the reply text as the node output once the event is stored. The
	// in-memory service keeps the nil map as it is.
	if parsed {
		return nil
	}
	if ev.NodeInfo == nil {
		ev.NodeInfo = &session.NodeInfo{}
	}
	ev.NodeInfo.MessageAsOutput = true
	return nil
}

// extractFinishTaskFC returns the finish_task FunctionCall
func extractFinishTaskFC(ev *session.Event) *genai.FunctionCall {
	if ev == nil {
		return nil
	}
	for _, fc := range utils.FunctionCalls(ev.Content) {
		if fc != nil && fc.Name == workflowinternal.FinishTaskToolName {
			return fc
		}
	}
	return nil
}

// isFinishTaskSuccessFR reports whether this event is the successful
// FunctionResponse from FinishTaskTool.
// The first finish_task FR decides. A non-success FR (e.g.
// validation error) returns false so the caller keeps iterating and
// the LLM gets a chance to retry.
func isFinishTaskSuccessFR(ev *session.Event) bool {
	if ev == nil {
		return false
	}
	for _, fr := range utils.FunctionResponses(ev.Content) {
		if fr == nil || fr.Name != workflowinternal.FinishTaskToolName {
			continue
		}
		if fr.Response == nil {
			return false
		}
		v, ok := fr.Response["result"]
		if !ok {
			return false
		}
		s, ok := v.(string)
		return ok && s == workflowinternal.FinishTaskSuccessResult
	}
	return false
}

// extractTaskDelegationFCs returns task-delegation FCs in this event.
// A task-delegation FC is one whose tool is a TaskAgentTool.
func extractTaskDelegationFCs(ev *session.Event, toolsDict map[string]tool.Tool) []*genai.FunctionCall {
	if ev == nil {
		return nil
	}
	var out []*genai.FunctionCall
	for _, fc := range utils.FunctionCalls(ev.Content) {
		if fc == nil || fc.ID == "" {
			continue
		}
		if isTaskDelegationTool(toolsDict, fc.Name) {
			out = append(out, fc)
		}
	}
	return out
}

// findUnresolvedTaskDelegations walks session events and returns task FCs
// from owner without a matching FR.
//
// Sequential dispatch means at most one unresolved task delegation at a
// time, but we return a slice so the caller can iterate uniformly.
//
// A chat coordinator's conversation persists across user turns; each turn
// produces a fresh scope, so filtering by the current turn's scope would
// hide the coordinator's own FC from a prior turn. Author + tool-name
// filtering is sufficient, and scope is empty.
//
// A task agent keeps its scope across turns, and several delegations to it can
// be open in one session. It passes its scope, if it was given one, to leave out
// the FCs of the others. An FR counts wherever it is, as a client can answer an
// FC itself.
func findUnresolvedTaskDelegations(sess session.Session, owner, scope string, toolsDict map[string]tool.Tool) []*genai.FunctionCall {
	if sess == nil {
		return nil
	}
	// pendingFCs preserves discovery order (the order the LLM emitted
	// the FCs); fcOrder maps FC id → its index in pendingFCs so we can
	// drop entries when we later see a matching FR.
	var pendingFCs []*genai.FunctionCall
	fcOrder := map[string]int{}
	resolvedIDs := map[string]struct{}{}

	for ev := range sess.Events().All() {
		if ev == nil || ev.Content == nil {
			continue
		}
		if ev.Author != owner && ev.Author != "user" {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p == nil {
				continue
			}
			inScope := scope == "" || ev.IsolationScope == scope
			if fc := p.FunctionCall; inScope && fc != nil && fc.ID != "" && isTaskDelegationTool(toolsDict, fc.Name) {
				if _, seen := fcOrder[fc.ID]; !seen {
					fcOrder[fc.ID] = len(pendingFCs)
					pendingFCs = append(pendingFCs, fc)
				}
			}
			if fr := p.FunctionResponse; fr != nil && fr.ID != "" {
				resolvedIDs[fr.ID] = struct{}{}
			}
		}
	}

	out := make([]*genai.FunctionCall, 0, len(pendingFCs))
	for _, fc := range pendingFCs {
		if _, done := resolvedIDs[fc.ID]; done {
			continue
		}
		out = append(out, fc)
	}
	return out
}

func isTaskDelegationTool(toolsDict map[string]tool.Tool, name string) bool {
	t, ok := toolsDict[name]
	if !ok {
		return false
	}
	_, ok = t.(*workflowinternal.TaskAgentTool)
	return ok
}

func findFinishTaskTool(a agent.Agent) *workflowinternal.FinishTaskTool {
	llmA, ok := a.(llminternal.Agent)
	if !ok || llmA == nil {
		return nil
	}
	for _, t := range llminternal.Reveal(llmA).Tools {
		if ft, ok := t.(*workflowinternal.FinishTaskTool); ok {
			return ft
		}
	}
	return nil
}

func safeCanonicalToolsDict(a agent.Agent) map[string]tool.Tool {
	llmA, ok := a.(llminternal.Agent)
	if !ok || llmA == nil {
		return map[string]tool.Tool{}
	}
	tools := llminternal.Reveal(llmA).Tools
	out := make(map[string]tool.Tool, len(tools))
	for _, t := range tools {
		if t == nil {
			continue
		}
		if name := t.Name(); name != "" {
			out[name] = t
		}
	}
	return out
}

func dispatchTaskFC(parentAgent agent.Agent, fc *genai.FunctionCall, ctx agent.Context) (any, error) {
	if fc == nil {
		return nil, fmt.Errorf("dispatchTaskFC: nil function call")
	}
	target := parentAgent.FindAgent(fc.Name)
	if target == nil {
		return nil, fmt.Errorf("dispatchTaskFC: task target agent %q not found", fc.Name)
	}
	node, err := workflow.NewAgentNode(target, workflow.NodeConfig{})
	if err != nil {
		return nil, fmt.Errorf("dispatchTaskFC: build node for %q: %w", fc.Name, err)
	}
	out, err := workflow.RunNode[any](ctx, node, fc.Args,
		workflow.WithRunID(fc.ID),
		workflow.WithIsolationScope(fc.ID),
		workflow.WithRaiseOnWait(),
	)
	if err != nil {
		return nil, err
	}
	return out, nil
}

// synthesizeTaskFREvent builds the synthesized FR event for a completed
// task delegation.
func synthesizeTaskFREvent(ctx context.Context, invocationID string, fc *genai.FunctionCall, output any) *session.Event {
	var response map[string]any
	if m, ok := output.(map[string]any); ok {
		response = m
	} else {
		response = map[string]any{"output": output}
	}
	ev := session.NewEvent(ctx, invocationID)
	ev.Author = "user"
	ev.LLMResponse = model.LLMResponse{
		Content: &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{
					ID:       fc.ID,
					Name:     fc.Name,
					Response: response,
				},
			}},
		},
	}
	return ev
}

func nodeInputToContent(nodeInput any) *genai.Content {
	if nodeInput == nil {
		return nil
	}
	switch v := nodeInput.(type) {
	case *genai.Content:
		// Force role=user; reuse parts verbatim.
		return &genai.Content{Role: genai.RoleUser, Parts: v.Parts}
	case genai.Content:
		return &genai.Content{Role: genai.RoleUser, Parts: v.Parts}
	case string:
		return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: v}}}
	default:
		b, err := json.Marshal(v)
		if err != nil {
			return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: fmt.Sprint(v)}}}
		}
		return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: string(b)}}}
	}
}

// runSingleTurn drives Agent.Run for a single round and post-processes
// each event so the terminal Output is set on the model reply.
func runSingleTurn(a agent.Agent, ic agent.InvocationContext, yield func(*session.Event, error) bool) {
	for ev, err := range a.Run(ic) {
		if err != nil {
			yield(nil, err)
			return
		}
		if perr := ProcessLLMAgentOutput(a, ev); perr != nil {
			yield(nil, perr)
			return
		}
		if !yield(ev, nil) {
			return
		}
	}
}

// runChat drives a chat coordinator, which runs until its LLM finishes without
// delegating.
func runChat(a agent.Agent, ctx agent.Context, yield func(*session.Event, error) bool) {
	runDelegating(a, ctx, nil, yield)
}

// runDelegating drives the outer dispatch loop for the agents that can delegate
// to task sub-agents: chat coordinators and task agents. finish watches for the
// end of a task agent's own task, and is nil for a coordinator.
//
// One invocation of the agent may contain multiple LLM rounds chained
// by task delegations. Sequential delegation example:
//
//  1. Pre-LLM scan: replay any unresolved task FCs from prior turns.
//     Their dispatched sub-agents may complete or pause (HITL).
//  2. Run Agent.Run; on every fresh task FC, dispatch via RunNode and
//     synthesize an FR event so the LLM sees the result on the next
//     round. When the same turn calls other tools too, Agent.Run answers
//     those first.
//  3. Re-enter Agent.Run after each dispatch round; the loop ends when
//     the LLM finishes without delegating, or finishes the task.
func runDelegating(a agent.Agent, ctx agent.Context, finish *taskFinish, yield func(*session.Event, error) bool) {
	toolsDict := safeCanonicalToolsDict(a)

	// endsTurn marks the response as final, so that an agent that transferred
	// to this one does not go on either.
	dispatchAndYield := func(fc *genai.FunctionCall, endsTurn bool) (ok bool) {
		out, err := dispatchTaskFC(a, fc, ctx)
		if err != nil {
			if errors.Is(err, workflow.ErrNodeInterrupted) {
				// Task sub-agent paused on a long-running tool
				// (e.g. its tool called ctx.RequestConfirmation
				// and is awaiting the user's reply). Do NOT
				// synthesize a delegation-closing FR: leaving
				// the delegation unresolved makes
				// findUnresolvedTaskDelegations re-dispatch it on
				// the next user turn, where the
				// request_confirmation processor will see the
				// reply and resume the tool inside the same
				// isolation scope.
				//
				// Return false to stop both the inner Agent.Run
				// iterator and the outer re-entry loop. Without
				// stopping, the coordinator's LLM would be invoked
				// again with no new information and produce
				// duplicate user-facing text plus duplicate
				// pending-interrupt prompts. The runner's iterator
				// drains cleanly; the console launcher then
				// scans collected events for LongRunningToolIDs
				// and renders the (single) interrupt prompt.
				//
				// A task agent passes the pause on, or whoever
				// runs it takes it for finished without a result.
				if finish != nil {
					yield(nil, err)
				}
				return false
			}
			yield(nil, err)
			return false
		}
		if out == nil {
			// Task sub-agent drained its iterator without ever
			// calling finish_task (e.g. it emitted a natural-
			// language question to the user and is waiting for
			// the reply). runTask only sets ev.Output when it
			// observes a successful finish_task FR, so out==nil
			// means the task did not actually finish.
			//
			// Treating this as a completion would (a) synthesize
			// a misleading delegation-closing FR, and (b) route
			// the user's next message to the coordinator instead
			// of back into the paused task, causing the
			// coordinator to re-dispatch a fresh task on every
			// reply and loop forever.
			//
			// Leave the delegation unresolved: the next user
			// turn will be stamped (by the runner's active-task
			// scope helper) into this task's scope, and
			// findUnresolvedTaskDelegations will re-dispatch
			// into the same scope so the task agent sees the
			// reply in its conversation history.
			if finish != nil {
				yield(nil, workflow.ErrNodeWaitingForOutput)
			}
			return false
		}
		ev := synthesizeTaskFREvent(ctx, ctx.InvocationID(), fc, out)
		ev.Actions.SkipSummarization = endsTurn
		return yield(ev, nil)
	}

	// Step 1: pre-LLM scan for unresolved task FCs from prior turns.
	scope := ""
	if finish != nil {
		scope = ctx.IsolationScope()
	}
	unresolved := findUnresolvedTaskDelegations(ctx.Session(), a.Name(), scope, toolsDict)
	for _, fc := range unresolved {
		if !dispatchAndYield(fc, false) {
			return
		}
	}

	// Step 2: run Agent.Run; on every fresh task FC, dispatch and
	// re-enter Agent.Run with the FR now in session.
	for {
		hadTaskFC := false
		// pending holds the task FCs of a turn that also calls other tools,
		// until Agent.Run has answered those.
		var pending []*genai.FunctionCall
		for ev, err := range a.Run(ctx) {
			if err != nil {
				yield(nil, err)
				return
			}
			finished := finish.observe(ev, len(pending) > 0)
			if !yield(ev, nil) || finished {
				return
			}
			// Only act on non-partial (finalized) events. Streaming
			// flows emit partial events with the same content as the
			// eventual final aggregated event; partials are not
			// persisted to the session, so dispatching off a partial
			// would synthesize an FR whose matching FC is absent from
			// history, breaking the next LLM turn's content rearrange.
			if ev == nil || ev.LLMResponse.Partial {
				continue
			}
			taskFCs := extractTaskDelegationFCs(ev, toolsDict)
			// Every other call counts, not only those in toolsDict: it lacks
			// the tools of toolsets, and the flow answers an unknown name too.
			if len(taskFCs) > 0 && len(utils.FunctionCalls(ev.Content)) > len(taskFCs) {
				pending = append(pending, taskFCs...)
				continue
			}
			if responses := utils.FunctionResponses(ev.Content); len(pending) > 0 && len(responses) > 0 {
				// A task FC may have its answer already: from a tool callback,
				// or from this agent after a transfer there and back.
				pending = slices.DeleteFunc(pending, func(fc *genai.FunctionCall) bool {
					return slices.ContainsFunc(responses, func(fr *genai.FunctionResponse) bool { return fr.ID == fc.ID })
				})
				if len(ev.Actions.RequestedToolConfirmations) > 0 || len(ev.Actions.RequestedAuthConfigs) > 0 || ev.Author != a.Name() {
					// Agent.Run asks the user next, or runs the agent it
					// transferred to. It does not call this agent's LLM again,
					// so the tasks can wait until it is done.
					continue
				}
				taskFCs, pending = pending, nil
			}
			for _, fc := range taskFCs {
				if !dispatchAndYield(fc, false) {
					return
				}
			}
			// After a transfer, Agent.Run goes on with the other agent.
			if len(taskFCs) > 0 && ev.Actions.TransferToAgent == "" {
				// Close this inner iteration; outer loop re-enters
				// Agent.Run so the LLM sees the synthesized FR(s).
				hadTaskFC = true
				break
			}
		}
		// A tool of this turn waits for the user or for a long-running result,
		// so the turn ends after the tasks, as it does without them. adk-python
		// calls the LLM again.
		for _, fc := range pending {
			if !dispatchAndYield(fc, !hadTaskFC) {
				return
			}
		}
		if !hadTaskFC {
			return
		}
	}
}

// runTask drives a task-mode LlmAgent: like a chat coordinator, but it exits
// with the task's output once the agent has finished its task.
func runTask(a agent.Agent, ctx agent.Context, yield func(*session.Event, error) bool) {
	runDelegating(a, ctx, &taskFinish{agent: a, tool: findFinishTaskTool(a)}, yield)
}

// taskFinish sniffs the finish_task FC of a task agent, waits for
// FinishTaskTool's success FR, then promotes the FC's args as the task output.
//
// If validation fails (FR carries an "error" key), the LLM sees the
// error and retries on the next round. The finish_task tool's
// declaration mirrors the agent's OutputSchema: for wrapped primitives
// the value lives at the wrapper key; for object schemas it's at the
// top level of args.
type taskFinish struct {
	agent agent.Agent
	tool  *workflowinternal.FinishTaskTool
	// args are those of the latest finish_task FC.
	args map[string]any
}

// observe reports whether ev finishes the task, and sets the task output on it
// if so. delegating means that the LLM has delegated a task in this turn: it goes
// on with the result of that, so finish_task is answered with an error. A nil f,
// for an agent without a task, never finishes.
func (f *taskFinish) observe(ev *session.Event, delegating bool) bool {
	if f == nil || ev == nil {
		return false
	}
	if delegating {
		rejectFinishTask(ev)
	}
	if fc := extractFinishTaskFC(ev); fc != nil {
		// Remember the latest FC's args; wait for FinishTaskTool's
		// FR before terminating. On validation failure the FR will
		// NOT be the success message — the LLM sees the error and
		// retries.
		f.args = maps.Clone(fc.Args)
		return false
	}
	if f.args == nil || !isFinishTaskSuccessFR(ev) {
		return false
	}
	ev.Output = f.args
	if f.tool != nil && f.tool.WrapperKey() != "" {
		if v, ok := f.args[f.tool.WrapperKey()]; ok {
			ev.Output = v
		}
	}
	if key := outputKeyOf(f.agent); key != "" && ev.Output != nil {
		if ev.Actions.StateDelta == nil {
			ev.Actions.StateDelta = map[string]any{}
		}
		ev.Actions.StateDelta[key] = ev.Output
	}
	return true
}

// rejectFinishTask turns the finish_task FRs in ev into errors, so that the LLM
// calls the tool again. Same text as adk-python.
func rejectFinishTask(ev *session.Event) {
	for _, fr := range utils.FunctionResponses(ev.Content) {
		if fr.Name == workflowinternal.FinishTaskToolName {
			fr.Response = map[string]any{"error": "finish_task was ignored because a task delegation was sent in the same turn. Call finish_task by itself once the delegated result is available."}
		}
	}
}

// outputKeyOf returns the OutputKey of an LlmAgent, or "" for any other agent.
func outputKeyOf(a agent.Agent) string {
	llmA, ok := a.(llminternal.Agent)
	if !ok || llmA == nil {
		return ""
	}
	return llminternal.Reveal(llmA).OutputKey
}

// TODO: The current approach of using wrappedSession to inject the user input
// for single_turn workflow nodes has architectural flaws and should be replaced.
//
// Flaws in current approach:
//  1. Session Pollution: We specifically do NOT want transient workflow node inputs to be
//     stored as permanent events in the conversation session. However, wrapping the Session
//     pollutes the session.Session abstraction: any tool, plugin, callback, or telemetry
//     inspecting ctx.Session() during execution sees synthetic events that do not actually
//     exist in the underlying session history.
//  2. Unnecessary Coupling: Faking a session event just to feed a prompt to the LLM couples
//     node orchestration to session state manipulation.
//
// Proper fix:
// Eliminate wrappedSession and PrepareLLMAgentInput entirely. Since we don't want the node
// input stored in the session, we should simply rely on InvocationContext.UserContent() (which
// already carries the rendered node input). The LLM request processing layer
// (internal/llminternal/contents_processor.go) should directly read ctx.UserContent() and prepend
// it to the LLMRequest.Contents list for single_turn agents. This keeps the session history
// pure and correctly decouples workflow node inputs from session state.
type wrappedSession struct {
	session.Session
	appended *session.Event
	// insertAt is the index in the underlying session events at which
	// the synthetic ``appended`` event must appear. It is snapshotted at
	// wrappedSession-creation time so the seed always sits BETWEEN the
	// events that already existed in the session (the parent's
	// invocation that produced the delegation FC) and any events the
	// agent appends to the underlying session during its own run (its
	// FC/FR rounds). Putting the seed at the tail instead would let the
	// backward-scan in buildContentsCurrentTurnContextOnly pivot on the
	// seed and drop the agent's own tool history between rounds; see
	// adk-python's behavior (which appends to session.events before
	// run_async, achieving the same ordering for free).
	insertAt int
}

func newWrappedSession(orig session.Session, seed *session.Event) *wrappedSession {
	w := &wrappedSession{Session: orig, appended: seed}
	if orig != nil {
		if ev := orig.Events(); ev != nil {
			w.insertAt = ev.Len()
		}
	}
	return w
}

func (w *wrappedSession) Events() session.Events {
	if w.Session == nil {
		return &wrappedEvents{app: w.appended, insertAt: 0}
	}
	return &wrappedEvents{
		orig:     w.Session.Events(),
		app:      w.appended,
		insertAt: w.insertAt,
	}
}

type wrappedEvents struct {
	orig     session.Events
	app      *session.Event
	insertAt int
}

func (w *wrappedEvents) All() iter.Seq[*session.Event] {
	return func(yield func(*session.Event) bool) {
		i := 0
		if w.orig != nil {
			for e := range w.orig.All() {
				if i == w.insertAt && w.app != nil {
					if !yield(w.app) {
						return
					}
				}
				if !yield(e) {
					return
				}
				i++
			}
		}
		// Seed at very end of underlying events (or when there are no
		// orig events at all).
		if w.app != nil && i <= w.insertAt {
			yield(w.app)
		}
	}
}

func (w *wrappedEvents) Len() int {
	n := 0
	if w.orig != nil {
		n = w.orig.Len()
	}
	if w.app != nil {
		n++
	}
	return n
}

func (w *wrappedEvents) At(i int) *session.Event {
	n := 0
	if w.orig != nil {
		n = w.orig.Len()
	}
	if w.app == nil {
		return w.orig.At(i)
	}
	switch {
	case i < w.insertAt:
		return w.orig.At(i)
	case i == w.insertAt:
		return w.app
	case i <= n: // i > insertAt, still within orig range (orig has grown since snapshot)
		return w.orig.At(i - 1)
	default:
		return nil
	}
}

// Unwrap returns the session this one decorates.
//
// The seed a wrappedSession adds is a prompt-assembly convenience, not durable
// conversation. Anything that has to write to the session, or reason about what
// is actually stored, needs the session underneath.
func (w *wrappedSession) Unwrap() session.Session { return w.Session }
