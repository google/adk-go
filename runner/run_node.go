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

package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"log"
	"maps"
	"slices"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/compactionctx"
	"google.golang.org/adk/v2/internal/agent/parentmap"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
	imemory "google.golang.org/adk/v2/internal/memory"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// isLlmAgent reports whether a is an LlmAgent (i.e. backed by the
// internal LLM agent state). The node runtime is used only for LlmAgent
// roots, mirroring adk-python where _run_node_async is reached for an
// LlmAgent.
func isLlmAgent(a agent.Agent) bool {
	_, ok := a.(llminternal.Agent)
	return ok
}

// buildRunnerNode wraps any agent as the workflow node that the node
// runtime drives (Go counterpart of adk-python's build_node). All agent
// kinds share the same wrapper; see newAgentNode.
func buildRunnerNode(a agent.Agent) (workflow.Node, error) {
	if a == nil {
		return nil, fmt.Errorf("node runtime: agent cannot be nil")
	}
	return newAgentNode(a), nil
}

// runNode drives an agent through the workflow engine by wrapping it
// in a single-node workflow (START -> node), reusing the agent path's
// session/plugin/persist pipeline. The wrapping node bridges the agent's
// HITL (long-running tools, which emit LongRunningToolIDs) into a
// workflow pause; see newAgentNode. Go equivalent of adk-python
// Runner._run_node_async.
func (r *Runner) runNode(
	ctx context.Context,
	storedSession session.Session,
	agentToRun agent.Agent,
	msg *genai.Content,
	cfg agent.RunConfig,
	opts runOptions,
	yield func(*session.Event, error) bool,
) {
	// An invocation that ended in an error is not a finished turn and must not
	// be summarized: the window would hold a question with no answer, and that
	// summary is stored permanently and degrades every later prompt. Observing
	// it here, rather than at each error site, means no path can forget to.
	// One compaction runtime for the whole invocation, attached before both the
	// invocation context and the post-invocation hook are built from this ctx.
	// Allocating it inside newNodeInvocationContext instead gave the mid-turn
	// processor a different instance from the one this function reads, so the
	// "already compacted" hand-off between the two strategies never arrived.
	ctx = compactionctx.ToContext(ctx, r.compactionRuntime())
	ctx = r.withContextCache(ctx)
	defer r.settleContextCaches(ctx, storedSession)

	invocationFailed := false
	emit := yield
	yield = func(ev *session.Event, err error) bool {
		if err != nil {
			invocationFailed = true
		}
		return emit(ev, err)
	}

	node, err := buildRunnerNode(agentToRun)
	if err != nil {
		yield(nil, err)
		return
	}

	// Compaction has to happen however iteration ends. Breaking out of the
	// range loop on the terminal event is the ordinary streaming idiom, and
	// what the A2A executor does, so a hook placed only after the loop would
	// never run for those callers and compaction would silently never happen.
	// Deferring makes it unconditional.
	//
	// On an early exit the error cannot be yielded, because yield must not be
	// called once it has returned false, so it is logged instead.
	// Assigned once the invocation context exists, below. The compaction hook
	// runs from a defer, so it reads whatever this holds by then.
	var invocationCtx agent.InvocationContext

	compacted := false
	compactOnce := func() error {
		if compacted || invocationFailed {
			return nil
		}
		compacted = true
		return r.compactAfterInvocation(ctx, storedSession, invocationCtx)
	}
	defer func() {
		if err := compactOnce(); err != nil {
			log.Printf("adk: %v", err) //nolint:forbidigo // pre-slog call site
		}
	}()

	// Architectural note: Unlike Go, Python ADK executes standalone agents
	// directly via agent.run_async. Go wraps top-level agents in a synthetic
	// single-node workflow (START -> node) so all execution rides through
	// a unified graph engine. We pass workflow.WithRootWrapper() to prevent
	// this synthetic workflow from stamping an unwanted namespace prefix
	// ("app/agent@1") onto events, ensuring 100% path parity with Python.
	wf, err := workflow.New(rootWorkflowName(r.appName, agentToRun), []workflow.Edge{
		{From: workflow.Start, To: node},
	}, workflow.WithRootWrapper())
	if err != nil {
		yield(nil, fmt.Errorf("failed to build node workflow: %w", err))
		return
	}

	// UserContent is read by Workflow.Run as the workflow's seed input.
	ictx := r.newNodeInvocationContext(ctx, storedSession, agentToRun, msg, cfg, opts.invocationID, opts.continuesPausedTask)
	invocationCtx = ictx

	// Append the user message to history (also runs the on_user_message
	// plugin callback), same as the agent path.
	ictx, userEvent, err := r.appendMessageToSession(ictx, storedSession, msg, cfg.SaveInputBlobsAsArtifacts, r.pluginManager, opts.stateDelta)
	if err != nil {
		yield(nil, err)
		return
	}
	if opts.yieldUserMessage && userEvent != nil {
		if !yield(userEvent, nil) {
			return
		}
	}

	// Plugin lifecycle: defer after_run, run before_run, honor early exit.
	pluginManager := r.pluginManager
	if pluginManager != nil {
		defer pluginManager.RunAfterRunCallback(ictx)

		if event, err := r.runBeforeRunCallback(ictx); event != nil || err != nil {
			yield(event, err)
			return
		}
	}

	// Resume (HITL continuation) vs Run (fresh): a resume is a turn whose
	// function response answers a node waiting on an open interrupt. The
	// paused state comes from session history, not a persisted blob.
	state, err := wf.ReconstructRunState(storedSession, ictx.InvocationID())
	if err != nil {
		yield(nil, fmt.Errorf("failed to reconstruct workflow run state: %w", err))
		return
	}

	var events iter.Seq2[*session.Event, error]
	responses := buildResumeResponses(turnMessage(ictx), state, storedSession)
	if len(responses) > 0 {
		events = wf.Resume(ictx, state, responses)
	} else {
		events = wf.Run(ictx)
	}

	// Consume the workflow's event stream, same loop as the agent path:
	// on_event plugin callback, persist non-partial events, yield.
	for event, evErr := range events {
		if evErr != nil {
			if !yield(nil, evErr) {
				return
			}
			continue
		}

		// Stamp the agent as author on engine control events that have
		// none, else a later turn's findAgentToRun logs a spurious
		// "unknown agent" warning for the empty author.
		if event.Author == "" {
			event.Author = agentToRun.Name()
		}
		stampTimestamp(ictx, event)

		if event != nil && !event.LLMResponse.Partial {
			if event.NodeInfo != nil && event.NodeInfo.MessageAsOutput && event.LLMResponse.Content != nil {
				clone := *event
				clone.Output = nil
				event = &clone
			}
		}

		if pluginManager != nil {
			// Captured before the plugin runs: one that mutates the event in
			// place has already overwritten this field by the time the callback
			// returns.
			record := event.Actions.Compaction
			modifiedEvent, perr := pluginManager.RunOnEventCallback(ictx, event)
			if perr != nil {
				if !yield(nil, perr) {
					return
				}
				continue
			}
			event = fromPlugin(event, modifiedEvent, record)
			stampTimestamp(ictx, event) // a plugin may have rewritten the event in place
		}

		if !event.LLMResponse.Partial {
			if err := r.sessionService.AppendEvent(ictx, storedSession, event); err != nil {
				yield(nil, fmt.Errorf("failed to add event to session: %w", err))
				return
			}
		}

		if !yield(event, nil) {
			return
		}
	}

	// Compact once the invocation is done and every event it produced has been
	// persisted. Never mid-invocation: that is tail retention's job.
	//
	// compactOnce is idempotent because the deferred call also runs it.
	// Reaching it here means the consumer drained the stream, so a failure can
	// still be reported.
	if err := compactOnce(); err != nil {
		yield(nil, err)
		return
	}
}

// rootWorkflowName derives the persistence-namespacing name for the
// per-run node workflow. It must be stable across turns (so a paused HITL
// run can be resumed) and unique per agent within a session.
func rootWorkflowName(appName string, a agent.Agent) string {
	return appName + "/" + a.Name()
}

// newNodeInvocationContext builds the node path's InvocationContext,
// mirroring the agent path's wiring (parent map for transfer/tool
// resolution, resolved agent for the flow).
//
// The invocation ID is invocationID, the caller's (WithInvocationID), when
// it is not empty, else the one resolveInvocationID finds for msg. When
// either names an invocation whose original user message is stored, that
// message is the user content; otherwise msg is (adk-python
// workflow/_node_runner_utils.py, run_node_async). turnMessage still returns
// msg for the context.
func (r *Runner) newNodeInvocationContext(
	ctx context.Context,
	storedSession session.Session,
	agentToRun agent.Agent,
	msg *genai.Content,
	cfg agent.RunConfig,
	invocationID string,
	continuesPausedTask bool,
) agent.Context {
	ctx = parentmap.ToContext(ctx, r.parents)
	ctx = runconfig.ToContext(ctx, &runconfig.RunConfig{
		StreamingMode: runconfig.StreamingMode(cfg.StreamingMode),
		MaxLLMCalls:   runconfig.ResolveMaxLLMCalls(cfg.MaxLLMCalls),
		HTTPOptions:   cfg.HTTPOptions,
		Labels:        cfg.Labels,
		Resumable:     r.resumable,
		NodePath:      true,
	})
	ctx = r.withPluginManager(ctx)

	var artifacts agent.Artifacts
	if r.artifactService != nil {
		artifacts = &artifactinternal.Artifacts{
			Service:   r.artifactService,
			SessionID: storedSession.ID(),
			AppName:   storedSession.AppName(),
			UserID:    storedSession.UserID(),
		}
	}

	var memoryImpl agent.Memory
	if r.memoryService != nil {
		memoryImpl = &imemory.Memory{
			Service:   r.memoryService,
			SessionID: storedSession.ID(),
			UserID:    storedSession.UserID(),
			AppName:   storedSession.AppName(),
		}
	}

	if invocationID == "" {
		// Answers to calls from several invocations resume the first call's
		// invocation here. adk-python raises for an LlmAgent or Workflow root
		// in that case; adk-go accepts resume messages adk-python rejects, as it
		// does for unmatched responses, so runs that resume today keep working.
		invocationID, _ = resolveInvocationID(storedSession, msg)
	}
	userContent := msg
	// A message that joins a paused task only borrows that task's invocation
	// ID; it is the user's next turn, not a replay of the one that opened the
	// task (adk-python workflow/_node_runner_utils.py, continues_paused_task).
	if invocationID != "" && !continuesPausedTask {
		if stored := utils.FindUserMessageForInvocation(storedSession.Events(), invocationID); stored != nil {
			userContent = stored
			ctx = utils.WithRestoredTurn(ctx, msg, stored)
		}
	}
	ic := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		Artifacts:    artifacts,
		Memory:       memoryImpl,
		Session:      storedSession,
		Branch:       r.restoreBranchFromHistory(storedSession, agentToRun, invocationID),
		Agent:        agentToRun,
		UserContent:  userContent,
		RunConfig:    &cfg,
		InvocationID: invocationID,
	})
	resCtx := agent.NewContext(ic)
	return resCtx
}

// turnMessage returns the message the current node-path turn brought; see
// utils.TurnMessage.
func turnMessage(ctx agent.InvocationContext) *genai.Content {
	return utils.TurnMessage(ctx)
}

// buildResumeResponses maps msg's function responses to interruptID ->
// payload, keeping only those that answer a still-pending interrupt.
// Returns nil for a fresh turn (nothing answered). Go analog of
// adk-python _extract_resume_inputs.
//
// Pending = interrupts waiting in RunState PLUS any unanswered
// long-running call open in history. The latter matters when one turn
// emitted several long-running calls: RunState records only one as
// waiting, but the human may answer the others; matching open history
// calls lets each answer drive a resume until all are resolved.
func buildResumeResponses(msg *genai.Content, state *workflow.RunState, sess session.Session) map[string]any {
	if msg == nil {
		return nil
	}
	pending := map[string]struct{}{}
	if state != nil {
		for id := range waitingInterruptIDs(state) {
			pending[id] = struct{}{}
		}
	}
	for id := range openLongRunningCallIDs(sess) {
		pending[id] = struct{}{}
	}
	if len(pending) == 0 {
		return nil
	}

	var out map[string]any
	for _, fr := range utils.FunctionResponses(msg) {
		if fr == nil || fr.ID == "" {
			continue
		}
		if _, ok := pending[fr.ID]; !ok {
			continue
		}
		if out == nil {
			out = map[string]any{}
		}
		// Opaque payload; Workflow.Resume validates against any schema.
		out[fr.ID] = decodeResumeResponse(fr)
	}
	return out
}

// openLongRunningCallIDs returns the set of long-running tool call IDs in
// session history that do not yet have a matching FunctionResponse, i.e.
// the interrupts still awaiting a human answer.
func openLongRunningCallIDs(sess session.Session) map[string]struct{} {
	open := map[string]struct{}{}
	if sess == nil || sess.Events() == nil {
		return open
	}
	answered := map[string]struct{}{}
	for _, ev := range utils.ApplyRewinds(slices.Collect(sess.Events().All())) {
		for _, id := range ev.LongRunningToolIDs {
			open[id] = struct{}{}
		}
		for _, fr := range utils.FunctionResponses(ev.Content) {
			if fr != nil && fr.ID != "" {
				answered[fr.ID] = struct{}{}
			}
		}
	}
	for id := range answered {
		delete(open, id)
	}
	return open
}

// decodeResumeResponse extracts the user payload from a function
// response, accepting {"response": v}, {"payload": v}, or the raw map. A
// string under "response" is JSON-parsed when possible.
func decodeResumeResponse(fr *genai.FunctionResponse) any {
	if fr.Response == nil {
		return nil
	}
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

// waitingInterruptIDs returns the set of interrupt IDs for every node
// in state that is currently paused on a long-running interrupt.
func waitingInterruptIDs(state *workflow.RunState) map[string]struct{} {
	ids := map[string]struct{}{}
	for _, ns := range state.Nodes {
		if ns == nil || ns.Status != workflow.NodeWaiting {
			continue
		}
		for _, id := range ns.Interrupts {
			if id != "" {
				ids[id] = struct{}{}
			}
		}
	}
	return ids
}

// resolveInvocationID reuses the paused run's invocation ID when msg is a
// HITL resume (carries a function response), so the resume turn and the
// pause it answers share one ID and rehydration can scope to a single
// run. It returns the invocation of the first answered call found in
// history, or "" for a fresh turn or when no answered call is in history,
// letting the caller mint a fresh ID. spansInvocations reports that the
// answered calls belong to more than one invocation. Go analog of
// adk-python Runner._resolve_invocation_id_from_fr.
func resolveInvocationID(sess session.Session, msg *genai.Content) (id string, spansInvocations bool) {
	if sess == nil || msg == nil {
		return "", false
	}
	matched := false
	for _, fr := range utils.FunctionResponses(msg) {
		if fr == nil || fr.ID == "" {
			continue
		}
		ev := findEventByFunctionCallID(sess, fr.ID)
		if ev == nil {
			continue
		}
		if !matched {
			id, matched = ev.InvocationID, true
		} else if ev.InvocationID != id {
			spansInvocations = true
		}
	}
	return id, spansInvocations
}

// ErrUnresolvedFunctionResponse is returned by [Runner.Run] when the
// function responses of a message that resumes an invocation cannot be
// matched to it: a response names no function call of the session, the
// responses answer calls of more than one invocation, or, when the caller
// names the invocation with [WithInvocationID], the first response has no ID.
// adk-python raises a ValueError in the same cases (runners.py,
// _resolve_invocation_id and _resolve_invocation_id_from_fr). Match it with
// [errors.Is].
var ErrUnresolvedFunctionResponse = errors.New("cannot resolve the function responses to an invocation")

// resolveInvocationIDStrict returns the invocation whose function calls the
// responses with an ID in msg answer, searching the live events of sess (see
// utils.ApplyRewinds) newest first, or "" when msg has no such response. It
// returns an error wrapping [ErrUnresolvedFunctionResponse] when a response
// ID matches no function call or the responses answer calls of more than one
// invocation. Port of adk-python's Runner._resolve_invocation_id_from_fr with
// strict=True (runners.py).
func resolveInvocationIDStrict(sess session.Session, msg *genai.Content) (string, error) {
	pending := map[string]struct{}{}
	for _, fr := range utils.FunctionResponses(msg) {
		if fr != nil && fr.ID != "" {
			pending[fr.ID] = struct{}{}
		}
	}
	if len(pending) == 0 || sess == nil || sess.Events() == nil {
		return "", nil
	}
	invocations := map[string]struct{}{}
	for _, ev := range slices.Backward(utils.ApplyRewinds(slices.Collect(sess.Events().All()))) {
		for _, fc := range utils.FunctionCalls(utils.Content(ev)) {
			if _, ok := pending[fc.ID]; ok {
				invocations[ev.InvocationID] = struct{}{}
				delete(pending, fc.ID)
			}
		}
		if len(pending) == 0 {
			break
		}
	}
	if len(pending) > 0 {
		return "", fmt.Errorf("%w: Function call not found for function response ids: %v. Ensure each function response ID matches an existing function call in the session history",
			ErrUnresolvedFunctionResponse, slices.Sorted(maps.Keys(pending)))
	}
	if len(invocations) > 1 {
		return "", fmt.Errorf("%w: Function responses resolve to multiple invocations: %v. All function responses in a single message must belong to the same invocation",
			ErrUnresolvedFunctionResponse, slices.Sorted(maps.Keys(invocations)))
	}
	for id := range invocations {
		return id, nil
	}
	return "", nil
}

// resolveRequestedInvocationID returns the invocation a run continues when
// the caller names invocationID (empty for none) and msg may answer function
// calls: the invocation msg's function responses resolve to, which takes
// precedence over invocationID, or invocationID when msg has no function
// response. It returns an error wrapping [ErrUnresolvedFunctionResponse] when
// requireID is set and the first function response has no ID, or when
// resolveInvocationIDStrict fails. Port of adk-python's
// Runner._resolve_invocation_id (requireID set) and
// _resolve_invocation_id_from_fr with strict=True (runners.py).
func resolveRequestedInvocationID(sess session.Session, msg *genai.Content, invocationID string, requireID bool) (string, error) {
	responses := utils.FunctionResponses(msg)
	if len(responses) == 0 {
		return invocationID, nil
	}
	if requireID && (responses[0] == nil || responses[0].ID == "") {
		return "", fmt.Errorf("%w: Function response id is required to resume an invocation", ErrUnresolvedFunctionResponse)
	}
	resolved, err := resolveInvocationIDStrict(sess, msg)
	if err != nil {
		return "", err
	}
	if resolved == "" {
		return invocationID, nil
	}
	return resolved, nil
}

// findEventByFunctionCallID returns the most recent event whose content
// carries a FunctionCall with the given id, or nil. Go analog of
// adk-python functions.find_event_by_function_call_id (reverse scan).
func findEventByFunctionCallID(sess session.Session, id string) *session.Event {
	if sess == nil || sess.Events() == nil || id == "" {
		return nil
	}
	for _, ev := range slices.Backward(utils.ApplyRewinds(slices.Collect(sess.Events().All()))) {
		if ev == nil {
			continue
		}
		for _, fc := range utils.FunctionCalls(utils.Content(ev)) {
			if fc != nil && fc.ID == id {
				return ev
			}
		}
	}
	return nil
}

// stampEventBranchContext gives a user event that answers a function call
// the branch of the event that made the call, and its isolation scope when
// the user event has none. An answer to a request a node raised on a tool's
// branch (workflow.NodeTool) then stays on that branch, out of the calling
// agent's model context. Only calls of the current invocation are matched.
// Go analog of adk-python runners._stamp_event_branch_context.
func stampEventBranchContext(sess session.Session, invocationID string, event *session.Event) {
	responses := utils.FunctionResponses(event.Content)
	if sess == nil || len(responses) == 0 || responses[0] == nil || responses[0].ID == "" {
		return
	}
	id := responses[0].ID
	events := sess.Events()
	for i := events.Len() - 1; i >= 0; i-- {
		ev := events.At(i)
		if ev == nil || ev.InvocationID != invocationID {
			continue
		}
		for _, fc := range utils.FunctionCalls(utils.Content(ev)) {
			if fc == nil || fc.ID != id {
				continue
			}
			event.Branch = ev.Branch
			if event.IsolationScope == "" {
				event.IsolationScope = ev.IsolationScope
			}
			return
		}
	}
}
