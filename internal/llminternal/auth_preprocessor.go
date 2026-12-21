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

package llminternal

import (
	"fmt"
	"iter"
	"maps"
	"slices"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/authhandler"
	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolauth"
)

// authPreprocessor stores the user's answers to adk_request_credential calls
// and runs the tool calls that asked for those credentials again, as
// adk-python's auth_preprocessor does.
func authPreprocessor(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		if asLLMAgent(ctx.Agent()) == nil || ctx.Session() == nil {
			return
		}
		var events []*session.Event
		for ev := range ctx.Session().Events().All() {
			if utils.EventBelongsToBranch(ctx.Branch(), ev.Branch) {
				events = append(events, ev)
			}
		}
		agentName := ctx.Agent().Name()
		answers, orderedIDs := credentialAnswers(events, agentName)
		if len(answers) == 0 {
			return
		}
		requests, err := issuedCredentialRequests(events, agentName, answers)
		if err != nil {
			yield(nil, err)
			return
		}
		dropResumedRequests(events, agentName, requests)
		// Store the answer in session state directly rather than through an
		// event so it is never persisted or streamed.
		authorized, err := storeCredentialAnswers(ctx.Session().State(), requests, answers, orderedIDs)
		if err != nil {
			yield(nil, err)
			return
		}
		resume := toolCallsToResume(events, agentName, requests, authorized)
		callIdx, parts := partsToRerun(events, agentName, resume)
		if len(parts) == 0 {
			return
		}
		if err := f.listToolsForRerun(ctx); err != nil {
			yield(nil, err)
			return
		}
		tools := make(map[string]tool.Tool, len(f.Tools))
		for _, t := range f.Tools {
			tools[t.Name()] = t
		}
		deferToToolsetAuth, err := f.toolsetAuth.checkMissingRerunTool(parts, tools)
		if err != nil {
			yield(nil, err)
			return
		}
		if deferToToolsetAuth {
			return
		}
		callContent := &genai.Content{Parts: parts, Role: genai.RoleModel}
		ev, err := f.handleFunctionCalls(ctx, tools, &model.LLMResponse{
			Content: callContent,
		}, priorToolConfirmations(events, callIdx, agentName, parts))
		if err != nil {
			yield(nil, err)
			return
		}
		if ev != nil {
			callEvent := &session.Event{LLMResponse: model.LLMResponse{Content: callContent}}
			toolConfirmationEvent := generateRequestConfirmationEvent(ctx, callEvent, ev)
			if !yield(ev, nil) {
				return
			}
			// A tool that runs again can ask for another credential or for user
			// confirmation. Its response comes first, so a client that stops at
			// the request still keeps the response and the state the tool wrote,
			// such as a credential it was just given.
			if !yieldAuthRequest(ctx, ev, yield) {
				return
			}
			if toolConfirmationEvent != nil {
				if !yield(toolConfirmationEvent, nil) {
					return
				}
			}
		}
	}
}

// credentialAnswers returns the answers to adk_request_credential calls by
// call ID and their application order when the latest event with content is
// the user's. Any later event means the answers were already handled earlier
// in the invocation. When the latest user turn answered toolset sign-in
// requests for agentName, answers from any intermediate toolset sign-in turns
// and non-toolset credential answers from the immediately preceding user turn
// are included in chronological order so newer answers win on key collisions.
func credentialAnswers(events []*session.Event, agentName string) (map[string]map[string]any, []string) {
	for idx, ev := range slices.Backward(events) {
		if ev.Content == nil {
			continue
		}
		if ev.Author != "user" {
			return nil, nil
		}
		latest := map[string]map[string]any{}
		for _, resp := range utils.FunctionResponses(ev.Content) {
			if resp.Name == toolauth.RequestCredentialFunctionCallName {
				latest[resp.ID] = resp.Response
			}
		}
		if len(latest) == 0 {
			return nil, nil
		}
		toolsetCallIDs := toolsetAuthCallIDs(events, agentName)
		if !isToolsetAuthAnswerEvent(ev, toolsetCallIDs) {
			return latest, slices.Sorted(maps.Keys(latest))
		}
		prevIdx, intermediateIdxs := toolsetAuthChain(events, idx, agentName, toolsetCallIDs)
		answers := map[string]map[string]any{}
		var rawOrder []string
		collect := func(content *genai.Content, skipToolset bool) {
			var ids []string
			perEvent := map[string]map[string]any{}
			for _, resp := range utils.FunctionResponses(content) {
				if resp.Name != toolauth.RequestCredentialFunctionCallName {
					continue
				}
				if skipToolset && toolsetCallIDs[resp.ID] {
					continue
				}
				perEvent[resp.ID] = resp.Response
			}
			for _, id := range slices.Sorted(maps.Keys(perEvent)) {
				answers[id] = perEvent[id]
				ids = append(ids, id)
			}
			rawOrder = append(rawOrder, ids...)
		}
		if prevIdx >= 0 {
			collect(events[prevIdx].Content, true)
		}
		for _, m := range intermediateIdxs {
			collect(events[m].Content, false)
		}
		collect(ev.Content, false)
		// Keep each call ID at its latest position so newer turns override
		// older ones if two answers share a credential key.
		seen := make(map[string]bool, len(answers))
		orderedIDs := make([]string, 0, len(answers))
		for _, id := range slices.Backward(rawOrder) {
			if seen[id] {
				continue
			}
			seen[id] = true
			orderedIDs = append(orderedIDs, id)
		}
		slices.Reverse(orderedIDs)
		return answers, orderedIDs
	}
	return nil, nil
}

// issuedCredentialRequests returns, by call ID, the arguments of the
// adk_request_credential calls agentName made that answers replies to. A
// request from anyone else, such as a remote agent whose events reached this
// session, is not this agent's to resume.
func issuedCredentialRequests(events []*session.Event, agentName string, answers map[string]map[string]any) (map[string]*toolauth.ToolArguments, error) {
	requests := map[string]*toolauth.ToolArguments{}
	for _, ev := range events {
		if ev.Author != agentName {
			continue
		}
		for _, call := range utils.FunctionCalls(ev.Content) {
			if _, ok := answers[call.ID]; !ok || call.Name != toolauth.RequestCredentialFunctionCallName {
				continue
			}
			args, err := converters.FromMapStructure[toolauth.ToolArguments](call.Args)
			if err != nil {
				return nil, fmt.Errorf("read %s call %q: %w", call.Name, call.ID, err)
			}
			requests[call.ID] = args
		}
	}
	return requests, nil
}

// dropResumedRequests deletes from requests the ones an earlier answer already
// resumed: agentName responded to the call a request names after the first
// answer to the request. Answering such a request again then neither stores a
// credential nor runs the tool. adk-python resumes the call again, which
// redeems a code twice and repeats the tool's side effects. A request whose
// first answer failed before the tool ran stays open, and so does one whose
// call only another party answered.
func dropResumedRequests(events []*session.Event, agentName string, requests map[string]*toolauth.ToolArguments) {
	firstAnswer := map[string]int{}
	for i, ev := range events {
		for _, resp := range utils.FunctionResponses(ev.Content) {
			if _, seen := firstAnswer[resp.ID]; !seen {
				firstAnswer[resp.ID] = i
			}
		}
	}
	for id, req := range requests {
		for _, ev := range events[firstAnswer[id]+1:] {
			if ev.Author == agentName && slices.ContainsFunc(utils.FunctionResponses(ev.Content), func(r *genai.FunctionResponse) bool { return r.ID == req.FunctionCallID }) {
				delete(requests, id)
				break
			}
		}
	}
}

// storeCredentialAnswers stores each answer to a request in requests in
// orderedIDs order and returns the credential keys it stored.
func storeCredentialAnswers(state session.State, requests map[string]*toolauth.ToolArguments, answers map[string]map[string]any, orderedIDs []string) (map[string]bool, error) {
	authorized := map[string]bool{}
	for _, id := range orderedIDs {
		req, ok := requests[id]
		if !ok {
			continue
		}
		key, err := authhandler.StoreAuthResponse(state, &req.AuthConfig, answers[id])
		if err != nil {
			return nil, fmt.Errorf("store answer to %s call %q: %w", toolauth.RequestCredentialFunctionCallName, id, err)
		}
		authorized[key] = true
	}
	return authorized, nil
}

// toolCallsToResume returns the IDs of the tool calls to run again: the ones
// the answered requests name (excluding toolset credential requests, whose IDs
// start with toolsetAuthIDPrefix and correspond to no tool call), and the ones
// that asked for a credential the answers provided in the same tool response
// as a named call, since only the first call per credential key was named.
//
// A call is resumed only while its latest record still asks: this agent's
// latest response for it lists a credential request, or, with no such response
// stored after it, this agent's pausing request names it. A call that never
// asked, or ran to an answer after it asked, has nothing to resume. The REST
// server accepts a new session's events from the client, tool calls in this
// agent's name included, but neither adk_request_credential calls nor the
// credential requests a tool records.
func toolCallsToResume(events []*session.Event, agentName string, requests map[string]*toolauth.ToolArguments, authorized map[string]bool) map[string]bool {
	named := map[string]bool{}
	for _, req := range requests {
		if strings.HasPrefix(req.FunctionCallID, toolsetAuthIDPrefix) {
			continue
		}
		named[req.FunctionCallID] = true
	}
	resume := maps.Clone(named)
	asking := map[string]bool{}
	for _, ev := range events {
		if ev.Author != agentName {
			continue
		}
		for _, call := range utils.FunctionCalls(ev.Content) {
			if req, ok := requests[call.ID]; ok && slices.Contains(ev.LongRunningToolIDs, call.ID) {
				asking[req.FunctionCallID] = true
			}
		}
		pending := ev.Actions.RequestedAuthConfigs
		for _, resp := range utils.FunctionResponses(ev.Content) {
			_, asked := pending[resp.ID]
			asking[resp.ID] = asked
		}
		if !slices.ContainsFunc(slices.Collect(maps.Keys(pending)), func(id string) bool { return named[id] }) {
			continue
		}
		for id, cfg := range pending {
			if !strings.HasPrefix(id, toolsetAuthIDPrefix) && authorized[cfg.CredentialKey] {
				resume[id] = true
			}
		}
	}
	maps.DeleteFunc(resume, func(id string, _ bool) bool { return !asking[id] })
	return resume
}

// partsToRerun returns the event index and function-call parts in resume from
// the latest event with any of them, when agentName made that event. Keeping
// the original part preserves any ThoughtSignature on it when a resumed call
// raises a confirmation request.
func partsToRerun(events []*session.Event, agentName string, resume map[string]bool) (int, []*genai.Part) {
	// The last event is the user's answer.
	for i := len(events) - 2; i >= 0; i-- {
		ev := events[i]
		if ev.Content == nil {
			continue
		}
		if !slices.ContainsFunc(ev.Content.Parts, func(p *genai.Part) bool {
			return p != nil && p.FunctionCall != nil && resume[p.FunctionCall.ID]
		}) {
			continue
		}
		if ev.Author != agentName {
			continue
		}
		var out []*genai.Part
		for _, p := range ev.Content.Parts {
			if p != nil && p.FunctionCall != nil && resume[p.FunctionCall.ID] {
				out = append(out, p)
			}
		}
		return i, out
	}
	return -1, nil
}
