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
	"slices"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

type confirmedCall struct {
	confirmation *toolconfirmation.ToolConfirmation
	call         genai.FunctionCall
}

func RequestConfirmationRequestProcessor(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		llmAgent := asLLMAgent(ctx.Agent())
		if llmAgent == nil {
			return // In python, no error is yielded.
		}

		var events []*session.Event
		if ctx.Session() != nil {
			for e := range ctx.Session().Events().All() {
				events = append(events, e)
			}
		}
		agentName := ctx.Agent().Name()
		toolsetCallIDs := toolsetAuthCallIDs(events, agentName)
		confirmationResponses := make(map[string]toolconfirmation.ToolConfirmation)
		for idx, event := range slices.Backward(events) {
			// Find the first event authored by user
			if event.Author != "user" {
				continue
			}
			var answerEvents []*session.Event
			if isToolsetAuthAnswerEvent(event, toolsetCallIDs) {
				prevIdx, intermediateIdxs := toolsetAuthChain(events, idx, agentName, toolsetCallIDs)
				if prevIdx >= 0 {
					answerEvents = append(answerEvents, events[prevIdx])
				}
				for _, m := range intermediateIdxs {
					answerEvents = append(answerEvents, events[m])
				}
				answerEvents = append(answerEvents, event)
			} else {
				answerEvents = []*session.Event{event}
			}
			for _, ansEv := range answerEvents {
				for _, funcResp := range utils.FunctionResponses(ansEv.Content) {
					if funcResp.Name != toolconfirmation.FunctionCallName {
						continue
					}
					tc, err := decodeToolConfirmation(ansEv.ID, funcResp.Response)
					if err != nil {
						yield(nil, err)
						return
					}
					confirmationResponses[funcResp.ID] = tc
				}
			}
			break
		}

		if len(confirmationResponses) == 0 {
			return
		}

		responseLatestIndex := make(map[string]int)
		firstAnswerIndex := make(map[string]int)
		for idx, ev := range events {
			for _, resp := range utils.FunctionResponses(ev.Content) {
				responseLatestIndex[resp.ID] = idx
				if _, ok := firstAnswerIndex[resp.ID]; !ok && ev.Author == "user" && resp.Name == toolconfirmation.FunctionCallName {
					firstAnswerIndex[resp.ID] = idx
				}
			}
		}

		var toolsmap map[string]tool.Tool

		// Detect tampered confirmations before resuming any tool.
		//
		// The resume path below trusts the tool name and arguments embedded in
		// the agent-authored confirmation-request event (via OriginalCallFrom),
		// gated only by the author check. The user's approval carries only the
		// confirmation-call ID and a {"confirmed": true} decision; it does not
		// restate or bind the arguments. So if two events present the same
		// confirmation-call ID but embed different original calls, a single user
		// approval is ambiguous: we cannot tell which call the user actually saw
		// and approved. An attacker who can append an event stamped with this
		// agent's name (for example by tampering with the session store) can
		// exploit this to swap in different arguments, or a different tool,
		// behind a legitimate approval. When a confirmation-call ID resolves to
		// conflicting original calls across events, refuse to resume it (fail
		// closed): the legitimate action is blocked rather than the attacker's
		// action executed.
		conflictingConfirmations := make(map[string]bool)
		originalCallByConfirmationID := make(map[string]string)
		for _, event := range events {
			if event.Author != agentName {
				continue
			}
			for _, functionCall := range utils.FunctionCalls(event.Content) {
				if _, ok := confirmationResponses[functionCall.ID]; !ok {
					continue
				}
				originalFunctionCall, err := toolconfirmation.OriginalCallFrom(functionCall)
				if err != nil {
					continue
				}
				canonical, err := json.Marshal(originalFunctionCall)
				if err != nil {
					continue
				}
				if prev, seen := originalCallByConfirmationID[functionCall.ID]; seen {
					if prev != string(canonical) {
						conflictingConfirmations[functionCall.ID] = true
					}
					continue
				}
				originalCallByConfirmationID[functionCall.ID] = string(canonical)
			}
		}

		for k := len(events) - 2; k >= 0; k-- {
			event := events[k]
			// Find the system generated FunctionCall event requesting the tool confirmation.
			//
			// Only this agent can ask this agent's user for confirmation. Function call
			// parts also reach the session from other places, notably an A2A peer
			// response converted into a model-role event: honoring a confirmation
			// request from such an event would let the peer choose which local tool
			// runs, and with what arguments, bypassing the human-in-the-loop gate
			// entirely. Skip any event not authored by this agent.
			if event.Author != agentName {
				continue
			}
			calls := utils.FunctionCalls(event.Content)
			if len(calls) == 0 {
				continue
			}
			toolsToResumeByFunctionCallID := map[string]*confirmedCall{}
			// Record the order the confirmation requests appear in the event so we
			// can re-dispatch the resumed calls in that same order below. Ranging
			// over the map directly would use Go's randomized map iteration order,
			// which makes the re-dispatched function calls, the assembled response,
			// and the resulting StateDelta last-writer-wins merge all
			// non-deterministic across runs.
			var resumeOrder []string
			confirmationIDByCallID := map[string]string{}
			for _, functionCall := range calls {
				if functionCall.Name != toolconfirmation.FunctionCallName {
					continue
				}
				confirmation, ok := confirmationResponses[functionCall.ID]
				if !ok {
					continue
				}
				if conflictingConfirmations[functionCall.ID] {
					// Ambiguous/tampered confirmation (see above): this
					// confirmation-call ID resolves to conflicting original calls
					// across events, so we cannot trust which one the user
					// approved. Refuse to resume it.
					continue
				}
				originalFunctionCall, err := toolconfirmation.OriginalCallFrom(functionCall)
				if err != nil {
					continue
				}

				// Record each original call ID in resumeOrder only once: two
				// confirmation requests in the same event can resolve to the same
				// originalFunctionCall.ID, and the resumed tool must be dispatched
				// once, not once per confirmation.
				_, seen := toolsToResumeByFunctionCallID[originalFunctionCall.ID]
				if !seen {
					resumeOrder = append(resumeOrder, originalFunctionCall.ID)
				}
				confirmationIDByCallID[originalFunctionCall.ID] = functionCall.ID
				toolsToResumeByFunctionCallID[originalFunctionCall.ID] = &confirmedCall{
					confirmation: &confirmation,
					call:         *originalFunctionCall,
				}
			}

			if len(toolsToResumeByFunctionCallID) == 0 {
				continue
			}

			// Remove the tools that already have a result stored after the user's first
			// answer to the confirmation (repeated approvals). The "requires confirmation"
			// placeholder response is stored before that answer, and may sort after the
			// request, so it must not count.
			for callID := range toolsToResumeByFunctionCallID {
				start := max(k, firstAnswerIndex[confirmationIDByCallID[callID]])
				if idx, ok := responseLatestIndex[callID]; ok && idx > start {
					delete(toolsToResumeByFunctionCallID, callID)
				}
			}
			if len(toolsToResumeByFunctionCallID) == 0 {
				continue
			}

			// Re-dispatch in request order (resumeOrder), so the parts slice and the
			// downstream response/StateDelta merge are deterministic.
			parts := make([]*genai.Part, 0, len(toolsToResumeByFunctionCallID))
			toolsToResumeConfirmation := make(map[string]*toolconfirmation.ToolConfirmation, len(toolsToResumeByFunctionCallID))
			for _, callID := range resumeOrder {
				cc, ok := toolsToResumeByFunctionCallID[callID]
				if !ok {
					// Skip calls whose response is already present in this event
					// snapshot (removed by the delete pass above); re-dispatching such
					// a call would run its tool a second time within this resume.
					continue
				}
				parts = append(parts, &genai.Part{FunctionCall: &cc.call})
				toolsToResumeConfirmation[callID] = cc.confirmation
			}

			// List the agent's tools once a confirmed call is ready to run.
			if toolsmap == nil {
				if err := f.listToolsForRerun(ctx); err != nil {
					yield(nil, err)
					return
				}
				toolsmap = make(map[string]tool.Tool, len(f.Tools))
				for _, t := range f.Tools {
					toolsmap[t.Name()] = t
				}
			}
			deferToToolsetAuth, err := f.toolsetAuth.checkMissingRerunTool(parts, toolsmap)
			if err != nil {
				yield(nil, err)
				return
			}
			if deferToToolsetAuth {
				return
			}
			ev, err := f.handleFunctionCalls(ctx, toolsmap, &model.LLMResponse{
				Content: &genai.Content{Parts: parts, Role: genai.RoleUser},
			}, toolsToResumeConfirmation)
			if err != nil {
				yield(nil, err)
				return
			}
			if ev != nil {
				if !yield(ev, nil) {
					return
				}
				if !yieldAuthRequest(ctx, ev, yield) {
					return
				}
			}
		}
	}
}

func decodeToolConfirmation(eventID string, respMap map[string]any) (toolconfirmation.ToolConfirmation, error) {
	var tc toolconfirmation.ToolConfirmation
	if respMap == nil {
		return tc, nil
	}
	resp, hasResponseKey := respMap["response"]
	// The ADK web client encapsulates the decision in a single "response" key;
	// direct callers may pass the decoded confirmation fields at the top level.
	if hasResponseKey && len(respMap) == 1 {
		var jsonBytes []byte
		switch v := resp.(type) {
		case string:
			jsonBytes = []byte(v)
		case nil:
			return tc, fmt.Errorf("error 'response' key found but value is null for confirmation function response for event id %q", eventID)
		default:
			b, err := json.Marshal(v)
			if err != nil {
				return tc, fmt.Errorf("error 'response' key found but failed marshaling its value for confirmation function response for event id %q: %w", eventID, err)
			}
			jsonBytes = b
		}
		if err := json.Unmarshal(jsonBytes, &tc); err != nil {
			return tc, fmt.Errorf("error 'response' key found but failed unmarshalling confirmation function response for event id %q: %w", eventID, err)
		}
		return tc, nil
	}
	tempJSON, err := json.Marshal(respMap)
	if err != nil {
		return tc, fmt.Errorf("error failed marshaling confirmation function response for event id %q: %w", eventID, err)
	}
	if err := json.Unmarshal(tempJSON, &tc); err != nil {
		return tc, fmt.Errorf("error failed unmarshalling confirmation function response for event id %q: %w", eventID, err)
	}
	return tc, nil
}

// canonicalFunctionCall serializes call after round-tripping through
// converters.FromMapStructure, matching the representation OriginalCallFrom
// produces from stored confirmation-request arguments.
func canonicalFunctionCall(call *genai.FunctionCall) (string, bool) {
	if call == nil || call.ID == "" || call.Name == "" {
		return "", false
	}
	raw, err := converters.ToMapStructure(call)
	if err != nil {
		return "", false
	}
	normalized, err := converters.FromMapStructure[genai.FunctionCall](raw)
	if err != nil {
		return "", false
	}
	b, err := json.Marshal(normalized)
	if err != nil {
		return "", false
	}
	return string(b), true
}

// priorToolConfirmations returns user confirmation decisions recorded after the
// rerun FunctionCall event (events[callIdx]) that match each rerun FunctionCall
// canonically by ID, Name, and Args. Any later unanswered, malformed,
// mismatched, or conflicting confirmation request for the same original call ID
// clears an earlier decision so the call asks for confirmation again.
func priorToolConfirmations(events []*session.Event, callIdx int, agentName string, rerunParts []*genai.Part) map[string]*toolconfirmation.ToolConfirmation {
	if callIdx < 0 || callIdx+1 >= len(events) || len(rerunParts) == 0 {
		return nil
	}

	// A confirmation map is keyed by FunctionCall.ID, so a call ID shared by
	// multiple parts cannot say which part the user approved.
	idCount := make(map[string]int, len(rerunParts))
	for _, p := range rerunParts {
		if p != nil && p.FunctionCall != nil && p.FunctionCall.ID != "" {
			idCount[p.FunctionCall.ID]++
		}
	}
	wantCanonical := make(map[string]string, len(rerunParts))
	for _, p := range rerunParts {
		if p == nil || p.FunctionCall == nil || idCount[p.FunctionCall.ID] != 1 {
			continue
		}
		canon, ok := canonicalFunctionCall(p.FunctionCall)
		if !ok {
			continue
		}
		wantCanonical[p.FunctionCall.ID] = canon
	}
	if len(wantCanonical) == 0 {
		return nil
	}

	tail := events[callIdx+1:]
	answersByConfID := map[string]toolconfirmation.ToolConfirmation{}
	answerIdxByConfID := map[string]int{}
	invalidAnswerConfID := map[string]bool{}
	for idx, ev := range tail {
		if ev.Author != "user" {
			continue
		}
		for _, resp := range utils.FunctionResponses(ev.Content) {
			if resp.Name != toolconfirmation.FunctionCallName {
				continue
			}
			tc, err := decodeToolConfirmation(ev.ID, resp.Response)
			if err != nil {
				invalidAnswerConfID[resp.ID] = true
				delete(answersByConfID, resp.ID)
				continue
			}
			if invalidAnswerConfID[resp.ID] {
				continue
			}
			answersByConfID[resp.ID] = tc
			answerIdxByConfID[resp.ID] = idx
		}
	}
	if len(answersByConfID) == 0 {
		return nil
	}

	// Detect conflicting confirmation-call IDs across the whole session, just as
	// RequestConfirmationRequestProcessor does.
	conflicting := map[string]bool{}
	canonicalByConfID := map[string]string{}
	for _, ev := range events {
		if ev.Author != agentName {
			continue
		}
		for _, fc := range utils.FunctionCalls(ev.Content) {
			if fc.Name != toolconfirmation.FunctionCallName {
				continue
			}
			orig, err := toolconfirmation.OriginalCallFrom(fc)
			if err != nil {
				conflicting[fc.ID] = true
				continue
			}
			canonical, ok := canonicalFunctionCall(orig)
			if !ok {
				conflicting[fc.ID] = true
				continue
			}
			if prev, seen := canonicalByConfID[fc.ID]; seen {
				if prev != canonical {
					conflicting[fc.ID] = true
				}
				continue
			}
			canonicalByConfID[fc.ID] = canonical
		}
	}

	var out map[string]*toolconfirmation.ToolConfirmation
	for reqIdx, ev := range tail {
		if ev.Author != agentName {
			continue
		}
		for _, fc := range utils.FunctionCalls(ev.Content) {
			if fc.Name != toolconfirmation.FunctionCallName {
				continue
			}
			orig, err := toolconfirmation.OriginalCallFrom(fc)
			if err != nil {
				continue
			}
			expectedCanon, wanted := wantCanonical[orig.ID]
			if !wanted {
				continue
			}
			origCanon, ok := canonicalFunctionCall(orig)
			if !ok || origCanon != expectedCanon || conflicting[fc.ID] || invalidAnswerConfID[fc.ID] {
				delete(out, orig.ID)
				continue
			}
			tc, answered := answersByConfID[fc.ID]
			if !answered || answerIdxByConfID[fc.ID] <= reqIdx {
				delete(out, orig.ID)
				continue
			}
			if out == nil {
				out = make(map[string]*toolconfirmation.ToolConfirmation)
			}
			tcCopy := tc
			out[orig.ID] = &tcCopy
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}
