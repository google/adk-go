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
	"log"
	"maps"
	"slices"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/compactionctx"
	"google.golang.org/adk/v2/internal/compactioninternal"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

// ContentRequestProcessor populates the LLMRequest's Contents based on
// the InvocationContext that includes the previous events.
func ContentsRequestProcessor(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		// TODO: implement (adk-python src/google/adk/flows/llm_flows/contents.py) - extract function call results, etc.
		llmAgent := asLLMAgent(ctx.Agent())
		if llmAgent == nil {
			// Do nothing.
			return // In python, no error is yielded.
		}
		state := llmAgent.internal()
		name := ctx.Agent().Name()
		// Two questions, deliberately answered from different sources.
		//
		// Whether to hide history follows the placement — a mode this invocation
		// bound to THIS agent — or an explicit IncludeContentsNone, which hides
		// it with or without one. An agent that merely declares
		// single_turn keeps the conversation when it is run without one, which
		// in practice means a child a composite agent runs directly rather than
		// through the node wrapper. Reaching it through the wrapper does not
		// count: the wrapper binds the mode it resolved, declaration included.
		// The placement also loses to an explicit IncludeContents: asking
		// for history beats being placed somewhere that hides it, as in
		// adk-python, where _llm_agent_wrapper.py gates the same override on
		// include_contents being absent from model_fields_set.
		//
		// How to shape the turn also honors the declaration, since the
		// single-turn nudge describes the agent rather than its placement.
		boundMode, bound := BoundMode(ctx, name, state)
		// Only "default" opts out of the placement. Testing for "" instead
		// would let any unrecognized value opt out too, and IncludeContents is
		// an unvalidated string, so a typo — "None", "defualt" //nolint:misspell — would hand a
		// one-shot node the whole transcript. The merge base forced "none" here
		// and so could not be misconfigured this way.
		placementHidesHistory := bound && boundMode == ModeSingleTurn &&
			state.IncludeContents != IncludeContentsDefault
		fn := buildContentsDefault // anything but "none", unless the placement hides it.
		if state.IncludeContents == IncludeContentsNone || placementHidesHistory {
			fn = buildContentsCurrentTurnContextOnly
		}
		isSingleTurn := ModeFor(ctx, name, state) == ModeSingleTurn

		// A compaction record instructs prompt assembly to drop a span of
		// history and substitute content in its place. EventActions is
		// writable by tool code, and the REST create-session body maps it
		// verbatim onto the stored event, so honoring any record found in a
		// session would be an erase-and-inject primitive that works even for an
		// application that never enabled compaction. Records are therefore only
		// honored when this run actually has compaction configured.
		compactionEnabled := compactionctx.FromContext(ctx).Configured()

		var events []*session.Event
		if ctx.Session() != nil {
			for e := range ctx.Session().Events().All() {
				if !compactionEnabled && e.Actions.Compaction != nil {
					continue
				}
				events = append(events, e)
			}
		}
		contents, err := fn(ctx.Agent().Name(), ctx.Branch(), ctx.IsolationScope(), events, isSingleTurn, ctx.UserContent())
		if err != nil {
			yield(nil, err)
			return
		}
		req.Contents = append(req.Contents, contents...)
		// A request that ends on a model turn is sent as built. The Gemini
		// model (and Apigee, which delegates to it) appends a user
		// continuation turn itself (model/gemini, maybeAppendUserContent), as
		// adk-python does only inside its own model classes
		// (models/base_llm.py _maybe_append_user_content), so plugins and other
		// models see the contents ADK built.
	}
}

// buildContentsDefault returns the contents for the LLM request by applying
// filtering, rearrangement, and content processing to the given events.
func buildContentsDefault(agentName, invocationBranch, isolationScope string, events []*session.Event, isSingleTurn bool, userContent *genai.Content) ([]*genai.Content, error) {
	return buildContentsDefaultWithCallSource(agentName, invocationBranch, isolationScope, events, events, isSingleTurn, userContent)
}

func buildContentsDefaultWithCallSource(agentName, invocationBranch, isolationScope string, events, allEvents []*session.Event, isSingleTurn bool, userContent *genai.Content) ([]*genai.Content, error) {
	// parse the events, leaving the contents and the function calls and responses from the current agent.
	var filtered []*session.Event
	callIDs := functionCallIDs(allEvents)
	// visible reports whether the agent sees ev at all: it has content (or a
	// transcription or compaction summary), and it is on the agent's branch,
	// not on a tool sub-branch below it, in its isolation scope, and not
	// excluded.
	visible := func(ev *session.Event) bool {
		// Skip events without content or generated neither by user nor
		// by model, UNLESS they have transcriptions.
		//
		// Compaction events are exempt: they carry their summary on
		// Actions.Compaction rather than on Content, and compaction.Apply
		// below expands them into content.
		if isEmptyEvent(ev) {
			// TODO: log a bad event with content but no Role is skipped
			// Note: python checks here if content.Parts[0] is an empty string and skip if so.
			// But unlike python that distinguishes None vs empty string, two cases are indistinguishable in Go.
			return false
		}
		// TODO: can we use a richer type for branch (e.g. []string) instead of using string prefix test?
		return eventBelongsToBranch(invocationBranch, ev) &&
			!isToolSubBranchEvent(invocationBranch, ev, agentName, callIDs) &&
			// Unlike branch (where empty is universally visible), isolation
			// scope is an exact match: a scoped agent sees only its own scope,
			// an unscoped agent sees only unscoped events.
			ev.IsolationScope == isolationScope &&
			!shouldExcludeEvent(ev)
	}
	// The author of the latest visible call with each id, filled in as the
	// events are read so a response pairs with the call before it. When events
	// is a suffix of allEvents, as for the compaction token estimate, the calls
	// before the suffix are recorded first, so a response in the suffix pairs
	// the same way it does when the whole session is built.
	callAuthors := make(map[string]string)
	// The ids of the visible calls before the suffix, so a response in the
	// suffix to one of them is not taken for an orphan.
	callsBefore := make(map[string]struct{})
	if len(events) > 0 {
		if start := suffixStart(allEvents, events[0]); start > 0 {
			for _, ev := range allEvents[:start] {
				if visible(ev) {
					recordCallAuthors(callAuthors, ev)
					addCallIDs(callsBefore, ev)
				}
			}
		}
	}
	for _, ev := range events {
		if !visible(ev) {
			continue
		}
		// A function response to a call another agent made is that agent's
		// exchange, so it is presented as context like the call itself, as in
		// adk-python's _get_contents. Left as a raw response, its call is
		// missing from this agent's history. Unlike adk-python, which keeps the
		// last author seen for an id anywhere in the history, a response pairs
		// with the latest visible call before it, so a later call that reuses
		// the id does not turn the agent's own finished exchange into context.
		foreign := isOtherAgentReply(agentName, ev) || answersOtherAgentCall(agentName, ev, callAuthors)
		recordCallAuthors(callAuthors, ev)
		if foreign && !compactioninternal.HasUsableSummary(ev) {
			// ConvertForeignEvent returns nil to signal the foreign event
			// should be dropped (e.g. a thought-only turn).
			if converted := ConvertForeignEvent(ev); converted != nil {
				filtered = append(filtered, converted)
			}
		} else {
			filtered = append(filtered, ev)
		}
	}

	// Replace each compaction summary with the events it covers, so a long
	// session is presented to the model as summaries plus recent raw turns.
	//
	// A no-op when the session holds no compaction events. Records only reach
	// here when compaction is configured for the run: ContentsRequestProcessor
	// drops them at collection otherwise.
	filtered = compactioninternal.Apply(filtered)

	// Aggregate transcription events (convert to text parts on the fly)
	var processedEvents []*session.Event
	var accumulatedInputTranscription string
	var accumulatedOutputTranscription string

	for i, ev := range filtered {
		content := utils.Content(ev)
		if content == nil || len(content.Parts) == 0 {
			if ev.LLMResponse.InputTranscription != nil && ev.LLMResponse.InputTranscription.Text != "" {
				accumulatedInputTranscription += ev.LLMResponse.InputTranscription.Text
				if i != len(filtered)-1 &&
					filtered[i+1].LLMResponse.InputTranscription != nil &&
					filtered[i+1].LLMResponse.InputTranscription.Text != "" {
					continue
				}
				// Create a new event with content
				newEv := cloneEvent(ev)
				newEv.LLMResponse.InputTranscription = nil
				newEv.LLMResponse.Content = &genai.Content{
					Role:  genai.RoleUser,
					Parts: []*genai.Part{{Text: accumulatedInputTranscription}},
				}
				ev = newEv
				accumulatedInputTranscription = ""
			} else if ev.LLMResponse.OutputTranscription != nil && ev.LLMResponse.OutputTranscription.Text != "" {
				accumulatedOutputTranscription += ev.LLMResponse.OutputTranscription.Text
				if i != len(filtered)-1 &&
					filtered[i+1].LLMResponse.OutputTranscription != nil &&
					filtered[i+1].LLMResponse.OutputTranscription.Text != "" {
					continue
				}
				// Create a new event with content
				newEv := cloneEvent(ev)
				newEv.LLMResponse.OutputTranscription = nil
				newEv.LLMResponse.Content = &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: accumulatedOutputTranscription}},
				}
				ev = newEv
				accumulatedOutputTranscription = ""
			}
		}
		processedEvents = append(processedEvents, ev)
	}
	filtered = processedEvents

	filtered, orphanRemnants := dropOrphanedFunctionResponses(filtered, callsBefore)

	//  src/google/adk/flows/llm_flows/contents.py
	// 	 - _rearrange_events_for_async_function_response
	filtered, err := rearrangeEventsForLatestFunctionResponse(filtered, orphanRemnants)
	if err != nil {
		return nil, err
	}
	//   - _rearrange_events_for_async_function_responses_in_history
	filtered, err = rearrangeEventsForFunctionResponsesInHistory(filtered)
	if err != nil {
		return nil, err
	}
	// Runs after both rearrangements: dropping a trailing unanswered call
	// first would leave a function response as the last event and let
	// rearrangeEventsForLatestFunctionResponse discard the turns between it
	// and its call.
	filtered = dropOrphanedFunctionCalls(filtered)

	var contents []*genai.Content
	for _, ev := range filtered {
		content := copyContent(utils.Content(ev))
		if content == nil {
			continue
		}

		content.Parts = slices.DeleteFunc(content.Parts, func(p *genai.Part) bool {
			// gemini 3 in streaming returns a last response with an empty part. We need to filter it out.
			if p == nil || isZeroPart(p) {
				return true
			}
			// The live audio cache records its blobs as artifact:// refs that
			// are ADK bookkeeping, not conversation content; replaying one
			// fails the request (#1764).
			return googlellm.IsInternalLiveArtifactPart(p)
		})
		if len(content.Parts) == 0 {
			continue
		}

		utils.RemoveClientFunctionCallID(content)
		contents = append(contents, content)
	}

	// For scoped agents (task / single_turn), prepend a synthetic user
	// content built from the originating FC's args. The FC lives in an
	// UNSCOPED parent event (e.g. the coordinator's task-delegation FC)
	// which the strict isolation filter above just excluded, so we
	// re-derive it directly from the (pre-filter) events slice we were
	// handed. This becomes the agent's first turn: "your task is X"
	// instead of starting cold from the system instruction only.
	if isolationScope != "" {
		if leading := buildTaskInputUserContent(events, isolationScope, isSingleTurn, userContent); leading != nil {
			contents = append([]*genai.Content{leading}, contents...)
		}
	}
	return contents, nil
}

func eventBelongsToBranch(invocationBranch string, event *session.Event) bool {
	return utils.EventBelongsToBranch(invocationBranch, event.Branch)
}

// suffixStart returns the index of first in allEvents, or -1. It matches the
// pointer first, since a session may hold two events with one ID. A session
// service may also return fresh event structs on each read, so an event with
// an ID that is not found by pointer is then matched by ID.
func suffixStart(allEvents []*session.Event, first *session.Event) int {
	if first == nil {
		return -1
	}
	if i := slices.Index(allEvents, first); i >= 0 || first.ID == "" {
		return i
	}
	return slices.IndexFunc(allEvents, func(ev *session.Event) bool {
		return ev != nil && ev.ID == first.ID
	})
}

// addCallIDs adds the ids of the function calls in event to ids.
func addCallIDs(ids map[string]struct{}, event *session.Event) {
	for _, call := range utils.FunctionCalls(utils.Content(event)) {
		if call.ID != "" {
			ids[call.ID] = struct{}{}
		}
	}
}

// dropOrphanedFunctionResponses removes function responses that answer no call
// in events or in callsBefore. Only calls the agent sees count: a response to a
// call on another branch or in another isolation scope has nothing to pair with
// in the request, so it is dropped wherever it sits. Unlike adk-python's
// drop_orphaned_function_responses, a response recorded before its call is
// kept, since the history rearrangement moves it after the call.
//
// It also identifies surviving events whose orphaned responses were removed,
// so later rearrangement preserves their remaining content.
func dropOrphanedFunctionResponses(events []*session.Event, callsBefore map[string]struct{}) ([]*session.Event, map[*session.Event]bool) {
	callIDs := maps.Clone(callsBefore)
	if callIDs == nil {
		callIDs = make(map[string]struct{})
	}
	for _, event := range events {
		addCallIDs(callIDs, event)
	}

	isOrphan := func(part *genai.Part) bool {
		if part == nil || part.FunctionResponse == nil || part.FunctionResponse.ID == "" {
			return false
		}
		_, found := callIDs[part.FunctionResponse.ID]
		return !found
	}

	var orphanedCount int
	result := make([]*session.Event, 0, len(events))
	orphanRemnants := make(map[*session.Event]bool)
	for _, event := range events {
		content := utils.Content(event)
		if content == nil {
			result = append(result, event)
			continue
		}

		if !slices.ContainsFunc(content.Parts, isOrphan) {
			result = append(result, event)
			continue
		}

		cloned := cloneEvent(event)
		parts := cloned.LLMResponse.Content.Parts[:0]
		for _, part := range content.Parts {
			if isOrphan(part) {
				orphanedCount++
				cleaned := *part
				cleaned.FunctionResponse = nil
				if isZeroPart(&cleaned) {
					continue
				}
				part = &cleaned
			}
			parts = append(parts, part)
		}
		cloned.LLMResponse.Content.Parts = parts
		if len(cloned.LLMResponse.Content.Parts) > 0 {
			result = append(result, cloned)
			orphanRemnants[cloned] = true
		}
	}

	if orphanedCount > 0 {
		log.Printf("adk: dropping %d function responses with no matching function call", orphanedCount) //nolint:forbidigo // pre-slog call site
	}
	return result, orphanRemnants
}

// idInEvent identifies the function call, or the function response, with the
// given ID in the event at eventIdx. The ID alone does not, because a model may
// use one ID for several calls of a session.
type idInEvent struct {
	id       string
	eventIdx int
}

// functionResponseOwners returns, for each function response, the index of the
// event with the call that it answers. As in adk-python, that is the newest call
// before it with its ID. A response recorded before every call with its ID
// belongs to the first one. Responses without a call are left out.
func functionResponseOwners(events []*session.Event) map[idInEvent]int {
	newestCallEventIdx := make(map[string]int)
	for i, event := range slices.Backward(events) {
		for _, call := range utils.FunctionCalls(utils.Content(event)) {
			newestCallEventIdx[call.ID] = i
		}
	}
	owners := make(map[idInEvent]int)
	for i, event := range events {
		content := utils.Content(event)
		if content == nil {
			continue
		}
		for _, part := range content.Parts {
			switch {
			case part == nil:
			case part.FunctionCall != nil:
				newestCallEventIdx[part.FunctionCall.ID] = i
			case part.FunctionResponse != nil:
				if owner, found := newestCallEventIdx[part.FunctionResponse.ID]; found {
					owners[idInEvent{part.FunctionResponse.ID, i}] = owner
				}
			}
		}
	}
	return owners
}

// dropOrphanedFunctionCalls removes function calls that no function response
// in events answers, such as a call left behind by a turn interrupted before
// its tool ran. Providers that require every call to be answered reject such
// a history, and it would otherwise be replayed on every later turn.
//
// A call without an ID is kept, because there is no ID to match a response
// against, so a missing response proves nothing. A call listed in an event's
// LongRunningToolIDs is kept, because it is legitimately awaiting a response.
//
// Events carrying a dropped call are cloned, so the session history is not
// modified, and an event left with no parts is removed.
func dropOrphanedFunctionCalls(events []*session.Event) []*session.Event {
	answered := make(map[idInEvent]bool)
	for response, callEventIdx := range functionResponseOwners(events) {
		answered[idInEvent{response.id, callEventIdx}] = true
	}

	var orphanedIDs []string
	result := make([]*session.Event, 0, len(events))
	for i, event := range events {
		isOrphan := func(part *genai.Part) bool {
			if part == nil || part.FunctionCall == nil || part.FunctionCall.ID == "" {
				return false
			}
			id := part.FunctionCall.ID
			return !answered[idInEvent{id, i}] && !slices.Contains(event.LongRunningToolIDs, id)
		}
		content := utils.Content(event)
		if content == nil || !slices.ContainsFunc(content.Parts, isOrphan) {
			result = append(result, event)
			continue
		}

		// The whole part goes, thought signature included, as in adk-python.
		cloned := cloneEvent(event)
		parts := cloned.LLMResponse.Content.Parts[:0]
		for _, part := range content.Parts {
			if isOrphan(part) {
				orphanedIDs = append(orphanedIDs, part.FunctionCall.ID)
				continue
			}
			parts = append(parts, part)
		}
		cloned.LLMResponse.Content.Parts = parts
		if len(parts) > 0 {
			result = append(result, cloned)
		}
	}

	if len(orphanedIDs) > 0 {
		log.Printf("adk: dropping function calls with no matching function response: %q", orphanedIDs) //nolint:forbidigo // pre-slog call site
	}
	return result
}

// rearrangeEventsForLatestFunctionResponse merges responses to the latest event's
// matching call while preserving unrelated tool events and orphanRemnants.
// Retaining orphanRemnants is an exception for content left by orphan pruning;
// other intervening non-tool events, including ordinary user and model text,
// are still dropped.
func rearrangeEventsForLatestFunctionResponse(events []*session.Event, orphanRemnants map[*session.Event]bool) ([]*session.Event, error) {
	if len(events) < 2 {
		return events, nil
	}

	lastEvent := events[len(events)-1]
	lastResponses := utils.FunctionResponses(lastEvent.Content)
	// No need to process, since the latest event is not function_response.
	if len(lastResponses) == 0 {
		return events, nil
	}

	// Create response id set
	responseIDs := make(map[string]struct{})
	for _, res := range lastResponses {
		responseIDs[res.ID] = struct{}{}
	}

	// Check if its already in the correct position
	prevEvent := events[len(events)-2]
	prevCalls := utils.FunctionCalls(prevEvent.Content)
	if len(prevCalls) > 0 {
		for _, call := range prevCalls {
			if _, found := responseIDs[call.ID]; found {
				// The latest response is already matched with the immediately
				// preceding call event. The history is clean. Nothing to do.
				return events, nil
			}
		}
	}

	functionCallEventIdx := -1
	var allCallIDsFromMatchingEvent map[string]struct{}

SearchLoop: // A label to allow breaking out of the nested loop
	for idx := len(events) - 2; idx >= 0; idx-- {
		event := events[idx]
		calls := utils.FunctionCalls(event.Content)

		if len(calls) > 0 {
			for _, call := range calls {
				if _, found := responseIDs[call.ID]; found {
					// Match found. This is the event we're looking for.
					functionCallEventIdx = idx

					// Create a new set of all call IDs from this specific event
					allCallIDsFromMatchingEvent = make(map[string]struct{})
					for _, c := range calls {
						allCallIDsFromMatchingEvent[c.ID] = struct{}{}
					}

					// Validation check
					// last response event should only contain the responses for the
					// function calls in the same function call event
					for respID := range responseIDs {
						if _, exists := allCallIDsFromMatchingEvent[respID]; !exists {
							return nil, fmt.Errorf(
								"validation failed: last response event has IDs not in the matching call event. Call IDs: %v, Response IDs: %v",
								allCallIDsFromMatchingEvent, responseIDs,
							)
						}
					}

					// Update the tracked IDs to be ALL IDs from the call event
					responseIDs = allCallIDsFromMatchingEvent

					// Exit the search loop
					break SearchLoop
				}
			}
		}
	}

	if functionCallEventIdx == -1 {
		return nil, fmt.Errorf(
			"no function call event found for function responses ids: %v",
			responseIDs,
		)
	}

	// When a later call uses one of these IDs again, only the order of the events
	// tells which call a response belongs to. The responses then stay in place,
	// and rearrangeEventsForFunctionResponsesInHistory pairs them.
	reusedLater := slices.ContainsFunc(events[functionCallEventIdx+1:], func(event *session.Event) bool {
		return slices.ContainsFunc(utils.FunctionCalls(event.Content), func(call *genai.FunctionCall) bool {
			_, found := responseIDs[call.ID]
			return found
		})
	})

	// Collect function response events related to the matching call while
	// preserving unrelated tool events that happened in between.
	var responseEventsToMerge []*session.Event
	resultEvents := events[:functionCallEventIdx+1]
	for i := functionCallEventIdx + 1; i < len(events)-1; i++ {
		event := events[i]
		calls := utils.FunctionCalls(event.Content)
		if len(calls) > 0 {
			resultEvents = append(resultEvents, event)
			continue
		}

		responses := utils.FunctionResponses(event.Content)
		if len(responses) == 0 {
			// Unlike Python's blanket intermediate-event removal, retain content
			// deliberately preserved when pruning unrelated orphaned responses.
			if orphanRemnants[event] {
				resultEvents = append(resultEvents, event)
			}
			continue
		}

		// Check if this event contains any response relevant to our call.
		isRelated := false
		for _, res := range responses {
			if _, exists := responseIDs[res.ID]; exists {
				isRelated = true
				break
			}
		}

		if isRelated && !reusedLater {
			responseEventsToMerge = append(responseEventsToMerge, event)
		} else {
			resultEvents = append(resultEvents, event)
		}
	}

	// Add the final response event itself to the list to be merged.
	responseEventsToMerge = append(responseEventsToMerge, events[len(events)-1])

	mergedEvent, err := mergeFunctionResponseEvents(responseEventsToMerge)
	if err != nil {
		return nil, err
	}
	resultEvents = append(resultEvents, mergedEvent)
	return resultEvents, nil
}

// rearrangeEventsForFunctionResponsesInHistory reorganizes an entire event history to ensure
// every function call event is immediately followed by a single, consolidated
// function response event.
//
// This function processes the whole slice of events to clean up and correctly
// pair function calls with their corresponding responses, which is especially
// useful for histories involving long running tool calls where
// responses may not have originally been consecutive. It preserves all
// non-tool-call events (like user messages) in their original order relative
// to one another. Their position relative to the surrounding tool exchanges
// can change, because a pair routed to the tail moves past them.
//
// Adjacency alone is not enough. When the last event is a function response —
// a long running tool completing after unrelated tool exchanges were already
// recorded — pairing it with its much earlier call would bury it mid-history
// and leave a stale exchange as the final content, which is what the model
// answers. So the pair(s) answered by the last event are emitted last.
//
// It returns a new, correctly ordered slice of events or an error if the
// history is malformed (e.g., a response is found without a corresponding call).
func rearrangeEventsForFunctionResponsesInHistory(events []*session.Event) ([]*session.Event, error) {
	if len(events) < 2 {
		return events, nil
	}

	// A call takes the last response that belongs to it.
	responseToCallEventIndex := functionResponseOwners(events)
	callToResponseEventIndex := make(map[idInEvent]int)
	for response, callEventIdx := range responseToCallEventIndex {
		call := idInEvent{response.id, callEventIdx}
		if index, found := callToResponseEventIndex[call]; !found || index < response.eventIdx {
			callToResponseEventIndex[call] = response.eventIdx
		}
	}

	// One response event can answer calls from several model turns, for example
	// a client posting the results of two long running tools in one message.
	// Each call event then takes only its own responses. Parts that answer no
	// call go with the last call event that still uses that response event as
	// its final answer, so they are not dropped when a later event supersedes
	// another call's result.
	responseToLastCallEventIndex := make(map[int]int)
	for call, index := range callToResponseEventIndex {
		responseToLastCallEventIndex[index] = max(responseToLastCallEventIndex[index], call.eventIdx)
	}
	responsesForCallEvent := func(responseEventIdx, callEventIdx int) *session.Event {
		return filterParts(events[responseEventIdx], func(part *genai.Part) bool {
			if part != nil && part.FunctionResponse != nil {
				if owner, found := responseToCallEventIndex[idInEvent{part.FunctionResponse.ID, responseEventIdx}]; found {
					return owner == callEventIdx
				}
			}
			return responseToLastCallEventIndex[responseEventIdx] == callEventIdx
		})
	}

	// Index of the last event when it is a function response, otherwise -1.
	// Only a response event's index can appear in callToResponseEventIndex,
	// so leaving this at -1 makes the relocation below a no-op for every
	// history that does not end on a function response.
	lastResponseEventIdx := -1
	if len(utils.FunctionResponses(events[len(events)-1].Content)) > 0 {
		lastResponseEventIdx = len(events) - 1
	}

	// Rebuild the event list. tailEvents holds the call/response pair(s)
	// answered by the last event; it is appended after everything else.
	var resultEvents, tailEvents []*session.Event

	for i, event := range events {
		// If the event contains responses, skip it. It will be handled
		// when we process its corresponding call event.
		if len(utils.FunctionResponses(event.Content)) > 0 {
			continue
		}

		calls := utils.FunctionCalls(event.Content)
		if len(calls) == 0 {
			// This is a regular event (e.g., user message). Just append it.
			resultEvents = append(resultEvents, event)
			continue
		}

		// This is a function call event. The call and its consolidated
		// response move together as one unit, so the pair holds at most two
		// events.
		pair := make([]*session.Event, 0, 2)
		pair = append(pair, event)

		// Find the unique indices of all corresponding response events.
		// Using a map[int]struct{} as a set.
		responseEventIndicesSet := make(map[int]struct{})
		for _, call := range calls {
			if index, found := callToResponseEventIndex[idInEvent{call.ID, i}]; found {
				responseEventIndicesSet[index] = struct{}{}
			}
		}

		switch len(responseEventIndicesSet) {
		case 0:
			// No responses were found for any call in this event. This is
			// reachable: a long running tool or a deferring ResponseDeferrer
			// produces a call with no response event of its own.
		case 1:
			// A single unique response event, so use it directly.
			for index := range responseEventIndicesSet { // A trick to get the single key
				pair = append(pair, responsesForCallEvent(index, i))
			}
		default:
			// Multiple response events exist for that function call so we merge them.
			//
			// This branch does reach the tail routing below, on well-formed
			// input. It needs one call event whose siblings are answered by two
			// different response events, plus pass 1 leaving the history alone:
			// rearrangeEventsForLatestFunctionResponse returns early when the
			// event before the last one carries any call the last event
			// answers, so it merges nothing. CALL(c1,c2) | RESP(c2) | CALL(c3)
			// | RESP(c1,c3) does both, and CALL(c1,c2) merges here and then
			// moves to the tail.
			//
			// Collect and sort the indices to process events in order.
			sortedIndices := slices.Sorted(maps.Keys(responseEventIndicesSet))

			// Collect the actual event objects to be merged.
			eventsToMerge := make([]*session.Event, len(sortedIndices))
			for j, index := range sortedIndices {
				eventsToMerge[j] = responsesForCallEvent(index, i)
			}

			// Merge the events into a single response.
			mergedEvent, err := mergeFunctionResponseEvents(eventsToMerge)
			if err != nil {
				return nil, fmt.Errorf("failed to merge response events: %w", err)
			}
			pair = append(pair, mergedEvent)
		}

		if _, answeredByLastEvent := responseEventIndicesSet[lastResponseEventIdx]; answeredByLastEvent {
			tailEvents = append(tailEvents, pair...)
		} else {
			resultEvents = append(resultEvents, pair...)
		}
	}

	return append(resultEvents, tailEvents...), nil
}

// filterParts returns event with only the parts that keep accepts. An event that
// needs no change is returned as is.
func filterParts(event *session.Event, keep func(*genai.Part) bool) *session.Event {
	parts := make([]*genai.Part, 0, len(event.Content.Parts))
	for _, part := range event.Content.Parts {
		if keep(part) {
			parts = append(parts, part)
		}
	}
	if len(parts) == len(event.Content.Parts) {
		return event
	}
	filtered := cloneEvent(event)
	filtered.Content.Parts = parts
	return filtered
}

// mergeFunctionResponseEvents merges a list of function response events into one.
//
// Its key goal is to ensure that a function call event is followed by a
// single, consolidated response event containing all relevant parts.
//
// The input `functionResponseEvents` must meet several requirements:
//  1. The list must be sorted in increasing order of timestamp.
//  2. The first event is treated as the initial "base" response event.
//  3. All later events must contain at least one response part related
//     to the original function call.
//
// The function returns a single merged event with the following properties:
//  1. Function response parts from later events will replace any matching
//     (by function call ID) response parts from the initial event.
//  2. All non-function-response parts (e.g., text) are appended to the
//     end of the part list.
//
// Caveat: This implementation doesn't support a parallel function call
// event that contains async function calls of the same name.
func mergeFunctionResponseEvents(functionResponseEvents []*session.Event) (*session.Event, error) {
	if len(functionResponseEvents) == 0 {
		return nil, fmt.Errorf("at least one function_response event is required")
	}

	// 1. Use the first event as the base
	mergedEvent := cloneEvent(functionResponseEvents[0])
	if mergedEvent == nil {
		return nil, fmt.Errorf("mergedEvent based on the first event should not be nil")
	}
	if mergedEvent.Content == nil {
		return nil, fmt.Errorf("content for the first event should not be nil")
	}
	partsInMergedEvent := mergedEvent.LLMResponse.Content.Parts

	if len(partsInMergedEvent) == 0 {
		return nil, fmt.Errorf("there should be at least one function_response part")
	}

	// 2. Create an index (map) of function_response parts by their ID
	partIndicesInMergedEvent := make(map[string]int)
	for idx, part := range partsInMergedEvent {
		if part != nil && part.FunctionResponse != nil {
			functionCallID := part.FunctionResponse.ID
			partIndicesInMergedEvent[functionCallID] = idx
		}
	}

	// 3. Merge subsequent events
	for _, event := range functionResponseEvents[1:] {
		if len(event.LLMResponse.Content.Parts) == 0 {
			return nil, fmt.Errorf("event should contain at least one part")
		}

		// 4. Update or Append parts
		for _, part := range event.LLMResponse.Content.Parts {
			if part != nil && part.FunctionResponse != nil {
				functionCallID := part.FunctionResponse.ID
				// If we've seen this response ID before, replace it
				if idx, found := partIndicesInMergedEvent[functionCallID]; found {
					partsInMergedEvent[idx] = part
				} else {
					// Otherwise, append it and update the index
					partsInMergedEvent = append(partsInMergedEvent, part)
					partIndicesInMergedEvent[functionCallID] = len(partsInMergedEvent) - 1
				}
			} else {
				// If it's not a function response, just append it
				partsInMergedEvent = append(partsInMergedEvent, part)
			}
		}
	}

	// Update the parts slice in the merged event in case it was reallocated
	mergedEvent.LLMResponse.Content.Parts = partsInMergedEvent

	return mergedEvent, nil
}

// buildContentsCurrentTurnContextOnly returns contents for the current turn only (no conversation history).
//
// When include_contents='none', we want to include:
//   - The current user input
//   - Tool calls and responses from the current turn
//
// But exclude conversation history from previous turns.
//
//	In multi-agent scenarios, the "current turn" for an agent starts from an
//	actual user or from another agent.
func buildContentsCurrentTurnContextOnly(agentName, branch, isolationScope string, events []*session.Event, isSingleTurn bool, userContent *genai.Content) ([]*genai.Content, error) {
	// The IDs of every call in the session, which isToolSubBranchEvent needs.
	callIDs := make(map[string]struct{})
	for _, event := range events {
		for _, call := range utils.FunctionCalls(utils.Content(event)) {
			callIDs[call.ID] = struct{}{}
		}
	}
	// seesCalls reports whether the agent sees the calls in event: it is on the
	// agent's branch, not on a tool sub-branch below it, in its isolation
	// scope, and not empty. Confirmation and credential requests count even
	// though they are left out of the contents, so that their responses hold
	// the turn open back to the tool call they resume.
	seesCalls := func(event *session.Event) bool {
		return eventBelongsToBranch(branch, event) &&
			!isToolSubBranchEvent(branch, event, agentName, callIDs) &&
			event.IsolationScope == isolationScope &&
			!isEmptyEvent(event)
	}
	// The IDs of the calls the agent sees, an empty one included. Full-history
	// mode pairs a result and a call that both lack an ID, so none mode tracks
	// them too; skipping them, as adk-python does, would leave such a result
	// with no call once a user turn sits between them. A result to a call the
	// agent does not see is dropped from the contents, so it must not hold the
	// turn open past the user input before it.
	visibleCallIDs := make(map[string]struct{})
	for _, event := range events {
		if seesCalls(event) {
			for _, call := range utils.FunctionCalls(utils.Content(event)) {
				visibleCallIDs[call.ID] = struct{}{}
			}
		}
	}
	// Find the latest event that starts the current turn and process from there.
	// A tool result the caller posted back (a long-running tool's, say) is not
	// a turn start, and the turn has to reach back to the call it answers, past
	// any user turn sent while the tool was pending. This follows adk-python's
	// _get_current_turn_contents, in a different order: adk-python records a
	// posted-back result before its _should_include_event_in_context check and,
	// for single-turn agents, collects call IDs from branch-filtered events.
	// Here a result counts only once it passes the branch and isolation-scope
	// checks below, and only calls the agent sees count, for every agent.
	unanswered := make(map[string]struct{})
	// The latest hand-over skipped as a turn start below, if any.
	handover := -1
	for i, event := range slices.Backward(events) {
		if seesCalls(event) {
			for _, call := range utils.FunctionCalls(utils.Content(event)) {
				delete(unanswered, call.ID)
			}
		}
		// Events from a sibling branch are not part of this agent's
		// current turn. In parallel delegations, a sibling may append its
		// response after this agent's user input; treating that response as
		// the pivot would slice the input out of the request.
		if !eventBelongsToBranch(branch, event) {
			continue
		}
		// A tool's sub-branch event is skipped in the contents, so it
		// cannot start the turn either: it would cut off the call and
		// the response that came before it.
		if isToolSubBranchEvent(branch, event, agentName, callIDs) {
			continue
		}
		// An out-of-scope event cannot start this agent's turn: it is
		// invisible to the agent, so skip it as a pivot (matching
		// adk-python's _should_include_event_in_context gate here).
		if event.IsolationScope != isolationScope {
			continue
		}
		if isSubmittedToolResult(event) {
			for _, response := range utils.FunctionResponses(utils.Content(event)) {
				if _, ok := visibleCallIDs[response.ID]; ok {
					unanswered[response.ID] = struct{}{}
				}
			}
			continue
		}
		if len(unanswered) > 0 {
			continue
		}
		// An event that gives the model nothing to read is left out of the
		// contents, so it cannot start the turn either: it would slice out
		// the input before it. This matches adk-python's
		// _should_include_event_in_context gate for an event with no content,
		// role or parts. An event whose parts are all empty still starts the
		// turn here, because isEmptyEvent does not look inside the parts.
		if isEmptyEvent(event) {
			continue
		}
		// An event discarded by foreign conversion cannot start a visible
		// turn: keep searching so it does not slice out the preceding input.
		if isOtherAgentReply(agentName, event) && !compactioninternal.HasUsableSummary(event) && ConvertForeignEvent(event) == nil {
			continue
		}
		if event.Author != "user" && !isOtherAgentReply(agentName, event) {
			continue
		}
		// A transfer_to_agent hand-over continues the turn of the request it
		// hands over, so it stays in the prompt as context rather than
		// starting the turn and slicing that request out. As in adk-python's
		// _is_direct_transfer.
		if isDirectTransfer(event) {
			if handover < 0 {
				handover = i
			}
			continue
		}
		return buildContentsDefaultWithCallSource(agentName, branch, isolationScope, events[i:], events, isSingleTurn, userContent)
	}
	// With no earlier turn start, the turn starts at the latest hand-over, the
	// event it started at before hand-overs were skipped. Falling back to the
	// whole session instead would show the agent its own earlier turns.
	// adk-python returns [] here.
	if handover >= 0 {
		return buildContentsDefaultWithCallSource(agentName, branch, isolationScope, events[handover:], events, isSingleTurn, userContent)
	}
	// NOTE: in Python, it returns [] if there is no event authored by a user or another agent,
	// but that may be a bug.
	return buildContentsDefault(agentName, branch, isolationScope, events, isSingleTurn, userContent)
}

// isEmptyEvent reports whether ev gives the model nothing to read: no content
// with a role and parts, no transcription and no usable compaction summary.
func isEmptyEvent(ev *session.Event) bool {
	content := utils.Content(ev)
	return (content == nil || content.Role == "" || len(content.Parts) == 0) &&
		ev.LLMResponse.InputTranscription == nil && ev.LLMResponse.OutputTranscription == nil &&
		!compactioninternal.HasUsableSummary(ev)
}

// isSubmittedToolResult reports whether ev is a tool result the caller posted
// back as a user-authored function response.
func isSubmittedToolResult(ev *session.Event) bool {
	return ev.Author == "user" && len(utils.FunctionResponses(utils.Content(ev))) > 0
}

// isDirectTransfer reports whether ev is a transfer_to_agent call or the
// response that carries out the transfer.
func isDirectTransfer(ev *session.Event) bool {
	if ev.Actions.TransferToAgent != "" {
		return true
	}
	return slices.ContainsFunc(utils.FunctionCalls(utils.Content(ev)), func(call *genai.FunctionCall) bool {
		return call.Name == transferAgentName
	})
}

func isOtherAgentReply(currentAgentName string, ev *session.Event) bool {
	return ev.Author != currentAgentName && ev.Author != "user"
}

// recordCallAuthors sets ev's author as the author of each function call with
// an id in ev. A call without one is skipped, so a response without an id never
// matches it.
func recordCallAuthors(authors map[string]string, ev *session.Event) {
	for _, call := range utils.FunctionCalls(utils.Content(ev)) {
		if call.ID != "" {
			authors[call.ID] = ev.Author
		}
	}
}

// answersOtherAgentCall reports whether ev holds a function response to a call
// that an agent other than currentAgentName made.
func answersOtherAgentCall(currentAgentName string, ev *session.Event, callAuthors map[string]string) bool {
	for _, response := range utils.FunctionResponses(utils.Content(ev)) {
		author, ok := callAuthors[response.ID]
		if ok && author != currentAgentName && author != "user" {
			return true
		}
	}
	return false
}

// ConvertForeignEvent converts an event authored by another agent as
// a user-content event.
// This is to provide another agent's output as context to the current agent,
// so that the current agent can continue to respond, such as summarizing
// the previous agent's reply, etc.
// Thought parts, nil parts and standalone metadata are omitted. A non-empty
// event with no remaining payload returns nil.
func ConvertForeignEvent(ev *session.Event) *session.Event {
	content := utils.Content(ev)
	if content == nil || len(content.Parts) == 0 {
		return ev
	}

	converted := &genai.Content{
		Role:  "user",
		Parts: []*genai.Part{{Text: "For context:"}},
	}
	for _, p := range content.Parts {
		if p == nil {
			continue
		}
		// Never replay another agent's private reasoning into the current
		// agent's context. Matches adk-python's _present_other_agent_message,
		// which drops thought parts as the first step of its per-part loop.
		if p.Thought {
			continue
		}
		// The live audio cache authors its blob events as the agent that
		// spoke, so another agent sees them as foreign events. Skipping the
		// refs here, rather than only after conversion, lets an event whose
		// only parts are internal refs convert to nil: the default arm below
		// would otherwise carry the ref past the header-only check and leave
		// a bare "For context:" turn once the part filter strips it.
		if googlellm.IsInternalLiveArtifactPart(p) {
			continue
		}
		switch {
		case p.Text != "":
			converted.Parts = append(converted.Parts, &genai.Part{
				Text: fmt.Sprintf("[%s] said: %s", ev.Author, p.Text),
			})
		case p.FunctionCall != nil:
			converted.Parts = append(converted.Parts, &genai.Part{
				Text: fmt.Sprintf("[%s] called tool `%s` with parameters: %s", ev.Author, p.FunctionCall.Name, stringify(p.FunctionCall.Args)),
			})
		case p.FunctionResponse != nil:
			converted.Parts = append(converted.Parts, &genai.Part{
				Text: fmt.Sprintf("[%s] `%s` tool returned result: %v", ev.Author, p.FunctionResponse.Name, stringify(p.FunctionResponse.Response)),
			})
		case p.InlineData != nil || p.FileData != nil || p.ExecutableCode != nil || p.CodeExecutionResult != nil ||
			p.ToolCall != nil || p.ToolResponse != nil || p.AudioTranscription != nil:
			// Keep Go's server-tool and transcript parts alongside Python's
			// media/code payloads. Standalone metadata has no relay payload.
			converted.Parts = append(converted.Parts, p)
		}
	}

	// If only the "For context:" header remains (e.g. a thought-only foreign
	// turn), drop the event entirely rather than emitting a bare header, as
	// adk-python's _present_other_agent_message returns None in this case.
	if len(converted.Parts) == 1 {
		return nil
	}

	return &session.Event{ // made-up event. Don't go through types.NewEvent.
		Timestamp: ev.Timestamp,
		Author:    "user",
		// The invocation comes along because compaction identifies an event by
		// the pair (InvocationID, Timestamp). This output goes straight into
		// Apply, and a hole naming a sub-agent-authored event stopped matching
		// once the ID was blanked: the event was then judged covered by a
		// summary that never described it, and dropped from the prompt, which
		// is exactly what the hole existed to prevent.
		InvocationID: ev.InvocationID,
		LLMResponse:  model.LLMResponse{Content: converted},
		Branch:       ev.Branch,
	}
}

func stringify(v any) string {
	s, _ := json.Marshal(v)
	return string(s)
}

// requestEUCFunctionCallName is a special function to handle credential
// request.
const (
	requestEUCFunctionCallName = "adk_request_credential"
)

func shouldExcludeEvent(ev *session.Event) bool {
	c := utils.Content(ev)
	if c == nil {
		return false
	}
	for _, p := range c.Parts {
		// adk-python rejects a null part when decoding a request or building
		// Content, but here a nil part can already be in the session, for
		// example from an SDK caller.
		if p == nil {
			continue
		}
		if p.FunctionCall != nil {
			switch p.FunctionCall.Name {
			case requestEUCFunctionCallName, toolconfirmation.FunctionCallName:
				return true
			}
		}
		if p.FunctionResponse != nil {
			switch p.FunctionResponse.Name {
			case requestEUCFunctionCallName, toolconfirmation.FunctionCallName:
				return true
			}
		}
	}
	return false
}

// SingleTurnNudge is appended as a second user-content text part for
// single_turn agents.
const SingleTurnNudge = "Important: You will not receive any user replies or clarifications." +
	" Complete the task using only the information provided above."

// buildTaskInputUserContent finds the originating task-delegation FC in
// events and converts its args into a user-role Content for use as the
// first turn of a scoped (task / single_turn) agent.
//
// A task agent runs under isolation_scope == <fc_id>, where fc_id
// matches the FunctionCall.ID that delegated to it. The FC itself
// lives on a parent (coordinator) event that is filtered out of the
// agent's view by the strict isolation_scope match, so this helper
// rebuilds it here.
//
// When no matching FC is found (workflow-node task case — task agent
// dispatched directly by a Workflow, not via FC delegation), falls
// back to userContent (set on the InvocationContext by the wrapper to
// the rendered node input). Returns nil if neither source yields
// content.
//
// When isSingleTurn is true, appends singleTurnNudge as an additional
// user-content text part.
func buildTaskInputUserContent(events []*session.Event, isolationScope string, isSingleTurn bool, userContent *genai.Content) *genai.Content {
	if isolationScope == "" {
		return nil
	}
	for _, ev := range events {
		content := utils.Content(ev)
		if content == nil || len(content.Parts) == 0 {
			continue
		}
		for _, p := range content.Parts {
			if p == nil || p.FunctionCall == nil {
				continue
			}
			fc := p.FunctionCall
			if fc.ID != isolationScope || len(fc.Args) == 0 {
				continue
			}
			// Render args as JSON — the same shape an LLM would emit.
			text, err := json.Marshal(fc.Args)
			var argText string
			if err != nil {
				argText = fmt.Sprint(fc.Args)
			} else {
				argText = string(text)
			}
			parts := []*genai.Part{{Text: argText}}
			if isSingleTurn {
				parts = append(parts, &genai.Part{Text: SingleTurnNudge})
			}
			return &genai.Content{Role: genai.RoleUser, Parts: parts}
		}
	}

	if userContent == nil || len(userContent.Parts) == 0 {
		return nil
	}
	parts := make([]*genai.Part, 0, len(userContent.Parts)+1)
	parts = append(parts, userContent.Parts...)
	if isSingleTurn {
		parts = append(parts, &genai.Part{Text: SingleTurnNudge})
	}
	return &genai.Content{Role: genai.RoleUser, Parts: parts}
}

func cloneEvent(e *session.Event) *session.Event {
	if e == nil {
		return nil
	}

	// 1. Create a new Event instance
	newEvent := &session.Event{
		ID:             e.ID,
		Timestamp:      e.Timestamp,
		InvocationID:   e.InvocationID,
		Branch:         e.Branch,
		IsolationScope: e.IsolationScope,
		Author:         e.Author,
		Actions:        e.Actions,
		LLMResponse:    e.LLMResponse,
	}

	// 2. Deep copy the LongRunningToolIDs slice
	if e.LongRunningToolIDs != nil {
		newEvent.LongRunningToolIDs = make([]string, len(e.LongRunningToolIDs))
		copy(newEvent.LongRunningToolIDs, e.LongRunningToolIDs)
	}

	// Own the parts array so pruning and rearrangement cannot mutate session history.
	if e.LLMResponse.Content != nil {
		newEvent.LLMResponse.Content = &genai.Content{
			Parts: make([]*genai.Part, len(e.LLMResponse.Content.Parts)),
			Role:  e.LLMResponse.Content.Role,
		}
		copy(newEvent.LLMResponse.Content.Parts, e.LLMResponse.Content.Parts)
	}

	return newEvent
}

// copyContent returns the same copy as clone(c): pointers, slices (with the
// same length and capacity) and maps are fresh, while values held in
// interface-typed fields, such as the entries of FunctionCall.Args, stay
// shared. It copies Content and Part field by field and byte slices in one
// block, and leaves the less common nested types to clone.
func copyContent(c *genai.Content) *genai.Content {
	if c == nil {
		return nil
	}
	out := *c
	if c.Parts != nil {
		out.Parts = make([]*genai.Part, len(c.Parts), cap(c.Parts))
		for i, p := range c.Parts {
			out.Parts[i] = copyPart(p)
		}
	}
	return &out
}

func copyPart(p *genai.Part) *genai.Part {
	if p == nil {
		return nil
	}
	// Assign every field, then replace each one that refers to memory.
	// TestCopyPartCoversEveryField fails when genai.Part gains such a field
	// that is not replaced here.
	out := *p
	out.ThoughtSignature = cloneSlice(p.ThoughtSignature)
	if p.InlineData != nil {
		blob := *p.InlineData
		blob.Data = cloneSlice(blob.Data)
		out.InlineData = &blob
	}
	if p.FileData != nil {
		fd := *p.FileData
		out.FileData = &fd
	}
	if p.FunctionCall != nil {
		fc := *p.FunctionCall
		fc.Args = maps.Clone(fc.Args)
		fc.PartialArgs = clone(fc.PartialArgs)
		fc.WillContinue = clone(fc.WillContinue)
		out.FunctionCall = &fc
	}
	if p.FunctionResponse != nil {
		fr := *p.FunctionResponse
		fr.Response = maps.Clone(fr.Response)
		fr.Parts = clone(fr.Parts)
		fr.WillContinue = clone(fr.WillContinue)
		out.FunctionResponse = &fr
	}
	out.MediaResolution = clone(p.MediaResolution)
	out.CodeExecutionResult = clone(p.CodeExecutionResult)
	out.ExecutableCode = clone(p.ExecutableCode)
	out.VideoMetadata = clone(p.VideoMetadata)
	out.DocumentMetadata = clone(p.DocumentMetadata)
	out.SpreadsheetMetadata = clone(p.SpreadsheetMetadata)
	out.AudioMetadata = clone(p.AudioMetadata)
	out.ImageMetadata = clone(p.ImageMetadata)
	out.ToolCall = clone(p.ToolCall)
	out.ToolResponse = clone(p.ToolResponse)
	out.PartMetadata = maps.Clone(p.PartMetadata)
	out.AudioTranscription = clone(p.AudioTranscription)
	out.SpeechMetadata = clone(p.SpeechMetadata)
	return &out
}

// cloneSlice copies s into a new slice of the same length and capacity, and
// keeps nil and empty apart.
func cloneSlice[S ~[]E, E any](s S) S {
	if s == nil {
		return nil
	}
	out := make(S, len(s), cap(s))
	copy(out, s)
	return out
}

// isZeroPart reports whether reflect.ValueOf(*p).IsZero() would, without
// reflection. TestIsZeroPartCoversEveryField fails when genai.Part gains a
// field this list does not name.
func isZeroPart(p *genai.Part) bool {
	return p.Text == "" &&
		!p.Thought &&
		p.ThoughtSignature == nil &&
		p.InlineData == nil &&
		p.FileData == nil &&
		p.FunctionCall == nil &&
		p.FunctionResponse == nil &&
		p.ToolCall == nil &&
		p.ToolResponse == nil &&
		p.ExecutableCode == nil &&
		p.CodeExecutionResult == nil &&
		p.VideoMetadata == nil &&
		p.DocumentMetadata == nil &&
		p.SpreadsheetMetadata == nil &&
		p.AudioMetadata == nil &&
		p.ImageMetadata == nil &&
		p.MediaResolution == nil &&
		p.AudioTranscription == nil &&
		p.SpeechMetadata == nil &&
		p.MediaProcessing == "" &&
		p.PartMetadata == nil
}
