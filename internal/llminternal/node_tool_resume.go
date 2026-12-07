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
	"errors"
	"iter"
	"slices"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/nodeinterrupt"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolauth"
)

// hitlFunctionCallNames are the calls a node raises to ask the user for
// input. An answer to one of them, raised on the branch a tool call opened,
// resumes that tool call.
var hitlFunctionCallNames = map[string]bool{
	"adk_request_input":                        true,
	toolauth.RequestCredentialFunctionCallName: true,
}

// interruptedCallsToReplay returns the agent's tool calls to run again on
// this turn: the calls whose node paused for human input (workflow.NodeTool)
// and whose request the user's message answers. It returns nil when there
// are none, and the step then calls the model as usual.
//
// A node run by a tool raises its request on the branch
// "<agent branch>.<tool>@<function call id>", so the call is found by the
// run ids in the answered request's branch. Only a call this agent made,
// to a tool it still has, and not answered yet, is replayed.
//
// Mirrors adk-python's decide_step_resume REPLAY_CALLS case for an answer
// from a sub-branch (flows/llm_flows/core/_resume.py, _is_sub_branch_answer).
func (f *Flow) interruptedCallsToReplay(ctx agent.InvocationContext) *model.LLMResponse {
	sess := ctx.Session()
	if sess == nil {
		return nil
	}
	var answered []string
	for _, fr := range utils.FunctionResponses(utils.TurnMessage(ctx)) {
		if fr != nil && fr.ID != "" && hitlFunctionCallNames[fr.Name] {
			answered = append(answered, fr.ID)
		}
	}
	if len(answered) == 0 {
		return nil
	}

	var events []*session.Event
	for ev := range sess.Events().All() {
		events = append(events, ev)
	}
	runIDs := map[string]bool{}
	for _, ev := range events {
		for _, fc := range utils.FunctionCalls(ev.Content) {
			if fc == nil || !hitlFunctionCallNames[fc.Name] {
				continue
			}
			for _, id := range answered {
				if fc.ID == id {
					for _, rid := range branchRunIDs(ev.Branch) {
						runIDs[rid] = true
					}
				}
			}
		}
	}
	if len(runIDs) == 0 {
		return nil
	}

	responded := map[string]bool{}
	for _, ev := range events {
		for _, fr := range utils.FunctionResponses(ev.Content) {
			if fr != nil && fr.ID != "" {
				responded[fr.ID] = true
			}
		}
	}
	tools := map[string]bool{}
	for _, t := range f.Tools {
		tools[t.Name()] = true
	}
	agentName := ctx.Agent().Name()
	for _, ev := range slices.Backward(events) {
		if ev.Author != agentName || ev.Content == nil {
			continue
		}
		var parts []*genai.Part
		for _, p := range ev.Content.Parts {
			fc := p.FunctionCall
			if fc == nil || !runIDs[fc.ID] || responded[fc.ID] {
				continue
			}
			parts = append(parts, p)
		}
		if len(parts) == 0 {
			continue
		}
		return &model.LLMResponse{Content: &genai.Content{Role: ev.Content.Role, Parts: parts}}
	}
	return nil
}

// replayInterruptedCalls runs the calls in replay, as the tool calls of the
// model response that made them, and yields their response event. It sets
// *paused when a node paused again.
func (f *Flow) replayInterruptedCalls(ctx agent.InvocationContext, replay *model.LLMResponse, paused *bool) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		toolsDict := make(map[string]tool.Tool, len(f.Tools))
		for _, t := range f.Tools {
			toolsDict[t.Name()] = t
		}
		ev, err := f.handleFunctionCalls(ctx, toolsDict, replay, nil, nil)
		if errors.Is(err, nodeinterrupt.ErrInterrupted) {
			*paused = true
			return
		}
		if err != nil {
			yield(nil, err)
			return
		}
		if ev == nil {
			return
		}
		yieldWithAuthRequest(ctx, ev, yield)
	}
}

// branchRunIDs returns the run ids in a branch: the part after the last "@"
// of each of its dot-separated "<name>@<run id>" segments.
func branchRunIDs(branch string) []string {
	if branch == "" {
		return nil
	}
	var ids []string
	for segment := range strings.SplitSeq(branch, ".") {
		if i := strings.LastIndex(segment, "@"); i >= 0 {
			ids = append(ids, segment[i+1:])
		}
	}
	return ids
}
