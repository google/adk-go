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
	"iter"
	"slices"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/workflowinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

// The in-memory service discards partial events on append.
type delegationHistory struct {
	session.Session
	events []*session.Event
}

func (h delegationHistory) Events() session.Events        { return h }
func (h delegationHistory) Len() int                      { return len(h.events) }
func (h delegationHistory) At(i int) *session.Event       { return h.events[i] }
func (h delegationHistory) All() iter.Seq[*session.Event] { return slices.Values(h.events) }

func TestUnresolvedTaskDelegations(t *testing.T) {
	t.Parallel()
	call := func(id, name string) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: name}}
	}
	reply := func(id, name string) *genai.Part {
		return &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id, Name: name}}
	}
	event := func(author string, partial bool, parts ...*genai.Part) *session.Event {
		return &session.Event{Author: author, LLMResponse: model.LLMResponse{
			Partial: partial, Content: &genai.Content{Parts: parts},
		}}
	}
	third, sibling := call("id", "translator"), call("other", "translator")
	// The user can answer a long-running tool inside the delegated task.
	// Even a tool with the same name and ID cannot close the delegation.
	toolReply := event("user", false, reply("id", "translator"))
	toolReply.IsolationScope = "id"
	// Delegations from a scoped coordinator can also complete normally.
	scopedCall := event("owner", false, call("earlier", "translator"))
	scopedReply := event("user", false, reply("earlier", "translator"))
	scopedCall.IsolationScope, scopedReply.IsolationScope = "workflow", "workflow"
	// A partial child event cannot establish the legacy run path.
	partialChild := event("translator", true)
	partialChild.IsolationScope = "id"
	history := delegationHistory{events: []*session.Event{
		nil,
		{Author: "owner"},
		scopedCall, scopedReply,
		event("owner", true, call("id", "translator")),
		event("owner", false, nil, call("", "translator"), call("id", "ordinary")),
		event("sibling", false, call("id", "translator")),
		event("user", false, call("id", "translator")),
		event("user", false, reply("id", "translator")),
		event("owner", false, reply("id", "translator"), call("id", "translator")),
		event("owner", false, call("id", "translator"), third, sibling),
		event("user", false, reply("id", "ordinary"), reply("unknown", "translator")),
		event("sibling", false, reply("id", "translator")),
		event("user", true, reply("id", "translator")),
		toolReply,
		event("owner", false, reply("id", "translator")),
		event("user", false, reply("id", "translator")),
		partialChild,
	}}
	tools := map[string]tool.Tool{"translator": new(workflowinternal.TaskAgentTool)}
	got := make(taskRunIDs).findUnresolvedTaskDelegations(history, "owner", tools)
	if len(got) != 2 || got[0].call != third.FunctionCall || got[1].call != sibling.FunctionCall {
		t.Fatalf("want the third identical call followed by its sibling, got %d pending", len(got))
	}
	if got[0].runID != "id:3" || got[1].runID != "other" {
		t.Error("non-delegation events affected task run IDs")
	}
}
