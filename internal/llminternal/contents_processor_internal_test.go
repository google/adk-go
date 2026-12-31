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
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

func TestDropOrphanedFunctionResponses_LogAndClone(t *testing.T) {
	event := &session.Event{LLMResponse: model.LLMResponse{
		ModelVersion: "model-version", FinishReason: genai.FinishReasonStop, TurnComplete: true,
		Content: &genai.Content{Role: "user", Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{ID: "stale\nforged", Response: map[string]any{"secret": "payload"}}},
			{Text: "Keep this", FunctionResponse: &genai.FunctionResponse{ID: "other"}},
			{Text: "Keep this too"},
		}},
	}}
	want := *event
	want.LLMResponse.Content = genai.NewContentFromText("Keep this", "user")
	want.LLMResponse.Content.Parts = append(want.LLMResponse.Content.Parts, &genai.Part{Text: "Keep this too"})
	output := captureLog(t, func() {
		got, _ := dropOrphanedFunctionResponses([]*session.Event{event}, nil)
		if diff := cmp.Diff([]*session.Event{&want}, got); diff != "" {
			t.Error("pruned event structure differs from the expected result")
		}
	})
	if want := "adk: dropping 2 function responses with no matching function call\n"; output != want {
		t.Error("orphan-response diagnostic must contain only the dropped count")
	}
	if len(event.Content.Parts) != 3 || event.Content.Parts[0].FunctionResponse == nil || event.Content.Parts[1].FunctionResponse == nil || event.Content.Parts[2] == nil {
		t.Fatal("pruning mutated the original event parts")
	}
}

func TestDropOrphanedFunctionResponses_PairsWithVisibleCalls(t *testing.T) {
	event := func(parts ...*genai.Part) *session.Event {
		return &session.Event{LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "user", Parts: parts}}}
	}
	call := func(id string) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: "tool"}}
	}
	response := func(id string) *genai.Part {
		return &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id, Name: "tool"}}
	}

	tests := []struct {
		name        string
		events      []*session.Event
		callsBefore map[string]struct{}
		want        []*session.Event
	}{
		{
			name:   "call after the response",
			events: []*session.Event{event(response("a")), event(call("a"))},
			want:   []*session.Event{event(response("a")), event(call("a"))},
		},
		{
			name:        "call before the events",
			events:      []*session.Event{event(response("a"))},
			callsBefore: map[string]struct{}{"a": {}},
			want:        []*session.Event{event(response("a"))},
		},
		{
			// The call is kept on the event even though an orphan beside it
			// is dropped, so a later response to it still pairs.
			name:   "call on an event that lost an orphan",
			events: []*session.Event{event(response("x"), call("a")), event(response("a"))},
			want:   []*session.Event{event(call("a")), event(response("a"))},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			captureLog(t, func() {
				got, _ := dropOrphanedFunctionResponses(tc.events, tc.callsBefore)
				if diff := cmp.Diff(tc.want, got); diff != "" {
					t.Error("pruned event structure differs from the expected result")
				}
			})
		})
	}
}

func TestDropOrphanedFunctionCalls(t *testing.T) {
	call := func(id string) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: "tool"}, ThoughtSignature: []byte("sig-" + id)}
	}
	response := func(id string) *genai.Part {
		return &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id, Name: "tool"}}
	}
	event := func(role string, parts ...*genai.Part) *session.Event {
		return &session.Event{LLMResponse: model.LLMResponse{Content: &genai.Content{Role: role, Parts: parts}}}
	}

	parallel := event("model", &genai.Part{Text: "Calling tools."}, call("answered"), call("orphan_1"), call(""))
	onlyOrphan := event("model", call("orphan_2"))
	longRunning := event("model", call("long_running"), call("confirmation"))
	longRunning.LongRunningToolIDs = []string{"long_running", "confirmation"}
	answer := event("user", response("answered"))
	user := event("user", &genai.Part{Text: "Are you still there?"})
	events := []*session.Event{parallel, answer, onlyOrphan, longRunning, user}

	wantParallel := cloneEvent(parallel)
	wantParallel.LLMResponse.Content.Parts = []*genai.Part{{Text: "Calling tools."}, call("answered"), call("")}
	want := []*session.Event{wantParallel, answer, longRunning, user}

	output := captureLog(t, func() {
		got := dropOrphanedFunctionCalls(events)
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatalf("pruned events mismatch (-want +got):\n%s", diff)
		}
		for i, ev := range got {
			if ev == parallel {
				t.Errorf("got[%d] is the stored event; want a clone because a call was dropped from it", i)
			}
		}
		if got[2] != longRunning || got[3] != user {
			t.Error("events without a dropped call were copied; want the stored events returned as is")
		}
	})
	if want := "adk: dropping function calls with no matching function response: [\"orphan_1\" \"orphan_2\"]\n"; output != want {
		t.Errorf("log = %q, want %q", output, want)
	}
	if len(parallel.Content.Parts) != 4 || parallel.Content.Parts[2].FunctionCall == nil || len(onlyOrphan.Content.Parts) != 1 {
		t.Fatal("pruning mutated the original event parts")
	}
}

func TestDropOrphanedFunctionCalls_NothingToDrop(t *testing.T) {
	events := []*session.Event{
		{LLMResponse: model.LLMResponse{Content: genai.NewContentFromFunctionCall("tool", nil, "model")}},
		{LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "answered", Name: "tool"}}}}}},
		{LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "user", Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: "answered", Name: "tool"}}}}}},
		{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("hello", "user")}},
	}
	output := captureLog(t, func() {
		got := dropOrphanedFunctionCalls(events)
		if !slices.Equal(got, events) {
			t.Error("dropOrphanedFunctionCalls changed a history with no orphaned call; want the input events returned unchanged")
		}
	})
	if output != "" {
		t.Errorf("log = %q, want nothing", output)
	}
}

func TestPromptTokenEstimator_SuffixDoesNotLogPairedResponseAsOrphan(t *testing.T) {
	const agentName = "worker"
	svc := session.InMemoryService()
	created, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "user"})
	if err != nil {
		t.Fatal(err)
	}
	sess := created.Session
	events := []*session.Event{
		{Author: agentName, LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: "paired", Name: "ping"}},
		}}}},
		{Author: agentName, LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "user", Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{ID: "paired", Name: "ping", Response: map[string]any{"result": strings.Repeat("x", 4000)}}},
		}}}},
	}
	for _, event := range events {
		if err := svc.AppendEvent(t.Context(), sess, event); err != nil {
			t.Fatal(err)
		}
	}
	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:   &mockLLMAgent{Agent: utils.Must(agent.New(agent.Config{Name: agentName})), s: &State{}},
		Session: sess,
	})
	output := captureLog(t, func() {
		promptTokenEstimator(ctx)(events[1:])
	})
	if output != "" {
		t.Errorf("paired response in suffix produced a stale-response notice: %q", output)
	}
}

// One user message can carry the results of calls from several model turns.
// Each call must be followed by its own results only, sent once.
func TestBuildContents_ResponseEventAnswersSeveralCallEvents(t *testing.T) {
	event := func(author, role string, parts ...*genai.Part) *session.Event {
		return &session.Event{Author: author, LLMResponse: model.LLMResponse{Content: &genai.Content{Role: role, Parts: parts}}}
	}
	call := func(id string) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: "tool"}}
	}
	result := func(id, status string) *genai.Part {
		return &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id, Name: "tool", Response: map[string]any{"status": status}}}
	}
	text := genai.NewPartFromText
	content := func(role string, parts ...*genai.Part) *genai.Content {
		return &genai.Content{Role: role, Parts: parts}
	}

	for _, tc := range []struct {
		name   string
		events []*session.Event
		want   []*genai.Content
	}{
		{
			name: "last event",
			events: []*session.Event{
				event("agent", "model", call("c1")),
				event("agent", "model", call("c2")),
				event("user", "user", result("c1", "done"), result("c2", "done")),
			},
			want: []*genai.Content{
				content("model", call("c1")),
				content("user", result("c1", "done")),
				content("model", call("c2")),
				content("user", result("c2", "done")),
			},
		},
		{
			name: "text goes with the last call",
			events: []*session.Event{
				event("agent", "model", call("c1")),
				event("agent", "model", call("c2")),
				event("user", "user", text("here you go"), result("c1", "done"), result("c2", "done")),
				event("agent", "model", text("thanks")),
				event("user", "user", text("next")),
			},
			want: []*genai.Content{
				content("model", call("c1")),
				content("user", result("c1", "done")),
				content("model", call("c2")),
				content("user", text("here you go"), result("c2", "done")),
				content("model", text("thanks")),
				content("user", text("next")),
			},
		},
		{
			name: "merged with an earlier response event",
			events: []*session.Event{
				event("agent", "model", call("c1"), call("c2")),
				event("user", "user", result("c1", "pending"), result("c2", "done")),
				event("agent", "model", call("c3")),
				event("user", "user", result("c1", "done"), result("c3", "done")),
				event("agent", "model", text("thanks")),
				event("user", "user", text("next")),
			},
			want: []*genai.Content{
				content("model", call("c1"), call("c2")),
				content("user", result("c1", "done"), result("c2", "done")),
				content("model", call("c3")),
				content("user", result("c3", "done")),
				content("model", text("thanks")),
				content("user", text("next")),
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before := make([]int, len(tc.events))
			for i, ev := range tc.events {
				before[i] = len(ev.Content.Parts)
			}

			got, err := buildContentsDefault("agent", "", "", tc.events, false, nil)
			if err != nil {
				t.Fatalf("buildContentsDefault() error = %v", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("contents mismatch (-want +got):\n%s", diff)
			}
			for i, ev := range tc.events {
				if len(ev.Content.Parts) != before[i] {
					t.Errorf("event %d has %d parts after the call, want %d", i, len(ev.Content.Parts), before[i])
				}
			}
		})
	}
}

// A model may use one call ID again later in a session. Every call must still be
// followed by its own result.
func TestBuildContents_ReusedCallID(t *testing.T) {
	event := func(author, role string, parts ...*genai.Part) *session.Event {
		return &session.Event{Author: author, LLMResponse: model.LLMResponse{Content: &genai.Content{Role: role, Parts: parts}}}
	}
	call := func(id, name string) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: name}}
	}
	result := func(id, name, value string) *genai.Part {
		return &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id, Name: name, Response: map[string]any{"result": value}}}
	}
	longRunning := func(ev *session.Event, ids ...string) *session.Event {
		ev.LongRunningToolIDs = ids
		return ev
	}
	text := genai.NewPartFromText
	content := func(role string, parts ...*genai.Part) *genai.Content {
		return &genai.Content{Role: role, Parts: parts}
	}

	for _, tc := range []struct {
		name   string
		events []*session.Event
		want   []*genai.Content
	}{
		{
			name: "by another tool in a later turn",
			events: []*session.Event{
				event("user", "user", text("weather?")),
				event("agent", "model", call("c1", "weather")),
				event("agent", "user", result("c1", "weather", "sunny")),
				event("agent", "model", text("It is sunny.")),
				event("user", "user", text("news?")),
				event("agent", "model", call("c1", "news")),
				event("agent", "user", result("c1", "news", "none")),
			},
			want: []*genai.Content{
				content("user", text("weather?")),
				content("model", call("c1", "weather")),
				content("user", result("c1", "weather", "sunny")),
				content("model", text("It is sunny.")),
				content("user", text("news?")),
				content("model", call("c1", "news")),
				content("user", result("c1", "news", "none")),
			},
		},
		{
			name: "by the next step of the same turn",
			events: []*session.Event{
				event("user", "user", text("add up")),
				event("agent", "model", call("c1", "add")),
				event("agent", "user", result("c1", "add", "3")),
				event("agent", "model", call("c1", "add")),
				event("agent", "user", result("c1", "add", "6")),
				event("agent", "model", call("c1", "add")),
				event("agent", "user", result("c1", "add", "10")),
			},
			want: []*genai.Content{
				content("user", text("add up")),
				content("model", call("c1", "add")),
				content("user", result("c1", "add", "3")),
				content("model", call("c1", "add")),
				content("user", result("c1", "add", "6")),
				content("model", call("c1", "add")),
				content("user", result("c1", "add", "10")),
			},
		},
		{
			name: "by one of several parallel calls",
			events: []*session.Event{
				event("agent", "model", call("c1", "weather"), call("c2", "news")),
				event("agent", "user", result("c1", "weather", "sunny"), result("c2", "news", "none")),
				event("agent", "model", call("c2", "weather"), call("c3", "news")),
				event("agent", "user", result("c2", "weather", "rain"), result("c3", "news", "some")),
				event("agent", "model", text("Done.")),
				event("user", "user", text("thanks")),
			},
			want: []*genai.Content{
				content("model", call("c1", "weather"), call("c2", "news")),
				content("user", result("c1", "weather", "sunny"), result("c2", "news", "none")),
				content("model", call("c2", "weather"), call("c3", "news")),
				content("user", result("c2", "weather", "rain"), result("c3", "news", "some")),
				content("model", text("Done.")),
				content("user", text("thanks")),
			},
		},
		{
			name: "for a long running tool",
			events: []*session.Event{
				longRunning(event("agent", "model", call("c1", "deploy")), "c1"),
				event("agent", "user", result("c1", "deploy", "pending")),
				event("user", "user", result("c1", "deploy", "first done")),
				event("agent", "model", text("First is live.")),
				event("user", "user", text("again")),
				longRunning(event("agent", "model", call("c1", "deploy")), "c1"),
				event("agent", "user", result("c1", "deploy", "pending")),
				event("agent", "model", text("Started.")),
				event("user", "user", result("c1", "deploy", "second done")),
			},
			want: []*genai.Content{
				content("model", call("c1", "deploy")),
				content("user", result("c1", "deploy", "first done")),
				content("model", text("First is live.")),
				content("user", text("again")),
				content("model", call("c1", "deploy")),
				content("user", result("c1", "deploy", "second done")),
			},
		},
		{
			name: "with results of two turns in one message",
			events: []*session.Event{
				event("agent", "model", call("c1", "weather")),
				event("agent", "user", result("c1", "weather", "sunny")),
				longRunning(event("agent", "model", call("c2", "deploy")), "c2"),
				longRunning(event("agent", "model", call("c1", "deploy")), "c1"),
				event("user", "user", result("c2", "deploy", "a"), result("c1", "deploy", "b")),
				event("agent", "model", text("Done.")),
				event("user", "user", text("thanks")),
			},
			want: []*genai.Content{
				content("model", call("c1", "weather")),
				content("user", result("c1", "weather", "sunny")),
				content("model", call("c2", "deploy")),
				content("user", result("c2", "deploy", "a")),
				content("model", call("c1", "deploy")),
				content("user", result("c1", "deploy", "b")),
				content("model", text("Done.")),
				content("user", text("thanks")),
			},
		},
		{
			name: "of a call next to a long running one",
			events: []*session.Event{
				longRunning(event("agent", "model", call("c1", "weather"), call("c2", "deploy")), "c2"),
				event("agent", "user", result("c1", "weather", "sunny")),
				event("agent", "model", text("The deployment is running.")),
				event("user", "user", text("news?")),
				event("agent", "model", call("c1", "news")),
				event("agent", "user", result("c1", "news", "none")),
				event("user", "user", result("c2", "deploy", "done")),
			},
			want: []*genai.Content{
				content("model", call("c1", "news")),
				content("user", result("c1", "news", "none")),
				content("model", call("c1", "weather"), call("c2", "deploy")),
				content("user", result("c1", "weather", "sunny"), result("c2", "deploy", "done")),
			},
		},
		{
			name: "in the event that answers the earlier call",
			events: []*session.Event{
				event("agent", "model", call("c1", "weather")),
				event("agent", "user", result("c1", "weather", "sunny"), call("c1", "news")),
				event("user", "user", text("hello?")),
			},
			want: []*genai.Content{
				content("model", call("c1", "weather")),
				content("user", result("c1", "weather", "sunny")),
				content("user", text("hello?")),
			},
		},
		{
			name: "by calls stored without an ID",
			events: []*session.Event{
				event("agent", "model", call("", "weather")),
				event("agent", "user", result("", "weather", "sunny")),
				event("agent", "model", call("", "news")),
				event("agent", "user", result("", "news", "none")),
			},
			want: []*genai.Content{
				content("model", call("", "weather")),
				content("user", result("", "weather", "sunny")),
				content("model", call("", "news")),
				content("user", result("", "news", "none")),
			},
		},
		{
			name: "after a call without a result",
			events: []*session.Event{
				event("agent", "model", text("One moment."), call("c1", "weather")),
				event("user", "user", text("hello?")),
				event("agent", "model", call("c1", "news")),
				event("agent", "user", result("c1", "news", "none")),
			},
			want: []*genai.Content{
				content("model", text("One moment.")),
				content("user", text("hello?")),
				content("model", call("c1", "news")),
				content("user", result("c1", "news", "none")),
			},
		},
		{
			name: "with the first result recorded before its call",
			events: []*session.Event{
				event("agent", "user", result("c1", "weather", "sunny")),
				event("agent", "model", call("c1", "weather")),
				event("agent", "model", call("c1", "news")),
				event("agent", "user", result("c1", "news", "none")),
			},
			want: []*genai.Content{
				content("model", call("c1", "weather")),
				content("user", result("c1", "weather", "sunny")),
				content("model", call("c1", "news")),
				content("user", result("c1", "news", "none")),
			},
		},
		{
			name: "by a call without a result",
			events: []*session.Event{
				event("agent", "model", call("c1", "weather")),
				event("agent", "user", result("c1", "weather", "sunny")),
				event("agent", "model", text("One moment."), call("c1", "news")),
				event("user", "user", text("hello?")),
			},
			want: []*genai.Content{
				content("model", call("c1", "weather")),
				content("user", result("c1", "weather", "sunny")),
				content("model", text("One moment.")),
				content("user", text("hello?")),
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := buildContentsDefault("agent", "", "", tc.events, false, nil)
			if err != nil {
				t.Fatalf("buildContentsDefault() error = %v", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("contents mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// A session service may hand back fresh event structs, so the suffix the
// compaction estimate builds need not share pointers with the full history.
// The suffix start is then found by event ID, and the call before it still
// pairs with the response in it.
func TestBuildContentsSuffix_FindsStartByEventID(t *testing.T) {
	const agentName = "worker"
	call := &session.Event{ID: "e1", Author: agentName, LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{ID: "paired", Name: "ping"}},
	}}}}
	response := &session.Event{ID: "e2", Author: agentName, LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "user", Parts: []*genai.Part{
		{FunctionResponse: &genai.FunctionResponse{ID: "paired", Name: "ping"}},
	}}}}
	copied := *response
	allEvents := []*session.Event{call, response}

	var got []*genai.Content
	output := captureLog(t, func() {
		var err error
		got, err = buildContentsDefaultWithCallSource(agentName, "", "", []*session.Event{&copied}, allEvents, false, nil)
		if err != nil {
			t.Fatalf("building contents failed: %T", err)
		}
	})
	if output != "" {
		t.Error("paired response in a copied suffix produced an unexpected diagnostic")
	}
	want := []*genai.Content{response.Content}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Error("content structure differs from the expected result")
	}
}

func TestBuildContentsSuffix_DuplicateEventIDs(t *testing.T) {
	const agentName = "worker"
	turn := &session.Event{ID: "dup", Author: "user", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Turn 1", "user")}}
	call := &session.Event{ID: "e2", Author: agentName, LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "ping"}},
	}}}}
	response := &session.Event{ID: "dup", Author: agentName, LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "user", Parts: []*genai.Part{
		{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "ping"}},
	}}}}
	allEvents := []*session.Event{turn, call, response}

	got, err := buildContentsDefaultWithCallSource(agentName, "", "", allEvents[2:], allEvents, false, nil)
	if err != nil {
		t.Fatalf("building contents failed: %T", err)
	}
	want := []*genai.Content{response.Content}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Error("content structure differs from the expected result")
	}
}

func TestSuffixStart_NilAndIDLessEvents(t *testing.T) {
	withID := &session.Event{ID: "a"}
	idLess := &session.Event{}
	allEvents := []*session.Event{nil, withID, idLess}
	for _, tc := range []struct {
		name  string
		first *session.Event
		want  int
	}{
		{name: "nil first", first: nil, want: -1},
		{name: "id-less pointer present", first: idLess, want: 2},
		{name: "id-less copy", first: &session.Event{}, want: -1},
		{name: "copy matched by id past a nil event", first: &session.Event{ID: "a"}, want: 1},
	} {
		if got := suffixStart(allEvents, tc.first); got != tc.want {
			t.Errorf("%s: suffixStart() = %d, want %d", tc.name, got, tc.want)
		}
	}
}

func TestBuildContentsCurrentTurnContextOnly_OutOfBranchResponseDoesNotLeakEarlierTurns(t *testing.T) {
	user := func(text string) *session.Event {
		return &session.Event{Author: "user", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText(text, "user")}}
	}
	reply := &session.Event{Author: "after", Branch: "root.after", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Turn 1 reply", "model")}}
	otherCall := &session.Event{Author: "b", Branch: "root.wf", LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{ID: "b1", Name: "ping"}},
	}}}}
	response := &session.Event{Author: "user", LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "user", Parts: []*genai.Part{
		{FunctionResponse: &genai.FunctionResponse{ID: "b1", Name: "ping"}},
	}}}}
	events := []*session.Event{user("Turn 1 private input"), reply, otherCall, user("Turn 2 current input"), response}

	got, err := buildContentsCurrentTurnContextOnly("after", "root.after", "", events, true, nil)
	if err != nil {
		t.Fatalf("building contents failed: %T", err)
	}
	want := []*genai.Content{genai.NewContentFromText("Turn 2 current input", "user")}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Error("content structure differs from the expected result")
	}
}

// TestBuildContentsCurrentTurnContextOnly_UnseenCallDoesNotCloseResult checks
// that a call the agent does not see, reusing the ID of one it does, does not
// end the search for the call a trailing result answers.
func TestBuildContentsCurrentTurnContextOnly_UnseenCallDoesNotCloseResult(t *testing.T) {
	user := func(text string) *session.Event {
		return &session.Event{Author: "user", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText(text, "user")}}
	}
	callEvent := func(name string) *session.Event {
		return &session.Event{Author: "after", Branch: "root.after", LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: "b1", Name: name}},
		}}}}
	}
	for _, tc := range []struct {
		name   string
		branch string
		unseen func(*session.Event)
	}{
		{name: "other branch", branch: "root.after", unseen: func(ev *session.Event) { ev.Branch = "root.wf" }},
		{name: "other isolation scope", branch: "root.after", unseen: func(ev *session.Event) { ev.IsolationScope = "other" }},
		{name: "tool sub-branch of an unbranched agent", unseen: func(ev *session.Event) { ev.Branch = "helper@b1" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			own := callEvent("ping")
			unseen := callEvent("ping")
			tc.unseen(unseen)
			response := &session.Event{Author: "user", LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "user", Parts: []*genai.Part{
				{FunctionResponse: &genai.FunctionResponse{ID: "b1", Name: "ping"}},
			}}}}
			events := []*session.Event{user("Turn 1 input"), own, user("Turn 2 input"), unseen, response}

			got, err := buildContentsCurrentTurnContextOnly("after", tc.branch, "", events, true, nil)
			if err != nil {
				t.Fatalf("building contents failed: %T", err)
			}
			want := []*genai.Content{
				genai.NewContentFromText("Turn 1 input", "user"),
				own.Content,
				response.Content,
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Error("content structure differs from the expected result")
			}
		})
	}
}

// TestBuildContentsCurrentTurnContextOnly_ConfirmationHoldsTurnOpen checks
// that a confirmation sent after a later user turn still reaches back to the
// call it confirms.
func TestBuildContentsCurrentTurnContextOnly_ConfirmationHoldsTurnOpen(t *testing.T) {
	const agentName = "worker"
	turn1 := &session.Event{Author: "user", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Turn 1", "user")}}
	call := &session.Event{Author: agentName, LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{ID: "delete_call_1", Name: "delete"}},
	}}}}
	confirm := &session.Event{Author: agentName, LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{ID: "confirm_1", Name: toolconfirmation.FunctionCallName}},
	}}}}
	turn2 := &session.Event{Author: "user", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Turn 2", "user")}}
	reply := &session.Event{Author: agentName, LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Turn 2 reply", "model")}}
	confirmed := &session.Event{Author: "user", LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "user", Parts: []*genai.Part{
		{FunctionResponse: &genai.FunctionResponse{ID: "confirm_1", Name: toolconfirmation.FunctionCallName}},
	}}}}
	result := &session.Event{Author: agentName, LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "user", Parts: []*genai.Part{
		{FunctionResponse: &genai.FunctionResponse{ID: "delete_call_1", Name: "delete"}},
	}}}}
	events := []*session.Event{turn1, call, confirm, turn2, reply, confirmed, result}

	got, err := buildContentsCurrentTurnContextOnly(agentName, "", "", events, false, nil)
	if err != nil {
		t.Fatalf("building contents failed: %T", err)
	}
	want := []*genai.Content{turn1.Content, call.Content, result.Content}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Error("content structure differs from the expected result")
	}
}

// TestBuildContentsCurrentTurnContextOnly_RolelessCallDoesNotCloseResult
// checks that a call in content without a role, which the agent does not
// see, does not answer a trailing result.
func TestBuildContentsCurrentTurnContextOnly_RolelessCallDoesNotCloseResult(t *testing.T) {
	user := func(text string) *session.Event {
		return &session.Event{Author: "user", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText(text, "user")}}
	}
	reply := &session.Event{Author: "after", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Turn 1 reply", "model")}}
	roleless := &session.Event{Author: "after", LLMResponse: model.LLMResponse{Content: &genai.Content{Parts: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "ping"}},
	}}}}
	response := &session.Event{Author: "user", LLMResponse: model.LLMResponse{Content: &genai.Content{Role: "user", Parts: []*genai.Part{
		{FunctionResponse: &genai.FunctionResponse{ID: "call-1", Name: "ping"}},
	}}}}
	events := []*session.Event{user("Turn 1 private input"), reply, roleless, user("Turn 2 current input"), response}

	got, err := buildContentsCurrentTurnContextOnly("after", "", "", events, true, nil)
	if err != nil {
		t.Fatalf("building contents failed: %T", err)
	}
	want := []*genai.Content{genai.NewContentFromText("Turn 2 current input", "user")}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Error("content structure differs from the expected result")
	}
}
