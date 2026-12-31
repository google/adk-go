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
	"fmt"
	"iter"
	"slices"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/workflowinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

// stubAgent replays events from Run without reading the session, so a test can
// attribute every Session.Events call to the chat wrapper.
type stubAgent struct {
	agent.Agent
	name   string
	events []*session.Event
}

func (a *stubAgent) Name() string             { return a.name }
func (a *stubAgent) Description() string      { return "" }
func (a *stubAgent) SubAgents() []agent.Agent { return nil }

func (a *stubAgent) Run(agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for _, ev := range a.events {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

// countingTool is an ordinary tool that counts its Name calls in nameCalls.
type countingTool struct {
	name      string
	nameCalls *int
}

func (t *countingTool) Name() string {
	*t.nameCalls++
	return t.name
}
func (*countingTool) Description() string { return "" }
func (*countingTool) IsLongRunning() bool { return false }

type stubEvents []*session.Event

func (e stubEvents) All() iter.Seq[*session.Event] { return slices.Values(e) }
func (e stubEvents) Len() int                      { return len(e) }
func (e stubEvents) At(i int) *session.Event       { return e[i] }

// stubSession counts Events calls. Only Events is implemented.
type stubSession struct {
	session.Session
	events      session.Events
	eventsCalls int
}

func (s *stubSession) Events() session.Events {
	s.eventsCalls++
	return s.events
}

// ordinaryTools returns a nil entry followed by 20 tools, tool_0 to tool_19,
// none of which is a task-delegation tool.
func ordinaryTools(nameCalls *int) []tool.Tool {
	tools := []tool.Tool{nil}
	for i := range 20 {
		tools = append(tools, &countingTool{name: fmt.Sprintf("tool_%d", i), nameCalls: nameCalls})
	}
	return tools
}

func newTaskTool(t *testing.T, name string) tool.Tool {
	t.Helper()
	taskTool, err := workflowinternal.NewTaskAgentTool(&stubAgent{name: name})
	if err != nil {
		t.Fatalf("NewTaskAgentTool() failed: %v", err)
	}
	return taskTool
}

func newEvent(author string, part *genai.Part) *session.Event {
	return &session.Event{
		Author:      author,
		LLMResponse: model.LLMResponse{Content: &genai.Content{Parts: []*genai.Part{part}}},
	}
}

func functionCallPart(id, name string) *genai.Part {
	return &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: name}}
}

// newChatAgent returns a chat coordinator named coord whose Run emits a partial
// and then a final event, each calling the ordinary tool tool_0.
func newChatAgent(tools []tool.Tool) *llmAgent {
	partial := newEvent("coord", functionCallPart("fc-1", "tool_0"))
	partial.Partial = true
	return &llmAgent{
		Agent: &stubAgent{name: "coord", events: []*session.Event{
			partial,
			newEvent("coord", functionCallPart("fc-1", "tool_0")),
		}},
		State: llminternal.State{Tools: tools},
	}
}

func newChatContext(ctx context.Context, a agent.Agent, sess session.Session) agent.Context {
	return agent.NewContext(icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		Agent:        a,
		Session:      sess,
		InvocationID: "inv-test",
	}))
}

func TestRunChat_NoTaskTools_SkipsSessionScan(t *testing.T) {
	t.Parallel()

	var nameCalls int
	a := newChatAgent(ordinaryTools(&nameCalls))
	sess := &stubSession{events: stubEvents{}}

	var events int
	runChat(a, newChatContext(t.Context(), a, sess), func(_ *session.Event, err error) bool {
		if err != nil {
			t.Errorf("runChat() yielded an unexpected error: %v", err)
		}
		events++
		return true
	})

	if want := 2; events != want {
		t.Errorf("runChat() yielded %d events, want %d", events, want)
	}
	if sess.eventsCalls != 0 {
		t.Errorf("runChat() called Session.Events %d times, want 0", sess.eventsCalls)
	}
}

func TestSafeCanonicalToolsDict_NoTaskTools(t *testing.T) {
	t.Parallel()

	t.Run("ordinary tools only", func(t *testing.T) {
		t.Parallel()

		var nameCalls int
		got := safeCanonicalToolsDict(newChatAgent(ordinaryTools(&nameCalls)))
		if got != nil {
			t.Errorf("safeCanonicalToolsDict() = map of %d tools, want nil", len(got))
		}
		if nameCalls != 0 {
			t.Errorf("safeCanonicalToolsDict() called Tool.Name %d times, want 0", nameCalls)
		}
	})

	t.Run("task tool present", func(t *testing.T) {
		t.Parallel()

		var nameCalls int
		taskTool := newTaskTool(t, "task_agent")
		got := safeCanonicalToolsDict(newChatAgent(append(ordinaryTools(&nameCalls), taskTool)))
		if want := 21; len(got) != want {
			t.Errorf("safeCanonicalToolsDict() = map of %d tools, want %d", len(got), want)
		}
		if got["task_agent"] != taskTool {
			t.Errorf("safeCanonicalToolsDict()[%q] = %T, want the task tool", "task_agent", got["task_agent"])
		}
	})
}

// Not parallel: testing.AllocsPerRun panics while a parallel test is running.
func TestExtractTaskDelegationFCs_EmptyToolsDict(t *testing.T) {
	for _, tc := range []struct {
		name      string
		toolsDict map[string]tool.Tool
	}{
		{name: "nil", toolsDict: nil},
		{name: "empty", toolsDict: map[string]tool.Tool{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ev := newEvent("coord", functionCallPart("fc-1", "tool_0"))
			var got []*genai.FunctionCall
			allocs := testing.AllocsPerRun(100, func() {
				got = extractTaskDelegationFCs(ev, tc.toolsDict)
			})
			if len(got) != 0 {
				t.Errorf("extractTaskDelegationFCs() returned %d function calls, want 0", len(got))
			}
			if allocs != 0 {
				t.Errorf("extractTaskDelegationFCs() allocated %v times per run, want 0", allocs)
			}
		})
	}

	t.Run("task tool present", func(t *testing.T) {
		want := functionCallPart("fc-1", "task_agent")
		toolsDict := map[string]tool.Tool{"task_agent": newTaskTool(t, "task_agent")}
		got := extractTaskDelegationFCs(newEvent("coord", want), toolsDict)
		if len(got) != 1 || got[0] != want.FunctionCall {
			t.Errorf("extractTaskDelegationFCs() returned %d function calls, want only the task delegation", len(got))
		}
	})
}

func BenchmarkRunChat_NoTaskTools(b *testing.B) {
	for _, n := range []int{100, 1000} {
		b.Run(fmt.Sprintf("events=%d", n), func(b *testing.B) {
			// One round is a user message, an ordinary tool call, its
			// response and the model's reply, as a tool-using chat leaves
			// them in the session.
			history := make(stubEvents, 0, n)
			for i := range n / 4 {
				id := fmt.Sprintf("fc-%d", i)
				history = append(history,
					newEvent("user", genai.NewPartFromText("question")),
					newEvent("coord", functionCallPart(id, "tool_0")),
					newEvent("coord", &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id, Name: "tool_0"}}),
					newEvent("coord", genai.NewPartFromText("answer")),
				)
			}
			a := newChatAgent(ordinaryTools(new(int)))
			ctx := newChatContext(b.Context(), a, &stubSession{events: history})
			var events int
			yield := func(*session.Event, error) bool {
				events++
				return true
			}

			b.ReportAllocs()
			for b.Loop() {
				runChat(a, ctx, yield)
			}

			if events == 0 {
				b.Fatal("runChat() yielded no events")
			}
		})
	}
}
