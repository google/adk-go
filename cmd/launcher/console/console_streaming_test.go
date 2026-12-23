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

package console

import (
	"context"
	"fmt"
	"iter"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// scriptedModel answers each request with the next list of responses.
type scriptedModel struct {
	turns [][]*model.LLMResponse
	calls int
}

func (m *scriptedModel) Name() string { return "scripted" }

func (m *scriptedModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *scriptedModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if m.calls >= len(m.turns) {
			yield(nil, fmt.Errorf("unexpected model call %d", m.calls+1))
			return
		}
		turn := m.turns[m.calls]
		m.calls++
		for _, resp := range turn {
			if !yield(resp, nil) {
				return
			}
		}
	}
}

func modelResponse(partial bool, parts ...*genai.Part) *model.LLMResponse {
	return &model.LLMResponse{Content: genai.NewContentFromParts(parts, genai.RoleModel), Partial: partial}
}

// TestConsoleStreamingPrintsToolTurnTextOnce pins that text the model streams
// before a tool call, and the answer it streams after it, are each printed
// once: the complete response that ends a stream repeats its partial text.
func TestConsoleStreamingPrintsToolTurnTextOnce(t *testing.T) {
	for _, longRunning := range []bool{false, true} {
		t.Run(fmt.Sprintf("long_running=%t", longRunning), func(t *testing.T) {
			lookup, err := functiontool.New(functiontool.Config{
				Name:          "lookup",
				Description:   "looks something up",
				IsLongRunning: longRunning,
			}, func(agent.Context, struct{}) (map[string]any, error) {
				return map[string]any{"result": "sunny"}, nil
			})
			if err != nil {
				t.Fatalf("functiontool.New() error = %v", err)
			}
			call := func() *genai.Part { return genai.NewPartFromFunctionCall("lookup", map[string]any{}) }
			a, err := llmagent.New(llmagent.Config{
				Name: "assistant",
				Model: &scriptedModel{turns: [][]*model.LLMResponse{
					{
						modelResponse(true, genai.NewPartFromText("Let me ")),
						modelResponse(true, genai.NewPartFromText("check. ")),
						modelResponse(true, call()),
						modelResponse(false, genai.NewPartFromText("Let me check. "), call()),
					},
					{
						modelResponse(true, genai.NewPartFromText("It is ")),
						modelResponse(true, genai.NewPartFromText("sunny.")),
						modelResponse(false, genai.NewPartFromText("It is sunny.")),
					},
				}},
				Tools: []tool.Tool{lookup},
			})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}

			out := runConsole(t, &launcher.Config{
				AgentLoader:    agent.NewSingleLoader(a),
				SessionService: session.InMemoryService(),
			}, "hi\n", "-streaming_mode=sse")

			for _, text := range []string{"Let me check. ", "It is sunny."} {
				if got := strings.Count(out, text); got != 1 {
					t.Errorf("console printed %q %d times, want once. Output:\n%s", text, got, out)
				}
			}
		})
	}
}

// TestConsoleStreamingMatchesCompleteResponseToItsStream pins which streamed
// text a complete response is compared with when a turn holds several streams.
func TestConsoleStreamingMatchesCompleteResponseToItsStream(t *testing.T) {
	type step struct {
		author, branch string
		partial        bool
		part           *genai.Part
	}
	text := genai.NewPartFromText
	tests := []struct {
		name  string
		steps []step
		want  string
	}{
		{
			name: "interleaved branches of one author",
			steps: []step{
				{"a", "root.1", true, text("<one>")},
				{"a", "root.2", true, text("<two>")},
				{"a", "root.1", false, text("<one>")},
				{"a", "root.2", false, text("<two>")},
			},
			want: "<one><two>",
		},
		{
			name: "interleaved authors on one branch",
			steps: []step{
				{"a", "root", true, text("<one>")},
				{"b", "root", true, text("<two>")},
				{"a", "root", false, text("<one>")},
				{"b", "root", false, text("<two>")},
			},
			want: "<one><two>",
		},
		{
			// A remote parallel agent's events all carry the remote agent's own
			// author and branch, so a sibling's tool call can land mid-stream.
			name: "event without text inside a stream",
			steps: []step{
				{"a", "root", true, text("It is ")},
				{"a", "root", false, genai.NewPartFromFunctionCall("lookup", nil)},
				{"a", "root", true, text("sunny.")},
				{"a", "root", false, text("It is sunny.")},
			},
			want: "It is sunny.",
		},
		{
			name: "complete response that was not streamed",
			steps: []step{
				{"a", "root", true, text("<one>")},
				{"a", "root", false, text("<one>")},
				{"a", "root", false, text("<two>")},
			},
			want: "<one><two>",
		},
		{
			name: "complete response that differs from its stream",
			steps: []step{
				{"a", "root", true, text("<draft>")},
				{"a", "root", false, text("<rewritten>")},
			},
			want: "<draft><rewritten>",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			a, err := agent.New(agent.Config{
				Name: "root",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						for _, s := range tc.steps {
							ev := session.NewEvent(ctx, ctx.InvocationID())
							ev.Author, ev.Branch = s.author, s.branch
							ev.LLMResponse = *modelResponse(s.partial, s.part)
							if !yield(ev, nil) {
								return
							}
						}
					}
				},
			})
			if err != nil {
				t.Fatalf("agent.New() error = %v", err)
			}

			out := runConsole(t, &launcher.Config{
				AgentLoader:    agent.NewSingleLoader(a),
				SessionService: session.InMemoryService(),
			}, "hi\n", "-streaming_mode=sse")

			if want := "Agent -> " + tc.want + "\n"; !strings.Contains(out, want) {
				t.Errorf("console output = %q, want it to contain %q", out, want)
			}
		})
	}
}
