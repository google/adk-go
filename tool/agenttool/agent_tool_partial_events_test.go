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

package agenttool_test

import (
	"iter"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/agenttool"
)

// eventsAgent is a custom agent named "streamer" that yields the events
// build makes, in order.
func eventsAgent(t *testing.T, build func(ctx agent.InvocationContext) []*session.Event) agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{
		Name:        "streamer",
		Description: "yields scripted events",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				for _, ev := range build(ctx) {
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
	return a
}

func streamerEvent(ctx agent.InvocationContext, partial bool, edit func(*session.Event)) *session.Event {
	ev := session.NewEvent(ctx, ctx.InvocationID())
	ev.Author = "streamer"
	ev.Partial = partial
	edit(ev)
	return ev
}

func TestAgentTool_PartialEventsAreIgnored(t *testing.T) {
	thoughtOnly := &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "thinking", Thought: true}}}
	tests := []struct {
		name   string
		events func(ctx agent.InvocationContext) []*session.Event
		want   map[string]any
	}{
		{
			name: "partial_error_message_before_thought_only_reply",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, true, func(ev *session.Event) { ev.ErrorMessage = "partial transient error" }),
					streamerEvent(ctx, false, func(ev *session.Event) { ev.Content = thoughtOnly }),
				}
			},
			want: map[string]any{"result": ""},
		},
		{
			name: "partial_error_code_before_thought_only_reply",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, true, func(ev *session.Event) { ev.ErrorCode = "PARTIAL_ERR" }),
					streamerEvent(ctx, false, func(ev *session.Event) { ev.Content = thoughtOnly }),
				}
			},
			want: map[string]any{"result": ""},
		},
		{
			name: "trailing_partial_chunk_does_not_replace_committed_reply",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, false, func(ev *session.Event) {
						ev.Content = genai.NewContentFromText("step 1 committed", genai.RoleModel)
					}),
					streamerEvent(ctx, true, func(ev *session.Event) {
						ev.Content = genai.NewContentFromText("step 2 uncommitted", genai.RoleModel)
					}),
				}
			},
			want: map[string]any{"result": "step 1 committed"},
		},
		{
			name: "partial_chunks_before_the_aggregated_reply",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, true, func(ev *session.Event) {
						ev.Content = genai.NewContentFromText("hel", genai.RoleModel)
					}),
					streamerEvent(ctx, false, func(ev *session.Event) {
						ev.Content = genai.NewContentFromText("hello", genai.RoleModel)
					}),
				}
			},
			want: map[string]any{"result": "hello"},
		},
		{
			name: "empty_partial_event_returns_empty_result",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, true, func(*session.Event) {}),
				}
			},
			want: map[string]any{"result": ""},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tl := agenttool.New(eventsAgent(t, tc.events), nil).(runnableAgentTool)

			res, _, _, err := runToolInParentRunner(t, tl)
			if err != nil {
				t.Fatalf("Run() error = %v, want nil", err)
			}
			if diff := cmp.Diff(tc.want, res); diff != "" {
				t.Errorf("Run() result diff (-want +got):\n%s", diff)
			}
		})
	}
}

func TestAgentTool_UnclosedPartialStreamReturnsError(t *testing.T) {
	tests := []struct {
		name         string
		events       func(ctx agent.InvocationContext) []*session.Event
		wantErrParts []string
	}{
		{
			name: "partial_only_error_message",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, true, func(ev *session.Event) {
						ev.ErrorMessage = "backend quota exceeded"
					}),
				}
			},
			wantErrParts: []string{`sub-agent "streamer"`, `message: "backend quota exceeded"`},
		},
		{
			name: "partial_only_error_code",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, true, func(ev *session.Event) {
						ev.ErrorCode = "UNAVAILABLE"
					}),
				}
			},
			wantErrParts: []string{`sub-agent "streamer"`, `code: "UNAVAILABLE"`},
		},
		{
			name: "partial_content_then_partial_error",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, true, func(ev *session.Event) {
						ev.Content = genai.NewContentFromText("partial ", genai.RoleModel)
					}),
					streamerEvent(ctx, true, func(ev *session.Event) {
						ev.ErrorCode = "UNAVAILABLE"
						ev.ErrorMessage = "upstream stream reset"
					}),
				}
			},
			wantErrParts: []string{`sub-agent "streamer"`, `code: "UNAVAILABLE"`, `message: "upstream stream reset"`},
		},
		{
			name: "trailing_partial_error_after_committed_reply",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, false, func(ev *session.Event) {
						ev.Content = genai.NewContentFromText("step 1 committed", genai.RoleModel)
					}),
					streamerEvent(ctx, true, func(ev *session.Event) {
						ev.ErrorCode = "UNAVAILABLE"
						ev.ErrorMessage = "upstream stream reset"
					}),
				}
			},
			wantErrParts: []string{`sub-agent "streamer"`, `code: "UNAVAILABLE"`, `message: "upstream stream reset"`},
		},
		{
			name: "partial_only_content",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, true, func(ev *session.Event) {
						ev.Content = genai.NewContentFromText("Hello", genai.RoleModel)
					}),
					streamerEvent(ctx, true, func(ev *session.Event) {
						ev.Content = genai.NewContentFromText("Hello world", genai.RoleModel)
					}),
				}
			},
			wantErrParts: []string{`sub-agent "streamer"`, "partial"},
		},
		{
			name: "partial_content_after_state_only_non_partial_event",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, false, func(ev *session.Event) {
						ev.Actions.StateDelta = map[string]any{"k": "v"}
					}),
					streamerEvent(ctx, true, func(ev *session.Event) {
						ev.Content = genai.NewContentFromText("Hello", genai.RoleModel)
					}),
				}
			},
			wantErrParts: []string{`sub-agent "streamer"`, "partial"},
		},
		{
			name: "partial_content_after_function_response_event",
			events: func(ctx agent.InvocationContext) []*session.Event {
				return []*session.Event{
					streamerEvent(ctx, false, func(ev *session.Event) {
						ev.Content = &genai.Content{
							Role: genai.RoleUser,
							Parts: []*genai.Part{{
								FunctionResponse: &genai.FunctionResponse{
									ID:       "call_1",
									Name:     "lookup",
									Response: map[string]any{"ok": true},
								},
							}},
						}
					}),
					streamerEvent(ctx, true, func(ev *session.Event) {
						ev.Content = genai.NewContentFromText("Hello", genai.RoleModel)
					}),
				}
			},
			wantErrParts: []string{`sub-agent "streamer"`, "partial"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tl := agenttool.New(eventsAgent(t, tc.events), nil).(runnableAgentTool)

			res, _, _, err := runToolInParentRunner(t, tl)
			if err == nil {
				t.Fatalf("Run() = (%v, nil), want error containing %v", res, tc.wantErrParts)
			}
			if res != nil {
				t.Errorf("Run() result = %v, want nil on error", res)
			}
			for _, want := range tc.wantErrParts {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("Run() error = %q, want it to contain %q", err.Error(), want)
				}
			}
		})
	}
}
