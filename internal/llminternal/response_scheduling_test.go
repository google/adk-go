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
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolutils"
)

// rsHandle runs calls through f.handleFunctionCalls with tools and returns the
// merged response event.
func rsHandle(t *testing.T, f *Flow, tools map[string]tool.Tool, calls ...*genai.FunctionCall) *session.Event {
	t.Helper()
	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{InvocationID: "inv_1", Agent: &mockAgent{name: "agent_1"}})
	parts := make([]*genai.Part, len(calls))
	for i, c := range calls {
		parts[i] = &genai.Part{FunctionCall: c}
	}
	ev, err := f.handleFunctionCalls(ctx, tools, &model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: parts}}, nil, nil)
	if err != nil {
		t.Fatalf("handleFunctionCalls() error = %v", err)
	}
	if ev == nil {
		t.Fatal("handleFunctionCalls() returned no function response event")
	}
	return ev
}

// rsMust returns a function that returns the tool it is given, failing t on
// an error.
func rsMust(t *testing.T) func(tool.Tool, error) tool.Tool {
	return func(tl tool.Tool, err error) tool.Tool {
		t.Helper()
		if err != nil {
			t.Fatalf("building tool: %v", err)
		}
		return tl
	}
}

// rsWrapOne returns the one tool ts lists.
func rsWrapOne(t *testing.T, ts tool.Toolset) tool.Tool {
	t.Helper()
	tools, err := ts.Tools(nil)
	if err != nil || len(tools) != 1 {
		t.Fatalf("Tools() = %v, %v; want one tool", tools, err)
	}
	return tools[0]
}

// rsToolset lists tools on every call.
type rsToolset []tool.Tool

func (rsToolset) Name() string                                       { return "rs_toolset" }
func (l rsToolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) { return l, nil }

// rsScheduled is a function tool outside functiontool with a scheduling.
type rsScheduled struct {
	name       string
	scheduling genai.FunctionResponseScheduling
}

func (s *rsScheduled) Name() string        { return s.name }
func (s *rsScheduled) Description() string { return "scheduled" }
func (s *rsScheduled) IsLongRunning() bool { return false }
func (s *rsScheduled) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{Name: s.name}
}

func (s *rsScheduled) ProcessRequest(_ agent.Context, req *model.LLMRequest) error {
	return toolutils.PackTool(req, s)
}

func (*rsScheduled) Run(agent.Context, any) (map[string]any, error) {
	return map[string]any{"ok": true}, nil
}

func (s *rsScheduled) ResponseScheduling() genai.FunctionResponseScheduling { return s.scheduling }

func rsSchedulingOf(ev *session.Event) []genai.FunctionResponseScheduling {
	var got []genai.FunctionResponseScheduling
	for _, p := range ev.LLMResponse.Content.Parts {
		got = append(got, p.FunctionResponse.Scheduling)
	}
	return got
}

// TestResponseScheduling_EveryToolKindInParallel checks that each function
// response of a turn carries the scheduling of the tool that answered it, and
// none for a tool without one or an unknown name. It fails if the flow stops
// copying the value, or copies one call's value onto another's response.
func TestResponseScheduling_EveryToolKindInParallel(t *testing.T) {
	whenIdle := rsMust(t)(functiontool.New(functiontool.Config{Name: "when_idle_tool", Description: "w", ResponseScheduling: genai.FunctionResponseSchedulingWhenIdle},
		func(agent.Context, struct{}) (map[string]any, error) { return map[string]any{"ok": true}, nil }))
	interrupt := rsMust(t)(functiontool.NewStreaming(functiontool.Config{Name: "interrupt_stream", Description: "i", ResponseScheduling: genai.FunctionResponseSchedulingInterrupt},
		func(agent.Context, struct{}) iter.Seq2[string, error] {
			return func(yield func(string, error) bool) { yield("chunk", nil) }
		}))
	custom := &rsScheduled{name: "custom_silent", scheduling: genai.FunctionResponseSchedulingSilent}
	plain := rsMust(t)(functiontool.New(functiontool.Config{Name: "default_tool", Description: "d"},
		func(agent.Context, struct{}) (string, error) { return "x", nil }))
	tools := map[string]tool.Tool{"when_idle_tool": whenIdle, "interrupt_stream": interrupt, "custom_silent": custom, "default_tool": plain}

	ev := rsHandle(t, &Flow{}, tools,
		&genai.FunctionCall{ID: "c1", Name: "when_idle_tool", Args: map[string]any{}},
		&genai.FunctionCall{ID: "c2", Name: "interrupt_stream", Args: map[string]any{}},
		&genai.FunctionCall{ID: "c3", Name: "custom_silent", Args: map[string]any{}},
		&genai.FunctionCall{ID: "c4", Name: "default_tool", Args: map[string]any{}},
		&genai.FunctionCall{ID: "c5", Name: "unknown_tool", Args: map[string]any{}},
	)

	want := []genai.FunctionResponseScheduling{genai.FunctionResponseSchedulingWhenIdle, genai.FunctionResponseSchedulingInterrupt, genai.FunctionResponseSchedulingSilent, "", ""}
	if diff := cmp.Diff(want, rsSchedulingOf(ev)); diff != "" {
		t.Errorf("Scheduling mismatch (-want +got):\n%s", diff)
	}
}

// TestResponseScheduling_EverySourceOfTheResult checks that the tool's
// scheduling reaches the response whatever produced the result: the tool, a
// callback, or a confirmation gate. It fails if a path builds its response
// without the tool's scheduling.
func TestResponseScheduling_EverySourceOfTheResult(t *testing.T) {
	silentNew := func(t *testing.T, result map[string]any, err error) tool.Tool {
		return rsMust(t)(functiontool.New(functiontool.Config{Name: "silent_tool", Description: "silent", ResponseScheduling: genai.FunctionResponseSchedulingSilent},
			func(agent.Context, struct{}) (map[string]any, error) { return result, err }))
	}
	for _, tc := range []struct {
		name string
		tool func(*testing.T) tool.Tool
		flow Flow
	}{
		{name: "handler result", tool: func(t *testing.T) tool.Tool { return silentNew(t, map[string]any{"ok": true}, nil) }},
		{
			name: "handler error",
			tool: func(t *testing.T) tool.Tool { return silentNew(t, nil, errors.New("boom")) },
		},
		{
			name: "before-tool callback answer",
			tool: func(t *testing.T) tool.Tool { return silentNew(t, map[string]any{"ok": true}, nil) },
			flow: Flow{BeforeToolCallbacks: []BeforeToolCallback{func(agent.Context, tool.Tool, map[string]any) (map[string]any, error) {
				return map[string]any{"from": "before"}, nil
			}}},
		},
		{
			name: "on-tool-error callback answer",
			tool: func(t *testing.T) tool.Tool { return silentNew(t, nil, errors.New("boom")) },
			flow: Flow{OnToolErrorCallbacks: []OnToolErrorCallback{func(agent.Context, tool.Tool, map[string]any, error) (map[string]any, error) {
				return map[string]any{"recovered": true}, nil
			}}},
		},
		{
			name: "after-tool callback answer",
			tool: func(t *testing.T) tool.Tool { return silentNew(t, map[string]any{"ok": true}, nil) },
			flow: Flow{AfterToolCallbacks: []AfterToolCallback{func(agent.Context, tool.Tool, map[string]any, map[string]any, error) (map[string]any, error) {
				return map[string]any{"from": "after"}, nil
			}}},
		},
		{
			name: "confirmation gate of a function tool",
			tool: func(t *testing.T) tool.Tool {
				return rsWrapOne(t, tool.WithConfirmation(rsToolset{silentNew(t, map[string]any{"ok": true}, nil)}, true, nil))
			},
		},
		{
			name: "confirmation gate of a streaming tool",
			tool: func(t *testing.T) tool.Tool {
				stream := rsMust(t)(functiontool.NewStreaming(functiontool.Config{Name: "silent_tool", Description: "s", ResponseScheduling: genai.FunctionResponseSchedulingSilent},
					func(agent.Context, struct{}) iter.Seq2[string, error] {
						return func(yield func(string, error) bool) { yield("chunk", nil) }
					}))
				return rsWrapOne(t, tool.WithConfirmation(rsToolset{stream}, true, nil))
			},
		},
		{
			name: "result holding a scheduling key",
			tool: func(t *testing.T) tool.Tool {
				return silentNew(t, map[string]any{"scheduling": "INTERRUPT", "ok": true}, nil)
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := tc.flow

			ev := rsHandle(t, &f, map[string]tool.Tool{"silent_tool": tc.tool(t)}, &genai.FunctionCall{ID: "call-1", Name: "silent_tool", Args: map[string]any{}})

			if diff := cmp.Diff([]genai.FunctionResponseScheduling{genai.FunctionResponseSchedulingSilent}, rsSchedulingOf(ev)); diff != "" {
				t.Errorf("Scheduling mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
