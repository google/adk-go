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
	"sync"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// pluginLog records, per hook, the agent, tool or event author a plugin saw.
type pluginLog struct {
	mu           sync.Mutex
	beforeAgents []string
	afterAgents  []string
	beforeModels []string
	afterModels  []string
	beforeTools  []string
	afterTools   []string
	onEvents     []string
}

func (l *pluginLog) add(list *[]string, v string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	*list = append(*list, v)
}

func newRecordingPlugin(t *testing.T, rec *pluginLog) *plugin.Plugin {
	t.Helper()
	pl, err := plugin.New(plugin.Config{
		Name: "tracking",
		BeforeAgentCallback: func(ctx agent.Context) (*genai.Content, error) {
			rec.add(&rec.beforeAgents, ctx.AgentName())
			return nil, nil
		},
		AfterAgentCallback: func(ctx agent.Context) (*genai.Content, error) {
			rec.add(&rec.afterAgents, ctx.AgentName())
			return nil, nil
		},
		BeforeModelCallback: func(ctx agent.Context, _ *model.LLMRequest) (*model.LLMResponse, error) {
			rec.add(&rec.beforeModels, ctx.AgentName())
			return nil, nil
		},
		AfterModelCallback: func(ctx agent.Context, _ *model.LLMResponse, _ error) (*model.LLMResponse, error) {
			rec.add(&rec.afterModels, ctx.AgentName())
			return nil, nil
		},
		BeforeToolCallback: func(_ agent.Context, tl tool.Tool, _ map[string]any) (map[string]any, error) {
			rec.add(&rec.beforeTools, tl.Name())
			return nil, nil
		},
		AfterToolCallback: func(_ agent.Context, tl tool.Tool, _, _ map[string]any, _ error) (map[string]any, error) {
			rec.add(&rec.afterTools, tl.Name())
			return nil, nil
		},
		OnEventCallback: func(_ agent.InvocationContext, ev *session.Event) (*session.Event, error) {
			rec.add(&rec.onEvents, ev.Author)
			return nil, nil
		},
	})
	if err != nil {
		t.Fatalf("plugin.New() error = %v", err)
	}
	return pl
}

func newPluginTestAgent(t *testing.T, cfg llmagent.Config) agent.Agent {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q) error = %v", cfg.Name, err)
	}
	return a
}

// innerFunctionTool is a function tool named "inner_tool" that records that
// it ran.
func innerFunctionTool(t *testing.T, called *atomic.Bool) tool.Tool {
	t.Helper()
	innerTool, err := functiontool.New(functiontool.Config{
		Name:        "inner_tool",
		Description: "inner tool",
	}, func(agent.Context, struct{}) (map[string]any, error) {
		called.Store(true)
		return map[string]any{"ok": true}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	return innerTool
}

// runWithRecordingPlugin runs root once under a runner whose only plugin
// records into the returned log, and returns the text of the last event that
// has some.
func runWithRecordingPlugin(t *testing.T, root agent.Agent) (*pluginLog, string) {
	t.Helper()
	rec := &pluginLog{}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             root,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{newRecordingPlugin(t, rec)}},
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	var finalText string
	for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if ev.Content != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0].Text != "" {
			finalText = ev.Content.Parts[0].Text
		}
	}
	return rec, finalText
}

func TestAgentTool_DisablePlugins(t *testing.T) {
	t.Run("disabled_sub_agent_runs_without_plugins", func(t *testing.T) {
		var innerToolCalled atomic.Bool
		sub := newPluginTestAgent(t, llmagent.Config{
			Name:        "sub_agent",
			Description: "isolated sub-agent",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c_inner", "inner_tool", map[string]any{}),
				genai.NewContentFromText("sub done", genai.RoleModel),
			}},
			Tools: []tool.Tool{innerFunctionTool(t, &innerToolCalled)},
		})
		parent := newPluginTestAgent(t, llmagent.Config{
			Name: "parent",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c_sub", "sub_agent", map[string]any{"request": "delegated"}),
				genai.NewContentFromText("parent done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(sub, &agenttool.Config{DisablePlugins: true})},
		})

		rec, finalText := runWithRecordingPlugin(t, parent)

		if !innerToolCalled.Load() {
			t.Fatal("inner_tool was not executed")
		}
		if finalText != "parent done" {
			t.Errorf("finalText = %q, want %q", finalText, "parent done")
		}
		if diff := cmp.Diff([]string{"sub_agent"}, rec.beforeTools); diff != "" {
			t.Errorf("beforeTools diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"sub_agent"}, rec.afterTools); diff != "" {
			t.Errorf("afterTools diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"parent"}, rec.beforeAgents); diff != "" {
			t.Errorf("beforeAgents diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"parent"}, rec.afterAgents); diff != "" {
			t.Errorf("afterAgents diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"parent", "parent"}, rec.beforeModels); diff != "" {
			t.Errorf("beforeModels diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"parent", "parent"}, rec.afterModels); diff != "" {
			t.Errorf("afterModels diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"parent", "parent", "parent"}, rec.onEvents); diff != "" {
			t.Errorf("onEvents diff (-want +got):\n%s", diff)
		}
	})

	t.Run("inheriting_middle_then_disabled_leaf", func(t *testing.T) {
		var innerToolCalled atomic.Bool
		leaf := newPluginTestAgent(t, llmagent.Config{
			Name:        "leaf",
			Description: "isolated leaf",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c_inner", "inner_tool", map[string]any{}),
				genai.NewContentFromText("leaf done", genai.RoleModel),
			}},
			Tools: []tool.Tool{innerFunctionTool(t, &innerToolCalled)},
		})
		middle := newPluginTestAgent(t, llmagent.Config{
			Name:        "middle",
			Description: "inheriting middle",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c_leaf", "leaf", map[string]any{"request": "to leaf"}),
				genai.NewContentFromText("middle done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(leaf, &agenttool.Config{DisablePlugins: true})},
		})
		parent := newPluginTestAgent(t, llmagent.Config{
			Name: "parent",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c_mid", "middle", map[string]any{"request": "to middle"}),
				genai.NewContentFromText("parent done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(middle, &agenttool.Config{DisablePlugins: false})},
		})

		rec, _ := runWithRecordingPlugin(t, parent)

		if !innerToolCalled.Load() {
			t.Fatal("inner_tool was not executed")
		}
		if diff := cmp.Diff([]string{"parent", "middle"}, rec.beforeAgents); diff != "" {
			t.Errorf("beforeAgents diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"middle", "leaf"}, rec.beforeTools); diff != "" {
			t.Errorf("beforeTools diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"leaf", "middle"}, rec.afterTools); diff != "" {
			t.Errorf("afterTools diff (-want +got):\n%s", diff)
		}
		// The middle agent's call, the leaf tool's response and its final
		// reply reach the inherited plugin; nothing from the leaf does.
		if diff := cmp.Diff([]string{"parent", "middle", "middle", "middle", "parent", "parent"}, rec.onEvents); diff != "" {
			t.Errorf("onEvents diff (-want +got):\n%s", diff)
		}
	})

	t.Run("disabled_middle_then_inheriting_leaf", func(t *testing.T) {
		var leafRan atomic.Bool
		leaf, err := agent.New(agent.Config{
			Name:        "leaf",
			Description: "leaf agent",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					leafRan.Store(true)
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "leaf"
					ev.Content = genai.NewContentFromText("leaf done", genai.RoleModel)
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}
		middle := newPluginTestAgent(t, llmagent.Config{
			Name:        "middle",
			Description: "isolated middle",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c_leaf", "leaf", map[string]any{"request": "to leaf"}),
				genai.NewContentFromText("middle done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(leaf, nil)},
		})
		parent := newPluginTestAgent(t, llmagent.Config{
			Name: "parent",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c_mid", "middle", map[string]any{"request": "to middle"}),
				genai.NewContentFromText("parent done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(middle, &agenttool.Config{DisablePlugins: true})},
		})

		rec, _ := runWithRecordingPlugin(t, parent)

		if !leafRan.Load() {
			t.Fatal("leaf agent did not run")
		}
		if diff := cmp.Diff([]string{"parent"}, rec.beforeAgents); diff != "" {
			t.Errorf("beforeAgents diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"middle"}, rec.beforeTools); diff != "" {
			t.Errorf("beforeTools diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"middle"}, rec.afterTools); diff != "" {
			t.Errorf("afterTools diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"parent", "parent", "parent"}, rec.onEvents); diff != "" {
			t.Errorf("onEvents diff (-want +got):\n%s", diff)
		}
	})
}
