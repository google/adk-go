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

package plugin_test

import (
	"context"
	"iter"
	"slices"
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

func TestFromContext_Empty(t *testing.T) {
	t.Parallel()

	t.Run("nil context", func(t *testing.T) {
		t.Parallel()
		var nilCtx context.Context
		if got := plugin.FromContext(nilCtx); got != nil {
			t.Fatalf("FromContext(nil) = %v, want nil", got)
		}
	})

	t.Run("context without runner", func(t *testing.T) {
		t.Parallel()
		if got := plugin.FromContext(t.Context()); got != nil {
			t.Fatalf("FromContext(empty) = %v, want nil", got)
		}
	})

	t.Run("runner without plugins", func(t *testing.T) {
		t.Parallel()
		var got []*plugin.Plugin
		called := false
		a, err := agent.New(agent.Config{
			Name: "custom",
			Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					called = true
					got = plugin.FromContext(ic)
					ev := session.NewEvent(ic, ic.InvocationID())
					ev.Author = "custom"
					ev.Content = genai.NewContentFromText("ok", genai.RoleModel)
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}
		r := testutil.NewTestAgentRunnerWithPluginManager(t, a, runner.PluginConfig{})
		if _, err := testutil.CollectTextParts(r.Run(t, "sess", "hi")); err != nil {
			t.Fatalf("runner.Run() error = %v", err)
		}
		if !called {
			t.Fatal("custom agent Run was not invoked")
		}
		if got != nil {
			t.Fatalf("FromContext(ic) = %v, want nil", got)
		}
	})
}

func TestFromContext_RunnerPlugins(t *testing.T) {
	t.Parallel()

	var beforeModelCalls []string
	p1, err := plugin.New(plugin.Config{
		Name: "first",
		BeforeModelCallback: func(_ agent.Context, _ *model.LLMRequest) (*model.LLMResponse, error) {
			beforeModelCalls = append(beforeModelCalls, "first")
			return nil, nil
		},
	})
	if err != nil {
		t.Fatalf("plugin.New(first) error = %v", err)
	}
	p2, err := plugin.New(plugin.Config{
		Name: "second",
		BeforeModelCallback: func(_ agent.Context, _ *model.LLMRequest) (*model.LLMResponse, error) {
			beforeModelCalls = append(beforeModelCalls, "second")
			return nil, nil
		},
	})
	if err != nil {
		t.Fatalf("plugin.New(second) error = %v", err)
	}

	type testCtxKey struct{}

	var fromInvocation, fromDerived, fromToolCtx, fromAfterMutation, fromCallback []*plugin.Plugin
	a, err := agent.New(agent.Config{
		Name: "custom",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(cbCtx agent.Context) (*genai.Content, error) {
				fromCallback = plugin.FromContext(cbCtx)
				return nil, nil
			},
		},
		Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				fromInvocation = plugin.FromContext(ic)
				fromDerived = plugin.FromContext(context.WithValue(ic, testCtxKey{}, "v"))
				fromToolCtx = plugin.FromContext(agent.NewToolContext(ic, "fc1", nil, nil))

				// Concurrent reads and slice mutations must stay race-free and isolated.
				var wg sync.WaitGroup
				for range 8 {
					wg.Go(func() {
						got := plugin.FromContext(ic)
						if len(got) > 0 {
							got[0] = nil
						}
					})
				}
				wg.Wait()
				fromAfterMutation = plugin.FromContext(ic)

				cbCtx := agent.NewCallbackContext(ic, nil)
				for _, p := range fromAfterMutation {
					if cb := p.BeforeModelCallback(); cb != nil {
						if _, cbErr := cb(cbCtx, &model.LLMRequest{}); cbErr != nil {
							yield(nil, cbErr)
							return
						}
					}
				}

				ev := session.NewEvent(ic, ic.InvocationID())
				ev.Author = "custom"
				ev.Content = genai.NewContentFromText("done", genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}

	r := testutil.NewTestAgentRunnerWithPluginManager(t, a, runner.PluginConfig{
		Plugins: []*plugin.Plugin{p1, p2},
	})
	if _, err := testutil.CollectTextParts(r.Run(t, "sess", "hi")); err != nil {
		t.Fatalf("runner.Run() error = %v", err)
	}

	want := []*plugin.Plugin{p1, p2}
	assertPluginSliceEqual(t, "FromContext(invocation)", fromInvocation, want)
	assertPluginSliceEqual(t, "FromContext(derived)", fromDerived, want)
	assertPluginSliceEqual(t, "FromContext(toolCtx)", fromToolCtx, want)
	assertPluginSliceEqual(t, "FromContext(after mutation)", fromAfterMutation, want)
	assertPluginSliceEqual(t, "FromContext(callback)", fromCallback, want)
	if !slices.Equal(beforeModelCalls, []string{"first", "second"}) {
		t.Fatalf("BeforeModelCallback order = %v, want [first second]", beforeModelCalls)
	}
}

func TestFromContext_InheritedByAgentTool(t *testing.T) {
	t.Parallel()

	p1, err := plugin.New(plugin.Config{Name: "parent-p1"})
	if err != nil {
		t.Fatalf("plugin.New(parent-p1) error = %v", err)
	}
	p2, err := plugin.New(plugin.Config{Name: "parent-p2"})
	if err != nil {
		t.Fatalf("plugin.New(parent-p2) error = %v", err)
	}

	var gotInSub []*plugin.Plugin
	sub, err := agent.New(agent.Config{
		Name:        "sub_custom",
		Description: "custom sub-agent",
		Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				gotInSub = plugin.FromContext(ic)
				ev := session.NewEvent(ic, ic.InvocationID())
				ev.Author = "sub_custom"
				ev.Content = genai.NewContentFromText("sub done", genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New(sub) error = %v", err)
	}

	parentModel := &testutil.MockModel{
		Responses: []*genai.Content{
			{
				Role: genai.RoleModel,
				Parts: []*genai.Part{
					{FunctionCall: &genai.FunctionCall{Name: "sub_custom", Args: map[string]any{"request": "go"}}},
				},
			},
			genai.NewContentFromText("all done", genai.RoleModel),
		},
	}
	parent, err := llmagent.New(llmagent.Config{
		Name:  "parent",
		Model: parentModel,
		Tools: []tool.Tool{agenttool.New(sub, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(parent) error = %v", err)
	}

	r := testutil.NewTestAgentRunnerWithPluginManager(t, parent, runner.PluginConfig{
		Plugins: []*plugin.Plugin{p1, p2},
	})
	if _, err := testutil.CollectTextParts(r.Run(t, "sess", "delegate")); err != nil {
		t.Fatalf("runner.Run() error = %v", err)
	}

	assertPluginSliceEqual(t, "FromContext(sub_custom)", gotInSub, []*plugin.Plugin{p1, p2})
}

func assertPluginSliceEqual(t *testing.T, label string, got, want []*plugin.Plugin) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len = %d, want %d", label, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s[%d] = %p, want %p", label, i, got[i], want[i])
		}
	}
}
