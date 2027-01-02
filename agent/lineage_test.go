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

package agent_test

import (
	"context"
	"errors"
	"iter"
	"reflect"
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/plugininternal"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

type brokenLineageContext struct{ context.Context }

func (brokenLineageContext) Value(any) any { panic("unavailable") }

type capturingLineageContext struct {
	context.Context
	key, payload any
}

func (c *capturingLineageContext) Value(key any) any {
	c.key, c.payload = key, c.Context.Value(key)
	return c.payload
}

func runLineageRoot(t *testing.T) agent.InvocationContext {
	t.Helper()
	var body agent.InvocationContext
	root, err := agent.New(agent.Config{
		Name: "root",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			body = ctx
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range root.Run(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: root})) {
		if err != nil {
			t.Fatal(err)
		}
	}
	return body
}

func TestRunLineageRejectsReflectedNode(t *testing.T) {
	node := reflect.New(reflect.TypeFor[agent.RunLineage]().Field(0).Type.Elem())
	if node.NumMethod() != 0 {
		t.Error("reflected lineage node exposes exported methods")
	}
	ctx := &capturingLineageContext{Context: runLineageRoot(t)}
	original, ok := agent.RunLineageFromContext(ctx)
	if !ok || ctx.payload == nil {
		t.Fatal("missing lineage payload in agent body")
	}
	lookup := func(payload any) (agent.RunLineage, bool) {
		return agent.RunLineageFromContext(context.WithValue(t.Context(), ctx.key, payload))
	}
	if got, ok := lookup(node.Interface()); ok || got != (agent.RunLineage{}) {
		t.Error("reflected zero node forged a run lineage")
	}

	// Copy the pointee if the context exposes a pointer, or the value itself otherwise.
	payload := reflect.Indirect(reflect.ValueOf(ctx.payload))
	clone := reflect.New(payload.Type())
	for _, zero := range []any{clone.Interface(), clone.Elem().Interface()} {
		if got, ok := lookup(zero); ok || got != (agent.RunLineage{}) {
			t.Error("reflected zero value forged a run lineage")
		}
	}
	clone.Elem().Set(payload)
	for _, copied := range []any{clone.Interface(), clone.Elem().Interface()} {
		if got, ok := lookup(copied); ok && got != original {
			t.Error("copying the context payload forged a distinct run lineage")
		}
	}
}

func TestRunLineageAbsent(t *testing.T) {
	for _, tc := range []struct {
		name string
		ctx  context.Context
	}{
		{"nil", nil},
		{"unrelated", context.Background()},
		{"panicking_value", context.WithoutCancel(brokenLineageContext{t.Context()})},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got, ok := agent.RunLineageFromContext(tc.ctx); ok || got != (agent.RunLineage{}) {
				t.Error("unexpected run lineage")
			}
		})
	}
	if parent, ok := (agent.RunLineage{}).Parent(); ok || parent != (agent.RunLineage{}) {
		t.Error("zero lineage has a parent")
	}
}

type lockedLineageContext struct {
	context.Context
	mu sync.Mutex
}

func (c *lockedLineageContext) Value(key any) any {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.Context.Value(key)
}

func TestRunLineageParent(t *testing.T) {
	var body agent.InvocationContext
	a, err := agent.New(agent.Config{
		Name: "worker",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			body = ctx
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	run := func(t *testing.T, ctx agent.InvocationContext) agent.RunLineage {
		t.Helper()
		for _, err := range a.Run(ctx) {
			if err != nil {
				t.Fatal(err)
			}
		}
		got, ok := agent.RunLineageFromContext(body)
		if !ok || got == (agent.RunLineage{}) {
			t.Fatal("missing lineage in agent body")
		}
		return got
	}
	ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: a})
	root := run(t, ic)
	worker := body
	if parent, ok := root.Parent(); ok || parent != (agent.RunLineage{}) {
		t.Fatal("root has a parent")
	}
	type depthKey struct{}
	var deep context.Context = worker
	for i := range 512 {
		deep = context.WithValue(deep, depthKey{}, i)
	}
	for _, tc := range []struct {
		name string
		ctx  agent.InvocationContext
		want agent.RunLineage
	}{
		{"invocation", worker.WithContext(worker), root},
		{"value", worker.WithContext(struct{ context.Context }{worker}), root},
		{"without_cancel", worker.WithContext(context.WithoutCancel(context.WithoutCancel(worker))), root},
		{"locked", worker.WithContext(&lockedLineageContext{Context: worker}), root},
		{"deep", worker.WithContext(deep), root},
		{"internal", ic.WithContext(context.WithoutCancel(worker)), root},
		{"severed", worker.WithContext(context.Background()), agent.RunLineage{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			child := run(t, tc.ctx)
			parent, ok := child.Parent()
			if child == root || parent != tc.want || ok != (tc.want != (agent.RunLineage{})) {
				t.Error("child lineage does not follow the supplied context")
			}
		})
	}
}

func TestRunLineageFromToolAndCallback(t *testing.T) {
	root := runLineageRoot(t)
	want, ok := agent.RunLineageFromContext(root)
	if !ok {
		t.Fatal("missing root lineage")
	}
	var got agent.RunLineage
	child, err := agent.New(agent.Config{
		Name: "child",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			got, _ = agent.RunLineageFromContext(ctx)
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		ctx  agent.Context
	}{
		{"tool", agent.NewToolContext(root, "call", nil, nil)},
		{"callback", agent.NewCallbackContext(root, nil)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got = agent.RunLineage{}
			for _, err := range child.Run(tc.ctx) {
				if err != nil {
					t.Fatal(err)
				}
			}
			if got == (agent.RunLineage{}) {
				t.Fatal("missing child lineage")
			}
			if parent, ok := got.Parent(); !ok || parent != want || got == want {
				t.Error("child did not receive a distinct lineage linked to the enclosing agent")
			}
		})
	}
}

func TestRunLineageSharedDispatcher(t *testing.T) {
	newAgent := func(name string, run func(agent.InvocationContext) iter.Seq2[*session.Event, error]) agent.Agent {
		t.Helper()
		a, err := agent.New(agent.Config{Name: name, Run: run})
		if err != nil {
			t.Fatal(err)
		}
		return a
	}
	run := func(a agent.Agent, ctx agent.InvocationContext) {
		for _, err := range a.Run(ctx) {
			if err != nil {
				t.Error(err)
			}
		}
	}

	var rootLineage, worker1, worker2, leafLineage agent.RunLineage
	dispatch := make(chan agent.InvocationContext)
	done := make(chan struct{})
	leaf := newAgent("leaf", func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
		leafLineage, _ = agent.RunLineageFromContext(ctx)
		return func(func(*session.Event, error) bool) {}
	})
	worker := newAgent("worker", func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			if worker1 == (agent.RunLineage{}) {
				worker1, _ = agent.RunLineageFromContext(ctx)
				yield(&session.Event{}, nil)
				return
			}
			worker2, _ = agent.RunLineageFromContext(ctx)
			for _, wrapped := range []context.Context{context.WithoutCancel(ctx), struct{ context.Context }{ctx}} {
				leafLineage = agent.RunLineage{}
				dispatch <- ctx.WithContext(wrapped)
				<-done
				if parent, ok := leafLineage.Parent(); !ok || parent != worker2 || parent == worker1 || parent == rootLineage {
					t.Errorf("leaf dispatched through %T did not inherit the second worker", wrapped)
				}
			}
		}
	})
	root := newAgent("root", func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
		rootLineage, _ = agent.RunLineageFromContext(ctx)
		var wg sync.WaitGroup
		wg.Go(func() {
			for job := range dispatch {
				run(leaf, job)
				done <- struct{}{}
			}
		})
		// Keep the first activation suspended at yield while root starts its sibling.
		for _, err := range worker.Run(ctx) {
			if err != nil {
				t.Error(err)
				break
			}
			run(worker, ctx)
		}
		close(dispatch)
		wg.Wait()
		return func(func(*session.Event, error) bool) {}
	})
	run(root, icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: root}))
	if rootLineage == (agent.RunLineage{}) || worker1 == (agent.RunLineage{}) || worker2 == (agent.RunLineage{}) {
		t.Fatal("missing root or worker activation")
	}
}

func TestRunLineagePerActivation(t *testing.T) {
	seen := make(chan agent.RunLineage, 3)
	a, err := agent.New(agent.Config{
		Name: "worker",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			l, _ := agent.RunLineageFromContext(ctx)
			seen <- l
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	seq := a.Run(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: a}))
	run := func() {
		for _, err := range seq {
			if err != nil {
				t.Error(err)
			}
		}
	}
	run()
	var wg sync.WaitGroup
	wg.Go(run)
	wg.Go(run)
	wg.Wait()
	close(seen)
	runs := make(map[agent.RunLineage]bool)
	for l := range seen {
		runs[l] = true
	}
	if len(runs) != 3 || runs[agent.RunLineage{}] {
		t.Error("reusing an iterator must produce three distinct nonzero lineages")
	}
}

type lineageDecorator struct {
	agent.InvocationContext
	bound *agent.RunLineage
}

func (d lineageDecorator) WithContext(ctx context.Context) agent.InvocationContext {
	*d.bound, _ = agent.RunLineageFromContext(ctx)
	d.InvocationContext = d.InvocationContext.WithContext(ctx)
	return d
}

func TestRunLineageDecoratedCallbacks(t *testing.T) {
	var bound, before, body, onError, after agent.RunLineage
	p, err := plugin.New(plugin.Config{
		Name: "observer",
		OnAgentErrorCallback: func(ctx agent.Context, _ agent.Agent, _ error) {
			onError, _ = agent.RunLineageFromContext(ctx)
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	pm, err := plugininternal.NewPluginManager(plugininternal.PluginConfig{Plugins: []*plugin.Plugin{p}})
	if err != nil {
		t.Fatal(err)
	}
	runErr := errors.New("agent failed")
	a, err := agent.New(agent.Config{
		Name: "worker",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{func(ctx agent.Context) (*genai.Content, error) {
			before, _ = agent.RunLineageFromContext(ctx)
			return nil, nil
		}},
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			body, _ = agent.RunLineageFromContext(ctx)
			return func(yield func(*session.Event, error) bool) { yield(nil, runErr) }
		},
		AfterAgentCallbacks: []agent.AfterAgentCallback{func(ctx agent.Context) (*genai.Content, error) {
			after, _ = agent.RunLineageFromContext(ctx)
			return nil, nil
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	ic := icontext.NewInvocationContext(plugininternal.ToContext(t.Context(), pm), icontext.InvocationContextParams{Agent: a})
	for _, err := range a.Run(lineageDecorator{ic, &bound}) {
		if !errors.Is(err, runErr) {
			t.Fatal("unexpected agent result")
		}
	}
	if body == (agent.RunLineage{}) || bound != body || before != body || after != body || onError != body {
		t.Error("decorator, agent body and callbacks must share one lineage")
	}
}

func TestRunLineageRunnerCallbacks(t *testing.T) {
	var before, modelCall, toolCall, handler, after agent.RunLineage
	probe, err := functiontool.New(functiontool.Config{Name: "probe"}, func(ctx agent.Context, _ struct{}) (struct{}, error) {
		handler, _ = agent.RunLineageFromContext(ctx)
		return struct{}{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name: "root",
		Model: &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromFunctionCall("probe", map[string]any{}, genai.RoleModel),
			genai.NewContentFromText("done", genai.RoleModel),
		}},
		Tools: []tool.Tool{probe},
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{func(ctx agent.Context) (*genai.Content, error) {
			before, _ = agent.RunLineageFromContext(ctx)
			return nil, nil
		}},
		BeforeModelCallbacks: []llmagent.BeforeModelCallback{func(ctx agent.Context, _ *model.LLMRequest) (*model.LLMResponse, error) {
			modelCall, _ = agent.RunLineageFromContext(ctx)
			return nil, nil
		}},
		BeforeToolCallbacks: []llmagent.BeforeToolCallback{func(ctx agent.Context, _ tool.Tool, _ map[string]any) (map[string]any, error) {
			toolCall, _ = agent.RunLineageFromContext(ctx)
			return nil, nil
		}},
		AfterAgentCallbacks: []agent.AfterAgentCallback{func(ctx agent.Context) (*genai.Content, error) {
			after, _ = agent.RunLineageFromContext(ctx)
			return nil, nil
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range testutil.NewTestAgentRunner(t, a).Run(t, "session", "run") {
		if err != nil {
			t.Fatal(err)
		}
	}
	if before == (agent.RunLineage{}) || modelCall != before || toolCall != before || handler != before || after != before {
		t.Error("agent, model and tool callbacks must share one lineage")
	}
	if parent, ok := before.Parent(); ok || parent != (agent.RunLineage{}) {
		t.Error("the runner's synthetic workflow became a parent")
	}
}
