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

package llmagent_test

import (
	"context"
	"iter"
	"sync"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// toolsetLLM is a model that records each request and answers with the next
// content of its script, or "ok" once the script runs out.
type toolsetLLM struct {
	name    string
	backend genai.Backend

	mu       sync.Mutex
	requests []*model.LLMRequest
	script   []*genai.Content
}

func (m *toolsetLLM) Name() string { return m.name }

func (m *toolsetLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *toolsetLLM) GetGoogleLLMVariant() genai.Backend { return m.backend }

func (m *toolsetLLM) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	m.mu.Lock()
	m.requests = append(m.requests, req)
	content := genai.NewContentFromText("ok", genai.RoleModel)
	if len(m.script) > 0 {
		content, m.script = m.script[0], m.script[1:]
	}
	m.mu.Unlock()
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{Content: content, FinishReason: genai.FinishReasonStop}, nil)
	}
}

// ctTool returns a function tool named name, which offers the model its
// declaration.
func ctTool(t *testing.T, name string) tool.Tool {
	t.Helper()
	tl, err := functiontool.New(functiontool.Config{Name: name, Description: name + " tool"},
		func(agent.Context, struct{}) (map[string]any, error) { return map[string]any{}, nil })
	if err != nil {
		t.Fatalf("functiontool.New(%q): %v", name, err)
	}
	return tl
}

// ctToolset lists tools and fails with err when err is set; a failing
// ctToolset with tools returns them alongside its error. onList, when set,
// runs first with the context the toolset received.
type ctToolset struct {
	name   string
	tools  []tool.Tool
	err    error
	onList func(agent.ReadonlyContext)
}

func (s *ctToolset) Name() string { return s.name }

func (s *ctToolset) Tools(ctx agent.ReadonlyContext) ([]tool.Tool, error) {
	if s.onList != nil {
		s.onList(ctx)
	}
	return s.tools, s.err
}

// ctBarrier returns two listing hooks that each return only once both have
// started, so two toolsets carrying them finish only when listed at the same
// time. A hook that waits 5 seconds for the other reports a test error and
// returns.
func ctBarrier(t *testing.T) (first, second func(agent.ReadonlyContext)) {
	t.Helper()
	firstStarted, secondStarted := make(chan struct{}), make(chan struct{})
	hook := func(own, other chan struct{}) func(agent.ReadonlyContext) {
		var once sync.Once
		return func(agent.ReadonlyContext) {
			once.Do(func() { close(own) })
			select {
			case <-other:
			case <-time.After(5 * time.Second):
				t.Error("a toolset waited 5s for the other to start listing; toolsets are listed one after another")
			}
		}
	}
	return hook(firstStarted, secondStarted), hook(secondStarted, firstStarted)
}

// declaredOrderToolsets places plain tools before, between and after
// toolsets, in Config.Toolsets through tool.AsToolset.
func declaredOrderToolsets(t *testing.T) []tool.Toolset {
	t.Helper()
	return []tool.Toolset{
		tool.AsToolset(ctTool(t, "plain_1")),
		&ctToolset{name: "ts1", tools: []tool.Tool{ctTool(t, "ts1_a"), ctTool(t, "ts1_b")}},
		&ctToolset{name: "ts2", tools: []tool.Tool{ctTool(t, "ts2_a")}},
		tool.AsToolset(ctTool(t, "plain_2")),
	}
}

func newLLMAgent(t *testing.T, cfg llmagent.Config) agent.Agent {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q): %v", cfg.Name, err)
	}
	return a
}

// runAgent runs root once through a runner on a new session with the user
// message "hi", and returns the events of the run.
func runAgent(t *testing.T, root agent.Agent) []*session.Event {
	t.Helper()
	ctx := t.Context()
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	resp, err := svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u"})
	if err != nil {
		t.Fatal(err)
	}
	var events []*session.Event
	for ev, err := range r.Run(ctx, "u", resp.Session.ID(), genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		events = append(events, ev)
	}
	return events
}
