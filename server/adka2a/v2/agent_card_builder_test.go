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

package adka2a

import (
	"context"
	"errors"
	"log/slog"
	"strings"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/agent/workflowagents/loopagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/exampletool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/workflow"
)

// Fixtures.

func customAgent(t *testing.T, name, description string) agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{Name: name, Description: description})
	if err != nil {
		t.Fatalf("agent.New(%q) error = %v", name, err)
	}
	return a
}

func llmAgent(t *testing.T, cfg llmagent.Config) agent.Agent {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q) error = %v", cfg.Name, err)
	}
	return a
}

type cardToolArgs struct{}

func cardTool(t *testing.T, cfg functiontool.Config) tool.Tool {
	t.Helper()
	ft, err := functiontool.New(cfg, func(agent.Context, cardToolArgs) (map[string]any, error) {
		return nil, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(%q) error = %v", cfg.Name, err)
	}
	return ft
}

func agentNode(t *testing.T, a agent.Agent) *workflow.AgentNode {
	t.Helper()
	n, err := workflow.NewAgentNode(a, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("workflow.NewAgentNode(%q) error = %v", a.Name(), err)
	}
	return n
}

func workflowAgent(t *testing.T, cfg workflowagent.Config) agent.Agent {
	t.Helper()
	a, err := workflowagent.New(cfg)
	if err != nil {
		t.Fatalf("workflowagent.New(%q) error = %v", cfg.Name, err)
	}
	return a
}

// buildCard builds the card of cfg with a background context and fails the
// test on any error.
func buildCard(t *testing.T, cfg AgentCardBuilderConfig) *a2a.AgentCard {
	t.Helper()
	b, err := NewAgentCardBuilder(cfg)
	if err != nil {
		t.Fatalf("NewAgentCardBuilder() error = %v", err)
	}
	card, err := b.Build(context.Background())
	if err != nil {
		t.Fatalf("Build() error = %v", err)
	}
	return card
}

func skillIDs(skills []a2a.AgentSkill) []string {
	ids := []string{}
	for _, s := range skills {
		ids = append(ids, s.ID)
	}
	return ids
}

func skillByID(t *testing.T, skills []a2a.AgentSkill, id string) a2a.AgentSkill {
	t.Helper()
	for _, s := range skills {
		if s.ID == id {
			return s
		}
	}
	t.Fatalf("no skill %q in %v", id, skillIDs(skills))
	return a2a.AgentSkill{}
}

// fakeToolset lists tools, or fails with err, or runs list when it is set.
type fakeToolset struct {
	tools []tool.Tool
	err   error
	list  func(ctx agent.ReadonlyContext) ([]tool.Tool, error)
}

func (*fakeToolset) Name() string { return "fake_toolset" }

func (f *fakeToolset) Tools(ctx agent.ReadonlyContext) ([]tool.Tool, error) {
	if f.list != nil {
		return f.list(ctx)
	}
	return f.tools, f.err
}

// failingProvider is an example provider that must never be called.
type failingProvider struct{ t *testing.T }

func (p failingProvider) Examples(context.Context, string) ([]*exampletool.Example, error) {
	p.t.Error("Provider.Examples called while building a card")
	return nil, errors.New("not expected")
}

// recordingHandler is a slog.Handler that keeps every record.
type recordingHandler struct {
	mu      sync.Mutex
	records []slog.Record
}

func (*recordingHandler) Enabled(context.Context, slog.Level) bool { return true }

func (h *recordingHandler) Handle(_ context.Context, r slog.Record) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.records = append(h.records, r.Clone())
	return nil
}

func (h *recordingHandler) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *recordingHandler) WithGroup(string) slog.Handler      { return h }

func recordAttrs(r slog.Record) map[string]string {
	attrs := map[string]string{}
	r.Attrs(func(a slog.Attr) bool {
		attrs[a.Key] = a.Value.String()
		return true
	})
	return attrs
}

func TestAgentCardBuilder_NilAgent(t *testing.T) {
	b, err := NewAgentCardBuilder(AgentCardBuilderConfig{})
	if b != nil {
		t.Errorf("NewAgentCardBuilder() builder = %v, want nil", b)
	}
	if err == nil || !strings.Contains(err.Error(), "Agent must not be nil") {
		t.Errorf("NewAgentCardBuilder() error = %v, want one containing %q", err, "Agent must not be nil")
	}
}

func TestAgentCardBuilder_Defaults(t *testing.T) {
	got := buildCard(t, AgentCardBuilderConfig{Agent: customAgent(t, "a", "")})
	want := &a2a.AgentCard{
		Name:        "a",
		Description: "An ADK Agent",
		Version:     "0.0.1",
		SupportedInterfaces: []*a2a.AgentInterface{{
			URL:             "http://localhost:80/a2a",
			ProtocolBinding: a2a.TransportProtocolJSONRPC,
			ProtocolVersion: a2a.Version,
		}},
		Capabilities:       a2a.AgentCapabilities{Streaming: true},
		DefaultInputModes:  []string{"text/plain"},
		DefaultOutputModes: []string{"text/plain"},
		Skills: []a2a.AgentSkill{
			{ID: "a", Name: "custom", Description: "A custom agent", Tags: []string{"custom_agent"}},
		},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Build() mismatch (-want +got):\n%s", diff)
	}
}

func TestAgentCardBuilder_Capabilities(t *testing.T) {
	got := buildCard(t, AgentCardBuilderConfig{
		Agent:        customAgent(t, "a", ""),
		Capabilities: &a2a.AgentCapabilities{},
	})
	if diff := cmp.Diff(a2a.AgentCapabilities{}, got.Capabilities); diff != "" {
		t.Errorf("Build().Capabilities mismatch (-want +got):\n%s", diff)
	}
}

func TestAgentCardBuilder_ModelSkill(t *testing.T) {
	tests := []struct {
		name  string
		agent llmagent.Config
		want  []a2a.AgentSkill
	}{
		{
			name:  "with description",
			agent: llmagent.Config{Name: "m", Description: "Answers questions."},
			want:  []a2a.AgentSkill{{ID: "m", Name: "model", Description: "Answers questions.", Tags: []string{"llm"}}},
		},
		{
			name:  "without description",
			agent: llmagent.Config{Name: "m"},
			want:  []a2a.AgentSkill{{ID: "m", Name: "model", Description: "An LLM-based agent", Tags: []string{"llm"}}},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := buildCard(t, AgentCardBuilderConfig{Agent: llmAgent(t, tc.agent)})
			if diff := cmp.Diff(tc.want, got.Skills); diff != "" {
				t.Errorf("Build().Skills mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestAgentCardBuilder_Examples(t *testing.T) {
	fixed, err := exampletool.New(exampletool.ExampleToolConfig{Examples: []*exampletool.Example{
		{Input: &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "Where is order 4417?"}}}},
		{Input: &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
			{Text: "line one"},
			{FunctionCall: &genai.FunctionCall{Name: "f"}},
			{Text: "line two"},
		}}},
		{Input: &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "f"}}}}},
		{Input: nil},
	}})
	if err != nil {
		t.Fatalf("exampletool.New() error = %v", err)
	}
	dynamic, err := exampletool.New(exampletool.ExampleToolConfig{Provider: failingProvider{t: t}})
	if err != nil {
		t.Fatalf("exampletool.New() error = %v", err)
	}
	second, err := exampletool.New(exampletool.ExampleToolConfig{Examples: []*exampletool.Example{
		{Input: genai.NewContentFromText("From the second tool.", genai.RoleUser)},
	}})
	if err != nil {
		t.Fatalf("exampletool.New() error = %v", err)
	}

	tests := []struct {
		name         string
		tools        []tool.Tool
		wantExamples []string
	}{
		{name: "fixed examples", tools: []tool.Tool{fixed}, wantExamples: []string{"Where is order 4417?", "line one\nline two"}},
		{name: "provider", tools: []tool.Tool{dynamic}, wantExamples: nil},
		{name: "provider before a fixed tool", tools: []tool.Tool{dynamic, second}, wantExamples: []string{"From the second tool."}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := buildCard(t, AgentCardBuilderConfig{
				Agent: llmAgent(t, llmagent.Config{Name: "e", Tools: tc.tools}),
			})
			if diff := cmp.Diff(tc.wantExamples, got.Skills[0].Examples); diff != "" {
				t.Errorf("Build().Skills[0].Examples mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff([]string{"e"}, skillIDs(got.Skills)); diff != "" {
				t.Errorf("skill ids mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestAgentCardBuilder_ToolSkills(t *testing.T) {
	ts := &fakeToolset{tools: []tool.Tool{
		cardTool(t, functiontool.Config{Name: "t2"}),
		cardTool(t, functiontool.Config{Name: "t3", Description: "Third tool."}),
	}}
	got := buildCard(t, AgentCardBuilderConfig{Agent: llmAgent(t, llmagent.Config{
		Name:     "a",
		Tools:    []tool.Tool{cardTool(t, functiontool.Config{Name: "t1", Description: "First tool."})},
		Toolsets: []tool.Toolset{ts},
	})})
	want := []a2a.AgentSkill{
		{ID: "a", Name: "model", Description: "An LLM-based agent", Tags: []string{"llm"}},
		{ID: "a-t1", Name: "t1", Description: "First tool.", Tags: []string{"llm", "tools"}},
		{ID: "a-t2", Name: "t2", Description: "Tool: t2", Tags: []string{"llm", "tools"}},
		{ID: "a-t3", Name: "t3", Description: "Third tool.", Tags: []string{"llm", "tools"}},
	}
	if diff := cmp.Diff(want, got.Skills); diff != "" {
		t.Errorf("Build().Skills mismatch (-want +got):\n%s", diff)
	}
}

func TestAgentCardBuilder_FailingToolsetSkipped(t *testing.T) {
	t.Run("failing toolset", func(t *testing.T) {
		got := buildCard(t, AgentCardBuilderConfig{Agent: llmAgent(t, llmagent.Config{
			Name:     "a",
			Tools:    []tool.Tool{cardTool(t, functiontool.Config{Name: "t"})},
			Toolsets: []tool.Toolset{&fakeToolset{err: errors.New("server unreachable")}},
		})})
		if diff := cmp.Diff([]string{"a", "a-t"}, skillIDs(got.Skills)); diff != "" {
			t.Errorf("skill ids mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("toolset reads its context", func(t *testing.T) {
		var appName, userID, agentName string
		var stateErr error
		t2 := cardTool(t, functiontool.Config{Name: "t2"})
		probe := &fakeToolset{list: func(ctx agent.ReadonlyContext) ([]tool.Tool, error) {
			_, stateErr = ctx.ReadonlyState().Get("k")
			appName, userID, agentName = ctx.AppName(), ctx.UserID(), ctx.AgentName()
			return []tool.Tool{t2}, nil
		}}
		got := buildCard(t, AgentCardBuilderConfig{Agent: llmAgent(t, llmagent.Config{
			Name:     "a",
			Toolsets: []tool.Toolset{probe},
		})})
		if diff := cmp.Diff([]string{"a", "a-t2"}, skillIDs(got.Skills)); diff != "" {
			t.Errorf("skill ids mismatch (-want +got):\n%s", diff)
		}
		if stateErr == nil {
			t.Errorf("ReadonlyState().Get(%q) error = nil, want an error for a missing key", "k")
		}
		if appName != "" || userID != "" || agentName != "a" {
			t.Errorf("toolset saw AppName %q, UserID %q, AgentName %q; want %q, %q, %q", appName, userID, agentName, "", "", "a")
		}
	})
}

func TestAgentCardBuilder_AddedToolSkill(t *testing.T) {
	helper := llmAgent(t, llmagent.Config{Name: "helper", Description: "Looks things up.", Mode: llmagent.ModeSingleTurn})
	got := buildCard(t, AgentCardBuilderConfig{Agent: llmAgent(t, llmagent.Config{
		Name:      "coord",
		SubAgents: []agent.Agent{helper},
	})})
	if diff := cmp.Diff([]string{"coord", "coord-helper", "helper_helper"}, skillIDs(got.Skills)); diff != "" {
		t.Errorf("skill ids mismatch (-want +got):\n%s", diff)
	}
	want := a2a.AgentSkill{ID: "coord-helper", Name: "helper", Description: "Looks things up.", Tags: []string{"llm", "tools"}}
	if diff := cmp.Diff(want, skillByID(t, got.Skills, "coord-helper")); diff != "" {
		t.Errorf("skill coord-helper mismatch (-want +got):\n%s", diff)
	}
}

func TestAgentCardBuilder_NonLLMPrimary(t *testing.T) {
	sequential, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "s"}})
	if err != nil {
		t.Fatalf("sequentialagent.New() error = %v", err)
	}
	parallel, err := parallelagent.New(parallelagent.Config{AgentConfig: agent.Config{Name: "p"}})
	if err != nil {
		t.Fatalf("parallelagent.New() error = %v", err)
	}
	loop, err := loopagent.New(loopagent.Config{AgentConfig: agent.Config{Name: "l"}})
	if err != nil {
		t.Fatalf("loopagent.New() error = %v", err)
	}
	graph := workflowAgent(t, workflowagent.Config{
		Name:  "wf",
		Edges: []workflow.Edge{{From: workflow.Start, To: agentNode(t, customAgent(t, "n", ""))}},
	})

	tests := []struct {
		name  string
		agent agent.Agent
		want  []a2a.AgentSkill
	}{
		{
			name:  "sequential",
			agent: sequential,
			want:  []a2a.AgentSkill{{ID: "s", Name: "workflow", Description: "A sequential workflow agent", Tags: []string{"sequential_workflow"}}},
		},
		{
			name:  "parallel",
			agent: parallel,
			want:  []a2a.AgentSkill{{ID: "p", Name: "workflow", Description: "A parallel workflow agent", Tags: []string{"parallel_workflow"}}},
		},
		{
			name:  "loop",
			agent: loop,
			want:  []a2a.AgentSkill{{ID: "l", Name: "workflow", Description: "A loop workflow agent", Tags: []string{"loop_workflow"}}},
		},
		{
			name:  "custom",
			agent: customAgent(t, "c", ""),
			want:  []a2a.AgentSkill{{ID: "c", Name: "custom", Description: "A custom agent", Tags: []string{"custom_agent"}}},
		},
		{
			name:  "graph workflow",
			agent: graph,
			want: []a2a.AgentSkill{
				{ID: "wf", Name: "workflow", Description: "This workflow orchestrates the following nodes: n: execute the n node.", Tags: []string{"graph_workflow"}},
				{ID: "wf-sub-agents", Name: "sub-agents", Description: "Orchestrates: No description", Tags: []string{"graph_workflow", "orchestration"}},
				{ID: "n_n", Name: "n: custom", Description: "A custom agent", Tags: []string{"sub_agent:n", "custom_agent"}},
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := buildCard(t, AgentCardBuilderConfig{Agent: tc.agent})
			if diff := cmp.Diff(tc.want, got.Skills); diff != "" {
				t.Errorf("Build().Skills mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// xyzChildren returns custom agents x, y and z described "X", "Y" and "Z".
func xyzChildren(t *testing.T) []agent.Agent {
	return []agent.Agent{customAgent(t, "x", "X"), customAgent(t, "y", "Y"), customAgent(t, "z", "Z")}
}

func TestAgentCardBuilder_NonLLMDescription(t *testing.T) {
	s, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "s", SubAgents: xyzChildren(t)}})
	if err != nil {
		t.Fatalf("sequentialagent.New() error = %v", err)
	}
	got := buildCard(t, AgentCardBuilderConfig{Agent: s})
	want := "First, this agent will X. Then, this agent will Y. Finally, this agent will Z."
	if got.Skills[0].Description != want {
		t.Errorf("Build().Skills[0].Description = %q, want %q", got.Skills[0].Description, want)
	}
}

func TestAgentCardBuilder_ParallelLoopSpacing(t *testing.T) {
	abc := func() []agent.Agent {
		return []agent.Agent{customAgent(t, "a", "A"), customAgent(t, "b", "B"), customAgent(t, "c", "C")}
	}
	p, err := parallelagent.New(parallelagent.Config{AgentConfig: agent.Config{Name: "p", SubAgents: abc()}})
	if err != nil {
		t.Fatalf("parallelagent.New() error = %v", err)
	}
	l, err := loopagent.New(loopagent.Config{AgentConfig: agent.Config{Name: "l", SubAgents: abc()}, MaxIterations: 3})
	if err != nil {
		t.Fatalf("loopagent.New() error = %v", err)
	}
	tests := []struct {
		name  string
		agent agent.Agent
		want  string
	}{
		{name: "parallel", agent: p, want: "This agent will A, B and C simultaneously."},
		{name: "loop", agent: l, want: "This agent will A, B and C in a loop (max 3 iterations)."},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := buildCard(t, AgentCardBuilderConfig{Agent: tc.agent})
			if got.Skills[0].Description != tc.want {
				t.Errorf("Build().Skills[0].Description = %q, want %q", got.Skills[0].Description, tc.want)
			}
		})
	}
}

func TestAgentCardBuilder_GraphNodesOnce(t *testing.T) {
	a := agentNode(t, customAgent(t, "a", "Does A"))
	b := agentNode(t, customAgent(t, "b", "Does B."))
	c := agentNode(t, customAgent(t, "c", "Does C"))
	j := workflow.NewJoinNode("j")
	wf := workflowAgent(t, workflowagent.Config{Name: "wf", Edges: []workflow.Edge{
		{From: workflow.Start, To: a},
		{From: a, To: b, Route: workflow.StringRoute("x")},
		{From: a, To: c, Route: workflow.StringRoute("y")},
		{From: b, To: j},
		{From: c, To: j},
	}})
	got := buildCard(t, AgentCardBuilderConfig{Agent: wf})

	wantDescription := "This workflow orchestrates the following nodes: a: Does A; b: Does B; c: Does C; j: execute the j node."
	if got.Skills[0].Description != wantDescription {
		t.Errorf("Build().Skills[0].Description = %q, want %q", got.Skills[0].Description, wantDescription)
	}
	wantOrchestration := "Orchestrates: Does A; Does B.; Does C; No description"
	if d := skillByID(t, got.Skills, "wf-sub-agents").Description; d != wantOrchestration {
		t.Errorf("skill wf-sub-agents description = %q, want %q", d, wantOrchestration)
	}
	if diff := cmp.Diff([]string{"wf", "wf-sub-agents", "a_a", "b_b", "c_c", "j_j"}, skillIDs(got.Skills)); diff != "" {
		t.Errorf("skill ids mismatch (-want +got):\n%s", diff)
	}
}

func TestAgentCardBuilder_GraphWorkflowNodeOrder(t *testing.T) {
	zeta := agentNode(t, customAgent(t, "zeta", "Zeta does z."))
	alpha := agentNode(t, customAgent(t, "alpha", "Alpha does a..."))
	mid := agentNode(t, customAgent(t, "mid", ""))
	n4 := agentNode(t, customAgent(t, "n4", "Four"))
	n5 := agentNode(t, customAgent(t, "n5", "Five"))
	n6 := agentNode(t, customAgent(t, "n6", "Six"))
	pipe := workflowAgent(t, workflowagent.Config{Name: "pipe", Description: "Pipeline.", Edges: []workflow.Edge{
		{From: workflow.Start, To: zeta},
		{From: zeta, To: alpha},
		{From: workflow.Start, To: mid},
		{From: alpha, To: mid, Route: workflow.StringRoute("retry")},
		{From: mid, To: n4},
		{From: n4, To: n5},
		{From: zeta, To: n6, Route: workflow.StringRoute("skip")},
		{From: n5, To: n6},
	}})
	got := buildCard(t, AgentCardBuilderConfig{Agent: pipe})
	want := "Pipeline. This workflow orchestrates the following nodes: zeta: Zeta does z; alpha: Alpha does a; mid: execute the mid node; n4: Four; n5: Five; n6: Six."
	if got.Skills[0].Description != want {
		t.Errorf("Build().Skills[0].Description = %q, want %q", got.Skills[0].Description, want)
	}
}

func TestAgentCardBuilder_GraphNodeOrderFromBeforeTo(t *testing.T) {
	a := agentNode(t, customAgent(t, "a", "Does A"))
	b := agentNode(t, customAgent(t, "b", "Does B"))
	c := agentNode(t, customAgent(t, "c", "Does C"))
	wf := workflowAgent(t, workflowagent.Config{Name: "wf", Edges: []workflow.Edge{
		{From: workflow.Start, To: a},
		{From: b, To: c},
		{From: a, To: b},
	}})
	got := buildCard(t, AgentCardBuilderConfig{Agent: wf})
	want := "This workflow orchestrates the following nodes: a: Does A; b: Does B; c: Does C."
	if got.Skills[0].Description != want {
		t.Errorf("Build().Skills[0].Description = %q, want %q", got.Skills[0].Description, want)
	}
}

func TestAgentCardBuilder_GraphNodeKinds(t *testing.T) {
	writer := agentNode(t, llmAgent(t, llmagent.Config{Name: "writer", Description: "Writes"}))
	format := workflow.NewFunctionNode("fmt", func(ctx agent.Context, in any) (any, error) { return in, nil }, workflow.NodeConfig{})
	inner, err := workflow.NewWorkflowNode("inner", []workflow.Edge{{From: workflow.Start, To: agentNode(t, customAgent(t, "b", ""))}})
	if err != nil {
		t.Fatalf("workflow.NewWorkflowNode() error = %v", err)
	}
	wf := workflowAgent(t, workflowagent.Config{Name: "wf", Edges: []workflow.Edge{
		{From: workflow.Start, To: writer},
		{From: writer, To: format},
		{From: format, To: inner},
	}})
	got := buildCard(t, AgentCardBuilderConfig{Agent: wf})

	tests := []struct {
		id       string
		wantName string
		wantTags []string
	}{
		{id: "writer_writer", wantName: "writer: model", wantTags: []string{"sub_agent:writer", "llm"}},
		{id: "fmt_fmt", wantName: "fmt: custom", wantTags: []string{"sub_agent:fmt", "custom_agent"}},
		{id: "inner_inner", wantName: "inner: custom", wantTags: []string{"sub_agent:inner", "custom_agent"}},
	}
	for _, tc := range tests {
		t.Run(tc.id, func(t *testing.T) {
			s := skillByID(t, got.Skills, tc.id)
			if s.Name != tc.wantName {
				t.Errorf("skill %s name = %q, want %q", tc.id, s.Name, tc.wantName)
			}
			if diff := cmp.Diff(tc.wantTags, s.Tags); diff != "" {
				t.Errorf("skill %s tags mismatch (-want +got):\n%s", tc.id, diff)
			}
		})
	}
}

func TestAgentCardBuilder_OrchestrationSkill(t *testing.T) {
	seq, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{
		Name:      "seq",
		SubAgents: []agent.Agent{customAgent(t, "agent1", "First agent description"), customAgent(t, "agent2", "")},
	}})
	if err != nil {
		t.Fatalf("sequentialagent.New() error = %v", err)
	}
	got := buildCard(t, AgentCardBuilderConfig{Agent: seq})
	want := a2a.AgentSkill{
		ID:          "seq-sub-agents",
		Name:        "sub-agents",
		Description: "Orchestrates: First agent description; No description",
		Tags:        []string{"sequential_workflow", "orchestration"},
	}
	if diff := cmp.Diff(want, skillByID(t, got.Skills, "seq-sub-agents")); diff != "" {
		t.Errorf("skill seq-sub-agents mismatch (-want +got):\n%s", diff)
	}
}

func TestAgentCardBuilder_ChildSkills(t *testing.T) {
	examples, err := exampletool.New(exampletool.ExampleToolConfig{Examples: []*exampletool.Example{
		{Input: genai.NewContentFromText("hi", genai.RoleUser)},
	}})
	if err != nil {
		t.Fatalf("exampletool.New() error = %v", err)
	}
	kid := llmAgent(t, llmagent.Config{
		Name:                  "kid",
		Description:           "Kid agent.",
		Tools:                 []tool.Tool{examples},
		GenerateContentConfig: &genai.GenerateContentConfig{ResponseModalities: []string{"TEXT"}},
	})
	parent, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "parent", SubAgents: []agent.Agent{kid}}})
	if err != nil {
		t.Fatalf("sequentialagent.New() error = %v", err)
	}
	got := buildCard(t, AgentCardBuilderConfig{Agent: parent})
	want := a2a.AgentSkill{
		ID:          "kid_kid",
		Name:        "kid: model",
		Description: "Kid agent.",
		Tags:        []string{"sub_agent:kid", "llm"},
		Examples:    []string{"hi"},
		OutputModes: []string{"TEXT"},
	}
	if diff := cmp.Diff(want, skillByID(t, got.Skills, "kid_kid")); diff != "" {
		t.Errorf("skill kid_kid mismatch (-want +got):\n%s", diff)
	}
	if e := skillByID(t, got.Skills, "parent").Examples; e != nil {
		t.Errorf("skill parent examples = %v, want nil", e)
	}
}

func TestAgentCardBuilder_OutputModes(t *testing.T) {
	tests := []struct {
		name            string
		config          *genai.GenerateContentConfig
		wantOutputModes []string
	}{
		{
			name:            "modalities set",
			config:          &genai.GenerateContentConfig{ResponseModalities: []string{"TEXT", "IMAGE"}},
			wantOutputModes: []string{"TEXT", "IMAGE"},
		},
		{name: "no config", config: nil, wantOutputModes: nil},
		{name: "empty modalities", config: &genai.GenerateContentConfig{ResponseModalities: []string{}}, wantOutputModes: nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := buildCard(t, AgentCardBuilderConfig{Agent: llmAgent(t, llmagent.Config{
				Name:                  "o",
				Tools:                 []tool.Tool{cardTool(t, functiontool.Config{Name: "t"})},
				GenerateContentConfig: tc.config,
			})})
			if diff := cmp.Diff(tc.wantOutputModes, got.Skills[0].OutputModes); diff != "" {
				t.Errorf("Build().Skills[0].OutputModes mismatch (-want +got):\n%s", diff)
			}
			if got.Skills[0].InputModes != nil {
				t.Errorf("Build().Skills[0].InputModes = %v, want nil", got.Skills[0].InputModes)
			}
			if m := skillByID(t, got.Skills, "o-t").OutputModes; m != nil {
				t.Errorf("skill o-t output modes = %v, want nil", m)
			}
		})
	}
}

func TestAgentCardBuilder_NonLLMSecurity(t *testing.T) {
	parent, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{
		Name:      "parent",
		SubAgents: []agent.Agent{customAgent(t, "kid", "Kid.")},
	}})
	if err != nil {
		t.Fatalf("sequentialagent.New() error = %v", err)
	}
	got := buildCard(t, AgentCardBuilderConfig{
		Agent:                parent,
		DefaultSkillSecurity: a2a.SecurityRequirementsOptions{{"apiKey": {}}},
	})
	want := a2a.SecurityRequirementsOptions{{"apiKey": {}}}
	if diff := cmp.Diff(want, skillByID(t, got.Skills, "parent").SecurityRequirements); diff != "" {
		t.Errorf("skill parent security mismatch (-want +got):\n%s", diff)
	}
}

func TestAgentCardBuilder_ToolSecurityOverride(t *testing.T) {
	defaultSecurity := a2a.SecurityRequirementsOptions{{"bearer": {}}}
	tests := []struct {
		name     string
		security any
		want     a2a.SecurityRequirementsOptions
	}{
		{
			name:     "a2a type",
			security: a2a.SecurityRequirementsOptions{{"oauth2": {"r"}}},
			want:     a2a.SecurityRequirementsOptions{{"oauth2": {"r"}}},
		},
		{
			name:     "typed go maps",
			security: []map[string][]string{{"oauth2": {"a", "b"}}},
			want:     a2a.SecurityRequirementsOptions{{"oauth2": {"a", "b"}}},
		},
		{
			name:     "json shape",
			security: []any{map[string]any{"oauth2": []any{"a", "b"}}},
			want:     a2a.SecurityRequirementsOptions{{"oauth2": {"a", "b"}}},
		},
		{name: "empty json list overrides", security: []any{}, want: a2a.SecurityRequirementsOptions{}},
		{name: "empty typed go maps", security: []map[string][]string{}, want: a2a.SecurityRequirementsOptions{}},
		{name: "empty a2a type", security: a2a.SecurityRequirementsOptions{}, want: a2a.SecurityRequirementsOptions{}},
		{name: "nil a2a type", security: a2a.SecurityRequirementsOptions(nil), want: a2a.SecurityRequirementsOptions{{"bearer": {}}}},
		{name: "nil typed go maps", security: []map[string][]string(nil), want: a2a.SecurityRequirementsOptions{{"bearer": {}}}},
		{name: "nil json list", security: []any(nil), want: a2a.SecurityRequirementsOptions{{"bearer": {}}}},
		{name: "bare string scope", security: []any{map[string]any{"oauth2": "read"}}, want: a2a.SecurityRequirementsOptions{{"bearer": {}}}},
		{name: "non-string scope", security: []any{map[string]any{"oauth2": []any{1}}}, want: a2a.SecurityRequirementsOptions{{"bearer": {}}}},
		{name: "nil", security: nil, want: a2a.SecurityRequirementsOptions{{"bearer": {}}}},
		{name: "element not a map", security: []any{"oauth2"}, want: a2a.SecurityRequirementsOptions{{"bearer": {}}}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := buildCard(t, AgentCardBuilderConfig{
				Agent: llmAgent(t, llmagent.Config{
					Name: "a",
					Tools: []tool.Tool{cardTool(t, functiontool.Config{
						Name:           "t",
						CustomMetadata: map[string]any{"security": tc.security},
					})},
				}),
				DefaultSkillSecurity: defaultSecurity,
			})
			if diff := cmp.Diff(tc.want, skillByID(t, got.Skills, "a-t").SecurityRequirements); diff != "" {
				t.Errorf("skill a-t security mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(a2a.SecurityRequirementsOptions{{"bearer": {}}}, skillByID(t, got.Skills, "a").SecurityRequirements); diff != "" {
				t.Errorf("skill a security mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestAgentCardBuilder_ReferenceWarning(t *testing.T) {
	h := &recordingHandler{}
	b, err := NewAgentCardBuilder(AgentCardBuilderConfig{
		Agent:                customAgent(t, "a", ""),
		SecuritySchemes:      a2a.NamedSecuritySchemes{"apiKey": a2a.APIKeySecurityScheme{Name: "X-Key", Location: a2a.APIKeySecuritySchemeLocationHeader}},
		DefaultSkillSecurity: a2a.SecurityRequirementsOptions{{"oauth2": {"r"}}},
		Logger:               slog.New(h),
	})
	if err != nil {
		t.Fatalf("NewAgentCardBuilder() error = %v", err)
	}
	card, err := b.Build(context.Background())
	if err != nil {
		t.Fatalf("Build() error = %v", err)
	}
	if diff := cmp.Diff(a2a.SecurityRequirementsOptions{{"oauth2": {"r"}}}, skillByID(t, card.Skills, "a").SecurityRequirements); diff != "" {
		t.Errorf("skill a security mismatch (-want +got):\n%s", diff)
	}
	if len(h.records) != 1 {
		t.Fatalf("got %d log records, want 1", len(h.records))
	}
	r := h.records[0]
	if r.Level != slog.LevelWarn || r.Message != "skill security names an undeclared scheme" {
		t.Errorf("record = %v %q, want WARN %q", r.Level, r.Message, "skill security names an undeclared scheme")
	}
	attrs := recordAttrs(r)
	if attrs["skill"] != "a" || attrs["scheme"] != "oauth2" {
		t.Errorf("record attributes skill = %q, scheme = %q; want %q, %q", attrs["skill"], attrs["scheme"], "a", "oauth2")
	}
}

func TestAgentCardBuilder_BuildError(t *testing.T) {
	failing := &fakeToolset{err: errors.New("server unreachable")}
	kid := llmAgent(t, llmagent.Config{Name: "kid", Toolsets: []tool.Toolset{failing}})
	root, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{kid}}})
	if err != nil {
		t.Fatalf("sequentialagent.New() error = %v", err)
	}
	tests := []struct {
		name       string
		agent      agent.Agent
		wantPrefix string
	}{
		{
			name:       "root",
			agent:      llmAgent(t, llmagent.Config{Name: "a", Toolsets: []tool.Toolset{failing}}),
			wantPrefix: "failed to build agent card for a: ",
		},
		{name: "child", agent: root, wantPrefix: "failed to build agent card for root: "},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			b, err := NewAgentCardBuilder(AgentCardBuilderConfig{Agent: tc.agent})
			if err != nil {
				t.Fatalf("NewAgentCardBuilder() error = %v", err)
			}
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			card, err := b.Build(ctx)
			if card != nil {
				t.Errorf("Build() card = %v, want nil", card)
			}
			if !errors.Is(err, context.Canceled) {
				t.Errorf("Build() error = %v, want one wrapping context.Canceled", err)
			}
			if err == nil || !strings.HasPrefix(err.Error(), tc.wantPrefix) {
				t.Errorf("Build() error = %v, want prefix %q", err, tc.wantPrefix)
			}
		})
	}
}

func TestAgentCardBuilder_ConcurrentUse(t *testing.T) {
	a := customAgent(t, "a", "")
	cfg := AgentCardBuilderConfig{
		Agent:                a,
		RPCURL:               "https://x.example/a2a/",
		Capabilities:         &a2a.AgentCapabilities{PushNotifications: true},
		DefaultSkillSecurity: a2a.SecurityRequirementsOptions{{"apiKey": {}}},
	}
	b, err := NewAgentCardBuilder(cfg)
	if err != nil {
		t.Fatalf("NewAgentCardBuilder() error = %v", err)
	}

	const n = 8
	cards := make([]*a2a.AgentCard, n)
	errs := make([]error, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Go(func() { cards[i], errs[i] = b.Build(context.Background()) })
	}
	wg.Wait()

	want := &a2a.AgentCard{
		Name:        "a",
		Description: "An ADK Agent",
		Version:     "0.0.1",
		SupportedInterfaces: []*a2a.AgentInterface{{
			URL:             "https://x.example/a2a",
			ProtocolBinding: a2a.TransportProtocolJSONRPC,
			ProtocolVersion: a2a.Version,
		}},
		Capabilities:       a2a.AgentCapabilities{PushNotifications: true},
		DefaultInputModes:  []string{"text/plain"},
		DefaultOutputModes: []string{"text/plain"},
		Skills: []a2a.AgentSkill{{
			ID:                   "a",
			Name:                 "custom",
			Description:          "A custom agent",
			Tags:                 []string{"custom_agent"},
			SecurityRequirements: a2a.SecurityRequirementsOptions{{"apiKey": {}}},
		}},
	}
	for i := range n {
		if errs[i] != nil {
			t.Errorf("Build() #%d error = %v", i, errs[i])
		}
		if diff := cmp.Diff(want, cards[i]); diff != "" {
			t.Errorf("Build() #%d mismatch (-want +got):\n%s", i, diff)
		}
	}
	if cfg.Agent != a || cfg.RPCURL != "https://x.example/a2a/" {
		t.Errorf("caller's config changed: Agent %v, RPCURL %q", cfg.Agent, cfg.RPCURL)
	}
	if diff := cmp.Diff(&a2a.AgentCapabilities{PushNotifications: true}, cfg.Capabilities); diff != "" {
		t.Errorf("caller's Capabilities changed (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(a2a.SecurityRequirementsOptions{{"apiKey": {}}}, cfg.DefaultSkillSecurity); diff != "" {
		t.Errorf("caller's DefaultSkillSecurity changed (-want +got):\n%s", diff)
	}
}

func TestAgentCardBuilder_ResultNotAliased(t *testing.T) {
	security := a2a.SecurityRequirementsOptions{{"apiKey": {"k"}}}
	b, err := NewAgentCardBuilder(AgentCardBuilderConfig{
		Agent:                llmAgent(t, llmagent.Config{Name: "a", Tools: []tool.Tool{cardTool(t, functiontool.Config{Name: "t"})}}),
		DefaultSkillSecurity: security,
	})
	if err != nil {
		t.Fatalf("NewAgentCardBuilder() error = %v", err)
	}
	card1, err := b.Build(context.Background())
	if err != nil {
		t.Fatalf("Build() error = %v", err)
	}
	card1.Skills[0].SecurityRequirements[0]["apiKey"][0] = "changed"
	card1.Skills[0].SecurityRequirements[0]["oauth2"] = a2a.SecuritySchemeScopes{"x"}

	want := a2a.SecurityRequirementsOptions{{"apiKey": {"k"}}}
	if diff := cmp.Diff(want, card1.Skills[1].SecurityRequirements); diff != "" {
		t.Errorf("card1.Skills[1] security mismatch (-want +got):\n%s", diff)
	}
	card2, err := b.Build(context.Background())
	if err != nil {
		t.Fatalf("second Build() error = %v", err)
	}
	for i, s := range card2.Skills {
		if diff := cmp.Diff(want, s.SecurityRequirements); diff != "" {
			t.Errorf("card2.Skills[%d] security mismatch (-want +got):\n%s", i, diff)
		}
	}
	if diff := cmp.Diff(want, security); diff != "" {
		t.Errorf("caller's DefaultSkillSecurity mismatch (-want +got):\n%s", diff)
	}
}

func TestAgentCardBuilder_CardSettingsNotAliased(t *testing.T) {
	params := map[string]any{"k": "v"}
	acScopes := map[string]string{"r": "read"}
	ccScopes := map[string]string{"r": "read"}
	implicitScopes := map[string]string{"r": "read"}
	passwordScopes := map[string]string{"r": "read"}
	deviceScopes := map[string]string{"r": "read"}
	b, err := NewAgentCardBuilder(AgentCardBuilderConfig{
		Agent:        customAgent(t, "a", ""),
		Capabilities: &a2a.AgentCapabilities{Extensions: []a2a.AgentExtension{{URI: "u", Params: params}}},
		SecuritySchemes: a2a.NamedSecuritySchemes{
			"ac":       a2a.OAuth2SecurityScheme{Flows: a2a.AuthorizationCodeOAuthFlow{Scopes: acScopes}},
			"cc":       a2a.OAuth2SecurityScheme{Flows: a2a.ClientCredentialsOAuthFlow{Scopes: ccScopes}},
			"implicit": a2a.OAuth2SecurityScheme{Flows: a2a.ImplicitOAuthFlow{Scopes: implicitScopes}},
			"password": a2a.OAuth2SecurityScheme{Flows: a2a.PasswordOAuthFlow{Scopes: passwordScopes}},
			"device":   a2a.OAuth2SecurityScheme{Flows: a2a.DeviceCodeOAuthFlow{Scopes: deviceScopes}},
		},
	})
	if err != nil {
		t.Fatalf("NewAgentCardBuilder() error = %v", err)
	}
	params["k"] = "changed by caller"
	acScopes["r"] = "changed by caller"
	ccScopes["r"] = "changed by caller"
	implicitScopes["r"] = "changed by caller"
	passwordScopes["r"] = "changed by caller"
	deviceScopes["r"] = "changed by caller"

	wantExtensions := []a2a.AgentExtension{{URI: "u", Params: map[string]any{"k": "v"}}}
	wantSchemes := a2a.NamedSecuritySchemes{
		"ac":       a2a.OAuth2SecurityScheme{Flows: a2a.AuthorizationCodeOAuthFlow{Scopes: map[string]string{"r": "read"}}},
		"cc":       a2a.OAuth2SecurityScheme{Flows: a2a.ClientCredentialsOAuthFlow{Scopes: map[string]string{"r": "read"}}},
		"implicit": a2a.OAuth2SecurityScheme{Flows: a2a.ImplicitOAuthFlow{Scopes: map[string]string{"r": "read"}}},
		"password": a2a.OAuth2SecurityScheme{Flows: a2a.PasswordOAuthFlow{Scopes: map[string]string{"r": "read"}}},
		"device":   a2a.OAuth2SecurityScheme{Flows: a2a.DeviceCodeOAuthFlow{Scopes: map[string]string{"r": "read"}}},
	}
	card1, err := b.Build(context.Background())
	if err != nil {
		t.Fatalf("Build() error = %v", err)
	}
	if diff := cmp.Diff(wantExtensions, card1.Capabilities.Extensions); diff != "" {
		t.Errorf("card1 extensions after the caller's change mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(wantSchemes, card1.SecuritySchemes); diff != "" {
		t.Errorf("card1 security schemes after the caller's change mismatch (-want +got):\n%s", diff)
	}

	card1.Capabilities.Extensions[0].Params["k"] = "changed in card1"
	card1.SecuritySchemes["ac"].(a2a.OAuth2SecurityScheme).Flows.(a2a.AuthorizationCodeOAuthFlow).Scopes["r"] = "changed in card1"
	card1.SecuritySchemes["cc"].(a2a.OAuth2SecurityScheme).Flows.(a2a.ClientCredentialsOAuthFlow).Scopes["r"] = "changed in card1"
	card1.SecuritySchemes["implicit"].(a2a.OAuth2SecurityScheme).Flows.(a2a.ImplicitOAuthFlow).Scopes["r"] = "changed in card1"
	card1.SecuritySchemes["password"].(a2a.OAuth2SecurityScheme).Flows.(a2a.PasswordOAuthFlow).Scopes["r"] = "changed in card1"
	card1.SecuritySchemes["device"].(a2a.OAuth2SecurityScheme).Flows.(a2a.DeviceCodeOAuthFlow).Scopes["r"] = "changed in card1"
	card2, err := b.Build(context.Background())
	if err != nil {
		t.Fatalf("second Build() error = %v", err)
	}
	if diff := cmp.Diff(wantExtensions, card2.Capabilities.Extensions); diff != "" {
		t.Errorf("card2 extensions after changing card1 mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(wantSchemes, card2.SecuritySchemes); diff != "" {
		t.Errorf("card2 security schemes after changing card1 mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: one kind of generated skill (non-LLM primary, orchestration,
// model, tool, or a child's copy of any of them)
// does not carry the default skill security.
func TestAgentCardBuilder_DefaultSecurityOnEverySkill(t *testing.T) {
	kid := llmAgent(t, llmagent.Config{
		Name:  "kid",
		Tools: []tool.Tool{cardTool(t, functiontool.Config{Name: "t"})},
	})
	root, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{
		Name:      "root",
		SubAgents: []agent.Agent{kid},
	}})
	if err != nil {
		t.Fatalf("sequentialagent.New() error = %v", err)
	}
	card := buildCard(t, AgentCardBuilderConfig{
		Agent:                root,
		DefaultSkillSecurity: a2a.SecurityRequirementsOptions{{"oauth2": {"r"}}},
	})

	got := map[string]a2a.SecurityRequirementsOptions{}
	for _, s := range card.Skills {
		got[s.ID] = s.SecurityRequirements
	}
	want := map[string]a2a.SecurityRequirementsOptions{
		"root":            {{"oauth2": {"r"}}},
		"root-sub-agents": {{"oauth2": {"r"}}},
		"kid_kid":         {{"oauth2": {"r"}}},
		"kid_kid-t":       {{"oauth2": {"r"}}},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Build() SecurityRequirements by skill id mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: an explicit empty DefaultSkillSecurity is collapsed to nil, by
// NewAgentCardBuilder or on one kind of generated skill, so the skill carries
// no requirement list instead of an empty one.
func TestAgentCardBuilder_EmptyDefaultSecurityOnEverySkill(t *testing.T) {
	kid := llmAgent(t, llmagent.Config{
		Name: "kid",
		Tools: []tool.Tool{
			cardTool(t, functiontool.Config{Name: "t"}),
			cardTool(t, functiontool.Config{Name: "bad", CustomMetadata: map[string]any{"security": "oauth2"}}),
		},
	})
	root, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{
		Name:      "root",
		SubAgents: []agent.Agent{kid},
	}})
	if err != nil {
		t.Fatalf("sequentialagent.New() error = %v", err)
	}
	card := buildCard(t, AgentCardBuilderConfig{
		Agent:                root,
		DefaultSkillSecurity: a2a.SecurityRequirementsOptions{},
	})

	got := map[string]a2a.SecurityRequirementsOptions{}
	for _, s := range card.Skills {
		got[s.ID] = s.SecurityRequirements
	}
	want := map[string]a2a.SecurityRequirementsOptions{
		"root":            {},
		"root-sub-agents": {},
		"kid_kid":         {},
		"kid_kid-t":       {},
		"kid_kid-bad":     {},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Build() SecurityRequirements by skill id mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: tool security metadata of the wrong shape is ignored without a
// warning that names the tool.
func TestAgentCardBuilder_InvalidToolSecurityWarns(t *testing.T) {
	h := &recordingHandler{}
	card := buildCard(t, AgentCardBuilderConfig{
		Agent: llmAgent(t, llmagent.Config{
			Name:  "a",
			Tools: []tool.Tool{cardTool(t, functiontool.Config{Name: "t", CustomMetadata: map[string]any{"security": "oauth2"}})},
		}),
		Logger: slog.New(h),
	})

	if len(h.records) != 1 {
		t.Fatalf("got %d log records, want 1", len(h.records))
	}
	r := h.records[0]
	if r.Level != slog.LevelWarn || r.Message != "tool security metadata ignored" {
		t.Errorf("record = %v %q, want WARN %q", r.Level, r.Message, "tool security metadata ignored")
	}
	if tl := recordAttrs(r)["tool"]; tl != "t" {
		t.Errorf("record attribute tool = %q, want %q", tl, "t")
	}
	if got := skillByID(t, card.Skills, "a-t").SecurityRequirements; got != nil {
		t.Errorf("Build() skill a-t SecurityRequirements = %v, want nil", got)
	}
}

// Fails if: NewAgentCardBuilder keeps the caller's capabilities extensions
// slice, provider or security schemes map instead of a copy, so a change
// the caller makes after it reaches the card.
func TestAgentCardBuilder_ConfigCopied(t *testing.T) {
	extensions := []a2a.AgentExtension{{URI: "https://x.example/ext"}}
	provider := &a2a.AgentProvider{Org: "Example", URL: "https://x.example"}
	schemes := a2a.NamedSecuritySchemes{"apiKey": a2a.APIKeySecurityScheme{Name: "X-Key", Location: a2a.APIKeySecuritySchemeLocationHeader}}
	b, err := NewAgentCardBuilder(AgentCardBuilderConfig{
		Agent:           customAgent(t, "a", ""),
		Capabilities:    &a2a.AgentCapabilities{Extensions: extensions},
		Provider:        provider,
		SecuritySchemes: schemes,
	})
	if err != nil {
		t.Fatalf("NewAgentCardBuilder() error = %v", err)
	}
	extensions[0].URI = "changed"
	provider.Org = "changed"
	delete(schemes, "apiKey")

	card, err := b.Build(context.Background())
	if err != nil {
		t.Fatalf("Build() error = %v", err)
	}
	want := &a2a.AgentCard{
		Name:        "a",
		Description: "An ADK Agent",
		Version:     "0.0.1",
		SupportedInterfaces: []*a2a.AgentInterface{{
			URL:             "http://localhost:80/a2a",
			ProtocolBinding: a2a.TransportProtocolJSONRPC,
			ProtocolVersion: a2a.Version,
		}},
		Capabilities:       a2a.AgentCapabilities{Extensions: []a2a.AgentExtension{{URI: "https://x.example/ext"}}},
		DefaultInputModes:  []string{"text/plain"},
		DefaultOutputModes: []string{"text/plain"},
		Provider:           &a2a.AgentProvider{Org: "Example", URL: "https://x.example"},
		SecuritySchemes:    a2a.NamedSecuritySchemes{"apiKey": a2a.APIKeySecurityScheme{Name: "X-Key", Location: a2a.APIKeySecuritySchemeLocationHeader}},
		Skills: []a2a.AgentSkill{
			{ID: "a", Name: "custom", Description: "A custom agent", Tags: []string{"custom_agent"}},
		},
	}
	if diff := cmp.Diff(want, card); diff != "" {
		t.Errorf("Build() mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: a card shares its capabilities extensions, provider, security
// schemes map, a skill's output modes (the agent's response modalities) or
// a tool skill's scopes (the tool's metadata) with the builder or the agent,
// so a change to one card reaches the next.
func TestAgentCardBuilder_CardFieldsNotAliased(t *testing.T) {
	tl := cardTool(t, functiontool.Config{Name: "t", CustomMetadata: map[string]any{
		"security": []map[string][]string{{"oauth2": {"r"}}},
	}})
	b, err := NewAgentCardBuilder(AgentCardBuilderConfig{
		Agent: llmAgent(t, llmagent.Config{
			Name:                  "a",
			Tools:                 []tool.Tool{tl},
			GenerateContentConfig: &genai.GenerateContentConfig{ResponseModalities: []string{"TEXT"}},
		}),
		Capabilities:    &a2a.AgentCapabilities{Extensions: []a2a.AgentExtension{{URI: "https://x.example/ext"}}},
		Provider:        &a2a.AgentProvider{Org: "Example", URL: "https://x.example"},
		SecuritySchemes: a2a.NamedSecuritySchemes{"apiKey": a2a.APIKeySecurityScheme{Name: "X-Key", Location: a2a.APIKeySecuritySchemeLocationHeader}},
	})
	if err != nil {
		t.Fatalf("NewAgentCardBuilder() error = %v", err)
	}
	card1, err := b.Build(context.Background())
	if err != nil {
		t.Fatalf("Build() error = %v", err)
	}
	if len(card1.Skills) != 2 || len(card1.Skills[0].OutputModes) != 1 || len(card1.Skills[1].SecurityRequirements) != 1 {
		t.Fatalf("Build() skills = %+v, want skills a (one output mode) and a-t (one security requirement)", card1.Skills)
	}

	card1.Capabilities.Extensions[0].URI = "changed"
	card1.Provider.Org = "changed"
	delete(card1.SecuritySchemes, "apiKey")
	card1.Skills[0].OutputModes[0] = "changed"
	card1.Skills[1].SecurityRequirements[0]["oauth2"][0] = "changed"

	card2, err := b.Build(context.Background())
	if err != nil {
		t.Fatalf("second Build() error = %v", err)
	}
	want := &a2a.AgentCard{
		Name:        "a",
		Description: "An ADK Agent",
		Version:     "0.0.1",
		SupportedInterfaces: []*a2a.AgentInterface{{
			URL:             "http://localhost:80/a2a",
			ProtocolBinding: a2a.TransportProtocolJSONRPC,
			ProtocolVersion: a2a.Version,
		}},
		Capabilities:       a2a.AgentCapabilities{Extensions: []a2a.AgentExtension{{URI: "https://x.example/ext"}}},
		DefaultInputModes:  []string{"text/plain"},
		DefaultOutputModes: []string{"text/plain"},
		Provider:           &a2a.AgentProvider{Org: "Example", URL: "https://x.example"},
		SecuritySchemes:    a2a.NamedSecuritySchemes{"apiKey": a2a.APIKeySecurityScheme{Name: "X-Key", Location: a2a.APIKeySecuritySchemeLocationHeader}},
		Skills: []a2a.AgentSkill{
			{ID: "a", Name: "model", Description: "An LLM-based agent", Tags: []string{"llm"}, OutputModes: []string{"TEXT"}},
			{ID: "a-t", Name: "t", Description: "Tool: t", Tags: []string{"llm", "tools"}, SecurityRequirements: a2a.SecurityRequirementsOptions{{"oauth2": {"r"}}}},
		},
	}
	if diff := cmp.Diff(want, card2); diff != "" {
		t.Errorf("second Build() mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: BuildAgentSkills lists the agent's toolsets, or skips its static
// tools (GS10).
func TestBuildAgentSkills_StaticTools(t *testing.T) {
	unexpected := &fakeToolset{list: func(agent.ReadonlyContext) ([]tool.Tool, error) {
		t.Error("BuildAgentSkills listed a toolset")
		return nil, nil
	}}
	skills := BuildAgentSkills(llmAgent(t, llmagent.Config{
		Name:     "a",
		Tools:    []tool.Tool{cardTool(t, functiontool.Config{Name: "t"})},
		Toolsets: []tool.Toolset{unexpected},
	}))

	if diff := cmp.Diff([]string{"a", "a-t"}, skillIDs(skills)); diff != "" {
		t.Errorf("BuildAgentSkills() skill ids mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: getDefaultAgentDescription omits iagent.TypeWorkflowAgent and falls
// through to "A custom agent" for a descriptionless empty workflowagent.
func TestAgentCardBuilder_EmptyWorkflowAgent(t *testing.T) {
	emptyWF := workflowAgent(t, workflowagent.Config{Name: "empty_wf"})
	wantSkills := []a2a.AgentSkill{{
		ID:          "empty_wf",
		Name:        "workflow",
		Description: "A graph-based workflow agent",
		Tags:        []string{"graph_workflow"},
	}}

	if diff := cmp.Diff(wantSkills, BuildAgentSkills(emptyWF)); diff != "" {
		t.Errorf("BuildAgentSkills(empty_wf) mismatch (-want +got):\n%s", diff)
	}

	gotCard := buildCard(t, AgentCardBuilderConfig{Agent: emptyWF})
	if gotCard.Description != "An ADK Agent" {
		t.Errorf("Build(empty_wf).Description = %q, want %q", gotCard.Description, "An ADK Agent")
	}
	if diff := cmp.Diff(wantSkills, gotCard.Skills); diff != "" {
		t.Errorf("Build(empty_wf).Skills mismatch (-want +got):\n%s", diff)
	}

	describedEmptyWF := workflowAgent(t, workflowagent.Config{Name: "empty_wf", Description: "Custom graph description."})
	wantDescribedSkills := []a2a.AgentSkill{{
		ID:          "empty_wf",
		Name:        "workflow",
		Description: "Custom graph description.",
		Tags:        []string{"graph_workflow"},
	}}
	if diff := cmp.Diff(wantDescribedSkills, BuildAgentSkills(describedEmptyWF)); diff != "" {
		t.Errorf("BuildAgentSkills(described empty_wf) mismatch (-want +got):\n%s", diff)
	}
	gotDescribedCard := buildCard(t, AgentCardBuilderConfig{Agent: describedEmptyWF})
	if gotDescribedCard.Description != "Custom graph description." {
		t.Errorf("Build(described empty_wf).Description = %q, want %q", gotDescribedCard.Description, "Custom graph description.")
	}
	if diff := cmp.Diff(wantDescribedSkills, gotDescribedCard.Skills); diff != "" {
		t.Errorf("Build(described empty_wf).Skills mismatch (-want +got):\n%s", diff)
	}
}
