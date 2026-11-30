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

package workflow_test

import (
	"iter"
	"slices"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// TestNewAgentNode_RerunOnResumeDefault pins the RerunOnResume an agent node
// gets: an LLM agent node re-runs on resume unless the config says otherwise,
// and any other agent keeps the engine default (nil).
func TestNewAgentNode_RerunOnResumeDefault(t *testing.T) {
	llm, err := llmagent.New(llmagent.Config{Name: "llm"})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	custom, err := agent.New(agent.Config{Name: "custom", Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
		return func(func(*session.Event, error) bool) {}
	}})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	tests := []struct {
		name  string
		agent agent.Agent
		cfg   workflow.NodeConfig
		want  *bool
	}{
		{name: "LLM agent, unset", agent: llm, cfg: workflow.NodeConfig{}, want: new(true)},
		{name: "LLM agent, explicit false", agent: llm, cfg: workflow.NodeConfig{RerunOnResume: new(false)}, want: new(false)},
		{name: "LLM agent, explicit true", agent: llm, cfg: workflow.NodeConfig{RerunOnResume: new(true)}, want: new(true)},
		{name: "custom agent, unset", agent: custom, cfg: workflow.NodeConfig{}, want: nil},
		{name: "custom agent, explicit true", agent: custom, cfg: workflow.NodeConfig{RerunOnResume: new(true)}, want: new(true)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			n, err := workflow.NewAgentNode(tc.agent, tc.cfg)
			if err != nil {
				t.Fatalf("NewAgentNode() error = %v", err)
			}
			if diff := cmp.Diff(tc.want, n.Config().RerunOnResume); diff != "" {
				t.Errorf("RerunOnResume mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// rerunTestSession is a session.Session over a fixed list of events.
type rerunTestSession struct{ events []*session.Event }

func (*rerunTestSession) ID() string                      { return "s" }
func (*rerunTestSession) AppName() string                 { return "app" }
func (*rerunTestSession) UserID() string                  { return "u" }
func (*rerunTestSession) State() session.State            { return nil }
func (s *rerunTestSession) Events() session.Events        { return s }
func (*rerunTestSession) LastUpdateTime() time.Time       { return time.Time{} }
func (s *rerunTestSession) All() iter.Seq[*session.Event] { return slices.Values(s.events) }
func (s *rerunTestSession) Len() int                      { return len(s.events) }
func (s *rerunTestSession) At(i int) *session.Event       { return s.events[i] }

// TestReconstructRunState_LLMAgentNodeReentersOnResume checks the state a
// graph rebuilds for an LLM agent node whose long-running tool call has been
// answered: the node is pending, to run again with the answer, rather than
// completed with the answer as its output for the next node.
func TestReconstructRunState_LLMAgentNodeReentersOnResume(t *testing.T) {
	llm, err := llmagent.New(llmagent.Config{Name: "caller"})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	node, err := workflow.NewAgentNode(llm, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("NewAgentNode() error = %v", err)
	}
	wf, err := workflow.New("root", workflow.Chain(workflow.Start, node))
	if err != nil {
		t.Fatalf("workflow.New() error = %v", err)
	}
	call := &session.Event{Author: "caller", LongRunningToolIDs: []string{"call-1"}}
	call.Content = &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{
		FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "approve", Args: map[string]any{}},
	}}}
	answer := &session.Event{Author: "user"}
	answer.Content = &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{
		FunctionResponse: &genai.FunctionResponse{ID: "call-1", Name: "approve", Response: map[string]any{"ok": true}},
	}}}

	state, err := wf.ReconstructRunState(&rerunTestSession{events: []*session.Event{call, answer}}, "")
	if err != nil {
		t.Fatalf("ReconstructRunState() error = %v", err)
	}
	if state == nil || state.Nodes["caller"] == nil {
		t.Fatalf("ReconstructRunState() = %+v, want a state for node %q", state, "caller")
	}
	got := state.Nodes["caller"]
	if got.Status != workflow.NodePending {
		t.Errorf("caller status = %v, want %v", got.Status, workflow.NodePending)
	}
	if got.Output != nil {
		t.Errorf("caller output = %v, want nil", got.Output)
	}
}
