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
	"iter"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// newCustomSubAgent returns an agent that is not an LLM agent. It answers each
// run with one text event and counts its runs. singleTurn sets the internal
// state flag that agent types such as a managed agent set for single-turn
// delegation.
func newCustomSubAgent(t *testing.T, name string, singleTurn bool, runs *atomic.Int32) agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{
		Name:        name,
		Description: "Custom helper " + name,
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				runs.Add(1)
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = name
				ev.Content = genai.NewContentFromText(name+" answered", genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New(%q) error = %v", name, err)
	}
	ia, ok := a.(agentinternal.Agent)
	if !ok {
		t.Fatalf("agent.New(%q) = %T, want an internal agent", name, a)
	}
	agentinternal.Reveal(ia).IsSingleTurn = singleTurn
	return a
}

func functionDeclNames(req *model.LLMRequest) []string {
	var names []string
	for _, d := range utils.FunctionDecls(req.Config) {
		names = append(names, d.Name)
	}
	slices.Sort(names)
	return names
}

func systemInstructionText(req *model.LLMRequest) string {
	if req.Config == nil || req.Config.SystemInstruction == nil {
		return ""
	}
	var sb strings.Builder
	for _, p := range req.Config.SystemInstruction.Parts {
		sb.WriteString(p.Text)
	}
	return sb.String()
}

func TestSingleTurnCustomSubAgent_CalledAsToolAndNotATransferTarget(t *testing.T) {
	var checkerRuns atomic.Int32
	checker := newCustomSubAgent(t, "quota_checker", true, &checkerRuns)

	peerModel := &testutil.MockModel{
		Responses: []*genai.Content{genai.NewContentFromText("peer handled it", genai.RoleModel)},
	}
	peer, err := llmagent.New(llmagent.Config{
		Name:        "peer",
		Description: "Chat peer specialist",
		Model:       peerModel,
	})
	if err != nil {
		t.Fatalf("llmagent.New(peer) error = %v", err)
	}

	coordModel := &testutil.MockModel{
		Responses: []*genai.Content{
			fcContent("call_checker", "quota_checker", map[string]any{"request": "check quota"}),
			fcContent("call_transfer", "transfer_to_agent", map[string]any{"agent_name": "peer"}),
		},
	}
	coord, err := llmagent.New(llmagent.Config{
		Name:      "coordinator",
		Model:     coordModel,
		SubAgents: []agent.Agent{checker, peer},
	})
	if err != nil {
		t.Fatalf("llmagent.New(coordinator) error = %v", err)
	}

	tr := testutil.NewTestAgentRunner(t, coord)
	for _, err := range tr.Run(t, "s1", "start") {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}

	if got := checkerRuns.Load(); got != 1 {
		t.Errorf("quota_checker runs = %d, want 1", got)
	}
	if len(coordModel.Requests) < 2 {
		t.Fatalf("coordinator requests = %d, want at least 2", len(coordModel.Requests))
	}
	first := coordModel.Requests[0]
	if diff := cmp.Diff([]string{"quota_checker", "transfer_to_agent"}, functionDeclNames(first)); diff != "" {
		t.Errorf("coordinator function declarations mismatch (-want +got):\n%s", diff)
	}
	si := systemInstructionText(first)
	if !strings.Contains(si, "peer") {
		t.Errorf("coordinator system instruction %q does not offer peer", si)
	}
	if strings.Contains(si, "quota_checker") {
		t.Errorf("coordinator system instruction %q offers single-turn quota_checker as a transfer target", si)
	}

	var gotResponse bool
	for _, c := range coordModel.Requests[1].Contents {
		for _, p := range c.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "quota_checker" {
				gotResponse = true
			}
		}
	}
	if !gotResponse {
		t.Error("second coordinator request has no quota_checker function response")
	}

	if len(peerModel.Requests) != 1 {
		t.Fatalf("peer requests = %d, want 1", len(peerModel.Requests))
	}
	if peerSI := systemInstructionText(peerModel.Requests[0]); strings.Contains(peerSI, "quota_checker") {
		t.Errorf("peer system instruction %q offers single-turn quota_checker as a transfer target", peerSI)
	}
}

func TestSingleTurnCustomSubAgent_SoleSubAgentGetsNoTransferTool(t *testing.T) {
	var runs atomic.Int32
	coordModel := &testutil.MockModel{
		Responses: []*genai.Content{genai.NewContentFromText("done", genai.RoleModel)},
	}
	coord, err := llmagent.New(llmagent.Config{
		Name:      "coordinator",
		Model:     coordModel,
		SubAgents: []agent.Agent{newCustomSubAgent(t, "quota_checker", true, &runs)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(coordinator) error = %v", err)
	}

	tr := testutil.NewTestAgentRunner(t, coord)
	for _, err := range tr.Run(t, "s1", "hi") {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}

	if len(coordModel.Requests) != 1 {
		t.Fatalf("coordinator requests = %d, want 1", len(coordModel.Requests))
	}
	if diff := cmp.Diff([]string{"quota_checker"}, functionDeclNames(coordModel.Requests[0])); diff != "" {
		t.Errorf("coordinator function declarations mismatch (-want +got):\n%s", diff)
	}
}

func TestCustomSubAgentWithoutSingleTurn_StaysATransferTarget(t *testing.T) {
	var runs atomic.Int32
	coordModel := &testutil.MockModel{
		Responses: []*genai.Content{genai.NewContentFromText("done", genai.RoleModel)},
	}
	coord, err := llmagent.New(llmagent.Config{
		Name:      "coordinator",
		Model:     coordModel,
		SubAgents: []agent.Agent{newCustomSubAgent(t, "helper", false, &runs)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(coordinator) error = %v", err)
	}

	tr := testutil.NewTestAgentRunner(t, coord)
	for _, err := range tr.Run(t, "s1", "hi") {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}

	if len(coordModel.Requests) != 1 {
		t.Fatalf("coordinator requests = %d, want 1", len(coordModel.Requests))
	}
	if diff := cmp.Diff([]string{"transfer_to_agent"}, functionDeclNames(coordModel.Requests[0])); diff != "" {
		t.Errorf("coordinator function declarations mismatch (-want +got):\n%s", diff)
	}
	if si := systemInstructionText(coordModel.Requests[0]); !strings.Contains(si, "helper") {
		t.Errorf("coordinator system instruction %q does not offer helper", si)
	}
	if got := runs.Load(); got != 0 {
		t.Errorf("helper runs = %d, want 0", got)
	}
}
