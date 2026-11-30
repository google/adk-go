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

package llminternal_test

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/agent/parentmap"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
)

// instructionModel is a model double for agents whose requests are only
// built, never sent.
type instructionModel struct{ model.LLM }

func (instructionModel) Name() string { return "unused" }

// runTransferInstruction runs AgentTransferRequestProcessor for cur, with the
// parent map of root in the context, and returns the request it built and the
// errors it yielded.
func runTransferInstruction(t *testing.T, cur, root agent.Agent) (*model.LLMRequest, []error) {
	t.Helper()
	parents, err := parentmap.New(root)
	if err != nil {
		t.Fatal(err)
	}
	ctx := icontext.NewInvocationContext(parentmap.ToContext(t.Context(), parents), icontext.InvocationContextParams{Agent: cur})
	req := &model.LLMRequest{}
	var errs []error
	for ev, err := range llminternal.AgentTransferRequestProcessor(ctx, req, &llminternal.Flow{}) {
		if ev != nil {
			t.Fatalf("AgentTransferRequestProcessor yielded an event: %v", ev)
		}
		if err != nil {
			errs = append(errs, err)
		}
	}
	return req, errs
}

// transferInstructionFor returns the system instruction text of the request
// AgentTransferRequestProcessor builds for cur in the tree rooted at root.
func transferInstructionFor(t *testing.T, cur, root agent.Agent) string {
	t.Helper()
	req, errs := runTransferInstruction(t, cur, root)
	if len(errs) > 0 {
		t.Fatalf("AgentTransferRequestProcessor(%q) errors = %v", cur.Name(), errs)
	}
	if req.Config == nil {
		return ""
	}
	return strings.Join(utils.TextParts(req.Config.SystemInstruction), "\n")
}

// typedTransferEnum returns the agent names the transfer_to_agent declaration
// of req offers.
func typedTransferEnum(t *testing.T, req *model.LLMRequest) []string {
	t.Helper()
	tt, ok := req.Tools["transfer_to_agent"].(*llminternal.TransferToAgentTool)
	if !ok {
		t.Fatalf("req.Tools[transfer_to_agent] is %T, want *llminternal.TransferToAgentTool", req.Tools["transfer_to_agent"])
	}
	return tt.Declaration().Parameters.Properties["agent_name"].Enum
}

// Agent names and descriptions reach the transfer instruction exactly as
// given. The instruction is plain text for the model, not HTML.
// Fails when the template HTML-escapes its data (rows "special characters"
// and "special characters in the name"), when data is parsed as template
// text (row "template action"), or when an empty description drops its line.
func TestAgentTransferInstruction_KeepsNamesAndDescriptionsRaw(t *testing.T) {
	m := instructionModel{}
	for _, tc := range []struct {
		name        string
		subName     string
		description string
		want        []string
	}{
		{
			name:        "special characters",
			subName:     "sub",
			description: `a<b>&'"c`,
			want:        []string{"Agent name: sub\nAgent description: a<b>&'\"c\n"},
		},
		{
			name:        "template action",
			subName:     "sub",
			description: "{{.AgentName}}",
			want:        []string{"Agent description: {{.AgentName}}\n"},
		},
		{
			name:    "empty description",
			subName: "sub",
			want:    []string{"Agent name: sub\nAgent description: \n\n"},
		},
		{
			name:    "special characters in the name",
			subName: "r&d<1>",
			want:    []string{"Agent name: r&d<1>\n", "function are\n`r&d<1>`.\n"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sub := utils.Must(llmagent.New(llmagent.Config{Name: tc.subName, Description: tc.description, Model: m}))
			top := utils.Must(llmagent.New(llmagent.Config{Name: "top", Model: m, SubAgents: []agent.Agent{sub}}))

			got := transferInstructionFor(t, top, top)

			for _, want := range tc.want {
				if !strings.Contains(got, want) {
					t.Errorf("instruction does not contain %q; got:\n%s", want, got)
				}
			}
		})
	}
}

// The parent line of the transfer instruction names the parent only when the
// parent is a transfer target. A non-LLM parent is not one, so the model is
// not told to transfer to an agent the tool does not offer.
// Fails when the line is written whenever a parent exists.
func TestAgentTransferInstruction_NonLLMParent(t *testing.T) {
	m := instructionModel{}
	sub := utils.Must(llmagent.New(llmagent.Config{Name: "sub", Model: m}))
	cur := utils.Must(llmagent.New(llmagent.Config{Name: "cur", Model: m, SubAgents: []agent.Agent{sub}}))
	seq := utils.Must(sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "seq", SubAgents: []agent.Agent{cur}}}))

	req, errs := runTransferInstruction(t, cur, seq)
	if len(errs) > 0 {
		t.Fatalf("AgentTransferRequestProcessor errors = %v", errs)
	}

	if diff := cmp.Diff([]string{"sub"}, typedTransferEnum(t, req)); diff != "" {
		t.Errorf("transfer_to_agent enum mismatch (-want +got):\n%s", diff)
	}
	got := strings.Join(utils.TextParts(req.Config.SystemInstruction), "\n")
	if want := "**NOTE**: the only available agents for `transfer_to_agent` function are\n`sub`."; !strings.Contains(got, want) {
		t.Errorf("instruction does not contain %q; got:\n%s", want, got)
	}
	for _, absent := range []string{"transfer to your parent agent", "seq"} {
		if strings.Contains(got, absent) {
			t.Errorf("instruction contains %q; got:\n%s", absent, got)
		}
	}
}

// The parent line is left out for an LLM parent that DisallowTransferToParent
// excludes from the targets, and written for one that is a target.
// Fails when the line ignores whether the parent is a target.
func TestAgentTransferInstruction_LLMParentLine(t *testing.T) {
	const parentLine = "\nIf neither you nor the other agents are best for the question, transfer to your parent agent root.\n"
	for _, tc := range []struct {
		name     string
		disallow bool
		wantLine bool
	}{
		{name: "parent is a target", wantLine: true},
		{name: "transfer to parent disallowed", disallow: true, wantLine: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := instructionModel{}
			peer := utils.Must(llmagent.New(llmagent.Config{Name: "peer", Model: m}))
			cur := utils.Must(llmagent.New(llmagent.Config{Name: "cur", Model: m, DisallowTransferToParent: tc.disallow}))
			root := utils.Must(llmagent.New(llmagent.Config{Name: "root", Model: m, SubAgents: []agent.Agent{cur, peer}}))

			got := transferInstructionFor(t, cur, root)

			if gotLine := strings.Contains(got, parentLine); gotLine != tc.wantLine {
				t.Errorf("instruction contains the parent line = %v, want %v; got:\n%s", gotLine, tc.wantLine, got)
			}
		})
	}
}

// panickyDescriptionAgent is an agent whose Description panics, which makes
// the transfer instruction's template fail.
type panickyDescriptionAgent struct{ agent.Agent }

func (panickyDescriptionAgent) Description() string { panic("boom") }

// When the transfer instruction cannot be built, the processor yields the
// error and leaves the request as it was.
// Fails when the template error is ignored, or when the tool is added to the
// request before the instruction is built.
func TestAgentTransferRequestProcessor_TemplateErrorLeavesRequestUntouched(t *testing.T) {
	m := instructionModel{}
	sub := utils.Must(agent.New(agent.Config{Name: "bad"}))
	top := utils.Must(llmagent.New(llmagent.Config{Name: "top", Model: m, SubAgents: []agent.Agent{panickyDescriptionAgent{sub}}}))

	req, errs := runTransferInstruction(t, top, top)

	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "error calling Description: boom") {
		t.Errorf("processor errors = %v, want one containing %q", errs, "error calling Description: boom")
	}
	if diff := cmp.Diff(&model.LLMRequest{}, req); diff != "" {
		t.Errorf("request changed (-want +got):\n%s", diff)
	}
}
