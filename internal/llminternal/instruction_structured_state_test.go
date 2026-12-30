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

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/utils"
)

// The value that OutputSchema and OutputKey store is an object. A later agent
// that names the key in its instruction reads it as JSON, not as a Go map.
func TestInstructionPlaceholder_StructuredOutputKey(t *testing.T) {
	const answer = `{"city":"Paris","population":2102650,"tags":["capital","R&D"]}`
	writerModel := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("done", genai.RoleModel)}}

	finder, err := llmagent.New(llmagent.Config{
		Name:      "finder",
		Model:     &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText(answer, genai.RoleModel)}},
		OutputKey: "result",
		OutputSchema: &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"city":       {Type: genai.TypeString},
				"population": {Type: genai.TypeInteger},
				"tags":       {Type: genai.TypeArray, Items: &genai.Schema{Type: genai.TypeString}},
			},
		},
		DisallowTransferToParent: true,
		DisallowTransferToPeers:  true,
	})
	if err != nil {
		t.Fatal(err)
	}
	writer, err := llmagent.New(llmagent.Config{
		Name:        "writer",
		Model:       writerModel,
		Instruction: "Describe this city: {result}",
	})
	if err != nil {
		t.Fatal(err)
	}
	pipeline, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{
		Name: "pipeline", SubAgents: []agent.Agent{finder, writer},
	}})
	if err != nil {
		t.Fatal(err)
	}

	for _, err := range testutil.NewTestAgentRunner(t, pipeline).Run(t, "s", "go") {
		if err != nil {
			t.Fatal(err)
		}
	}

	got := strings.Join(utils.TextParts(writerModel.Requests[0].Config.SystemInstruction), "\n")
	if want := "Describe this city: " + answer; !strings.Contains(got, want) {
		t.Errorf("system instruction does not contain %q, got:\n%s", want, got)
	}
}
