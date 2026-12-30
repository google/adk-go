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

package main

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

// The launcher installs process-wide providers. Give each case a fresh process.
func TestMain(m *testing.M) {
	if len(os.Args) == 2 && os.Args[1] == "console" {
		main()
		if os.Getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT") != "" {
			os.Exit(1)
		}
		return
	}
	os.Exit(m.Run())
}

func TestSkillTelemetry(t *testing.T) {
	for _, tc := range []struct {
		name, input, features string
		want                  []string
	}{
		{"default", "load", "", []string{
			`execute_tool load_skill status=Unset gen_ai.skill.name="weather" gen_ai.skill.description="A skill to check weather in different countries."`,
			`gen_ai.execute_tool.duration count=1 gen_ai.tool.name="load_skill"`,
			`gen_ai.invoke_agent.tool_calls sum=1`,
		}},
		{"loaded", "load", "skills", []string{
			`execute_tool load_skill status=Unset gen_ai.skill.name="weather" gen_ai.skill.description="A skill to check weather in different countries."`,
			`adk.experimental.invoke_agent.skill.loads sum=1`,
			`adk.experimental.skill.loads total=1 gen_ai.skill.name="weather"`,
			`gen_ai.execute_tool.duration count=1 gen_ai.tool.name="load_skill"`,
			`gen_ai.invoke_agent.tool_calls sum=1`,
		}},
		{"missing_skill", "missing-skill", "workflow,skills", []string{
			`execute_tool load_skill status=Error gen_ai.skill.name="weathr" error.type="SKILL_NOT_FOUND"`,
			`adk.experimental.invoke_agent.skill.loads sum=1`,
			`adk.experimental.invoke_workflow.skill.loads sum=1`,
			`adk.experimental.skill.loads total=1 gen_ai.skill.name="<hallucinated>" error.type="SKILL_NOT_FOUND"`,
			`gen_ai.execute_tool.duration count=1 gen_ai.tool.name="load_skill" error.type="SKILL_NOT_FOUND"`,
			`gen_ai.invoke_agent.tool_calls sum=1`,
		}},
		{"missing_reference", "missing-reference", "workflow,skills", []string{
			`execute_tool load_skill_resource status=Error gen_ai.skill.name="weather" gen_ai.skill.resource.name="references/missing.json" error.type="RESOURCE_NOT_FOUND"`,
			`adk.experimental.invoke_agent.skill.loads sum=0`,
			`adk.experimental.invoke_workflow.skill.loads sum=0`,
			`gen_ai.execute_tool.duration count=1 gen_ai.tool.name="load_skill_resource" error.type="RESOURCE_NOT_FOUND"`,
			`gen_ai.invoke_agent.tool_calls sum=1`,
		}},
		{"reference", "reference", "skills", []string{
			`execute_tool load_skill_resource status=Unset gen_ai.skill.name="weather" gen_ai.skill.resource.name="references/weather_us.json"`,
			`adk.experimental.invoke_agent.skill.loads sum=0`,
			`gen_ai.execute_tool.duration count=1 gen_ai.tool.name="load_skill_resource"`,
			`gen_ai.invoke_agent.tool_calls sum=1`,
		}},
		{"blank", "", "", []string{`gen_ai.invoke_agent.tool_calls sum=0`}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cmd := exec.CommandContext(t.Context(), os.Args[0], "console")
			cmd.Env = []string{
				"ADK_EXPERIMENTAL_TELEMETRY_FEATURES=" + tc.features,
				"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_AND_EVENT",
			}
			cmd.Stdin = strings.NewReader(tc.input + "\n")
			out, err := cmd.Output()
			if err != nil {
				t.Fatalf("console: %v", err)
			}
			reply, summary, ok := strings.Cut(string(out), "EOF detected, exiting...\n")
			wantReply := "Turn complete."
			if tc.input == "" {
				wantReply = "Try load, missing-skill, reference or missing-reference."
			}
			if !ok || !strings.Contains(reply, wantReply) {
				t.Fatal("console did not complete the expected turn")
			}
			if summary != strings.Join(tc.want, "\n")+"\n" {
				t.Error("unexpected tool span or metric points")
			}
		})
	}
}
