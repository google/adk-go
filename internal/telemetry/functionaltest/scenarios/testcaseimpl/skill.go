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

package testcaseimpl

import (
	"testing"
	"testing/fstest"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	skilldata "google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata/skill"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/skilltoolset"
	"google.golang.org/adk/v2/tool/skilltoolset/skill"
)

func newSkillScenario(t *testing.T, s skilldata.Scenario) agent.Agent {
	t.Helper()

	fs := fstest.MapFS{
		"weather-report/SKILL.md": &fstest.MapFile{
			Data: []byte("---\nname: weather-report\ndescription: Formats weather reports.\n---\nRead the units reference.\n"),
		},
		"weather-report/references/units.md": &fstest.MapFile{
			Data: []byte("Temperatures are in Celsius.\n"),
		},
	}
	ts, err := skilltoolset.New(t.Context(), skilltoolset.Config{
		Source: skill.NewFileSystemSource(fs),
	})
	if err != nil {
		t.Fatalf("skilltoolset.New: %v", err)
	}

	var responses []*genai.Content
	var usage []*genai.GenerateContentResponseUsageMetadata
	switch s.Flow {
	case skilldata.LoadSkill:
		responses = []*genai.Content{
			{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
				Name: "load_skill",
				Args: map[string]any{"name": "weather-report"},
			}}}},
			{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "skill loaded"}}},
		}
		usage = []*genai.GenerateContentResponseUsageMetadata{firstCallUsage(), secondCallUsage()}
	case skilldata.InvalidSkill:
		responses = []*genai.Content{
			{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
				Name: "load_skill",
				Args: map[string]any{"name": "nonexistent-skill"},
			}}}},
			{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "skill not found"}}},
		}
		usage = []*genai.GenerateContentResponseUsageMetadata{firstCallUsage(), secondCallUsage()}
	case skilldata.LoadResource:
		responses = []*genai.Content{
			{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
				Name: "load_skill_resource",
				Args: map[string]any{"skill_name": "weather-report", "resource_path": "references/units.md"},
			}}}},
			{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "resource loaded"}}},
		}
		usage = []*genai.GenerateContentResponseUsageMetadata{firstCallUsage(), secondCallUsage()}
	case skilldata.InvalidResource:
		responses = []*genai.Content{
			{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
				Name: "load_skill_resource",
				Args: map[string]any{"skill_name": "weather-report", "resource_path": "references/missing.md"},
			}}}},
			{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
				Name: "load_skill_resource",
				Args: map[string]any{"skill_name": "weather-report", "resource_path": "unknown/units.md"},
			}}}},
			{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "resource errors handled"}}},
		}
		usage = []*genai.GenerateContentResponseUsageMetadata{firstCallUsage(), delegateCallUsage(), secondCallUsage()}
	default:
		t.Fatalf("unknown skill flow %q", s.Flow)
	}

	a, err := llmagent.New(llmagent.Config{
		Name:        "some_root_agent",
		Description: "A sample root agent.",
		Model:       &testutil.MockModel{Responses: responses, Usage: usage, Backend: genai.BackendGeminiAPI},
		Instruction: "you are helpful",
		Toolsets:    []tool.Toolset{ts},
	})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}
	return a
}
