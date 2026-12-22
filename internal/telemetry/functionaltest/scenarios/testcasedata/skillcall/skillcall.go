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

// Package skillcall runs an llmagent equipped with SkillToolset through valid
// and failing load_skill / load_skill_resource tool calls, mirroring
// adk-python's functional_goldens/skill scenarios.
package skillcall

import "google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata"

// Flow selects the skill interaction exercised by a case.
type Flow string

const (
	// LoadSkill loads a valid skill.
	LoadSkill Flow = ""
	// InvalidSkill attempts to load a nonexistent skill.
	InvalidSkill Flow = "invalid-skill"
	// LoadResource loads a valid skill resource.
	LoadResource Flow = "resource"
	// InvalidResource requests a missing resource and an invalid resource path.
	InvalidResource Flow = "invalid-resource"
)

// Scenario is one variant of the skill scenario.
type Scenario struct {
	Flow Flow
}

// Name implements [testcasedata.Scenario].
func (Scenario) Name() string { return "skill" }

// Variant implements [testcasedata.Scenario].
func (s Scenario) Variant() string { return string(s.Flow) }

// WantErr implements [testcasedata.Scenario].
func (Scenario) WantErr() bool { return false }

// Matrix returns the targeted skill cases covering both schema versions for
// valid load/resource calls, 1.44 error-path calls, and experimental skill metrics.
func Matrix() []testcasedata.Case {
	var cases []testcasedata.Case
	cases = append(cases, testcasedata.NoContentCases(Scenario{Flow: LoadSkill})...)
	cases = append(cases, testcasedata.ExperimentalCases(Scenario{Flow: LoadSkill})...)
	cases = append(cases, testcasedata.Case144(Scenario{Flow: InvalidSkill}))
	cases = append(cases, testcasedata.ExperimentalCase144(Scenario{Flow: InvalidSkill}))
	cases = append(cases, testcasedata.NoContentCases(Scenario{Flow: LoadResource})...)
	cases = append(cases, testcasedata.ExperimentalCase144(Scenario{Flow: LoadResource}))
	cases = append(cases, testcasedata.Case144(Scenario{Flow: InvalidResource}))
	cases = append(cases, testcasedata.ExperimentalCase144(Scenario{Flow: InvalidResource}))
	return cases
}
