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

// Package compaction runs the canonical tool-calling agent or workflow over a
// seeded history with context compaction configured, mirroring adk-python's
// conversational_agent_compaction and workflow_compaction scenarios.
package compaction

import "google.golang.org/adk/v2/internal/telemetry/functionaltest/scenarios/testcasedata"

// Setup selects the compaction strategy exercised by a case.
type Setup string

const (
	// TokenThreshold triggers mid-invocation tail-retention compaction.
	TokenThreshold Setup = "token-threshold"
	// SlidingWindow triggers post-invocation sliding-window compaction.
	SlidingWindow Setup = "sliding-window"
	// Untriggered configures compaction with an unreachable threshold.
	Untriggered Setup = "untriggered"
)

// Scenario is one variant of the compaction scenario.
type Scenario struct {
	Setup        Setup
	WorkflowRoot bool
}

// Name implements [testcasedata.Scenario].
func (Scenario) Name() string { return "compaction" }

// Variant implements [testcasedata.Scenario].
func (s Scenario) Variant() string {
	if s.WorkflowRoot {
		return "workflow-" + string(s.Setup)
	}
	return string(s.Setup)
}

// WantErr implements [testcasedata.Scenario].
func (Scenario) WantErr() bool { return false }

// Matrix returns the targeted compaction cases under otel_semconv_1_44,
// including a non-experimental token-threshold case that pins compaction spans
// without experimental opt-in.
func Matrix() []testcasedata.Case {
	return []testcasedata.Case{
		testcasedata.ExperimentalCase144(Scenario{Setup: TokenThreshold}),
		testcasedata.ExperimentalCase144(Scenario{Setup: SlidingWindow}),
		testcasedata.ExperimentalCase144(Scenario{Setup: Untriggered}),
		testcasedata.Case144(Scenario{Setup: TokenThreshold}),
		testcasedata.ExperimentalCase144(Scenario{Setup: SlidingWindow, WorkflowRoot: true}),
	}
}
