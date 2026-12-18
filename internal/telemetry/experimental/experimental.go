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

// Package experimental resolves opt-in environment gates for ADK experimental
// telemetry features.
package experimental

import (
	"os"
	"strings"

	"google.golang.org/adk/v2/internal/telemetry/telemetryenv"
)

// Features is a bitmask of enabled experimental telemetry features.
type Features uint8

const (
	// TokenUsage gates experimental per-agent token rollup metrics, and
	// (together with Workflow) per-workflow token rollup metrics.
	TokenUsage Features = 1 << iota
	// Workflow gates experimental per-workflow rollup metrics (token rollups
	// also require TokenUsage).
	Workflow
	// Compaction gates experimental per-workflow compaction count metrics
	// (requires Workflow).
	Compaction
	// Skills gates experimental skill load metrics (per-workflow skill load
	// rollups also require Workflow).
	Skills
	all = ^Features(0)
)

// Has reports whether every feature bit in required is enabled.
func (f Features) Has(required Features) bool {
	return f&required == required
}

func evalsToTrue(s string) bool {
	u := strings.ToLower(strings.TrimSpace(s))
	return u == "1" || u == "true"
}

// Read resolves ADK_EXPERIMENTAL_TELEMETRY and
// ADK_EXPERIMENTAL_TELEMETRY_FEATURES. A truthy blanket opt-in enables every
// feature; otherwise only named features in the CSV are enabled. Unrecognized
// names are ignored silently because ADK library code has no process-wide
// logger (unlike adk-python, which logs a warning).
func Read() Features {
	if evalsToTrue(os.Getenv(telemetryenv.ExperimentalTelemetry)) {
		return all
	}
	var enabled Features
	for part := range strings.SplitSeq(os.Getenv(telemetryenv.ExperimentalTelemetryFeatures), ",") {
		switch strings.ToLower(strings.TrimSpace(part)) {
		case "token_usage":
			enabled |= TokenUsage
		case "workflow":
			enabled |= Workflow
		case "compaction":
			enabled |= Compaction
		case "skills":
			enabled |= Skills
		}
	}
	return enabled
}
