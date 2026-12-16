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

package metrics

import (
	"os"
	"strings"
)

const (
	experimentalTelemetryEnvVar         = "ADK_EXPERIMENTAL_TELEMETRY"
	experimentalTelemetryFeaturesEnvVar = "ADK_EXPERIMENTAL_TELEMETRY_FEATURES"
)

type experimentalFeatures uint8

const (
	featureTokenUsage experimentalFeatures = 1 << iota
	featureAll                             = ^experimentalFeatures(0)
)

// has reports whether every feature bit in required is enabled.
func (f experimentalFeatures) has(required experimentalFeatures) bool {
	return f&required == required
}

func evalsToTrue(s string) bool {
	u := strings.ToLower(strings.TrimSpace(s))
	return u == "1" || u == "true"
}

// readExperimentalFeatures resolves ADK_EXPERIMENTAL_TELEMETRY and
// ADK_EXPERIMENTAL_TELEMETRY_FEATURES. A truthy blanket opt-in enables every
// feature; otherwise only named features in the CSV are enabled. Unrecognized
// names are ignored silently because ADK library code has no process-wide
// logger (unlike adk-python, which logs a warning).
func readExperimentalFeatures() experimentalFeatures {
	if evalsToTrue(os.Getenv(experimentalTelemetryEnvVar)) {
		return featureAll
	}
	var enabled experimentalFeatures
	for part := range strings.SplitSeq(os.Getenv(experimentalTelemetryFeaturesEnvVar), ",") {
		switch strings.ToLower(strings.TrimSpace(part)) {
		case "token_usage":
			enabled |= featureTokenUsage
		}
	}
	return enabled
}
