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

package experimental

import (
	"testing"

	"google.golang.org/adk/v2/internal/telemetry/telemetryenv"
)

func TestRead(t *testing.T) {
	tests := []struct {
		name     string
		blanket  string
		features string
		check    Features
		want     bool
	}{
		{"unset", "", "", TokenUsage, false},
		{"unset workflow", "", "", Workflow, false},
		{"unset compaction", "", "", Compaction, false},
		{"unset skills", "", "", Skills, false},
		{"blanket true", "true", "", TokenUsage | Workflow | Compaction | Skills, true},
		{"blanket 1", "1", "", TokenUsage | Workflow | Compaction | Skills, true},
		{"blanket trimmed uppercase", " TRUE ", "", Workflow, true},
		{"blanket true overrides narrower features", "true", "token_usage", Workflow | Compaction | Skills, true},
		{"blanket false leaves features active", "false", "token_usage", TokenUsage, true},
		{"blanket 0 leaves features active", "0", "workflow", Workflow, true},
		{"blanket yes is not truthy", "yes", "", TokenUsage, false},
		{"single named feature", "", "token_usage", TokenUsage, true},
		{"single skills feature", "", "skills", Skills, true},
		{"other feature stays off", "", "token_usage", Workflow, false},
		{"multi-gate requires all", "", "workflow", Workflow | TokenUsage, false},
		{"multi-gate with both", "", "workflow,token_usage", Workflow | TokenUsage, true},
		{"multi-gate compaction needs workflow", "", "compaction", Workflow | Compaction, false},
		{"multi-gate compaction with both", "", "workflow,compaction", Workflow | Compaction, true},
		{"multi-gate skills needs workflow", "", "skills", Workflow | Skills, false},
		{"multi-gate skills with both", "", "workflow,skills", Workflow | Skills, true},
		{"whitespace and case normalized", "", " Token_Usage , Workflow , Skills ", TokenUsage | Workflow | Skills, true},
		{"unrecognized and empty entries ignored", "", ",unknown_feature, ,workflow,", Workflow, true},
		{"unrecognized and empty entries ignored for compaction", "", ",unknown_feature, ,compaction,", Compaction, true},
		{"only unrecognized", "", "not_a_feature", TokenUsage, false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(telemetryenv.ExperimentalTelemetry, tc.blanket)
			t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, tc.features)
			got := Read().Has(tc.check)
			if got != tc.want {
				t.Errorf("Read().Has(%b) = %t, want %t (blanket=%q, features=%q)", tc.check, got, tc.want, tc.blanket, tc.features)
			}
		})
	}
}
