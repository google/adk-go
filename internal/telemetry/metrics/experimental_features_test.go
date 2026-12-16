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

import "testing"

func TestReadExperimentalFeatures(t *testing.T) {
	tests := []struct {
		name     string
		blanket  string
		features string
		check    experimentalFeatures
		want     bool
	}{
		{"unset", "", "", featureTokenUsage, false},
		{"blanket true", "true", "", featureTokenUsage, true},
		{"blanket 1", "1", "", featureTokenUsage, true},
		{"blanket trimmed uppercase", " TRUE ", "", featureTokenUsage, true},
		{"blanket false leaves features active", "false", "token_usage", featureTokenUsage, true},
		{"blanket 0 leaves features active", "0", "token_usage", featureTokenUsage, true},
		{"blanket yes is not truthy", "yes", "", featureTokenUsage, false},
		{"single named feature", "", "token_usage", featureTokenUsage, true},
		{"whitespace and case normalized", "", " Token_Usage ", featureTokenUsage, true},
		{"unrecognized and empty entries ignored", "", ",unknown_feature, ,token_usage,", featureTokenUsage, true},
		{"only unrecognized", "", "not_a_feature", featureTokenUsage, false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(experimentalTelemetryEnvVar, tc.blanket)
			t.Setenv(experimentalTelemetryFeaturesEnvVar, tc.features)
			got := readExperimentalFeatures().has(tc.check)
			if got != tc.want {
				t.Errorf("readExperimentalFeatures().has(%b) = %t, want %t (blanket=%q, features=%q)", tc.check, got, tc.want, tc.blanket, tc.features)
			}
		})
	}
}
