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

package skilltelemetry

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel/attribute"

	"google.golang.org/adk/v2/internal/telemetry/toolscope"
)

func TestSpanAttributes(t *testing.T) {
	tests := []struct {
		name string
		sk   toolscope.Skill
		want map[attribute.Key]string
	}{
		{
			name: "none returns nil",
			sk:   toolscope.Skill{},
		},
		{
			name: "confirmed load_skill includes name and description",
			sk: toolscope.Skill{
				Kind:        toolscope.SkillKindLoad,
				Name:        toolscope.Confirmed("weather-report"),
				Description: "Formats weather reports.",
			},
			want: map[attribute.Key]string{
				genAISkillName:        "weather-report",
				genAISkillDescription: "Formats weather reports.",
			},
		},
		{
			name: "unconfirmed load_skill uses raw name and omits description",
			sk: toolscope.Skill{
				Kind: toolscope.SkillKindLoad,
				Name: toolscope.Unconfirmed("nonexistent-skill"),
			},
			want: map[attribute.Key]string{
				genAISkillName: "nonexistent-skill",
			},
		},
		{
			name: "load_skill_resource includes skill and resource names",
			sk: toolscope.Skill{
				Kind:         toolscope.SkillKindResourceLoad,
				Name:         toolscope.Unconfirmed("weather-report"),
				ResourcePath: toolscope.Unconfirmed("references/units.md"),
			},
			want: map[attribute.Key]string{
				genAISkillName:         "weather-report",
				genAISkillResourceName: "references/units.md",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			attrs := SpanAttributes(tc.sk)
			if tc.want == nil {
				if attrs != nil {
					t.Fatalf("SpanAttributes() = %v, want nil", attrs)
				}
				return
			}
			got := make(map[attribute.Key]string, len(attrs))
			for _, kv := range attrs {
				got[kv.Key] = kv.Value.Emit()
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("SpanAttributes() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
