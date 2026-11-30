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

package skilltool_test

import (
	"testing"

	"google.golang.org/adk/v2/tool/skilltoolset/internal/skilltool"
	"google.golang.org/adk/v2/tool/skilltoolset/skill"
)

func TestSkillsToXML_EscapesQuotesAsNamedAndHexReferences(t *testing.T) {
	tests := []struct {
		name string
		fm   *skill.Frontmatter
		want string
	}{
		{
			name: "quotes and markup",
			fm:   &skill.Frontmatter{Name: "a'b", Description: "d'\"&<>"},
			want: "<available_skills>\n<skill>\n<name>\na&#x27;b\n</name>\n<description>\nd&#x27;&quot;&amp;&lt;&gt;\n</description>\n</skill>\n</available_skills>",
		},
		{
			name: "numeric reference in the input is escaped, not rewritten",
			fm:   &skill.Frontmatter{Name: "s", Description: "&#39;&#34;"},
			want: "<available_skills>\n<skill>\n<name>\ns\n</name>\n<description>\n&amp;#39;&amp;#34;\n</description>\n</skill>\n</available_skills>",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := skilltool.SkillsToXML([]*skill.Frontmatter{tt.fm})
			if got != tt.want {
				t.Errorf("SkillsToXML() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestSkillsToXML_Empty(t *testing.T) {
	got := skilltool.SkillsToXML(nil)
	want := "<available_skills>\n</available_skills>"
	if got != want {
		t.Errorf("SkillsToXML(nil) = %q, want %q", got, want)
	}
}
