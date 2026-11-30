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

package skill_test

import (
	"context"
	"fmt"
	"log"

	"google.golang.org/adk/v2/tool/skilltoolset/skill"
)

func ExampleNewSourceFromSkills() {
	ctx := context.Background()
	src, err := skill.NewSourceFromSkills(skill.Skill{
		Frontmatter: skill.Frontmatter{
			Name:        "report-writer",
			Description: "Writes weekly reports from a template.",
		},
		Instructions: "Read references/guide.md, then fill in the template.",
		Resources: skill.Resources{
			References: map[string]skill.Resource{"guide.md": skill.TextResource("# Guide")},
			Assets:     map[string]skill.Resource{"logo.png": skill.BinaryResource([]byte{0x89, 'P', 'N', 'G'})},
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	guide, err := skill.ReadResource(ctx, src, "report-writer", "references/guide.md")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(guide.IsBinary())
	fmt.Println(guide.Text())

	logo, err := skill.ReadResource(ctx, src, "report-writer", "assets/logo.png")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(logo.IsBinary())
	// Output:
	// false
	// # Guide
	// true
}
