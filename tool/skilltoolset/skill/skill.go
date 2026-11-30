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

package skill

// Skill is one skill held in memory: frontmatter, instructions and resources.
//
// Skill is plain data with no hidden state; its zero value is an empty skill
// whose frontmatter does not pass [Validate]. [NewSourceFromSkills] serves skills
// built from this type.
type Skill struct {
	// Frontmatter is the skill's metadata. Its Name identifies the skill.
	Frontmatter Frontmatter
	// Instructions is the Markdown body of the skill, the text that follows
	// the frontmatter in a SKILL.md file.
	Instructions string
	// Resources holds the skill's references, assets and scripts.
	Resources Resources
}

// Resources holds the files of one skill. Keys are the names after the
// "references/", "assets/" or "scripts/" prefix and may contain "/". A
// resource is looked up by its exact key: "references/a.md" finds the key
// "a.md" of References, and "references/./a.md" finds nothing.
//
// The zero value holds no resources; a nil map reads as empty.
type Resources struct {
	// References holds additional instructions, served under "references/".
	References map[string]Resource
	// Assets holds material such as templates, images or schemas, served
	// under "assets/".
	Assets map[string]Resource
	// Scripts holds executable scripts, served as text under "scripts/".
	Scripts map[string]Script
}

// Script is the source text of one script.
type Script struct {
	// Src is the script's source text.
	Src string
}
