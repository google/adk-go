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
	"errors"
	"io"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/tool/skilltoolset/skill"
)

func inmemSkill(name string) skill.Skill {
	return skill.Skill{Frontmatter: skill.Frontmatter{Name: name, Description: "d"}}
}

func TestNewSourceFromSkills_ValidationAndDuplicates(t *testing.T) {
	t.Run("zero skills give an empty source", func(t *testing.T) {
		src, err := skill.NewSourceFromSkills()
		if err != nil {
			t.Fatalf("NewSourceFromSkills() error = %v, want nil", err)
		}
		fms, err := src.ListFrontmatters(t.Context())
		if err != nil {
			t.Fatalf("ListFrontmatters() error = %v, want nil", err)
		}
		if len(fms) != 0 {
			t.Errorf("ListFrontmatters() returned %d frontmatters, want 0", len(fms))
		}
	})

	tests := []struct {
		name       string
		skills     []skill.Skill
		wantPrefix string
		wantIs     error
	}{
		{
			name:       "invalid name",
			skills:     []skill.Skill{inmemSkill("Invalid_Name")},
			wantPrefix: `skill "Invalid_Name": invalid frontmatter: `,
			wantIs:     skill.ErrInvalidFrontmatter,
		},
		{
			name:       "first invalid skill after a valid one",
			skills:     []skill.Skill{inmemSkill("ok"), {Frontmatter: skill.Frontmatter{Name: "s1"}}},
			wantPrefix: `skill "s1": invalid frontmatter: `,
			wantIs:     skill.ErrInvalidFrontmatter,
		},
		{
			name:       "duplicate name",
			skills:     []skill.Skill{inmemSkill("dup"), inmemSkill("other"), inmemSkill("dup")},
			wantPrefix: `duplicate skill: "dup"`,
			wantIs:     skill.ErrDuplicateSkill,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			src, err := skill.NewSourceFromSkills(tc.skills...)
			if err == nil {
				t.Fatal("NewSourceFromSkills() error = nil, want an error")
			}
			if !strings.HasPrefix(err.Error(), tc.wantPrefix) {
				t.Errorf("NewSourceFromSkills() error = %q, want prefix %q", err, tc.wantPrefix)
			}
			if tc.wantIs != nil && !errors.Is(err, tc.wantIs) {
				t.Errorf("NewSourceFromSkills() error = %v, want errors.Is %v", err, tc.wantIs)
			}
			if src != nil {
				t.Errorf("NewSourceFromSkills() source = %v, want nil on error", src)
			}
		})
	}
}

func TestSourceFromSkills_LoadAndMutationIsolation(t *testing.T) {
	refs := map[string]skill.Resource{"sub/doc.md": skill.TextResource("nested ref")}
	assets := map[string]skill.Resource{"logo.png": skill.BinaryResource([]byte("png-utf8"))}
	scripts := map[string]skill.Script{"run.sh": {Src: "echo hi"}}
	skills := []skill.Skill{
		{
			Frontmatter:  skill.Frontmatter{Name: "b-skill", Description: "second"},
			Instructions: "Do B.",
		},
		{
			Frontmatter:  skill.Frontmatter{Name: "a-skill", Description: "first"},
			Instructions: "Do A.",
			Resources:    skill.Resources{References: refs, Assets: assets, Scripts: scripts},
		},
	}
	src, err := skill.NewSourceFromSkills(skills...)
	if err != nil {
		t.Fatalf("NewSourceFromSkills() error = %v", err)
	}

	// Changes the caller makes after construction must not reach the source.
	refs["sub/doc.md"] = skill.TextResource("changed")
	refs["added.md"] = skill.TextResource("added")
	delete(assets, "logo.png")
	scripts["run.sh"] = skill.Script{Src: "changed"}
	skills[1].Instructions = "changed"
	skills[1].Frontmatter.Description = "changed"

	t.Run("ListFrontmatters keeps the given order and returns copies", func(t *testing.T) {
		fms, err := src.ListFrontmatters(t.Context())
		if err != nil {
			t.Fatalf("ListFrontmatters() error = %v", err)
		}
		want := []*skill.Frontmatter{
			{Name: "b-skill", Description: "second"},
			{Name: "a-skill", Description: "first"},
		}
		if diff := cmp.Diff(want, fms); diff != "" {
			t.Fatalf("ListFrontmatters() mismatch (-want +got):\n%s", diff)
		}
		fms[0].Description = "mutated"
		again, err := src.ListFrontmatters(t.Context())
		if err != nil {
			t.Fatalf("ListFrontmatters() error = %v", err)
		}
		if diff := cmp.Diff(want, again); diff != "" {
			t.Errorf("ListFrontmatters() after mutating a result mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("LoadFrontmatter returns a copy", func(t *testing.T) {
		fm, err := src.LoadFrontmatter(t.Context(), "a-skill")
		if err != nil {
			t.Fatalf("LoadFrontmatter() error = %v", err)
		}
		if diff := cmp.Diff(&skill.Frontmatter{Name: "a-skill", Description: "first"}, fm); diff != "" {
			t.Fatalf("LoadFrontmatter() mismatch (-want +got):\n%s", diff)
		}
		fm.Description = "mutated"
		again, err := src.LoadFrontmatter(t.Context(), "a-skill")
		if err != nil {
			t.Fatalf("LoadFrontmatter() error = %v", err)
		}
		if again.Description != "first" {
			t.Errorf("LoadFrontmatter().Description after mutating a result = %q, want %q", again.Description, "first")
		}
		if _, err := src.LoadFrontmatter(t.Context(), "unknown"); !errors.Is(err, skill.ErrSkillNotFound) {
			t.Errorf("LoadFrontmatter(unknown) error = %v, want %v", err, skill.ErrSkillNotFound)
		}
	})

	t.Run("LoadInstructions", func(t *testing.T) {
		got, err := src.LoadInstructions(t.Context(), "a-skill")
		if err != nil {
			t.Fatalf("LoadInstructions() error = %v", err)
		}
		if got != "Do A." {
			t.Errorf("LoadInstructions() = %q, want %q", got, "Do A.")
		}
		if _, err := src.LoadInstructions(t.Context(), "unknown"); !errors.Is(err, skill.ErrSkillNotFound) {
			t.Errorf("LoadInstructions(unknown) error = %v, want %v", err, skill.ErrSkillNotFound)
		}
	})

	reads := []struct {
		name, skill, path string
		wantBinary        bool
		wantContent       string
		wantErr           error
	}{
		{name: "nested reference", skill: "a-skill", path: "references/sub/doc.md", wantContent: "nested ref"},
		{name: "binary asset", skill: "a-skill", path: "assets/logo.png", wantBinary: true, wantContent: "png-utf8"},
		{name: "script as text", skill: "a-skill", path: "scripts/run.sh", wantContent: "echo hi"},
		{name: "key added after construction", skill: "a-skill", path: "references/added.md", wantErr: skill.ErrResourceNotFound},
		{name: "uncleaned path is not cleaned", skill: "a-skill", path: "references/./sub/doc.md", wantErr: skill.ErrResourceNotFound},
		{name: "skill without resources", skill: "b-skill", path: "assets/logo.png", wantErr: skill.ErrResourceNotFound},
		{name: "missing script", skill: "a-skill", path: "scripts/missing.sh", wantErr: skill.ErrResourceNotFound},
		{name: "invalid prefix", skill: "a-skill", path: "invalid/doc.md", wantErr: skill.ErrInvalidResourcePath},
		{name: "prefix without slash", skill: "a-skill", path: "references", wantErr: skill.ErrInvalidResourcePath},
		{name: "unknown skill before path check", skill: "unknown", path: "invalid/doc.md", wantErr: skill.ErrSkillNotFound},
	}
	for _, tc := range reads {
		t.Run("ReadResource "+tc.name, func(t *testing.T) {
			res, err := skill.ReadResource(t.Context(), src, tc.skill, tc.path)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("ReadResource(%q, %q) error = %v, want %v", tc.skill, tc.path, err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("ReadResource(%q, %q) error = %v", tc.skill, tc.path, err)
			}
			if res.IsBinary() != tc.wantBinary {
				t.Errorf("ReadResource(%q, %q).IsBinary() = %v, want %v", tc.skill, tc.path, res.IsBinary(), tc.wantBinary)
			}
			if res.Text() != tc.wantContent {
				t.Errorf("ReadResource(%q, %q).Text() = %q, want %q", tc.skill, tc.path, res.Text(), tc.wantContent)
			}
		})
		t.Run("LoadResource "+tc.name, func(t *testing.T) {
			rc, err := src.LoadResource(t.Context(), tc.skill, tc.path)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("LoadResource(%q, %q) error = %v, want %v", tc.skill, tc.path, err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("LoadResource(%q, %q) error = %v", tc.skill, tc.path, err)
			}
			got, err := io.ReadAll(rc)
			if err != nil {
				t.Fatalf("reading LoadResource(%q, %q): %v", tc.skill, tc.path, err)
			}
			if err := rc.Close(); err != nil {
				t.Errorf("closing LoadResource(%q, %q): %v", tc.skill, tc.path, err)
			}
			if string(got) != tc.wantContent {
				t.Errorf("LoadResource(%q, %q) content = %q, want %q", tc.skill, tc.path, got, tc.wantContent)
			}
		})
	}
}

func TestSourceFromSkills_ListResources(t *testing.T) {
	s := inmemSkill("s")
	s.Resources = skill.Resources{
		References: map[string]skill.Resource{
			"sub/r2.md": skill.TextResource("r2"),
			"r1.md":     skill.TextResource("r1"),
		},
		Scripts: map[string]skill.Script{"s1.sh": {Src: "echo"}},
	}
	src, err := skill.NewSourceFromSkills(s)
	if err != nil {
		t.Fatalf("NewSourceFromSkills() error = %v", err)
	}

	all := []string{"references/r1.md", "references/sub/r2.md", "scripts/s1.sh"}
	tests := []struct {
		subpath string
		want    []string
	}{
		{subpath: "", want: all},
		{subpath: ".", want: all},
		{subpath: "references", want: []string{"references/r1.md", "references/sub/r2.md"}},
		{subpath: "references/", want: []string{"references/r1.md", "references/sub/r2.md"}},
		{subpath: "references/sub", want: []string{"references/sub/r2.md"}},
		{subpath: "references/sub/r2.md", want: []string{"references/sub/r2.md"}},
		{subpath: "references/r", want: nil},
		{subpath: "assets", want: nil},
	}
	for _, tc := range tests {
		t.Run(tc.subpath, func(t *testing.T) {
			got, err := src.ListResources(t.Context(), "s", tc.subpath)
			if err != nil {
				t.Fatalf("ListResources(%q) error = %v", tc.subpath, err)
			}
			if len(tc.want) == 0 {
				if len(got) != 0 {
					t.Errorf("ListResources(%q) = %q, want empty", tc.subpath, got)
				}
				return
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("ListResources(%q) mismatch (-want +got):\n%s", tc.subpath, diff)
			}
		})
	}

	t.Run("invalid first segment", func(t *testing.T) {
		if _, err := src.ListResources(t.Context(), "s", "unknown_dir"); !errors.Is(err, skill.ErrInvalidResourcePath) {
			t.Errorf("ListResources(unknown_dir) error = %v, want %v", err, skill.ErrInvalidResourcePath)
		}
	})
	t.Run("unknown skill", func(t *testing.T) {
		if _, err := src.ListResources(t.Context(), "unknown", "."); !errors.Is(err, skill.ErrSkillNotFound) {
			t.Errorf("ListResources(unknown skill) error = %v, want %v", err, skill.ErrSkillNotFound)
		}
	})
}
