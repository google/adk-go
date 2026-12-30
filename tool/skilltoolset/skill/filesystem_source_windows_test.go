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

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/google/go-cmp/cmp"
)

// A junction needs no special privilege, unlike a symlink on Windows, and Go
// reports it as fs.ModeIrregular.
func TestFileSystemSource_ListFrontmatters_Junction(t *testing.T) {
	root := t.TempDir()
	skillDir := filepath.Join(root, "shared", "test-skill")
	skillsDir := filepath.Join(root, "skills")
	for _, dir := range []string{skillDir, skillsDir} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"),
		[]byte("---\nname: test-skill\ndescription: test\n---\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	junction := filepath.Join(skillsDir, "test-skill")
	if out, err := exec.Command("cmd", "/c", "mklink", "/J", junction, skillDir).CombinedOutput(); err != nil {
		t.Skipf("cannot create a junction: %v: %s", err, out)
	}

	got, err := NewFileSystemSource(os.DirFS(skillsDir)).ListFrontmatters(t.Context())
	if err != nil {
		t.Fatalf("ListFrontmatters() error = %v", err)
	}
	want := []*Frontmatter{{Name: "test-skill", Description: "test"}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ListFrontmatters() mismatch (-want +got):\n%s", diff)
	}
}
