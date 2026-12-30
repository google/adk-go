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
	"bytes"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"testing"
	"testing/fstest"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
)

func TestFileSystemSource_ListFrontmatters(t *testing.T) {
	tests := []struct {
		name    string
		source  Source
		want    []*Frontmatter
		wantErr error
	}{
		{
			name: "Success",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"math-skill/SKILL.md": &fstest.MapFile{
					Data: []byte("---\nname: math-skill\ndescription: test\n---\n"),
				},
				"weather-skill/SKILL.md": &fstest.MapFile{
					Data: []byte("---\nname: weather-skill\ndescription: test\n---\n"),
				},
				"random-file.txt":   &fstest.MapFile{Data: []byte("should be ignored")},
				"SKILL.md":          &fstest.MapFile{Data: []byte("should be ignored")},
				"dir/not-skill.txt": &fstest.MapFile{Data: []byte("should be ignored")},
				"sub/dir/SKILL.md":  &fstest.MapFile{Data: []byte("should be ignored")},
			}}),
			want: []*Frontmatter{
				{Name: "math-skill", Description: "test"},
				{Name: "weather-skill", Description: "test"},
			},
		},
		{
			name: "Allowed tools formats",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"spec-skill/SKILL.md": &fstest.MapFile{
					Data: []byte("---\nname: spec-skill\ndescription: test\nallowed-tools: Bash(git:*) Bash(jq:*) Read\n---\nInstructions."),
				},
				"list-skill/SKILL.md": &fstest.MapFile{
					Data: []byte("---\nname: list-skill\ndescription: test\nallowed-tools:\n  - Bash(git:*)\n  - Bash(jq:*)\n  - Read\n---\nInstructions."),
				},
				"other-skill/SKILL.md": &fstest.MapFile{
					Data: []byte("---\nname: other-skill\ndescription: test\n---\nInstructions."),
				},
			}}),
			want: []*Frontmatter{
				{Name: "spec-skill", Description: "test", AllowedTools: []string{"Bash(git:*)", "Bash(jq:*)", "Read"}},
				{Name: "list-skill", Description: "test", AllowedTools: []string{"Bash(git:*)", "Bash(jq:*)", "Read"}},
				{Name: "other-skill", Description: "test"},
			},
		},
		{
			name: "Name mismatch",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: wrong-skill\ndescription: test\n---\n")},
			}}),
			wantErr: ErrInvalidSkillName,
		},
		{
			name: "Invalid frontmatter",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---[INVALID_YAML")},
			}}),
			wantErr: ErrInvalidFrontmatter,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.source.ListFrontmatters(t.Context())

			if !errors.Is(err, tt.wantErr) {
				t.Errorf("ListFrontmatters() expected error %v, got %v", tt.wantErr, err)
			}
			if diff := cmp.Diff(tt.want, got, cmpopts.SortSlices(func(a, b *Frontmatter) bool { return a.Name < b.Name })); diff != "" {
				t.Errorf("ListFrontmatters() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestFileSystemSource_ListFrontmatters_OnListInvalidSkill(t *testing.T) {
	filesystem := plainFS{fstest.MapFS{
		"bad-yaml/SKILL.md":   &fstest.MapFile{Data: []byte("---[INVALID_YAML")},
		"dir/not-skill.txt":   &fstest.MapFile{Data: []byte("a directory without SKILL.md")},
		"math-skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: math-skill\ndescription: test\n---\n")},
		"renamed/SKILL.md":    &fstest.MapFile{Data: []byte("---\nname: other\ndescription: test\n---\n")},
	}}

	t.Run("nil return skips the skill", func(t *testing.T) {
		reported := map[string]error{}
		source, err := NewFileSystemSourceWithConfig(FileSystemSourceConfig{
			FileSystem: filesystem,
			OnListInvalidSkill: func(name string, err error) error {
				reported[name] = err
				return nil
			},
		})
		if err != nil {
			t.Fatalf("NewFileSystemSourceWithConfig() error = %v", err)
		}

		got, err := source.ListFrontmatters(t.Context())
		if err != nil {
			t.Fatalf("ListFrontmatters() error = %v", err)
		}
		want := []*Frontmatter{{Name: "math-skill", Description: "test"}}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("ListFrontmatters() mismatch (-want +got):\n%s", diff)
		}
		wantReported := map[string]error{"bad-yaml": ErrInvalidFrontmatter, "renamed": ErrInvalidSkillName}
		if diff := cmp.Diff(wantReported, reported, cmpopts.EquateErrors()); diff != "" {
			t.Errorf("OnListInvalidSkill calls mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("non-nil return aborts the listing", func(t *testing.T) {
		errStop := errors.New("stop")
		var calls []string
		source, err := NewFileSystemSourceWithConfig(FileSystemSourceConfig{
			FileSystem: filesystem,
			OnListInvalidSkill: func(name string, err error) error {
				calls = append(calls, name)
				return errStop
			},
		})
		if err != nil {
			t.Fatalf("NewFileSystemSourceWithConfig() error = %v", err)
		}

		got, err := source.ListFrontmatters(t.Context())
		if !errors.Is(err, errStop) {
			t.Errorf("ListFrontmatters() error = %v, want %v", err, errStop)
		}
		if got != nil {
			t.Errorf("ListFrontmatters() = %v, want nil", got)
		}
		if diff := cmp.Diff([]string{"bad-yaml"}, calls); diff != "" {
			t.Errorf("OnListInvalidSkill calls mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("a SKILL.md that cannot be opened is not offered", func(t *testing.T) {
		called := false
		source, err := NewFileSystemSourceWithConfig(FileSystemSourceConfig{
			FileSystem: deniedFS{FS: filesystem, denied: "math-skill/SKILL.md"},
			OnListInvalidSkill: func(name string, err error) error {
				called = called || name == "math-skill"
				return nil
			},
		})
		if err != nil {
			t.Fatalf("NewFileSystemSourceWithConfig() error = %v", err)
		}

		if _, err := source.ListFrontmatters(t.Context()); !errors.Is(err, fs.ErrPermission) {
			t.Errorf("ListFrontmatters() error = %v, want %v", err, fs.ErrPermission)
		}
		if called {
			t.Error("OnListInvalidSkill was called for a SKILL.md that could not be opened")
		}
	})

	t.Run("without a callback the first invalid skill fails the listing", func(t *testing.T) {
		source, err := NewFileSystemSourceWithConfig(FileSystemSourceConfig{FileSystem: filesystem})
		if err != nil {
			t.Fatalf("NewFileSystemSourceWithConfig() error = %v", err)
		}
		if _, err := source.ListFrontmatters(t.Context()); !errors.Is(err, ErrInvalidFrontmatter) {
			t.Errorf("ListFrontmatters() error = %v, want %v", err, ErrInvalidFrontmatter)
		}
	})
}

func TestFileSystemSource_ListFrontmatters_Links(t *testing.T) {
	mapFS := fstest.MapFS{}
	putTestFile(mapFS, "file.txt", "not a directory")
	putTestFile(mapFS, "not-skill/readme.txt", "a directory without SKILL.md")
	putTestFile(mapFS, "plain/SKILL.md", "---\nname: plain\ndescription: test\n---\n")
	putTestFile(mapFS, "not-skill/shared/linked/SKILL.md", "---\nname: linked\ndescription: test\n---\n")
	putTestLink(mapFS, "linked", "not-skill/shared/linked")
	putTestLink(mapFS, "dangling", "missing")
	putTestLink(mapFS, "to-file", "file.txt")
	putTestLink(mapFS, "to-not-skill", "not-skill")

	t.Run("lists a link to a skill and ignores other links", func(t *testing.T) {
		want := []*Frontmatter{{Name: "linked", Description: "test"}, {Name: "plain", Description: "test"}}
		for _, filesystem := range []fs.FS{mapFS, plainFS{mapFS}} {
			got, err := NewFileSystemSource(filesystem).ListFrontmatters(t.Context())
			if err != nil {
				t.Fatalf("ListFrontmatters() on %T error = %v", filesystem, err)
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("ListFrontmatters() on %T mismatch (-want +got):\n%s", filesystem, diff)
			}
		}
	})

	t.Run("treats a link named unlike its skill as an invalid skill", func(t *testing.T) {
		mapFS := fstest.MapFS{}
		putTestFile(mapFS, "foo/SKILL.md", "---\nname: foo\ndescription: test\n---\n")
		putTestLink(mapFS, "latest", "foo")
		if _, err := NewFileSystemSource(mapFS).ListFrontmatters(t.Context()); !errors.Is(err, ErrInvalidSkillName) {
			t.Errorf("ListFrontmatters() error = %v, want %v", err, ErrInvalidSkillName)
		}

		var skipped []string
		source, err := NewFileSystemSourceWithConfig(FileSystemSourceConfig{
			FileSystem: mapFS,
			OnListInvalidSkill: func(name string, err error) error {
				skipped = append(skipped, name)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("NewFileSystemSourceWithConfig() error = %v", err)
		}
		got, err := source.ListFrontmatters(t.Context())
		if err != nil {
			t.Fatalf("ListFrontmatters() error = %v", err)
		}
		if diff := cmp.Diff([]*Frontmatter{{Name: "foo", Description: "test"}}, got); diff != "" {
			t.Errorf("ListFrontmatters() mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"latest"}, skipped); diff != "" {
			t.Errorf("OnListInvalidSkill calls mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("returns a permission error", func(t *testing.T) {
		source := NewFileSystemSource(deniedFS{FS: mapFS, denied: "linked"})
		if _, err := source.ListFrontmatters(t.Context()); !errors.Is(err, fs.ErrPermission) {
			t.Errorf("ListFrontmatters() error = %v, want %v", err, fs.ErrPermission)
		}
	})
}

// A loop and, in an os.Root, a link out of the root are links the filesystem
// refuses to follow. They must not fail the listing of the other skills, and
// neither must a link to a file.
func TestFileSystemSource_ListFrontmatters_IgnoresOtherLinks(t *testing.T) {
	dir := t.TempDir()
	skillsDir := filepath.Join(dir, "skills")
	content := []byte("---\nname: test-skill\ndescription: test\n---\n")
	for _, skillDir := range []string{filepath.Join(skillsDir, "test-skill"), filepath.Join(dir, "outside")} {
		if err := os.MkdirAll(skillDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"), content, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	links := map[string]string{
		"loop":    "loop",
		"outside": filepath.Join("..", "outside"),
		"to-file": filepath.Join("test-skill", "SKILL.md"),
	}
	for name, target := range links {
		if err := os.Symlink(target, filepath.Join(skillsDir, name)); err != nil {
			t.Skipf("symlinks not supported on this filesystem: %v", err)
		}
	}
	root, err := os.OpenRoot(skillsDir)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = root.Close() }()

	got, err := NewFileSystemSource(root.FS()).ListFrontmatters(t.Context())
	if err != nil {
		t.Fatalf("ListFrontmatters() error = %v", err)
	}
	want := []*Frontmatter{{Name: "test-skill", Description: "test"}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ListFrontmatters() mismatch (-want +got):\n%s", diff)
	}
}

func TestNewFileSystemSourceWithConfig_RequiresFileSystem(t *testing.T) {
	if _, err := NewFileSystemSourceWithConfig(FileSystemSourceConfig{}); err == nil {
		t.Error("NewFileSystemSourceWithConfig() error = nil, want an error for a nil FileSystem")
	}
}

// deniedFS is an fs.FS whose Open fails with fs.ErrPermission for one file.
type deniedFS struct {
	fs.FS
	denied string
}

func (d deniedFS) Open(name string) (fs.File, error) {
	if name == d.denied {
		return nil, &fs.PathError{Op: "open", Path: name, Err: fs.ErrPermission}
	}
	return d.FS.Open(name)
}

func TestFileSystemSource_LoadFrontmatter(t *testing.T) {
	tests := []struct {
		name    string
		source  Source
		want    *Frontmatter
		wantErr error
	}{
		{
			name: "Success",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
			}}),
			want: &Frontmatter{Name: "test-skill", Description: "test"},
		},
		{
			name: "Name mismatch",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: wrong-skill\ndescription: test\n---\n")},
			}}),
			wantErr: ErrInvalidSkillName,
		},
		{
			name: "Invalid frontmatter",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---[INVALID_YAML")},
			}}),
			wantErr: ErrInvalidFrontmatter,
		},
		{
			name:    "Skill not found",
			source:  NewFileSystemSource(plainFS{fstest.MapFS{}}),
			wantErr: ErrSkillNotFound,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.source.LoadFrontmatter(t.Context(), "test-skill")

			if !errors.Is(err, tt.wantErr) {
				t.Errorf("LoadFrontmatter(%q) expected error %v, got %v", "test-skill", tt.wantErr, err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("LoadFrontmatter(%q) mismatch (-want +got):\n%s", "test-skill", diff)
			}
		})
	}
}

func TestFileSystemSource_LoadInstructions(t *testing.T) {
	tests := []struct {
		name    string
		source  Source
		want    string
		wantErr error
	}{
		{
			name: "Success",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\nMath instructions.")},
			}}),
			want: "Math instructions.",
		},
		{
			name: "Trims surrounding whitespace",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n\n  # Math\n\n  - Add numbers.\n\n")},
			}}),
			want: "# Math\n\n  - Add numbers.",
		},
		{
			name: "Name mismatch",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: wrong-name\ndescription: test\n---\n")},
			}}),
			wantErr: ErrInvalidSkillName,
		},
		{
			name: "Invalid YAML",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---[INVALID_YAML")},
			}}),
			wantErr: ErrInvalidFrontmatter,
		},
		{
			name:    "Skill not found",
			source:  NewFileSystemSource(plainFS{fstest.MapFS{}}),
			wantErr: ErrSkillNotFound,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.source.LoadInstructions(t.Context(), "test-skill")

			if !errors.Is(err, tt.wantErr) {
				t.Errorf("LoadInstructions(%q) expected error %v, got %v", "test-skill", tt.wantErr, err)
			}
			if got != tt.want {
				t.Errorf("LoadInstructions(%q) = %q, want %q", "skill-name", got, tt.want)
			}
		})
	}
}

func TestFileSystemSource_LoadResource(t *testing.T) {
	tests := []struct {
		name         string
		resourcePath string
		source       Source
		wantErr      error
		want         []byte
	}{
		{
			name:         "Success Asset",
			resourcePath: "assets/image.png",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md":         &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
				"test-skill/assets/image.png": &fstest.MapFile{Data: []byte("image-data")},
			}}),
			want: []byte("image-data"),
		},
		{
			name:         "Success Reference",
			resourcePath: "references/doc.txt",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md":           &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
				"test-skill/references/doc.txt": &fstest.MapFile{Data: []byte("doc-data")},
			}}),
			want: []byte("doc-data"),
		},
		{
			name:         "Success Script",
			resourcePath: "scripts/script.py",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md":          &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
				"test-skill/scripts/script.py": &fstest.MapFile{Data: []byte("python-code")},
			}}),
			want: []byte("python-code"),
		},
		{
			name:         "Success Clean Path resolves traversal safely",
			resourcePath: "assets/../assets/images/../images/./image.png",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md":                &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
				"test-skill/assets/images/image.png": &fstest.MapFile{Data: []byte("image-data")},
			}}),
			want: []byte("image-data"),
		},
		{
			name:         "Error Skill Not Found",
			resourcePath: "assets/image.png",
			source:       NewFileSystemSource(plainFS{fstest.MapFS{}}),
			wantErr:      ErrSkillNotFound,
		},
		{
			name:         "Error Not a Skill",
			resourcePath: "assets/image.png",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				// No SKILL.md file - not a skill.
				"test-skill/assets/image.png": &fstest.MapFile{Data: []byte("image-data")},
			}}),
			wantErr: ErrSkillNotFound,
		},
		{
			name:         "Error Invalid Skill Name",
			resourcePath: "assets/image.png",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md":         &fstest.MapFile{Data: []byte("---\nname: wrong-name\ndescription: test\n---\n")},
				"test-skill/assets/image.png": &fstest.MapFile{Data: []byte("image-data")},
			}}),
			wantErr: ErrInvalidSkillName,
		},
		{
			name:         "Error Invalid Frontmatter",
			resourcePath: "assets/image.png",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md":         &fstest.MapFile{Data: []byte("Invalid YAML")},
				"test-skill/assets/image.png": &fstest.MapFile{Data: []byte("image-data")},
			}}),
			wantErr: ErrInvalidFrontmatter,
		},
		{
			name:         "Error Traversal Attempt",
			resourcePath: "../../etc/passwd",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
			}}),
			wantErr: ErrInvalidResourcePath,
		},
		{
			name:         "Error Unauthorized Directory",
			resourcePath: "unauthorized/file.txt",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md":              &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
				"test-skill/unauthorized/file.txt": &fstest.MapFile{Data: []byte("secret")},
			}}),
			wantErr: ErrInvalidResourcePath,
		},
		{
			name:         "Error File Not Found",
			resourcePath: "assets/missing.png",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
			}}),
			wantErr: ErrResourceNotFound,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			resource, err := tc.source.LoadResource(t.Context(), "test-skill", tc.resourcePath)

			if !errors.Is(err, tc.wantErr) {
				t.Errorf("LoadResource(%q, %q) error = %v, want %v", "test-skill", tc.resourcePath, err, tc.wantErr)
			}
			if err != nil {
				return
			}
			defer func() {
				_ = resource.Close()
			}()
			got, err := io.ReadAll(resource)
			if err != nil {
				t.Fatalf("LoadResource(%q, %q) failed to read resource: %v", "test-skill", tc.resourcePath, err)
			}
			if !bytes.Equal(got, tc.want) {
				t.Errorf("LoadResource(%q, %q) = %q, want %q", "test-skill", tc.resourcePath, got, tc.want)
			}
		})
	}
}

// TestFileSystemSource_LoadResource_SymlinkEscape exercises LoadResource
// against a real on-disk filesystem (os.DirFS), to confirm the check holds
// against actual OS symlink-following behavior and not only the synthetic
// symlinks fstest.MapFS can represent -- MapFS has supported symlinks
// since Go 1.25, and
// TestFileSystemSource_LoadResource_WindowsStyleSymlinkTarget below uses
// one directly.
//
// A skill is free to ship a symlink inside assets/, references/, or
// scripts/ (a normal thing for a skill bundle to do, e.g. linking a shared
// asset). Before the fix, LoadResource validated resourcePath as a string
// but then opened it with the OS, which transparently follows any symlink
// in the path -- so a symlink pointing outside the skill's own directory
// let LoadResource return the content of an arbitrary file on disk. This
// test fails without the resolveWithinSkill check in LoadResource.
func TestFileSystemSource_LoadResource_SymlinkEscape(t *testing.T) {
	root := t.TempDir()

	secretDir := filepath.Join(root, "outside-secret")
	if err := os.MkdirAll(secretDir, 0o755); err != nil {
		t.Fatal(err)
	}
	secretPath := filepath.Join(secretDir, "secret.txt")
	if err := os.WriteFile(secretPath, []byte("top-secret"), 0o600); err != nil {
		t.Fatal(err)
	}

	skillDir := filepath.Join(root, "test-skill")
	assetsDir := filepath.Join(skillDir, "assets")
	if err := os.MkdirAll(assetsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"),
		[]byte("---\nname: test-skill\ndescription: test\n---\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// An ordinary file, to confirm the fix does not break normal access.
	if err := os.WriteFile(filepath.Join(assetsDir, "image.png"),
		[]byte("image-data"), 0o644); err != nil {
		t.Fatal(err)
	}
	// The symlink a malicious (or merely careless) skill author ships
	// inside an otherwise-ordinary resource directory.
	if err := os.Symlink(secretDir, filepath.Join(assetsDir, "link")); err != nil {
		t.Skipf("symlinks not supported on this filesystem: %v", err)
	}

	source := NewFileSystemSource(os.DirFS(root))

	t.Run("Error_Symlink_Escape", func(t *testing.T) {
		resource, err := source.LoadResource(t.Context(), "test-skill", "assets/link/secret.txt")
		if !errors.Is(err, ErrInvalidResourcePath) {
			t.Fatalf("LoadResource(assets/link/secret.txt) error = %v, want %v", err, ErrInvalidResourcePath)
		}
		if resource != nil {
			_ = resource.Close()
		}
	})

	t.Run("Success_Ordinary_File_Still_Served", func(t *testing.T) {
		resource, err := source.LoadResource(t.Context(), "test-skill", "assets/image.png")
		if err != nil {
			t.Fatalf("LoadResource(assets/image.png) error = %v, want nil", err)
		}
		defer func() { _ = resource.Close() }()
		got, err := io.ReadAll(resource)
		if err != nil {
			t.Fatalf("read resource: %v", err)
		}
		if string(got) != "image-data" {
			t.Errorf("LoadResource(assets/image.png) = %q, want %q", got, "image-data")
		}
	})
}

// TestFileSystemSource_LoadResource_SymlinkWithinSkillAllowed exercises the
// case raised in review: a skill sharing one file between its resource
// directories via a symlink that stays inside the skill's own directory.
// This must keep working, or WithCompletePreloadSource fails for any
// skill that ships a symlink at all, not only ones that escape.
func TestFileSystemSource_LoadResource_SymlinkWithinSkillAllowed(t *testing.T) {
	root := t.TempDir()

	skillDir := filepath.Join(root, "test-skill")
	referencesDir := filepath.Join(skillDir, "references")
	assetsDir := filepath.Join(skillDir, "assets")
	if err := os.MkdirAll(referencesDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(assetsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"),
		[]byte("---\nname: test-skill\ndescription: test\n---\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(referencesDir, "shared.md"),
		[]byte("shared-content"), 0o644); err != nil {
		t.Fatal(err)
	}
	// A symlink that resolves to another resource directory of the same
	// skill -- this must be served, not rejected.
	if err := os.Symlink(filepath.Join("..", "references", "shared.md"),
		filepath.Join(assetsDir, "shared.md")); err != nil {
		t.Skipf("symlinks not supported on this filesystem: %v", err)
	}

	source := NewFileSystemSource(os.DirFS(root))
	resource, err := source.LoadResource(t.Context(), "test-skill", "assets/shared.md")
	if err != nil {
		t.Fatalf("LoadResource(assets/shared.md) error = %v, want nil", err)
	}
	defer func() { _ = resource.Close() }()
	got, err := io.ReadAll(resource)
	if err != nil {
		t.Fatalf("read resource: %v", err)
	}
	if string(got) != "shared-content" {
		t.Errorf("LoadResource(assets/shared.md) = %q, want %q", got, "shared-content")
	}
}

// TestFileSystemSource_LoadResource_SymlinkAsLastComponentEscape covers a
// symlink as the final path component (assets/passwd -> /etc/passwd),
// distinct from TestFileSystemSource_LoadResource_SymlinkEscape above,
// which only exercises a symlinked directory in the middle of the path.
func TestFileSystemSource_LoadResource_SymlinkAsLastComponentEscape(t *testing.T) {
	root := t.TempDir()

	secretPath := filepath.Join(root, "secret.txt")
	if err := os.WriteFile(secretPath, []byte("top-secret"), 0o600); err != nil {
		t.Fatal(err)
	}

	skillDir := filepath.Join(root, "test-skill")
	assetsDir := filepath.Join(skillDir, "assets")
	if err := os.MkdirAll(assetsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"),
		[]byte("---\nname: test-skill\ndescription: test\n---\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(secretPath, filepath.Join(assetsDir, "passwd")); err != nil {
		t.Skipf("symlinks not supported on this filesystem: %v", err)
	}

	source := NewFileSystemSource(os.DirFS(root))
	resource, err := source.LoadResource(t.Context(), "test-skill", "assets/passwd")
	if !errors.Is(err, ErrInvalidResourcePath) {
		t.Fatalf("LoadResource(assets/passwd) error = %v, want %v", err, ErrInvalidResourcePath)
	}
	if resource != nil {
		_ = resource.Close()
	}
}

// TestFileSystemSource_LoadResource_AbsoluteSymlinkTargetEscape covers a
// symlink whose stored target is itself an absolute path, which must be
// rejected outright since it cannot be reinterpreted as a path inside this
// filesystem.
func TestFileSystemSource_LoadResource_AbsoluteSymlinkTargetEscape(t *testing.T) {
	root := t.TempDir()

	secretPath := filepath.Join(root, "secret.txt")
	if err := os.WriteFile(secretPath, []byte("top-secret"), 0o600); err != nil {
		t.Fatal(err)
	}

	skillDir := filepath.Join(root, "test-skill")
	assetsDir := filepath.Join(skillDir, "assets")
	if err := os.MkdirAll(assetsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"),
		[]byte("---\nname: test-skill\ndescription: test\n---\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// os.Symlink(secretPath, ...) with an absolute secretPath (t.TempDir()
	// is always absolute) stores an absolute target, exercising this case
	// directly rather than through a symlinked intermediate directory.
	if err := os.Symlink(secretPath, filepath.Join(assetsDir, "link")); err != nil {
		t.Skipf("symlinks not supported on this filesystem: %v", err)
	}

	source := NewFileSystemSource(os.DirFS(root))
	resource, err := source.LoadResource(t.Context(), "test-skill", "assets/link")
	if !errors.Is(err, ErrInvalidResourcePath) {
		t.Fatalf("LoadResource(assets/link) error = %v, want %v", err, ErrInvalidResourcePath)
	}
	if resource != nil {
		_ = resource.Close()
	}
}

// TestFileSystemSource_WithCompletePreloadSource_SkillWithInternalSymlink
// reproduces the scenario from review: a source with two skills, one plain
// and one carrying a symlink that stays inside its own directory.
// WithCompletePreloadSource must still succeed; before this fix, the
// second skill's internal symlink made the whole preload -- including the
// unrelated first skill -- fail with err != nil.
func TestFileSystemSource_WithCompletePreloadSource_SkillWithInternalSymlink(t *testing.T) {
	root := t.TempDir()

	plainDir := filepath.Join(root, "plain")
	if err := os.MkdirAll(filepath.Join(plainDir, "assets"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(plainDir, "SKILL.md"),
		[]byte("---\nname: plain\ndescription: test\n---\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(plainDir, "assets", "a.txt"), []byte("a"), 0o644); err != nil {
		t.Fatal(err)
	}

	linkedDir := filepath.Join(root, "linked")
	if err := os.MkdirAll(filepath.Join(linkedDir, "references"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(linkedDir, "assets"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(linkedDir, "SKILL.md"),
		[]byte("---\nname: linked\ndescription: test\n---\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(linkedDir, "references", "shared.md"), []byte("shared"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join("..", "references", "shared.md"),
		filepath.Join(linkedDir, "assets", "shared.md")); err != nil {
		t.Skipf("symlinks not supported on this filesystem: %v", err)
	}

	source := NewFileSystemSource(os.DirFS(root))
	if _, _, err := WithCompletePreloadSource(t.Context(), source); err != nil {
		t.Fatalf("WithCompletePreloadSource() error = %v, want nil", err)
	}
}

// TestFileSystemSource_LoadResource_WindowsStyleSymlinkTarget uses an
// unwrapped fstest.MapFS to inject a symlink target with backslash
// separators directly, the way os.Symlink(filepath.Join(...), ...) stores
// one on Windows. This runs the same on every host OS, unlike a real
// os.Symlink call, whose separator depends on the OS running the test.
func TestFileSystemSource_LoadResource_WindowsStyleSymlinkTarget(t *testing.T) {
	tests := []struct {
		name       string
		target     string
		wantErr    error
		wantServed bool
	}{
		{
			name:       "Relative backslash target within skill is served",
			target:     `..\references\shared.md`,
			wantServed: true,
		},
		{
			name:    "Backslash target escaping the skill is rejected",
			target:  `..\..\outside\secret.txt`,
			wantErr: ErrInvalidResourcePath,
		},
		{
			name:    "Backslash drive-letter target is rejected outright",
			target:  `C:\Users\victim\.ssh\id_rsa`,
			wantErr: ErrInvalidResourcePath,
		},
		{
			name:    "Backslash UNC target is rejected outright",
			target:  `\\fileserver\share\secret.txt`,
			wantErr: ErrInvalidResourcePath,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mapFS := fstest.MapFS{
				"test-skill/SKILL.md":             &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
				"test-skill/references/shared.md": &fstest.MapFile{Data: []byte("shared-content")},
				"outside/secret.txt":              &fstest.MapFile{Data: []byte("top-secret")},
				"test-skill/assets/link": &fstest.MapFile{
					Mode: fs.ModeSymlink,
					Data: []byte(tt.target),
				},
			}

			source := NewFileSystemSource(mapFS)
			resource, err := source.LoadResource(t.Context(), "test-skill", "assets/link")

			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("LoadResource(assets/link) error = %v, want %v", err, tt.wantErr)
				}
				if resource != nil {
					_ = resource.Close()
				}
				return
			}

			if err != nil {
				t.Fatalf("LoadResource(assets/link) error = %v, want nil", err)
			}
			defer func() { _ = resource.Close() }()
			got, err := io.ReadAll(resource)
			if err != nil {
				t.Fatalf("read resource: %v", err)
			}
			if string(got) != "shared-content" {
				t.Errorf("LoadResource(assets/link) = %q, want %q", got, "shared-content")
			}
		})
	}
}

func TestFileSystemSource_ListResources(t *testing.T) {
	tests := []struct {
		name       string
		searchPath string
		source     Source
		wantErr    error
		want       []string
	}{
		{
			name:       "Success Root",
			searchPath: ".",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md":               &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
				"test-skill/unauthorized/file.txt":  &fstest.MapFile{Data: []byte("")},
				"test-skill/references/doc.txt":     &fstest.MapFile{Data: []byte("")},
				"test-skill/references/sub/doc.txt": &fstest.MapFile{Data: []byte("")},
				"test-skill/assets/image.png":       &fstest.MapFile{Data: []byte("")},
				"test-skill/scripts/script.py":      &fstest.MapFile{Data: []byte("")},
			}}),
			want: []string{
				"references/doc.txt",
				"references/sub/doc.txt",
				"assets/image.png",
				"scripts/script.py",
			},
		},
		{
			name:       "Success Root Empty search path",
			searchPath: ".",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md":           &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
				"test-skill/references/doc.txt": &fstest.MapFile{Data: []byte("")},
			}}),
			want: []string{"references/doc.txt"},
		},
		{
			name:       "Success Specific Dir",
			searchPath: "assets",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md":                &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
				"test-skill/references/doc.txt":      &fstest.MapFile{Data: []byte("")},
				"test-skill/assets/image.png":        &fstest.MapFile{Data: []byte("")},
				"test-skill/assets/images/image.png": &fstest.MapFile{Data: []byte("")},
			}}),
			want: []string{"assets/image.png", "assets/images/image.png"},
		},
		{
			name:       "Error Skill Not Found",
			searchPath: ".",
			source:     NewFileSystemSource(plainFS{fstest.MapFS{}}),
			wantErr:    ErrSkillNotFound,
		},
		{
			name:       "Error Skill name mismatch",
			searchPath: ".",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: wrong-skill\ndescription: test\n---\n")},
			}}),
			wantErr: ErrInvalidSkillName,
		},
		{
			name:       "Error Invalid frontmatter",
			searchPath: ".",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("Invalid YAML")},
			}}),
			wantErr: ErrInvalidFrontmatter,
		},
		{
			name:       "Error Unauthorized Directory",
			searchPath: "unauthorized",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md":              &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
				"test-skill/unauthorized/file.txt": &fstest.MapFile{Data: []byte("")},
			}}),
			wantErr: ErrInvalidResourcePath,
		},
		{
			name:       "Error Directory Not Found",
			searchPath: "references/missing_dir",
			source: NewFileSystemSource(plainFS{fstest.MapFS{
				"test-skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
			}}),
			wantErr: ErrResourceNotFound,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.source.ListResources(t.Context(), "test-skill", tt.searchPath)

			if !errors.Is(err, tt.wantErr) {
				t.Errorf("ListResources(%q, %q) error = %v, want %v", "test-skill", tt.searchPath, err, tt.wantErr)
			}
			if diff := cmp.Diff(tt.want, got, cmpopts.SortSlices(func(a, b string) bool { return a < b })); diff != "" {
				t.Errorf("ListResources(%q, %q) diff (-want +got):\n%s", "test-skill", tt.searchPath, diff)
			}
		})
	}
}

// plainFS is a minimal implementation of fs.FS that deliberately hides optional
// interface extensions like fs.ReadDirFS or fs.StatFS.
//
// We test exclusively against this minimal wrapper to ensure our Source
// implementation strictly relies only on the baseline fs.FS contract (Open)
// and doesn't accidentally depend on optional filesystem features.
type plainFS struct {
	fs fs.FS
}

func (p plainFS) Open(name string) (fs.File, error) {
	return p.fs.Open(name)
}

// TestFileSystemSource_ListResources_FiltersEscapingSymlinks confirms
// ListResources includes a symlink that stays inside the skill and
// silently omits one that would resolve outside it, on a filesystem that
// reports symlinks directly (unwrapped, so fs.ReadLinkFS is visible).
func TestFileSystemSource_ListResources_FiltersEscapingSymlinks(t *testing.T) {
	mapFS := fstest.MapFS{
		"test-skill/SKILL.md":             &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
		"test-skill/references/shared.md": &fstest.MapFile{Data: []byte("shared")},
		"outside/secret.txt":              &fstest.MapFile{Data: []byte("top-secret")},
		"test-skill/assets/inskill.md": &fstest.MapFile{
			Mode: fs.ModeSymlink,
			Data: []byte("../references/shared.md"),
		},
		"test-skill/assets/escape.txt": &fstest.MapFile{
			Mode: fs.ModeSymlink,
			Data: []byte("../../outside/secret.txt"),
		},
	}

	source := NewFileSystemSource(mapFS)
	got, err := source.ListResources(t.Context(), "test-skill", ".")
	if err != nil {
		t.Fatalf("ListResources() error = %v, want nil", err)
	}

	want := []string{"assets/inskill.md", "references/shared.md"}
	if diff := cmp.Diff(want, got, cmpopts.SortSlices(func(a, b string) bool { return a < b })); diff != "" {
		t.Errorf("ListResources() mismatch (-want +got):\n%s", diff)
	}
}

// TestFileSystemSource_LoadResource_SymlinkTargetThroughRegularFileRejected
// covers a link target that continues past a regular file via "..", which
// the OS refuses (ENOTDIR) since a regular file has no directory to "cd"
// out of. resolveWithinSkill must refuse the same way, rather than
// silently popping the regular file off as if it were a traversable
// directory.
func TestFileSystemSource_LoadResource_SymlinkTargetThroughRegularFileRejected(t *testing.T) {
	mapFS := fstest.MapFS{
		"test-skill/SKILL.md":                   &fstest.MapFile{Data: []byte("---\nname: test-skill\ndescription: test\n---\n")},
		"test-skill/references/nested/file.txt": &fstest.MapFile{Data: []byte("file-content")},
		"test-skill/references/nested/doc.txt":  &fstest.MapFile{Data: []byte("doc-content")},
		"test-skill/assets/sub": &fstest.MapFile{
			Mode: fs.ModeSymlink,
			Data: []byte("../references/nested/file.txt"), // resolves to a FILE, not a directory
		},
		"test-skill/assets/link": &fstest.MapFile{
			Mode: fs.ModeSymlink,
			Data: []byte("sub/../doc.txt"), // tries to go "up" out of sub, which is a file
		},
	}

	source := NewFileSystemSource(mapFS)
	resource, err := source.LoadResource(t.Context(), "test-skill", "assets/link")
	if !errors.Is(err, ErrInvalidResourcePath) {
		t.Fatalf("LoadResource(assets/link) error = %v, want %v", err, ErrInvalidResourcePath)
	}
	if resource != nil {
		_ = resource.Close()
	}
}

// putTestFile adds a regular file to mapFS.
func putTestFile(mapFS fstest.MapFS, name, content string) {
	mapFS[name] = &fstest.MapFile{Data: []byte(content)}
}

// putTestLink adds a symlink with the given target to mapFS.
func putTestLink(mapFS fstest.MapFS, name, target string) {
	mapFS[name] = &fstest.MapFile{Mode: fs.ModeSymlink, Data: []byte(target)}
}

// lstatFailFS is an fstest.MapFS whose Lstat fails with a permission error
// for one path, the way a directory that can be read but not searched does.
type lstatFailFS struct {
	fstest.MapFS
	failPath string
}

func (l lstatFailFS) Lstat(name string) (fs.FileInfo, error) {
	if name == l.failPath {
		return nil, &fs.PathError{Op: "lstat", Path: name, Err: fs.ErrPermission}
	}
	return l.MapFS.Lstat(name)
}

// TestFileSystemSource_LoadResource_PathPastPlainFile checks that a path that
// continues below an ordinary file, with no symlink involved, is reported as
// not found. That is the answer a filesystem that does not report symlinks
// and the Cloud Storage source give for the same path, so the three must
// agree. The map is unwrapped so that fs.ReadLinkFS is visible and
// resolveWithinSkill runs.
func TestFileSystemSource_LoadResource_PathPastPlainFile(t *testing.T) {
	mapFS := fstest.MapFS{}
	putTestFile(mapFS, "test-skill/SKILL.md", "---\nname: test-skill\ndescription: test\n---\n")
	putTestFile(mapFS, "test-skill/references/a.md", "a file")

	source := NewFileSystemSource(mapFS)
	resource, err := source.LoadResource(t.Context(), "test-skill", "references/a.md/x")
	if resource != nil {
		_ = resource.Close()
	}
	if !errors.Is(err, ErrResourceNotFound) {
		t.Fatalf("LoadResource(references/a.md/x) error = %v, want %v", err, ErrResourceNotFound)
	}
	if errors.Is(err, ErrInvalidResourcePath) {
		t.Errorf("LoadResource(references/a.md/x) error = %v, must not be %v", err, ErrInvalidResourcePath)
	}
}

// TestFileSystemSource_ListResources_ReturnsNonContainmentErrors checks that
// ListResources leaves out only paths that fail the containment check. Any
// other failure, such as permission denied, is returned rather than hidden,
// so a caller such as WithCompletePreloadSource does not quietly end up with
// fewer resources than the skill has.
func TestFileSystemSource_ListResources_ReturnsNonContainmentErrors(t *testing.T) {
	mapFS := fstest.MapFS{}
	putTestFile(mapFS, "test-skill/SKILL.md", "---\nname: test-skill\ndescription: test\n---\n")
	putTestFile(mapFS, "test-skill/assets/a.txt", "a")

	source := NewFileSystemSource(lstatFailFS{MapFS: mapFS, failPath: "test-skill/assets/a.txt"})
	_, err := source.ListResources(t.Context(), "test-skill", ".")
	if !errors.Is(err, fs.ErrPermission) {
		t.Fatalf("ListResources() error = %v, want an error wrapping %v", err, fs.ErrPermission)
	}
}

// TestFileSystemSource_ListResources_OmitsDanglingAndLoopingSymlinks checks
// that a symlink whose target does not exist, and one that points at itself,
// are left out of the list instead of making it fail, and that LoadResource
// refuses them with the matching errors.
func TestFileSystemSource_ListResources_OmitsDanglingAndLoopingSymlinks(t *testing.T) {
	mapFS := fstest.MapFS{}
	putTestFile(mapFS, "test-skill/SKILL.md", "---\nname: test-skill\ndescription: test\n---\n")
	putTestFile(mapFS, "test-skill/references/a.md", "a file")
	putTestLink(mapFS, "test-skill/assets/dangling.md", "missing.md")
	putTestLink(mapFS, "test-skill/assets/loop", "loop")

	source := NewFileSystemSource(mapFS)
	got, err := source.ListResources(t.Context(), "test-skill", ".")
	if err != nil {
		t.Fatalf("ListResources() error = %v, want nil", err)
	}
	want := []string{"references/a.md"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ListResources() mismatch (-want +got):\n%s", diff)
	}

	resource, err := source.LoadResource(t.Context(), "test-skill", "assets/dangling.md")
	if resource != nil {
		_ = resource.Close()
	}
	if !errors.Is(err, ErrResourceNotFound) {
		t.Errorf("LoadResource(assets/dangling.md) error = %v, want %v", err, ErrResourceNotFound)
	}

	resource, err = source.LoadResource(t.Context(), "test-skill", "assets/loop")
	if resource != nil {
		_ = resource.Close()
	}
	if !errors.Is(err, ErrInvalidResourcePath) {
		t.Errorf("LoadResource(assets/loop) error = %v, want %v", err, ErrInvalidResourcePath)
	}
}

// TestFileSystemSource_SymlinkedSkillDirectory checks a skill whose own
// directory is a symlink (test-skill -> real/test-skill). Only the symlinks
// inside the skill matter for containment, so the skill keeps working: its
// files are listed and served, a link that stays inside it is followed, and
// a link that climbs out of it is still refused.
func TestFileSystemSource_SymlinkedSkillDirectory(t *testing.T) {
	root := t.TempDir()
	skillDir := filepath.Join(root, "real", "test-skill")
	for _, dir := range []string{"references", "assets"} {
		if err := os.MkdirAll(filepath.Join(skillDir, dir), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"),
		[]byte("---\nname: test-skill\ndescription: test\n---\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(skillDir, "references", "a.md"), []byte("a-content"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Outside the skill's own directory, next to it.
	if err := os.WriteFile(filepath.Join(root, "real", "secret.txt"), []byte("top-secret"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join("..", "references", "a.md"), filepath.Join(skillDir, "assets", "inskill.md")); err != nil {
		t.Skipf("symlinks not supported on this filesystem: %v", err)
	}
	if err := os.Symlink(filepath.Join("..", "..", "secret.txt"), filepath.Join(skillDir, "assets", "escape.txt")); err != nil {
		t.Skipf("symlinks not supported on this filesystem: %v", err)
	}
	if err := os.Symlink(filepath.Join("real", "test-skill"), filepath.Join(root, "test-skill")); err != nil {
		t.Skipf("symlinks not supported on this filesystem: %v", err)
	}

	source := NewFileSystemSource(os.DirFS(root))

	frontmatters, err := source.ListFrontmatters(t.Context())
	if err != nil {
		t.Fatalf("ListFrontmatters() error = %v, want nil", err)
	}
	if diff := cmp.Diff([]*Frontmatter{{Name: "test-skill", Description: "test"}}, frontmatters); diff != "" {
		t.Errorf("ListFrontmatters() mismatch (-want +got):\n%s", diff)
	}

	for _, resourcePath := range []string{"references/a.md", "assets/inskill.md"} {
		resource, err := source.LoadResource(t.Context(), "test-skill", resourcePath)
		if err != nil {
			t.Fatalf("LoadResource(%s) error = %v, want nil", resourcePath, err)
		}
		got, err := io.ReadAll(resource)
		_ = resource.Close()
		if err != nil {
			t.Fatalf("read resource %s: %v", resourcePath, err)
		}
		if string(got) != "a-content" {
			t.Errorf("LoadResource(%s) = %q, want %q", resourcePath, got, "a-content")
		}
	}

	resource, err := source.LoadResource(t.Context(), "test-skill", "assets/escape.txt")
	if resource != nil {
		_ = resource.Close()
	}
	if !errors.Is(err, ErrInvalidResourcePath) {
		t.Errorf("LoadResource(assets/escape.txt) error = %v, want %v", err, ErrInvalidResourcePath)
	}

	listed, err := source.ListResources(t.Context(), "test-skill", ".")
	if err != nil {
		t.Fatalf("ListResources() error = %v, want nil", err)
	}
	want := []string{"assets/inskill.md", "references/a.md"}
	if diff := cmp.Diff(want, listed, cmpopts.SortSlices(func(a, b string) bool { return a < b })); diff != "" {
		t.Errorf("ListResources() mismatch (-want +got):\n%s", diff)
	}
}
