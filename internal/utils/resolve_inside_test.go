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

package utils

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestResolvePathInside_InvalidInputs(t *testing.T) {
	base := t.TempDir()

	tests := []struct {
		name   string
		base   string
		target string
	}{
		{name: "empty_base", base: "", target: "file.txt"},
		{name: "nul_in_base", base: "bad\x00dir", target: "file.txt"},
		{name: "nul_in_target", base: base, target: "bad\x00name.txt"},
		{name: "nul_in_target_with_dotdot", base: base, target: "a\x00/../../etc/passwd"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ResolvePathInside(tc.base, tc.target)
			if !errors.Is(err, fs.ErrInvalid) {
				t.Fatalf("ResolvePathInside(%q, %q) = (%q, %v), want errors.Is fs.ErrInvalid", tc.base, tc.target, got, err)
			}
			if errors.Is(err, ErrNotValidRelativePath) || errors.Is(err, ErrSymlinkInRelativePath) {
				t.Fatalf("ResolvePathInside(%q, %q) error %v must not wrap escape sentinels", tc.base, tc.target, err)
			}
		})
	}
}

func TestResolvePathInside_ConfinementAndSymlinks(t *testing.T) {
	root := t.TempDir()
	if resolved, err := filepath.EvalSymlinks(root); err == nil {
		root = resolved
	}

	realBase := filepath.Join(root, "real", "ws")
	outsideDir := filepath.Join(root, "outside", "sub")
	for _, d := range []string{realBase, filepath.Join(realBase, "nested"), outsideDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatalf("MkdirAll(%q) failed: %v", d, err)
		}
	}
	for _, f := range []string{
		filepath.Join(realBase, "inside.txt"),
		filepath.Join(realBase, "outside.txt"),
		filepath.Join(root, "outside", "outside.txt"),
		filepath.Join(outsideDir, "secret.txt"),
	} {
		if err := os.WriteFile(f, []byte("x"), 0o644); err != nil {
			t.Fatalf("WriteFile(%q) failed: %v", f, err)
		}
	}

	symlinkBase := filepath.Join(root, "real", "nested_alias_parent", "ws_link")
	if err := os.MkdirAll(filepath.Dir(symlinkBase), 0o755); err != nil {
		t.Fatalf("MkdirAll failed: %v", err)
	}
	hasSymlinks := true
	if err := os.Symlink(realBase, symlinkBase); err != nil {
		hasSymlinks = false
	}
	if hasSymlinks {
		if err := os.Symlink(filepath.Join(realBase, "nested"), filepath.Join(realBase, "in_link")); err != nil {
			t.Fatalf("Symlink in_link failed: %v", err)
		}
		if err := os.Symlink(outsideDir, filepath.Join(realBase, "out_link")); err != nil {
			t.Fatalf("Symlink out_link failed: %v", err)
		}
	}

	t.Run("accepts_relative_absolute_dot_and_missing_leaf", func(t *testing.T) {
		cases := []struct {
			name   string
			target string
			want   string
		}{
			{name: "simple_relative", target: "inside.txt", want: filepath.Join(realBase, "inside.txt")},
			{name: "empty_target_is_base", target: "", want: realBase},
			{name: "dot_target_is_base", target: ".", want: realBase},
			{name: "missing_nested_leaf", target: "a/b/new.txt", want: filepath.Join(realBase, "a", "b", "new.txt")},
			{name: "absolute_inside_base", target: filepath.Join(realBase, "nested", "doc.txt"), want: filepath.Join(realBase, "nested", "doc.txt")},
			{name: "absolute_equal_to_base", target: realBase, want: realBase},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				got, err := ResolvePathInside(realBase, tc.target)
				if err != nil {
					t.Fatalf("ResolvePathInside(%q, %q) = %v, want nil", realBase, tc.target, err)
				}
				if got != tc.want {
					t.Errorf("ResolvePathInside(%q, %q) = %q, want %q", realBase, tc.target, got, tc.want)
				}
			})
		}
	})

	t.Run("relative_base_resolved_via_abs", func(t *testing.T) {
		t.Chdir(realBase)
		got, err := ResolvePathInside(".", "inside.txt")
		if err != nil {
			t.Fatalf("ResolvePathInside(\".\", \"inside.txt\") = %v, want nil", err)
		}
		if want := filepath.Join(realBase, "inside.txt"); got != want {
			t.Errorf("ResolvePathInside(\".\", \"inside.txt\") = %q, want %q", got, want)
		}

		if _, err := ResolvePathInside(".", "../escape.txt"); !errors.Is(err, ErrSymlinkInRelativePath) {
			t.Errorf("ResolvePathInside(\".\", \"../escape.txt\") = %v, want ErrSymlinkInRelativePath", err)
		}
		if _, err := ResolvePathInside(".", filepath.Join(outsideDir, "secret.txt")); !errors.Is(err, ErrSymlinkInRelativePath) {
			t.Errorf("ResolvePathInside(\".\", outside) = %v, want ErrSymlinkInRelativePath", err)
		}
	})

	t.Run("rejects_dotdot_and_outside_absolute", func(t *testing.T) {
		for _, target := range []string{
			"..",
			"../escape.txt",
			"nested/../../escape.txt",
			filepath.Join(outsideDir, "secret.txt"),
		} {
			if got, err := ResolvePathInside(realBase, target); !errors.Is(err, ErrSymlinkInRelativePath) {
				t.Errorf("ResolvePathInside(%q, %q) = (%q, %v), want ErrSymlinkInRelativePath", realBase, target, got, err)
			}
		}
	})

	t.Run("symlinks_and_uncleaned_dotdot_across_symlink", func(t *testing.T) {
		if !hasSymlinks {
			t.Skip("symlinks not supported in this environment")
		}

		got, err := ResolvePathInside(symlinkBase, "inside.txt")
		if err != nil {
			t.Fatalf("ResolvePathInside(symlinkBase, inside.txt) = %v, want nil", err)
		}
		if want := filepath.Join(realBase, "inside.txt"); got != want {
			t.Errorf("got %q, want %q", got, want)
		}

		got, err = ResolvePathInside(symlinkBase, filepath.Join(symlinkBase, "inside.txt"))
		if err != nil || got != filepath.Join(realBase, "inside.txt") {
			t.Errorf("ResolvePathInside(symlinkBase, absViaSymlink) = (%q, %v), want (%q, nil)", got, err, filepath.Join(realBase, "inside.txt"))
		}

		got, err = ResolvePathInside(realBase, "in_link/new.txt")
		if err != nil || got != filepath.Join(realBase, "nested", "new.txt") {
			t.Errorf("ResolvePathInside(realBase, in_link/new.txt) = (%q, %v), want (%q, nil)", got, err, filepath.Join(realBase, "nested", "new.txt"))
		}

		// "../escape.txt" against symlinkBase must resolve symlinkBase first, not
		// collapse lexically into symlinkBase's parent directory.
		for _, target := range []string{
			"../escape.txt",
			"out_link/secret.txt",
			"out_link/missing/new.txt",
			// Even though realBase/outside.txt exists, out_link/../outside.txt
			// walks out_link -> root/outside/sub then .. -> root/outside/outside.txt.
			"out_link/../outside.txt",
		} {
			if got, err := ResolvePathInside(symlinkBase, target); !errors.Is(err, ErrSymlinkInRelativePath) {
				t.Errorf("ResolvePathInside(symlinkBase, %q) = (%q, %v), want ErrSymlinkInRelativePath", target, got, err)
			}
		}
	})
}

func TestResolvePathInside_DriveRelativeWindows(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("drive-relative paths apply only on Windows")
	}
	base := t.TempDir()
	if got, err := ResolvePathInside(base, "C:foo.txt"); !errors.Is(err, ErrNotValidRelativePath) {
		t.Fatalf("ResolvePathInside(%q, \"C:foo.txt\") = (%q, %v), want ErrNotValidRelativePath", base, got, err)
	}
}

func TestVolumeAllowed(t *testing.T) {
	tests := []struct {
		name    string
		vol     string
		allowed []string
		want    bool
	}{
		{name: "empty_volume_unix", vol: "", allowed: []string{"", ""}, want: true},
		{name: "matching_drive_exact", vol: "C:", allowed: []string{"C:", "C:"}, want: true},
		{name: "matching_drive_case_insensitive", vol: "c:", allowed: []string{"C:", "D:"}, want: true},
		{name: "matching_second_allowed_volume", vol: "D:", allowed: []string{"C:", "D:"}, want: true},
		{name: "foreign_drive", vol: "E:", allowed: []string{"C:", "D:"}, want: false},
		{name: "unc_rejected_for_local_base", vol: `\\203.0.113.5\share`, allowed: []string{"C:", "C:"}, want: false},
		{name: "extended_unc_rejected_for_local_base", vol: `\\?\UNC\203.0.113.5\share`, allowed: []string{"C:", "C:"}, want: false},
		{name: "matching_unc_case_insensitive", vol: `\\FILESERVER\ws`, allowed: []string{`\\fileserver\ws`}, want: true},
		{name: "foreign_unc_rejected_for_unc_base", vol: `\\203.0.113.5\share`, allowed: []string{`\\fileserver\ws`}, want: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := volumeAllowed(tc.vol, tc.allowed...); got != tc.want {
				t.Errorf("volumeAllowed(%q, %v) = %v, want %v", tc.vol, tc.allowed, got, tc.want)
			}
		})
	}
}

func TestResolvePathInside_RejectsForeignVolumeWindows(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("UNC and foreign-volume paths apply only on Windows")
	}
	base := t.TempDir()
	for _, target := range []string{
		`\\203.0.113.5\share\secret.txt`,
		"//203.0.113.5/share/secret.txt",
		`\\?\UNC\203.0.113.5\share\secret.txt`,
	} {
		if got, err := ResolvePathInside(base, target); !errors.Is(err, ErrSymlinkInRelativePath) {
			t.Errorf("ResolvePathInside(%q, %q) = (%q, %v), want ErrSymlinkInRelativePath", base, target, got, err)
		}
	}
}
