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

package store

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestTreeMissingRootDistinguishesOpenAndMkdirAll(t *testing.T) {
	if errors.Is(errRootNotExist, fs.ErrNotExist) {
		t.Fatal("errRootNotExist must not wrap fs.ErrNotExist")
	}
	root := filepath.Join(t.TempDir(), "root")
	tree, err := newTree(root)
	if err != nil {
		t.Fatalf("newTree() failed: %v", err)
	}
	if err := os.RemoveAll(root); err != nil {
		t.Fatalf("RemoveAll() failed: %v", err)
	}

	if _, err := tree.openDir(t.Context(), "a/b"); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("openDir() on removed root: err = %v, want fs.ErrNotExist", err)
	}
	_, err = tree.mkdirAll(t.Context(), "a/b")
	if !errors.Is(err, errRootNotExist) || errors.Is(err, fs.ErrNotExist) {
		t.Errorf("mkdirAll() on removed root: err = %v, want errRootNotExist (and not fs.ErrNotExist)", err)
	}
}

func TestTreePruneEmpty(t *testing.T) {
	root := t.TempDir()
	tree, err := newTree(root)
	if err != nil {
		t.Fatalf("newTree() failed: %v", err)
	}
	dir, err := tree.mkdirAll(t.Context(), "scope/a/b/versions")
	if err != nil {
		t.Fatalf("mkdirAll() failed: %v", err)
	}
	_ = dir.Close() // Test setup directory handle; nothing to flush.

	// Empty chain below scope is removed, while scope itself stays.
	tree.pruneEmpty(t.Context(), "scope", []string{"a", "b", "versions"})
	if _, err := os.Stat(filepath.Join(root, "scope")); err != nil {
		t.Errorf("scope directory was removed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "scope", "a")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("empty child scope/a still exists: %v", err)
	}

	// Missing deepest segment still continues up and prunes empty ancestors.
	dir, err = tree.mkdirAll(t.Context(), "scope/partial/sub")
	if err != nil {
		t.Fatalf("mkdirAll() failed: %v", err)
	}
	_ = dir.Close() // Test setup directory handle; nothing to flush.
	tree.pruneEmpty(t.Context(), "scope", []string{"partial", "sub", "versions"})
	if _, err := os.Stat(filepath.Join(root, "scope", "partial")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("empty scope/partial still exists after missing-leaf prune: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "scope")); err != nil {
		t.Errorf("scope directory was removed: %v", err)
	}

	// Non-empty ancestor stops pruning.
	dir, err = tree.mkdirAll(t.Context(), "scope/keep/sub/versions")
	if err != nil {
		t.Fatalf("mkdirAll() failed: %v", err)
	}
	_ = dir.Close() // Test setup directory handle; nothing to flush.
	if err := os.WriteFile(filepath.Join(root, "scope", "keep", "marker"), []byte("x"), 0o666); err != nil {
		t.Fatalf("WriteFile() failed: %v", err)
	}
	tree.pruneEmpty(t.Context(), "scope", []string{"keep", "sub", "versions"})
	if _, err := os.Stat(filepath.Join(root, "scope", "keep", "sub")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("empty scope/keep/sub still exists: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "scope", "keep")); err != nil {
		t.Errorf("non-empty scope/keep was removed: %v", err)
	}

	if runtime.GOOS == "windows" {
		return
	}
	// Symlink directory along the prune path is never unlinked.
	target := filepath.Join(root, "target")
	if err := os.Mkdir(target, 0o777); err != nil {
		t.Fatalf("Mkdir() failed: %v", err)
	}
	link := filepath.Join(root, "scope", "link")
	if err := os.Symlink(target, link); err != nil {
		t.Fatalf("Symlink() failed: %v", err)
	}
	tree.pruneEmpty(t.Context(), "scope", []string{"link"})
	if _, err := os.Lstat(link); err != nil {
		t.Errorf("symlink was removed by pruneEmpty: %v", err)
	}
}

func TestWriteFileKeepsExistingFile(t *testing.T) {
	dir, err := os.OpenRoot(t.TempDir())
	if err != nil {
		t.Fatalf("OpenRoot() failed: %v", err)
	}
	defer func() { _ = dir.Close() }() // Test cleanup directory handle.

	if err := writeFile(dir, "file", []byte("first")); err != nil {
		t.Fatalf("writeFile() failed: %v", err)
	}
	err = writeFile(dir, "file", []byte("second"))
	if !errors.Is(err, fs.ErrExist) {
		t.Errorf("writeFile() over a file: err = %v, want fs.ErrExist", err)
	}
	if _, ok := errors.AsType[*fs.PathError](err); ok {
		t.Errorf("writeFile() leaked *fs.PathError: %v", err)
	}
	got, err := dir.ReadFile("file")
	if err != nil {
		t.Fatalf("ReadFile() failed: %v", err)
	}
	if string(got) != "first" {
		t.Errorf("content after a refused write = %q, want %q", got, "first")
	}
}

func TestFormatFileURI(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   string
		want string
	}{
		{"unix", "/tmp/apps/a/0/report.txt", "file:///tmp/apps/a/0/report.txt"},
		{"unix with space", "/tmp/my dir/report.txt", "file:///tmp/my%20dir/report.txt"},
		{"windows drive", "C:/store/apps/a/0/report.txt", "file:///C:/store/apps/a/0/report.txt"},
		{"windows UNC", "//server/share/apps/a/0/report.txt", "file://server/share/apps/a/0/report.txt"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := formatFileURI(tc.in); got != tc.want {
				t.Errorf("formatFileURI(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

func TestWrapErrorUnwrapsWrappedErrors(t *testing.T) {
	pathErr := &fs.PathError{Op: "open", Path: "/secret/user/file", Err: fs.ErrPermission}
	wrapped := fmt.Errorf("outer: %w", pathErr)
	got := wrapError("read artifact", wrapped)
	if !errors.Is(got, fs.ErrPermission) {
		t.Errorf("wrapError() lost underlying error: %v", got)
	}
	if _, ok := errors.AsType[*fs.PathError](got); ok {
		t.Error("wrapError() did not strip wrapped *fs.PathError")
	}

	linkErr := &os.LinkError{Op: "rename", Old: "/secret/a", New: "/secret/b", Err: fs.ErrExist}
	gotLink := wrapError("publish artifact", fmt.Errorf("outer: %w", linkErr))
	if !errors.Is(gotLink, fs.ErrExist) {
		t.Errorf("wrapError() lost underlying link error: %v", gotLink)
	}
	if _, ok := errors.AsType[*os.LinkError](gotLink); ok {
		t.Error("wrapError() did not strip wrapped *os.LinkError")
	}
}

func TestSameDir(t *testing.T) {
	parent, err := os.OpenRoot(t.TempDir())
	if err != nil {
		t.Fatalf("OpenRoot() failed: %v", err)
	}
	defer closeRoot(parent)

	if err := parent.Mkdir("v0", 0o700); err != nil {
		t.Fatalf("Mkdir() failed: %v", err)
	}
	dir, err := openSubdir(parent, "v0")
	if err != nil {
		t.Fatalf("openSubdir() failed: %v", err)
	}
	defer closeRoot(dir)

	if !sameDir(parent, "v0", dir) {
		t.Fatal("sameDir() = false for live directory, want true")
	}
	if err := parent.Rename("v0", ".v0.deleted"); err != nil {
		t.Fatalf("Rename() failed: %v", err)
	}
	if sameDir(parent, "v0", dir) {
		t.Error("sameDir() = true after rename, want false")
	}
	// A new directory recreated at the same name is still not the opened dir.
	if err := parent.Mkdir("v0", 0o700); err != nil {
		t.Fatalf("Mkdir(recreate) failed: %v", err)
	}
	if sameDir(parent, "v0", dir) {
		t.Error("sameDir() = true for replaced directory, want false")
	}
}

func TestOpenSubdirRegularFileAndEmptyRel(t *testing.T) {
	parent, err := os.OpenRoot(t.TempDir())
	if err != nil {
		t.Fatalf("OpenRoot() failed: %v", err)
	}
	defer closeRoot(parent)

	dot, err := openSubdir(parent, "")
	if err != nil {
		t.Fatalf("openSubdir(\"\") failed: %v", err)
	}
	closeRoot(dot)

	if err := writeFile(parent, "stray", []byte("x")); err != nil {
		t.Fatalf("writeFile() failed: %v", err)
	}
	_, err = openSubdir(parent, "stray")
	if !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("openSubdir(regular file) err = %v, want fs.ErrNotExist", err)
	}
	if _, ok := errors.AsType[*fs.PathError](err); ok {
		t.Errorf("openSubdir(regular file) leaked *fs.PathError: %v", err)
	}
}

func TestNewTreeSymlinkRootAndConfinement(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("creating symlinks requires elevated privileges on Windows")
	}
	base := t.TempDir()
	realRoot := filepath.Join(base, "real")
	if err := os.Mkdir(realRoot, 0o700); err != nil {
		t.Fatalf("Mkdir() failed: %v", err)
	}
	linkRoot := filepath.Join(base, "link")
	if err := os.Symlink(realRoot, linkRoot); err != nil {
		t.Fatalf("Symlink() failed: %v", err)
	}
	tree, err := newTree(linkRoot)
	if err != nil {
		t.Fatalf("newTree(symlink) failed: %v", err)
	}
	wantRoot, err := filepath.EvalSymlinks(realRoot)
	if err != nil {
		t.Fatalf("EvalSymlinks(realRoot) failed: %v", err)
	}
	if tree.rootDir != wantRoot {
		t.Errorf("tree.rootDir = %q, want %q", tree.rootDir, wantRoot)
	}

	// An external symlink placed below root must be rejected by os.Root.
	outside := filepath.Join(base, "outside")
	if err := os.Mkdir(outside, 0o700); err != nil {
		t.Fatalf("Mkdir(outside) failed: %v", err)
	}
	if err := os.Symlink(outside, filepath.Join(realRoot, "escape")); err != nil {
		t.Fatalf("Symlink(escape) failed: %v", err)
	}
	if _, err := tree.openDir(t.Context(), "escape"); err == nil {
		t.Error("openDir(external symlink) succeeded, want error")
	}

	// A dangling symlink at rootDir fails without creating its target.
	missingTarget := filepath.Join(base, "missing-target")
	dangling := filepath.Join(base, "dangling")
	if err := os.Symlink(missingTarget, dangling); err != nil {
		t.Fatalf("Symlink(dangling) failed: %v", err)
	}
	if _, err := newTree(dangling); err == nil {
		t.Error("newTree(dangling symlink) succeeded, want error")
	}
	if _, err := os.Lstat(missingTarget); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("newTree(dangling) created symlink target: Lstat err = %v", err)
	}
}

func TestTreeMkdirAllRegularFile(t *testing.T) {
	root := t.TempDir()
	tree, err := newTree(root)
	if err != nil {
		t.Fatalf("newTree() failed: %v", err)
	}
	scopeDir, err := tree.mkdirAll(t.Context(), "scope")
	if err != nil {
		t.Fatalf("mkdirAll(scope) failed: %v", err)
	}
	if err := writeFile(scopeDir, "file", []byte("x")); err != nil {
		closeRoot(scopeDir)
		t.Fatalf("writeFile() failed: %v", err)
	}
	closeRoot(scopeDir)

	// Leaf regular file: mkdirAll fails immediately with fs.ErrExist (not
	// fs.ErrNotExist) on both Unix and Windows.
	if _, err := tree.mkdirAll(t.Context(), "scope/file"); !errors.Is(err, fs.ErrExist) || errors.Is(err, fs.ErrNotExist) {
		t.Errorf("mkdirAll(%q) err = %v, want fs.ErrExist (and not fs.ErrNotExist)", "scope/file", err)
	} else if _, ok := errors.AsType[*fs.PathError](err); ok {
		t.Errorf("mkdirAll(%q) leaked *fs.PathError: %v", "scope/file", err)
	}

	// Intermediate regular file: fails inside os.Root.MkdirAll itself. On
	// Windows ENOTDIR is ERROR_PATH_NOT_FOUND, which errors.Is matches to
	// fs.ErrNotExist.
	_, err = tree.mkdirAll(t.Context(), "scope/file/sub")
	if err == nil {
		t.Errorf("mkdirAll(%q) succeeded, want error", "scope/file/sub")
	} else {
		if runtime.GOOS != "windows" && errors.Is(err, fs.ErrNotExist) {
			t.Errorf("mkdirAll(%q) err = %v, want non-ErrNotExist error on %s", "scope/file/sub", err, runtime.GOOS)
		}
		if _, ok := errors.AsType[*fs.PathError](err); ok {
			t.Errorf("mkdirAll(%q) leaked *fs.PathError: %v", "scope/file/sub", err)
		}
	}

	if runtime.GOOS == "windows" {
		return
	}
	// Relative dangling symlink at leaf stays inside root (so os.Root.MkdirAll
	// returns fs.ErrExist); our Lstat guard fails immediately instead of falling
	// through to OpenRoot (which would return fs.ErrNotExist).
	if err := os.Symlink("missing", filepath.Join(root, "scope", "dangling")); err != nil {
		t.Fatalf("Symlink(dangling) failed: %v", err)
	}
	if _, err := tree.mkdirAll(t.Context(), "scope/dangling"); !errors.Is(err, fs.ErrExist) || errors.Is(err, fs.ErrNotExist) {
		t.Errorf("mkdirAll(%q) err = %v, want fs.ErrExist (and not fs.ErrNotExist)", "scope/dangling", err)
	}
}
