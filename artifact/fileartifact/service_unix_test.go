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

//go:build unix

package fileartifact_test

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"google.golang.org/genai"
)

// A save that fails while creating its directories removes the ones it made.
func TestFailedSaveRemovesItsDirectories(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("permissions do not bind the superuser")
	}
	root := newRoot(t)
	service := newService(t, root)
	// Make the directories of the scope, which stay.
	mustSave(t, service, "other", genai.NewPartFromText("x"))

	// Under this umask a new directory is not writable, so the first one
	// Save makes cannot take the next.
	old := syscall.Umask(0o222)
	defer syscall.Umask(old)
	_, err := service.Save(t.Context(), saveRequest("dir/file", genai.NewPartFromText("x")))
	if !errors.Is(err, fs.ErrPermission) {
		t.Fatalf("Save() into a directory it cannot write to: err = %v, want fs.ErrPermission", err)
	}
	if got := dirEntries(t, sessionDir(root)); len(got) != 1 || got[0] != "other" {
		t.Errorf("failed Save() left %v, want only [other]", got)
	}
}

// A save that cannot write its files fails, without the path in its error,
// and leaves no version or staging directory behind.
func TestFailedWriteLeavesNoVersion(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("permissions do not bind the superuser")
	}
	root := newRoot(t)
	service := newService(t, root)
	mustSave(t, service, "file", genai.NewPartFromText("x"))

	// Under this umask the staging directory is not writable, so the payload
	// cannot be created in it.
	old := syscall.Umask(0o222)
	defer syscall.Umask(old)
	_, err := service.Save(t.Context(), saveRequest("file", genai.NewPartFromText("y")))
	if !errors.Is(err, fs.ErrPermission) {
		t.Fatalf("Save() into a staging directory it cannot write to: err = %v, want fs.ErrPermission", err)
	}
	if _, ok := errors.AsType[*fs.PathError](err); ok {
		t.Error("the error carries a path for errors.As")
	}
	versions := filepath.Join(sessionDir(root), "file", "versions")
	if got := dirEntries(t, versions); len(got) != 1 || got[0] != "0" {
		t.Errorf("failed Save() left %v, want only [0]", got)
	}
}

// Directories and files use 0777/0666 masked by the process umask, matching
// adk-python's FileArtifactService.
func TestPermissionsRespectUmask(t *testing.T) {
	old := syscall.Umask(0o027)
	defer syscall.Umask(old)

	root := filepath.Join(newRoot(t), "root")
	service := newService(t, root)
	mustSave(t, service, "dir/notes.txt", genai.NewPartFromText("hello"))

	versionDir := filepath.Join(sessionDir(root), "dir", "notes.txt", "versions", "0")
	for path, want := range map[string]fs.FileMode{
		root:                                   0o750,
		filepath.Join(root, "apps"):            0o750,
		versionDir:                             0o750,
		filepath.Join(versionDir, "notes.txt"): 0o640,
		filepath.Join(versionDir, "metadata.json"): 0o640,
	} {
		info, err := os.Stat(path)
		must(t, err, "Stat()")
		if got := info.Mode().Perm(); got != want {
			t.Errorf("mode of %s = %o, want %o", strings.TrimPrefix(path, root), got, want)
		}
	}
}

// An unremovable stray .deleted directory from an earlier interrupted delete
// does not block or fail Delete of the requested versions.
func TestDeleteIgnoresUnremovableStrayDeleted(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("permissions do not bind the superuser")
	}
	root := newRoot(t)
	service := newService(t, root)
	mustSave(t, service, "file", genai.NewPartFromText("zero"))
	mustSave(t, service, "file", genai.NewPartFromText("one"))

	versions := filepath.Join(sessionDir(root), "file", "versions")
	stray := filepath.Join(versions, ".0.stuck.deleted")
	must(t, os.Mkdir(stray, 0o700), "Mkdir(stray)")
	writeFile(t, filepath.Join(stray, "locked"), []byte("x"))
	must(t, os.Chmod(stray, 0o500), "Chmod(stray)")
	t.Cleanup(func() { _ = os.Chmod(stray, 0o700) })

	// Stray sorts lexicographically before "0" and "1"; Delete must still
	// remove the requested version and succeed.
	if err := service.Delete(t.Context(), deleteRequest("file", new(int64(1)))); err != nil {
		t.Fatalf("Delete(v1) with stuck stray .deleted failed: %v", err)
	}
	v1 := loadRequest("file")
	v1.Version = new(int64(1))
	if _, err := service.Load(t.Context(), v1); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Load(v1) after Delete: err = %v, want fs.ErrNotExist", err)
	}
	loaded, err := service.Load(t.Context(), loadRequest("file"))
	if err != nil || loaded.Part.Text != "zero" {
		t.Errorf("Load(latest) after Delete(v1) did not return version 0: err = %v", err)
	}
}
