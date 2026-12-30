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
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	"google.golang.org/adk/v2/artifact/fileartifact/internal/layout"
)

// removeWhileOpen marks dir for deletion while another handle keeps it open.
// Until that handle closes, after d, opening dir reports access denied
// rather than fs.ErrNotExist.
func removeWhileOpen(t *testing.T, dir string, d time.Duration) {
	t.Helper()
	const (
		accessDelete      = 0x00010000
		flagDeleteOnClose = 0x04000000
	)
	name, err := syscall.UTF16PtrFromString(dir)
	if err != nil {
		t.Fatalf("UTF16PtrFromString() failed: %v", err)
	}
	open := func(access, flags uint32) syscall.Handle {
		h, err := syscall.CreateFile(name, access,
			syscall.FILE_SHARE_READ|syscall.FILE_SHARE_WRITE|syscall.FILE_SHARE_DELETE, nil,
			syscall.OPEN_EXISTING, syscall.FILE_FLAG_BACKUP_SEMANTICS|flags, 0)
		if err != nil {
			t.Fatalf("CreateFile() failed: %v", err)
		}
		return h
	}
	reader := open(syscall.GENERIC_READ, 0)
	if err := syscall.CloseHandle(open(accessDelete, flagDeleteOnClose)); err != nil {
		t.Fatalf("CloseHandle() failed: %v", err)
	}
	if _, err := os.Open(dir); !errors.Is(err, fs.ErrPermission) {
		t.Fatalf("Open() of a directory being deleted err = %v, want fs.ErrPermission", err)
	}
	timer := time.AfterFunc(d, func() { _ = syscall.CloseHandle(reader) })
	t.Cleanup(func() {
		if timer.Stop() {
			_ = syscall.CloseHandle(reader)
		}
	})
}

func TestStoreDuringDirectoryRemoval(t *testing.T) {
	loc, err := layout.ResolveLocation("app", "alice", "s1", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	for _, tc := range []struct {
		name string
		call func(st *Store) error
		want error
	}{
		{"Save", func(st *Store) error {
			_, err := st.Save(t.Context(), loc, []byte("x"), Metadata{})
			return err
		}, nil},
		{"Load", func(st *Store) error {
			_, _, err := st.Load(t.Context(), loc, nil)
			return err
		}, fs.ErrNotExist},
		{"VersionInfo", func(st *Store) error {
			_, err := st.VersionInfo(t.Context(), loc, nil)
			return err
		}, fs.ErrNotExist},
		{"Versions", func(st *Store) error {
			_, err := st.Versions(t.Context(), loc)
			return err
		}, fs.ErrNotExist},
		{"Delete", func(st *Store) error {
			return st.Delete(t.Context(), loc, nil)
		}, nil},
		{"ListScope", func(st *Store) error {
			_, err := st.ListScope(t.Context(), layout.Scope{Path: loc.ScopePath})
			return err
		}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			st, err := New(t.TempDir())
			if err != nil {
				t.Fatalf("New() failed: %v", err)
			}
			dir := filepath.Join(st.fs.rootDir, filepath.FromSlash(loc.VersionsPath()))
			if err := os.MkdirAll(dir, dirMode); err != nil {
				t.Fatalf("MkdirAll() failed: %v", err)
			}
			removeWhileOpen(t, dir, 200*time.Millisecond)
			if err := tc.call(st); !errors.Is(err, tc.want) {
				t.Errorf("%s() err = %v, want %v", tc.name, err, tc.want)
			}
		})
	}
}

// TestSaveStopsWaitingWhenContextEnds checks that the cleanup after a canceled
// Save, which ignores the cancellation, does not start a wait of its own.
func TestSaveStopsWaitingWhenContextEnds(t *testing.T) {
	st, err := New(t.TempDir())
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	loc, err := layout.ResolveLocation("app", "alice", "s1", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	scope := filepath.Join(st.fs.rootDir, filepath.FromSlash(loc.ScopePath))
	if err := os.MkdirAll(scope, dirMode); err != nil {
		t.Fatalf("MkdirAll() failed: %v", err)
	}
	removeWhileOpen(t, scope, time.Minute)
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()

	start := time.Now()
	if _, err := st.Save(ctx, loc, []byte("x"), Metadata{}); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("Save() err = %v, want context.DeadlineExceeded", err)
	}
	if got := time.Since(start); got >= maxDeniedWait {
		t.Errorf("Save() took %v, want it to return soon after its 50ms deadline", got)
	}
}

func TestLoadDuringVersionRemoval(t *testing.T) {
	st, err := New(t.TempDir())
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	loc, err := layout.ResolveLocation("app", "alice", "s1", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	dir := filepath.Join(st.fs.rootDir, filepath.FromSlash(loc.VersionsPath()), "0")
	if err := os.MkdirAll(dir, dirMode); err != nil {
		t.Fatalf("MkdirAll() failed: %v", err)
	}
	removeWhileOpen(t, dir, 200*time.Millisecond)
	if _, _, err := st.Load(t.Context(), loc, new(int64)); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Load(0) err = %v, want fs.ErrNotExist", err)
	}
}

// TestRemoveVersionsAfterOverlappingDelete removes the versions directory after
// removeVersions has listed it. Every later call on its handle is denied, which
// must count as already deleted rather than be retried until the limit.
func TestRemoveVersionsAfterOverlappingDelete(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "versions")
	if err := os.MkdirAll(filepath.Join(path, "0"), dirMode); err != nil {
		t.Fatalf("MkdirAll() failed: %v", err)
	}
	dir, err := fsTree{rootDir: root}.openDir(t.Context(), "versions")
	if err != nil {
		t.Fatalf("openDir() failed: %v", err)
	}
	defer closeRoot(dir)
	calls := 0
	ctx := hookContext{Context: t.Context(), calls: &calls, onErr: func(call int) {
		if call == 1 { // After the listing, before the first rename.
			if err := errors.Join(os.Remove(filepath.Join(path, "0")), os.Remove(path)); err != nil {
				t.Errorf("Remove() failed: %v", err)
			}
		}
	}}
	start := time.Now()
	if err := removeVersions(ctx, dir, nil); err != nil {
		t.Errorf("removeVersions() failed: %v", err)
	}
	if got := time.Since(start); got >= maxDeniedWait {
		t.Errorf("removeVersions() took %v, want no retries", got)
	}
}

func TestRetryDeniedGivesUp(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		start := time.Now()
		err := retryDenied(t.Context(), func() error { return fs.ErrPermission })
		if !errors.Is(err, fs.ErrPermission) {
			t.Errorf("retryDenied() err = %v, want fs.ErrPermission", err)
		}
		if got := time.Since(start); got < 2*time.Second || got > 3*time.Second {
			t.Errorf("retryDenied() gave up after %v, want about 2s", got)
		}
	})
}
