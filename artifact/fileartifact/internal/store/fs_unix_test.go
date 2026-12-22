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

//go:build linux || darwin || freebsd || netbsd || openbsd || dragonfly

package store

import (
	"errors"
	"io/fs"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

// TestTreeMkdirAllFIFO ensures mkdirAll fails immediately with fs.ErrExist when
// a FIFO sits at the target path instead of calling os.Root.OpenRoot, which
// opens without O_DIRECTORY or O_NONBLOCK on Unix and would block forever.
func TestTreeMkdirAllFIFO(t *testing.T) {
	root := t.TempDir()
	tree, err := newTree(root)
	if err != nil {
		t.Fatalf("newTree() failed: %v", err)
	}
	scopeDir, err := tree.mkdirAll(t.Context(), "scope")
	if err != nil {
		t.Fatalf("mkdirAll(scope) failed: %v", err)
	}
	closeRoot(scopeDir)

	fifoPath := filepath.Join(root, "scope", "fifo")
	if err := syscall.Mkfifo(fifoPath, 0o600); err != nil {
		t.Fatalf("Mkfifo() failed: %v", err)
	}

	done := make(chan error, 1)
	go func() {
		dir, err := tree.mkdirAll(t.Context(), "scope/fifo")
		if dir != nil {
			closeRoot(dir)
		}
		done <- err
	}()

	select {
	case err := <-done:
		if !errors.Is(err, fs.ErrExist) {
			t.Errorf("mkdirAll(fifo) err = %v, want fs.ErrExist", err)
		}
		if _, ok := errors.AsType[*fs.PathError](err); ok {
			t.Errorf("mkdirAll(fifo) leaked *fs.PathError: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("mkdirAll(fifo) blocked instead of failing with fs.ErrExist")
	}
}
