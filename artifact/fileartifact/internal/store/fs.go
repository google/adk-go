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
	"fmt"
	"io/fs"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
)

// Permissions match adk-python's FileArtifactService (masked by process umask).
const (
	dirMode  fs.FileMode = 0o777
	fileMode fs.FileMode = 0o666
)

// errRootNotExist reports a missing fsTree root in mkdirAll without wrapping
// [fs.ErrNotExist], so child-prune retry loops fail immediately.
var errRootNotExist = errors.New("root directory does not exist")

// fsTree addresses directories inside a resolved root directory via [os.Root]
// without holding an open file descriptor between calls.
type fsTree struct {
	rootDir string
}

// newTree resolves rootDir, creates it when missing, and follows symlinks
// along rootDir itself.
func newTree(rootDir string) (fsTree, error) {
	resolved, err := filepath.Abs(rootDir)
	if err != nil {
		return fsTree{}, wrapError("resolve root directory", err)
	}
	if err := os.MkdirAll(resolved, dirMode); err != nil {
		return fsTree{}, wrapError("create root directory", err)
	}
	if resolved, err = filepath.EvalSymlinks(resolved); err != nil {
		return fsTree{}, wrapError("resolve root directory", err)
	}
	return fsTree{rootDir: resolved}, nil
}

// openDir opens the existing directory at rel, a slash-separated path below
// rootDir.
func (t fsTree) openDir(ctx context.Context, rel string) (*os.Root, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	root, err := os.OpenRoot(t.rootDir)
	if err != nil {
		return nil, wrapError("open root directory", err)
	}
	if rel == "" {
		return root, nil
	}
	dir, err := root.OpenRoot(filepath.FromSlash(rel))
	closeRoot(root)
	if err != nil {
		return nil, wrapError("open directory", err)
	}
	return dir, nil
}

// mkdirAll opens rel below rootDir, creating missing components with dirMode.
// Returns errRootNotExist if rootDir itself is gone.
func (t fsTree) mkdirAll(ctx context.Context, rel string) (*os.Root, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	root, err := os.OpenRoot(t.rootDir)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf("open root directory: %w", errRootNotExist)
		}
		return nil, wrapError("open root directory", err)
	}
	if rel == "" {
		return root, nil
	}
	nativeRel := filepath.FromSlash(rel)
	// os.Root.MkdirAll returns fs.ErrExist if a concurrent Delete prunes the
	// last directory between its mkdirat and lstatat. Fall through to OpenRoot
	// (whose fs.ErrNotExist makes claimVersion retry) only when the entry is
	// gone or is a directory; an existing non-directory (regular file, FIFO,
	// symlink) is a real error and must not reach OpenRoot (which blocks on a
	// Unix FIFO and maps ENOTDIR to ERROR_PATH_NOT_FOUND / fs.ErrNotExist on
	// Windows).
	if err := root.MkdirAll(nativeRel, dirMode); err != nil {
		if !errors.Is(err, fs.ErrExist) {
			closeRoot(root)
			return nil, wrapMkdirError("create directory", err)
		}
		if info, statErr := root.Lstat(nativeRel); !errors.Is(statErr, fs.ErrNotExist) && (statErr != nil || !info.IsDir()) {
			closeRoot(root)
			return nil, wrapError("create directory", err)
		}
	}
	dir, err := root.OpenRoot(nativeRel)
	closeRoot(root)
	if err != nil {
		return nil, wrapError("open directory", err)
	}
	return dir, nil
}

// fileURI returns the RFC 8089 file URI for rel below the tree's root.
func (t fsTree) fileURI(rel string) string {
	return formatFileURI(filepath.Join(t.rootDir, filepath.FromSlash(rel)))
}

// pruneEmpty best-effort removes empty directories along segments below
// scopePath (never removing scopePath itself or non-directory entries),
// keeping open handles O(1).
func (t fsTree) pruneEmpty(ctx context.Context, scopePath string, segments []string) {
	scopeDir, err := t.openDir(ctx, scopePath)
	if err != nil {
		return
	}
	defer closeRoot(scopeDir)

	for i := len(segments); i > 0; i-- {
		p := filepath.Join(segments[:i]...)
		info, err := scopeDir.Lstat(p)
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			return
		}
		if !info.IsDir() {
			return
		}
		if err := scopeDir.Remove(p); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return
		}
	}
}

// openSubdir opens directory rel inside parent, returning fs.ErrNotExist when
// rel is absent or not a directory (such as a stray regular file). Any returned
// error has filesystem paths stripped.
func openSubdir(parent *os.Root, rel string) (*os.Root, error) {
	if rel == "" {
		dir, err := parent.OpenRoot(".")
		return dir, stripPath(err)
	}
	nativeRel := filepath.FromSlash(rel)
	dir, err := parent.OpenRoot(nativeRel)
	if err == nil {
		return dir, nil
	}
	if !errors.Is(err, fs.ErrNotExist) {
		if info, statErr := parent.Stat(nativeRel); statErr == nil && !info.IsDir() {
			return nil, fs.ErrNotExist
		}
	}
	return nil, stripPath(err)
}

// sameDir reports whether open directory dir is still linked at name in parent.
func sameDir(parent *os.Root, name string, dir *os.Root) bool {
	entry, err := parent.Lstat(name)
	if err != nil {
		return false
	}
	opened, err := dir.Stat(".")
	return err == nil && os.SameFile(entry, opened)
}

// writeFile creates a new file at name in dir (failing with fs.ErrExist if it
// already exists), writes data, and syncs it to disk.
func writeFile(dir *os.Root, name string, data []byte) error {
	file, err := dir.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, fileMode)
	if err != nil {
		return stripPath(err)
	}
	_, err = file.Write(data)
	if err == nil {
		err = file.Sync()
	}
	if closeErr := file.Close(); err == nil {
		err = closeErr
	}
	return stripPath(err)
}

// syncDir syncs open directory dir to disk on OSes/filesystems that support
// directory fsync (Linux, macOS, and BSDs). Windows does not support flushing a
// read-only directory handle (NTFS journals directory metadata), and some
// virtualized or FUSE filesystems return EINVAL or ErrUnsupported.
func syncDir(dir *os.Root) error {
	if runtime.GOOS == "windows" {
		return nil
	}
	handle, err := dir.Open(".")
	if err != nil {
		return stripPath(err)
	}
	err = handle.Sync()
	if errors.Is(err, syscall.EINVAL) || errors.Is(err, errors.ErrUnsupported) {
		err = nil // Filesystem (e.g. VM shared folder) does not support dir fsync.
	}
	if closeErr := handle.Close(); err == nil {
		err = closeErr
	}
	return stripPath(err)
}

// closeRoot releases an *os.Root directory handle. Directory handles have no
// buffered writes to flush (and any required fsync happens explicitly via
// syncDir), so close errors are non-actionable.
func closeRoot(dir *os.Root) {
	_ = dir.Close()
}

// wrapError attaches operation to err after stripping any wrapped
// [*fs.PathError] or [*os.LinkError].
func wrapError(operation string, err error) error {
	return fmt.Errorf("%s: %w", operation, stripPath(err))
}

// wrapMkdirError is [wrapError] for a failed directory creation. On macOS,
// mkdirat returns EINVAL while a concurrent Delete is removing the parent
// directory, so that error also matches fs.ErrNotExist, which claimVersion
// retries.
func wrapMkdirError(operation string, err error) error {
	err = wrapError(operation, err)
	if runtime.GOOS == "darwin" && errors.Is(err, syscall.EINVAL) {
		return fmt.Errorf("%w: %w", err, fs.ErrNotExist)
	}
	return err
}

func formatFileURI(nativePath string) string {
	uriPath := filepath.ToSlash(nativePath)
	if rest, ok := strings.CutPrefix(uriPath, "//"); ok {
		host, p, _ := strings.Cut(rest, "/")
		return (&url.URL{Scheme: "file", Host: host, Path: "/" + p}).String()
	}
	if !strings.HasPrefix(uriPath, "/") {
		uriPath = "/" + uriPath // A Windows path starts with its drive.
	}
	return (&url.URL{Scheme: "file", Path: uriPath}).String()
}

func stripPath(err error) error {
	for err != nil {
		if pe, ok := errors.AsType[*fs.PathError](err); ok {
			err = pe.Err
			continue
		}
		if le, ok := errors.AsType[*os.LinkError](err); ok {
			err = le.Err
			continue
		}
		return err
	}
	return nil
}
