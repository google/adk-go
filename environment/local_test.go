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

package environment_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"google.golang.org/adk/v2/environment"
)

func setTempDir(t *testing.T, dir string) {
	t.Helper()
	t.Setenv("TMPDIR", dir)
	t.Setenv("TMP", dir)
	t.Setenv("TEMP", dir)
}

func TestLocalEnvironment_UninitializedGuard(t *testing.T) {
	tmpRoot := t.TempDir()
	setTempDir(t, tmpRoot)

	const wantMsg = "`working_dir` is not set. Call initialize() first."

	var res environment.ExecutionResult
	if res.ExitCode != 0 || res.Stdout != "" || res.Stderr != "" || res.TimedOut {
		t.Fatalf("zero ExecutionResult = %+v, want {0 \"\" \"\" false}", res)
	}

	for _, tc := range []struct {
		name string
		env  *environment.LocalEnvironment
	}{
		{name: "NewLocal_zero_config", env: environment.NewLocal(environment.LocalConfig{})},
		{name: "zero_value_struct", env: &environment.LocalEnvironment{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()

			if tc.env.IsInitialized() {
				t.Fatalf("IsInitialized() = true before Initialize, want false")
			}

			entries, err := os.ReadDir(tmpRoot)
			if err != nil {
				t.Fatalf("ReadDir(tmpRoot) failed: %v", err)
			}
			if len(entries) != 0 {
				t.Fatalf("NewLocal created %d entries in TMPDIR before Initialize, want 0", len(entries))
			}

			if dir, err := tc.env.WorkingDir(); !errors.Is(err, environment.ErrNotInitialized) || err.Error() != wantMsg || dir != "" {
				t.Errorf("WorkingDir() = (%q, %v), want (\"\", %q wrapping ErrNotInitialized)", dir, err, wantMsg)
			}

			if gotRes, err := tc.env.Execute(ctx, "echo hi", nil); !errors.Is(err, environment.ErrNotInitialized) || err.Error() != wantMsg || gotRes != (environment.ExecutionResult{}) {
				t.Errorf("Execute() = (%+v, %v), want (zero, %q wrapping ErrNotInitialized)", gotRes, err, wantMsg)
			}

			if gotBytes, err := tc.env.ReadFile(ctx, "a.txt"); !errors.Is(err, environment.ErrNotInitialized) || err.Error() != wantMsg || gotBytes != nil {
				t.Errorf("ReadFile() = (%v, %v), want (nil, %q wrapping ErrNotInitialized)", gotBytes, err, wantMsg)
			}

			if err := tc.env.WriteFile(ctx, "a.txt", []byte("x")); !errors.Is(err, environment.ErrNotInitialized) || err.Error() != wantMsg {
				t.Errorf("WriteFile() = %v, want %q wrapping ErrNotInitialized", err, wantMsg)
			}

			canceledCtx, cancel := context.WithCancel(ctx)
			cancel()
			if err := tc.env.Initialize(canceledCtx); !errors.Is(err, context.Canceled) {
				t.Errorf("Initialize(canceledCtx) = %v, want context.Canceled", err)
			}
			if tc.env.IsInitialized() {
				t.Errorf("IsInitialized() = true after canceled Initialize, want false")
			}
		})
	}
}

func TestLocalEnvironment_AutoCreatedLifecycle(t *testing.T) {
	tmpRoot := t.TempDir()
	setTempDir(t, tmpRoot)

	ctx := context.Background()
	env := environment.NewLocal(environment.LocalConfig{})
	t.Cleanup(func() { _ = env.Close() })

	if err := env.Initialize(ctx); err != nil {
		t.Fatalf("1st Initialize() = %v, want nil", err)
	}
	if !env.IsInitialized() {
		t.Fatalf("IsInitialized() = false after 1st Initialize, want true")
	}
	dir1, err := env.WorkingDir()
	if err != nil {
		t.Fatalf("WorkingDir() after 1st Initialize = %v, want nil", err)
	}
	if !strings.HasPrefix(filepath.Base(dir1), "adk_workspace_") {
		t.Errorf("filepath.Base(dir1) = %q, want prefix \"adk_workspace_\"", filepath.Base(dir1))
	}
	if _, err := os.Stat(dir1); err != nil {
		t.Fatalf("Stat(dir1) = %v, want nil", err)
	}

	if err := env.Initialize(ctx); err != nil {
		t.Fatalf("2nd Initialize() = %v, want nil", err)
	}
	dir1Again, err := env.WorkingDir()
	if err != nil || dir1Again != dir1 {
		t.Fatalf("WorkingDir() after 2nd Initialize = (%q, %v), want (%q, nil)", dir1Again, err, dir1)
	}

	if err := env.WriteFile(ctx, "nested/f.txt", []byte("payload")); err != nil {
		t.Fatalf("WriteFile(nested/f.txt) = %v, want nil", err)
	}

	if err := env.Close(); err != nil {
		t.Fatalf("1st Close() = %v, want nil", err)
	}
	if err := env.Close(); err != nil {
		t.Fatalf("2nd Close() = %v, want nil", err)
	}
	if env.IsInitialized() {
		t.Errorf("IsInitialized() = true after Close, want false")
	}
	if _, err := os.Stat(dir1); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Stat(dir1) after Close = %v, want fs.ErrNotExist", err)
	}
	if _, err := env.WorkingDir(); !errors.Is(err, environment.ErrNotInitialized) {
		t.Errorf("WorkingDir() after Close = %v, want ErrNotInitialized", err)
	}

	if err := env.Initialize(ctx); err != nil {
		t.Fatalf("3rd Initialize() = %v, want nil", err)
	}
	if !env.IsInitialized() {
		t.Errorf("IsInitialized() = false after 3rd Initialize, want true")
	}
	dir2, err := env.WorkingDir()
	if err != nil {
		t.Fatalf("WorkingDir() after 3rd Initialize = %v, want nil", err)
	}
	if dir2 == dir1 {
		t.Errorf("dir2 = %q equals closed dir1, want distinct directory", dir2)
	}
}

func TestLocalEnvironment_ExplicitWorkingDirAndRelativePath(t *testing.T) {
	ctx := context.Background()
	explicitDir := filepath.Join(t.TempDir(), "nested", "workspace")

	env := environment.NewLocal(environment.LocalConfig{WorkingDir: explicitDir})
	if _, err := os.Stat(explicitDir); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("Stat(explicitDir) before Initialize = %v, want fs.ErrNotExist", err)
	}
	if env.IsInitialized() {
		t.Fatalf("IsInitialized() = true before Initialize, want false")
	}
	if gotDir, err := env.WorkingDir(); err != nil || gotDir != explicitDir {
		t.Fatalf("WorkingDir() before Initialize = (%q, %v), want (%q, nil)", gotDir, err, explicitDir)
	}

	relEnv := environment.NewLocal(environment.LocalConfig{WorkingDir: "."})
	if gotRel, err := relEnv.WorkingDir(); err != nil || gotRel != "." {
		t.Fatalf("WorkingDir() for \".\" = (%q, %v), want (\".\", nil)", gotRel, err)
	}

	if err := env.Initialize(ctx); err != nil {
		t.Fatalf("Initialize() = %v, want nil", err)
	}
	if !env.IsInitialized() {
		t.Fatalf("IsInitialized() = false after Initialize, want true")
	}
	if err := env.WriteFile(ctx, "keep.txt", []byte("saved")); err != nil {
		t.Fatalf("WriteFile(keep.txt) = %v, want nil", err)
	}
	if err := env.Close(); err != nil {
		t.Fatalf("Close() = %v, want nil", err)
	}
	if env.IsInitialized() {
		t.Errorf("IsInitialized() = true after Close, want false")
	}
	if gotDir, err := env.WorkingDir(); err != nil || gotDir != explicitDir {
		t.Errorf("WorkingDir() after Close = (%q, %v), want (%q, nil)", gotDir, err, explicitDir)
	}
	data, err := os.ReadFile(filepath.Join(explicitDir, "keep.txt"))
	if err != nil || string(data) != "saved" {
		t.Errorf("ReadFile(keep.txt) after Close = (%q, %v), want (\"saved\", nil)", data, err)
	}

	regularFilePath := filepath.Join(t.TempDir(), "regular.txt")
	if err := os.WriteFile(regularFilePath, []byte("file"), 0o644); err != nil {
		t.Fatalf("WriteFile(regularFilePath) = %v, want nil", err)
	}
	badEnv := environment.NewLocal(environment.LocalConfig{WorkingDir: filepath.Join(regularFilePath, "sub")})
	if err := badEnv.Initialize(ctx); err == nil {
		t.Fatalf("badEnv.Initialize() = nil, want non-nil error")
	}
	if badEnv.IsInitialized() {
		t.Errorf("badEnv.IsInitialized() = true after failed Initialize, want false")
	}
}

func TestLocalEnvironment_ConcurrentLifecycleAndWriteFile(t *testing.T) {
	tmpRoot := t.TempDir()
	setTempDir(t, tmpRoot)

	ctx := context.Background()
	env := environment.NewLocal(environment.LocalConfig{})
	t.Cleanup(func() { _ = env.Close() })

	const workers = 8
	startInit := make(chan struct{})
	var initWG sync.WaitGroup
	initErrs := make([]error, workers)
	for i := range workers {
		initWG.Go(func() {
			<-startInit
			initErrs[i] = env.Initialize(ctx)
		})
	}
	close(startInit)
	initWG.Wait()
	for i, err := range initErrs {
		if err != nil {
			t.Fatalf("concurrent Initialize[%d] = %v, want nil", i, err)
		}
	}

	entries, err := os.ReadDir(tmpRoot)
	if err != nil {
		t.Fatalf("ReadDir(tmpRoot) failed: %v", err)
	}
	if len(entries) != 1 || !strings.HasPrefix(entries[0].Name(), "adk_workspace_") {
		t.Fatalf("ReadDir(tmpRoot) count = %d, want 1 adk_workspace_ entry", len(entries))
	}

	startWrite := make(chan struct{})
	var writeWG sync.WaitGroup
	writeErrs := make([]error, workers)
	for i := range workers {
		writeWG.Go(func() {
			<-startWrite
			_ = env.IsInitialized()
			_, _ = env.WorkingDir()
			rel := fmt.Sprintf("skills/s1/sub/f%d.txt", i)
			writeErrs[i] = env.WriteFile(ctx, rel, []byte(fmt.Sprintf("v%d", i)))
		})
	}
	close(startWrite)
	writeWG.Wait()
	for i, err := range writeErrs {
		if err != nil {
			t.Fatalf("concurrent WriteFile[%d] = %v, want nil", i, err)
		}
	}

	for i := range workers {
		rel := fmt.Sprintf("skills/s1/sub/f%d.txt", i)
		got, err := env.ReadFile(ctx, rel)
		want := []byte(fmt.Sprintf("v%d", i))
		if err != nil || !bytes.Equal(got, want) {
			t.Errorf("ReadFile(%s) = (%q, %v), want (%q, nil)", rel, got, err, want)
		}
	}

	startClose := make(chan struct{})
	var closeWG sync.WaitGroup
	closeErrs := make([]error, workers)
	for i := range workers {
		closeWG.Go(func() {
			<-startClose
			closeErrs[i] = env.Close()
		})
	}
	close(startClose)
	closeWG.Wait()
	for i, err := range closeErrs {
		if err != nil {
			t.Fatalf("concurrent Close[%d] = %v, want nil", i, err)
		}
	}

	entriesAfterClose, err := os.ReadDir(tmpRoot)
	if err != nil {
		t.Fatalf("ReadDir(tmpRoot) after Close failed: %v", err)
	}
	if len(entriesAfterClose) != 0 {
		t.Errorf("ReadDir(tmpRoot) after Close has %d entries, want 0", len(entriesAfterClose))
	}
}

func TestLocalEnvironment_ReadWriteFileAndPathConfinement(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	if resolved, err := filepath.EvalSymlinks(root); err == nil {
		root = resolved
	}

	workingDir := filepath.Join(root, "real", "ws")
	outsideDir := filepath.Join(root, "outside", "sub")
	for _, d := range []string{filepath.Join(root, "real"), outsideDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatalf("MkdirAll(%q) failed: %v", d, err)
		}
	}
	outsideRootFile := filepath.Join(root, "real", "outside.txt")
	outsideSubFile := filepath.Join(outsideDir, "secret.txt")
	outsideSubParentFile := filepath.Join(root, "outside", "outside.txt")
	for _, f := range []string{outsideRootFile, outsideSubFile, outsideSubParentFile} {
		if err := os.WriteFile(f, []byte("secret"), 0o644); err != nil {
			t.Fatalf("WriteFile(%q) failed: %v", f, err)
		}
	}

	env := environment.NewLocal(environment.LocalConfig{WorkingDir: workingDir})
	if err := env.Initialize(ctx); err != nil {
		t.Fatalf("Initialize() = %v, want nil", err)
	}
	if err := env.WriteFile(ctx, "outside.txt", []byte("inside-copy")); err != nil {
		t.Fatalf("WriteFile(outside.txt) = %v, want nil", err)
	}

	rawPayload := []byte("x\r\ny\x00\xff")
	if err := env.WriteFile(ctx, "a/b/raw.bin", rawPayload); err != nil {
		t.Fatalf("WriteFile(a/b/raw.bin) = %v, want nil", err)
	}
	got, err := env.ReadFile(ctx, "a/b/raw.bin")
	if err != nil || !bytes.Equal(got, rawPayload) {
		t.Errorf("ReadFile(a/b/raw.bin) = (%x, %v), want (%x, nil)", got, err, rawPayload)
	}
	absInWS := filepath.Join(workingDir, "a", "b", "raw.bin")
	gotAbs, err := env.ReadFile(ctx, absInWS)
	if err != nil || !bytes.Equal(gotAbs, rawPayload) {
		t.Errorf("ReadFile(absInWS) = (%x, %v), want (%x, nil)", gotAbs, err, rawPayload)
	}

	if err := env.WriteFile(ctx, "zero.bin", nil); err != nil {
		t.Fatalf("WriteFile(zero.bin, nil) = %v, want nil", err)
	}
	gotZero, err := env.ReadFile(ctx, "zero.bin")
	if err != nil || len(gotZero) != 0 {
		t.Errorf("ReadFile(zero.bin) = (%x, %v), want empty slice and nil", gotZero, err)
	}

	if _, err := env.ReadFile(ctx, "missing.txt"); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("ReadFile(missing.txt) = %v, want errors.Is fs.ErrNotExist", err)
	}

	symlinkWS := filepath.Join(root, "real", "alias_parent", "ws_link")
	if err := os.MkdirAll(filepath.Dir(symlinkWS), 0o755); err != nil {
		t.Fatalf("MkdirAll failed: %v", err)
	}
	hasSymlinks := true
	if err := os.Symlink(workingDir, symlinkWS); err != nil {
		hasSymlinks = false
	}
	if hasSymlinks {
		if err := os.Symlink(filepath.Join(workingDir, "a", "b"), filepath.Join(workingDir, "in_link")); err != nil {
			t.Fatalf("Symlink(in_link) failed: %v", err)
		}
		if err := os.Symlink(outsideDir, filepath.Join(workingDir, "out_link")); err != nil {
			t.Fatalf("Symlink(out_link) failed: %v", err)
		}

		gotLink, err := env.ReadFile(ctx, "in_link/raw.bin")
		if err != nil || !bytes.Equal(gotLink, rawPayload) {
			t.Errorf("ReadFile(in_link/raw.bin) = (%x, %v), want (%x, nil)", gotLink, err, rawPayload)
		}
	}

	escapePaths := []string{
		"../outside.txt",
		outsideSubFile,
	}
	if hasSymlinks {
		escapePaths = append(escapePaths,
			"out_link/secret.txt",
			"out_link/newdir/file.txt",
			"out_link/../outside.txt",
		)
	}

	checkEscapes := func(t *testing.T, targetEnv *environment.LocalEnvironment) {
		t.Helper()
		for _, p := range escapePaths {
			wantErrText := "Path escapes working directory: " + p
			if _, err := targetEnv.ReadFile(ctx, p); !errors.Is(err, environment.ErrPathEscapes) || err.Error() != wantErrText {
				t.Errorf("ReadFile(%q) = %v, want %q wrapping ErrPathEscapes", p, err, wantErrText)
			}
			if err := targetEnv.WriteFile(ctx, p, []byte("tamper")); !errors.Is(err, environment.ErrPathEscapes) || err.Error() != wantErrText {
				t.Errorf("WriteFile(%q) = %v, want %q wrapping ErrPathEscapes", p, err, wantErrText)
			}
		}
	}

	t.Run("escapes_on_canonical_working_dir", func(t *testing.T) {
		checkEscapes(t, env)
	})

	t.Run("escapes_on_symlinked_working_dir", func(t *testing.T) {
		if !hasSymlinks {
			t.Skip("symlinks not supported in this environment")
		}
		symEnv := environment.NewLocal(environment.LocalConfig{WorkingDir: symlinkWS})
		checkEscapes(t, symEnv)
	})

	t.Run("escapes_on_relative_working_dir", func(t *testing.T) {
		t.Chdir(workingDir)
		relEnv := environment.NewLocal(environment.LocalConfig{WorkingDir: "."})
		checkEscapes(t, relEnv)
	})

	for _, f := range []string{outsideRootFile, outsideSubFile, outsideSubParentFile} {
		data, err := os.ReadFile(f)
		if err != nil || string(data) != "secret" {
			t.Errorf("outside file %q modified: (%q, %v), want \"secret\"", f, data, err)
		}
	}
	if _, err := os.Stat(filepath.Join(outsideDir, "newdir")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("outside newdir created despite escape rejection: %v", err)
	}

	// NUL-byte paths and NUL-byte WorkingDir return fs.ErrInvalid without wrapping ErrPathEscapes.
	if _, err := env.ReadFile(ctx, "bad\x00name"); !errors.Is(err, fs.ErrInvalid) || errors.Is(err, environment.ErrPathEscapes) {
		t.Errorf("ReadFile(NUL) = %v, want fs.ErrInvalid and not ErrPathEscapes", err)
	}
	if err := env.WriteFile(ctx, "bad\x00name", []byte("x")); !errors.Is(err, fs.ErrInvalid) || errors.Is(err, environment.ErrPathEscapes) {
		t.Errorf("WriteFile(NUL) = %v, want fs.ErrInvalid and not ErrPathEscapes", err)
	}
	nulBaseEnv := environment.NewLocal(environment.LocalConfig{WorkingDir: "bad\x00dir"})
	if _, err := nulBaseEnv.ReadFile(ctx, "notes.txt"); !errors.Is(err, fs.ErrInvalid) || errors.Is(err, environment.ErrPathEscapes) {
		t.Errorf("nulBaseEnv.ReadFile = %v, want fs.ErrInvalid and not ErrPathEscapes", err)
	}
	if err := nulBaseEnv.WriteFile(ctx, "notes.txt", []byte("x")); !errors.Is(err, fs.ErrInvalid) || errors.Is(err, environment.ErrPathEscapes) {
		t.Errorf("nulBaseEnv.WriteFile = %v, want fs.ErrInvalid and not ErrPathEscapes", err)
	}

	canceledCtx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := env.ReadFile(canceledCtx, "outside.txt"); !errors.Is(err, context.Canceled) {
		t.Errorf("ReadFile(canceledCtx) = %v, want context.Canceled", err)
	}
	if err := env.WriteFile(canceledCtx, "outside.txt", []byte("x")); !errors.Is(err, context.Canceled) {
		t.Errorf("WriteFile(canceledCtx) = %v, want context.Canceled", err)
	}
}
