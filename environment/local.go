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

package environment

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"sync"
	"time"

	"google.golang.org/adk/v2/internal/utils"
)

var _ Environment = (*LocalEnvironment)(nil)

// LocalConfig configures a LocalEnvironment.
//
// The zero value configures a lazy os.MkdirTemp workspace prefixed
// "adk_workspace_" created on Initialize and removed recursively on Close.
type LocalConfig struct {
	// WorkingDir is the workspace directory path (absolute or relative). If
	// empty, Initialize creates an os.MkdirTemp directory and Close deletes it.
	WorkingDir string
	// EnvVars specifies extra environment variables overlaid on os.Environ()
	// for each Execute call. Cloned by NewLocal.
	EnvVars map[string]string
}

// LocalEnvironment implements Environment using local OS subprocesses and
// path-confined filesystem access.
//
// The zero value is valid and behaves identically to NewLocal(LocalConfig{}).
// All methods are safe for concurrent use; lifecycle mutations serialize under
// an internal mutex, while Execute, ReadFile, and WriteFile run concurrently
// without holding that mutex.
type LocalEnvironment struct {
	mu          sync.Mutex
	workingDir  string
	envVars     map[string]string
	autoCreated bool
	initialized bool
}

// NewLocal constructs a LocalEnvironment from cfg without touching the
// filesystem or starting any process.
//
// Pre: Any LocalConfig (zero value valid).
// Post: Returns an initialized struct pointer with IsInitialized() == false;
// cfg.EnvVars is cloned so caller mutations after NewLocal have no effect.
func NewLocal(cfg LocalConfig) *LocalEnvironment {
	return &LocalEnvironment{
		workingDir: cfg.WorkingDir,
		envVars:    maps.Clone(cfg.EnvVars),
	}
}

// Initialize prepares the local workspace directory on disk.
//
// Pre: ctx is non-nil (if canceled before start, returns ctx.Err() without
// filesystem changes).
// Post: Creates an "adk_workspace_"-prefixed scratch directory when WorkingDir
// is empty (marked for removal on Close) or ensures the configured WorkingDir
// exists, and marks the environment initialized.
func (e *LocalEnvironment) Initialize(ctx context.Context) error {
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.workingDir == "" {
		dir, err := os.MkdirTemp("", "adk_workspace_")
		if err != nil {
			return err
		}
		e.workingDir = dir
		e.autoCreated = true
	} else {
		if err := os.MkdirAll(e.workingDir, 0o755); err != nil {
			return err
		}
	}
	e.initialized = true
	return nil
}

// Close releases workspace resources held by e.
//
// Pre: May be called in any state, including before Initialize or multiple
// times.
// Post: Removes any auto-created scratch workspace recursively and resets
// WorkingDir to unset, leaves caller-supplied WorkingDir on disk, sets
// IsInitialized() to false, and returns nil.
func (e *LocalEnvironment) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.autoCreated && e.workingDir != "" {
		_ = os.RemoveAll(e.workingDir)
		e.workingDir = ""
		e.autoCreated = false
	}
	e.initialized = false
	return nil
}

// IsInitialized reports whether e is currently initialized.
func (e *LocalEnvironment) IsInitialized() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.initialized
}

// WorkingDir returns e's current workspace path verbatim, or ErrNotInitialized
// when unset.
func (e *LocalEnvironment) WorkingDir() (string, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.workingDir == "" {
		return "", ErrNotInitialized
	}
	return e.workingDir, nil
}

// Execute runs command through the system shell inside WorkingDir.
//
// Pre: ctx is non-nil; a nil timeout means no execution timeout, and a
// non-nil timeout bounds execution duration. Zero or a negative value expires
// at once: the command is started, the result has TimedOut true, and the
// command is terminated as on any timeout (on Unix, SIGTERM to its process
// group) unless it finished first, in which case it keeps its own exit status
// and output.
// Post: Returns (ExecutionResult, nil) when the command finishes, exits
// non-zero, or times out; returns (ExecutionResult{}, err) if WorkingDir is
// unset (ErrNotInitialized), the shell cannot start, or ctx is canceled.
func (e *LocalEnvironment) Execute(ctx context.Context, command string, timeout *time.Duration) (ExecutionResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	e.mu.Lock()
	workingDir := e.workingDir
	envVars := e.envVars
	e.mu.Unlock()
	if workingDir == "" {
		return ExecutionResult{}, ErrNotInitialized
	}
	if err := ctx.Err(); err != nil {
		return ExecutionResult{}, fmt.Errorf("local environment: %w", err)
	}
	return runShell(ctx, workingDir, envVars, command, timeout)
}

// ReadFile reads raw bytes from path confined to WorkingDir.
//
// Pre: ctx is non-nil; path is absolute or relative to WorkingDir.
// Post: Returns raw file bytes, an error wrapping fs.ErrNotExist when missing,
// an error wrapping ErrPathEscapes when path escapes WorkingDir, or
// fs.ErrInvalid on NUL-byte paths without wrapping ErrPathEscapes.
func (e *LocalEnvironment) ReadFile(ctx context.Context, path string) ([]byte, error) {
	if ctx != nil && ctx.Err() != nil {
		return nil, ctx.Err()
	}
	e.mu.Lock()
	workingDir := e.workingDir
	e.mu.Unlock()
	if workingDir == "" {
		return nil, ErrNotInitialized
	}
	resolved, err := utils.ResolvePathInside(workingDir, path)
	if err != nil {
		if errors.Is(err, utils.ErrSymlinkInRelativePath) || errors.Is(err, utils.ErrNotValidRelativePath) {
			return nil, fmt.Errorf("%w: %s", ErrPathEscapes, path)
		}
		return nil, err
	}
	return os.ReadFile(resolved)
}

// WriteFile writes content verbatim to path confined to WorkingDir, creating
// missing parent directories.
//
// Pre: ctx is non-nil; content is read-only (nil or empty writes 0 bytes).
// Safe for concurrent calls.
// Post: Writes content without newline translation, wraps ErrPathEscapes on
// workspace escapes, and returns fs.ErrInvalid on NUL-byte paths without
// wrapping ErrPathEscapes.
func (e *LocalEnvironment) WriteFile(ctx context.Context, path string, content []byte) error {
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	e.mu.Lock()
	workingDir := e.workingDir
	e.mu.Unlock()
	if workingDir == "" {
		return ErrNotInitialized
	}
	resolved, err := utils.ResolvePathInside(workingDir, path)
	if err != nil {
		if errors.Is(err, utils.ErrSymlinkInRelativePath) || errors.Is(err, utils.ErrNotValidRelativePath) {
			return fmt.Errorf("%w: %s", ErrPathEscapes, path)
		}
		return err
	}
	if err := os.MkdirAll(filepath.Dir(resolved), 0o755); err != nil {
		return err
	}
	return os.WriteFile(resolved, content, 0o644)
}
