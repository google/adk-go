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
	"time"
)

var (
	// ErrNotInitialized is returned by LocalEnvironment when WorkingDir,
	// Execute, ReadFile, or WriteFile is called while working_dir is unset
	// (before Initialize or after Close on an auto-created workspace).
	ErrNotInitialized = errors.New("`working_dir` is not set. Call initialize() first.") //nolint:staticcheck // ST1005: tool responses show this text to the model as written

	// ErrPathEscapes is wrapped by LocalEnvironment errors when a resolved
	// file path escapes the working directory.
	ErrPathEscapes = errors.New("Path escapes working directory") //nolint:staticcheck // ST1005: tool responses show this text to the model as written
)

// ExecutionResult holds the outcome of a completed command in an Environment.
//
// The zero value represents a successful exit (ExitCode 0, empty Stdout and
// Stderr, TimedOut false). ExecutionResult is a pure value type and safe to
// copy by value.
type ExecutionResult struct {
	// ExitCode is the command's exit status. On unix systems a command
	// ended by a signal reports minus the signal number, for example -15
	// for SIGTERM.
	ExitCode int
	// Stdout is the command's standard output, decoded as UTF-8 with
	// U+FFFD for invalid bytes.
	Stdout string
	// Stderr is the command's standard error, decoded like Stdout.
	Stderr string
	// TimedOut reports that the timeout passed to Execute expired before
	// the command finished. Stdout and Stderr then hold the output the
	// command wrote before it ended, and are empty when its output streams
	// did not close after it was killed.
	TimedOut bool
}

// Environment provides shell command execution and workspace file I/O.
//
// Implementations must be safe for concurrent use by multiple goroutines,
// including concurrent WriteFile calls. Errors returned by implementation
// methods must preserve their concrete types for callers inspecting them via
// errors.Is, errors.As, or reflection.
type Environment interface {
	// Initialize prepares the environment for first use.
	//
	// Pre: ctx is non-nil (if canceled before start, returns ctx.Err()).
	// Post: On nil error, the environment is ready for WorkingDir, Execute,
	// ReadFile, and WriteFile, and IsInitialized reports true for
	// implementations that track initialization. Implementations should make
	// repeated Initialize calls idempotent.
	Initialize(ctx context.Context) error

	// Close releases resources held by the environment (implementing io.Closer).
	//
	// Pre: May be called in any state, including before Initialize or
	// multiple times.
	// Post: Releases implementation resources; implementations should make
	// repeated Close calls idempotent.
	Close() error

	// IsInitialized reports whether this implementation considers itself
	// initialized. Pure query; safe for concurrent use.
	IsInitialized() bool

	// WorkingDir returns the environment's current working directory path.
	//
	// Pre: Environment has a configured or initialized working directory.
	// Post: Returns the working directory string verbatim (relative paths such
	// as "." are preserved without Abs normalization) and nil error; returns
	// ("", err) if the working directory is not available yet. Consumers must
	// call WorkingDir on each use rather than caching at construction.
	WorkingDir() (string, error)

	// Execute runs command through the system shell in WorkingDir.
	//
	// Pre: ctx is non-nil; command is the shell command string. A nil timeout
	// means no execution timeout. A non-nil timeout bounds execution
	// duration; zero or a negative value expires at once: the command is
	// started, result.TimedOut is true, and the command is terminated as on
	// any timeout unless it finished first, in which case the result keeps
	// its own exit status and output. new(30 * time.Second) builds the
	// pointer.
	// Post: A command that starts and runs to completion, non-zero exit, or
	// timeout returns (result, nil), with result.TimedOut true when timeout
	// elapsed. Returns (ExecutionResult{}, err) only if execution could not
	// start, the environment is not ready, or ctx is canceled/exceeds its
	// deadline (wrapping ctx.Err()).
	Execute(ctx context.Context, command string, timeout *time.Duration) (ExecutionResult, error)

	// ReadFile reads the raw bytes of path (absolute or relative to
	// WorkingDir).
	//
	// Pre: ctx is non-nil; path identifies a file within the environment.
	// Post: Returns the raw file bytes verbatim. If the file does not exist,
	// returns (nil, err) with errors.Is(err, fs.ErrNotExist) true. Other I/O
	// or confinement errors are returned with their concrete type intact (for
	// example, ErrPathEscapes on workspace escapes, or fs.ErrInvalid on
	// invalid NUL-byte paths).
	ReadFile(ctx context.Context, path string) ([]byte, error)

	// WriteFile writes content verbatim to path (absolute or relative to
	// WorkingDir), creating missing parent directories.
	//
	// Pre: ctx is non-nil; content is treated as read-only (nil or empty
	// writes a 0-byte file). Safe for concurrent calls.
	// Post: Parent directories exist and the file holds content byte-for-byte
	// without newline translation. Workspace escapes wrap ErrPathEscapes;
	// invalid NUL-byte paths return fs.ErrInvalid without wrapping
	// ErrPathEscapes.
	WriteFile(ctx context.Context, path string, content []byte) error
}
