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

package codeexecution

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"google.golang.org/adk/v2/agent"
)

const defaultPythonExecutable = "python3"

// UnsafeLocalConfig configures an [UnsafeLocalCodeExecutor].
type UnsafeLocalConfig struct {
	// Stateful is unsupported by UnsafeLocalCodeExecutor. Setting it to true
	// causes [NewUnsafeLocalCodeExecutor] to return an error.
	Stateful bool

	// OptimizeDataFile is unsupported by UnsafeLocalCodeExecutor. Setting it to
	// true causes [NewUnsafeLocalCodeExecutor] to return an error.
	OptimizeDataFile bool

	// ErrorRetryAttempts overrides [DefaultErrorRetryAttempts] when non-nil.
	// Negative values are clamped to 0.
	ErrorRetryAttempts *int

	// Timeout limits how long a single code execution may run before its
	// process group is terminated. Zero or negative defaults to [DefaultTimeout].
	Timeout time.Duration

	// PythonExecutable overrides the Python interpreter binary name or path.
	// Empty defaults to "python3".
	PythonExecutable string

	// CodeBlockDelimiters overrides [DefaultCodeBlockDelimiters] when non-empty.
	CodeBlockDelimiters []Delimiter

	// ExecutionResultDelimiters overrides [DefaultExecutionResultDelimiters]
	// when either Start or End is non-empty.
	ExecutionResultDelimiters Delimiter
}

// UnsafeLocalCodeExecutor runs Python code blocks locally in a subprocess
// without sandboxing.
//
// Use this executor only for local development or trusted environments where
// executing arbitrary model-generated Python code on the host is acceptable.
type UnsafeLocalCodeExecutor struct {
	cfg        Config
	timeout    time.Duration
	pythonExec string
}

var _ CodeExecutor = (*UnsafeLocalCodeExecutor)(nil)

// NewUnsafeLocalCodeExecutor creates an [UnsafeLocalCodeExecutor] from cfg.
// It returns an error if cfg.Stateful or cfg.OptimizeDataFile is true.
func NewUnsafeLocalCodeExecutor(cfg UnsafeLocalConfig) (*UnsafeLocalCodeExecutor, error) {
	if cfg.Stateful {
		return nil, errors.New("codeexecution: cannot set Stateful on UnsafeLocalCodeExecutor")
	}
	if cfg.OptimizeDataFile {
		return nil, errors.New("codeexecution: cannot set OptimizeDataFile on UnsafeLocalCodeExecutor")
	}

	base := DefaultConfig()
	if cfg.ErrorRetryAttempts != nil {
		base.ErrorRetryAttempts = max(*cfg.ErrorRetryAttempts, 0)
	}
	if len(cfg.CodeBlockDelimiters) > 0 {
		base.CodeBlockDelimiters = slices.Clone(cfg.CodeBlockDelimiters)
	}
	if cfg.ExecutionResultDelimiters.Start != "" || cfg.ExecutionResultDelimiters.End != "" {
		base.ExecutionResultDelimiters = cfg.ExecutionResultDelimiters
	}

	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = DefaultTimeout
	}

	pythonExec := cfg.PythonExecutable
	if pythonExec == "" {
		pythonExec = defaultPythonExecutable
	}

	return &UnsafeLocalCodeExecutor{
		cfg:        base,
		timeout:    timeout,
		pythonExec: pythonExec,
	}, nil
}

// Config returns a copy of the executor's configuration.
func (e *UnsafeLocalCodeExecutor) Config() Config {
	return Config{
		OptimizeDataFile:          e.cfg.OptimizeDataFile,
		Stateful:                  e.cfg.Stateful,
		ErrorRetryAttempts:        e.cfg.ErrorRetryAttempts,
		CodeBlockDelimiters:       slices.Clone(e.cfg.CodeBlockDelimiters),
		ExecutionResultDelimiters: e.cfg.ExecutionResultDelimiters,
	}
}

// ExecuteCode runs input.Code with the configured Python interpreter inside a
// fresh temporary directory, enforcing the configured timeout and killing the
// entire process group on timeout or context cancellation.
//
// Outcome is determined by the subprocess exit status rather than by whether
// anything was written to stderr: a zero exit status clears stderr so warnings
// do not trigger failure, while a non-zero exit status with empty stderr
// reports the exit code in Stderr.
func (e *UnsafeLocalCodeExecutor) ExecuteCode(ctx agent.InvocationContext, input *CodeExecutionInput) (*CodeExecutionResult, error) {
	if input == nil {
		return nil, errors.New("codeexecution: CodeExecutionInput must not be nil")
	}

	parentCtx := context.Context(ctx)
	if parentCtx == nil {
		parentCtx = context.Background()
	}

	tmpDir, err := os.MkdirTemp("", "adk-codeexec-*")
	if err != nil {
		return nil, fmt.Errorf("codeexecution: failed to create temporary directory: %w", err)
	}
	defer func() {
		_ = os.RemoveAll(tmpDir)
	}()

	if err := writeInputFiles(tmpDir, input.InputFiles); err != nil {
		return nil, err
	}

	runCtx, cancel := context.WithTimeout(parentCtx, e.timeout)
	defer cancel()

	cmd := exec.CommandContext(runCtx, e.pythonExec, "-")
	cmd.Dir = tmpDir
	cmd.Stdin = strings.NewReader(input.Code)
	var stdoutBuf, stderrBuf bytes.Buffer
	cmd.Stdout = &stdoutBuf
	cmd.Stderr = &stderrBuf
	configureProcessGroup(cmd)

	runErr := cmd.Run()
	if runErr == nil {
		// Exit status 0 means success; clear stderr so benign warnings do not
		// cause the LLM flow to treat the run as failed.
		return &CodeExecutionResult{
			Stdout: stdoutBuf.String(),
		}, nil
	}

	// Propagate caller cancellation directly instead of turning it into a
	// model-visible execution failure.
	if parentErr := parentCtx.Err(); parentErr != nil {
		return nil, parentErr
	}

	// Executor timeout expired while parent context is still active.
	if errors.Is(runCtx.Err(), context.DeadlineExceeded) {
		return &CodeExecutionResult{
			Stdout: stdoutBuf.String(),
			Stderr: fmt.Sprintf("Code execution timed out after %s.", e.timeout),
		}, nil
	}

	if exitErr, ok := errors.AsType[*exec.ExitError](runErr); ok {
		stderr := stderrBuf.String()
		if stderr == "" {
			stderr = fmt.Sprintf("Code execution exited with status %d.", exitErr.ExitCode())
		}
		return &CodeExecutionResult{
			Stdout: stdoutBuf.String(),
			Stderr: stderr,
		}, nil
	}

	return nil, fmt.Errorf("codeexecution: failed to run %q: %w", e.pythonExec, runErr)
}

func writeInputFiles(dir string, files []*File) error {
	cleanBase := filepath.Clean(dir)
	for i, f := range files {
		if f == nil {
			continue
		}
		if f.Name == "" {
			return fmt.Errorf("codeexecution: input file at index %d has an empty name", i)
		}
		if filepath.IsAbs(f.Name) {
			return fmt.Errorf("codeexecution: input file at index %d must use a relative path", i)
		}
		target := filepath.Join(cleanBase, filepath.Clean(f.Name))
		rel, err := filepath.Rel(cleanBase, target)
		if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return fmt.Errorf("codeexecution: input file at index %d escapes working directory", i)
		}
		if err := os.MkdirAll(filepath.Dir(target), 0o750); err != nil {
			return fmt.Errorf("codeexecution: failed to create parent directory for input file %d: %w", i, err)
		}
		if err := os.WriteFile(target, f.Content, 0o600); err != nil {
			return fmt.Errorf("codeexecution: failed to write input file %d: %w", i, err)
		}
	}
	return nil
}
