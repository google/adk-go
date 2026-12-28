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
	"context"
	"errors"
	"os/exec"
	"strings"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
)

type stubInvocationContext struct {
	agent.InvocationContext
	ctx context.Context
}

func (s *stubInvocationContext) Deadline() (time.Time, bool) { return s.ctx.Deadline() }
func (s *stubInvocationContext) Done() <-chan struct{}       { return s.ctx.Done() }
func (s *stubInvocationContext) Err() error                  { return s.ctx.Err() }
func (s *stubInvocationContext) Value(key any) any           { return s.ctx.Value(key) }

func newStubInvocationContext(ctx context.Context) agent.InvocationContext {
	return &stubInvocationContext{ctx: ctx}
}

func requirePython3(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skipf("python3 not available in PATH: %v", err)
	}
}

func TestBuiltInCodeExecutor_ProcessCodeExecutionRequest(t *testing.T) {
	exec := NewBuiltInCodeExecutor()

	t.Run("attaches tool for Gemini 2+ models and deduplicates", func(t *testing.T) {
		for _, modelName := range []string{"gemini-2.0-flash", "gemini-2.5-pro", "gemini-3.0-pro", "gemini-flash-latest"} {
			req := &model.LLMRequest{Model: modelName}
			if err := exec.ProcessCodeExecutionRequest(newStubInvocationContext(context.Background()), req); err != nil {
				t.Fatalf("model %q: unexpected error: %v", modelName, err)
			}
			// Call a second time to verify deduplication.
			if err := exec.ProcessCodeExecutionRequest(newStubInvocationContext(context.Background()), req); err != nil {
				t.Fatalf("model %q second call: unexpected error: %v", modelName, err)
			}
			if req.Config == nil || len(req.Config.Tools) != 1 || req.Config.Tools[0].CodeExecution == nil {
				t.Fatalf("model %q: expected single CodeExecution tool, got %#v", modelName, req.Config)
			}
		}
	})

	t.Run("rejects non-Gemini and Gemini 1.x models", func(t *testing.T) {
		for _, modelName := range []string{"", "gemini-1.5-pro", "gemini-pro", "gpt-4o", "claude-sonnet-4"} {
			req := &model.LLMRequest{Model: modelName}
			err := exec.ProcessCodeExecutionRequest(newStubInvocationContext(context.Background()), req)
			if err == nil {
				t.Fatalf("model %q: expected error, got nil", modelName)
			}
		}
	})

	t.Run("rejects nil request", func(t *testing.T) {
		if err := exec.ProcessCodeExecutionRequest(newStubInvocationContext(context.Background()), nil); err == nil {
			t.Fatal("expected error for nil LLMRequest")
		}
	})

	t.Run("ExecuteCode is no-op", func(t *testing.T) {
		res, err := exec.ExecuteCode(newStubInvocationContext(context.Background()), &CodeExecutionInput{Code: "print(1)"})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if res == nil || res.Stdout != "" || res.Stderr != "" || len(res.OutputFiles) != 0 {
			t.Fatalf("expected empty result, got %#v", res)
		}
	})

	t.Run("preserves existing tools when adding CodeExecution", func(t *testing.T) {
		req := &model.LLMRequest{
			Model: "gemini-2.5-flash",
			Config: &genai.GenerateContentConfig{
				Tools: []*genai.Tool{{GoogleSearch: &genai.GoogleSearch{}}},
			},
		}
		if err := exec.ProcessCodeExecutionRequest(newStubInvocationContext(context.Background()), req); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(req.Config.Tools) != 2 || req.Config.Tools[0].GoogleSearch == nil || req.Config.Tools[1].CodeExecution == nil {
			t.Fatalf("unexpected tools: %#v", req.Config.Tools)
		}
	})
}

func TestUnsafeLocalCodeExecutor_ConfigValidation(t *testing.T) {
	if _, err := NewUnsafeLocalCodeExecutor(UnsafeLocalConfig{Stateful: true}); err == nil {
		t.Fatal("expected error when Stateful is true")
	}
	if _, err := NewUnsafeLocalCodeExecutor(UnsafeLocalConfig{OptimizeDataFile: true}); err == nil {
		t.Fatal("expected error when OptimizeDataFile is true")
	}

	retries := 4
	e, err := NewUnsafeLocalCodeExecutor(UnsafeLocalConfig{
		ErrorRetryAttempts: &retries,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := e.Config().ErrorRetryAttempts; got != 4 {
		t.Fatalf("ErrorRetryAttempts = %d, want 4", got)
	}
	if got := len(e.Config().CodeBlockDelimiters); got != 2 {
		t.Fatalf("default CodeBlockDelimiters len = %d, want 2", got)
	}
}

func TestUnsafeLocalCodeExecutor_ExecutionAndExitStatus(t *testing.T) {
	requirePython3(t)

	e, err := NewUnsafeLocalCodeExecutor(UnsafeLocalConfig{
		Timeout: 5 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewUnsafeLocalCodeExecutor failed: %v", err)
	}

	tests := []struct {
		name         string
		code         string
		inputFiles   []*File
		wantStdout   string
		wantStderr   string
		stderrSubstr string
	}{
		{
			name:       "simple print succeeds",
			code:       "print(2 + 2)",
			wantStdout: "4\n",
		},
		{
			name:       "warning on stderr with exit 0 clears stderr",
			code:       "import warnings\nwarnings.warn('careful')\nprint(42)",
			wantStdout: "42\n",
			wantStderr: "",
		},
		{
			name:       "non-zero exit with empty stderr reports exit status",
			code:       "import os\nos._exit(3)",
			wantStdout: "",
			wantStderr: "Code execution exited with status 3.",
		},
		{
			name:         "runtime exception reports stderr",
			code:         "raise ValueError('boom')",
			stderrSubstr: "ValueError: boom",
		},
		{
			name: "reads input files from working directory",
			code: "with open('data/nums.txt') as f:\n    print(sum(int(x) for x in f.read().split()))",
			inputFiles: []*File{
				{Name: "data/nums.txt", Content: []byte("10 20 12"), MIMEType: "text/plain"},
			},
			wantStdout: "42\n",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			res, err := e.ExecuteCode(newStubInvocationContext(context.Background()), &CodeExecutionInput{
				Code:       tc.code,
				InputFiles: tc.inputFiles,
			})
			if err != nil {
				t.Fatalf("ExecuteCode returned error: %v", err)
			}
			if res.Stdout != tc.wantStdout {
				t.Fatalf("Stdout = %q, want %q", res.Stdout, tc.wantStdout)
			}
			if tc.stderrSubstr != "" {
				if !strings.Contains(res.Stderr, tc.stderrSubstr) {
					t.Fatalf("Stderr = %q, want substring %q", res.Stderr, tc.stderrSubstr)
				}
			} else if res.Stderr != tc.wantStderr {
				t.Fatalf("Stderr = %q, want %q", res.Stderr, tc.wantStderr)
			}
		})
	}
}

func TestUnsafeLocalCodeExecutor_InputFilePathValidation(t *testing.T) {
	e, err := NewUnsafeLocalCodeExecutor(UnsafeLocalConfig{})
	if err != nil {
		t.Fatalf("NewUnsafeLocalCodeExecutor failed: %v", err)
	}

	for _, badName := range []string{"", "/etc/passwd", "../escape.txt", "a/../../escape.txt"} {
		_, err := e.ExecuteCode(newStubInvocationContext(context.Background()), &CodeExecutionInput{
			Code: "print(1)",
			InputFiles: []*File{
				{Name: badName, Content: []byte("x")},
			},
		})
		if err == nil {
			t.Fatalf("expected error for unsafe input file name %q", badName)
		}
	}
}

func TestUnsafeLocalCodeExecutor_TimeoutKillsProcessGroup(t *testing.T) {
	requirePython3(t)

	e, err := NewUnsafeLocalCodeExecutor(UnsafeLocalConfig{
		Timeout: 300 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewUnsafeLocalCodeExecutor failed: %v", err)
	}

	// Spawn a child process that inherits stdout/stderr pipes and sleeps much
	// longer than the timeout. Killing only python3 without killing its process
	// group would block waiting for the child to close the pipes.
	code := "import subprocess, time\nsubprocess.Popen(['sleep', '10'])\ntime.sleep(10)"

	start := time.Now()
	res, err := e.ExecuteCode(newStubInvocationContext(context.Background()), &CodeExecutionInput{
		Code: code,
	})
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("ExecuteCode returned error on timeout: %v", err)
	}
	if elapsed > 3*time.Second {
		t.Fatalf("ExecuteCode took %s, expected prompt process-group termination", elapsed)
	}
	if !strings.Contains(res.Stderr, "timed out") {
		t.Fatalf("Stderr = %q, want timeout message", res.Stderr)
	}
}

func TestUnsafeLocalCodeExecutor_ParentCancelKillsProcessGroup(t *testing.T) {
	requirePython3(t)

	e, err := NewUnsafeLocalCodeExecutor(UnsafeLocalConfig{
		Timeout: 10 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewUnsafeLocalCodeExecutor failed: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()

	code := "import subprocess, time\nsubprocess.Popen(['sleep', '10'])\ntime.sleep(10)"

	start := time.Now()
	_, err = e.ExecuteCode(newStubInvocationContext(ctx), &CodeExecutionInput{
		Code: code,
	})
	elapsed := time.Since(start)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("ExecuteCode error = %v, want context.DeadlineExceeded", err)
	}
	if elapsed > 3*time.Second {
		t.Fatalf("ExecuteCode took %s, expected prompt process-group termination on cancel", elapsed)
	}
}
