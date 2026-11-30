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

package bashtool_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/tool/bashtool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

// helperEnv names the environment variable that turns a *Helper test of this
// binary into a helper process: the helper runs only when the variable holds
// its own test name.
const helperEnv = "BASHTOOL_TEST_HELPER"

// needPrograms skips the test when one of the programs cannot be found.
func needPrograms(t *testing.T, programs ...string) {
	t.Helper()
	for _, p := range programs {
		if _, err := exec.LookPath(p); err != nil {
			t.Skipf("%s not found", p)
		}
	}
}

// realTempDir creates a temporary directory and returns its path with
// symlinks resolved, the form getcwd reports inside a command.
func realTempDir(t *testing.T) string {
	t.Helper()
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatalf("EvalSymlinks() error = %v", err)
	}
	return dir
}

// runTestHelper runs the test function name of this test binary in a new
// process with helperEnv set to name and stdin, when non-nil, as its standard
// input. It fails the test when the helper fails or does not run, and skips
// it when the helper skips.
func runTestHelper(t *testing.T, name string, stdin *os.File) {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^"+name+"$", "-test.v", "-test.timeout=2m")
	cmd.Env = append(os.Environ(), helperEnv+"="+name)
	if stdin != nil {
		cmd.Stdin = stdin
	}
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("helper %s failed: %v\n%s", name, err, out)
	}
	if bytes.Contains(out, []byte("--- SKIP: "+name)) {
		t.Skipf("helper %s skipped:\n%s", name, out)
	}
	if !bytes.Contains(out, []byte("--- PASS: "+name)) {
		t.Fatalf("helper %s did not run:\n%s", name, out)
	}
}

// readPidFile waits up to five seconds for path to hold a process id
// followed by a newline, as "echo $! > path" writes it, and returns the id.
func readPidFile(t *testing.T, path string) int {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		b, err := os.ReadFile(path)
		if err == nil && bytes.HasSuffix(b, []byte("\n")) {
			pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
			if err != nil {
				t.Fatalf("%s holds %q, not a process id", path, b)
			}
			return pid
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("%s holds no process id after 5s", path)
	return 0
}

// waitProcessGone fails the test unless process pid ends within three
// seconds. A zombie counts as ended: after a group kill the reaper of an
// orphan may take a moment to collect it.
func waitProcessGone(t *testing.T, pid int) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if errors.Is(syscall.Kill(pid, 0), syscall.ESRCH) {
			return
		}
		stat, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
		if i := bytes.LastIndexByte(stat, ')'); err == nil && i >= 0 && i+2 < len(stat) && stat[i+2] == 'Z' {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Errorf("process %d still runs 3s after Run returned", pid)
}

func TestRun_WorkspaceAndDefaultWorkingDirectoryAndEnv(t *testing.T) {
	needPrograms(t, "env", "pwd")

	t.Run("workspace and environment", func(t *testing.T) {
		dir := realTempDir(t)
		t.Setenv("ADK_BASH_TEST_ENV", "from_parent")
		t.Setenv("PWD", "/adk-bash-test-agent-pwd")
		tl := mustNew(t, bashtool.Config{Workspace: dir})

		gotDir := runCmd(t, tl, approved(t), "pwd -P")
		gotEnv := runCmd(t, tl, approved(t), "env")

		want := map[string]any{"stdout": dir + "\n", "stderr": "<no stderr captured>", "returncode": 0}
		if diff := cmp.Diff(want, gotDir); diff != "" {
			t.Errorf("Run(pwd -P) mismatch (-want +got):\n%s", diff)
		}
		envLines := strings.Split(fmt.Sprint(gotEnv["stdout"]), "\n")
		for _, line := range []string{"ADK_BASH_TEST_ENV=from_parent", "PWD=" + dir} {
			if !slices.Contains(envLines, line) {
				t.Errorf("Run(env) stdout = %q, want a line %q", gotEnv["stdout"], line)
			}
		}
	})

	t.Run("empty workspace is the working directory at New", func(t *testing.T) {
		dirA, dirB := realTempDir(t), realTempDir(t)
		t.Chdir(dirA)
		tl := mustNew(t, bashtool.Config{})
		t.Chdir(dirB)

		got := runCmd(t, tl, approved(t), "pwd -P")

		want := map[string]any{"stdout": dirA + "\n", "stderr": "<no stderr captured>", "returncode": 0}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run() mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestRun_OutputPlaceholdersInvalidUTF8AndExitCodes(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		command string
		want    map[string]any
	}{
		{
			name:    "no output",
			command: `sh -c "exit 0"`,
			want:    map[string]any{"stdout": "<no stdout captured>", "stderr": "<no stderr captured>", "returncode": 0},
		},
		{
			name:    "non-zero exit is no error",
			command: `sh -c "printf err >&2; exit 42"`,
			want:    map[string]any{"stdout": "<no stdout captured>", "stderr": "err", "returncode": 42},
		},
		{
			name:    "killed by a signal",
			command: `sh -c "kill -TERM $$"`,
			want:    map[string]any{"stdout": "<no stdout captured>", "stderr": "<no stderr captured>", "returncode": -15},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			tl := mustNew(t, bashtool.Config{Workspace: t.TempDir()})

			got := runCmd(t, tl, approved(t), tc.command)

			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("Run(%q) mismatch (-want +got):\n%s", tc.command, diff)
			}
		})
	}

	t.Run("invalid UTF-8 becomes U+FFFD", func(t *testing.T) {
		t.Parallel()
		tl := mustNew(t, bashtool.Config{Workspace: t.TempDir()})

		got := runCmd(t, tl, approved(t), `sh -c "printf 'ok\377\376!'; printf '\200bad' >&2"`)

		want := map[string]any{"stdout": "ok\ufffd\ufffd!", "stderr": "\ufffdbad", "returncode": 0}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run() mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestRun_TimeoutKillsProcessGroupAndNegativeTimeoutDisablesLimit(t *testing.T) {
	t.Parallel()

	t.Run("timeout kills the group", func(t *testing.T) {
		t.Parallel()
		tl := mustNew(t, bashtool.Config{Workspace: t.TempDir(), Timeout: new(500 * time.Millisecond)})

		start := time.Now()
		got := runCmd(t, tl, approved(t), `sh -c "(sleep 10; echo survived) & wait"`)
		elapsed := time.Since(start)

		want := map[string]any{
			"error":      "Command timed out after 0.5 seconds.",
			"stdout":     "<no stdout captured>",
			"stderr":     "<no stderr captured>",
			"returncode": -9,
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run() mismatch (-want +got):\n%s", diff)
		}
		if elapsed >= 2*time.Second {
			t.Errorf("Run() returned after %v, want under 2s", elapsed)
		}
	})

	t.Run("negative timeout is no limit", func(t *testing.T) {
		t.Parallel()
		tl := mustNew(t, bashtool.Config{Workspace: t.TempDir(), Timeout: new(time.Duration(-1))})

		got := runCmd(t, tl, approved(t), `sh -c "sleep 0.1; printf ok"`)

		want := map[string]any{"stdout": "ok", "stderr": "<no stderr captured>", "returncode": 0}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run() mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestRun_CompletionWaitsForPipeHoldersAndKillsDetachedGroupMembers(t *testing.T) {
	t.Parallel()

	t.Run("waits for a background process holding stdout", func(t *testing.T) {
		t.Parallel()
		tl := mustNew(t, bashtool.Config{Workspace: t.TempDir()})

		got := runCmd(t, tl, approved(t), `sh -c "(sleep 0.2; printf survived) & printf 'hi\n'"`)

		want := map[string]any{"stdout": "hi\nsurvived", "stderr": "<no stderr captured>", "returncode": 0}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("kills a background process that closed the pipes", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		tl := mustNew(t, bashtool.Config{Workspace: dir})

		start := time.Now()
		got := runCmd(t, tl, approved(t), `sh -c "sleep 30 >/dev/null 2>&1 & echo $! > bg.pid; printf hi"`)
		elapsed := time.Since(start)

		want := map[string]any{"stdout": "hi", "stderr": "<no stderr captured>", "returncode": 0}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run() mismatch (-want +got):\n%s", diff)
		}
		if elapsed >= time.Second {
			t.Errorf("Run() returned after %v, want under 1s", elapsed)
		}
		bgPid := readPidFile(t, filepath.Join(dir, "bg.pid"))
		t.Cleanup(func() {
			if t.Failed() {
				_ = syscall.Kill(bgPid, syscall.SIGKILL)
			}
		})
		waitProcessGone(t, bgPid)
	})
}

func TestRun_ExecutionFailureReturnsFailedResultWithoutReturncode(t *testing.T) {
	t.Parallel()
	notExecutable := t.TempDir()
	if err := os.WriteFile(filepath.Join(notExecutable, "script"), []byte("#!/bin/sh\necho hi\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name       string
		workspace  string
		command    string
		wantPrefix string
		wantSuffix string
	}{
		{
			name:       "program not found",
			workspace:  t.TempDir(),
			command:    "nonexistent_program_adk_xyz",
			wantPrefix: `Execution failed: exec: "nonexistent_program_adk_xyz": executable file not found in $PATH`,
		},
		{
			name:       "workspace missing",
			workspace:  filepath.Join(t.TempDir(), "missing"),
			command:    "echo hi",
			wantPrefix: "Execution failed: fork/exec ",
			wantSuffix: ": no such file or directory",
		},
		{
			name:       "program not executable",
			workspace:  notExecutable,
			command:    "./script",
			wantPrefix: "Execution failed: fork/exec ./script: permission denied",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			tl := mustNew(t, bashtool.Config{Workspace: tc.workspace})

			got := runCmd(t, tl, approved(t), tc.command)

			gotErr, _ := got["error"].(string)
			if !strings.HasPrefix(gotErr, tc.wantPrefix) || !strings.HasSuffix(gotErr, tc.wantSuffix) {
				t.Errorf(`Run(%q)["error"] = %q, want prefix %q and suffix %q`, tc.command, gotErr, tc.wantPrefix, tc.wantSuffix)
			}
			if got["stdout"] != "<no stdout captured>" || got["stderr"] != "<no stderr captured>" {
				t.Errorf("Run(%q) stdout, stderr = %q, %q, want both placeholders", tc.command, got["stdout"], got["stderr"])
			}
			if rc, ok := got["returncode"]; ok {
				t.Errorf(`Run(%q)["returncode"] = %v, want no returncode`, tc.command, rc)
			}
		})
	}
}

func TestRun_ContextCancellationKillsProcessGroupAndReturnsCause(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	tl := mustNew(t, bashtool.Config{Workspace: dir})
	base, cancel := context.WithCancelCause(t.Context())
	defer cancel(nil)
	ctx := newCtxWithContext(t, base, &toolconfirmation.ToolConfirmation{Confirmed: true})
	type outcome struct {
		result map[string]any
		err    error
	}
	done := make(chan outcome, 1)
	go func() {
		result, err := tl.Run(ctx, map[string]any{"command": `sh -c "sleep 30 >/dev/null 2>&1 & echo $! > bg.pid; sleep 30"`})
		done <- outcome{result, err}
	}()
	bgPid := readPidFile(t, filepath.Join(dir, "bg.pid"))
	t.Cleanup(func() {
		if t.Failed() {
			_ = syscall.Kill(bgPid, syscall.SIGKILL)
		}
	})
	cause := errors.New("bashtool test: stopped by the caller")

	cancel(cause)

	select {
	case got := <-done:
		if got.result != nil {
			t.Errorf("Run() result = %v, want nil", got.result)
		}
		if !errors.Is(got.err, cause) {
			t.Errorf("Run() error = %v, want %v", got.err, cause)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Run() did not return within 2s of the cancellation")
	}
	waitProcessGone(t, bgPid)
}

func TestRun_CancelledContextDoesNotStartCommand(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		timeout *time.Duration
	}{
		{"default timeout", nil},
		{"zero timeout", new(time.Duration(0))},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			tl := mustNew(t, bashtool.Config{Workspace: dir, Timeout: tc.timeout})
			base, cancel := context.WithCancelCause(t.Context())
			cause := errors.New("bashtool test: cancelled before run")
			cancel(cause)
			ctx := newCtxWithContext(t, base, &toolconfirmation.ToolConfirmation{Confirmed: true})

			got, err := tl.Run(ctx, map[string]any{"command": `sh -c 'echo ran > touched'`})

			if got != nil {
				t.Errorf("Run() result = %v, want nil", got)
			}
			if !errors.Is(err, cause) {
				t.Errorf("Run() error = %v, want %v", err, cause)
			}
			if _, statErr := os.Stat(filepath.Join(dir, "touched")); !errors.Is(statErr, os.ErrNotExist) {
				t.Errorf("os.Stat(touched) error = %v, want os.ErrNotExist", statErr)
			}
		})
	}
}

func TestTimeoutZeroBehavior(t *testing.T) {
	t.Parallel()

	t.Run("zero timeout expires at once", func(t *testing.T) {
		t.Parallel()
		tl := mustNew(t, bashtool.Config{Workspace: t.TempDir(), Timeout: new(time.Duration(0))})

		start := time.Now()
		got := runCmd(t, tl, approved(t), "sleep 1")
		elapsed := time.Since(start)

		want := map[string]any{
			"error":      "Command timed out after 0 seconds.",
			"stdout":     "<no stdout captured>",
			"stderr":     "<no stderr captured>",
			"returncode": -9,
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run() mismatch (-want +got):\n%s", diff)
		}
		if elapsed >= 500*time.Millisecond {
			t.Errorf("Run() returned after %v, want under 500ms", elapsed)
		}
	})

	t.Run("nil timeout is the default", func(t *testing.T) {
		t.Parallel()
		tl := mustNew(t, bashtool.Config{Workspace: t.TempDir()})

		got := runCmd(t, tl, approved(t), "echo hi")

		want := map[string]any{"stdout": "hi\n", "stderr": "<no stderr captured>", "returncode": 0}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run() mismatch (-want +got):\n%s", diff)
		}
	})
}

// TestRun_TimeoutBoundsDescendantThatLeftTheGroup runs a helper process that
// starts a sleeper in a session of its own, holding the command's stdout, and
// exits. The group kill cannot reach the sleeper, so only the bounded wait for
// the streams ends the call.
func TestRun_TimeoutBoundsDescendantThatLeftTheGroup(t *testing.T) {
	pidFile := filepath.Join(t.TempDir(), "sleeper.pid")
	t.Setenv(helperEnv, "TestRun_TimeoutBoundsDescendantThatLeftTheGroupHelper")
	t.Setenv("BASHTOOL_TEST_PIDFILE", pidFile)
	tl := mustNew(t, bashtool.Config{Workspace: t.TempDir(), Timeout: new(2 * time.Second)})
	command := "'" + os.Args[0] + "' -test.run=^TestRun_TimeoutBoundsDescendantThatLeftTheGroupHelper$"

	start := time.Now()
	got := runCmd(t, tl, approved(t), command)
	elapsed := time.Since(start)

	sleeperPid := readPidFile(t, pidFile)
	t.Cleanup(func() { _ = syscall.Kill(sleeperPid, syscall.SIGKILL) })
	want := map[string]any{
		"error":      "Command timed out after 2 seconds.",
		"stdout":     "<no stdout captured>",
		"stderr":     "<no stderr captured>",
		"returncode": 0,
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if elapsed >= 5*time.Second {
		t.Errorf("Run() returned after %v, want under 5s", elapsed)
	}
}

// TestRun_TimeoutBoundsDescendantThatLeftTheGroupHelper is the helper process
// of TestRun_TimeoutBoundsDescendantThatLeftTheGroup.
func TestRun_TimeoutBoundsDescendantThatLeftTheGroupHelper(t *testing.T) {
	if os.Getenv(helperEnv) != t.Name() {
		return
	}
	sleeper := exec.Command("sleep", "30")
	sleeper.Stdout = os.Stdout
	sleeper.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := sleeper.Start(); err != nil {
		t.Fatalf("starting the sleeper: %v", err)
	}
	if err := os.WriteFile(os.Getenv("BASHTOOL_TEST_PIDFILE"), []byte(strconv.Itoa(sleeper.Process.Pid)+"\n"), 0o600); err != nil {
		t.Fatalf("writing the sleeper's pid: %v", err)
	}
	// Exit before the testing package prints its verdict, so the command
	// writes nothing to the stdout the sleeper holds.
	os.Exit(0)
}

func TestRun_TimeoutKeepsOutputWrittenBeforeTheKill(t *testing.T) {
	t.Parallel()
	tl := mustNew(t, bashtool.Config{Workspace: t.TempDir(), Timeout: new(time.Second)})

	start := time.Now()
	got := runCmd(t, tl, approved(t), `sh -c 'echo partial; echo err >&2; sleep 30'`)
	elapsed := time.Since(start)

	want := map[string]any{
		"error":      "Command timed out after 1 seconds.",
		"stdout":     "partial\n",
		"stderr":     "err\n",
		"returncode": -9,
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if elapsed >= 3*time.Second {
		t.Errorf("Run() returned after %v, want under 3s", elapsed)
	}
}

// TestRun_EmptyStdinDoesNotReadParentStdin gives a helper process a
// standard input that holds a line and stays open; an approved cat in the
// helper must read nothing from it. No descriptor of this process changes.
func TestRun_EmptyStdinDoesNotReadParentStdin(t *testing.T) {
	t.Parallel()
	pipeR, pipeW, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = pipeR.Close() }()
	defer func() { _ = pipeW.Close() }()
	if _, err := pipeW.WriteString("host-stdin-leak\n"); err != nil {
		t.Fatal(err)
	}

	runTestHelper(t, "TestRun_EmptyStdinDoesNotReadParentStdinHelper", pipeR)
}

// TestRun_EmptyStdinDoesNotReadParentStdinHelper is the helper process of
// TestRun_EmptyStdinDoesNotReadParentStdin.
func TestRun_EmptyStdinDoesNotReadParentStdinHelper(t *testing.T) {
	if os.Getenv(helperEnv) != t.Name() {
		return
	}
	tl := mustNew(t, bashtool.Config{Workspace: t.TempDir(), Timeout: new(500 * time.Millisecond)})

	start := time.Now()
	got := runCmd(t, tl, approved(t), "cat")
	elapsed := time.Since(start)

	want := map[string]any{"stdout": "<no stdout captured>", "stderr": "<no stderr captured>", "returncode": 0}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if elapsed >= 300*time.Millisecond {
		t.Errorf("Run() returned after %v, want under 300ms", elapsed)
	}
}

// TestRun_UnreadableExitStatusAnswersExecutionFailed runs a helper process
// that ignores SIGCHLD, so the kernel reaps every child at once and the tool
// cannot read an exit status.
func TestRun_UnreadableExitStatusAnswersExecutionFailed(t *testing.T) {
	t.Parallel()
	runTestHelper(t, "TestRun_UnreadableExitStatusAnswersExecutionFailedHelper", nil)
}

func TestRun_UnreadableExitStatusAnswersExecutionFailedHelper(t *testing.T) {
	if os.Getenv(helperEnv) != t.Name() {
		return
	}
	signal.Ignore(syscall.SIGCHLD)
	tests := []struct {
		name    string
		timeout *time.Duration
		command string
	}{
		{"completed", nil, "echo hi"},
		{"timed out", new(time.Duration(0)), "sleep 1"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tl := mustNew(t, bashtool.Config{Workspace: t.TempDir(), Timeout: tc.timeout})

			got := runCmd(t, tl, approved(t), tc.command)

			gotErr, _ := got["error"].(string)
			if !strings.HasPrefix(gotErr, "Execution failed: ") || !strings.HasSuffix(gotErr, ": no child processes") {
				t.Errorf(`Run(%q)["error"] = %q, want "Execution failed: <wait>: no child processes"`, tc.command, gotErr)
			}
			if got["stdout"] != "<no stdout captured>" || got["stderr"] != "<no stderr captured>" {
				t.Errorf("Run(%q) stdout, stderr = %q, %q, want both placeholders", tc.command, got["stdout"], got["stderr"])
			}
			if rc, ok := got["returncode"]; ok {
				t.Errorf(`Run(%q)["returncode"] = %v, want no returncode`, tc.command, rc)
			}
		})
	}
}
