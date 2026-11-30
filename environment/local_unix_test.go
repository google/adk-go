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

package environment_test

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"google.golang.org/adk/v2/environment"
)

func TestLocalEnvironment_ExecuteOutcomesAndEnvVars(t *testing.T) {
	ctx := context.Background()
	wsDir := t.TempDir()
	callerEnv := map[string]string{"ADK_ENV_TEST": "orig"}
	env := environment.NewLocal(environment.LocalConfig{
		WorkingDir: wsDir,
		EnvVars:    callerEnv,
	})
	callerEnv["ADK_ENV_TEST"] = "mutated"

	if err := env.Initialize(ctx); err != nil {
		t.Fatalf("Initialize() = %v, want nil", err)
	}
	if err := env.WriteFile(ctx, "marker.txt", []byte("here")); err != nil {
		t.Fatalf("WriteFile(marker.txt) = %v, want nil", err)
	}

	resTrue, err := env.Execute(ctx, "true", nil)
	if err != nil {
		t.Fatalf("Execute(\"true\") error = %v, want nil", err)
	}
	if want := (environment.ExecutionResult{}); resTrue != want {
		t.Errorf("Execute(\"true\") = %+v, want %+v", resTrue, want)
	}

	t.Setenv("ADK_ENV_TEST", "from_parent")
	resEnv, err := env.Execute(ctx, "printf '%s:' \"$ADK_ENV_TEST\"; cat marker.txt", nil)
	if err != nil {
		t.Fatalf("Execute(env+cwd check) error = %v, want nil", err)
	}
	wantEnv := environment.ExecutionResult{ExitCode: 0, Stdout: "orig:here", Stderr: "", TimedOut: false}
	if resEnv != wantEnv {
		t.Errorf("Execute(env+cwd check) = %+v, want %+v", resEnv, wantEnv)
	}

	// Octal \377 == 0xff; \344\275 == 0xe4 0xbd (truncated 3-byte UTF-8 sequence before 'A').
	resNonZero, err := env.Execute(ctx, "printf 'out\\r\\n\\377'; printf 'err\\r\\344\\275A' >&2; exit 7", nil)
	if err != nil {
		t.Fatalf("Execute(exit 7) error = %v, want nil", err)
	}
	wantNonZero := environment.ExecutionResult{
		ExitCode: 7,
		Stdout:   "out\r\n\uFFFD",
		Stderr:   "err\r\uFFFDA",
		TimedOut: false,
	}
	if resNonZero != wantNonZero {
		t.Errorf("Execute(exit 7) = %+v, want %+v", resNonZero, wantNonZero)
	}

	goneDir := filepath.Join(t.TempDir(), "gone_ws")
	goneEnv := environment.NewLocal(environment.LocalConfig{WorkingDir: goneDir})
	if err := goneEnv.Initialize(ctx); err != nil {
		t.Fatalf("goneEnv.Initialize() = %v, want nil", err)
	}
	if err := os.RemoveAll(goneDir); err != nil {
		t.Fatalf("RemoveAll(goneDir) = %v", err)
	}
	resStartFail, err := goneEnv.Execute(ctx, "true", nil)
	if !errors.Is(err, fs.ErrNotExist) || resStartFail != (environment.ExecutionResult{}) {
		t.Errorf("Execute(missing workingDir) = (%+v, %v), want (zero, errors.Is fs.ErrNotExist)", resStartFail, err)
	}
}

// TestLocalEnvironment_ExecuteNonPositiveTimeoutExpiresAtOnce checks that an
// explicit zero or negative timeout starts the command and terminates it at
// once with SIGTERM, before it writes anything. It fails if such a timeout is
// treated as no limit (exit 0, Stdout "hi" after 5 seconds) or if the command
// is never started (exit 0, TimedOut true).
func TestLocalEnvironment_ExecuteNonPositiveTimeoutExpiresAtOnce(t *testing.T) {
	ctx := context.Background()
	env := environment.NewLocal(environment.LocalConfig{WorkingDir: t.TempDir()})
	if err := env.Initialize(ctx); err != nil {
		t.Fatalf("Initialize() = %v, want nil", err)
	}

	tests := []struct {
		name    string
		timeout time.Duration
	}{
		{name: "zero", timeout: 0},
		{name: "negative", timeout: -time.Second},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			res, err := env.Execute(ctx, "sleep 5; printf hi", new(tc.timeout))
			if err != nil {
				t.Fatalf("Execute(timeout=%v) error = %v, want nil", tc.timeout, err)
			}
			want := environment.ExecutionResult{ExitCode: -15, Stdout: "", Stderr: "", TimedOut: true}
			if res != want {
				t.Errorf("Execute(timeout=%v) = %+v, want %+v", tc.timeout, res, want)
			}
		})
	}
}

func TestLocalEnvironment_ExecuteTimeoutAndCancellation(t *testing.T) {
	ctx := context.Background()
	wsDir := t.TempDir()
	env := environment.NewLocal(environment.LocalConfig{WorkingDir: wsDir})
	if err := env.Initialize(ctx); err != nil {
		t.Fatalf("Initialize() = %v, want nil", err)
	}

	assertBeatStopped := func(t *testing.T, beatPath string) {
		t.Helper()
		infoBefore, err := os.Stat(beatPath)
		if err != nil {
			t.Fatalf("Stat(%q) failed: %v", beatPath, err)
		}
		time.Sleep(300 * time.Millisecond)
		infoAfter, err := os.Stat(beatPath)
		if err != nil {
			t.Fatalf("Stat(%q) after sleep failed: %v", beatPath, err)
		}
		if infoAfter.Size() != infoBefore.Size() {
			t.Errorf("background descendant still writing to %q: %d -> %d bytes", beatPath, infoBefore.Size(), infoAfter.Size())
		}
	}

	t.Run("nil_timeout_means_no_limit", func(t *testing.T) {
		res, err := env.Execute(ctx, "sleep 0.1; printf ok", nil)
		if err != nil {
			t.Fatalf("Execute(timeout=nil) error = %v, want nil", err)
		}
		if want := (environment.ExecutionResult{ExitCode: 0, Stdout: "ok", TimedOut: false}); res != want {
			t.Errorf("Execute(timeout=nil) = %+v, want %+v", res, want)
		}
	})

	t.Run("timeout_reaps_process_group_descendants", func(t *testing.T) {
		if err := env.WriteFile(ctx, "heartbeat.sh", []byte("while true; do echo x >> beat_timeout; sleep 0.03; done\n")); err != nil {
			t.Fatalf("WriteFile(heartbeat.sh) = %v", err)
		}
		res, err := env.Execute(ctx, "sh heartbeat.sh & while [ ! -s beat_timeout ]; do sleep 0.01; done; sleep 60", new(300*time.Millisecond))
		if err != nil {
			t.Fatalf("Execute(spawning command) error = %v, want nil", err)
		}
		if !res.TimedOut {
			t.Fatalf("res.TimedOut = false, want true")
		}
		assertBeatStopped(t, filepath.Join(wsDir, "beat_timeout"))
	})

	t.Run("sigterm_grace_waits_for_group_children_and_pipes", func(t *testing.T) {
		script := "trap 'sleep 0.15; printf cleaned; exit 0' TERM\n: > trap_ready\nwhile true; do sleep 0.05; done\n"
		if err := env.WriteFile(ctx, "trap_child.sh", []byte(script)); err != nil {
			t.Fatalf("WriteFile(trap_child.sh) = %v", err)
		}
		res, err := env.Execute(ctx, "sh trap_child.sh & while [ ! -f trap_ready ]; do sleep 0.01; done; sleep 60", new(200*time.Millisecond))
		if err != nil {
			t.Fatalf("Execute(trap_child) error = %v, want nil", err)
		}
		if !res.TimedOut || res.Stdout != "cleaned" {
			t.Errorf("Execute(trap_child) = %+v, want TimedOut=true Stdout=\"cleaned\"", res)
		}
	})

	t.Run("stubborn_sigterm_escalates_to_sigkill", func(t *testing.T) {
		res, err := env.Execute(ctx, "trap '' TERM; printf stubborn; exec sleep 30", new(200*time.Millisecond))
		if err != nil {
			t.Fatalf("Execute(stubborn) error = %v, want nil", err)
		}
		want := environment.ExecutionResult{
			ExitCode: -9,
			Stdout:   "stubborn",
			Stderr:   "",
			TimedOut: true,
		}
		if res != want {
			t.Errorf("Execute(stubborn) = %+v, want %+v", res, want)
		}
	})

	t.Run("caller_cancellation_reaps_process_group", func(t *testing.T) {
		if err := env.WriteFile(ctx, "cancel_beat.sh", []byte("while true; do echo x >> beat_cancel; sleep 0.03; done\n")); err != nil {
			t.Fatalf("WriteFile(cancel_beat.sh) = %v", err)
		}
		callCtx, cancel := context.WithCancel(ctx)
		defer cancel()

		type execOut struct {
			res environment.ExecutionResult
			err error
		}
		doneCh := make(chan execOut, 1)
		go func() {
			r, e := env.Execute(callCtx, "sh cancel_beat.sh & sleep 60", nil)
			doneCh <- execOut{res: r, err: e}
		}()

		beatPath := filepath.Join(wsDir, "beat_cancel")
		deadline := time.Now().Add(3 * time.Second)
		for time.Now().Before(deadline) {
			if info, err := os.Stat(beatPath); err == nil && info.Size() > 0 {
				break
			}
			select {
			case out := <-doneCh:
				t.Fatalf("Execute returned early before cancellation: (%+v, %v)", out.res, out.err)
			default:
			}
			time.Sleep(15 * time.Millisecond)
		}

		cancel()
		out := <-doneCh
		if !errors.Is(out.err, context.Canceled) || out.res != (environment.ExecutionResult{}) {
			t.Fatalf("Execute(canceled) = (%+v, %v), want (zero, errors.Is context.Canceled)", out.res, out.err)
		}
		assertBeatStopped(t, beatPath)
	})

	// Closing stdout/stderr immediately while the process keeps running must still time out promptly.
	t.Run("early_pipe_eof_enforces_timeout", func(t *testing.T) {
		start := time.Now()
		res, err := env.Execute(ctx, "exec >/dev/null 2>&1; sleep 60", new(200*time.Millisecond))
		elapsed := time.Since(start)
		if err != nil {
			t.Fatalf("Execute(early pipe EOF) error = %v, want nil", err)
		}
		if !res.TimedOut {
			t.Errorf("res.TimedOut = false, want true")
		}
		if elapsed >= 5*time.Second {
			t.Errorf("Execute(early pipe EOF) took %v, want < 5s", elapsed)
		}
	})

	// A detached setsid child holding pipes open past both 5s grace windows is abandoned cleanly,
	// and the session leader stays unreaped through the SIGTERM grace window so its PID/PGID
	// cannot be reused before group SIGKILL runs.
	t.Run("escaped_setsid_descendant_abandons_pipes", func(t *testing.T) {
		pidFile := filepath.Join(wsDir, "detached.pid")
		leaderPIDFile := filepath.Join(wsDir, "leader.pid")
		t.Cleanup(func() {
			raw, err := os.ReadFile(pidFile)
			if err != nil {
				return
			}
			pid, err := strconv.Atoi(strings.TrimSpace(string(raw)))
			if err != nil || pid <= 1 {
				return
			}
			_ = syscall.Kill(-pid, syscall.SIGKILL)
			_ = syscall.Kill(pid, syscall.SIGKILL)
		})

		var cmdStr string
		if _, err := exec.LookPath("setsid"); err == nil {
			cmdStr = "echo $$ > leader.pid; setsid sh -c 'echo $$ > detached.pid; printf held; exec sleep 60' </dev/null &"
		} else {
			t.Skip("setsid is not available to create a detached session")
		}

		type execOut struct {
			res environment.ExecutionResult
			err error
		}
		doneCh := make(chan execOut, 1)
		go func() {
			r, e := env.Execute(ctx, cmdStr, new(100*time.Millisecond))
			doneCh <- execOut{res: r, err: e}
		}()

		var leaderPID int
		deadline := time.Now().Add(3 * time.Second)
		for time.Now().Before(deadline) {
			if raw, err := os.ReadFile(leaderPIDFile); err == nil {
				if p, err := strconv.Atoi(strings.TrimSpace(string(raw))); err == nil && p > 1 {
					leaderPID = p
					break
				}
			}
			time.Sleep(15 * time.Millisecond)
		}

		if leaderPID == 0 {
			t.Errorf("leader.pid was not written before deadline")
		} else {
			time.Sleep(500 * time.Millisecond)
			if err := syscall.Kill(leaderPID, 0); err != nil {
				t.Errorf("leader PID %d reaped during SIGTERM grace window before SIGKILL: kill(0) = %v", leaderPID, err)
			}
		}

		out := <-doneCh
		if out.err != nil {
			t.Fatalf("Execute(escaped setsid) error = %v, want nil", out.err)
		}
		if !out.res.TimedOut || out.res.Stdout != "" || out.res.Stderr != "" {
			t.Errorf("Execute(escaped setsid) = %+v, want TimedOut=true Stdout=\"\" Stderr=\"\"", out.res)
		}
		if leaderPID > 0 {
			if err := syscall.Kill(leaderPID, 0); !errors.Is(err, syscall.ESRCH) {
				t.Errorf("leader PID %d still exists after Execute returned: kill(0) = %v, want ESRCH", leaderPID, err)
			}
		}
	})
}
