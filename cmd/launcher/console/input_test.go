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

package console

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/ergochat/readline"
	"github.com/mattn/go-isatty"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/session"
)

// fakeTerminal stands in for a terminal on stdin and stdout. Keys written to it
// wait in a pipe until read, as they wait in the kernel for a real terminal.
// It never answers a cursor-position query.
type fakeTerminal struct {
	keys *os.File
	raw  atomic.Bool
	cfg  *readline.Config
}

func newFakeTerminal(t *testing.T) *fakeTerminal {
	t.Helper()
	// ergochat/readline enables Windows ANSI console mode on the process stdio
	// handles whenever FuncIsTerminal reports true, even when Stdin and Stdout
	// are replaced with pipes. Skip when stdio is not a Windows console.
	if runtime.GOOS == "windows" && !(isatty.IsTerminal(os.Stdin.Fd()) && isatty.IsTerminal(os.Stdout.Fd())) {
		t.Skip("readline interactive mode requires Windows console handles on stdin and stdout")
	}
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatalf("os.Pipe() error = %v", err)
	}
	ft := &fakeTerminal{keys: w}
	ft.cfg = &readline.Config{
		Stdin:              r,
		Stdout:             io.Discard,
		FuncIsTerminal:     func() bool { return true },
		FuncMakeRaw:        func() error { ft.raw.Store(true); return nil },
		FuncExitRaw:        func() error { ft.raw.Store(false); return nil },
		FuncGetSize:        func() (int, int) { return 80, 24 },
		FuncOnWidthChanged: func(func()) {},
	}
	t.Cleanup(func() {
		_ = w.Close()
		_ = r.Close()
	})
	return ft
}

func (ft *fakeTerminal) press(t *testing.T, keys string) {
	t.Helper()
	if _, err := ft.keys.WriteString(keys); err != nil {
		t.Fatalf("writing keys: %v", err)
	}
}

// nextLine prompts for a line and returns it, or the error that ended input.
func nextLine(t *testing.T, in *consoleInput) (string, error) {
	t.Helper()
	in.prompt("User -> ")
	select {
	case line := <-in.lines:
		return line, nil
	case err := <-in.errs:
		return "", err
	case <-time.After(5 * time.Second):
		t.Fatal("no line within 5s")
		return "", nil
	}
}

func newEditedInput(t *testing.T, ft *fakeTerminal) *consoleInput {
	t.Helper()
	in, err := newConsoleInput(ft.cfg)
	if err != nil {
		t.Fatalf("newConsoleInput() error = %v", err)
	}
	t.Cleanup(func() {
		if err := in.close(); err != nil {
			t.Errorf("close() error = %v", err)
		}
	})
	return in
}

func TestEditedInputBackspaceRemovesWholeCharacter(t *testing.T) {
	tests := []struct {
		name string
		keys string
		want string
	}{
		{name: "CJK", keys: "你好世界\x7f\r", want: "你好世"},
		{name: "two CJK characters", keys: "你好世界\x7f\x7f\r", want: "你好"},
		{name: "accented Latin", keys: "café\x7f\r", want: "caf"},
		{name: "emoji", keys: "ok👍\x7f\r", want: "ok"},
		{name: "Ctrl-H", keys: "你好\x08\r", want: "你"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ft := newFakeTerminal(t)
			in := newEditedInput(t, ft)
			ft.press(t, tc.keys)

			got, err := nextLine(t, in)
			if err != nil {
				t.Fatalf("nextLine() error = %v", err)
			}
			if got != tc.want {
				t.Errorf("nextLine() = %q, want %q", got, tc.want)
			}
		})
	}
}

// A terminal sends a pasted block, or lines typed while the agent was
// answering, before the console asks for them. Each must still arrive, in
// order.
func TestEditedInputKeepsEveryPastedLine(t *testing.T) {
	ft := newFakeTerminal(t)
	in := newEditedInput(t, ft)
	ft.press(t, "alpha\rbeta\ngamma\r")

	for _, want := range []string{"alpha", "beta", "gamma"} {
		got, err := nextLine(t, in)
		if err != nil {
			t.Fatalf("nextLine() error = %v, want line %q", err, want)
		}
		if got != want {
			t.Errorf("nextLine() = %q, want %q", got, want)
		}
	}
}

// readline reads stdin 4096 bytes at a time, so a long paste can be split
// inside a character. The next prompt's cursor-position reply must not land
// between that character's bytes.
func TestEditedInputKeepsCharacterSplitAcrossReads(t *testing.T) {
	ft := newFakeTerminal(t)
	in := newEditedInput(t, ft)
	// 1365 lines of 3 bytes put the first byte of 你 at offset 4095.
	const shortLines = 1365
	ft.press(t, strings.Repeat("ab\r", shortLines)+"你好\r")

	for range shortLines {
		if got, err := nextLine(t, in); err != nil || got != "ab" {
			t.Fatalf("nextLine() = %q, %v, want %q, nil", got, err, "ab")
		}
	}
	if got, err := nextLine(t, in); err != nil || got != "你好" {
		t.Errorf("nextLine() = %q, %v, want %q, nil", got, err, "你好")
	}
}

// fakeTerminal never answers readline's cursor-position query, like a terminal
// that does not implement it. The prompt must not wait for the answer.
func TestEditedInputDoesNotWaitForCursorPosition(t *testing.T) {
	ft := newFakeTerminal(t)
	in := newEditedInput(t, ft)
	ft.press(t, "hi\r")

	got, err := nextLine(t, in)
	if err != nil || got != "hi" {
		t.Errorf("nextLine() = %q, %v, want %q, nil", got, err, "hi")
	}
}

// recordingAgent returns a console config whose agent answers each message
// with its own text, records it, and records whether the terminal was in raw
// mode at any point during the turn.
func recordingAgent(t *testing.T, ft *fakeTerminal) (*launcher.Config, func() []string, *atomic.Bool) {
	t.Helper()
	var (
		mu         sync.Mutex
		received   []string
		rawInTurns atomic.Bool
	)
	a, err := llmagent.New(llmagent.Config{
		Name: "echo",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(cc agent.Context) (*genai.Content, error) {
				text := ""
				for _, p := range cc.UserContent().Parts {
					text += p.Text
				}
				mu.Lock()
				received = append(received, text)
				mu.Unlock()
				// Raw mode is entered right after a line is handed over
				// if the reader goes straight back to readline, so watch
				// for a while rather than looking once.
				for range 20 {
					if ft.raw.Load() {
						rawInTurns.Store(true)
					}
					time.Sleep(5 * time.Millisecond)
				}
				return cc.UserContent(), nil
			},
		},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	config := &launcher.Config{
		AgentLoader:    agent.NewSingleLoader(a),
		SessionService: session.InMemoryService(),
	}
	return config, func() []string {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(received)
	}, &rawInTurns
}

// startConsole runs the console on ft in the background and returns a channel
// that receives Run's result.
func startConsole(t *testing.T, ctx context.Context, ft *fakeTerminal, config *launcher.Config) <-chan error {
	t.Helper()
	devNull, err := os.OpenFile(os.DevNull, os.O_WRONLY, 0)
	if err != nil {
		t.Fatalf("opening %s: %v", os.DevNull, err)
	}
	oldOut := os.Stdout
	os.Stdout = devNull
	l := NewLauncher().(*consoleLauncher)
	if _, err := l.Parse(nil); err != nil {
		t.Fatalf("Parse() error = %v", err)
	}
	l.terminal = ft.cfg
	done := make(chan error, 1)
	go func() { done <- l.Run(ctx, config) }()
	t.Cleanup(func() {
		os.Stdout = oldOut
		_ = devNull.Close()
	})
	return done
}

// waitForRawMode waits until raw becomes true or timeout elapses, failing early
// if done receives before the console enters raw mode.
func waitForRawMode(raw *atomic.Bool, done <-chan error, timeout time.Duration) error {
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	ticker := time.NewTicker(time.Millisecond)
	defer ticker.Stop()

	for !raw.Load() {
		select {
		case err := <-done:
			if err != nil {
				return fmt.Errorf("Run() exited before waiting for a line: %w", err)
			}
			return errors.New("Run() exited before waiting for a line")
		case <-timer.C:
			return errors.New("the console never waited for a line")
		case <-ticker.C:
		}
	}
	return nil
}

func waitForRun(t *testing.T, done <-chan error) {
	t.Helper()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Run() did not return within 10s")
	}
}

func TestConsoleEditedLinesReachAgent(t *testing.T) {
	ft := newFakeTerminal(t)
	config, received, rawInTurns := recordingAgent(t, ft)
	done := startConsole(t, t.Context(), ft, config)

	ft.press(t, "你好世界\x7f\ralpha\rbeta\r")
	ft.press(t, "\x04") // Ctrl-D on an empty line ends the session.
	waitForRun(t, done)

	if got, want := received(), []string{"你好世", "alpha", "beta"}; !slices.Equal(got, want) {
		t.Errorf("agent received %q, want %q", got, want)
	}
	// In raw mode the terminal does not turn Ctrl-C into SIGINT, so a turn
	// could not be interrupted.
	if rawInTurns.Load() {
		t.Error("the terminal was in raw mode while the agent was answering")
	}
	if ft.raw.Load() {
		t.Error("the terminal was left in raw mode")
	}
}

// Ctrl-C at the prompt reaches readline as a key, not as SIGINT. It must end
// the session normally, as SIGINT does, and not fail it.
func TestConsoleCtrlCAtPromptEndsSession(t *testing.T) {
	ft := newFakeTerminal(t)
	config, received, _ := recordingAgent(t, ft)
	done := startConsole(t, t.Context(), ft, config)

	ft.press(t, "draft\x03")
	waitForRun(t, done)

	if got := received(); len(got) != 0 {
		t.Errorf("agent received %q, want nothing", got)
	}
	if ft.raw.Load() {
		t.Error("the terminal was left in raw mode")
	}
}

// When the session ends while readline waits for a line, the terminal must be
// back in its normal mode by the time Run returns.
func TestConsoleEndingAtPromptRestoresTerminal(t *testing.T) {
	tests := []struct {
		name string
		keys string // typed before the session ends, without Enter
		end  func(t *testing.T, cancel context.CancelFunc)
	}{
		// readline hands back a partly typed line when it is closed, which
		// must not stop the session from ending.
		{
			name: "context canceled with a line partly typed",
			keys: "draft",
			end:  func(t *testing.T, cancel context.CancelFunc) { cancel() },
		},
		{
			name: "context canceled",
			end:  func(t *testing.T, cancel context.CancelFunc) { cancel() },
		},
		{
			name: "SIGTERM",
			end: func(t *testing.T, cancel context.CancelFunc) {
				p, err := os.FindProcess(os.Getpid())
				if err != nil {
					t.Fatalf("os.FindProcess() error = %v", err)
				}
				if err := p.Signal(syscall.SIGTERM); err != nil {
					t.Skipf("cannot send SIGTERM on this platform: %v", err)
				}
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ft := newFakeTerminal(t)
			config, _, _ := recordingAgent(t, ft)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			done := startConsole(t, ctx, ft, config)

			if err := waitForRawMode(&ft.raw, done, 5*time.Second); err != nil {
				t.Fatal(err)
			}
			if tc.keys != "" {
				ft.press(t, tc.keys)
				time.Sleep(50 * time.Millisecond) // let readline take the keys
			}
			tc.end(t, cancel)
			waitForRun(t, done)

			if ft.raw.Load() {
				t.Error("the terminal was left in raw mode")
			}
		})
	}
}

func TestWaitForRawMode(t *testing.T) {
	t.Run("early error fails fast", func(t *testing.T) {
		var raw atomic.Bool
		done := make(chan error, 1)
		wantErr := errors.New("boom")
		done <- wantErr

		start := time.Now()
		err := waitForRawMode(&raw, done, 5*time.Second)
		if !errors.Is(err, wantErr) {
			t.Fatalf("waitForRawMode() error = %v, want %v", err, wantErr)
		}
		if elapsed := time.Since(start); elapsed > time.Second {
			t.Errorf("waitForRawMode() took %v on early error, want fast failure", elapsed)
		}
	})

	t.Run("early nil exit fails fast", func(t *testing.T) {
		var raw atomic.Bool
		done := make(chan error, 1)
		done <- nil

		start := time.Now()
		err := waitForRawMode(&raw, done, 5*time.Second)
		if err == nil {
			t.Fatal("waitForRawMode() error = nil, want non-nil error")
		}
		if !strings.Contains(err.Error(), "Run() exited") {
			t.Errorf("waitForRawMode() error = %v, want early-exit error", err)
		}
		if elapsed := time.Since(start); elapsed > time.Second {
			t.Errorf("waitForRawMode() took %v on early exit, want fast failure", elapsed)
		}
	})

	t.Run("returns nil when raw mode is entered", func(t *testing.T) {
		var raw atomic.Bool
		done := make(chan error, 1)
		go func() {
			time.Sleep(5 * time.Millisecond)
			raw.Store(true)
		}()

		if err := waitForRawMode(&raw, done, 5*time.Second); err != nil {
			t.Fatalf("waitForRawMode() error = %v, want nil", err)
		}
	})

	t.Run("times out when console never enters raw mode", func(t *testing.T) {
		var raw atomic.Bool
		done := make(chan error, 1)

		err := waitForRawMode(&raw, done, 10*time.Millisecond)
		if err == nil {
			t.Fatal("waitForRawMode() error = nil, want timeout error")
		}
		if !strings.Contains(err.Error(), "never waited for a line") {
			t.Errorf("waitForRawMode() error = %v, want timeout error", err)
		}
	})
}
