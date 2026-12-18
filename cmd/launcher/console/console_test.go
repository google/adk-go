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
	"bytes"
	"context"
	"errors"
	"log"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
)

func TestConsolePipedPromptWithoutTrailingNewline(t *testing.T) {
	tests := []struct {
		name        string
		input       string
		wantTurns   int
		wantPrompts []string
	}{
		{
			name:        "newline terminated input",
			input:       "hello\n",
			wantTurns:   1,
			wantPrompts: []string{"Agent -> hello"},
		},
		{
			name:        "single line without newline",
			input:       "hello",
			wantTurns:   1,
			wantPrompts: []string{"Agent -> hello"},
		},
		{
			name:        "multiple lines ending without newline",
			input:       "first\nlast",
			wantTurns:   2,
			wantPrompts: []string{"Agent -> first", "Agent -> last"},
		},
		{
			name:        "empty input",
			input:       "",
			wantTurns:   0,
			wantPrompts: nil,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			config := testConfig(t, nil)
			out := runConsole(t, config, tc.input)

			if !strings.Contains(out, "EOF detected, exiting...") {
				t.Errorf("expected output to contain EOF exit message, but got:\n%s", out)
			}

			if gotTurns := strings.Count(out, "Agent -> "); gotTurns != tc.wantTurns {
				t.Errorf("got %d agent turns, want %d. Output:\n%s", gotTurns, tc.wantTurns, out)
			}

			lastIdx := 0
			for _, prompt := range tc.wantPrompts {
				idx := strings.Index(out[lastIdx:], prompt)
				if idx == -1 {
					t.Errorf("expected prompt %q not found in order after index %d. Output:\n%s", prompt, lastIdx, out)
					break
				}
				lastIdx += idx + len(prompt)
			}
		})
	}
}

func TestConsoleClosesPluginsOnExit(t *testing.T) {
	t.Run("closes all plugins on EOF", func(t *testing.T) {
		var p1Calls, p2Calls atomic.Int32
		p1, err := plugin.New(plugin.Config{
			Name: "p1",
			CloseFunc: func() error {
				p1Calls.Add(1)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p1) error = %v", err)
		}
		p2, err := plugin.New(plugin.Config{
			Name: "p2",
			CloseFunc: func() error {
				p2Calls.Add(1)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p2) error = %v", err)
		}

		config := testConfig(t, nil)
		config.PluginConfig = runner.PluginConfig{Plugins: []*plugin.Plugin{p1, p2}}
		_ = runConsole(t, config, "hi\n")

		if got := p1Calls.Load(); got != 1 {
			t.Errorf("p1 close calls = %d, want 1", got)
		}
		if got := p2Calls.Load(); got != 1 {
			t.Errorf("p2 close calls = %d, want 1", got)
		}
	})

	t.Run("logs close error and continues closing remaining plugins", func(t *testing.T) {
		var buf bytes.Buffer
		orig := log.Writer()
		log.SetOutput(&buf)
		t.Cleanup(func() { log.SetOutput(orig) })

		var p2Closed atomic.Bool
		p1, err := plugin.New(plugin.Config{
			Name:      "p1",
			CloseFunc: func() error { return errors.New("console close err") },
		})
		if err != nil {
			t.Fatalf("plugin.New(p1) error = %v", err)
		}
		p2, err := plugin.New(plugin.Config{
			Name: "p2",
			CloseFunc: func() error {
				p2Closed.Store(true)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p2) error = %v", err)
		}

		config := testConfig(t, nil)
		config.PluginConfig = runner.PluginConfig{Plugins: []*plugin.Plugin{p1, p2}}
		_ = runConsole(t, config, "")

		if !p2Closed.Load() {
			t.Error("p2 was not closed after p1 failed")
		}
		if got := buf.String(); !strings.Contains(got, "plugin shutdown failed:") || !strings.Contains(got, "console close err") {
			t.Errorf("expected plugin shutdown error log, got %q", got)
		}
	})

	t.Run("closes plugins when parent context is canceled", func(t *testing.T) {
		var buf bytes.Buffer
		origLog := log.Writer()
		log.SetOutput(&buf)
		t.Cleanup(func() { log.SetOutput(origLog) })

		var p1Calls, p2Calls atomic.Int32
		p1, err := plugin.New(plugin.Config{
			Name: "p1",
			CloseFunc: func() error {
				p1Calls.Add(1)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p1) error = %v", err)
		}
		p2, err := plugin.New(plugin.Config{
			Name: "p2",
			CloseFunc: func() error {
				p2Calls.Add(1)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p2) error = %v", err)
		}

		inR, inW, err := os.Pipe()
		if err != nil {
			t.Fatalf("os.Pipe() error = %v", err)
		}
		outR, outW, err := os.Pipe()
		if err != nil {
			_ = inR.Close()
			_ = inW.Close()
			t.Fatalf("os.Pipe() error = %v", err)
		}
		oldIn, oldOut := os.Stdin, os.Stdout
		os.Stdin, os.Stdout = inR, outW
		var closePipesOnce sync.Once
		closePipes := func() {
			closePipesOnce.Do(func() {
				_ = inW.Close()
				_ = inR.Close()
				_ = outW.Close()
				_ = outR.Close()
			})
		}
		t.Cleanup(func() {
			closePipes()
			os.Stdin, os.Stdout = oldIn, oldOut
		})

		promptReady := make(chan struct{})
		go func() {
			var sb strings.Builder
			readBuf := make([]byte, 4096)
			signaled := false
			for {
				n, readErr := outR.Read(readBuf)
				if n > 0 && !signaled {
					sb.Write(readBuf[:n])
					if strings.Contains(sb.String(), "User -> ") {
						signaled = true
						close(promptReady)
					}
				}
				if readErr != nil {
					return
				}
			}
		}()

		l := NewLauncher()
		if _, err := l.Parse(nil); err != nil {
			t.Fatalf("Parse() error = %v", err)
		}

		config := testConfig(t, nil)
		config.PluginConfig = runner.PluginConfig{Plugins: []*plugin.Plugin{p1, p2}}

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		runErrCh := make(chan error, 1)
		go func() {
			runErrCh <- l.Run(ctx, config)
		}()

		select {
		case <-promptReady:
		case runErr := <-runErrCh:
			t.Fatalf("Run() exited prematurely before prompt: %v", runErr)
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for console prompt")
		}

		cancel()

		select {
		case runErr := <-runErrCh:
			if runErr != nil {
				t.Fatalf("Run() error = %v, want nil", runErr)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for console Run() to exit after cancel")
		}

		if got := p1Calls.Load(); got != 1 {
			t.Errorf("p1 close calls = %d, want 1", got)
		}
		if got := p2Calls.Load(); got != 1 {
			t.Errorf("p2 close calls = %d, want 1", got)
		}
		if got := buf.String(); strings.Contains(got, "plugin shutdown failed:") {
			t.Errorf("unexpected plugin shutdown error log on context cancellation: %q", got)
		}
	})
}
