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
	"iter"
	"log"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

func TestConsoleThoughtParts(t *testing.T) {
	parts := []*genai.Part{
		{Text: "Think", Thought: true},
		{ThoughtSignature: []byte("signature")},
		{Text: "ing.", Thought: true},
		{Text: "Hel"},
		{Text: "lo!"},
	}
	for _, tc := range []struct {
		name         string
		mode         string
		showThoughts bool
		want         string
	}{
		{"none/default", "none", false, "Agent -> Hello!"},
		{"sse/default", "sse", false, "Agent -> Hello!"},
		{"none/show", "none", true, "Thought: Thinking.\nAgent -> Hello!"},
		{"sse/show", "sse", true, "Thought: Thinking.\nAgent -> Hello!"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			replies := []*genai.Content{{Role: genai.RoleModel, Parts: parts}}
			if tc.mode == "sse" {
				replies = nil
				for _, part := range parts {
					replies = append(replies, &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{part}})
				}
			}
			a, err := llmagent.New(llmagent.Config{
				Name: "test",
				Model: &testutil.MockModel{
					Responses:            replies,
					StreamResponsesCount: len(replies),
				},
			})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}
			config := &launcher.Config{AgentLoader: agent.NewSingleLoader(a)}
			args := []string{"-streaming_mode", tc.mode}
			if tc.showThoughts {
				args = append(args, "-show-thoughts")
			}
			out := runConsole(t, config, "hi\n", args...)
			if !strings.Contains(out, "\nUser -> \n"+tc.want+"\nUser -> ") {
				t.Error("console turn did not match the expected thought and answer output")
			}
		})
	}
}

func TestConsoleShowsWorkflowOutputAfterThoughts(t *testing.T) {
	a, err := agent.New(agent.Config{
		Name: "test",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				for _, text := range []string{"First.", "Second."} {
					thought := session.NewEvent(ctx, ctx.InvocationID())
					thought.Content = &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{Text: text, Thought: true}}}
					if !yield(thought, nil) {
						return
					}
				}
				result := session.NewEvent(ctx, ctx.InvocationID())
				result.Output = "Done."
				yield(result, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	config := &launcher.Config{AgentLoader: agent.NewSingleLoader(a)}
	out := runConsole(t, config, "hi\n", "-show-thoughts")
	if !strings.Contains(out, "\nUser -> \nThought: First.\nThought: Second.\nAgent -> Done.\nUser -> ") {
		t.Error("console did not separate the summaries and workflow result")
	}
}

func TestConsoleThoughtsAcrossToolCall(t *testing.T) {
	lookup, err := functiontool.New(functiontool.Config{Name: "lookup"},
		func(agent.Context, struct{}) (struct{}, error) { return struct{}{}, nil })
	if err != nil {
		t.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name:  "test",
		Tools: []tool.Tool{lookup},
		Model: &testutil.MockModel{
			StreamResponsesCount: 1,
			Responses: []*genai.Content{
				{Role: genai.RoleModel, Parts: []*genai.Part{
					{Text: "Looking.", Thought: true},
					{Text: "Checking."},
					{FunctionCall: &genai.FunctionCall{Name: "lookup", ID: "call"}},
				}},
				{Role: genai.RoleModel, Parts: []*genai.Part{
					{Text: "Done.", Thought: true},
					{Text: "Ready."},
				}},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	config := &launcher.Config{AgentLoader: agent.NewSingleLoader(a)}
	out := runConsole(t, config, "hi\n", "-streaming_mode", "sse", "-show-thoughts")
	if !strings.Contains(out, "\nUser -> \nThought: Looking.\nAgent -> Checking.\nThought: Done.\nAgent -> Ready.\nUser -> ") {
		t.Error("console did not print each reasoning summary and answer exactly once across the tool call")
	}
}

func TestConsoleSSEInterleavedStreams(t *testing.T) {
	for _, tc := range []struct {
		name          string
		siblingBranch string
		siblingAuthor string
		siblingNode   *session.NodeInfo
		showThoughts  bool
	}{
		{name: "parallel branches", siblingBranch: "parallel.lookup", siblingAuthor: "root"},
		{name: "different authors", siblingAuthor: "lookup", showThoughts: true},
		{name: "workflow nodes", siblingAuthor: "root", siblingNode: &session.NodeInfo{Path: "workflow/lookup@1"}, showThoughts: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, err := agent.New(agent.Config{
				Name: "root",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						streamed := &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
							{Text: "Ready."}, {Text: "Think", Thought: true},
						}}
						partial := session.NewEvent(ctx, ctx.InvocationID())
						partial.Partial, partial.Content = true, streamed
						if !yield(partial, nil) {
							return
						}
						call := session.NewEvent(ctx, ctx.InvocationID())
						call.Branch, call.Author, call.NodeInfo = tc.siblingBranch, tc.siblingAuthor, tc.siblingNode
						call.Content = &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
							{FunctionCall: &genai.FunctionCall{Name: "lookup", ID: "call"}},
						}}
						if !yield(call, nil) {
							return
						}
						final := session.NewEvent(ctx, ctx.InvocationID())
						final.Content = &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
							{Text: "Ready."}, {Text: "Thinking.", Thought: true},
						}}
						yield(final, nil)
					}
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			args := []string{"-streaming_mode", "sse"}
			want := "Agent -> Ready."
			if tc.showThoughts {
				args = append(args, "-show-thoughts")
				want += "\nThought: Thinking."
			}
			out := runConsole(t, &launcher.Config{AgentLoader: agent.NewSingleLoader(a)}, "hi\n", args...)
			if !strings.Contains(out, "\nUser -> \n"+want+"\nUser -> ") {
				t.Error("console did not print the streamed reply exactly once across a sibling tool call")
			}
		})
	}
}

func TestConsoleSSEFinalSnapshot(t *testing.T) {
	for _, tc := range []struct {
		name    string
		partial []*genai.Part
		final   []*genai.Part
		want    string
	}{
		{
			name:    "final extends and regroups thought",
			partial: []*genai.Part{{Text: "Think", Thought: true}},
			final: []*genai.Part{
				{Text: "Thi", Thought: true}, {Text: "nking.", Thought: true}, {Text: "Done."},
			},
			want: "Thought: Thinking.\nAgent -> Done.",
		},
		{
			name:    "nil part in partial",
			partial: []*genai.Part{nil, {Text: "A"}},
			final:   []*genai.Part{{Text: "A"}},
			want:    "Agent -> A",
		},
		{
			name:    "final replaces partial",
			partial: []*genai.Part{{Text: "Cat"}},
			final:   []*genai.Part{{Text: "Dog"}},
			want:    "Agent -> CatDog",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, err := agent.New(agent.Config{
				Name: "test",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						partial := session.NewEvent(ctx, ctx.InvocationID())
						partial.Partial = true
						partial.Content = &genai.Content{Role: genai.RoleModel, Parts: tc.partial}
						if !yield(partial, nil) {
							return
						}
						final := session.NewEvent(ctx, ctx.InvocationID())
						final.Content = &genai.Content{Role: genai.RoleModel, Parts: tc.final}
						yield(final, nil)
					}
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			out := runConsole(t, &launcher.Config{AgentLoader: agent.NewSingleLoader(a)}, "hi\n", "-streaming_mode", "sse", "-show-thoughts")
			if !strings.Contains(out, "\nUser -> \n"+tc.want+"\nUser -> ") {
				t.Error("console turn did not match the expected streamed and final text")
			}
		})
	}
}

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
