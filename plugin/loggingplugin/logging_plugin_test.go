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

package loggingplugin

import (
	"io"
	"os"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

func TestFormatContentTruncatesByCharacter(t *testing.T) {
	p := &loggingPlugin{name: "test"}
	tests := []struct {
		name      string
		text      string
		maxLength int
		want      string
	}{
		{name: "ascii", text: "hello world", maxLength: 5, want: "text: 'hello...'"},
		{name: "multi-byte", text: "日本語のテキスト", maxLength: 4, want: "text: '日本語の...'"},
		{name: "multi-byte fits", text: "日本語", maxLength: 3, want: "text: '日本語'"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := p.formatContent(genai.NewContentFromText(tt.text, genai.RoleUser), tt.maxLength)
			if got != tt.want {
				t.Errorf("formatContent(%q, %d) = %q, want %q", tt.text, tt.maxLength, got, tt.want)
			}
		})
	}
}

func TestFormatArgsTruncatesByCharacter(t *testing.T) {
	p := &loggingPlugin{name: "test"}
	got := p.formatArgs(map[string]any{"q": "日本語"}, 6)
	if want := "map[q:...}"; got != want {
		t.Errorf("formatArgs() = %q, want %q", got, want)
	}
	got = p.formatArgs(map[string]any{"q": "日本語"}, 7)
	if want := "map[q:日...}"; got != want {
		t.Errorf("formatArgs() = %q, want %q", got, want)
	}
}

func TestFormatContentSkipsNilParts(t *testing.T) {
	p := &loggingPlugin{}
	for _, tc := range []struct {
		name  string
		parts []*genai.Part
		want  string
	}{
		{"nil_before_text", []*genai.Part{nil, {Text: "THY"}}, "text: 'THY'"},
		{"only_nil", []*genai.Part{nil}, "None"},
		{"no_parts", []*genai.Part{}, "None"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			content := &genai.Content{Parts: tc.parts}
			if got := p.formatContent(content, 100); got != tc.want {
				t.Errorf("formatContent() = %q, want %q", got, tc.want)
			}
		})
	}
}

// captureStdout returns what f prints, since the plugin logs to stdout. It
// swaps the process-wide os.Stdout, so tests using it must not run in parallel.
func captureStdout(t *testing.T, f func()) string {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatalf("os.Pipe() error = %v", err)
	}
	defer func() { _ = r.Close() }()
	old := os.Stdout
	os.Stdout = w
	defer func() { os.Stdout = old }()
	f()
	if err := w.Close(); err != nil {
		t.Fatalf("closing stdout pipe: %v", err)
	}
	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatalf("reading stdout pipe: %v", err)
	}
	return string(out)
}

// TestOnEventSkipsNilParts pins that onEvent skips nil parts and still logs
// the names of the function calls and responses around them.
func TestOnEventSkipsNilParts(t *testing.T) {
	p := &loggingPlugin{name: "test"}
	event := &session.Event{LLMResponse: model.LLMResponse{Content: &genai.Content{Parts: []*genai.Part{
		nil,
		{FunctionCall: &genai.FunctionCall{Name: "get_weather"}},
		nil,
		{FunctionResponse: &genai.FunctionResponse{Name: "get_time"}},
	}}}}

	out := captureStdout(t, func() {
		if _, err := p.onEvent(nil, event); err != nil {
			t.Errorf("onEvent() error = %v", err)
		}
	})

	for _, want := range []string{"Function Calls: [get_weather]", "Function Responses: [get_time]"} {
		if !strings.Contains(out, want) {
			t.Errorf("onEvent() output = %q, want it to contain %q", out, want)
		}
	}
}

// agentNameContext answers AgentName, the only Context method beforeModel
// calls.
type agentNameContext struct{ agent.Context }

func (agentNameContext) AgentName() string { return "test_agent" }

func TestAfterModelTokenUsageCountsToolUseAndThoughts(t *testing.T) {
	for _, tc := range []struct {
		name  string
		usage *genai.GenerateContentResponseUsageMetadata
		want  string
	}{
		{
			name: "tool-use prompt tokens and thoughts are counted",
			usage: &genai.GenerateContentResponseUsageMetadata{
				PromptTokenCount:        100,
				ToolUsePromptTokenCount: 20,
				CandidatesTokenCount:    30,
				ThoughtsTokenCount:      15,
			},
			want: "Token Usage - Input: 120, Output: 45",
		},
		{
			// Neither extra count reported: the line stays the plain prompt and
			// candidate counts it printed before the fix.
			name: "neither is reported",
			usage: &genai.GenerateContentResponseUsageMetadata{
				PromptTokenCount:        100,
				ToolUsePromptTokenCount: 0,
				CandidatesTokenCount:    30,
				ThoughtsTokenCount:      0,
			},
			want: "Token Usage - Input: 100, Output: 30",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := &loggingPlugin{name: "test"}
			resp := &model.LLMResponse{UsageMetadata: tc.usage}

			out := captureStdout(t, func() {
				if _, err := p.afterModel(agentNameContext{}, resp, nil); err != nil {
					t.Errorf("afterModel() error = %v", err)
				}
			})

			if !strings.Contains(out, tc.want) {
				t.Errorf("afterModel() output = %q, want it to contain %q", out, tc.want)
			}
		})
	}
}

// TestBeforeModelSkipsNilSystemInstructionParts pins that beforeModel joins
// the system instruction's text parts and skips nil ones.
func TestBeforeModelSkipsNilSystemInstructionParts(t *testing.T) {
	p := &loggingPlugin{name: "test"}
	req := &model.LLMRequest{Config: &genai.GenerateContentConfig{
		SystemInstruction: &genai.Content{Parts: []*genai.Part{nil, {Text: "be "}, nil, {Text: "brief"}, nil}},
	}}

	out := captureStdout(t, func() {
		if _, err := p.beforeModel(agentNameContext{}, req); err != nil {
			t.Errorf("beforeModel() error = %v", err)
		}
	})

	if want := "System Instruction: 'be brief'"; !strings.Contains(out, want) {
		t.Errorf("beforeModel() output = %q, want it to contain %q", out, want)
	}
}
