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

package llminternal_test

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"maps"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/codeexecution"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

type scriptedModel struct {
	name      string
	mu        sync.Mutex
	responses []*model.LLMResponse
	requests  []*model.LLMRequest
	callIdx   int
}

func (m *scriptedModel) Name() string                     { return m.name }
func (m *scriptedModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *scriptedModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	m.mu.Lock()
	m.requests = append(m.requests, req)
	idx := m.callIdx
	m.callIdx++
	var resp *model.LLMResponse
	if idx < len(m.responses) {
		resp = m.responses[idx]
	} else {
		resp = &model.LLMResponse{
			Content: genai.NewContentFromText("fallback", genai.RoleModel),
		}
	}
	m.mu.Unlock()

	return func(yield func(*model.LLMResponse, error) bool) {
		yield(resp, nil)
	}
}

type fakeCodeExecutor struct {
	cfg   codeexecution.Config
	mu    sync.Mutex
	calls []*codeexecution.CodeExecutionInput
	fn    func(ctx agent.InvocationContext, input *codeexecution.CodeExecutionInput) (*codeexecution.CodeExecutionResult, error)
}

func (f *fakeCodeExecutor) Config() codeexecution.Config { return f.cfg }

func (f *fakeCodeExecutor) ExecuteCode(ctx agent.InvocationContext, input *codeexecution.CodeExecutionInput) (*codeexecution.CodeExecutionResult, error) {
	f.mu.Lock()
	f.calls = append(f.calls, input)
	f.mu.Unlock()
	if f.fn != nil {
		return f.fn(ctx, input)
	}
	return &codeexecution.CodeExecutionResult{}, nil
}

func (f *fakeCodeExecutor) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

func runAgent(t *testing.T, a agent.Agent, artSvc artifact.Service, userContent *genai.Content) ([]*session.Event, session.Service, session.Session, error) {
	t.Helper()
	sessSvc := session.InMemoryService()
	sessResp, err := sessSvc.Create(context.Background(), &session.CreateRequest{
		AppName:   "test-app",
		UserID:    "test-user",
		SessionID: "test-session",
	})
	if err != nil {
		t.Fatalf("Create session failed: %v", err)
	}

	r, err := runner.New(runner.Config{
		AppName:         "test-app",
		Agent:           a,
		SessionService:  sessSvc,
		ArtifactService: artSvc,
	})
	if err != nil {
		t.Fatalf("runner.New failed: %v", err)
	}

	var events []*session.Event
	for ev, err := range r.Run(context.Background(), "test-user", "test-session", userContent, agent.RunConfig{}) {
		if err != nil {
			return events, sessSvc, sessResp.Session, err
		}
		events = append(events, ev)
	}
	return events, sessSvc, sessResp.Session, nil
}

func TestCodeExecution_MultiTurnLoopAndPartConversion(t *testing.T) {
	m := &scriptedModel{
		name: "gpt-4o",
		responses: []*model.LLMResponse{
			{
				Content: &genai.Content{
					Role: genai.RoleModel,
					Parts: []*genai.Part{
						genai.NewPartFromText("Let me compute that.\n```python\nprint(2 + 2)\n```\nTrailing text should be truncated."),
					},
				},
			},
			{
				Content: genai.NewContentFromText("The answer is 4.", genai.RoleModel),
			},
		},
	}
	exec := &fakeCodeExecutor{
		cfg: codeexecution.DefaultConfig(),
		fn: func(_ agent.InvocationContext, input *codeexecution.CodeExecutionInput) (*codeexecution.CodeExecutionResult, error) {
			return &codeexecution.CodeExecutionResult{Stdout: "4\n"}, nil
		},
	}

	a, err := llmagent.New(llmagent.Config{
		Name:         "coder",
		Model:        m,
		CodeExecutor: exec,
	})
	if err != nil {
		t.Fatalf("llmagent.New failed: %v", err)
	}

	events, _, _, err := runAgent(t, a, nil, genai.NewContentFromText("What is 2+2?", genai.RoleUser))
	if err != nil {
		t.Fatalf("runAgent failed: %v", err)
	}

	// Expect 3 events: code event, execution result event, and final text event.
	if len(events) != 3 {
		t.Fatalf("got %d events, want 3", len(events))
	}

	// Event 0: leading text preserved + ExecutableCode, trailing text truncated.
	ev0Parts := events[0].Content.Parts
	if len(ev0Parts) != 2 {
		t.Fatalf("event 0 parts len = %d, want 2", len(ev0Parts))
	}
	if ev0Parts[0].Text != "Let me compute that.\n" {
		t.Fatalf("event 0 leading text = %q, want %q", ev0Parts[0].Text, "Let me compute that.\n")
	}
	if ev0Parts[1].ExecutableCode == nil || ev0Parts[1].ExecutableCode.Code != "print(2 + 2)" {
		t.Fatalf("event 0 executable code = %#v, want print(2 + 2)", ev0Parts[1].ExecutableCode)
	}

	// Event 1: CodeExecutionResult with OutcomeOK and stdout.
	ev1Parts := events[1].Content.Parts
	if len(ev1Parts) != 1 || ev1Parts[0].CodeExecutionResult == nil {
		t.Fatalf("event 1 parts = %#v, want single CodeExecutionResult", ev1Parts)
	}
	if ev1Parts[0].CodeExecutionResult.Outcome != genai.OutcomeOK || ev1Parts[0].CodeExecutionResult.Output != "4\n" {
		t.Fatalf("event 1 result = %#v, want OutcomeOK and 4\\n", ev1Parts[0].CodeExecutionResult)
	}

	// Event 2: final answer from second model call.
	if events[2].Content.Parts[0].Text != "The answer is 4." {
		t.Fatalf("event 2 text = %q, want %q", events[2].Content.Parts[0].Text, "The answer is 4.")
	}

	// Verify second LLM request received converted text parts (not raw ExecutableCode/CodeExecutionResult).
	if len(m.requests) != 2 {
		t.Fatalf("model called %d times, want 2", len(m.requests))
	}
	var sawCodeText, sawResultText bool
	for _, c := range m.requests[1].Contents {
		for _, p := range c.Parts {
			if p.ExecutableCode != nil || p.CodeExecutionResult != nil {
				t.Fatalf("second request still contained unconverted code execution part: %#v", p)
			}
			if strings.Contains(p.Text, "print(2 + 2)") {
				sawCodeText = true
			}
			if strings.Contains(p.Text, "```tool_output\n4\n\n```") && c.Role == genai.RoleUser {
				sawResultText = true
			}
		}
	}
	if !sawCodeText || !sawResultText {
		t.Fatalf("converted history missing expected blocks: sawCodeText=%v sawResultText=%v", sawCodeText, sawResultText)
	}
}

func TestCodeExecution_DelimitersQuotedIndividually(t *testing.T) {
	tests := []struct {
		name       string
		delimiters []codeexecution.Delimiter
		modelText  string
		wantCode   string
	}{
		{
			name:       "default tool_code delimiter",
			delimiters: codeexecution.DefaultCodeBlockDelimiters(),
			modelText:  "```tool_code\nprint('a')\n```",
			wantCode:   "print('a')",
		},
		{
			name:       "default python delimiter",
			delimiters: codeexecution.DefaultCodeBlockDelimiters(),
			modelText:  "```python\nprint('b')\n```",
			wantCode:   "print('b')",
		},
		{
			name: "multiple custom delimiters with regex metacharacters",
			delimiters: []codeexecution.Delimiter{
				{Start: "[[PY]]\n", End: "\n[[/PY]]"},
				{Start: "(CODE)\n", End: "\n(/CODE)"},
			},
			modelText: "Running:\n(CODE)\nprint('c')\n(/CODE)\nDone.",
			wantCode:  "print('c')",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m := &scriptedModel{
				name: "test-model",
				responses: []*model.LLMResponse{
					{Content: genai.NewContentFromText(tc.modelText, genai.RoleModel)},
					{Content: genai.NewContentFromText("done", genai.RoleModel)},
				},
			}
			cfg := codeexecution.DefaultConfig()
			cfg.CodeBlockDelimiters = tc.delimiters
			exec := &fakeCodeExecutor{
				cfg: cfg,
				fn: func(_ agent.InvocationContext, input *codeexecution.CodeExecutionInput) (*codeexecution.CodeExecutionResult, error) {
					return &codeexecution.CodeExecutionResult{Stdout: "ok\n"}, nil
				},
			}
			a, err := llmagent.New(llmagent.Config{Name: "coder", Model: m, CodeExecutor: exec})
			if err != nil {
				t.Fatalf("llmagent.New failed: %v", err)
			}
			if _, _, _, err := runAgent(t, a, nil, genai.NewContentFromText("go", genai.RoleUser)); err != nil {
				t.Fatalf("runAgent failed: %v", err)
			}
			if exec.callCount() != 1 || exec.calls[0].Code != tc.wantCode {
				t.Fatalf("executed code = %#v, want %q", exec.calls, tc.wantCode)
			}
		})
	}
}

func TestCodeExecution_EarlyBreakStopsBeforeExecuteCode(t *testing.T) {
	m := &scriptedModel{
		name: "test-model",
		responses: []*model.LLMResponse{
			{Content: genai.NewContentFromText("```python\nprint('should not run')\n```", genai.RoleModel)},
		},
	}
	var executed atomic.Bool
	exec := &fakeCodeExecutor{
		cfg: codeexecution.DefaultConfig(),
		fn: func(_ agent.InvocationContext, _ *codeexecution.CodeExecutionInput) (*codeexecution.CodeExecutionResult, error) {
			executed.Store(true)
			return &codeexecution.CodeExecutionResult{Stdout: "ran"}, nil
		},
	}

	a, err := llmagent.New(llmagent.Config{Name: "coder", Model: m, CodeExecutor: exec})
	if err != nil {
		t.Fatalf("llmagent.New failed: %v", err)
	}
	sessSvc := session.InMemoryService()
	if _, err := sessSvc.Create(context.Background(), &session.CreateRequest{
		AppName: "app", UserID: "u", SessionID: "s",
	}); err != nil {
		t.Fatalf("Create failed: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: a, SessionService: sessSvc})
	if err != nil {
		t.Fatalf("runner.New failed: %v", err)
	}

	count := 0
	for ev, err := range r.Run(context.Background(), "u", "s", genai.NewContentFromText("run", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		count++
		if len(ev.Content.Parts) == 0 || ev.Content.Parts[0].ExecutableCode == nil {
			t.Fatalf("expected first event to carry ExecutableCode, got %#v", ev.Content)
		}
		// Break immediately after the code event; ExecuteCode must NOT run and
		// the iterator must not panic.
		break
	}
	if count != 1 {
		t.Fatalf("received %d events before break, want 1", count)
	}
	if executed.Load() {
		t.Fatal("ExecuteCode ran even though caller stopped iterating after the code event")
	}
}

func TestCodeExecution_ErrorRetryAttemptsStopsAtLimit(t *testing.T) {
	m := &scriptedModel{
		name: "test-model",
		responses: []*model.LLMResponse{
			{Content: genai.NewContentFromText("```python\nfail1()\n```", genai.RoleModel)},
			{Content: genai.NewContentFromText("```python\nfail2()\n```", genai.RoleModel)},
			{Content: genai.NewContentFromText("```python\nshould_not_run()\n```", genai.RoleModel)},
		},
	}
	cfg := codeexecution.DefaultConfig()
	cfg.ErrorRetryAttempts = 2
	exec := &fakeCodeExecutor{
		cfg: cfg,
		fn: func(_ agent.InvocationContext, _ *codeexecution.CodeExecutionInput) (*codeexecution.CodeExecutionResult, error) {
			return &codeexecution.CodeExecutionResult{Stderr: "NameError: fail"}, nil
		},
	}

	a, err := llmagent.New(llmagent.Config{Name: "coder", Model: m, CodeExecutor: exec})
	if err != nil {
		t.Fatalf("llmagent.New failed: %v", err)
	}
	events, _, _, err := runAgent(t, a, nil, genai.NewContentFromText("try", genai.RoleUser))
	if err != nil {
		t.Fatalf("runAgent failed: %v", err)
	}

	// ErrorRetryAttempts: 2 allows exactly 2 failing executions (and 3 model calls total).
	if got := exec.callCount(); got != 2 {
		t.Fatalf("ExecuteCode called %d times, want 2", got)
	}
	if got := len(m.requests); got != 3 {
		t.Fatalf("model called %d times, want 3", got)
	}
	// 2*(code+result) + 1 final unexecuted model response = 5 events.
	if len(events) != 5 {
		t.Fatalf("got %d events, want 5", len(events))
	}
	if !strings.Contains(events[4].Content.Parts[0].Text, "should_not_run()") {
		t.Fatalf("final event text = %q, want unexecuted third response", events[4].Content.Parts[0].Text)
	}
}

func TestCodeExecution_ThoughtPartsAreNotExecutedAndArePreserved(t *testing.T) {
	t.Run("code inside thought is ignored and visible answer is kept", func(t *testing.T) {
		m := &scriptedModel{
			name: "thinking-model",
			responses: []*model.LLMResponse{
				{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{
							{Text: "Let me think:\n```python\nprint('from thought')\n```", Thought: true},
							genai.NewPartFromText("The answer is 4."),
						},
					},
				},
			},
		}
		exec := &fakeCodeExecutor{cfg: codeexecution.DefaultConfig()}
		a, err := llmagent.New(llmagent.Config{Name: "thinker", Model: m, CodeExecutor: exec})
		if err != nil {
			t.Fatalf("llmagent.New failed: %v", err)
		}

		events, _, _, err := runAgent(t, a, nil, genai.NewContentFromText("2+2?", genai.RoleUser))
		if err != nil {
			t.Fatalf("runAgent failed: %v", err)
		}
		if exec.callCount() != 0 {
			t.Fatalf("ExecuteCode called %d times on thought-only code, want 0", exec.callCount())
		}
		if len(events) != 1 {
			t.Fatalf("got %d events, want 1", len(events))
		}
		if events[0].Content.Parts[1].Text != "The answer is 4." {
			t.Fatalf("visible answer = %q, want %q", events[0].Content.Parts[1].Text, "The answer is 4.")
		}
	})

	t.Run("thought parts are restored in front of code event when visible text has code", func(t *testing.T) {
		m := &scriptedModel{
			name: "thinking-model",
			responses: []*model.LLMResponse{
				{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{
							{Text: "Reasoning first", Thought: true},
							genai.NewPartFromText("Running:\n```python\nprint(7)\n```"),
						},
					},
				},
				{Content: genai.NewContentFromText("Result is 7.", genai.RoleModel)},
			},
		}
		exec := &fakeCodeExecutor{
			cfg: codeexecution.DefaultConfig(),
			fn: func(_ agent.InvocationContext, _ *codeexecution.CodeExecutionInput) (*codeexecution.CodeExecutionResult, error) {
				return &codeexecution.CodeExecutionResult{Stdout: "7\n"}, nil
			},
		}
		a, err := llmagent.New(llmagent.Config{Name: "thinker", Model: m, CodeExecutor: exec})
		if err != nil {
			t.Fatalf("llmagent.New failed: %v", err)
		}

		events, _, _, err := runAgent(t, a, nil, genai.NewContentFromText("go", genai.RoleUser))
		if err != nil {
			t.Fatalf("runAgent failed: %v", err)
		}
		if len(events) != 3 {
			t.Fatalf("got %d events, want 3", len(events))
		}
		parts := events[0].Content.Parts
		if len(parts) != 3 || !parts[0].Thought || parts[0].Text != "Reasoning first" || parts[1].Text != "Running:\n" || parts[2].ExecutableCode == nil {
			t.Fatalf("unexpected event 0 parts: %#v", parts)
		}
	})
}

func TestCodeExecution_OutputFilesAndArtifactServiceGuard(t *testing.T) {
	makeAgent := func(t *testing.T) agent.Agent {
		t.Helper()
		m := &scriptedModel{
			name: "test-model",
			responses: []*model.LLMResponse{
				{Content: genai.NewContentFromText("```python\nplot()\n```", genai.RoleModel)},
				{Content: genai.NewContentFromText("Chart saved.", genai.RoleModel)},
			},
		}
		exec := &fakeCodeExecutor{
			cfg: codeexecution.DefaultConfig(),
			fn: func(_ agent.InvocationContext, _ *codeexecution.CodeExecutionInput) (*codeexecution.CodeExecutionResult, error) {
				return &codeexecution.CodeExecutionResult{
					Stdout: "done\n",
					OutputFiles: []*codeexecution.File{
						{Name: "chart.png", Content: []byte("png-bytes"), MIMEType: "image/png"},
					},
				}, nil
			},
		}
		a, err := llmagent.New(llmagent.Config{Name: "plotter", Model: m, CodeExecutor: exec})
		if err != nil {
			t.Fatalf("llmagent.New failed: %v", err)
		}
		return a
	}

	t.Run("errors cleanly without panic when artifact service is nil", func(t *testing.T) {
		_, _, _, err := runAgent(t, makeAgent(t), nil, genai.NewContentFromText("plot", genai.RoleUser))
		if err == nil || !strings.Contains(err.Error(), "artifact service is not initialized") {
			t.Fatalf("got error %v, want artifact service not initialized", err)
		}
	})

	t.Run("saves output files and records ArtifactDelta", func(t *testing.T) {
		artSvc := artifact.InMemoryService()
		events, _, _, err := runAgent(t, makeAgent(t), artSvc, genai.NewContentFromText("plot", genai.RoleUser))
		if err != nil {
			t.Fatalf("runAgent failed: %v", err)
		}
		if len(events) != 3 {
			t.Fatalf("got %d events, want 3", len(events))
		}
		if _, ok := events[1].Actions.ArtifactDelta["chart.png"]; !ok {
			t.Fatalf("ArtifactDelta missing chart.png: %#v", events[1].Actions.ArtifactDelta)
		}
		if !strings.Contains(events[1].Content.Parts[0].CodeExecutionResult.Output, "chart.png") {
			t.Fatalf("result output missing chart.png: %q", events[1].Content.Parts[0].CodeExecutionResult.Output)
		}
		loaded, err := artSvc.Load(context.Background(), &artifact.LoadRequest{
			AppName: "test-app", UserID: "test-user", SessionID: "test-session", FileName: "chart.png",
		})
		if err != nil {
			t.Fatalf("artifact Load failed: %v", err)
		}
		if string(loaded.Part.InlineData.Data) != "png-bytes" {
			t.Fatalf("loaded artifact bytes = %q, want png-bytes", loaded.Part.InlineData.Data)
		}
	})
}

func TestCodeExecution_BuiltInExecutorInlineArtifactsAndModelCheck(t *testing.T) {
	t.Run("rejects non-Gemini model", func(t *testing.T) {
		m := &scriptedModel{name: "gpt-4o"}
		a, err := llmagent.New(llmagent.Config{
			Name:         "builtin",
			Model:        m,
			CodeExecutor: codeexecution.NewBuiltInCodeExecutor(),
		})
		if err != nil {
			t.Fatalf("llmagent.New failed: %v", err)
		}
		_, _, _, err = runAgent(t, a, nil, genai.NewContentFromText("hi", genai.RoleUser))
		if err == nil || !strings.Contains(err.Error(), "Gemini 2.0 or newer") {
			t.Fatalf("got error %v, want Gemini 2.0+ model error", err)
		}
	})

	t.Run("attaches native tool and saves inline image artifacts", func(t *testing.T) {
		m := &scriptedModel{
			name: "gemini-2.5-flash",
			responses: []*model.LLMResponse{
				{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{
							genai.NewPartFromExecutableCode("plot()", genai.LanguagePython),
							genai.NewPartFromCodeExecutionResult(genai.OutcomeOK, ""),
							{InlineData: &genai.Blob{DisplayName: "graph.png", MIMEType: "image/png", Data: []byte("img")}},
							genai.NewPartFromText("Here is your graph."),
						},
					},
				},
			},
		}
		a, err := llmagent.New(llmagent.Config{
			Name:         "builtin",
			Model:        m,
			CodeExecutor: codeexecution.NewBuiltInCodeExecutor(),
		})
		if err != nil {
			t.Fatalf("llmagent.New failed: %v", err)
		}

		artSvc := artifact.InMemoryService()
		events, _, _, err := runAgent(t, a, artSvc, genai.NewContentFromText("plot", genai.RoleUser))
		if err != nil {
			t.Fatalf("runAgent failed: %v", err)
		}
		if len(m.requests) != 1 || m.requests[0].Config == nil || len(m.requests[0].Config.Tools) != 1 || m.requests[0].Config.Tools[0].CodeExecution == nil {
			t.Fatalf("expected native CodeExecution tool on request, got %#v", m.requests[0].Config)
		}
		loaded, err := artSvc.Load(context.Background(), &artifact.LoadRequest{
			AppName: "test-app", UserID: "test-user", SessionID: "test-session", FileName: "graph.png",
		})
		if err != nil {
			t.Fatalf("artifact Load failed: %v", err)
		}
		if string(loaded.Part.InlineData.Data) != "img" {
			t.Fatalf("loaded artifact bytes = %q, want img", loaded.Part.InlineData.Data)
		}
		if len(events) < 2 || events[0].Actions.ArtifactDelta["graph.png"] != 0 {
			t.Fatalf("expected artifact delta event for graph.png, got %#v", events)
		}
	})

	t.Run("errors cleanly when BuiltInCodeExecutor returns inline data with nil artifact service", func(t *testing.T) {
		m := &scriptedModel{
			name: "gemini-2.5-flash",
			responses: []*model.LLMResponse{
				{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{
							{InlineData: &genai.Blob{DisplayName: "graph.png", MIMEType: "image/png", Data: []byte("img")}},
						},
					},
				},
			},
		}
		a, err := llmagent.New(llmagent.Config{
			Name:         "builtin",
			Model:        m,
			CodeExecutor: codeexecution.NewBuiltInCodeExecutor(),
		})
		if err != nil {
			t.Fatalf("llmagent.New failed: %v", err)
		}
		_, _, _, err = runAgent(t, a, nil, genai.NewContentFromText("plot", genai.RoleUser))
		if err == nil || !strings.Contains(err.Error(), "artifact service is not initialized") {
			t.Fatalf("got error %v, want artifact service not initialized", err)
		}
	})

	t.Run("succeeds without artifact service when BuiltInCodeExecutor returns no inline data", func(t *testing.T) {
		m := &scriptedModel{
			name: "gemini-2.5-flash",
			responses: []*model.LLMResponse{
				{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{
							genai.NewPartFromExecutableCode("print(42)", genai.LanguagePython),
							genai.NewPartFromCodeExecutionResult(genai.OutcomeOK, "42\n"),
							genai.NewPartFromText("The answer is 42."),
						},
					},
				},
			},
		}
		a, err := llmagent.New(llmagent.Config{
			Name:         "builtin",
			Model:        m,
			CodeExecutor: codeexecution.NewBuiltInCodeExecutor(),
		})
		if err != nil {
			t.Fatalf("llmagent.New failed: %v", err)
		}
		events, _, _, err := runAgent(t, a, nil, genai.NewContentFromText("calc", genai.RoleUser))
		if err != nil {
			t.Fatalf("runAgent failed: %v", err)
		}
		if len(events) != 1 || events[0].Content.Parts[2].Text != "The answer is 42." {
			t.Fatalf("unexpected events: %#v", events)
		}
	})
}

func TestCodeExecution_OptimizeDataFileExtractsAndPassesInputFiles(t *testing.T) {
	m := &scriptedModel{
		name: "test-model",
		responses: []*model.LLMResponse{
			{Content: genai.NewContentFromText("```python\nload('sales.csv')\n```", genai.RoleModel)},
			{Content: genai.NewContentFromText("Total is 100.", genai.RoleModel)},
		},
	}
	cfg := codeexecution.DefaultConfig()
	cfg.OptimizeDataFile = true
	var gotInputFiles []*codeexecution.File
	exec := &fakeCodeExecutor{
		cfg: cfg,
		fn: func(_ agent.InvocationContext, input *codeexecution.CodeExecutionInput) (*codeexecution.CodeExecutionResult, error) {
			gotInputFiles = input.InputFiles
			return &codeexecution.CodeExecutionResult{Stdout: "100\n"}, nil
		},
	}

	a, err := llmagent.New(llmagent.Config{Name: "analyst", Model: m, CodeExecutor: exec})
	if err != nil {
		t.Fatalf("llmagent.New failed: %v", err)
	}

	userMsg := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{
			genai.NewPartFromText("Sum the sales"),
			{InlineData: &genai.Blob{DisplayName: "sales.csv", MIMEType: "text/csv", Data: []byte("amount\n40\n60\n")}},
		},
	}
	artSvc := artifact.InMemoryService()
	if _, _, _, err := runAgent(t, a, artSvc, userMsg); err != nil {
		t.Fatalf("runAgent failed: %v", err)
	}

	wantFiles := []*codeexecution.File{
		{Name: "sales.csv", Content: []byte("amount\n40\n60\n"), MIMEType: "text/csv"},
	}
	if diff := cmp.Diff(wantFiles, gotInputFiles); diff != "" {
		t.Fatalf("InputFiles mismatch (-want +got):\n%s", diff)
	}
	// Verify the second model turn still receives the data-file exploration
	// instruction and does not re-send raw CSV inline bytes.
	if len(m.requests) != 2 {
		t.Fatalf("model calls = %d, want 2", len(m.requests))
	}
	sysInst := ""
	if m.requests[1].Config != nil && m.requests[1].Config.SystemInstruction != nil {
		for _, p := range m.requests[1].Config.SystemInstruction.Parts {
			sysInst += p.Text
		}
	}
	if !strings.Contains(sysInst, "sales.csv") {
		t.Fatalf("second turn system instruction missing sales.csv: %q", sysInst)
	}
}

func TestCodeExecution_ParallelAgentNoDataRace(t *testing.T) {
	const numAgents = 4
	subAgents := make([]agent.Agent, numAgents)
	for i := range numAgents {
		name := fmt.Sprintf("worker_%d", i)
		m := &scriptedModel{
			name: "test-model",
			responses: []*model.LLMResponse{
				{Content: genai.NewContentFromText(fmt.Sprintf("```python\nfail_%d()\n```", i), genai.RoleModel)},
				{Content: genai.NewContentFromText(fmt.Sprintf("```python\nok_%d()\n```", i), genai.RoleModel)},
				{Content: genai.NewContentFromText(fmt.Sprintf("done_%d", i), genai.RoleModel)},
			},
		}
		var step atomic.Int32
		exec := &fakeCodeExecutor{
			cfg: codeexecution.DefaultConfig(),
			fn: func(_ agent.InvocationContext, _ *codeexecution.CodeExecutionInput) (*codeexecution.CodeExecutionResult, error) {
				if step.Add(1) == 1 {
					return &codeexecution.CodeExecutionResult{Stderr: "boom"}, nil
				}
				return &codeexecution.CodeExecutionResult{Stdout: "ok\n"}, nil
			},
		}
		a, err := llmagent.New(llmagent.Config{
			Name:         name,
			Model:        m,
			CodeExecutor: exec,
		})
		if err != nil {
			t.Fatalf("llmagent.New(%s) failed: %v", name, err)
		}
		subAgents[i] = a
	}

	root, err := parallelagent.New(parallelagent.Config{
		AgentConfig: agent.Config{
			Name:      "parallel_coders",
			SubAgents: subAgents,
		},
	})
	if err != nil {
		t.Fatalf("parallelagent.New failed: %v", err)
	}

	sessSvc := session.InMemoryService()
	if _, err := sessSvc.Create(context.Background(), &session.CreateRequest{
		AppName: "app", UserID: "u", SessionID: "s",
	}); err != nil {
		t.Fatalf("Create failed: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: sessSvc})
	if err != nil {
		t.Fatalf("runner.New failed: %v", err)
	}

	// Concurrently GET + JSON-marshal the session while parallel sub-agents run.
	stopReader := make(chan struct{})
	readerDone := make(chan struct{})
	go func() {
		defer close(readerDone)
		for {
			select {
			case <-stopReader:
				return
			default:
				got, err := sessSvc.Get(context.Background(), &session.GetRequest{
					AppName: "app", UserID: "u", SessionID: "s",
				})
				if err != nil {
					continue
				}
				snapshot := maps.Collect(got.Session.State().All())
				_, _ = json.Marshal(snapshot)
			}
		}
	}()

	for _, err := range r.Run(context.Background(), "u", "s", genai.NewContentFromText("run all", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			close(stopReader)
			<-readerDone
			t.Fatalf("parallel run failed: %v", err)
		}
	}
	close(stopReader)
	<-readerDone
}

func TestCodeExecution_PartialStreamingChunksIgnored(t *testing.T) {
	m := &streamingScriptedModel{
		name: "test-model",
		turns: [][]*model.LLMResponse{
			{
				{
					Partial: true,
					Content: genai.NewContentFromText("```python\nprint(1)\n```", genai.RoleModel),
				},
				{
					Partial: false,
					Content: genai.NewContentFromText("```python\nprint(1)\n```", genai.RoleModel),
				},
			},
			{
				{
					Partial: false,
					Content: genai.NewContentFromText("Answer is 1.", genai.RoleModel),
				},
			},
		},
	}
	exec := &fakeCodeExecutor{
		cfg: codeexecution.DefaultConfig(),
		fn: func(_ agent.InvocationContext, _ *codeexecution.CodeExecutionInput) (*codeexecution.CodeExecutionResult, error) {
			return &codeexecution.CodeExecutionResult{Stdout: "1\n"}, nil
		},
	}

	a, err := llmagent.New(llmagent.Config{Name: "streamer", Model: m, CodeExecutor: exec})
	if err != nil {
		t.Fatalf("llmagent.New failed: %v", err)
	}
	events, _, _, err := runAgent(t, a, nil, genai.NewContentFromText("go", genai.RoleUser))
	if err != nil {
		t.Fatalf("runAgent failed: %v", err)
	}
	if got := exec.callCount(); got != 1 {
		t.Fatalf("ExecuteCode called %d times, want 1 (partial chunk must be ignored)", got)
	}
	if len(events) != 4 {
		t.Fatalf("got %d events (1 partial + code + result + final), want 4", len(events))
	}
	if !events[0].Partial {
		t.Fatalf("event 0 expected Partial=true")
	}
}

func TestCodeExecution_UnsafeLocalEndToEnd(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skipf("python3 not available in PATH: %v", err)
	}

	localExec, err := codeexecution.NewUnsafeLocalCodeExecutor(codeexecution.UnsafeLocalConfig{
		Timeout: 5 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewUnsafeLocalCodeExecutor failed: %v", err)
	}

	m := &scriptedModel{
		name: "test-model",
		responses: []*model.LLMResponse{
			{Content: genai.NewContentFromText("Computing:\n```python\nprint(6 * 7)\n```", genai.RoleModel)},
			{Content: genai.NewContentFromText("6 * 7 equals 42.", genai.RoleModel)},
		},
	}

	a, err := llmagent.New(llmagent.Config{
		Name:         "local_coder",
		Model:        m,
		CodeExecutor: localExec,
	})
	if err != nil {
		t.Fatalf("llmagent.New failed: %v", err)
	}

	events, _, _, err := runAgent(t, a, nil, genai.NewContentFromText("Compute 6*7", genai.RoleUser))
	if err != nil {
		t.Fatalf("runAgent failed: %v", err)
	}
	if len(events) != 3 {
		t.Fatalf("got %d events, want 3", len(events))
	}
	if events[1].Content.Parts[0].CodeExecutionResult.Outcome != genai.OutcomeOK ||
		events[1].Content.Parts[0].CodeExecutionResult.Output != "42\n" {
		t.Fatalf("unexpected execution result: %#v", events[1].Content.Parts[0].CodeExecutionResult)
	}
	if events[2].Content.Parts[0].Text != "6 * 7 equals 42." {
		t.Fatalf("final text = %q, want %q", events[2].Content.Parts[0].Text, "6 * 7 equals 42.")
	}
}

type streamingScriptedModel struct {
	name  string
	mu    sync.Mutex
	turns [][]*model.LLMResponse
	idx   int
}

func (m *streamingScriptedModel) Name() string                     { return m.name }
func (m *streamingScriptedModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *streamingScriptedModel) GenerateContent(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	m.mu.Lock()
	var resps []*model.LLMResponse
	if m.idx < len(m.turns) {
		resps = m.turns[m.idx]
	}
	m.idx++
	m.mu.Unlock()
	return func(yield func(*model.LLMResponse, error) bool) {
		for _, r := range resps {
			if !yield(r, nil) {
				return
			}
		}
	}
}
