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

package llmagent_test

import (
	"context"
	"errors"
	"iter"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/codeexecutor"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// codeExecModel is a model.LLM double with a name set by the test, which
// the flow sends as the request's model name. It returns its responses in
// order, records every request, and fails once the responses run out.
type codeExecModel struct {
	name      string
	mu        sync.Mutex
	responses []*model.LLMResponse
	requests  []*model.LLMRequest
}

func newCodeExecModel(name string, responses ...*model.LLMResponse) *codeExecModel {
	return &codeExecModel{name: name, responses: responses}
}

func (m *codeExecModel) Name() string { return m.name }

func (m *codeExecModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *codeExecModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.mu.Lock()
		m.requests = append(m.requests, req)
		if len(m.responses) == 0 {
			m.mu.Unlock()
			yield(nil, errors.New("code exec model: no response left"))
			return
		}
		resp := m.responses[0]
		m.responses = m.responses[1:]
		m.mu.Unlock()
		yield(resp, nil)
	}
}

func (m *codeExecModel) recorded() []*model.LLMRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.requests
}

func stopText(text string) *model.LLMResponse {
	return &model.LLMResponse{
		Content:      genai.NewContentFromText(text, genai.RoleModel),
		FinishReason: genai.FinishReasonStop,
	}
}

// runCodeExecAgent runs cfg's agent once on a new in-memory session and
// returns the first error the run yields.
func runCodeExecAgent(t *testing.T, cfg llmagent.Config) error {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}
	ctx := t.Context()
	svc := session.InMemoryService()
	created, err := svc.Create(ctx, &session.CreateRequest{AppName: "test_app", UserID: "test_user"})
	if err != nil {
		t.Fatalf("session Create: %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "test_app", Agent: a, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	for _, err := range r.Run(ctx, "test_user", created.Session.ID(), genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			return err
		}
	}
	return nil
}

// embeddingBuiltIn is a user type that embeds *codeexecutor.BuiltInExecutor
// to override its settings.
type embeddingBuiltIn struct {
	*codeexecutor.BuiltInExecutor
}

// localExecutor is a CodeExecutor that is not a codeexecutor.BuiltIn.
type localExecutor struct{}

func (localExecutor) Settings() codeexecutor.Settings { return codeexecutor.DefaultSettings() }

func (localExecutor) ExecuteCode(context.Context, agent.InvocationContext, *codeexecutor.Input) (*codeexecutor.Result, error) {
	return &codeexecutor.Result{Stdout: "ran"}, nil
}

func newTestFuncTool(t *testing.T) tool.Tool {
	t.Helper()
	type args struct {
		X string `json:"x"`
	}
	ft, err := functiontool.New(functiontool.Config{Name: "test_func", Description: "a test function"},
		func(agent.Context, args) (map[string]any, error) { return nil, nil })
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}
	return ft
}

func TestLLMAgent_BuiltInCodeExecutorAddsToolEntryWithoutEditingAgentConfig(t *testing.T) {
	tests := []struct {
		name     string
		executor codeexecutor.CodeExecutor
	}{
		{name: "built_in_executor", executor: codeexecutor.NewBuiltInExecutor()},
		{name: "struct_embedding_built_in_executor", executor: embeddingBuiltIn{codeexecutor.NewBuiltInExecutor()}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			llm := newCodeExecModel("gemini-2.5-flash", stopText("done"))
			// The spare capacity shows whether the processor appends into the
			// agent's own slice.
			agentCfg := &genai.GenerateContentConfig{Tools: make([]*genai.Tool, 0, 4)}

			err := runCodeExecAgent(t, llmagent.Config{
				Name:                  "test_agent",
				Model:                 llm,
				GenerateContentConfig: agentCfg,
				Tools:                 []tool.Tool{newTestFuncTool(t)},
				CodeExecutor:          tc.executor,
			})
			if err != nil {
				t.Fatalf("run error: %v", err)
			}

			reqs := llm.recorded()
			if len(reqs) != 1 {
				t.Fatalf("model calls = %d, want 1", len(reqs))
			}
			var gotEntries []string
			for _, tl := range reqs[0].Config.Tools {
				switch {
				case tl.CodeExecution != nil && len(tl.FunctionDeclarations) == 0:
					gotEntries = append(gotEntries, "code_execution")
				case tl.CodeExecution == nil && len(tl.FunctionDeclarations) > 0:
					for _, fd := range tl.FunctionDeclarations {
						gotEntries = append(gotEntries, "function:"+fd.Name)
					}
				default:
					t.Errorf("request tool entry = %+v, want either code execution or declarations", tl)
				}
			}
			if diff := cmp.Diff([]string{"code_execution", "function:test_func"}, gotEntries); diff != "" {
				t.Errorf("request tool entries mismatch (-want +got):\n%s", diff)
			}
			if len(agentCfg.Tools) != 0 {
				t.Errorf("agent GenerateContentConfig.Tools length after run = %d, want 0", len(agentCfg.Tools))
			}
			for i, tl := range agentCfg.Tools[:cap(agentCfg.Tools)] {
				if tl != nil {
					t.Errorf("agent GenerateContentConfig.Tools spare slot %d after run = %+v, want nil", i, tl)
				}
			}
		})
	}
}

func TestLLMAgent_BuiltInCodeExecutorRefusesNonGeminiModel(t *testing.T) {
	tests := []struct {
		name    string
		model   string
		wantErr string
	}{
		{
			name:    "other_vendor",
			model:   "claude-3-sonnet",
			wantErr: "Gemini code execution tool is not supported for model claude-3-sonnet",
		},
		{
			name:    "upper_case_gemini",
			model:   "Gemini-2.5-flash",
			wantErr: "Gemini code execution tool is not supported for model Gemini-2.5-flash",
		},
		{
			name:    "empty",
			model:   "",
			wantErr: "Gemini code execution tool is not supported for model ",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			llm := newCodeExecModel(tc.model, stopText("done"))

			err := runCodeExecAgent(t, llmagent.Config{
				Name:         "test_agent",
				Model:        llm,
				CodeExecutor: codeexecutor.NewBuiltInExecutor(),
			})

			if err == nil || err.Error() != tc.wantErr {
				t.Errorf("run error = %v, want %q", err, tc.wantErr)
			}
			if got := len(llm.recorded()); got != 0 {
				t.Errorf("model calls = %d, want 0", got)
			}
		})
	}
}

func TestLLMAgent_NonBuiltInOrNilCodeExecutorLeavesRequestTools(t *testing.T) {
	tests := []struct {
		name     string
		executor codeexecutor.CodeExecutor
	}{
		{name: "nil_executor", executor: nil},
		{name: "executor_that_is_not_built_in", executor: localExecutor{}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			llm := newCodeExecModel("claude-3-sonnet", stopText("done"))

			err := runCodeExecAgent(t, llmagent.Config{
				Name:         "test_agent",
				Model:        llm,
				CodeExecutor: tc.executor,
			})
			if err != nil {
				t.Fatalf("run error: %v", err)
			}

			reqs := llm.recorded()
			if len(reqs) != 1 {
				t.Fatalf("model calls = %d, want 1", len(reqs))
			}
			if got := reqs[0].Config.Tools; len(got) != 0 {
				t.Errorf("request tools = %+v, want none", got)
			}
		})
	}
}
