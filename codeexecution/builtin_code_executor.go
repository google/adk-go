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
	"fmt"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/model"
)

// BuiltInCodeExecutor enables Gemini's model-side code execution tool on the
// outgoing LLM request. Execution is performed by the Gemini backend rather
// than locally; it requires a Gemini 2.0 or newer model.
type BuiltInCodeExecutor struct {
	cfg Config
}

var (
	_ CodeExecutor     = (*BuiltInCodeExecutor)(nil)
	_ RequestProcessor = (*BuiltInCodeExecutor)(nil)
)

// NewBuiltInCodeExecutor returns a [BuiltInCodeExecutor] configured with ADK's
// default code execution settings.
func NewBuiltInCodeExecutor() *BuiltInCodeExecutor {
	return &BuiltInCodeExecutor{
		cfg: DefaultConfig(),
	}
}

// Config returns the executor's configuration.
func (e *BuiltInCodeExecutor) Config() Config {
	return Config{
		OptimizeDataFile:          e.cfg.OptimizeDataFile,
		Stateful:                  e.cfg.Stateful,
		ErrorRetryAttempts:        e.cfg.ErrorRetryAttempts,
		CodeBlockDelimiters:       append([]Delimiter(nil), e.cfg.CodeBlockDelimiters...),
		ExecutionResultDelimiters: e.cfg.ExecutionResultDelimiters,
	}
}

// ExecuteCode is a no-op for [BuiltInCodeExecutor] because Gemini executes code
// server-side as part of generation.
func (e *BuiltInCodeExecutor) ExecuteCode(_ agent.InvocationContext, _ *CodeExecutionInput) (*CodeExecutionResult, error) {
	return &CodeExecutionResult{}, nil
}

// ProcessCodeExecutionRequest validates that req targets a Gemini 2.0 or newer
// model and attaches Gemini's native code execution tool if it is not already
// present on req.Config.Tools.
func (e *BuiltInCodeExecutor) ProcessCodeExecutionRequest(_ agent.InvocationContext, req *model.LLMRequest) error {
	if req == nil {
		return fmt.Errorf("codeexecution: LLMRequest must not be nil")
	}
	if !googlellm.IsGemini2OrAbove(req.Model) {
		return fmt.Errorf("codeexecution: Gemini code execution tool is not supported for model %q; Gemini 2.0 or newer is required", req.Model)
	}
	if req.Config == nil {
		req.Config = &genai.GenerateContentConfig{}
	}
	for _, t := range req.Config.Tools {
		if t != nil && t.CodeExecution != nil {
			return nil
		}
	}
	req.Config.Tools = append(req.Config.Tools, &genai.Tool{
		CodeExecution: &genai.ToolCodeExecution{},
	})
	return nil
}
