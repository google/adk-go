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

// Package codeexecution defines the CodeExecutor interface and built-in
// implementations that let LLM agents execute generated code blocks and feed
// the execution results back into the model loop.
package codeexecution

import (
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
)

const (
	// DefaultErrorRetryAttempts is the default maximum number of consecutive
	// failed code executions allowed in a single invocation.
	DefaultErrorRetryAttempts = 2

	// DefaultTimeout is the default maximum duration for a single local code
	// execution.
	DefaultTimeout = 60 * time.Second
)

// Delimiter defines the opening and closing markers of a fenced code or
// execution-result block.
type Delimiter struct {
	Start string
	End   string
}

// DefaultCodeBlockDelimiters returns the default fenced code block delimiters
// extracted from model text responses, matching adk-python's defaults.
func DefaultCodeBlockDelimiters() []Delimiter {
	return []Delimiter{
		{Start: "```tool_code\n", End: "\n```"},
		{Start: "```python\n", End: "\n```"},
	}
}

// DefaultExecutionResultDelimiters returns the default delimiters used when
// converting CodeExecutionResult parts back into plain text for models that do
// not natively consume them.
func DefaultExecutionResultDelimiters() Delimiter {
	return Delimiter{Start: "```tool_output\n", End: "\n```"}
}

// File represents an input file provided to code execution or an output file
// produced by it.
type File struct {
	// Name is the file name (for example, "data.csv" or "chart.png").
	Name string `json:"name"`
	// Content holds the raw file bytes.
	Content []byte `json:"content"`
	// MIMEType is the MIME type of the file (for example, "text/csv").
	MIMEType string `json:"mimeType"`
}

// CodeExecutionInput contains the inputs for a single code execution call.
type CodeExecutionInput struct {
	// Code is the source code to execute.
	Code string
	// InputFiles are files made available to the code during execution.
	InputFiles []*File
	// ExecutionID identifies a stateful execution environment across turns.
	// Empty for stateless execution.
	ExecutionID string
}

// CodeExecutionResult contains the outputs from a single code execution call.
type CodeExecutionResult struct {
	// Stdout is the standard output produced by the execution.
	Stdout string
	// Stderr is the standard error produced by the execution.
	// A non-empty Stderr signals a failed execution to the LLM flow.
	Stderr string
	// OutputFiles are files produced by the execution.
	OutputFiles []*File
}

// Config holds standard behavior settings shared by [CodeExecutor]
// implementations.
type Config struct {
	// OptimizeDataFile enables extracting supported inline data files from
	// incoming messages into session artifacts so generated code can read them
	// via InputFiles rather than embedding raw file contents in the prompt.
	OptimizeDataFile bool

	// Stateful reports whether the executor maintains state across turns within
	// a session using ExecutionID.
	Stateful bool

	// ErrorRetryAttempts is the maximum number of consecutive failed code
	// executions allowed per invocation before the flow stops retrying.
	// Negative values are treated as 0.
	ErrorRetryAttempts int

	// CodeBlockDelimiters lists the fenced code block delimiters extracted from
	// model text responses. If empty, [DefaultCodeBlockDelimiters] is used.
	CodeBlockDelimiters []Delimiter

	// ExecutionResultDelimiters wraps execution output when converted into text
	// parts for models that do not natively accept CodeExecutionResult parts.
	// If both Start and End are empty, [DefaultExecutionResultDelimiters] is used.
	ExecutionResultDelimiters Delimiter
}

// DefaultConfig returns a [Config] populated with ADK's default retry limit
// and block delimiters.
func DefaultConfig() Config {
	return Config{
		ErrorRetryAttempts:        DefaultErrorRetryAttempts,
		CodeBlockDelimiters:       DefaultCodeBlockDelimiters(),
		ExecutionResultDelimiters: DefaultExecutionResultDelimiters(),
	}
}

// CodeExecutor executes code blocks emitted by an LLM agent and returns the
// execution output to be fed back into the agent loop.
type CodeExecutor interface {
	// ExecuteCode runs input.Code and returns its captured output and files.
	ExecuteCode(ctx agent.InvocationContext, input *CodeExecutionInput) (*CodeExecutionResult, error)
	// Config returns the executor's behavioral configuration.
	Config() Config
}

// RequestProcessor is an optional interface implemented by [CodeExecutor]
// implementations that configure the outgoing [model.LLMRequest] directly
// (for example, [BuiltInCodeExecutor] attaching Gemini's native code execution
// tool).
type RequestProcessor interface {
	ProcessCodeExecutionRequest(ctx agent.InvocationContext, req *model.LLMRequest) error
}
