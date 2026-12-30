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

package tool

import (
	"iter"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
)

// FunctionTool is a tool executed locally in response to a model function call.
// Run receives the function call's arguments as a map[string]any. The agent uses
// the result to build a function response and runs tool callbacks to handle errors.
//
// Declaration describes the function to the model. A nil declaration keeps the
// tool callable without advertising it to the model when the tool is registered.
// Tools supplied to an LLM agent implement [RequestProcessor] for registration.
type FunctionTool interface {
	Tool
	Declaration() *genai.FunctionDeclaration
	Run(ctx agent.Context, args any) (result map[string]any, err error)
}

// StreamingFunctionTool is a tool that yields text chunks in response to a
// model function call. RunStream receives the arguments as a map[string]any.
// In live sessions, chunks are sent as they arrive; otherwise, they are joined
// into the function response's "result" field. Streaming execution takes
// precedence when a tool implements both StreamingFunctionTool and [FunctionTool].
//
// Tools supplied to an LLM agent implement [RequestProcessor] for registration.
type StreamingFunctionTool interface {
	Tool
	Declaration() *genai.FunctionDeclaration
	RunStream(ctx agent.Context, args any) iter.Seq2[string, error]
}

// RequestProcessor customizes a model request before it is sent. An LLM agent
// calls ProcessRequest for each tool and for toolsets that implement it.
// To make a callable tool available for a request, use
// [google.golang.org/adk/v2/tool/toolutils.PackTool] to register it and add its
// declaration when it provides one.
type RequestProcessor interface {
	ProcessRequest(ctx agent.Context, req *model.LLMRequest) error
}

// ResponseDeferrer lets a custom Go tool delegate its function response to an
// external producer. When DefersResponse returns true and the result is nil
// after tool callbacks, the agent skips emitting an immediate function response.
type ResponseDeferrer interface {
	DefersResponse() bool
}

// SkipSummarizationResultDisplayer opts a tool into displaying result text when
// the tool call's actions set SkipSummarization. If the method returns true,
// the agent adds any text it can extract from the result to the final function
// response event.
type SkipSummarizationResultDisplayer interface {
	DisplayResultOnSkipSummarization() bool
}
