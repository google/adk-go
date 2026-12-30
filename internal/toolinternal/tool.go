// Copyright 2025 Google LLC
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

// Package tool defines internal-only interfaces and logic for tools.
package toolinternal

import (
	"errors"
	"fmt"
	"iter"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
)

type FunctionTool interface {
	tool.Tool
	Declaration() *genai.FunctionDeclaration
	Run(ctx agent.Context, args any) (result map[string]any, err error)
}

type StreamingFunctionTool interface {
	tool.Tool
	Declaration() *genai.FunctionDeclaration
	RunStream(ctx agent.Context, args any) iter.Seq2[string, error]
}

type RequestProcessor interface {
	ProcessRequest(ctx agent.Context, req *model.LLMRequest) error
}

// ResponseDeferrer allows to skip generation of the FR by the tool.
// Used in the cases when FR is generated externally (e.g. TaskAgentTool)
type ResponseDeferrer interface {
	DefersResponse() bool
}

// SkipSummarizationResultDisplayer is implemented by tools whose result
// should still be shown to the user as text when SkipSummarization causes
// the agent loop to end on their function response event.
//
// SkipSummarization is set for two opposite reasons: agenttool sets it
// because the sub-agent already produced the final answer, which is meant to
// be seen; other tools (UI/widget tools, pending-confirmation flows) set it
// to suppress an internal acknowledgement that was never meant to be shown.
// Only tools that implement this interface, with DisplayResultOnSkipSummarization
// returning true, get their result surfaced as a visible text part.
type SkipSummarizationResultDisplayer interface {
	DisplayResultOnSkipSummarization() bool
}

// PanicError is a panic recovered from a tool's handler, from a callback that
// ran for a call of the tool, or from a plugin's lifecycle callback, which has
// no tool behind it at all. Its message includes the panic value and the
// stack, so callbacks and plugins can record them, but the flow must not show
// it to the model, and neither must an error that leaves the process: use
// Redacted for those.
type PanicError struct {
	msg string
	// redacted is msg without the panic value and the stack.
	redacted string
	// toolPanic is whether the panic came from a tool's handler or from a
	// callback that ran for a call of the tool, which is when the error
	// matches tool.ErrPanicked.
	toolPanic bool
}

// NewPanicError returns the error for the value a tool named toolName panicked
// with, recovered at the stack given.
func NewPanicError(toolName string, value any, stack []byte) *PanicError {
	// Format the message now, so that every reader gets the same text even if
	// value changes later.
	return newPanicError(fmt.Sprintf("panic in tool %q", toolName), value, stack, true)
}

// NewCallbackPanicError returns the error for the value a callback panicked
// with while it ran for a call of the tool named toolName, recovered at the
// stack given. callback is the kind of callback, such as "BeforeTool".
func NewCallbackPanicError(callback, toolName string, value any, stack []byte) *PanicError {
	return newPanicError(fmt.Sprintf("panic in %s callback of tool %q", callback, toolName), value, stack, true)
}

// newPanicError takes toolPanic explicitly so that every caller decides whether
// the panic matches tool.ErrPanicked.
func newPanicError(redacted string, value any, stack []byte, toolPanic bool) *PanicError {
	return &PanicError{msg: fmt.Sprintf("%s: %v\nstack: %s", redacted, value, stack), redacted: redacted, toolPanic: toolPanic}
}

// NewPluginPanicError returns the error for the value a plugin's callback
// panicked with, recovered at the stack given. callback is the kind of
// callback, such as "BeforeRunCallback".
//
// A plugin's callback is not tied to one tool, so the message names the plugin
// instead. It is still a *PanicError, because a plugin runs for a sub-agent
// call as well: agenttool starts its sub-runner with the parent's plugins, so
// the error reaches the parent's flow as a tool error, and ModelErrorText has
// to recognize it there.
func NewPluginPanicError(pluginName, callback string, value any, stack []byte) *PanicError {
	return newPanicError(fmt.Sprintf("plugin %q panicked in %s", pluginName, callback), value, stack)
}

func (e *PanicError) Error() string { return e.msg }

// Is reports whether target is tool.ErrPanicked and the panic came from a
// tool's handler or from a callback that ran for a call of the tool, so that
// errors.Is(err, tool.ErrPanicked) recognizes it however deeply err is wrapped.
func (e *PanicError) Is(target error) bool {
	return e != nil && e.toolPanic && target == tool.ErrPanicked
}

// Redacted returns the error for the same panic with a message that carries
// neither the panic value nor the stack, for an error that leaves the process,
// such as a workflow run error. It is still a *PanicError, so ModelErrorText
// still recognizes the panic.
func (e *PanicError) Redacted() *PanicError {
	return &PanicError{msg: e.redacted, redacted: e.redacted, toolPanic: e.toolPanic}
}

// ModelErrorText is the text a failed call of the tool named toolName may show
// the model, and whether err turned out to be a recovered panic. A recovered
// panic becomes a generic message, because its own text carries the panic
// value and the goroutine stack; that holds however deeply it is wrapped,
// since an error on its way out of a tool is wrapped more than once. Any other
// error keeps its text, because returning an error is how a Go tool tells the
// model what went wrong.
//
// Call this wherever a tool error becomes a function response. err must not be
// nil.
func ModelErrorText(toolName string, err error) (text string, panicked bool) {
	if _, ok := errors.AsType[*PanicError](err); ok {
		return fmt.Sprintf("Invoking `%s()` failed with an internal error.", toolName), true
	}
	return err.Error(), false
}
