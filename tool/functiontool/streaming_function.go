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

package functiontool

import (
	"fmt"
	"iter"
	"reflect"
	"runtime/debug"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/telemetry/tooltype"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/internal/typeutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolutils"
)

// StreamingFunc represents a Go function that streams results.
type StreamingFunc[TArgs any] func(agent.Context, TArgs) iter.Seq2[string, error]

// NewStreaming creates a new streaming tool.
func NewStreaming[TArgs any](cfg Config, handler StreamingFunc[TArgs]) (tool.Tool, error) {
	var zeroArgs TArgs
	argsType := reflect.TypeOf(zeroArgs)
	for argsType != nil && argsType.Kind() == reflect.Pointer {
		argsType = argsType.Elem()
	}
	if argsType == nil || (argsType.Kind() != reflect.Struct && argsType.Kind() != reflect.Map) {
		return nil, fmt.Errorf("input must be a struct or a map or a pointer to those types, but received: %v: %w", argsType, ErrInvalidArgument)
	}

	ischema, err := resolvedSchema[TArgs](cfg.InputSchema)
	if err != nil {
		return nil, fmt.Errorf("failed to infer input schema: %w", err)
	}

	var confirmWrapper func(TArgs) bool

	if cfg.RequireConfirmationProvider != nil {
		fn, ok := cfg.RequireConfirmationProvider.(func(TArgs) bool)
		if !ok {
			return nil, fmt.Errorf("error RequireConfirmationProvider must be a function with signature func(%T) bool", *new(TArgs))
		}
		confirmWrapper = fn
	}

	return &streamingFunctionTool[TArgs]{
		cfg:                         cfg,
		inputSchema:                 ischema,
		handler:                     handler,
		requireConfirmation:         cfg.RequireConfirmation,
		requireConfirmationProvider: confirmWrapper,
	}, nil
}

// streamingFunctionTool wraps a Go function that streams results.
type streamingFunctionTool[TArgs any] struct {
	cfg Config

	// A JSON Schema object defining the expected parameters for the tool.
	inputSchema *jsonschema.Resolved

	// handler is the Go function.
	handler StreamingFunc[TArgs]

	requireConfirmation bool

	requireConfirmationProvider func(TArgs) bool
}

// Description implements tool.Tool.
func (f *streamingFunctionTool[TArgs]) Description() string {
	return f.cfg.Description
}

// Name implements tool.Tool.
func (f *streamingFunctionTool[TArgs]) Name() string {
	return f.cfg.Name
}

// IsLongRunning implements tool.Tool.
func (f *streamingFunctionTool[TArgs]) IsLongRunning() bool {
	return f.cfg.IsLongRunning
}

var _ tooltype.Reporter = (*streamingFunctionTool[struct{}])(nil)

// GenAIToolType reports the tool's semantic convention type.
func (*streamingFunctionTool[TArgs]) GenAIToolType() tooltype.Type {
	return tooltype.Function
}

// ProcessRequest packs the function tool's declaration into the LLM request.
func (f *streamingFunctionTool[TArgs]) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	return toolutils.PackTool(req, f)
}

// Declaration implements toolinternal.StreamingFunctionTool.
func (f *streamingFunctionTool[TArgs]) Declaration() *genai.FunctionDeclaration {
	decl := &genai.FunctionDeclaration{
		Name:        f.Name(),
		Description: f.Description(),
	}
	if f.inputSchema != nil {
		decl.ParametersJsonSchema = f.inputSchema.Schema()
	}

	if f.cfg.IsLongRunning {
		instruction := "NOTE: This is a long-running operation. Do not call this tool again if it has already returned some intermediate or pending status."
		if decl.Description != "" {
			decl.Description += "\n\n" + instruction
		} else {
			decl.Description = instruction
		}
	}

	return decl
}

// PrepareStream validates args and runs the confirmation gate synchronously
// against ctx, returning a starter that invokes the streaming handler with
// the background execution context if the call is allowed to proceed.
func (f *streamingFunctionTool[TArgs]) PrepareStream(ctx agent.Context, args any) (func(agent.Context) iter.Seq2[string, error], error) {
	m, ok := args.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("unexpected args type, got: %T", args)
	}
	input, err := typeutil.ConvertToWithJSONSchema[map[string]any, TArgs](m, f.inputSchema)
	if err != nil {
		return nil, err
	}

	if confirmation := ctx.ToolConfirmation(); confirmation != nil {
		if !confirmation.Confirmed {
			return nil, fmt.Errorf("error tool %q %w", f.Name(), tool.ErrConfirmationRejected)
		}
	} else {
		requireConfirmation := f.requireConfirmation

		if f.requireConfirmationProvider != nil {
			requireConfirmation = f.requireConfirmationProvider(input)
		}

		if requireConfirmation {
			err := ctx.RequestConfirmation(
				fmt.Sprintf("Please approve or reject the tool call %s() by responding with a FunctionResponse with an expected ToolConfirmation payload.",
					f.Name()), nil)
			if err != nil {
				return nil, err
			}
			ctx.Actions().SkipSummarization = true
			return nil, fmt.Errorf("error tool %q %w", f.Name(), tool.ErrConfirmationRequired)
		}
	}

	return func(runCtx agent.Context) iter.Seq2[string, error] {
		return runStreamWithPanicRecovery(f.Name(), func(yield func(string, error) bool) {
			for res, err := range f.handler(runCtx, input) {
				if !yield(res, err) {
					return
				}
			}
		})
	}, nil
}

// RunStream executes the tool with the provided context and yields events.
func (f *streamingFunctionTool[TArgs]) RunStream(ctx agent.Context, args any) iter.Seq2[string, error] {
	return runStreamWithPanicRecovery(f.Name(), func(yield func(string, error) bool) {
		start, err := f.PrepareStream(ctx, args)
		if err != nil {
			yield("", err)
			return
		}
		for res, err := range start(ctx) {
			if !yield(res, err) {
				return
			}
		}
	})
}

func runStreamWithPanicRecovery(toolName string, run func(yield func(string, error) bool)) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		// Consumer panics must propagate, and a stopped consumer cannot receive errors.
		canYield := true
		callerYield := yield
		yield = func(result string, err error) bool {
			canYield = false
			canYield = callerYield(result, err)
			return canYield
		}
		defer func() {
			if r := recover(); r != nil {
				if !canYield {
					panic(r)
				}
				yield("", toolinternal.NewPanicError(toolName, r, debug.Stack()))
			}
		}()
		run(yield)
	}
}
