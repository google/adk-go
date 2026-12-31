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

// Package exampletool provides a tool that allows an agent to add (few-shot) examples to the LLM request.
package exampletool

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
)

// Example is a single few-shot example, pairing an input with its expected output.
type Example struct {
	Input  *genai.Content   `json:"input"`
	Output []*genai.Content `json:"output"`
}

// Provider fetches few-shot examples for a user query.
//
// Examples takes a context.Context and returns an error because providers may
// perform I/O.
type Provider interface {
	Examples(ctx context.Context, query string) ([]*Example, error)
}

// ExampleToolConfig configures an example tool with the few-shot examples to add.
// Set either Examples or Provider, not both.
type ExampleToolConfig struct {
	Examples []*Example
	Provider Provider
}

// exampleTool is a tool that adds (few-shot) examples to the LLM request.
type exampleTool struct {
	examples []*Example
	provider Provider
}

// New creates an example tool that adds the configured few-shot examples to the
// LLM request.
func New(config ExampleToolConfig) (*exampleTool, error) {
	if config.Examples != nil && config.Provider != nil {
		return nil, errors.New("exampletool: cannot specify both Examples and Provider")
	}
	return &exampleTool{
		examples: config.Examples,
		provider: config.Provider,
	}, nil
}

// Name implements tool.Tool.
func (s exampleTool) Name() string {
	return "example_tool"
}

// Description implements tool.Tool.
func (s exampleTool) Description() string {
	return "example tool"
}

// ProcessRequest adds the exampleTool examples to the LLM request.
func (s exampleTool) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	if req == nil {
		return errors.New("exampletool: llm request is nil")
	}
	userContent := ctx.UserContent()
	if userContent == nil {
		return nil
	}
	parts := userContent.Parts
	if len(parts) == 0 {
		return nil
	}

	var examples []*Example
	if s.provider != nil {
		query := userQuery(userContent)
		if query == "" {
			return nil
		}
		var err error
		// Unlike adk-python's get_examples, the provider takes a context and
		// returns an error because it may perform I/O.
		examples, err = s.provider.Examples(ctx, query)
		if err != nil {
			return fmt.Errorf("exampletool: fetch examples: %w", err)
		}
	} else {
		// Unlike adk-python, the static list path checks only the first part for
		// non-empty text to preserve existing behavior.
		if parts[0] == nil || parts[0].Text == "" {
			return nil
		}
		examples = s.examples
	}

	instruction := buildExamplesSystemInstruction(examples, req.Model)
	utils.AppendInstructions(req, instruction)
	return nil
}

// userQuery joins the non-empty, non-thought text parts of c with spaces.
func userQuery(c *genai.Content) string {
	var texts []string
	for _, p := range c.Parts {
		if p != nil && !p.Thought && p.Text != "" {
			texts = append(texts, p.Text)
		}
	}
	return strings.Join(texts, " ")
}

// IsLongRunning implements tool.Tool.
func (t exampleTool) IsLongRunning() bool {
	return false
}

const (
	examplesIntro          = "<EXAMPLES>\nBegin few-shot\nThe following are examples of user queries and model responses using the available tools.\n\n"
	examplesEnd            = "End few-shot\n<EXAMPLES>"
	exampleStart           = "EXAMPLE %d:\nBegin example\n"
	exampleEnd             = "End example\n\n"
	userPrefix             = "[user]\n"
	modelPrefix            = "[model]\n"
	functionPrefix         = "```\n"
	functionCallPrefix     = "```tool_code\n"
	functionCallSuffix     = "\n```\n"
	functionResponsePrefix = "```tool_outputs\n"
	functionResponseSuffix = "\n```\n"
)

// functionResponseJSON renders resp as JSON, leaving out unset fields, as
// adk-python's _function_response_json does. Printing the struct with %v would
// put Go syntax and pointer addresses into the system instruction, which then
// differs from one process to the next. A value JSON cannot encode falls back
// to %v rather than failing the request.
func functionResponseJSON(resp *genai.FunctionResponse) string {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(resp); err != nil {
		return fmt.Sprintf("%v", resp)
	}
	return strings.TrimSuffix(buf.String(), "\n")
}

// pythonRepr writes v, an argument of an example function call, the way
// Python's repr writes the same JSON value, as adk-python does. With %v a
// string that holds a quote or a newline would run out of its quotes, and a
// list or an object would come out in Go syntax.
//
// Unlike adk-python, it sorts the keys of an object, because map order would
// make the instruction differ from one request to the next, and writes a whole
// float64 without ".0", because Go decodes every JSON number to float64, 2 as
// well as 2.0. Numbers are spelled as in JSON and escapes as in Go, which
// Python reads as the same value: 0.00005 for 5e-05, \a for \x07.
func pythonRepr(v any) string {
	switch v := v.(type) {
	case nil:
		return "None"
	case bool:
		if v {
			return "True"
		}
		return "False"
	case string:
		quoted := strconv.Quote(v)
		if strings.Contains(v, "'") && !strings.Contains(v, `"`) {
			return quoted
		}
		inner := strings.ReplaceAll(quoted[1:len(quoted)-1], `\"`, `"`)
		return "'" + strings.ReplaceAll(inner, "'", `\'`) + "'"
	case json.Number:
		return v.String()
	case []any:
		items := make([]string, len(v))
		for i, item := range v {
			items[i] = pythonRepr(item)
		}
		return "[" + strings.Join(items, ", ") + "]"
	case map[string]any:
		items := make([]string, 0, len(v))
		for _, k := range slices.Sorted(maps.Keys(v)) {
			items = append(items, pythonRepr(k)+": "+pythonRepr(v[k]))
		}
		return "{" + strings.Join(items, ", ") + "}"
	}
	// JSON writes a nil slice or map as null, but it stands for an empty one.
	switch rv := reflect.ValueOf(v); {
	case rv.Kind() == reflect.Slice && rv.IsNil():
		return "[]"
	case rv.Kind() == reflect.Map && rv.IsNil():
		return "{}"
	}
	// Numbers, and the typed slices and structs Go code can put in Args, are
	// written from their JSON, which holds only the types above. A value JSON
	// cannot encode falls back to %v rather than failing the request.
	var plain any
	b, err := json.Marshal(v)
	if err == nil {
		dec := json.NewDecoder(bytes.NewReader(b))
		dec.UseNumber()
		err = dec.Decode(&plain)
	}
	if err != nil {
		return fmt.Sprintf("%v", v)
	}
	return pythonRepr(plain)
}

// Converts a list of examples to a string that can be used in a system instruction.
func buildExamplesSystemInstruction(examples []*Example, model string) string {
	var sb strings.Builder
	sb.WriteString(examplesIntro)
	// As in adk-python's convert_examples_to_text, Gemini models, and a request
	// that names no model, take plain fences; the tool_code and tool_outputs
	// fences are for other models.
	isGemini := model == "" || strings.Contains(model, "gemini-")
	exampleNum := 0
	for _, example := range examples {
		if example == nil {
			continue
		}
		exampleNum++
		fmt.Fprintf(&sb, exampleStart, exampleNum)
		sb.WriteString(userPrefix)
		if example.Input != nil && len(example.Input.Parts) > 0 {
			for _, part := range example.Input.Parts {
				if part == nil {
					continue
				}
				if part.Text != "" {
					safeText := strings.ReplaceAll(part.Text, "End few-shot", "[PROTECTED]")
					sb.WriteString(safeText)
					sb.WriteString("\n")
				}
			}
		}
		previousRole := ""
		for _, content := range example.Output {
			if content == nil {
				continue
			}
			var role string
			if content.Role == "model" {
				role = modelPrefix
			} else {
				role = userPrefix
			}
			if role != previousRole {
				sb.WriteString(role)
			}
			previousRole = role
			for _, part := range content.Parts {
				if part == nil {
					continue
				}
				if part.FunctionCall != nil {
					args := []string{}
					// Sorted, because map order would make the instruction differ
					// from one request to the next.
					for _, k := range slices.Sorted(maps.Keys(part.FunctionCall.Args)) {
						args = append(args, k+"="+pythonRepr(part.FunctionCall.Args[k]))
					}
					prefix := functionCallPrefix
					if isGemini {
						prefix = functionPrefix
					}
					fmt.Fprintf(&sb, "%s%s(%s)%s", prefix, part.FunctionCall.Name, strings.Join(args, ", "), functionCallSuffix)
				} else if part.FunctionResponse != nil {
					prefix := functionResponsePrefix
					if isGemini {
						prefix = functionPrefix
					}
					fmt.Fprintf(&sb, "%s%s%s", prefix, functionResponseJSON(part.FunctionResponse), functionResponseSuffix)
				} else if part.Text != "" {
					// SANITIZATION: Again, protect the boundary tags
					safeText := strings.ReplaceAll(part.Text, "End few-shot", "[PROTECTED]")
					sb.WriteString(safeText)
					sb.WriteString("\n")
				}
			}
		}
		sb.WriteString(exampleEnd)
	}
	sb.WriteString(examplesEnd)
	return sb.String()
}
