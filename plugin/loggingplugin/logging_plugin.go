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

// Package loggingplugin provides a plugin that logs key invocation events
// (user messages, agent and model activity, tool calls, and errors) to the
// console for terminal-based debugging.
package loggingplugin

import (
	"fmt"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/telemetry/tokenusage"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

// New creates an instance of the logging plugin.
//
// This plugin helps print all critical events in the console. It is not a
// replacement of existing logging in ADK. It rather helps terminal based
// debugging by showing all logs in the console, and serves as a simple demo for
// everyone to leverage when developing new plugins.
//
// This plugin helps users track the invocation status by logging:
// - User messages and invocation context
// - Agent execution flow
// - LLM requests and responses
// - Tool calls with arguments and results
// - Events and final responses
// - Errors during model and tool execution
func New(name string) (*plugin.Plugin, error) {
	if name == "" {
		name = "logging_plugin"
	}
	p := &loggingPlugin{name: name}
	return plugin.New(plugin.Config{
		Name:                  name,
		OnUserMessageCallback: p.onUserMessage,
		BeforeRunCallback:     p.beforeRun,
		OnEventCallback:       p.onEvent,
		AfterRunCallback:      p.afterRun,
		OnRunErrorCallback:    p.onRunError,
		BeforeAgentCallback:   p.beforeAgent,
		AfterAgentCallback:    p.afterAgent,
		BeforeModelCallback:   p.beforeModel,
		AfterModelCallback:    p.afterModel,
		OnModelErrorCallback:  p.onModelError,
		BeforeToolCallback:    p.beforeTool,
		AfterToolCallback:     p.afterTool,
		OnToolErrorCallback:   p.onToolError,
	})
}

// MustNew is like New but panics if there is an error.
func MustNew(name string) *plugin.Plugin {
	p, err := New(name)
	if err != nil {
		panic(err)
	}
	return p
}

type loggingPlugin struct {
	name string
}

func (p *loggingPlugin) log(msg string) {
	// ANSI color codes: \033[90m for grey, \033[0m to reset
	fmt.Printf("\033[90m[%s] %s\033[0m\n", p.name, msg)
}

func (p *loggingPlugin) formatContent(content *genai.Content, maxLength int) string {
	if content == nil {
		return "None"
	}

	var parts []string
	for _, part := range content.Parts {
		if part == nil {
			continue
		}
		if part.Text != "" {
			text := strings.TrimSpace(part.Text)
			if cut, ok := truncate(text, maxLength); ok {
				text = cut + "..."
			}
			parts = append(parts, fmt.Sprintf("text: '%s'", text))
		} else if part.FunctionCall != nil {
			parts = append(parts, fmt.Sprintf("function_call: %s", part.FunctionCall.Name))
		} else if part.FunctionResponse != nil {
			parts = append(parts, fmt.Sprintf("function_response: %s", part.FunctionResponse.Name))
		} else if part.CodeExecutionResult != nil {
			parts = append(parts, "code_execution_result")
		} else {
			parts = append(parts, "other_part")
		}
	}
	if len(parts) == 0 {
		return "None"
	}
	return strings.Join(parts, " | ")
}

// truncate cuts s to its first maxRunes characters, as adk-python's
// text[:max_length] does, so that a cut never splits a multi-byte UTF-8
// character. It reports whether s was shortened.
func truncate(s string, maxRunes int) (string, bool) {
	n := 0
	for i := range s {
		if n == maxRunes {
			return s[:i], true
		}
		n++
	}
	return s, false
}

func (p *loggingPlugin) formatArgs(args map[string]any, maxLength int) string {
	if len(args) == 0 {
		return "{}"
	}
	formatted := fmt.Sprintf("%v", args)
	if cut, ok := truncate(formatted, maxLength); ok {
		formatted = cut + "...}"
	}
	return formatted
}

func (p *loggingPlugin) onUserMessage(ctx agent.InvocationContext, userMessage *genai.Content) (*genai.Content, error) {
	p.log("🚀 USER MESSAGE RECEIVED")
	p.log(fmt.Sprintf("   Invocation ID: %s", ctx.InvocationID()))
	p.log(fmt.Sprintf("   Session ID: %s", ctx.Session().ID()))
	p.log(fmt.Sprintf("   User ID: %s", ctx.Session().UserID()))
	p.log(fmt.Sprintf("   App Name: %s", ctx.Session().AppName()))
	agentName := "Unknown"
	if ctx.Agent() != nil {
		agentName = ctx.Agent().Name()
	}
	p.log(fmt.Sprintf("   Root Agent: %s", agentName))
	p.log(fmt.Sprintf("   User Content: %s", p.formatContent(userMessage, 200)))
	if ctx.Branch() != "" {
		p.log(fmt.Sprintf("   Branch: %s", ctx.Branch()))
	}
	return nil, nil
}

func (p *loggingPlugin) beforeRun(ctx agent.InvocationContext) (*genai.Content, error) {
	p.log("🏃 INVOCATION STARTING")
	p.log(fmt.Sprintf("   Invocation ID: %s", ctx.InvocationID()))
	agentName := "Unknown"
	if ctx.Agent() != nil {
		agentName = ctx.Agent().Name()
	}
	p.log(fmt.Sprintf("   Starting Agent: %s", agentName))
	return nil, nil
}

func (p *loggingPlugin) onEvent(ctx agent.InvocationContext, event *session.Event) (*session.Event, error) {
	p.log("📢 EVENT YIELDED")
	p.log(fmt.Sprintf("   Event ID: %s", event.ID))
	p.log(fmt.Sprintf("   Author: %s", event.Author))
	p.log(fmt.Sprintf("   Content: %s", p.formatContent(event.Content, 200)))
	p.log(fmt.Sprintf("   Final Response: %v", event.IsFinalResponse()))

	var funcCalls []string
	var funcResponses []string

	for fc := range event.FunctionCalls() {
		funcCalls = append(funcCalls, fc.Name)
	}
	for fr := range event.FunctionResponses() {
		funcResponses = append(funcResponses, fr.Name)
	}

	if len(funcCalls) > 0 {
		p.log(fmt.Sprintf("   Function Calls: %v", funcCalls))
	}
	if len(funcResponses) > 0 {
		p.log(fmt.Sprintf("   Function Responses: %v", funcResponses))
	}
	if len(event.LongRunningToolIDs) > 0 {
		p.log(fmt.Sprintf("   Long Running Tools: %v", event.LongRunningToolIDs))
	}

	return nil, nil
}

func (p *loggingPlugin) afterRun(ctx agent.InvocationContext) error {
	p.log("✅ INVOCATION COMPLETED")
	p.log(fmt.Sprintf("   Invocation ID: %s", ctx.InvocationID()))
	agentName := "Unknown"
	if ctx.Agent() != nil {
		agentName = ctx.Agent().Name()
	}
	p.log(fmt.Sprintf("   Final Agent: %s", agentName))
	return nil
}

func (p *loggingPlugin) onRunError(ctx agent.InvocationContext, err error) {
	p.log("❌ INVOCATION FAILED")
	p.log(fmt.Sprintf("   Invocation ID: %s", ctx.InvocationID()))
	p.log(fmt.Sprintf("   Error: %v", err))
}

func (p *loggingPlugin) beforeAgent(ctx agent.Context) (*genai.Content, error) {
	p.log("🤖 AGENT STARTING")
	p.log(fmt.Sprintf("   Agent Name: %s", ctx.AgentName()))
	p.log(fmt.Sprintf("   Invocation ID: %s", ctx.InvocationID()))
	if ctx.Branch() != "" {
		p.log(fmt.Sprintf("   Branch: %s", ctx.Branch()))
	}
	return nil, nil
}

func (p *loggingPlugin) afterAgent(ctx agent.Context) (*genai.Content, error) {
	p.log("🤖 AGENT COMPLETED")
	p.log(fmt.Sprintf("   Agent Name: %s", ctx.AgentName()))
	p.log(fmt.Sprintf("   Invocation ID: %s", ctx.InvocationID()))
	return nil, nil
}

func (p *loggingPlugin) beforeModel(ctx agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
	p.log("🧠 LLM REQUEST")
	modelName := "default"
	if req.Model != "" {
		modelName = req.Model
	}
	p.log(fmt.Sprintf("   Model: %s", modelName))
	p.log(fmt.Sprintf("   Agent: %s", ctx.AgentName()))

	if req.Config != nil && req.Config.SystemInstruction != nil && len(req.Config.SystemInstruction.Parts) > 0 {
		// Assuming SystemInstruction is a Content object with parts
		sysInstruction := ""
		for _, part := range req.Config.SystemInstruction.Parts {
			if part != nil {
				sysInstruction += part.Text
			}
		}
		if cut, ok := truncate(sysInstruction, 200); ok {
			sysInstruction = cut + "..."
		}
		p.log(fmt.Sprintf("   System Instruction: '%s'", sysInstruction))
	}

	if len(req.Tools) > 0 {
		var toolNames []string
		for name := range req.Tools {
			toolNames = append(toolNames, name)
		}
		p.log(fmt.Sprintf("   Available Tools: %v", toolNames))
	}

	return nil, nil
}

func (p *loggingPlugin) afterModel(ctx agent.Context, resp *model.LLMResponse, err error) (*model.LLMResponse, error) {
	p.log("🧠 LLM RESPONSE")
	p.log(fmt.Sprintf("   Agent: %s", ctx.AgentName()))

	// If error passed in, log it
	if err != nil {
		p.log(fmt.Sprintf("   ❌ ERROR - %v", err))
		return nil, nil // Return nil, nil to propagate original error
	}

	if resp != nil {
		if resp.ErrorCode != "" {
			p.log(fmt.Sprintf("   ❌ ERROR - Code: %s", resp.ErrorCode))
			p.log(fmt.Sprintf("   Error Message: %s", resp.ErrorMessage))
		} else {
			p.log(fmt.Sprintf("   Content: %s", p.formatContent(resp.Content, 200)))
			if resp.Partial {
				p.log(fmt.Sprintf("   Partial: %v", resp.Partial))
			}
			// TurnComplete is a boolean in Go model
			p.log(fmt.Sprintf("   Turn Complete: %v", resp.TurnComplete))
		}

		if resp.UsageMetadata != nil {
			// The same totals the client inference metrics report: input includes
			// the tool-use prompt tokens and output includes the reasoning tokens,
			// so a debug log reconciles with the trace (#3041).
			usage := tokenusage.FromResponses([]*model.LLMResponse{resp})
			p.log(fmt.Sprintf("   Token Usage - Input: %d, Output: %d", usage.Input, usage.Output))
		}
	}

	return nil, nil
}

func (p *loggingPlugin) onModelError(ctx agent.Context, req *model.LLMRequest, err error) (*model.LLMResponse, error) {
	p.log("🧠 LLM ERROR")
	p.log(fmt.Sprintf("   Agent: %s", ctx.AgentName()))
	p.log(fmt.Sprintf("   Error: %v", err))
	return nil, nil
}

func (p *loggingPlugin) beforeTool(ctx agent.Context, t tool.Tool, args map[string]any) (map[string]any, error) {
	p.log("🔧 TOOL STARTING")
	p.log(fmt.Sprintf("   Tool Name: %s", t.Name()))
	p.log(fmt.Sprintf("   Agent: %s", ctx.AgentName()))
	p.log(fmt.Sprintf("   Function Call ID: %s", ctx.FunctionCallID()))
	p.log(fmt.Sprintf("   Arguments: %s", p.formatArgs(args, 300)))
	return nil, nil
}

func (p *loggingPlugin) afterTool(ctx agent.Context, t tool.Tool, args, result map[string]any, err error) (map[string]any, error) {
	p.log("🔧 TOOL COMPLETED")
	p.log(fmt.Sprintf("   Tool Name: %s", t.Name()))
	p.log(fmt.Sprintf("   Agent: %s", ctx.AgentName()))
	p.log(fmt.Sprintf("   Function Call ID: %s", ctx.FunctionCallID()))
	if err != nil {
		p.log(fmt.Sprintf("   Error: %v", err))
	} else {
		p.log(fmt.Sprintf("   Result: %s", p.formatArgs(result, 300)))
	}
	return nil, nil
}

func (p *loggingPlugin) onToolError(ctx agent.Context, t tool.Tool, args map[string]any, err error) (map[string]any, error) {
	p.log("🔧 TOOL ERROR")
	p.log(fmt.Sprintf("   Tool Name: %s", t.Name()))
	p.log(fmt.Sprintf("   Agent: %s", ctx.AgentName()))
	p.log(fmt.Sprintf("   Function Call ID: %s", ctx.FunctionCallID()))
	p.log(fmt.Sprintf("   Arguments: %s", p.formatArgs(args, 300)))
	p.log(fmt.Sprintf("   Error: %v", err))
	return nil, nil
}
