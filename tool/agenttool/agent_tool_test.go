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

package agenttool_test

import (
	"context"
	"iter"
	"log"
	"maps"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
	"google.golang.org/adk/v2/tool/functiontool"
)

func TestAgentTool_Declaration(t *testing.T) {
	inputSchema := &genai.Schema{
		Type: "OBJECT",
		Properties: map[string]*genai.Schema{
			"request": {Type: "STRING"},
		},
		Required: []string{"request"},
	}
	agent := createAgent(t, inputSchema, nil)
	agentTool := agenttool.New(agent, nil)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	decl := toolImpl.Declaration()

	wantDecl := &genai.FunctionDeclaration{
		Name:        "math_agent",
		Description: "Solves math problems.",
		Parameters: &genai.Schema{
			Type: "OBJECT",
			Properties: map[string]*genai.Schema{
				"request": {Type: "STRING"},
			},
			Required: []string{"request"},
		},
	}
	if diff := cmp.Diff(wantDecl, decl); diff != "" {
		t.Errorf("Declaration() returned diff (-want +got):\n%s", diff)
	}
}

func TestAgentTool_DeclarationWithoutSchema(t *testing.T) {
	agent := createAgent(t, nil, nil)
	agentTool := agenttool.New(agent, nil)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	decl := toolImpl.Declaration()

	wantDecl := &genai.FunctionDeclaration{
		Name:        "math_agent",
		Description: "Solves math problems.",
		Parameters: &genai.Schema{
			Type: "OBJECT",
			Properties: map[string]*genai.Schema{
				"request": {Type: "STRING"},
			},
			Required: []string{"request"},
		},
	}
	if diff := cmp.Diff(wantDecl, decl); diff != "" {
		t.Errorf("Declaration() returned diff (-want +got):\n%s", diff)
	}
}

func TestAgentTool_Run_InputValidation(t *testing.T) {
	inputSchema := &genai.Schema{
		Type: "OBJECT",
		Properties: map[string]*genai.Schema{
			"is_magic": {Type: "BOOLEAN"},
			"name":     {Type: "STRING"},
		},
		Required: []string{"is_magic", "name"},
	}
	agent := createAgent(t, inputSchema, nil)
	agentTool := agenttool.New(agent, nil)
	toolCtx := createToolContext(t, agent)

	tests := []struct {
		name string
		args map[string]any
	}{
		{
			name: "extra_field",
			args: map[string]any{"is_magic": true, "name_invalid": "test_name", "name": "test"},
		},
		{
			name: "invalid_type",
			args: map[string]any{"is_magic": "invalid_type", "name": "test_name"},
		},
		{
			name: "missing_required",
			args: map[string]any{"is_magic": true},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			toolImpl, ok := agentTool.(toolinternal.FunctionTool)
			if !ok {
				t.Fatal("agentTool does not implement FunctionTool")
			}

			_, err := toolImpl.Run(toolCtx, tt.args)
			if err == nil {
				t.Fatalf("Run(%v) succeeded unexpectedly, wanted error", tt.args)
			}
		})
	}
}

func TestAgentTool_Run_OutputValidation(t *testing.T) {
	outputSchema := &genai.Schema{
		Type: "OBJECT",
		Properties: map[string]*genai.Schema{
			"is_valid": {Type: "BOOLEAN"},
			"message":  {Type: "STRING"},
		},
		Required: []string{"is_valid", "message"},
	}

	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			genai.NewContentFromText("{\"is_valid\": \"invalid type\", \"message\": \"success\"}", genai.RoleModel),
		},
	}

	agent := createAgentWithModel(t, nil, outputSchema, testLLM)
	agentTool := agenttool.New(agent, nil)
	toolCtx := createToolContext(t, agent)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	_, err := toolImpl.Run(toolCtx, map[string]any{"request": "test"})
	if err == nil {
		t.Fatalf("Run() succeeded unexpectedly, want error")
	}
}

func TestAgentTool_Run_IntegerArgument(t *testing.T) {
	inputSchema := &genai.Schema{
		Type: "OBJECT",
		Properties: map[string]*genai.Schema{
			"count": {Type: "INTEGER"},
		},
		Required: []string{"count"},
	}
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			genai.NewContentFromText("ok", genai.RoleModel),
		},
	}
	agent := createAgentWithModel(t, inputSchema, nil, testLLM)
	agentTool := agenttool.New(agent, nil)
	toolCtx := createToolContext(t, agent)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	if _, err := toolImpl.Run(toolCtx, map[string]any{"count": 5}); err != nil {
		t.Fatalf("Run() with int argument failed unexpectedly: %v", err)
	}
}

func TestAgentTool_Run_Successful(t *testing.T) {
	inputSchema := &genai.Schema{
		Type: "OBJECT",
		Properties: map[string]*genai.Schema{
			"is_magic": {Type: "BOOLEAN"},
		},
		Required: []string{"is_magic"},
	}
	outputSchema := &genai.Schema{
		Type: "OBJECT",
		Properties: map[string]*genai.Schema{
			"is_valid": {Type: "BOOLEAN"},
			"message":  {Type: "STRING"},
		},
		Required: []string{"is_valid", "message"},
	}
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			genai.NewContentFromText("{\"is_valid\": true, \"message\": \"success\"}", genai.RoleModel),
		},
	}
	agent := createAgentWithModel(t, inputSchema, outputSchema, testLLM)
	agentTool := agenttool.New(agent, nil)
	toolCtx := createToolContext(t, agent)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	result, err := toolImpl.Run(toolCtx, map[string]any{"is_magic": true})
	if err != nil {
		t.Fatalf("Run() failed unexpectedly: %v", err)
	}
	want := map[string]any{"is_valid": true, "message": "success"}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("Run() result diff (-want +got):\n%s", diff)
	}
}

func TestAgentTool_Run_OutputSchemaAnyOf(t *testing.T) {
	outputSchema := &genai.Schema{
		Type: "OBJECT",
		Properties: map[string]*genai.Schema{
			"id":   {AnyOf: []*genai.Schema{{Type: "STRING"}, {Type: "INTEGER"}}},
			"note": {AnyOf: []*genai.Schema{{Type: "STRING"}, {Type: "NULL"}}},
		},
		Required: []string{"id", "note"},
	}
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			genai.NewContentFromText("{\"id\": 7, \"note\": null}", genai.RoleModel),
		},
	}
	agent := createAgentWithModel(t, nil, outputSchema, testLLM)
	agentTool := agenttool.New(agent, nil)
	toolCtx := createToolContext(t, agent)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	result, err := toolImpl.Run(toolCtx, map[string]any{"request": "test"})
	if err != nil {
		t.Fatalf("Run() failed unexpectedly: %v", err)
	}
	want := map[string]any{"id": 7.0, "note": nil}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("Run() result diff (-want +got):\n%s", diff)
	}
}

// TestAgentTool_Run_CompositeAgentInputSchema checks that a wrapped workflow
// agent whose first sub-agent has an InputSchema takes the arguments its
// declaration advertises, as adk-python's AgentTool does with
// _get_input_schema.
func TestAgentTool_Run_CompositeAgentInputSchema(t *testing.T) {
	inputSchema := &genai.Schema{
		Type: "OBJECT",
		Properties: map[string]*genai.Schema{
			"is_magic": {Type: "BOOLEAN"},
		},
		Required: []string{"is_magic"},
	}
	tests := []struct {
		name    string
		args    map[string]any
		want    map[string]any
		wantErr bool
	}{
		{
			name: "valid_arguments",
			args: map[string]any{"is_magic": true},
			want: map[string]any{"result": "magic"},
		},
		{
			name:    "invalid_arguments",
			args:    map[string]any{"is_magic": "yes"},
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			testLLM := &testutil.MockModel{
				Responses: []*genai.Content{genai.NewContentFromText("magic", genai.RoleModel)},
			}
			pipeline, err := sequentialagent.New(sequentialagent.Config{
				AgentConfig: agent.Config{
					Name:        "pipeline",
					Description: "Runs the math agent.",
					SubAgents:   []agent.Agent{createAgentWithModel(t, inputSchema, nil, testLLM)},
				},
			})
			if err != nil {
				t.Fatalf("sequentialagent.New() failed: %v", err)
			}
			toolImpl, ok := agenttool.New(pipeline, nil).(toolinternal.FunctionTool)
			if !ok {
				t.Fatal("agentTool does not implement FunctionTool")
			}
			if diff := cmp.Diff(inputSchema, toolImpl.Declaration().Parameters); diff != "" {
				t.Fatalf("Declaration().Parameters diff (-want +got):\n%s", diff)
			}

			got, err := toolImpl.Run(createToolContext(t, pipeline), tt.args)
			if tt.wantErr {
				// The schema rejects the arguments, rather than the missing
				// "request" the declaration never asked for.
				if err == nil || !strings.Contains(err.Error(), "argument validation failed") {
					t.Fatalf("Run(%v) error = %v, want an argument validation error", tt.args, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("Run(%v) failed unexpectedly: %v", tt.args, err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("Run() result diff (-want +got):\n%s", diff)
			}
		})
	}
}

func TestAgentTool_Run_WithoutSchema(t *testing.T) {
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			{
				Parts: []*genai.Part{
					{Text: "First text part is returned"},
					{Text: " This should not be ignored"},
				},
				Role: genai.RoleModel,
			},
		},
		StreamResponsesCount: 1,
	}

	agent := createAgentWithModel(t, nil, nil, testLLM)
	agentTool := agenttool.New(agent, nil)
	toolCtx := createToolContext(t, agent)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	result, err := toolImpl.Run(toolCtx, map[string]any{"request": "magic"})
	if err != nil {
		t.Fatalf("Run() failed unexpectedly: %v", err)
	}
	want := map[string]any{"result": "First text part is returned This should not be ignored"}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("Run() result diff (-want +got):\n%s", diff)
	}
}

func TestAgentTool_Run_CodeParts(t *testing.T) {
	tests := []struct {
		name  string
		parts []*genai.Part
		want  map[string]any
	}{
		{
			name: "code execution output",
			parts: []*genai.Part{
				{CodeExecutionResult: &genai.CodeExecutionResult{Output: "\n 42 \n\n"}},
			},
			want: map[string]any{"result": "\n 42 "},
		},
		{
			name: "executable code",
			parts: []*genai.Part{
				{ExecutableCode: &genai.ExecutableCode{Code: "print(42)\n"}},
			},
			want: map[string]any{"result": "print(42)\n"},
		},
		{
			name: "mixed content",
			parts: []*genai.Part{
				{Text: "Calculating."},
				{ExecutableCode: &genai.ExecutableCode{Code: "print(42)"}},
				{CodeExecutionResult: &genai.CodeExecutionResult{Output: "42\n"}},
				{Text: "Done."},
			},
			want: map[string]any{"result": "Calculating.\nprint(42)\n42\nDone."},
		},
		{
			name: "empty and thought parts",
			parts: []*genai.Part{
				nil,
				{},
				{CodeExecutionResult: &genai.CodeExecutionResult{}},
				{CodeExecutionResult: &genai.CodeExecutionResult{Output: "\n\n"}},
				{ExecutableCode: &genai.ExecutableCode{}},
				{Thought: true, CodeExecutionResult: &genai.CodeExecutionResult{Output: "hidden"}},
				{Thought: true, ExecutableCode: &genai.ExecutableCode{Code: "hidden"}},
			},
			want: map[string]any{"result": ""},
		},
		{
			name: "text and code precedence",
			parts: []*genai.Part{
				{Text: "text", CodeExecutionResult: &genai.CodeExecutionResult{Output: "unused"}, ExecutableCode: &genai.ExecutableCode{Code: "unused"}},
				{CodeExecutionResult: &genai.CodeExecutionResult{Output: "output"}, ExecutableCode: &genai.ExecutableCode{Code: "unused"}},
				{CodeExecutionResult: &genai.CodeExecutionResult{}, ExecutableCode: &genai.ExecutableCode{Code: "code"}},
			},
			want: map[string]any{"result": "text\noutput\ncode"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			child, err := agent.New(agent.Config{
				Name: "calculator",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						event := session.NewEvent(ctx, ctx.InvocationID())
						event.Author = "calculator"
						event.Content = &genai.Content{Role: genai.RoleModel, Parts: tt.parts}
						yield(event, nil)
					}
				},
			})
			if err != nil {
				t.Fatalf("agent.New failed: %v", err)
			}
			wrapped := agenttool.New(child, nil).(toolinternal.FunctionTool)
			got, err := wrapped.Run(createToolContext(t, child), map[string]any{"request": "calculate"})
			if err != nil {
				t.Fatalf("Run failed: %v", err)
			}
			if !cmp.Equal(got, tt.want) {
				t.Error("Run returned an unexpected tool result")
			}
		})
	}
}

// An agent of another framework can answer with an A2A data part instead of
// text.
func TestAgentTool_Run_RemoteAgentData(t *testing.T) {
	stock := a2a.NewDataPart(map[string]any{"available": 7})
	for _, tc := range []struct {
		name   string
		remote a2asrv.AgentExecutor
		want   string
	}{
		{name: "data", remote: remoteExecutor{answer: []*a2a.Part{stock}}, want: `{"available":7}`},
		{name: "text next to data", remote: remoteExecutor{answer: []*a2a.Part{a2a.NewTextPart("In stock."), stock}}, want: "In stock."},
		{name: "a text file", remote: remoteExecutor{answer: []*a2a.Part{{Content: a2a.Raw("blue mugs"), MediaType: "text/plain"}}}},
		{name: "data sent while it works", remote: remoteExecutor{progress: stock}},
		{name: "text of an ADK agent", remote: adkExecutor(t, &genai.Part{Text: "In stock."}, &genai.Part{ThoughtSignature: []byte("sig")}), want: "In stock."},
		{name: "no text of an ADK agent", remote: adkExecutor(t, &genai.Part{ThoughtSignature: []byte("sig")})},
		{name: "a thought and a server-side tool of an ADK agent", remote: adkExecutor(t,
			&genai.Part{Thought: true, ThoughtSignature: []byte("sig"), PartMetadata: map[string]any{"k": "v"}},
			&genai.Part{ToolCall: &genai.ToolCall{ID: "1"}},
			&genai.Part{ToolResponse: &genai.ToolResponse{ID: "1"}},
		)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(tc.remote)))
			defer server.Close()
			remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
				Name: "warehouse",
				AgentCard: &a2a.AgentCard{
					SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(server.URL, a2a.TransportProtocolJSONRPC)},
					Capabilities:        a2a.AgentCapabilities{Streaming: true},
				},
			})
			if err != nil {
				t.Fatalf("remoteagent.NewA2A() error = %v", err)
			}
			wrapped := agenttool.New(remote, nil).(toolinternal.FunctionTool)
			got, err := wrapped.Run(createToolContext(t, remote), map[string]any{"request": "blue mugs"})
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
			if diff := cmp.Diff(map[string]any{"result": tc.want}, got); diff != "" {
				t.Errorf("Run() result mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// remoteExecutor is a remote agent that reports progress and then completes its
// task with answer.
type remoteExecutor struct {
	progress *a2a.Part
	answer   []*a2a.Part
}

func (e remoteExecutor) Execute(_ context.Context, ec *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
	events := []a2a.Event{a2a.NewSubmittedTask(ec, ec.Message)}
	if e.progress != nil {
		events = append(events, a2a.NewStatusUpdateEvent(ec, a2a.TaskStateWorking, a2a.NewMessage(a2a.MessageRoleAgent, e.progress)))
	}
	if e.answer != nil {
		events = append(events, a2a.NewArtifactEvent(ec, e.answer...))
	}
	events = append(events, a2a.NewStatusUpdateEvent(ec, a2a.TaskStateCompleted, nil))
	return func(yield func(a2a.Event, error) bool) {
		for _, event := range events {
			if !yield(event, nil) {
				return
			}
		}
	}
}

func (remoteExecutor) Cancel(context.Context, *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
	return func(func(a2a.Event, error) bool) {}
}

// adkExecutor serves an ADK agent whose model answers with parts.
func adkExecutor(t *testing.T, parts ...*genai.Part) a2asrv.AgentExecutor {
	t.Helper()
	served := createAgentWithModel(t, nil, nil, &testutil.MockModel{Responses: []*genai.Content{{Role: genai.RoleModel, Parts: parts}}})
	return adka2a.NewExecutor(adka2a.ExecutorConfig{RunnerConfig: runner.Config{
		AppName: served.Name(), Agent: served, SessionService: session.InMemoryService(),
	}})
}

func TestAgentTool_Run_StructuredOutputCodeParts(t *testing.T) {
	outputSchema := &genai.Schema{
		Type:       genai.TypeObject,
		Properties: map[string]*genai.Schema{"ok": {Type: genai.TypeBoolean}},
		Required:   []string{"ok"},
	}
	tests := []struct {
		name  string
		parts []*genai.Part
		want  map[string]any
	}{
		{
			name: "executable_code",
			parts: []*genai.Part{
				{ExecutableCode: &genai.ExecutableCode{Code: "print(1)", Language: genai.LanguagePython}},
				{Text: `{"ok":true}`},
			},
			want: map[string]any{"ok": true},
		},
		{
			name: "execution_result",
			parts: []*genai.Part{
				{CodeExecutionResult: &genai.CodeExecutionResult{Output: "1\n", Outcome: genai.OutcomeOK}},
				{Text: `{"ok":true}`},
			},
			want: map[string]any{"ok": true},
		},
		{
			name: "split_json",
			parts: []*genai.Part{
				{Text: `{"ok":tr`},
				{CodeExecutionResult: &genai.CodeExecutionResult{Output: "1\n", Outcome: genai.OutcomeOK}},
				{Text: `ue}`},
			},
			want: map[string]any{"ok": true},
		},
		{
			name: "code_only",
			parts: []*genai.Part{
				{CodeExecutionResult: &genai.CodeExecutionResult{Output: "{\"ok\":true}\n", Outcome: genai.OutcomeOK}},
			},
			want: map[string]any{"result": ""},
		},
		{
			name: "execution_result_with_whitespace_only_text",
			parts: []*genai.Part{
				{CodeExecutionResult: &genai.CodeExecutionResult{Output: "{\"ok\":true}\n", Outcome: genai.OutcomeOK}},
				{Text: "\n"},
			},
			want: map[string]any{"result": ""},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			llm := &testutil.MockModel{
				Responses: []*genai.Content{{Role: genai.RoleModel, Parts: tt.parts}},
			}
			child := createAgentWithModel(t, nil, outputSchema, llm)
			wrapped := agenttool.New(child, nil).(toolinternal.FunctionTool)
			got, err := wrapped.Run(createToolContext(t, child), map[string]any{"request": "calculate"})
			if err != nil {
				t.Fatalf("Run failed: %v", err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("Run() result diff (-want +got):\n%s", diff)
			}
		})
	}
}

func TestAgentTool_Run_FiltersThoughtParts(t *testing.T) {
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			{
				Parts: []*genai.Part{
					{Text: "Let me think about this...", Thought: true},
					{Text: "", Thought: true}, // edge case: empty text + thought
					{Text: "The answer is 42"},
					{Text: "Still reasoning...", Thought: true},
				},
				Role: genai.RoleModel,
			},
		},
		StreamResponsesCount: 1,
	}

	agent := createAgentWithModel(t, nil, nil, testLLM)
	agentTool := agenttool.New(agent, nil)
	toolCtx := createToolContext(t, agent)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	result, err := toolImpl.Run(toolCtx, map[string]any{"request": "what is the answer?"})
	if err != nil {
		t.Fatalf("Run() failed unexpectedly: %v", err)
	}
	want := map[string]any{"result": "The answer is 42"}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("Run() result diff (-want +got):\n%s", diff)
	}
}

func TestAgentTool_Run_AllThoughtPartsReturnsEmpty(t *testing.T) {
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			{
				Parts: []*genai.Part{
					{Text: "Just thinking...", Thought: true},
				},
				Role: genai.RoleModel,
			},
		},
		StreamResponsesCount: 1,
	}

	agent := createAgentWithModel(t, nil, nil, testLLM)
	agentTool := agenttool.New(agent, nil)
	toolCtx := createToolContext(t, agent)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	result, err := toolImpl.Run(toolCtx, map[string]any{"request": "think only"})
	if err != nil {
		t.Fatalf("Run() failed unexpectedly: %v", err)
	}
	want := map[string]any{"result": ""}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("Run() result diff (-want +got):\n%s", diff)
	}
}

// A reply without text is an empty result even when the agent has an output
// schema, where adk-python validates the empty text and raises.
func TestAgentTool_Run_AllThoughtPartsReturnsEmpty_WithOutputSchema(t *testing.T) {
	outputSchema := &genai.Schema{
		Type:       "OBJECT",
		Properties: map[string]*genai.Schema{"is_valid": {Type: "BOOLEAN"}},
		Required:   []string{"is_valid"},
	}
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			{
				Parts: []*genai.Part{
					{Text: "Just thinking...", Thought: true},
				},
				Role: genai.RoleModel,
			},
		},
		StreamResponsesCount: 1,
	}

	agent := createAgentWithModel(t, nil, outputSchema, testLLM)
	agentTool := agenttool.New(agent, nil)
	toolCtx := createToolContext(t, agent)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	result, err := toolImpl.Run(toolCtx, map[string]any{"request": "think only"})
	if err != nil {
		t.Fatalf("Run() failed unexpectedly: %v", err)
	}
	want := map[string]any{"result": ""}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("Run() result diff (-want +got):\n%s", diff)
	}
}

func TestAgentTool_Run_FiltersThoughtParts_WithOutputSchema(t *testing.T) {
	outputSchema := &genai.Schema{
		Type: "OBJECT",
		Properties: map[string]*genai.Schema{
			"is_valid": {Type: "BOOLEAN"},
			"message":  {Type: "STRING"},
		},
		Required: []string{"is_valid", "message"},
	}

	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			{
				Parts: []*genai.Part{
					{Text: "Let me validate the input carefully...", Thought: true},
					{Text: "{\"is_valid\": true, \"message\": \"success\"}"},
				},
				Role: genai.RoleModel,
			},
		},
		StreamResponsesCount: 1,
	}

	agent := createAgentWithModel(t, nil, outputSchema, testLLM)
	agentTool := agenttool.New(agent, nil)
	toolCtx := createToolContext(t, agent)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	result, err := toolImpl.Run(toolCtx, map[string]any{"request": "validate"})
	if err != nil {
		t.Fatalf("Run() failed unexpectedly: %v", err)
	}
	want := map[string]any{"is_valid": true, "message": "success"}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("Run() result diff (-want +got):\n%s", diff)
	}
}

func TestAgentTool_Run_EmptyModelResponse(t *testing.T) {
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			{Role: genai.RoleModel}, // Empty content
		},
	}
	agent := createAgentWithModel(t, nil, nil, testLLM)
	agentTool := agenttool.New(agent, nil)
	toolCtx := createToolContext(t, agent)
	toolImpl, ok := agentTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	result, err := toolImpl.Run(toolCtx, map[string]any{"request": "magic"})
	if err != nil {
		t.Fatalf("Run() failed unexpectedly: %v", err)
	}
	want := map[string]any{"result": ""}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("Run() result diff (-want +got):\n%s", diff)
	}
}

func TestAgentTool_Run_NoContentReturnsEmptyResult(t *testing.T) {
	child, err := agent.New(agent.Config{
		Name: "silent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				event := session.NewEvent(ctx, ctx.InvocationID())
				event.Author = "silent"
				yield(event, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New failed: %v", err)
	}
	wrapped := agenttool.New(child, nil).(toolinternal.FunctionTool)

	result, err := wrapped.Run(createToolContext(t, child), map[string]any{"request": "anything"})
	if err != nil {
		t.Fatalf("Run() failed unexpectedly: %v", err)
	}
	want := map[string]any{"result": ""}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("Run() result diff (-want +got):\n%s", diff)
	}
}

func TestAgentTool_Run_SkipSummarization(t *testing.T) {
	inputSchema := &genai.Schema{
		Type:       "OBJECT",
		Properties: map[string]*genai.Schema{"city": {Type: "STRING"}},
		Required:   []string{"city"},
	}
	tests := []struct {
		name              string
		skipSummarization bool
		inputSchema       *genai.Schema
		args              map[string]any
	}{
		{name: "skip_summarization_true", skipSummarization: true, args: map[string]any{"request": "magic"}},
		{name: "skip_summarization_false", skipSummarization: false, args: map[string]any{"request": "magic"}},
		{name: "input_schema_skip_summarization_true", skipSummarization: true, inputSchema: inputSchema, args: map[string]any{"city": "Paris"}},
		{name: "input_schema_skip_summarization_false", skipSummarization: false, inputSchema: inputSchema, args: map[string]any{"city": "Paris"}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			testLLM := &testutil.MockModel{
				Responses: []*genai.Content{
					genai.NewContentFromText("test response", genai.RoleModel),
				},
			}
			ag := createAgentWithModel(t, tt.inputSchema, nil, testLLM)
			toolCtx := createToolContext(t, ag)

			agentTool := agenttool.New(ag, &agenttool.Config{SkipSummarization: tt.skipSummarization})
			toolImpl, ok := agentTool.(toolinternal.FunctionTool)
			if !ok {
				t.Fatal("agentTool does not implement FunctionTool")
			}

			_, err := toolImpl.Run(toolCtx, tt.args)
			if err != nil {
				t.Fatalf("Run() failed unexpectedly: %v", err)
			}

			if got := toolCtx.Actions().SkipSummarization; got != tt.skipSummarization {
				t.Errorf("SkipSummarization propagated to parent tool context = %v, want %v", got, tt.skipSummarization)
			}
		})
	}
}

type transferArgs struct {
	Amount int `json:"amount"`
}

func TestAgentTool_Run_PendingConfirmationReturnsError(t *testing.T) {
	ran := false
	transfer, err := functiontool.New(functiontool.Config{
		Name:                "transfer",
		Description:         "Transfers money.",
		RequireConfirmation: true,
	}, func(agent.Context, transferArgs) (map[string]any, error) {
		ran = true
		return map[string]any{"status": "done"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() failed: %v", err)
	}
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			{
				Role: genai.RoleModel,
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
					ID:   "call-1",
					Name: "transfer",
					Args: map[string]any{"amount": 100},
				}}},
			},
		},
	}
	child, err := llmagent.New(llmagent.Config{
		Name:        "payments_agent",
		Description: "Moves money.",
		Model:       testLLM,
		Tools:       []tool.Tool{transfer},
	})
	if err != nil {
		t.Fatalf("llmagent.New() failed: %v", err)
	}
	toolImpl, ok := agenttool.New(child, nil).(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	toolCtx := createToolContext(t, child)
	// Something other than the tool's Config, e.g. a BeforeToolCallback, set
	// the flag on this call.
	toolCtx.Actions().SkipSummarization = true

	result, err := toolImpl.Run(toolCtx, map[string]any{"request": "send 100"})

	if toolCtx.Actions().SkipSummarization {
		t.Error("SkipSummarization still set; the parent model would never see the error")
	}
	if ran {
		t.Fatal("transfer ran without confirmation")
	}
	if err == nil {
		t.Fatalf("Run() = %v, nil; want an error for the unresolved confirmation", result)
	}
	if !strings.Contains(err.Error(), "unresolved long-running tool calls") {
		t.Errorf("Run() error = %q, want it to report the unresolved call", err)
	}
}

func TestAgentTool_Run_AnsweredLongRunningCallSucceeds(t *testing.T) {
	start, err := functiontool.New(functiontool.Config{
		Name:          "start_job",
		Description:   "Starts a job.",
		IsLongRunning: true,
	}, func(agent.Context, transferArgs) (map[string]any, error) {
		return map[string]any{"status": "started"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() failed: %v", err)
	}
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			{
				Role: genai.RoleModel,
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
					ID:   "call-1",
					Name: "start_job",
					Args: map[string]any{"amount": 1},
				}}},
			},
			genai.NewContentFromText("job started", genai.RoleModel),
		},
	}
	child, err := llmagent.New(llmagent.Config{
		Name:        "jobs_agent",
		Description: "Starts jobs.",
		Model:       testLLM,
		Tools:       []tool.Tool{start},
	})
	if err != nil {
		t.Fatalf("llmagent.New() failed: %v", err)
	}
	toolImpl, ok := agenttool.New(child, nil).(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	result, err := toolImpl.Run(createToolContext(t, child), map[string]any{"request": "start"})
	if err != nil {
		t.Fatalf("Run() failed unexpectedly: %v", err)
	}
	if got := result["result"]; got != "job started" {
		t.Errorf("Run() result = %v, want job started", result)
	}
}

// With SkipSummarization, the pending-call error must still go back to the
// parent model instead of ending the parent's turn on an empty response.
func TestAgentTool_Run_SkipSummarizationPendingErrorReachesParent(t *testing.T) {
	transfer, err := functiontool.New(functiontool.Config{
		Name:                "transfer",
		Description:         "Transfers money.",
		RequireConfirmation: true,
	}, func(agent.Context, transferArgs) (map[string]any, error) {
		return map[string]any{"status": "done"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() failed: %v", err)
	}
	child, err := llmagent.New(llmagent.Config{
		Name:        "payments_agent",
		Description: "Moves money.",
		Model: &testutil.MockModel{
			Responses: []*genai.Content{
				{
					Role: genai.RoleModel,
					Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
						ID:   "call-1",
						Name: "transfer",
						Args: map[string]any{"amount": 1},
					}}},
				},
			},
		},
		Tools: []tool.Tool{transfer},
	})
	if err != nil {
		t.Fatalf("llmagent.New() failed: %v", err)
	}
	parentLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			{
				Role: genai.RoleModel,
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
					ID:   "p-1",
					Name: "payments_agent",
					Args: map[string]any{"request": "send"},
				}}},
			},
			genai.NewContentFromText("handled the error", genai.RoleModel),
		},
	}
	parent, err := llmagent.New(llmagent.Config{
		Name:  "root",
		Model: parentLLM,
		Tools: []tool.Tool{agenttool.New(child, &agenttool.Config{SkipSummarization: true})},
	})
	if err != nil {
		t.Fatalf("llmagent.New() failed: %v", err)
	}
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{AppName: "app", Agent: parent, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New() failed: %v", err)
	}
	s, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u"})
	if err != nil {
		t.Fatalf("Create() failed: %v", err)
	}

	for _, err := range r.Run(t.Context(), "u", s.Session.ID(), genai.NewContentFromText("pay", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() failed: %v", err)
		}
	}

	if got := len(parentLLM.Requests); got != 2 {
		t.Fatalf("parent model requests = %d, want 2 (the second carrying the agent tool's error)", got)
	}
	if !requestHasFunctionResponseError(parentLLM.Requests[1], "unresolved long-running tool calls") {
		t.Error("second parent model request does not carry the agent tool's pending-call error")
	}
}

func requestHasFunctionResponseError(req *model.LLMRequest, want string) bool {
	for _, c := range req.Contents {
		if c == nil {
			continue
		}
		for _, p := range c.Parts {
			if p == nil || p.FunctionResponse == nil {
				continue
			}
			if msg, ok := p.FunctionResponse.Response["error"].(string); ok && strings.Contains(msg, want) {
				return true
			}
		}
	}
	return false
}

// A long-running call whose arguments are streamed without an ID gets a
// different generated ID on each partial chunk than on the final event. Only
// the final event's ID is answered, so partial chunks must not count.
func TestAgentTool_Run_StreamedArgsAnsweredLongRunningCallSucceeds(t *testing.T) {
	start, err := functiontool.New(functiontool.Config{
		Name:          "start_job",
		Description:   "Starts a job.",
		IsLongRunning: true,
	}, func(agent.Context, transferArgs) (map[string]any, error) {
		return map[string]any{"status": "started"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() failed: %v", err)
	}
	testLLM := &testutil.MockModel{
		StreamResponsesCount: 2,
		Responses: []*genai.Content{
			{
				Role:  genai.RoleModel,
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "start_job", WillContinue: new(true)}}},
			},
			{
				Role: genai.RoleModel,
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
					PartialArgs:  []*genai.PartialArg{{JsonPath: "$.amount", NumberValue: new(1.0)}},
					WillContinue: new(false),
				}}},
			},
			genai.NewContentFromText("job started", genai.RoleModel),
		},
	}
	child, err := llmagent.New(llmagent.Config{
		Name:        "jobs_agent",
		Description: "Starts jobs.",
		Model:       testLLM,
		Tools:       []tool.Tool{start},
	})
	if err != nil {
		t.Fatalf("llmagent.New() failed: %v", err)
	}
	toolImpl, ok := agenttool.New(child, nil).(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	result, err := toolImpl.Run(createToolContext(t, child), map[string]any{"request": "start"})
	if err != nil {
		t.Fatalf("Run() failed unexpectedly: %v", err)
	}
	if got := result["result"]; got != "job started" {
		t.Errorf("Run() result = %v, want job started", result)
	}
}

// Skipping partial chunks must not drop the final event's ID when a streamed
// long-running call is never answered.
func TestAgentTool_Run_StreamedArgsUnansweredLongRunningCallReturnsError(t *testing.T) {
	start, err := functiontool.New(functiontool.Config{
		Name:          "start_job",
		Description:   "Starts a job.",
		IsLongRunning: true,
	}, func(agent.Context, transferArgs) (map[string]any, error) {
		return nil, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() failed: %v", err)
	}
	testLLM := &testutil.MockModel{
		StreamResponsesCount: 2,
		Responses: []*genai.Content{
			{
				Role:  genai.RoleModel,
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "start_job", WillContinue: new(true)}}},
			},
			{
				Role: genai.RoleModel,
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
					PartialArgs:  []*genai.PartialArg{{JsonPath: "$.amount", NumberValue: new(1.0)}},
					WillContinue: new(false),
				}}},
			},
		},
	}
	child, err := llmagent.New(llmagent.Config{
		Name:        "jobs_agent",
		Description: "Starts jobs.",
		Model:       testLLM,
		Tools:       []tool.Tool{start},
	})
	if err != nil {
		t.Fatalf("llmagent.New() failed: %v", err)
	}
	toolImpl, ok := agenttool.New(child, nil).(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}

	result, err := toolImpl.Run(createToolContext(t, child), map[string]any{"request": "start"})

	if err == nil {
		t.Fatalf("Run() = %v, nil; want an error for the unanswered call", result)
	}
	if !strings.Contains(err.Error(), "unresolved long-running tool calls") {
		t.Errorf("Run() error = %q, want it to report the unresolved call", err)
	}
}

func createAgent(t *testing.T, inputSchema, outputSchema *genai.Schema) agent.Agent {
	t.Helper()

	model, err := gemini.NewModel(t.Context(), "gemini-2.5-flash", &genai.ClientConfig{
		APIKey: "FAKE_KEY",
	})
	if err != nil {
		log.Fatalf("Failed to create model: %v", err)
	}
	agent, err := llmagent.New(llmagent.Config{
		Name:         "math_agent",
		Model:        model,
		Description:  "Solves math problems.",
		Instruction:  "You solve math problems.",
		InputSchema:  inputSchema,
		OutputSchema: outputSchema,
	})
	if err != nil {
		log.Fatalf("Failed to create agent: %v", err)
	}
	return agent
}

func createAgentWithModel(t *testing.T, inputSchema, outputSchema *genai.Schema, llmModel model.LLM) agent.Agent {
	t.Helper()
	agent, err := llmagent.New(llmagent.Config{
		Name:         "math_agent",
		Model:        llmModel,
		Description:  "Solves math problems.",
		Instruction:  "You solve math problems.",
		InputSchema:  inputSchema,
		OutputSchema: outputSchema,
	})
	if err != nil {
		log.Fatalf("Failed to create agent: %v", err)
	}
	return agent
}

func createToolContext(t *testing.T, testAgent agent.Agent) agent.Context {
	t.Helper()

	sessionService := session.InMemoryService()
	createResponse, err := sessionService.Create(t.Context(), &session.CreateRequest{
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: "testSession",
	})
	if err != nil {
		t.Fatalf("Failed to create session: %v", err)
	}

	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Session: createResponse.Session,
	})

	return agent.NewToolContext(ctx, "", &session.EventActions{}, nil)
}

// With SkipSummarization, invalid arguments must not end the parent turn: the
// error goes back to the parent model so it can retry with corrected args.
func TestAgentTool_Run_SkipSummarizationNotSetOnInvalidArgs(t *testing.T) {
	inputSchema := &genai.Schema{
		Type: "OBJECT",
		Properties: map[string]*genai.Schema{
			"city": {Type: "STRING"},
			"days": {Type: "INTEGER"},
		},
		Required: []string{"city", "days"},
	}
	tests := []struct {
		name        string
		inputSchema *genai.Schema
		args        map[string]any
	}{
		{name: "input_schema_missing_required", inputSchema: inputSchema, args: map[string]any{"city": "Paris"}},
		{name: "no_schema_missing_request", args: map[string]any{"query": "Paris"}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ag := createAgent(t, tt.inputSchema, nil)
			toolCtx := createToolContext(t, ag)
			toolImpl, ok := agenttool.New(ag, &agenttool.Config{SkipSummarization: true}).(toolinternal.FunctionTool)
			if !ok {
				t.Fatal("agentTool does not implement FunctionTool")
			}

			if _, err := toolImpl.Run(toolCtx, tt.args); err == nil {
				t.Fatalf("Run(%v) succeeded unexpectedly, wanted error", tt.args)
			}

			if toolCtx.Actions().SkipSummarization {
				t.Error("SkipSummarization = true after invalid arguments, want false so the parent model can retry")
			}
		})
	}
}

func TestAgentTool_Run_ForwardsTempState(t *testing.T) {
	var gotState map[string]any
	child, err := agent.New(agent.Config{
		Name: "state_reader",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				gotState = maps.Collect(ctx.Session().State().All())
				event := session.NewEvent(ctx, ctx.InvocationID())
				event.Author = "state_reader"
				event.Content = genai.NewContentFromText("done", genai.RoleModel)
				yield(event, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}

	toolCtx := createToolContext(t, child)
	for k, v := range map[string]any{
		"app:theme":     "dark",
		"user:locale":   "en",
		"topic":         "go",
		"temp:scratch":  "secret",
		"_adk_internal": "skip",
	} {
		if err := toolCtx.State().Set(k, v); err != nil {
			t.Fatalf("State().Set(%q) error = %v", k, err)
		}
	}

	toolImpl, ok := agenttool.New(child, nil).(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}
	if _, err := toolImpl.Run(toolCtx, map[string]any{"request": "check state"}); err != nil {
		t.Fatalf("Run() error = %v", err)
	}

	wantState := map[string]any{
		"app:theme":    "dark",
		"user:locale":  "en",
		"topic":        "go",
		"temp:scratch": "secret",
	}
	if diff := cmp.Diff(wantState, gotState); diff != "" {
		t.Errorf("sub-agent state mismatch (-want +got):\n%s", diff)
	}
}
