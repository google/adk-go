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

package runner_test

import (
	"context"
	"errors"
	"iter"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/workflow"
)

// recordingModel answers with responses in turn and records each request.
type recordingModel struct {
	mu        sync.Mutex
	responses []*genai.Content
	requests  []*model.LLMRequest
}

func (m *recordingModel) Name() string { return "recording" }

func (*recordingModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *recordingModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	m.mu.Lock()
	i := len(m.requests)
	m.requests = append(m.requests, req)
	m.mu.Unlock()
	if i >= len(m.responses) {
		i = len(m.responses) - 1
	}
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{Content: m.responses[i]}, nil)
	}
}

func (m *recordingModel) requestCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.requests)
}

func nodeToolCall(name, id string, args map[string]any) *genai.Content {
	return &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{
		FunctionCall: &genai.FunctionCall{ID: id, Name: name, Args: args},
	}}}
}

func functionResponses(events []*session.Event, name string) []map[string]any {
	var out []map[string]any
	for _, ev := range events {
		if ev == nil || ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if fr := p.FunctionResponse; fr != nil && fr.Name == name {
				out = append(out, fr.Response)
			}
		}
	}
	return out
}

func objectSchema(props map[string]*jsonschema.Schema, required ...string) *jsonschema.Schema {
	return &jsonschema.Schema{Type: "object", Properties: props, Required: required}
}

func newNodeToolAgent(t *testing.T, m model.LLM, tools ...tool.Tool) agent.Agent {
	t.Helper()
	a, err := llmagent.New(llmagent.Config{Name: "root", Model: m, Tools: tools})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	return a
}

func mustNodeTool(t *testing.T, cfg workflow.NodeToolConfig) *workflow.NodeTool {
	t.Helper()
	nt, err := workflow.NewNodeTool(cfg)
	if err != nil {
		t.Fatalf("NewNodeTool() error = %v", err)
	}
	return nt
}

func TestNodeTool_RunsNodeAndAnswersCall(t *testing.T) {
	type in struct {
		UserID string `json:"user_id"`
	}
	lookup, err := workflow.NewFunctionNodeWithSchema("lookup",
		func(ctx agent.Context, input in) (string, error) { return "VIP:" + input.UserID, nil },
		objectSchema(map[string]*jsonschema.Schema{"user_id": {Type: "string"}}, "user_id"), nil,
		workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	m := &recordingModel{responses: []*genai.Content{
		nodeToolCall("lookup", "fc1", map[string]any{"user_id": "c123"}),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	svc := session.InMemoryService()
	r := newNodeTestRunner(t, newNodeToolAgent(t, m, mustNodeTool(t, workflow.NodeToolConfig{Node: lookup})), svc)
	newNodeTestSession(t, t.Context(), svc)

	events := drainRunner(t, r.Run(t.Context(), nodeTestUser, nodeTestSession, userText("hi"), agent.RunConfig{}))

	if diff := cmp.Diff([]map[string]any{{"result": "VIP:c123"}}, functionResponses(events, "lookup")); diff != "" {
		t.Errorf("function responses mismatch (-want +got):\n%s\nevents:\n%s", diff, debugEvents(events))
	}
	if got := m.requestCount(); got != 2 {
		t.Errorf("model requests = %d, want 2", got)
	}
	// The node's output event rides the branch "<tool>@<function call id>".
	for _, ev := range events {
		if ev.Output == "VIP:c123" && ev.Branch != "lookup@fc1" {
			t.Errorf("node output event branch = %q, want %q", ev.Branch, "lookup@fc1")
		}
	}
	// The node's own events ride the tool's branch, so the model sees only
	// the call and its response.
	for _, c := range m.requests[1].Contents {
		for _, p := range c.Parts {
			if p.Text == "VIP:c123" {
				t.Errorf("model saw the node's output event as content: %+v", m.requests[1].Contents)
			}
		}
	}
}

func TestNodeTool_ValidationErrorReturnsErrorDict(t *testing.T) {
	ran := false
	typed, err := workflow.NewFunctionNodeWithSchema("typed",
		func(ctx agent.Context, input map[string]any) (int, error) { ran = true; return 1, nil },
		objectSchema(map[string]*jsonschema.Schema{"x": {Type: "integer"}}, "x"), nil,
		workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	m := &recordingModel{responses: []*genai.Content{
		nodeToolCall("typed", "fc1", map[string]any{"x": "abc"}),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	svc := session.InMemoryService()
	r := newNodeTestRunner(t, newNodeToolAgent(t, m, mustNodeTool(t, workflow.NodeToolConfig{Node: typed})), svc)
	newNodeTestSession(t, t.Context(), svc)

	events := drainRunner(t, r.Run(t.Context(), nodeTestUser, nodeTestSession, userText("go"), agent.RunConfig{}))

	resps := functionResponses(events, "typed")
	if len(resps) != 1 {
		t.Fatalf("got %d responses, want 1; events:\n%s", len(resps), debugEvents(events))
	}
	msg, _ := resps[0]["error"].(string)
	if len(resps[0]) != 1 || !strings.Contains(msg, "argument validation errors") {
		t.Errorf("response = %v, want only an error mentioning argument validation", resps[0])
	}
	if ran {
		t.Error("node ran despite invalid arguments")
	}
}

func TestNodeTool_PrimitiveInputSchemaWrapsRequest(t *testing.T) {
	echo, err := workflow.NewFunctionNodeWithSchema("echo",
		func(ctx agent.Context, input string) (string, error) { return "echo:" + input, nil },
		&jsonschema.Schema{Type: "string"}, nil, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	nt := mustNodeTool(t, workflow.NodeToolConfig{Node: echo})
	want := &jsonschema.Schema{
		Type:       "object",
		Properties: map[string]*jsonschema.Schema{"request": {Type: "string"}},
		Required:   []string{"request"},
	}
	if diff := cmp.Diff(want, nt.Declaration().ParametersJsonSchema); diff != "" {
		t.Errorf("parameters schema mismatch (-want +got):\n%s", diff)
	}

	m := &recordingModel{responses: []*genai.Content{
		nodeToolCall("echo", "fc1", map[string]any{"request": "hi"}),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	svc := session.InMemoryService()
	r := newNodeTestRunner(t, newNodeToolAgent(t, m, nt), svc)
	newNodeTestSession(t, t.Context(), svc)
	events := drainRunner(t, r.Run(t.Context(), nodeTestUser, nodeTestSession, userText("go"), agent.RunConfig{}))
	if diff := cmp.Diff([]map[string]any{{"result": "echo:hi"}}, functionResponses(events, "echo")); diff != "" {
		t.Errorf("function responses mismatch (-want +got):\n%s", diff)
	}
}

func TestNodeTool_MapOutputIsTheResponse(t *testing.T) {
	node, err := workflow.NewFunctionNodeWithSchema("info",
		func(ctx agent.Context, input map[string]any) (map[string]any, error) {
			return map[string]any{"name": "Alice", "age": 30}, nil
		},
		objectSchema(nil), nil, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	m := &recordingModel{responses: []*genai.Content{
		nodeToolCall("info", "fc1", map[string]any{}),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	svc := session.InMemoryService()
	r := newNodeTestRunner(t, newNodeToolAgent(t, m, mustNodeTool(t, workflow.NodeToolConfig{Node: node})), svc)
	newNodeTestSession(t, t.Context(), svc)
	events := drainRunner(t, r.Run(t.Context(), nodeTestUser, nodeTestSession, userText("go"), agent.RunConfig{}))
	if diff := cmp.Diff([]map[string]any{{"name": "Alice", "age": 30}}, functionResponses(events, "info")); diff != "" {
		t.Errorf("function responses mismatch (-want +got):\n%s", diff)
	}
}

func TestNodeTool_FailureReachesOnToolErrorCallback(t *testing.T) {
	boom := errors.New("boom")
	node, err := workflow.NewFunctionNodeWithSchema("fails",
		func(ctx agent.Context, input map[string]any) (string, error) { return "", boom },
		objectSchema(nil), nil, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	var seen error
	m := &recordingModel{responses: []*genai.Content{
		nodeToolCall("fails", "fc1", map[string]any{}),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	a, err := llmagent.New(llmagent.Config{
		Name:  "root",
		Model: m,
		Tools: []tool.Tool{mustNodeTool(t, workflow.NodeToolConfig{Node: node})},
		OnToolErrorCallbacks: []llmagent.OnToolErrorCallback{
			func(ctx agent.Context, t tool.Tool, args map[string]any, err error) (map[string]any, error) {
				seen = err
				return map[string]any{"handled": true}, nil
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	svc := session.InMemoryService()
	r := newNodeTestRunner(t, a, svc)
	newNodeTestSession(t, t.Context(), svc)
	events := drainRunner(t, r.Run(t.Context(), nodeTestUser, nodeTestSession, userText("go"), agent.RunConfig{}))
	if seen != boom {
		t.Errorf("on-tool-error callback got %v, want the node's own error", seen)
	}
	if diff := cmp.Diff([]map[string]any{{"handled": true}}, functionResponses(events, "fails")); diff != "" {
		t.Errorf("function responses mismatch (-want +got):\n%s", diff)
	}
}

func TestNodeTool_HITLPauseAndResume(t *testing.T) {
	var runs atomic.Int32
	asker := workflow.NewDynamicNode[any, any]("asker",
		func(ctx agent.Context, input any, emit func(*session.Event) error) (any, error) {
			runs.Add(1)
			id := "ask:" + ctx.Path()
			if v, ok := ctx.ResumedInput(id); ok {
				return v, nil
			}
			if err := emit(workflow.NewRequestInputEvent(ctx, session.RequestInput{InterruptID: id, Message: "name?"})); err != nil {
				return nil, err
			}
			return nil, workflow.ErrNodeInterrupted
		},
		workflow.NodeConfig{RerunOnResume: new(true)})
	inner, err := workflow.NewWorkflowNode("collect_wf", workflow.Chain(workflow.Start, asker))
	if err != nil {
		t.Fatal(err)
	}
	// A WorkflowNode has no input schema of its own; give the tool one.
	innerWithSchema := &schemaNode{Node: inner, in: mustResolve(t, objectSchema(nil))}

	m := &recordingModel{responses: []*genai.Content{
		nodeToolCall("collect", "fc1", map[string]any{}),
		genai.NewContentFromText("thanks", genai.RoleModel),
	}}
	svc := session.InMemoryService()
	r := newNodeTestRunner(t, newNodeToolAgent(t, m, mustNodeTool(t, workflow.NodeToolConfig{Node: innerWithSchema, Name: "collect"})), svc)
	newNodeTestSession(t, t.Context(), svc)

	turn1 := drainRunner(t, r.Run(t.Context(), nodeTestUser, nodeTestSession, userText("start"), agent.RunConfig{}))
	callID, callName := findLongRunningInterrupt(turn1)
	if callName != workflow.WorkflowInputFunctionCallName {
		t.Fatalf("turn 1 raised no input request; events:\n%s", debugEvents(turn1))
	}
	if got := functionResponses(turn1, "collect"); len(got) != 0 {
		t.Errorf("turn 1 answered the paused call: %v", got)
	}
	if got := m.requestCount(); got != 1 {
		t.Errorf("model requests after turn 1 = %d, want 1", got)
	}

	turn2 := drainRunner(t, r.Run(t.Context(), nodeTestUser, nodeTestSession, resumeContent(callID, callName, "Alice"), agent.RunConfig{}))
	if diff := cmp.Diff([]map[string]any{{"result": "Alice"}}, functionResponses(turn2, "collect")); diff != "" {
		t.Errorf("turn 2 function responses mismatch (-want +got):\n%s\nevents:\n%s", diff, debugEvents(turn2))
	}
	if got := m.requestCount(); got != 2 {
		t.Errorf("model requests after turn 2 = %d, want 2", got)
	}
}

func TestNewNodeTool_Rejects(t *testing.T) {
	a := newNodeToolAgent(t, &recordingModel{responses: []*genai.Content{genai.NewContentFromText("x", genai.RoleModel)}})
	agentNode, err := workflow.NewAgentNode(a, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	wf, err := workflow.NewWorkflowNode("no_schema_wf", nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		node workflow.Node
		want string
	}{
		{"agent", agentNode, "cannot be wrapped as a NodeTool"},
		{"no input schema", wf, "does not have an input_schema defined"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := workflow.NewNodeTool(workflow.NodeToolConfig{Node: tc.node})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("NewNodeTool() error = %v, want one containing %q", err, tc.want)
			}
		})
	}
}

// schemaNode is a node with an input schema added.
type schemaNode struct {
	workflow.Node
	in *jsonschema.Resolved
}

func (n *schemaNode) InputSchema() *jsonschema.Resolved { return n.in }

func (n *schemaNode) ValidateInput(in any) (any, error) {
	if err := n.in.Validate(in); err != nil {
		return nil, err
	}
	return in, nil
}

func mustResolve(t *testing.T, s *jsonschema.Schema) *jsonschema.Resolved {
	t.Helper()
	r, err := s.Resolve(nil)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// handoffAsker asks for input under a minted interrupt id and does not
// rerun on resume: the workflow hands the answer to its successor.
type handoffAsker struct{ workflow.BaseNode }

func (n *handoffAsker) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		yield(workflow.NewRequestInputEvent(ctx, session.RequestInput{Message: "name?"}), nil)
	}
}

func TestNodeTool_HITLHandoffResume(t *testing.T) {
	asker := &handoffAsker{BaseNode: workflow.NewBaseNode("asker", "", workflow.NodeConfig{})}
	format := workflow.NewFunctionNode("format", func(ctx agent.Context, input any) (string, error) {
		m, _ := input.(map[string]any)
		name, _ := m["name"].(string)
		return "hello " + name, nil
	}, workflow.NodeConfig{})
	inner, err := workflow.NewWorkflowNode("collect_wf", workflow.Chain(workflow.Start, asker, format))
	if err != nil {
		t.Fatal(err)
	}
	m := &recordingModel{responses: []*genai.Content{
		nodeToolCall("collect", "fc1", map[string]any{}),
		genai.NewContentFromText("thanks", genai.RoleModel),
	}}
	svc := session.InMemoryService()
	nt := mustNodeTool(t, workflow.NodeToolConfig{Node: &schemaNode{Node: inner, in: mustResolve(t, objectSchema(nil))}, Name: "collect"})
	r := newNodeTestRunner(t, newNodeToolAgent(t, m, nt), svc)
	newNodeTestSession(t, t.Context(), svc)

	turn1 := drainRunner(t, r.Run(t.Context(), nodeTestUser, nodeTestSession, userText("start"), agent.RunConfig{}))
	callID, callName := findLongRunningInterrupt(turn1)
	if callName != workflow.WorkflowInputFunctionCallName {
		t.Fatalf("turn 1 raised no input request; events:\n%s", debugEvents(turn1))
	}
	turn2 := drainRunner(t, r.Run(t.Context(), nodeTestUser, nodeTestSession,
		&genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
			ID: callID, Name: callName, Response: map[string]any{"name": "Alice"},
		}}}}, agent.RunConfig{}))
	if diff := cmp.Diff([]map[string]any{{"result": "hello Alice"}}, functionResponses(turn2, "collect")); diff != "" {
		t.Errorf("turn 2 function responses mismatch (-want +got):\n%s\nevents:\n%s", diff, debugEvents(turn2))
	}
}

// An LLM agent placed as a workflow node runs its node tools too: the agent
// node's context carries a scheduler for them.
func TestNodeTool_AgentInsideWorkflow(t *testing.T) {
	analyze, err := workflow.NewFunctionNodeWithSchema("analyze",
		func(ctx agent.Context, input map[string]any) (map[string]any, error) {
			return map[string]any{"rows": 42}, nil
		},
		objectSchema(map[string]*jsonschema.Schema{"query": {Type: "string"}}, "query"), nil,
		workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	m := &recordingModel{responses: []*genai.Content{
		nodeToolCall("analyze", "fc1", map[string]any{"query": "sales"}),
		genai.NewContentFromText("All done.", genai.RoleModel),
	}}
	worker := newNodeToolAgent(t, m, mustNodeTool(t, workflow.NodeToolConfig{Node: analyze}))
	workerNode, err := workflow.NewAgentNode(worker, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	r := newWorkflowRunner(t, workflow.Chain(workflow.Start, workerNode))
	events := drainRunner(t, r.Run(t.Context(), nodeTestUser, nodeTestSession, userText("run sales"), agent.RunConfig{}))
	if diff := cmp.Diff([]map[string]any{{"rows": 42}}, functionResponses(events, "analyze")); diff != "" {
		t.Errorf("function responses mismatch (-want +got):\n%s\nevents:\n%s", diff, debugEvents(events))
	}
}
