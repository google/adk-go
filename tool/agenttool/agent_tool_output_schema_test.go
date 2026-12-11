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

package agenttool_test

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/loopagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

var reportSchema = &genai.Schema{
	Type: genai.TypeObject,
	Properties: map[string]*genai.Schema{
		"summary": {Type: genai.TypeString},
		"sources": {Type: genai.TypeInteger},
	},
	Required: []string{"summary", "sources"},
}

// replyAgent is an LLM agent named name that answers each call with the
// next of replies.
func replyAgent(t *testing.T, name string, outputSchema *genai.Schema, replies ...string) agent.Agent {
	t.Helper()
	var turns []*genai.Content
	for _, r := range replies {
		turns = append(turns, genai.NewContentFromText(r, genai.RoleModel))
	}
	a, err := llmagent.New(llmagent.Config{
		Name:         name,
		Description:  name,
		OutputSchema: outputSchema,
		Model:        &scriptedTurnModel{turns: turns},
	})
	if err != nil {
		t.Fatalf("llmagent.New(%q) error = %v", name, err)
	}
	return a
}

func sequential(t *testing.T, name string, subs ...agent.Agent) agent.Agent {
	t.Helper()
	a, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{Name: name, Description: name, SubAgents: subs},
	})
	if err != nil {
		t.Fatalf("sequentialagent.New(%q) error = %v", name, err)
	}
	return a
}

func runAgentToolDirect(t *testing.T, wrapped agent.Agent) (map[string]any, error) {
	t.Helper()
	toolImpl, ok := agenttool.New(wrapped, nil).(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("agentTool does not implement FunctionTool")
	}
	return toolImpl.Run(createToolContext(t, wrapped), map[string]any{"request": "go"})
}

// A composite agent's result is validated against the output schema of its
// last sub-agent, resolved through nested composite agents.
func TestAgentTool_Run_CompositeOutputSchema(t *testing.T) {
	t.Run("sequential_last_sub_agent_schema_object_is_the_result", func(t *testing.T) {
		pipeline := sequential(t, "pipeline",
			replyAgent(t, "parser", nil, "parsed topic"),
			replyAgent(t, "formatter", reportSchema, `{"summary": "Go concurrency", "sources": 3}`),
		)

		got, err := runAgentToolDirect(t, pipeline)
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		want := map[string]any{"summary": "Go concurrency", "sources": float64(3)}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run() result mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("nested_sequential_over_loop_uses_deepest_last_schema", func(t *testing.T) {
		loop, err := loopagent.New(loopagent.Config{
			AgentConfig:   agent.Config{Name: "refine", SubAgents: []agent.Agent{replyAgent(t, "writer", reportSchema, `{"summary": "draft", "sources": 1}`)}},
			MaxIterations: 1,
		})
		if err != nil {
			t.Fatalf("loopagent.New() error = %v", err)
		}
		pipeline := sequential(t, "pipeline", replyAgent(t, "parser", nil, "parsed"), loop)

		got, err := runAgentToolDirect(t, pipeline)
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		want := map[string]any{"summary": "draft", "sources": float64(1)}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run() result mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("first_sub_agent_schema_is_ignored_when_last_has_none", func(t *testing.T) {
		pipeline := sequential(t, "pipeline",
			replyAgent(t, "formatter", reportSchema, `{"summary": "early", "sources": 1}`),
			replyAgent(t, "narrator", nil, "plain closing text"),
		)

		got, err := runAgentToolDirect(t, pipeline)
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if diff := cmp.Diff(map[string]any{"result": "plain closing text"}, got); diff != "" {
			t.Errorf("Run() result mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("last_sub_agent_schema_mismatch_fails_the_call", func(t *testing.T) {
		pipeline := sequential(t, "pipeline",
			replyAgent(t, "parser", nil, "parsed"),
			replyAgent(t, "formatter", reportSchema, `{"summary": "no sources"}`),
		)

		got, err := runAgentToolDirect(t, pipeline)
		if got != nil {
			t.Errorf("Run() result = %v, want nil", got)
		}
		const wantSub = "output validation failed for sub-agent pipeline"
		if err == nil || !strings.Contains(err.Error(), wantSub) {
			t.Errorf("Run() error = %v, want substring %q", err, wantSub)
		}
	})

	t.Run("sequential_last_sub_agent_fenced_json_is_parsed", func(t *testing.T) {
		pipeline := sequential(t, "pipeline",
			replyAgent(t, "parser", nil, "parsed topic"),
			replyAgent(t, "formatter", reportSchema, "```json\n{\"summary\": \"Go concurrency\", \"sources\": 3}\n```"),
		)

		got, err := runAgentToolDirect(t, pipeline)
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		want := map[string]any{"summary": "Go concurrency", "sources": float64(3)}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run() result mismatch (-want +got):\n%s", diff)
		}
	})
}

// A value of any type the output schema allows is the result: an object as
// it is, anything else under "result".
func TestAgentTool_Run_OutputSchemaNonObject(t *testing.T) {
	tests := []struct {
		name   string
		schema *genai.Schema
		reply  string
		want   map[string]any
	}{
		{
			name: "array_of_objects",
			schema: &genai.Schema{
				Type: genai.TypeArray,
				Items: &genai.Schema{
					Type:       genai.TypeObject,
					Properties: map[string]*genai.Schema{"item": {Type: genai.TypeString}},
					Required:   []string{"item"},
				},
			},
			reply: `[{"item": "a"}, {"item": "b"}]`,
			want:  map[string]any{"result": []any{map[string]any{"item": "a"}, map[string]any{"item": "b"}}},
		},
		{
			name:   "scalar_integer",
			schema: &genai.Schema{Type: genai.TypeInteger},
			reply:  "42",
			want:   map[string]any{"result": float64(42)},
		},
		{
			name: "nullable_object_null",
			schema: &genai.Schema{
				Type:       genai.TypeObject,
				Properties: map[string]*genai.Schema{"k": {Type: genai.TypeString}},
				Nullable:   new(true),
			},
			reply: "null",
			want:  map[string]any{"result": nil},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := runAgentToolDirect(t, replyAgent(t, "typed", tt.schema, tt.reply))
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("Run() result mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Through a runner, a composite agent's schema mismatch reaches the calling
// model as the tool's error response.
func TestAgentTool_CompositeOutputSchemaMismatchThroughRunner(t *testing.T) {
	pipeline := sequential(t, "pipeline",
		replyAgent(t, "parser", nil, "parsed"),
		replyAgent(t, "formatter", reportSchema, `["not", "an", "object"]`),
	)
	parent, err := llmagent.New(llmagent.Config{
		Name: "coordinator",
		Model: &scriptedTurnModel{turns: []*genai.Content{
			callTurn("c1", "pipeline", map[string]any{"request": "research"}),
			genai.NewContentFromText("done", genai.RoleModel),
		}},
		Tools: []tool.Tool{agenttool.New(pipeline, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             parent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	var responses []map[string]any
	for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "pipeline" {
				responses = append(responses, p.FunctionResponse.Response)
			}
		}
	}

	if len(responses) != 1 {
		t.Fatalf("pipeline responses = %v, want 1", responses)
	}
	errText, _ := responses[0]["error"].(string)
	const wantSub = "output validation failed for sub-agent pipeline: output type mismatch"
	if !strings.Contains(errText, wantSub) {
		t.Errorf("pipeline response = %v, want an error containing %q", responses[0], wantSub)
	}
}

// With SkipSummarization, an output schema validation failure clears the flag
// so the parent model receives the error on its next turn instead of ending
// the run on an empty event.
func TestAgentTool_CompositeOutputSchemaMismatchWithSkipSummarizationReachesParent(t *testing.T) {
	pipeline := sequential(t, "pipeline",
		replyAgent(t, "parser", nil, "parsed"),
		replyAgent(t, "formatter", reportSchema, `{"summary": "no sources"}`),
	)
	parentLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			callTurn("c1", "pipeline", map[string]any{"request": "research"}),
			genai.NewContentFromText("handled validation error", genai.RoleModel),
		},
	}
	parent, err := llmagent.New(llmagent.Config{
		Name:  "coordinator",
		Model: parentLLM,
		Tools: []tool.Tool{agenttool.New(pipeline, &agenttool.Config{SkipSummarization: true})},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             parent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	var lastEvent *session.Event
	for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		lastEvent = ev
	}

	if got := len(parentLLM.Requests); got != 2 {
		t.Fatalf("parent model requests = %d, want 2 (the second carrying the validation error)", got)
	}
	const wantErr = "output validation failed for sub-agent pipeline"
	if !requestHasFunctionResponseError(parentLLM.Requests[1], wantErr) {
		t.Errorf("second parent model request does not carry %q", wantErr)
	}
	if lastEvent == nil || lastEvent.Content == nil || len(lastEvent.Content.Parts) != 1 || lastEvent.Content.Parts[0].Text != "handled validation error" {
		t.Errorf("final event = %+v, want parent reply %q", lastEvent, "handled validation error")
	}
}
