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
	"context"
	"errors"
	"iter"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

// requestCountingModel wraps a scriptedTurnModel and counts its calls.
type requestCountingModel struct {
	scriptedTurnModel
	mu    sync.Mutex
	calls int
}

func (m *requestCountingModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	m.mu.Lock()
	m.calls++
	m.mu.Unlock()
	return m.scriptedTurnModel.GenerateContent(ctx, req, stream)
}

func (m *requestCountingModel) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

// replyModel answers each call with the next of its responses.
type replyModel struct {
	mu        sync.Mutex
	responses []*model.LLMResponse
}

func (m *replyModel) Name() string { return "reply-model" }

func (m *replyModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *replyModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.mu.Lock()
		if len(m.responses) == 0 {
			m.mu.Unlock()
			yield(nil, errors.New("replyModel: out of responses"))
			return
		}
		resp := m.responses[0]
		m.responses = m.responses[1:]
		m.mu.Unlock()
		yield(resp, nil)
	}
}

// panickingModel panics when asked to generate content.
type panickingModel struct{}

func (panickingModel) Name() string                     { return "panicking-model" }
func (panickingModel) Capabilities() model.Capabilities { return model.Capabilities{} }
func (panickingModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(func(*model.LLMResponse, error) bool) {
		panic("model crashed")
	}
}

func newSkipTestAgent(t *testing.T, cfg llmagent.Config) agent.Agent {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q) error = %v", cfg.Name, err)
	}
	return a
}

// A failure after the arguments were accepted reaches the calling model,
// which then answers on a second turn, even with SkipSummarization set.
func TestAgentTool_SkipSummarizationErrorsReachCallingModel(t *testing.T) {
	summarySchema := &genai.Schema{
		Type:       genai.TypeObject,
		Properties: map[string]*genai.Schema{"summary": {Type: genai.TypeString}},
		Required:   []string{"summary"},
	}
	invalidJSONChild := func(t *testing.T) agent.Agent {
		return newSkipTestAgent(t, llmagent.Config{
			Name:         "bad_child",
			Description:  "structured child",
			OutputSchema: summarySchema,
			Model: &replyModel{responses: []*model.LLMResponse{{
				Content:      genai.NewContentFromText("not valid json", genai.RoleModel),
				FinishReason: genai.FinishReasonStop,
			}}},
		})
	}

	panickingChild := func(t *testing.T) agent.Agent {
		child, err := agent.New(agent.Config{
			Name:        "bad_child",
			Description: "panicking child",
			Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(func(*session.Event, error) bool) {
					panic("sub-agent crashed")
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}
		return child
	}

	tests := []struct {
		name              string
		cfg               *agenttool.Config
		presetBeforeTool  bool
		args              map[string]any
		makeChild         func(t *testing.T) agent.Agent
		wantErrRespSubstr string
	}{
		{
			name:              "output_schema_validation_error",
			cfg:               &agenttool.Config{SkipSummarization: true},
			makeChild:         invalidJSONChild,
			wantErrRespSubstr: "output validation failed for sub-agent bad_child:",
		},
		{
			name: "nested_iterator_error",
			cfg:  &agenttool.Config{SkipSummarization: true},
			makeChild: func(t *testing.T) agent.Agent {
				child, err := agent.New(agent.Config{
					Name:        "bad_child",
					Description: "failing iterator child",
					Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return func(yield func(*session.Event, error) bool) {
							yield(nil, errors.New("nested stream broke"))
						}
					},
				})
				if err != nil {
					t.Fatalf("agent.New() error = %v", err)
				}
				return child
			},
			wantErrRespSubstr: "error during execution of sub-agent bad_child: nested stream broke",
		},
		{
			name: "error_code_event",
			cfg:  &agenttool.Config{SkipSummarization: true},
			makeChild: func(t *testing.T) agent.Agent {
				return newSkipTestAgent(t, llmagent.Config{
					Name:        "bad_child",
					Description: "error code child",
					Model: &replyModel{responses: []*model.LLMResponse{{
						ErrorCode:    "SAFETY",
						FinishReason: genai.FinishReasonSafety,
					}}},
				})
			},
			wantErrRespSubstr: `error from sub-agent "bad_child" (code: "SAFETY", message: "")`,
		},
		{
			name:              "skip_summarization_set_by_callback_is_cleared",
			cfg:               &agenttool.Config{SkipSummarization: false},
			presetBeforeTool:  true,
			makeChild:         invalidJSONChild,
			wantErrRespSubstr: "output validation failed for sub-agent bad_child:",
		},
		{
			name:              "callback_preset_cleared_on_invalid_args",
			cfg:               &agenttool.Config{SkipSummarization: false},
			presetBeforeTool:  true,
			args:              map[string]any{"wrong": "go"},
			makeChild:         invalidJSONChild,
			wantErrRespSubstr: "missing required argument 'request' for agent bad_child",
		},
		{
			name:              "panicking_child",
			cfg:               &agenttool.Config{SkipSummarization: true},
			makeChild:         panickingChild,
			wantErrRespSubstr: "failed with an internal error.",
		},
		{
			name:              "panicking_child_with_callback_preset",
			cfg:               &agenttool.Config{SkipSummarization: false},
			presetBeforeTool:  true,
			makeChild:         panickingChild,
			wantErrRespSubstr: "failed with an internal error.",
		},
		{
			name: "panicking_sequential_child",
			cfg:  &agenttool.Config{SkipSummarization: true},
			makeChild: func(t *testing.T) agent.Agent {
				inner := newSkipTestAgent(t, llmagent.Config{
					Name:  "inner_llm",
					Model: panickingModel{},
				})
				seq, err := sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{
						Name:      "bad_child",
						SubAgents: []agent.Agent{inner},
					},
				})
				if err != nil {
					t.Fatalf("sequentialagent.New() error = %v", err)
				}
				return seq
			},
			wantErrRespSubstr: "failed with an internal error.",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var toolErrCalls atomic.Int32
			callArgs := tc.args
			if callArgs == nil {
				callArgs = map[string]any{"request": "go"}
			}
			parentModel := &requestCountingModel{scriptedTurnModel: scriptedTurnModel{turns: []*genai.Content{
				callTurn("call_1", "bad_child", callArgs),
				genai.NewContentFromText("recovered from tool error", genai.RoleModel),
			}}}
			var beforeToolCbs []llmagent.BeforeToolCallback
			if tc.presetBeforeTool {
				beforeToolCbs = append(beforeToolCbs, func(tctx agent.Context, _ tool.Tool, _ map[string]any) (map[string]any, error) {
					tctx.Actions().SkipSummarization = true
					return nil, nil
				})
			}
			parent := newSkipTestAgent(t, llmagent.Config{
				Name:                "skip_root",
				Description:         "parent agent",
				Model:               parentModel,
				Tools:               []tool.Tool{agenttool.New(tc.makeChild(t), tc.cfg)},
				BeforeToolCallbacks: beforeToolCbs,
				OnToolErrorCallbacks: []llmagent.OnToolErrorCallback{
					func(agent.Context, tool.Tool, map[string]any, error) (map[string]any, error) {
						toolErrCalls.Add(1)
						return nil, nil
					},
				},
			})
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             parent,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatalf("runner.New() error = %v", err)
			}

			var lastText string
			var funcResp map[string]any
			var funcRespSkip bool
			for ev, runErr := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
				if runErr != nil {
					t.Fatalf("Runner.Run() error = %v", runErr)
				}
				if ev.Content == nil {
					continue
				}
				for _, p := range ev.Content.Parts {
					if p.FunctionResponse != nil && p.FunctionResponse.Name == "bad_child" {
						funcResp = p.FunctionResponse.Response
						funcRespSkip = ev.Actions.SkipSummarization
					}
					if p.Text != "" {
						lastText = p.Text
					}
				}
			}

			if funcRespSkip {
				t.Error("function response event Actions.SkipSummarization = true, want false")
			}
			if got := parentModel.callCount(); got != 2 {
				t.Fatalf("parent model calls = %d, want 2 so the tool error reaches the parent model", got)
			}
			if got := toolErrCalls.Load(); got != 1 {
				t.Errorf("OnToolErrorCallbacks count = %d, want 1", got)
			}
			errText, _ := funcResp["error"].(string)
			if !strings.Contains(errText, tc.wantErrRespSubstr) {
				t.Errorf("FunctionResponse = %v, want an error containing %q", funcResp, tc.wantErrRespSubstr)
			}
			if lastText != "recovered from tool error" {
				t.Errorf("last text = %q, want %q", lastText, "recovered from tool error")
			}
		})
	}
}

// A failing call clears SkipSummarization before OnToolErrorCallbacks run,
// so a fallback map goes to the calling model unless the callback sets
// SkipSummarization again.
func TestAgentTool_SkipSummarizationOnToolErrorRecovery(t *testing.T) {
	summarySchema := &genai.Schema{
		Type:       genai.TypeObject,
		Properties: map[string]*genai.Schema{"summary": {Type: genai.TypeString}},
		Required:   []string{"summary"},
	}
	tests := []struct {
		name           string
		reenableSkip   bool
		wantModelCalls int
		wantSkip       bool
		wantLastText   string
	}{
		{
			name:           "clears_flag_by_default",
			reenableSkip:   false,
			wantModelCalls: 2,
			wantSkip:       false,
			wantLastText:   "model summarized fallback",
		},
		{
			name:           "callback_can_reenable",
			reenableSkip:   true,
			wantModelCalls: 1,
			wantSkip:       true,
			wantLastText:   "service unavailable",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			child := newSkipTestAgent(t, llmagent.Config{
				Name:         "bad_child",
				Description:  "structured child",
				OutputSchema: summarySchema,
				Model: &replyModel{responses: []*model.LLMResponse{{
					Content:      genai.NewContentFromText("not valid json", genai.RoleModel),
					FinishReason: genai.FinishReasonStop,
				}}},
			})
			parentModel := &requestCountingModel{scriptedTurnModel: scriptedTurnModel{turns: []*genai.Content{
				callTurn("call_1", "bad_child", map[string]any{"request": "go"}),
				genai.NewContentFromText("model summarized fallback", genai.RoleModel),
			}}}
			var skipSeenInCallback bool
			parent := newSkipTestAgent(t, llmagent.Config{
				Name:        "skip_root",
				Description: "parent agent",
				Model:       parentModel,
				Tools:       []tool.Tool{agenttool.New(child, &agenttool.Config{SkipSummarization: true})},
				OnToolErrorCallbacks: []llmagent.OnToolErrorCallback{
					func(tctx agent.Context, _ tool.Tool, _ map[string]any, _ error) (map[string]any, error) {
						skipSeenInCallback = tctx.Actions().SkipSummarization
						if tc.reenableSkip {
							tctx.Actions().SkipSummarization = true
						}
						return map[string]any{"result": "service unavailable"}, nil
					},
				},
			})
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             parent,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatalf("runner.New() error = %v", err)
			}

			var funcRespSkip bool
			var lastText string
			for ev, runErr := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
				if runErr != nil {
					t.Fatalf("Runner.Run() error = %v", runErr)
				}
				if ev.Content == nil {
					continue
				}
				for _, p := range ev.Content.Parts {
					if p.FunctionResponse != nil && p.FunctionResponse.Name == "bad_child" {
						funcRespSkip = ev.Actions.SkipSummarization
					}
					if p.Text != "" {
						lastText = p.Text
					}
				}
			}

			if skipSeenInCallback {
				t.Error("SkipSummarization in OnToolErrorCallback = true, want false")
			}
			if funcRespSkip != tc.wantSkip {
				t.Errorf("function response SkipSummarization = %v, want %v", funcRespSkip, tc.wantSkip)
			}
			if got := parentModel.callCount(); got != tc.wantModelCalls {
				t.Errorf("parent model calls = %d, want %d", got, tc.wantModelCalls)
			}
			if lastText != tc.wantLastText {
				t.Errorf("last text = %q, want %q", lastText, tc.wantLastText)
			}
		})
	}
}

// noActionsToolContext is a tool context whose Actions is nil.
type noActionsToolContext struct {
	agent.StrictContextMock
	state session.State
}

func (c *noActionsToolContext) AppName() string                      { return "app" }
func (c *noActionsToolContext) UserID() string                       { return "u" }
func (c *noActionsToolContext) State() session.State                 { return c.state }
func (c *noActionsToolContext) ReadonlyState() session.ReadonlyState { return c.state }
func (c *noActionsToolContext) Artifacts() agent.Artifacts           { return nil }
func (c *noActionsToolContext) Actions() *session.EventActions       { return nil }
func (c *noActionsToolContext) Memory() agent.Memory                 { return nil }

func TestAgentTool_SkipSummarizationWithoutActions(t *testing.T) {
	okChild, err := agent.New(agent.Config{
		Name: "ok_child",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = "ok_child"
				ev.Content = genai.NewContentFromText("done", genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	tl, ok := agenttool.New(okChild, &agenttool.Config{SkipSummarization: true}).(interface {
		Run(agent.Context, any) (map[string]any, error)
	})
	if !ok {
		t.Fatal("agent tool has no Run method")
	}
	created, err := session.InMemoryService().Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u"})
	if err != nil {
		t.Fatalf("session Create() error = %v", err)
	}
	ctx := &noActionsToolContext{StrictContextMock: agent.NewStrictContextMock(t.Context()), state: created.Session.State()}

	res, err := tl.Run(ctx, map[string]any{"request": "go"})
	if err != nil {
		t.Fatalf("Run() error = %v, want nil", err)
	}
	if diff := cmp.Diff(map[string]any{"result": "done"}, res); diff != "" {
		t.Errorf("Run() result diff (-want +got):\n%s", diff)
	}
	if _, err := tl.Run(ctx, "bad-args"); err == nil {
		t.Error("Run() with non-map args error = nil, want an error")
	}
}
