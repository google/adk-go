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
	"fmt"
	"iter"
	"maps"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

// requestFuncModel answers each call with the response its function returns
// for the request.
type requestFuncModel func(ctx context.Context, req *model.LLMRequest) (*model.LLMResponse, error)

func (m requestFuncModel) Name() string { return "request-func-model" }

func (m requestFuncModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m requestFuncModel) GenerateContent(ctx context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(m(ctx, req))
	}
}

func finalTextResponse(text string) *model.LLMResponse {
	return &model.LLMResponse{Content: genai.NewContentFromText(text, genai.RoleModel), FinishReason: genai.FinishReasonStop}
}

func newStateTestAgent(t *testing.T, cfg llmagent.Config) agent.Agent {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q) error = %v", cfg.Name, err)
	}
	return a
}

type mapReadonlyState map[string]any

func (m mapReadonlyState) Get(k string) (any, error) {
	v, ok := m[k]
	if !ok {
		return nil, session.ErrStateKeyNotExist
	}
	return v, nil
}

func (m mapReadonlyState) All() iter.Seq2[string, any] {
	return maps.All(m)
}

type stubToolContext struct {
	agent.StrictContextMock
	appName       string
	userID        string
	state         session.State
	readonlyState session.ReadonlyState
	actions       *session.EventActions
}

func (c *stubToolContext) AppName() string                      { return c.appName }
func (c *stubToolContext) UserID() string                       { return c.userID }
func (c *stubToolContext) State() session.State                 { return c.state }
func (c *stubToolContext) ReadonlyState() session.ReadonlyState { return c.readonlyState }
func (c *stubToolContext) Artifacts() agent.Artifacts           { return nil }
func (c *stubToolContext) Actions() *session.EventActions       { return c.actions }

func TestAgentTool_SeedsAppNameUserIDAndFilteredState(t *testing.T) {
	t.Run("inherits_parent_app_user_and_overlays_pending_delta", func(t *testing.T) {
		var gotAppName, gotUserID, gotInstruction string
		var gotState map[string]any

		child := newStateTestAgent(t, llmagent.Config{
			Name:        "child_agent",
			Description: "reads seeded state",
			Instruction: "vals={committed},{overridden},{pending}",
			BeforeAgentCallbacks: []agent.BeforeAgentCallback{
				func(ctx agent.Context) (*genai.Content, error) {
					gotAppName = ctx.AppName()
					gotUserID = ctx.UserID()
					gotState = maps.Collect(ctx.ReadonlyState().All())
					return nil, nil
				},
			},
			Model: requestFuncModel(func(_ context.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
				if req.Config != nil && req.Config.SystemInstruction != nil && len(req.Config.SystemInstruction.Parts) > 0 {
					gotInstruction = req.Config.SystemInstruction.Parts[0].Text
				}
				return finalTextResponse("child done"), nil
			}),
		})

		parent := newStateTestAgent(t, llmagent.Config{
			Name: "parent_agent",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c1", "child_agent", map[string]any{"request": "check"}),
				genai.NewContentFromText("parent done", genai.RoleModel),
			}},
			BeforeToolCallbacks: []llmagent.BeforeToolCallback{
				func(ctx agent.Context, _ tool.Tool, _ map[string]any) (map[string]any, error) {
					ctx.Actions().StateDelta["overridden"] = "new"
					ctx.Actions().StateDelta["pending"] = "p1"
					ctx.Actions().StateDelta["app:pending_app"] = "g2"
					ctx.Actions().StateDelta["user:pending_user"] = "u2"
					ctx.Actions().StateDelta["_adk_pending"] = "drop_pending"
					ctx.Actions().StateDelta["temp:parent_temp"] = "keep_temp"
					ctx.Actions().StateDelta["temp:_adk_pending"] = "drop_temp_adk"
					return nil, nil
				},
			},
			Tools: []tool.Tool{agenttool.New(child, nil)},
		})

		svc := session.InMemoryService()
		created, err := svc.Create(t.Context(), &session.CreateRequest{
			AppName: "parent_app",
			UserID:  "user_42",
			State: map[string]any{
				"committed":       "v1",
				"overridden":      "old",
				"_adk_committed":  "drop_committed",
				"app:global":      "g1",
				"app:_adk_scoped": "keep_scoped",
				"user:pref":       "u1",
			},
		})
		if err != nil {
			t.Fatalf("Create() error = %v", err)
		}

		r, err := runner.New(runner.Config{
			AppName:        "parent_app",
			Agent:          parent,
			SessionService: svc,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		for _, err := range r.Run(t.Context(), "user_42", created.Session.ID(), genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
		}

		if gotAppName != "parent_app" {
			t.Errorf("child AppName() = %q, want %q", gotAppName, "parent_app")
		}
		if gotUserID != "user_42" {
			t.Errorf("child UserID() = %q, want %q", gotUserID, "user_42")
		}
		wantState := map[string]any{
			"committed":         "v1",
			"overridden":        "new",
			"pending":           "p1",
			"app:global":        "g1",
			"app:pending_app":   "g2",
			"app:_adk_scoped":   "keep_scoped",
			"user:pref":         "u1",
			"user:pending_user": "u2",
			"temp:parent_temp":  "keep_temp",
		}
		if diff := cmp.Diff(wantState, gotState); diff != "" {
			t.Errorf("child seeded state diff (-want +got):\n%s", diff)
		}
		if !strings.Contains(gotInstruction, "vals=v1,new,p1") {
			t.Errorf("child system instruction = %q, want substring %q", gotInstruction, "vals=v1,new,p1")
		}
	})

	t.Run("empty_app_name_and_nil_state_fallback", func(t *testing.T) {
		var gotAppName, gotUserID string
		var gotState map[string]any

		child, err := agent.New(agent.Config{
			Name:        "child_agent",
			Description: "custom child",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					cb := agent.NewCallbackContext(ctx, nil)
					gotAppName = cb.AppName()
					gotUserID = cb.UserID()
					gotState = maps.Collect(cb.ReadonlyState().All())
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "child_agent"
					ev.Content = genai.NewContentFromText("fallback ok", genai.RoleModel)
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}

		toolImpl, ok := agenttool.New(child, nil).(runnableAgentTool)
		if !ok {
			t.Fatal("agentTool does not implement runnableAgentTool")
		}
		stubCtx := &stubToolContext{
			StrictContextMock: agent.NewStrictContextMock(t.Context()),
			appName:           "",
			userID:            "u",
			state:             nil,
			readonlyState: mapReadonlyState{
				"seed_k":      "seed_v",
				"_adk_hidden": "drop",
			},
			actions: &session.EventActions{StateDelta: map[string]any{}},
		}

		res, err := toolImpl.Run(stubCtx, map[string]any{"request": "go"})
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if diff := cmp.Diff(map[string]any{"result": "fallback ok"}, res); diff != "" {
			t.Errorf("Run() result diff (-want +got):\n%s", diff)
		}
		if gotAppName != "child_agent" {
			t.Errorf("child AppName() = %q, want %q", gotAppName, "child_agent")
		}
		if gotUserID != "u" {
			t.Errorf("child UserID() = %q, want %q", gotUserID, "u")
		}
		if diff := cmp.Diff(map[string]any{"seed_k": "seed_v"}, gotState); diff != "" {
			t.Errorf("child fallback state diff (-want +got):\n%s", diff)
		}
	})
}

type streamingChunkModel struct {
	sawStream bool
	steps     []struct {
		resp *model.LLMResponse
		err  error
	}
}

func (m *streamingChunkModel) Name() string { return "streaming-chunk-model" }

func (m *streamingChunkModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *streamingChunkModel) GenerateContent(_ context.Context, _ *model.LLMRequest, useStream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.sawStream = useStream
		for _, step := range m.steps {
			if !yield(step.resp, step.err) {
				return
			}
		}
	}
}

func TestAgentTool_ForwardsNestedStateDelta(t *testing.T) {
	t.Run("event_order_scoped_keys_and_parent_visibility", func(t *testing.T) {
		child, err := agent.New(agent.Config{
			Name:        "child_agent",
			Description: "emits multiple state deltas",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					ev1 := session.NewEvent(ctx, ctx.InvocationID())
					ev1.Author = "child_agent"
					ev1.Actions.StateDelta = map[string]any{
						"seq":            "first",
						"app:cfg":        "v_app",
						"temp:child_tmp": "only_child",
						"nil_key":        "initial",
					}
					if !yield(ev1, nil) {
						return
					}
					ev2 := session.NewEvent(ctx, ctx.InvocationID())
					ev2.Author = "child_agent"
					ev2.Actions.StateDelta = map[string]any{
						"seq":         "second",
						"user:theme":  "dark",
						"_adk_return": "kept",
						"nil_key":     nil,
					}
					ev2.Content = genai.NewContentFromText("child done", genai.RoleModel)
					yield(ev2, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}

		var (
			afterToolDelta        map[string]any
			tempLookupErr         error
			fnRespDelta           map[string]any
			secondTurnInstruction string
			turnCount             int
		)

		parent := newStateTestAgent(t, llmagent.Config{
			Name:        "parent_agent",
			Instruction: "seq={seq} app={app:cfg} user={user:theme}",
			Model: requestFuncModel(func(_ context.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
				turnCount++
				if turnCount == 1 {
					return &model.LLMResponse{
						Content:      callTurn("c1", "child_agent", map[string]any{"request": "update"}),
						FinishReason: genai.FinishReasonStop,
					}, nil
				}
				if req.Config != nil && req.Config.SystemInstruction != nil && len(req.Config.SystemInstruction.Parts) > 0 {
					secondTurnInstruction = req.Config.SystemInstruction.Parts[0].Text
				}
				return finalTextResponse("parent done"), nil
			}),
			AfterToolCallbacks: []llmagent.AfterToolCallback{
				func(ctx agent.Context, _ tool.Tool, _, _ map[string]any, _ error) (map[string]any, error) {
					afterToolDelta = maps.Clone(ctx.Actions().StateDelta)
					_, tempLookupErr = ctx.State().Get("temp:child_tmp")
					return nil, nil
				},
			},
			Tools: []tool.Tool{agenttool.New(child, nil)},
		})

		svc := session.InMemoryService()
		created, err := svc.Create(t.Context(), &session.CreateRequest{
			AppName: "app",
			UserID:  "user_1",
			State: map[string]any{
				"seq":        "init",
				"app:cfg":    "init_app",
				"user:theme": "light",
			},
		})
		if err != nil {
			t.Fatalf("Create() error = %v", err)
		}

		r, err := runner.New(runner.Config{
			AppName:        "app",
			Agent:          parent,
			SessionService: svc,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}

		for ev, err := range r.Run(t.Context(), "user_1", created.Session.ID(), genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
			if len(utils.FunctionResponses(ev.Content)) > 0 {
				fnRespDelta = maps.Clone(ev.Actions.StateDelta)
			}
		}

		wantDelta := map[string]any{
			"seq":         "second",
			"app:cfg":     "v_app",
			"user:theme":  "dark",
			"_adk_return": "kept",
			"nil_key":     nil,
		}
		if diff := cmp.Diff(wantDelta, afterToolDelta); diff != "" {
			t.Errorf("AfterToolCallback StateDelta diff (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(wantDelta, fnRespDelta); diff != "" {
			t.Errorf("function-response event StateDelta diff (-want +got):\n%s", diff)
		}
		if !errors.Is(tempLookupErr, session.ErrStateKeyNotExist) {
			t.Errorf("parent Get(temp:child_tmp) error = %v, want ErrStateKeyNotExist", tempLookupErr)
		}
		if !strings.Contains(secondTurnInstruction, "seq=second app=v_app user=dark") {
			t.Errorf("second turn instruction = %q, want substring %q", secondTurnInstruction, "seq=second app=v_app user=dark")
		}

		stored, err := svc.Get(t.Context(), &session.GetRequest{
			AppName:   "app",
			UserID:    "user_1",
			SessionID: created.Session.ID(),
		})
		if err != nil {
			t.Fatalf("Get() error = %v", err)
		}
		if diff := cmp.Diff(wantDelta, maps.Collect(stored.Session.State().All())); diff != "" {
			t.Errorf("persisted session state diff (-want +got):\n%s", diff)
		}
	})

	t.Run("streaming_llm_child_partial_chunks_do_not_leak_temp_or_uncommitted_delta", func(t *testing.T) {
		t.Run("complete_stream", func(t *testing.T) {
			sm := &streamingChunkModel{
				steps: []struct {
					resp *model.LLMResponse
					err  error
				}{
					{resp: &model.LLMResponse{Content: genai.NewContentFromText("hel", genai.RoleModel), Partial: true}},
					{resp: &model.LLMResponse{Content: genai.NewContentFromText("hello", genai.RoleModel), Partial: false, FinishReason: genai.FinishReasonStop}},
				},
			}
			child := newStateTestAgent(t, llmagent.Config{
				Name:  "streaming_child",
				Model: sm,
				BeforeModelCallbacks: []llmagent.BeforeModelCallback{
					func(ctx agent.Context, _ *model.LLMRequest) (*model.LLMResponse, error) {
						if err := ctx.State().Set("temp:child_only", "secret"); err != nil {
							return nil, err
						}
						if err := ctx.State().Set("kept", "ok"); err != nil {
							return nil, err
						}
						return nil, nil
					},
				},
			})
			tl := agenttool.New(child, nil).(runnableAgentTool)
			res, actions, st, runErr := runToolInParentRunner(t, tl)
			if runErr != nil {
				t.Fatalf("Run() error = %v", runErr)
			}
			if !sm.sawStream {
				t.Fatal("expected StreamingModeSSE to request streaming from child model")
			}
			if diff := cmp.Diff(map[string]any{"result": "hello"}, res); diff != "" {
				t.Errorf("Run() result diff (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(map[string]any{"kept": "ok"}, actions.StateDelta); diff != "" {
				t.Errorf("parent Actions.StateDelta diff (-want +got):\n%s", diff)
			}
			if _, err := st.Get("temp:child_only"); !errors.Is(err, session.ErrStateKeyNotExist) {
				t.Errorf("parent State().Get(temp:child_only) error = %v, want ErrStateKeyNotExist", err)
			}
		})

		t.Run("interrupted_stream", func(t *testing.T) {
			errStreamCut := errors.New("stream cut")
			sm := &streamingChunkModel{
				steps: []struct {
					resp *model.LLMResponse
					err  error
				}{
					{resp: &model.LLMResponse{Content: genai.NewContentFromText("hel", genai.RoleModel), Partial: true}},
					{err: errStreamCut},
				},
			}
			child := newStateTestAgent(t, llmagent.Config{
				Name:  "streaming_child",
				Model: sm,
				BeforeModelCallbacks: []llmagent.BeforeModelCallback{
					func(ctx agent.Context, _ *model.LLMRequest) (*model.LLMResponse, error) {
						if err := ctx.State().Set("temp:child_only", "secret"); err != nil {
							return nil, err
						}
						if err := ctx.State().Set("kept", "ok"); err != nil {
							return nil, err
						}
						return nil, nil
					},
				},
			})
			tl := agenttool.New(child, nil).(runnableAgentTool)
			res, actions, _, runErr := runToolInParentRunner(t, tl)
			if res != nil {
				t.Errorf("Run() result = %v, want nil", res)
			}
			if !errors.Is(runErr, errStreamCut) {
				t.Errorf("Run() error = %v, want wrapping %v", runErr, errStreamCut)
			}
			if diff := cmp.Diff(map[string]any{}, actions.StateDelta); diff != "" {
				t.Errorf("parent Actions.StateDelta on interrupted stream diff (-want +got):\n%s", diff)
			}
		})
	})
}

type failingKeyState struct {
	data      map[string]any
	failKey   string
	failErr   error
	attempted []string
}

func (s *failingKeyState) Get(k string) (any, error) {
	v, ok := s.data[k]
	if !ok {
		return nil, session.ErrStateKeyNotExist
	}
	return v, nil
}

func (s *failingKeyState) Set(k string, v any) error {
	s.attempted = append(s.attempted, k)
	if k == s.failKey {
		return s.failErr
	}
	s.data[k] = v
	return nil
}

func (s *failingKeyState) All() iter.Seq2[string, any] {
	return maps.All(s.data)
}

func TestAgentTool_StateDeltaForwardingErrorsAndOrdering(t *testing.T) {
	t.Run("set_error_wraps_cause_and_stops_sorted", func(t *testing.T) {
		errQuota := errors.New("quota exceeded")
		var secondEventYielded atomic.Bool

		child, err := agent.New(agent.Config{
			Name: "child",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					ev1 := session.NewEvent(ctx, ctx.InvocationID())
					ev1.Author = "child"
					ev1.Actions.StateDelta = map[string]any{
						"c": "3",
						"a": "1",
						"b": "secret_val_2",
					}
					ev1.Content = genai.NewContentFromText("step1", genai.RoleModel)
					if !yield(ev1, nil) {
						return
					}
					secondEventYielded.Store(true)
					ev2 := session.NewEvent(ctx, ctx.InvocationID())
					ev2.Author = "child"
					ev2.Content = genai.NewContentFromText("step2", genai.RoleModel)
					yield(ev2, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}

		st := &failingKeyState{
			data:    map[string]any{},
			failKey: "b",
			failErr: errQuota,
		}
		stubCtx := &stubToolContext{
			StrictContextMock: agent.NewStrictContextMock(t.Context()),
			appName:           "app",
			userID:            "u",
			state:             st,
			actions:           &session.EventActions{StateDelta: map[string]any{}},
		}

		tl := agenttool.New(child, nil).(runnableAgentTool)
		res, runErr := tl.Run(stubCtx, map[string]any{"request": "go"})
		if res != nil {
			t.Errorf("Run() result = %v, want nil", res)
		}
		if !errors.Is(runErr, errQuota) {
			t.Fatalf("Run() error = %v, want wrapping %v", runErr, errQuota)
		}
		if !strings.Contains(runErr.Error(), `failed to forward state key "b" from sub-agent child:`) {
			t.Errorf("Run() error = %q, want context naming key and sub-agent", runErr.Error())
		}
		if strings.Contains(runErr.Error(), "secret_val_2") {
			t.Errorf("Run() error leaked state value: %q", runErr.Error())
		}
		if diff := cmp.Diff([]string{"a", "b"}, st.attempted); diff != "" {
			t.Errorf("attempted keys diff (-want +got):\n%s", diff)
		}
		if secondEventYielded.Load() {
			t.Error("second event was yielded after Set error; expected immediate stop")
		}
	})

	t.Run("nil_state_empty_vs_nonempty_delta", func(t *testing.T) {
		makeChild := func(delta map[string]any) agent.Agent {
			child, err := agent.New(agent.Config{
				Name: "child",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						ev := session.NewEvent(ctx, ctx.InvocationID())
						ev.Author = "child"
						ev.Actions.StateDelta = delta
						ev.Content = genai.NewContentFromText("ok", genai.RoleModel)
						yield(ev, nil)
					}
				},
			})
			if err != nil {
				t.Fatalf("agent.New() error = %v", err)
			}
			return child
		}

		stubCtx := &stubToolContext{
			StrictContextMock: agent.NewStrictContextMock(t.Context()),
			appName:           "app",
			userID:            "u",
			state:             nil,
			readonlyState:     nil,
			actions:           &session.EventActions{},
		}

		emptyTool := agenttool.New(makeChild(nil), nil).(runnableAgentTool)
		res, err := emptyTool.Run(stubCtx, map[string]any{"request": "go"})
		if err != nil {
			t.Fatalf("Run() with empty delta and nil State/ReadonlyState error = %v, want nil", err)
		}
		if diff := cmp.Diff(map[string]any{"result": "ok"}, res); diff != "" {
			t.Errorf("Run() result diff (-want +got):\n%s", diff)
		}

		nonEmptyTool := agenttool.New(makeChild(map[string]any{"k": "secret_v"}), nil).(runnableAgentTool)
		res, err = nonEmptyTool.Run(stubCtx, map[string]any{"request": "go"})
		if res != nil {
			t.Errorf("Run() result = %v, want nil", res)
		}
		if err == nil {
			t.Fatal("Run() with non-empty delta and nil State() = nil error, want non-nil")
		}
		if !strings.Contains(err.Error(), "failed to forward state delta from sub-agent child: parent tool context state is nil") {
			t.Errorf("Run() error = %q, want nil-state message", err.Error())
		}
		if strings.Contains(err.Error(), "secret_v") {
			t.Errorf("Run() error leaked state value: %q", err.Error())
		}
	})
}

func TestAgentTool_ConcurrentRunsShareOneTool(t *testing.T) {
	t.Run("shared_tool_across_8_goroutines", func(t *testing.T) {
		workerChild, err := agent.New(agent.Config{
			Name:        "worker_child",
			Description: "shared concurrent agent",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					cb := agent.NewCallbackContext(ctx, nil)
					v, getErr := cb.ReadonlyState().Get("worker_id")
					if getErr != nil {
						yield(nil, getErr)
						return
					}
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "worker_child"
					ev.Actions.StateDelta = map[string]any{"worker_out": v}
					ev.Content = genai.NewContentFromText("pong", genai.RoleModel)
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}

		shared := agenttool.New(workerChild, nil).(runnableAgentTool)

		const workers = 8
		start := make(chan struct{})
		type outcome struct {
			res   map[string]any
			delta map[string]any
			err   error
		}
		outcomes := make([]outcome, workers)
		var wg sync.WaitGroup
		wg.Add(workers)
		for i := range workers {
			go func(idx int) {
				defer wg.Done()
				workerTag := fmt.Sprintf("worker-%d", idx)
				svc := session.InMemoryService()
				created, createErr := svc.Create(t.Context(), &session.CreateRequest{
					AppName: "app",
					UserID:  workerTag,
					State:   map[string]any{"worker_id": workerTag},
				})
				if createErr != nil {
					outcomes[idx] = outcome{err: createErr}
					return
				}

				actions := &session.EventActions{StateDelta: map[string]any{}}
				var res map[string]any
				var callErr error
				host, hostErr := agent.New(agent.Config{
					Name: "host",
					Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return func(yield func(*session.Event, error) bool) {
							<-start
							toolCtx := agent.NewToolContext(ctx, fmt.Sprintf("call_%d", idx), actions, nil)
							res, callErr = shared.Run(toolCtx, map[string]any{"request": "ping"})
							ev := session.NewEvent(ctx, ctx.InvocationID())
							ev.Author = "host"
							ev.Content = genai.NewContentFromText("done", genai.RoleModel)
							yield(ev, nil)
						}
					},
				})
				if hostErr != nil {
					outcomes[idx] = outcome{err: hostErr}
					return
				}
				r, runNewErr := runner.New(runner.Config{
					AppName:        "app",
					Agent:          host,
					SessionService: svc,
				})
				if runNewErr != nil {
					outcomes[idx] = outcome{err: runNewErr}
					return
				}
				for _, runErr := range r.Run(t.Context(), workerTag, created.Session.ID(), genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
					if runErr != nil {
						outcomes[idx] = outcome{err: runErr}
						return
					}
				}
				outcomes[idx] = outcome{
					res:   res,
					delta: maps.Clone(actions.StateDelta),
					err:   callErr,
				}
			}(i)
		}
		close(start)
		wg.Wait()

		for i := range workers {
			wantTag := fmt.Sprintf("worker-%d", i)
			if outcomes[i].err != nil {
				t.Fatalf("worker %d error = %v", i, outcomes[i].err)
			}
			if diff := cmp.Diff(map[string]any{"result": "pong"}, outcomes[i].res); diff != "" {
				t.Errorf("worker %d result diff (-want +got):\n%s", i, diff)
			}
			if diff := cmp.Diff(map[string]any{"worker_out": wantTag}, outcomes[i].delta); diff != "" {
				t.Errorf("worker %d StateDelta diff (-want +got):\n%s", i, diff)
			}
		}
	})
}
