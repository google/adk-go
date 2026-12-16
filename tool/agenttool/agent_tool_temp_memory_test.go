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
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	imemory "google.golang.org/adk/v2/internal/memory"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

type tempHandle struct {
	mu sync.Mutex
	id string
}

type namedTempMap map[string]int

type namedTempSlice []string

func TestAgentTool_TempStateSeedingEdges(t *testing.T) {
	t.Run("prefix_filter_boundaries_and_grounding_isolation", func(t *testing.T) {
		var gotState map[string]any

		child := newLLMAgent(t, llmagent.Config{
			Name:        "child_agent",
			Description: "captures seeded state",
			BeforeAgentCallbacks: []agent.BeforeAgentCallback{
				func(ctx agent.Context) (*genai.Content, error) {
					gotState = maps.Collect(ctx.ReadonlyState().All())
					return nil, nil
				},
			},
			Model: funcModel(func(context.Context, *model.LLMRequest) (*model.LLMResponse, error) {
				return textResponse("child done"), nil
			}),
		})

		parent := newLLMAgent(t, llmagent.Config{
			Name: "parent_agent",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c1", "child_agent", map[string]any{"request": "check"}),
				genai.NewContentFromText("parent done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(child, nil)},
		})

		svc := session.InMemoryService()
		created, err := svc.Create(t.Context(), &session.CreateRequest{
			AppName: "parent_app",
			UserID:  "user_1",
			State: map[string]any{
				"_adk":           "drop1",
				"_adk_x":         "drop2",
				"_ad":            "keep1",
				"app:_adk_keep":  "keep4",
				"user:_adk_keep": "keep5",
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
		for _, err := range r.Run(
			t.Context(),
			"user_1",
			created.Session.ID(),
			genai.NewContentFromText("go", genai.RoleUser),
			agent.RunConfig{},
			runner.WithStateDelta(map[string]any{
				"temp:_adk":                    "drop3",
				"temp:_adk_grounding_metadata": "drop4",
				"temp:_ad":                     "keep2",
				"temp:":                        "keep3",
				"temp:nil_val":                 nil,
			}),
		) {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
		}

		wantState := map[string]any{
			"_ad":            "keep1",
			"temp:_ad":       "keep2",
			"temp:":          "keep3",
			"app:_adk_keep":  "keep4",
			"user:_adk_keep": "keep5",
			"temp:nil_val":   nil,
		}
		if diff := cmp.Diff(wantState, gotState); diff != "" {
			t.Errorf("child seeded state diff (-want +got):\n%s", diff)
		}
	})

	t.Run("pending_delta_overrides_committed_temp_and_preserves_handle_identity", func(t *testing.T) {
		handlePtr := &tempHandle{id: "h-42"}
		var gotTicket any
		var gotHandle any

		child := newLLMAgent(t, llmagent.Config{
			Name:        "child_agent",
			Description: "reads temp ticket and handle",
			BeforeAgentCallbacks: []agent.BeforeAgentCallback{
				func(ctx agent.Context) (*genai.Content, error) {
					var err error
					if gotTicket, err = ctx.ReadonlyState().Get("temp:ticket"); err != nil {
						return nil, fmt.Errorf("read temp:ticket: %w", err)
					}
					if gotHandle, err = ctx.ReadonlyState().Get("temp:handle"); err != nil {
						return nil, fmt.Errorf("read temp:handle: %w", err)
					}
					return nil, nil
				},
			},
			Model: funcModel(func(context.Context, *model.LLMRequest) (*model.LLMResponse, error) {
				return textResponse("child done"), nil
			}),
		})

		parent := newLLMAgent(t, llmagent.Config{
			Name: "parent_agent",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c1", "child_agent", map[string]any{"request": "check"}),
				genai.NewContentFromText("parent done", genai.RoleModel),
			}},
			BeforeAgentCallbacks: []agent.BeforeAgentCallback{
				func(ctx agent.Context) (*genai.Content, error) {
					if err := ctx.State().Set("temp:ticket", "old"); err != nil {
						return nil, err
					}
					if err := ctx.State().Set("temp:handle", handlePtr); err != nil {
						return nil, err
					}
					return nil, nil
				},
			},
			BeforeToolCallbacks: []llmagent.BeforeToolCallback{
				func(ctx agent.Context, _ tool.Tool, _ map[string]any) (map[string]any, error) {
					ctx.Actions().StateDelta["temp:ticket"] = "new"
					return nil, nil
				},
			},
			Tools: []tool.Tool{agenttool.New(child, nil)},
		})

		svc := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:           "parent_app",
			Agent:             parent,
			SessionService:    svc,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		for _, err := range r.Run(t.Context(), "user_1", "s1", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
		}

		if gotTicket != "new" {
			t.Errorf("child temp:ticket = %v, want %q", gotTicket, "new")
		}
		gotPtr, ok := gotHandle.(*tempHandle)
		if !ok {
			t.Fatalf("child temp:handle has type %T, want *tempHandle", gotHandle)
		}
		if gotPtr != handlePtr {
			t.Errorf("child temp:handle pointer = %p, want %p", gotPtr, handlePtr)
		}
		gotPtr.mu.Lock()
		gotID := gotPtr.id
		gotPtr.mu.Unlock()
		if gotID != "h-42" {
			t.Errorf("child temp:handle.id = %q, want %q", gotID, "h-42")
		}
	})

	t.Run("readonly_state_fallback_and_nested_agent_tool", func(t *testing.T) {
		var gotFallbackState map[string]any
		customChild, err := agent.New(agent.Config{
			Name:        "custom_child",
			Description: "captures readonly state",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					cb := agent.NewCallbackContext(ctx, nil)
					gotFallbackState = maps.Collect(cb.ReadonlyState().All())
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "custom_child"
					ev.Content = genai.NewContentFromText("ok", genai.RoleModel)
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}

		toolImpl, ok := agenttool.New(customChild, nil).(runnableAgentTool)
		if !ok {
			t.Fatal("agentTool does not implement runnableAgentTool")
		}
		stubCtx := &stubToolContext{
			StrictContextMock: agent.NewStrictContextMock(t.Context()),
			appName:           "app_ro",
			userID:            "u_ro",
			state:             nil,
			readonlyState: mapReadonlyState{
				"temp:ro":      "v_ro",
				"temp:_adk_ro": "drop",
			},
			actions: &session.EventActions{StateDelta: map[string]any{}},
		}
		if _, err := toolImpl.Run(stubCtx, map[string]any{"request": "go"}); err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if diff := cmp.Diff(map[string]any{"temp:ro": "v_ro"}, gotFallbackState); diff != "" {
			t.Errorf("readonlyState fallback diff (-want +got):\n%s", diff)
		}

		var gotInnerTicket any
		inner := newLLMAgent(t, llmagent.Config{
			Name:        "inner_agent",
			Description: "inner wrapped agent",
			BeforeAgentCallbacks: []agent.BeforeAgentCallback{
				func(ctx agent.Context) (*genai.Content, error) {
					var err error
					gotInnerTicket, err = ctx.ReadonlyState().Get("temp:ticket")
					return nil, err
				},
			},
			Model: funcModel(func(context.Context, *model.LLMRequest) (*model.LLMResponse, error) {
				return textResponse("inner done"), nil
			}),
		})

		outer := newLLMAgent(t, llmagent.Config{
			Name:        "outer_agent",
			Description: "outer wrapped agent",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("inner_call", "inner_agent", map[string]any{"request": "go"}),
				genai.NewContentFromText("outer done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(inner, nil)},
		})

		parent := newLLMAgent(t, llmagent.Config{
			Name: "parent_agent",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("outer_call", "outer_agent", map[string]any{"request": "go"}),
				genai.NewContentFromText("parent done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(outer, nil)},
		})

		r, err := runner.New(runner.Config{
			AppName:           "nested_app",
			Agent:             parent,
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		for _, err := range r.Run(
			t.Context(),
			"u1",
			"s1",
			genai.NewContentFromText("start", genai.RoleUser),
			agent.RunConfig{},
			runner.WithStateDelta(map[string]any{"temp:ticket": "T-99"}),
		) {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
		}
		if gotInnerTicket != "T-99" {
			t.Errorf("inner temp:ticket = %v, want %q", gotInnerTicket, "T-99")
		}
	})
}

func TestAgentTool_TempContainerShallowIsolation(t *testing.T) {
	sliceWithCap := make([]string, 1, 4)
	sliceWithCap[0] = "a"
	backing := sliceWithCap[:4]
	backing[1] = "sentinel"

	emptySlice := make([]int, 0, 4)
	var nilSlice []int
	setVal := map[string]struct{}{"a": {}}
	namedMapVal := namedTempMap{"k": 1}
	namedSliceVal := namedTempSlice{"x"}
	emptyMap := map[string]int{}
	var nilMap map[string]int
	mapWithNilVal := map[string]any{"k": nil}
	nestedInner := map[string]int{"x": 1}
	nestedVal := map[string]any{"inner": nestedInner}

	var (
		childChecksErr   error
		gotChildSliceCap []string
		gotCallerDelta   map[string]any
	)

	child := newLLMAgent(t, llmagent.Config{
		Name:        "mutator_child",
		Description: "inspects and mutates temp containers",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(ctx agent.Context) (*genai.Content, error) {
				ro := ctx.ReadonlyState()

				rawEmptySlice, err := ro.Get("temp:empty_slice")
				if err != nil {
					childChecksErr = fmt.Errorf("get temp:empty_slice: %w", err)
					return nil, nil
				}
				es, ok := rawEmptySlice.([]int)
				if !ok || es == nil || len(es) != 0 || cap(es) != 0 {
					childChecksErr = fmt.Errorf("temp:empty_slice = %#v (nil=%v len=%d cap=%d), want non-nil []int with len=0 cap=0", rawEmptySlice, es == nil, len(es), cap(es))
					return nil, nil
				}

				rawNilSlice, err := ro.Get("temp:nil_slice")
				if err != nil {
					childChecksErr = fmt.Errorf("get temp:nil_slice: %w", err)
					return nil, nil
				}
				ns, ok := rawNilSlice.([]int)
				if !ok || ns != nil {
					childChecksErr = fmt.Errorf("temp:nil_slice = %#v (type %T), want []int(nil)", rawNilSlice, rawNilSlice)
					return nil, nil
				}

				rawNilMap, err := ro.Get("temp:nil_map")
				if err != nil {
					childChecksErr = fmt.Errorf("get temp:nil_map: %w", err)
					return nil, nil
				}
				nm, ok := rawNilMap.(map[string]int)
				if !ok || nm != nil {
					childChecksErr = fmt.Errorf("temp:nil_map = %#v (type %T), want map[string]int(nil)", rawNilMap, rawNilMap)
					return nil, nil
				}

				rawNamedMap, err := ro.Get("temp:named_map")
				if err != nil {
					childChecksErr = fmt.Errorf("get temp:named_map: %w", err)
					return nil, nil
				}
				gotNamedMap, ok := rawNamedMap.(namedTempMap)
				if !ok {
					childChecksErr = fmt.Errorf("temp:named_map has type %T, want namedTempMap", rawNamedMap)
					return nil, nil
				}
				gotNamedMap["k"] = 99
				gotNamedMap["added"] = 2

				rawNamedSlice, err := ro.Get("temp:named_slice")
				if err != nil {
					childChecksErr = fmt.Errorf("get temp:named_slice: %w", err)
					return nil, nil
				}
				gotNamedSlice, ok := rawNamedSlice.(namedTempSlice)
				if !ok {
					childChecksErr = fmt.Errorf("temp:named_slice has type %T, want namedTempSlice", rawNamedSlice)
					return nil, nil
				}
				if diff := cmp.Diff(namedTempSlice{"x"}, gotNamedSlice); diff != "" {
					childChecksErr = fmt.Errorf("temp:named_slice initial diff (-want +got):\n%s", diff)
					return nil, nil
				}
				gotNamedSlice[0] = "mut"

				rawSet, err := ro.Get("temp:set")
				if err != nil {
					childChecksErr = fmt.Errorf("get temp:set: %w", err)
					return nil, nil
				}
				gotSet, ok := rawSet.(map[string]struct{})
				if !ok {
					childChecksErr = fmt.Errorf("temp:set has type %T, want map[string]struct{}", rawSet)
					return nil, nil
				}
				gotSet["b"] = struct{}{}

				rawEmptyMap, err := ro.Get("temp:empty_map")
				if err != nil {
					childChecksErr = fmt.Errorf("get temp:empty_map: %w", err)
					return nil, nil
				}
				gotEmptyMap, ok := rawEmptyMap.(map[string]int)
				if !ok || gotEmptyMap == nil {
					childChecksErr = fmt.Errorf("temp:empty_map = %#v, want non-nil map[string]int", rawEmptyMap)
					return nil, nil
				}
				gotEmptyMap["k"] = 1

				rawMapWithNilVal, err := ro.Get("temp:map_with_nil_val")
				if err != nil {
					childChecksErr = fmt.Errorf("get temp:map_with_nil_val: %w", err)
					return nil, nil
				}
				gotMapWithNilVal, ok := rawMapWithNilVal.(map[string]any)
				if !ok {
					childChecksErr = fmt.Errorf("temp:map_with_nil_val has type %T, want map[string]any", rawMapWithNilVal)
					return nil, nil
				}
				if v, exists := gotMapWithNilVal["k"]; !exists || v != nil {
					childChecksErr = fmt.Errorf("temp:map_with_nil_val[\"k\"] = (%v, %v), want (nil, true)", v, exists)
					return nil, nil
				}
				delete(gotMapWithNilVal, "k")

				rawSliceCap, err := ro.Get("temp:slice_cap")
				if err != nil {
					childChecksErr = fmt.Errorf("get temp:slice_cap: %w", err)
					return nil, nil
				}
				gotSC, ok := rawSliceCap.([]string)
				if !ok {
					childChecksErr = fmt.Errorf("temp:slice_cap has type %T, want []string", rawSliceCap)
					return nil, nil
				}
				if diff := cmp.Diff([]string{"a"}, gotSC); diff != "" {
					childChecksErr = fmt.Errorf("temp:slice_cap initial diff (-want +got):\n%s", diff)
					return nil, nil
				}
				gotSC[0] = "mut"
				gotSC = append(gotSC, "b")
				gotChildSliceCap = gotSC

				rawNested, err := ro.Get("temp:nested")
				if err != nil {
					childChecksErr = fmt.Errorf("get temp:nested: %w", err)
					return nil, nil
				}
				gotNested, ok := rawNested.(map[string]any)
				if !ok {
					childChecksErr = fmt.Errorf("temp:nested has type %T, want map[string]any", rawNested)
					return nil, nil
				}
				gotNested["top"] = 9
				gotNested["inner"].(map[string]int)["x"] = 2

				if err := ctx.State().Set("temp:child_new", "hidden"); err != nil {
					return nil, err
				}
				if err := ctx.State().Set("plain_out", "ok"); err != nil {
					return nil, err
				}
				return nil, nil
			},
		},
		Model: funcModel(func(context.Context, *model.LLMRequest) (*model.LLMResponse, error) {
			return textResponse("mutated"), nil
		}),
	})

	parent := newLLMAgent(t, llmagent.Config{
		Name: "parent_agent",
		Model: &scriptedTurnModel{turns: []*genai.Content{
			callTurn("c1", "mutator_child", map[string]any{"request": "mutate"}),
			genai.NewContentFromText("parent done", genai.RoleModel),
		}},
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(ctx agent.Context) (*genai.Content, error) {
				entries := map[string]any{
					"temp:slice_cap":        sliceWithCap,
					"temp:empty_slice":      emptySlice,
					"temp:nil_slice":        nilSlice,
					"temp:set":              setVal,
					"temp:named_map":        namedMapVal,
					"temp:named_slice":      namedSliceVal,
					"temp:empty_map":        emptyMap,
					"temp:nil_map":          nilMap,
					"temp:map_with_nil_val": mapWithNilVal,
					"temp:nested":           nestedVal,
				}
				for k, v := range entries {
					if err := ctx.State().Set(k, v); err != nil {
						return nil, err
					}
				}
				return nil, nil
			},
		},
		AfterToolCallbacks: []llmagent.AfterToolCallback{
			func(ctx agent.Context, _ tool.Tool, _, _ map[string]any, _ error) (map[string]any, error) {
				gotCallerDelta = maps.Clone(ctx.Actions().StateDelta)
				return nil, nil
			},
		},
		Tools: []tool.Tool{agenttool.New(child, nil)},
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
	for _, err := range r.Run(t.Context(), "u1", "s1", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}

	if childChecksErr != nil {
		t.Fatalf("child container check failed: %v", childChecksErr)
	}
	if diff := cmp.Diff([]string{"mut", "b"}, gotChildSliceCap); diff != "" {
		t.Errorf("child mutated slice_cap diff (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"a"}, sliceWithCap); diff != "" {
		t.Errorf("caller sliceWithCap mutated (-want +got):\n%s", diff)
	}
	if backing[1] != "sentinel" {
		t.Errorf("caller slice backing[1] = %q, want %q", backing[1], "sentinel")
	}
	if diff := cmp.Diff(map[string]struct{}{"a": {}}, setVal); diff != "" {
		t.Errorf("caller set mutated (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(namedTempMap{"k": 1}, namedMapVal); diff != "" {
		t.Errorf("caller namedTempMap mutated (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(namedTempSlice{"x"}, namedSliceVal); diff != "" {
		t.Errorf("caller namedTempSlice mutated (-want +got):\n%s", diff)
	}
	if len(emptyMap) != 0 {
		t.Errorf("caller emptyMap = %v, want empty map", emptyMap)
	}
	if diff := cmp.Diff(map[string]any{"k": nil}, mapWithNilVal); diff != "" {
		t.Errorf("caller mapWithNilVal mutated (-want +got):\n%s", diff)
	}
	if _, hasTop := nestedVal["top"]; hasTop {
		t.Errorf("caller nested map unexpectedly gained top-level key \"top\": %v", nestedVal)
	}
	if nestedInner["x"] != 2 {
		t.Errorf("caller nested inner map[\"x\"] = %d, want 2 (shallow copy aliases nested containers)", nestedInner["x"])
	}
	if diff := cmp.Diff(map[string]any{"plain_out": "ok"}, gotCallerDelta); diff != "" {
		t.Errorf("caller AfterToolCallback StateDelta diff (-want +got):\n%s", diff)
	}
}

func TestAgentTool_TempContainerParallelIsolation(t *testing.T) {
	callerMap := map[string]int{"base": 0}
	callerSlice := make([]string, 1, 4)
	callerSlice[0] = "base"
	callerBacking := callerSlice[:4]
	callerBacking[1] = "sentinel"

	ready := make(chan struct{}, 2)
	release := make(chan struct{})
	var barrierOnce sync.Once
	waitBoth := func() error {
		ready <- struct{}{}
		select {
		case <-release:
			return nil
		case <-time.After(parallelGuard):
			return fmt.Errorf("timed out waiting for parallel barrier")
		}
	}

	go func() {
		<-ready
		<-ready
		barrierOnce.Do(func() { close(release) })
	}()

	var (
		mu      sync.Mutex
		w1Map   map[string]int
		w1Slice []string
		w2Map   map[string]int
		w2Slice []string
	)

	makeWorker := func(name, mapKey string, mapVal int, sliceVal, extraVal string, outMap *map[string]int, outSlice *[]string) agent.Agent {
		return newLLMAgent(t, llmagent.Config{
			Name:        name,
			Description: "parallel temp state worker",
			BeforeAgentCallbacks: []agent.BeforeAgentCallback{
				func(ctx agent.Context) (*genai.Content, error) {
					if err := waitBoth(); err != nil {
						return nil, err
					}
					rawMap, err := ctx.ReadonlyState().Get("temp:shared_map")
					if err != nil {
						return nil, err
					}
					m := rawMap.(map[string]int)
					m[mapKey] = mapVal

					rawSlice, err := ctx.ReadonlyState().Get("temp:shared_slice")
					if err != nil {
						return nil, err
					}
					s := rawSlice.([]string)
					if diff := cmp.Diff([]string{"base"}, s); diff != "" {
						return nil, fmt.Errorf("temp:shared_slice initial diff (-want +got):\n%s", diff)
					}
					s[0] = sliceVal
					s = append(s, extraVal)

					mu.Lock()
					*outMap = maps.Clone(m)
					*outSlice = append([]string(nil), s...)
					mu.Unlock()
					return nil, nil
				},
			},
			Model: funcModel(func(context.Context, *model.LLMRequest) (*model.LLMResponse, error) {
				return textResponse(name + " ok"), nil
			}),
		})
	}

	w1 := makeWorker("worker_1", "w1", 1, "w1", "extra1", &w1Map, &w1Slice)
	w2 := makeWorker("worker_2", "w2", 2, "w2", "extra2", &w2Map, &w2Slice)

	parent := newLLMAgent(t, llmagent.Config{
		Name: "parent_parallel",
		Model: callsThenDone(
			&genai.FunctionCall{ID: "c1", Name: "worker_1", Args: map[string]any{"request": "go1"}},
			&genai.FunctionCall{ID: "c2", Name: "worker_2", Args: map[string]any{"request": "go2"}},
		),
		Tools: []tool.Tool{
			agenttool.New(w1, nil),
			agenttool.New(w2, nil),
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
	for _, err := range r.Run(
		t.Context(),
		"u1",
		"s1",
		genai.NewContentFromText("go", genai.RoleUser),
		agent.RunConfig{},
		runner.WithStateDelta(map[string]any{
			"temp:shared_map":   callerMap,
			"temp:shared_slice": callerSlice,
		}),
	) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}

	if diff := cmp.Diff(map[string]int{"base": 0, "w1": 1}, w1Map); diff != "" {
		t.Errorf("worker_1 map diff (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"w1", "extra1"}, w1Slice); diff != "" {
		t.Errorf("worker_1 slice diff (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]int{"base": 0, "w2": 2}, w2Map); diff != "" {
		t.Errorf("worker_2 map diff (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"w2", "extra2"}, w2Slice); diff != "" {
		t.Errorf("worker_2 slice diff (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]int{"base": 0}, callerMap); diff != "" {
		t.Errorf("caller map mutated (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"base"}, callerSlice); diff != "" {
		t.Errorf("caller slice mutated (-want +got):\n%s", diff)
	}
	if callerBacking[1] != "sentinel" {
		t.Errorf("caller slice backing[1] = %q, want %q", callerBacking[1], "sentinel")
	}
}

type recordingMemoryService struct {
	mu           sync.Mutex
	addSessions  int
	searchReqs   []*memory.SearchRequest
	addEventReqs []*memory.AddEventsRequest
}

func (s *recordingMemoryService) AddSessionToMemory(context.Context, session.Session) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.addSessions++
	return nil
}

func (s *recordingMemoryService) SearchMemory(_ context.Context, req *memory.SearchRequest) (*memory.SearchResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.searchReqs = append(s.searchReqs, req)
	return &memory.SearchResponse{}, nil
}

func (s *recordingMemoryService) AddEventsToMemory(_ context.Context, req *memory.AddEventsRequest) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.addEventReqs = append(s.addEventReqs, req)
	return nil
}

type searchOnlyMemoryService struct{}

func (searchOnlyMemoryService) AddSessionToMemory(context.Context, session.Session) error { return nil }

func (searchOnlyMemoryService) SearchMemory(context.Context, *memory.SearchRequest) (*memory.SearchResponse, error) {
	return &memory.SearchResponse{}, nil
}

type failingMemoryService struct {
	err error
}

func (s *failingMemoryService) AddSessionToMemory(context.Context, session.Session) error {
	return s.err
}

func (s *failingMemoryService) SearchMemory(context.Context, *memory.SearchRequest) (*memory.SearchResponse, error) {
	return nil, s.err
}

type memoryStubToolContext struct {
	stubToolContext
	mem agent.Memory
}

func (c *memoryStubToolContext) Memory() agent.Memory { return c.mem }

type customToolAgentMemory struct{}

func (customToolAgentMemory) AddSessionToMemory(context.Context, session.Session) error { return nil }

func (customToolAgentMemory) SearchMemory(context.Context, string) (*memory.SearchResponse, error) {
	return &memory.SearchResponse{}, nil
}

func TestAgentTool_SharedMemoryServiceCapabilitiesAndScoping(t *testing.T) {
	t.Run("optional_adders_and_nested_agent_tool", func(t *testing.T) {
		recSvc := &recordingMemoryService{}

		inner, err := agent.New(agent.Config{
			Name:        "inner_mem",
			Description: "exercises shared memory service",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					if err := ctx.Memory().AddSessionToMemory(ctx, ctx.Session()); err != nil {
						yield(nil, fmt.Errorf("AddSessionToMemory: %w", err))
						return
					}
					if _, err := ctx.Memory().SearchMemory(ctx, "q1"); err != nil {
						yield(nil, fmt.Errorf("SearchMemory: %w", err))
						return
					}
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "inner_mem"
					ev.Content = genai.NewContentFromText("inner done", genai.RoleModel)
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}

		outer := newLLMAgent(t, llmagent.Config{
			Name:        "outer_mem",
			Description: "forwards to inner_mem",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c_inner", "inner_mem", map[string]any{"request": "go"}),
				genai.NewContentFromText("outer done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(inner, nil)},
		})

		parent := newLLMAgent(t, llmagent.Config{
			Name: "parent_mem",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c_outer", "outer_mem", map[string]any{"request": "go"}),
				genai.NewContentFromText("parent done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(outer, nil)},
		})

		r, err := runner.New(runner.Config{
			AppName:           "parent_app",
			Agent:             parent,
			SessionService:    session.InMemoryService(),
			MemoryService:     recSvc,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		for _, err := range r.Run(t.Context(), "u1", "s1", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
		}

		if recSvc.addSessions != 1 {
			t.Errorf("AddSessionToMemory calls = %d, want 1", recSvc.addSessions)
		}
		if err := memory.AddEventsToMemory(t.Context(), imemory.ServiceFrom(&imemory.Memory{Service: recSvc}), &memory.AddEventsRequest{AppName: "parent_app", UserID: "u1"}); err != nil {
			t.Fatalf("memory.AddEventsToMemory() error = %v", err)
		}
		if len(recSvc.addEventReqs) != 1 {
			t.Errorf("AddEventsToMemory calls = %d, want 1", len(recSvc.addEventReqs))
		}
		wantSearch := []*memory.SearchRequest{{AppName: "parent_app", UserID: "u1", Query: "q1"}}
		if diff := cmp.Diff(wantSearch, recSvc.searchReqs); diff != "" {
			t.Errorf("SearchMemory requests diff (-want +got):\n%s", diff)
		}
	})

	t.Run("unsupported_adders_and_backend_errors_propagate", func(t *testing.T) {
		var gotAddEventsErr error
		searchOnlyChild, err := agent.New(agent.Config{
			Name:        "search_only_child",
			Description: "checks unsupported adders",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					gotAddEventsErr = memory.AddEventsToMemory(ctx, imemory.ServiceFrom(ctx.Memory()), &memory.AddEventsRequest{AppName: "app", UserID: "u1"})
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "search_only_child"
					ev.Content = genai.NewContentFromText("done", genai.RoleModel)
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}

		parentSearchOnly := newLLMAgent(t, llmagent.Config{
			Name: "parent_search_only",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c1", "search_only_child", map[string]any{"request": "go"}),
				genai.NewContentFromText("parent done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(searchOnlyChild, nil)},
		})

		r1, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             parentSearchOnly,
			SessionService:    session.InMemoryService(),
			MemoryService:     searchOnlyMemoryService{},
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		for _, err := range r1.Run(t.Context(), "u1", "s1", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
		}
		if !errors.Is(gotAddEventsErr, memory.ErrAddEventsUnsupported) {
			t.Errorf("AddEventsToMemory error = %v, want errors.Is(_, memory.ErrAddEventsUnsupported)", gotAddEventsErr)
		}

		errMemBackend := errors.New("memory backend down")
		var gotSearchErr, gotAddSessErr error
		failingChild, err := agent.New(agent.Config{
			Name:        "failing_child",
			Description: "checks backend error propagation",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					_, gotSearchErr = ctx.Memory().SearchMemory(ctx, "q")
					gotAddSessErr = ctx.Memory().AddSessionToMemory(ctx, ctx.Session())
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "failing_child"
					ev.Content = genai.NewContentFromText("done", genai.RoleModel)
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}

		parentFailing := newLLMAgent(t, llmagent.Config{
			Name: "parent_failing",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c1", "failing_child", map[string]any{"request": "go"}),
				genai.NewContentFromText("parent done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(failingChild, nil)},
		})

		r2, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             parentFailing,
			SessionService:    session.InMemoryService(),
			MemoryService:     &failingMemoryService{err: errMemBackend},
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		for _, err := range r2.Run(t.Context(), "u1", "s1", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
		}
		if !errors.Is(gotSearchErr, errMemBackend) {
			t.Errorf("SearchMemory error = %v, want errors.Is(_, errMemBackend)", gotSearchErr)
		}
		if !errors.Is(gotAddSessErr, errMemBackend) {
			t.Errorf("AddSessionToMemory error = %v, want errors.Is(_, errMemBackend)", gotAddSessErr)
		}
	})

	t.Run("empty_app_name_falls_back_to_wrapped_agent_name", func(t *testing.T) {
		recSvc := &recordingMemoryService{}
		child, err := agent.New(agent.Config{
			Name:        "wrapped_child",
			Description: "searches memory",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					if _, err := ctx.Memory().SearchMemory(ctx, "hello"); err != nil {
						yield(nil, err)
						return
					}
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "wrapped_child"
					ev.Content = genai.NewContentFromText("ok", genai.RoleModel)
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
		stubCtx := &memoryStubToolContext{
			stubToolContext: stubToolContext{
				StrictContextMock: agent.NewStrictContextMock(t.Context()),
				appName:           "",
				userID:            "u7",
				actions:           &session.EventActions{StateDelta: map[string]any{}},
			},
			mem: &imemory.Memory{Service: recSvc, AppName: "", UserID: "u7"},
		}
		if _, err := toolImpl.Run(stubCtx, map[string]any{"request": "go"}); err != nil {
			t.Fatalf("Run() error = %v", err)
		}

		wantSearch := []*memory.SearchRequest{{AppName: "wrapped_child", UserID: "u7", Query: "hello"}}
		if diff := cmp.Diff(wantSearch, recSvc.searchReqs); diff != "" {
			t.Errorf("SearchMemory requests diff (-want +got):\n%s", diff)
		}
	})
}

func TestAgentTool_ScratchMemoryFallback(t *testing.T) {
	t.Run("nil_runner_memory_service_uses_isolated_per_call_store", func(t *testing.T) {
		type counts struct {
			before int
			after  int
		}
		var calls []counts

		child, err := agent.New(agent.Config{
			Name:        "scratch_child",
			Description: "searches, saves, and searches again",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					beforeResp, err := ctx.Memory().SearchMemory(ctx, "alpha")
					if err != nil {
						yield(nil, fmt.Errorf("search before: %w", err))
						return
					}
					if err := ctx.Memory().AddSessionToMemory(ctx, ctx.Session()); err != nil {
						yield(nil, fmt.Errorf("AddSessionToMemory: %w", err))
						return
					}
					afterResp, err := ctx.Memory().SearchMemory(ctx, "alpha")
					if err != nil {
						yield(nil, fmt.Errorf("search after: %w", err))
						return
					}
					calls = append(calls, counts{
						before: len(beforeResp.Memories),
						after:  len(afterResp.Memories),
					})
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "scratch_child"
					ev.Content = genai.NewContentFromText("ok", genai.RoleModel)
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}

		parent := newLLMAgent(t, llmagent.Config{
			Name: "parent_no_mem",
			Model: &scriptedTurnModel{turns: []*genai.Content{
				callTurn("c1", "scratch_child", map[string]any{"request": "alpha"}),
				callTurn("c2", "scratch_child", map[string]any{"request": "alpha"}),
				genai.NewContentFromText("done", genai.RoleModel),
			}},
			Tools: []tool.Tool{agenttool.New(child, nil)},
		})

		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             parent,
			SessionService:    session.InMemoryService(),
			MemoryService:     nil,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		for _, err := range r.Run(t.Context(), "u1", "s1", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
		}

		want := []counts{{before: 0, after: 1}, {before: 0, after: 1}}
		if diff := cmp.Diff(want, calls, cmp.AllowUnexported(counts{})); diff != "" {
			t.Errorf("per-call scratch memory counts diff (-want +got):\n%s", diff)
		}
	})

	t.Run("custom_and_panicking_memory_contexts_fall_back_without_panic", func(t *testing.T) {
		var typedNilMem *imemory.Memory

		tests := []struct {
			name    string
			makeCtx func(t *testing.T) agent.Context
		}{
			{
				name: "strict_mock_panicking_memory",
				makeCtx: func(t *testing.T) agent.Context {
					return &stubToolContext{
						StrictContextMock: agent.NewStrictContextMock(t.Context()),
						appName:           "app",
						userID:            "u1",
						actions:           &session.EventActions{StateDelta: map[string]any{}},
					}
				},
			},
			{
				name: "nil_memory",
				makeCtx: func(t *testing.T) agent.Context {
					return &memoryStubToolContext{
						stubToolContext: stubToolContext{
							StrictContextMock: agent.NewStrictContextMock(t.Context()),
							appName:           "app",
							userID:            "u1",
							actions:           &session.EventActions{StateDelta: map[string]any{}},
						},
						mem: nil,
					}
				},
			},
			{
				name: "typed_nil_internal_memory",
				makeCtx: func(t *testing.T) agent.Context {
					return &memoryStubToolContext{
						stubToolContext: stubToolContext{
							StrictContextMock: agent.NewStrictContextMock(t.Context()),
							appName:           "app",
							userID:            "u1",
							actions:           &session.EventActions{StateDelta: map[string]any{}},
						},
						mem: typedNilMem,
					}
				},
			},
			{
				name: "internal_memory_with_nil_service",
				makeCtx: func(t *testing.T) agent.Context {
					return &memoryStubToolContext{
						stubToolContext: stubToolContext{
							StrictContextMock: agent.NewStrictContextMock(t.Context()),
							appName:           "app",
							userID:            "u1",
							actions:           &session.EventActions{StateDelta: map[string]any{}},
						},
						mem: &imemory.Memory{Service: nil},
					}
				},
			},
			{
				name: "custom_agent_memory",
				makeCtx: func(t *testing.T) agent.Context {
					return &memoryStubToolContext{
						stubToolContext: stubToolContext{
							StrictContextMock: agent.NewStrictContextMock(t.Context()),
							appName:           "app",
							userID:            "u1",
							actions:           &session.EventActions{StateDelta: map[string]any{}},
						},
						mem: customToolAgentMemory{},
					}
				},
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				child, err := agent.New(agent.Config{
					Name:        "mem_probe",
					Description: "saves and searches scratch memory",
					Run: func(invCtx agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return func(yield func(*session.Event, error) bool) {
							if err := invCtx.Memory().AddSessionToMemory(invCtx, invCtx.Session()); err != nil {
								yield(nil, fmt.Errorf("AddSessionToMemory: %w", err))
								return
							}
							resp, err := invCtx.Memory().SearchMemory(invCtx, "probe")
							if err != nil {
								yield(nil, fmt.Errorf("SearchMemory: %w", err))
								return
							}
							ev := session.NewEvent(invCtx, invCtx.InvocationID())
							ev.Author = "mem_probe"
							ev.Content = genai.NewContentFromText(strconv.Itoa(len(resp.Memories)), genai.RoleModel)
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
				res, err := toolImpl.Run(tc.makeCtx(t), map[string]any{"request": "probe"})
				if err != nil {
					t.Fatalf("Run() error = %v", err)
				}
				if diff := cmp.Diff(map[string]any{"result": "1"}, res); diff != "" {
					t.Errorf("Run() result diff (-want +got):\n%s", diff)
				}
			})
		}
	})

	t.Run("concurrent_calls_without_memory_service_get_distinct_scratch_stores", func(t *testing.T) {
		saved := make(chan struct{}, 2)
		proceed := make(chan struct{})
		go func() {
			<-saved
			<-saved
			close(proceed)
		}()

		var foundA, foundB atomic.Int32
		makeWorker := func(name, peerToken string, outFound *atomic.Int32) agent.Agent {
			a, err := agent.New(agent.Config{
				Name:        name,
				Description: "saves own token and searches peer token",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						if err := ctx.Memory().AddSessionToMemory(ctx, ctx.Session()); err != nil {
							yield(nil, err)
							return
						}
						saved <- struct{}{}
						select {
						case <-proceed:
						case <-time.After(parallelGuard):
							yield(nil, fmt.Errorf("timed out waiting for peer save"))
							return
						}
						resp, err := ctx.Memory().SearchMemory(ctx, peerToken)
						if err != nil {
							yield(nil, err)
							return
						}
						outFound.Store(int32(len(resp.Memories)))
						ev := session.NewEvent(ctx, ctx.InvocationID())
						ev.Author = name
						ev.Content = genai.NewContentFromText("ok", genai.RoleModel)
						yield(ev, nil)
					}
				},
			})
			if err != nil {
				t.Fatalf("agent.New(%s) error = %v", name, err)
			}
			return a
		}

		workerA := makeWorker("worker_a", "token_b", &foundA)
		workerB := makeWorker("worker_b", "token_a", &foundB)

		parent := newLLMAgent(t, llmagent.Config{
			Name: "parent_concurrent_scratch",
			Model: callsThenDone(
				&genai.FunctionCall{ID: "ca", Name: "worker_a", Args: map[string]any{"request": "token_a"}},
				&genai.FunctionCall{ID: "cb", Name: "worker_b", Args: map[string]any{"request": "token_b"}},
			),
			Tools: []tool.Tool{
				agenttool.New(workerA, nil),
				agenttool.New(workerB, nil),
			},
		})

		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             parent,
			SessionService:    session.InMemoryService(),
			MemoryService:     nil,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		for _, err := range r.Run(t.Context(), "u1", "s1", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
		}

		if got := foundA.Load(); got != 0 {
			t.Errorf("worker_a found %d memories for peer token_b, want 0", got)
		}
		if got := foundB.Load(); got != 0 {
			t.Errorf("worker_b found %d memories for peer token_a, want 0", got)
		}
	})
}

func TestAgentTool_SharesEmptyCustomMemoryService(t *testing.T) {
	if got := imemory.ServiceFrom(&imemory.Memory{Service: searchOnlyMemoryService{}}); got != (searchOnlyMemoryService{}) {
		t.Fatalf("ServiceFrom(zero-size service) = %v, want non-nil searchOnlyMemoryService{}", got)
	}

	emptySvc := &recordingMemoryService{}
	child, err := agent.New(agent.Config{
		Name:        "empty_mem_child",
		Description: "searches and saves against empty custom memory service",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				if _, err := ctx.Memory().SearchMemory(ctx, "anything"); err != nil {
					yield(nil, err)
					return
				}
				if err := ctx.Memory().AddSessionToMemory(ctx, ctx.Session()); err != nil {
					yield(nil, err)
					return
				}
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = "empty_mem_child"
				ev.Content = genai.NewContentFromText("done", genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}

	parent := newLLMAgent(t, llmagent.Config{
		Name: "parent_empty_mem",
		Model: &scriptedTurnModel{turns: []*genai.Content{
			callTurn("c1", "empty_mem_child", map[string]any{"request": "go"}),
			genai.NewContentFromText("parent done", genai.RoleModel),
		}},
		Tools: []tool.Tool{agenttool.New(child, nil)},
	})

	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             parent,
		SessionService:    session.InMemoryService(),
		MemoryService:     emptySvc,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	for _, err := range r.Run(t.Context(), "u1", "s1", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}

	if got := len(emptySvc.searchReqs); got != 1 {
		t.Errorf("empty custom memory service SearchMemory calls = %d, want 1", got)
	}
	if got := emptySvc.addSessions; got != 1 {
		t.Errorf("empty custom memory service AddSessionToMemory calls = %d, want 1", got)
	}
}
