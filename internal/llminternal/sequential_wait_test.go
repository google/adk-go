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

package llminternal

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// seqSessionContext returns an invocation context over a new in-memory
// session.
func seqSessionContext(t *testing.T, ctx context.Context) (agent.InvocationContext, session.Session) {
	t.Helper()
	created, err := session.InMemoryService().Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "user", SessionID: "s"})
	if err != nil {
		t.Fatal(err)
	}
	return icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		InvocationID: "inv",
		Agent:        &mockAgent{name: "agent_1"},
		Session:      created.Session,
	}), created.Session
}

func seqCalls(calls ...*genai.FunctionCall) *model.LLMResponse {
	parts := make([]*genai.Part, len(calls))
	for i, c := range calls {
		parts[i] = &genai.Part{FunctionCall: c}
	}
	return &model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: parts}}
}

// seqMust returns a function that returns the tool it is given, failing t on
// an error.
func seqMust(t *testing.T) func(tool.Tool, error) tool.Tool {
	return func(tl tool.Tool, err error) tool.Tool {
		t.Helper()
		if err != nil {
			t.Fatalf("building tool: %v", err)
		}
		return tl
	}
}

func TestHandleFunctionCalls_WaitCycleEndsAtContextDeadline(t *testing.T) {
	dctx, cancel := context.WithTimeout(t.Context(), 200*time.Millisecond)
	defer cancel()
	ctx, sess := seqSessionContext(t, dctx)
	waiter := seqMust(t)(functiontool.New(functiontool.Config{Name: "waiter", Description: "waits for the context"},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		}))
	setter := seqMust(t)(functiontool.New(functiontool.Config{Name: "setter", Description: "sets k", Sequential: true},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			if err := ctx.State().Set("k", 1); err != nil {
				return nil, err
			}
			return map[string]any{"ok": true}, nil
		}))
	tools := map[string]tool.Tool{"waiter": waiter, "setter": setter}
	resp := seqCalls(
		&genai.FunctionCall{ID: "c0", Name: "waiter", Args: map[string]any{}},
		&genai.FunctionCall{ID: "c1", Name: "setter", Args: map[string]any{}},
	)

	type result struct {
		ev  *session.Event
		err error
	}
	done := make(chan result, 1)
	go func() {
		ev, err := (&Flow{}).handleFunctionCalls(ctx, tools, resp, nil, nil)
		done <- result{ev, err}
	}()
	var res result
	select {
	case res = <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("handleFunctionCalls() did not return within 5s")
	}
	if res.err != nil {
		t.Fatalf("handleFunctionCalls() error = %v", res.err)
	}
	var setterResp map[string]any
	for _, p := range res.ev.LLMResponse.Content.Parts {
		if p.FunctionResponse != nil && p.FunctionResponse.ID == "c1" {
			setterResp = p.FunctionResponse.Response
		}
	}
	if errText, _ := setterResp["error"].(string); !strings.Contains(errText, "context deadline exceeded") {
		t.Errorf("setter response = %v, want an error containing %q", setterResp, "context deadline exceeded")
	}
	if v, err := sess.State().Get("k"); !errors.Is(err, session.ErrStateKeyNotExist) {
		t.Errorf("session state k = %v, %v; want ErrStateKeyNotExist", v, err)
	}
}

func TestHandleFunctionCalls_SequentialWaitFailureSkipsToolAndCallbacks(t *testing.T) {
	dctx, cancel := context.WithTimeout(t.Context(), 200*time.Millisecond)
	defer cancel()
	ctx, sess := seqSessionContext(t, dctx)
	waiter := seqMust(t)(functiontool.New(functiontool.Config{Name: "waiter", Description: "waits for the context"},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		}))
	var ran atomic.Int32
	setter := seqMust(t)(functiontool.New(functiontool.Config{Name: "setter", Description: "sets k", Sequential: true},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			ran.Add(1)
			return map[string]any{"ok": true}, ctx.State().Set("k", 1)
		}))
	// The blocked call 0 runs the callbacks too, so only the setter's count.
	var before, after, onErr atomic.Int32
	countSetter := func(c *atomic.Int32, t tool.Tool) {
		if t.Name() == "setter" {
			c.Add(1)
		}
	}
	f := &Flow{
		BeforeToolCallbacks: []BeforeToolCallback{func(_ agent.Context, t tool.Tool, _ map[string]any) (map[string]any, error) {
			countSetter(&before, t)
			return nil, nil
		}},
		AfterToolCallbacks: []AfterToolCallback{func(_ agent.Context, t tool.Tool, _, _ map[string]any, _ error) (map[string]any, error) {
			countSetter(&after, t)
			return nil, nil
		}},
		OnToolErrorCallbacks: []OnToolErrorCallback{func(_ agent.Context, t tool.Tool, _ map[string]any, _ error) (map[string]any, error) {
			countSetter(&onErr, t)
			return nil, nil
		}},
	}
	tools := map[string]tool.Tool{"waiter": waiter, "setter": setter}
	resp := seqCalls(
		&genai.FunctionCall{ID: "c0", Name: "waiter", Args: map[string]any{}},
		&genai.FunctionCall{ID: "c1", Name: "setter", Args: map[string]any{}},
	)

	ev, err := f.handleFunctionCalls(ctx, tools, resp, nil, nil)
	if err != nil {
		t.Fatalf("handleFunctionCalls() error = %v", err)
	}

	var got map[string]any
	for _, p := range ev.LLMResponse.Content.Parts {
		if p.FunctionResponse != nil && p.FunctionResponse.ID == "c1" {
			got = p.FunctionResponse.Response
		}
	}
	want := map[string]any{"error": "wait for earlier function calls: context deadline exceeded"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("setter response mismatch (-want +got):\n%s", diff)
	}
	if n := ran.Load(); n != 0 {
		t.Errorf("setter ran %d times, want 0", n)
	}
	if b, a, e := before.Load(), after.Load(), onErr.Load(); b != 0 || a != 0 || e != 0 {
		t.Errorf("setter callbacks ran: before=%d after=%d onError=%d, want 0 0 0", b, a, e)
	}
	if v, err := sess.State().Get("k"); !errors.Is(err, session.ErrStateKeyNotExist) {
		t.Errorf("session state k = %v, %v; want ErrStateKeyNotExist", v, err)
	}
}
