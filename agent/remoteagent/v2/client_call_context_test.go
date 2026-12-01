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

package remoteagent

import (
	"context"
	"errors"
	"iter"
	"maps"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/session"
)

// TestRemoteAgent_ClientCallContextStartsAsSessionState pins that, with no
// before-request callback editing it, the client's send receives a copy of the
// session state as its call context, on both send paths. It fails when the
// call context starts empty, or is attached on one send path only.
func TestRemoteAgent_ClientCallContextStartsAsSessionState(t *testing.T) {
	for _, mode := range []agent.StreamingMode{agent.StreamingModeNone, agent.StreamingModeSSE} {
		t.Run(string(mode), func(t *testing.T) {
			client := &callContextClient{}
			remote := newCallContextAgent(t, client, A2AConfig{})
			ic := newStateInvocationContext(t, map[string]any{"token": "abc", "n": 1}, mode)

			if _, err := runAndCollect(ic, remote); err != nil {
				t.Fatalf("Run() error = %v", err)
			}

			want := []map[string]any{{"token": "abc", "n": 1}}
			if diff := cmp.Diff(want, client.sendStates()); diff != "" {
				t.Errorf("call context state of each send mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestRemoteAgent_BeforeRequestCallbacksShareClientCallContext pins that the
// before-request callbacks see and edit one call context in list order, and
// that the send receives the state the last callback left. It fails when each
// callback gets a call context of its own, or the send reads it before the
// last callback ran.
func TestRemoteAgent_BeforeRequestCallbacksShareClientCallContext(t *testing.T) {
	var seenBySecond map[string]any
	first := func(ctx agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
		cc := ClientCallContextFrom(ctx)
		if cc == nil {
			return nil, errors.New("first callback: no call context")
		}
		cc.State = map[string]any{"a": "1"}
		return nil, nil
	}
	second := func(ctx agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
		cc := ClientCallContextFrom(ctx)
		if cc == nil {
			return nil, errors.New("second callback: no call context")
		}
		seenBySecond = maps.Clone(cc.State)
		cc.State["b"] = "2"
		return nil, nil
	}
	client := &callContextClient{}
	remote := newCallContextAgent(t, client, A2AConfig{BeforeRequestCallbacks: []BeforeA2ARequestCallback{first, second}})
	ic := newStateInvocationContext(t, map[string]any{"token": "abc"}, agent.StreamingModeNone)

	if _, err := runAndCollect(ic, remote); err != nil {
		t.Fatalf("Run() error = %v", err)
	}

	if diff := cmp.Diff(map[string]any{"a": "1"}, seenBySecond); diff != "" {
		t.Errorf("state the second callback saw mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]map[string]any{{"a": "1", "b": "2"}}, client.sendStates()); diff != "" {
		t.Errorf("call context state of each send mismatch (-want +got):\n%s", diff)
	}
}

// TestRemoteAgent_ClientCallContextConfinedToSend pins that the call context
// reaches the before-request callbacks and the send only: not the cleanup
// CancelTask and not the after-request callbacks. It fails when the call
// context is put on the context the cleanup reuses, or on the invocation
// context.
func TestRemoteAgent_ClientCallContextConfinedToSend(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID(), Status: a2a.TaskStatus{State: a2a.TaskStateWorking}}
	working := a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("working"))
	client := &callContextClient{stream: []a2a.Event{a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, working)}}
	var mu sync.Mutex
	var afterSaw []*ClientCallContext
	after := func(ctx agent.Context, _ *a2a.SendMessageRequest, _ *session.Event, _ error) (*session.Event, error) {
		mu.Lock()
		defer mu.Unlock()
		afterSaw = append(afterSaw, ClientCallContextFrom(ctx))
		return nil, nil
	}
	remote := newCallContextAgent(t, client, A2AConfig{AfterRequestCallbacks: []AfterA2ARequestCallback{after}})
	ic := newStateInvocationContext(t, map[string]any{"token": "abc"}, agent.StreamingModeSSE)

	if _, err := runAndCollect(ic, remote); err != nil {
		t.Fatalf("Run() error = %v", err)
	}

	cancels := client.cancelContexts()
	if len(cancels) != 1 {
		t.Fatalf("CancelTask calls = %d, want 1", len(cancels))
	}
	if cancels[0] != nil {
		t.Errorf("CancelTask call context = %+v, want nil", cancels[0])
	}
	mu.Lock()
	defer mu.Unlock()
	if len(afterSaw) == 0 {
		t.Fatal("after-request callback calls = 0, want at least 1")
	}
	for i, cc := range afterSaw {
		if cc != nil {
			t.Errorf("after-request callback %d call context = %+v, want nil", i, cc)
		}
	}
}

// newCallContextAgent returns a remote agent named "remote" with a static card
// whose messages go to client, configured by cfg otherwise.
func newCallContextAgent(t *testing.T, client *callContextClient, cfg A2AConfig) agent.Agent {
	t.Helper()
	cfg.Name = "remote"
	cfg.AgentCard = jsonRPCCard("peer", "https://example.com/rpc")
	cfg.ClientProvider = func(context.Context, *a2a.AgentCard) (A2AClient, error) { return client, nil }
	remote, err := NewA2A(cfg)
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}
	return remote
}

// newStateInvocationContext returns an invocation context on a fresh session
// with state and one user message, streaming in mode.
func newStateInvocationContext(t *testing.T, state map[string]any, mode agent.StreamingMode) agent.InvocationContext {
	t.Helper()
	ctx := t.Context()
	svc := session.InMemoryService()
	resp, err := svc.Create(ctx, &session.CreateRequest{AppName: t.Name(), UserID: "test", State: state})
	if err != nil {
		t.Fatalf("session Create() error = %v", err)
	}
	if err := svc.AppendEvent(ctx, resp.Session, newUserHello()); err != nil {
		t.Fatalf("session AppendEvent() error = %v", err)
	}
	return icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		Session:   resp.Session,
		RunConfig: &agent.RunConfig{StreamingMode: mode},
	})
}

// callContextClient records the call context of every call it receives. A
// send answers with stream when it is set, and with one "ok" message
// otherwise.
type callContextClient struct {
	A2AClient
	stream []a2a.Event

	mu      sync.Mutex
	sends   []map[string]any
	cancels []*ClientCallContext
}

func (c *callContextClient) recordSend(ctx context.Context) {
	var state map[string]any
	if cc := ClientCallContextFrom(ctx); cc != nil {
		state = maps.Clone(cc.State)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.sends = append(c.sends, state)
}

func (c *callContextClient) events() []a2a.Event {
	if c.stream != nil {
		return c.stream
	}
	return []a2a.Event{a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("ok"))}
}

func (c *callContextClient) SendMessage(ctx context.Context, _ *a2a.SendMessageRequest) (a2a.SendMessageResult, error) {
	c.recordSend(ctx)
	return c.events()[0].(a2a.SendMessageResult), nil
}

func (c *callContextClient) SendStreamingMessage(ctx context.Context, _ *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
	c.recordSend(ctx)
	return func(yield func(a2a.Event, error) bool) {
		for _, ev := range c.events() {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func (c *callContextClient) CancelTask(ctx context.Context, req *a2a.CancelTaskRequest) (*a2a.Task, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.cancels = append(c.cancels, ClientCallContextFrom(ctx))
	return &a2a.Task{ID: req.ID, Status: a2a.TaskStatus{State: a2a.TaskStateCanceled}}, nil
}

func (c *callContextClient) Destroy() error { return nil }

func (c *callContextClient) sendStates() []map[string]any {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.sends
}

func (c *callContextClient) cancelContexts() []*ClientCallContext {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.cancels
}
