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
	"iter"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/plugininternal"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

func seedRelayedResponseEvent(author, taskID, contextID string, state any, text string) *session.Event {
	ev := newEventFromParts(author)
	if text != "" {
		ev = newEventFromParts(author, genai.NewPartFromText(text))
	}
	ev.TurnComplete = true
	ev.CustomMetadata = map[string]any{
		"a2a:task_id":    taskID,
		"a2a:context_id": contextID,
		"a2a:response": map[string]any{
			"id":        taskID,
			"contextId": contextID,
			"status": map[string]any{
				"state": state,
			},
		},
	}
	return ev
}

func captureOutgoingMessage(t *testing.T, agentName, scope string, cfg A2AConfig, events ...*session.Event) *a2a.Message {
	t.Helper()
	var captured *a2a.Message
	cfg.Name = agentName
	cfg.AgentCard = &a2a.AgentCard{
		Name:                agentName,
		SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("http://127.0.0.1:1", a2a.TransportProtocolJSONRPC)},
	}
	cfg.ClientProvider = func(context.Context, *a2a.AgentCard) (A2AClient, error) {
		return &capturingClient{onSend: func(req *a2a.SendMessageRequest) {
			captured = req.Message
		}}, nil
	}
	remote, err := NewA2A(cfg)
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}
	ictx := newScopedCtx(t, agentName, scope, nil, events...)
	ictx = icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:          remote,
		Session:        ictx.Session(),
		IsolationScope: scope,
		RunConfig:      &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
	})
	for _, runErr := range remote.Run(ictx) {
		if runErr != nil {
			t.Fatalf("remote.Run() error = %v", runErr)
		}
	}
	if captured == nil {
		t.Fatal("remote client was not called")
	}
	return captured
}

type capturingClient struct {
	A2AClient
	onSend func(*a2a.SendMessageRequest)
}

func (c *capturingClient) SendMessage(_ context.Context, req *a2a.SendMessageRequest) (a2a.SendMessageResult, error) {
	if c.onSend != nil {
		c.onSend(req)
	}
	msg := a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("ok"))
	msg.ContextID = req.Message.ContextID
	return msg, nil
}

func (c *capturingClient) SendStreamingMessage(ctx context.Context, req *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
	return func(yield func(a2a.Event, error) bool) {
		res, err := c.SendMessage(ctx, req)
		yield(res, err)
	}
}

func (c *capturingClient) Destroy() error { return nil }

type scriptedStreamClient struct {
	A2AClient
	onSend   func(*a2a.SendMessageRequest) []a2a.Event
	onCancel func(*a2a.CancelTaskRequest)
}

func (c *scriptedStreamClient) SendMessage(_ context.Context, req *a2a.SendMessageRequest) (a2a.SendMessageResult, error) {
	evs := c.onSend(req)
	if len(evs) == 0 {
		return nil, nil
	}
	res, _ := evs[len(evs)-1].(a2a.SendMessageResult)
	return res, nil
}

func (c *scriptedStreamClient) SendStreamingMessage(_ context.Context, req *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
	return func(yield func(a2a.Event, error) bool) {
		for _, ev := range c.onSend(req) {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func (c *scriptedStreamClient) CancelTask(_ context.Context, req *a2a.CancelTaskRequest) (*a2a.Task, error) {
	if c.onCancel != nil {
		c.onCancel(req)
	}
	return &a2a.Task{ID: req.ID, Status: a2a.TaskStatus{State: a2a.TaskStateCanceled}}, nil
}

func (c *scriptedStreamClient) Destroy() error { return nil }

func TestRemoteAgent_HistoryContinuation_PauseAndNonPauseStates(t *testing.T) {
	const agentName = "currency"

	for _, state := range []any{
		"input-required",
		"auth-required",
		"TASK_STATE_INPUT_REQUIRED",
		"TASK_STATE_AUTH_REQUIRED",
		a2a.TaskStateInputRequired,
		a2a.TaskStateAuthRequired,
	} {
		t.Run("pause/"+stringFromState(state), func(t *testing.T) {
			u1 := newEventFromParts("user", genai.NewPartFromText("Convert 10 USD"))
			r1 := seedRelayedResponseEvent(agentName, "task-1", "ctx-1", state, "Which target currency?")
			u2 := newEventFromParts("user", genai.NewPartFromText("EUR"))
			msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, u1, r1, u2)
			if msg.ContextID != "ctx-1" {
				t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
			}
			if msg.TaskID != "task-1" {
				t.Errorf("TaskID = %q, want %q", msg.TaskID, "task-1")
			}
			if len(msg.Parts) != 1 || msg.Parts[0].Text() != "EUR" || msg.Parts[0].Metadata["is_user_input"] != true {
				t.Errorf("Parts = %+v, want 1 text part \"EUR\" with is_user_input=true", msg.Parts)
			}
		})
	}

	t.Run("file URI attachment follow-up continues paused task", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("Upload invoice"))
		r1 := seedRelayedResponseEvent(agentName, "task-1", "ctx-1", "input-required", "Please attach the PDF")
		u2 := newEventFromParts("user", genai.NewPartFromURI("gs://bucket/doc.pdf", "application/pdf"))
		msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, u1, r1, u2)
		if msg.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
		}
		if msg.TaskID != "task-1" {
			t.Errorf("TaskID = %q, want %q", msg.TaskID, "task-1")
		}
		if len(msg.Parts) != 1 || msg.Parts[0].URL() != a2a.URL("gs://bucket/doc.pdf") || msg.Parts[0].Metadata["is_user_input"] != true {
			t.Errorf("Parts = %+v, want 1 URL part gs://bucket/doc.pdf with is_user_input=true", msg.Parts)
		}
	})

	t.Run("runner multi-turn input-required to auth-required to completed clears task on turn 4", func(t *testing.T) {
		var gotTasks []a2a.TaskID
		var gotContexts []string
		states := []a2a.TaskState{
			a2a.TaskStateInputRequired,
			a2a.TaskStateAuthRequired,
			a2a.TaskStateCompleted,
			a2a.TaskStateCompleted,
		}
		turn := 0
		client := &scriptedStreamClient{
			onSend: func(req *a2a.SendMessageRequest) []a2a.Event {
				gotTasks = append(gotTasks, req.Message.TaskID)
				gotContexts = append(gotContexts, req.Message.ContextID)
				st := states[turn]
				turn++
				return []a2a.Event{
					&a2a.TaskStatusUpdateEvent{
						TaskID:    "task-1",
						ContextID: "ctx-1",
						Status:    a2a.TaskStatus{State: st},
					},
				}
			},
		}

		remote, err := NewA2A(A2AConfig{
			Name:      agentName,
			AgentCard: &a2a.AgentCard{Name: agentName, SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("http://127.0.0.1:1", a2a.TransportProtocolJSONRPC)}, Capabilities: a2a.AgentCapabilities{Streaming: true}},
			ClientProvider: func(context.Context, *a2a.AgentCard) (A2AClient, error) {
				return client, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             remote,
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		for _, text := range []string{"turn 1", "turn 2", "turn 3", "turn 4"} {
			for _, runErr := range r.Run(t.Context(), "u", "s", genai.NewContentFromText(text, genai.RoleUser), agent.RunConfig{}) {
				if runErr != nil {
					t.Fatalf("r.Run(%q) error = %v", text, runErr)
				}
			}
		}
		wantTasks := []a2a.TaskID{"", "task-1", "task-1", ""}
		wantContexts := []string{"", "ctx-1", "ctx-1", "ctx-1"}
		if len(gotTasks) != len(wantTasks) {
			t.Fatalf("gotTasks = %v, want %v", gotTasks, wantTasks)
		}
		for i := range wantTasks {
			if gotTasks[i] != wantTasks[i] || gotContexts[i] != wantContexts[i] {
				t.Errorf("turn %d: got (task=%q, ctx=%q), want (task=%q, ctx=%q)", i+1, gotTasks[i], gotContexts[i], wantTasks[i], wantContexts[i])
			}
		}
	})

	for _, state := range []any{
		"completed",
		"canceled",
		"rejected",
		"submitted",
		"working",
		"unknown",
		"failed",
		"TASK_STATE_COMPLETED",
		"TASK_STATE_CANCELED",
		"TASK_STATE_REJECTED",
		"TASK_STATE_SUBMITTED",
		"TASK_STATE_WORKING",
		"TASK_STATE_UNKNOWN",
		"TASK_STATE_FAILED",
		a2a.TaskStateCompleted,
		a2a.TaskStateFailed,
	} {
		t.Run("non-pause/"+stringFromState(state), func(t *testing.T) {
			u1 := newEventFromParts("user", genai.NewPartFromText("turn 1"))
			r1 := seedRelayedResponseEvent(agentName, "task-1", "ctx-1", state, "done")
			u2 := newEventFromParts("user", genai.NewPartFromText("turn 2"))
			msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, u1, r1, u2)
			if msg.ContextID != "ctx-1" {
				t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
			}
			if msg.TaskID != "" {
				t.Errorf("TaskID = %q, want empty string for non-pause state %v", msg.TaskID, state)
			}
		})
	}
}

func stringFromState(s any) string {
	switch v := s.(type) {
	case string:
		return v
	case a2a.TaskState:
		return "typed_" + string(v)
	default:
		return "other"
	}
}

type sliceEvents []*session.Event

func (s sliceEvents) All() iter.Seq[*session.Event] {
	return func(yield func(*session.Event) bool) {
		for _, e := range s {
			if !yield(e) {
				return
			}
		}
	}
}

func (s sliceEvents) Len() int                { return len(s) }
func (s sliceEvents) At(i int) *session.Event { return s[i] }

type customEventsSession struct {
	session.Session
	events session.Events
}

func (c customEventsSession) Events() session.Events { return c.events }

func TestRemoteAgent_HistoryContinuation_MalformedAndEmptyMetadata(t *testing.T) {
	const agentName = "currency"

	cases := []struct {
		name          string
		meta          map[string]any
		wantContextID string
		wantTaskID    a2a.TaskID
	}{
		{
			name: "a_empty_context_id",
			meta: map[string]any{
				"a2a:task_id":    "task-1",
				"a2a:context_id": "",
				"a2a:response":   map[string]any{"status": map[string]any{"state": "input-required"}},
			},
			wantContextID: "",
			wantTaskID:    "",
		},
		{
			name: "b_non_string_task_id",
			meta: map[string]any{
				"a2a:task_id":    123,
				"a2a:context_id": "ctx-1",
				"a2a:response":   map[string]any{"status": map[string]any{"state": "input-required"}},
			},
			wantContextID: "ctx-1",
			wantTaskID:    "",
		},
		{
			name: "b_missing_task_id",
			meta: map[string]any{
				"a2a:context_id": "ctx-1",
				"a2a:response":   map[string]any{"status": map[string]any{"state": "input-required"}},
			},
			wantContextID: "ctx-1",
			wantTaskID:    "",
		},
		{
			name: "c_response_bool",
			meta: map[string]any{
				"a2a:task_id":    "task-1",
				"a2a:context_id": "ctx-1",
				"a2a:response":   true,
			},
			wantContextID: "ctx-1",
			wantTaskID:    "",
		},
		{
			name: "c_response_string",
			meta: map[string]any{
				"a2a:task_id":    "task-1",
				"a2a:context_id": "ctx-1",
				"a2a:response":   "raw-response",
			},
			wantContextID: "ctx-1",
			wantTaskID:    "",
		},
		{
			name: "c_response_slice",
			meta: map[string]any{
				"a2a:task_id":    "task-1",
				"a2a:context_id": "ctx-1",
				"a2a:response":   []any{"item"},
			},
			wantContextID: "ctx-1",
			wantTaskID:    "",
		},
		{
			name: "d_missing_status",
			meta: map[string]any{
				"a2a:task_id":    "task-1",
				"a2a:context_id": "ctx-1",
				"a2a:response":   map[string]any{"id": "task-1"},
			},
			wantContextID: "ctx-1",
			wantTaskID:    "",
		},
		{
			name: "d_non_map_status",
			meta: map[string]any{
				"a2a:task_id":    "task-1",
				"a2a:context_id": "ctx-1",
				"a2a:response":   map[string]any{"status": "input-required"},
			},
			wantContextID: "ctx-1",
			wantTaskID:    "",
		},
		{
			name: "e_missing_state",
			meta: map[string]any{
				"a2a:task_id":    "task-1",
				"a2a:context_id": "ctx-1",
				"a2a:response":   map[string]any{"status": map[string]any{}},
			},
			wantContextID: "ctx-1",
			wantTaskID:    "",
		},
		{
			name: "e_integer_state",
			meta: map[string]any{
				"a2a:task_id":    "task-1",
				"a2a:context_id": "ctx-1",
				"a2a:response":   map[string]any{"status": map[string]any{"state": 6}},
			},
			wantContextID: "ctx-1",
			wantTaskID:    "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			u1 := newEventFromParts("user", genai.NewPartFromText("hello"))
			r1 := newEventFromParts(agentName, genai.NewPartFromText("pause"))
			r1.CustomMetadata = tc.meta
			u2 := newEventFromParts("user", genai.NewPartFromText("follow up"))
			msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, u1, r1, u2)
			if msg.ContextID != tc.wantContextID {
				t.Errorf("ContextID = %q, want %q", msg.ContextID, tc.wantContextID)
			}
			if msg.TaskID != tc.wantTaskID {
				t.Errorf("TaskID = %q, want %q", msg.TaskID, tc.wantTaskID)
			}
		})
	}

	t.Run("f_nil_event_in_custom_session_events", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("hello"))
		r1 := seedRelayedResponseEvent(agentName, "task-1", "ctx-1", "input-required", "paused")
		u2 := newEventFromParts("user", genai.NewPartFromText("follow up"))
		customEvs := sliceEvents{nil, u1, nil, r1, nil, u2, nil}

		var captured *a2a.Message
		remote, err := NewA2A(A2AConfig{
			Name: agentName,
			AgentCard: &a2a.AgentCard{
				Name:                agentName,
				SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("http://127.0.0.1:1", a2a.TransportProtocolJSONRPC)},
			},
			ClientProvider: func(context.Context, *a2a.AgentCard) (A2AClient, error) {
				return &capturingClient{onSend: func(req *a2a.SendMessageRequest) {
					captured = req.Message
				}}, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		baseSess := prepareSession(t, t.Context(), nil)
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     remote,
			Session:   customEventsSession{Session: baseSess, events: customEvs},
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		for _, runErr := range remote.Run(ictx) {
			if runErr != nil {
				t.Fatalf("remote.Run() error = %v", runErr)
			}
		}
		if captured == nil {
			t.Fatal("remote client was not called")
		}
		if captured.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", captured.ContextID, "ctx-1")
		}
		if captured.TaskID != "task-1" {
			t.Errorf("TaskID = %q, want %q", captured.TaskID, "task-1")
		}
		if !hasIsolationScopeHistory(customEvs, "") {
			t.Error("hasIsolationScopeHistory() = false, want true when non-nil event matches scope after nil element")
		}
		if isFailedRequestEvent(nil, agentName) {
			t.Error("isFailedRequestEvent(nil, agentName) = true, want false")
		}
		if isRemoteResponse(nil, agentName, "") {
			t.Error("isRemoteResponse(nil, agentName, \"\") = true, want false")
		}
	})

	t.Run("g_nil_event_before_user_function_response_in_custom_session_events", func(t *testing.T) {
		pauseCall := pauseEvent(agentName, map[string]any{
			"a2a:task_id":    "task-1",
			"a2a:context_id": "ctx-1",
			"a2a:response":   map[string]any{"status": map[string]any{"state": "input-required"}},
		}, call("input", "select_currency"))
		fr := newEventFromParts("user", respPart("input", "select_currency", map[string]any{"currency": "EUR"}))
		customEvs := sliceEvents{nil, pauseCall, nil, fr}

		var captured *a2a.Message
		remote, err := NewA2A(A2AConfig{
			Name: agentName,
			AgentCard: &a2a.AgentCard{
				Name:                agentName,
				SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("http://127.0.0.1:1", a2a.TransportProtocolJSONRPC)},
			},
			ClientProvider: func(context.Context, *a2a.AgentCard) (A2AClient, error) {
				return &capturingClient{onSend: func(req *a2a.SendMessageRequest) {
					captured = req.Message
				}}, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		baseSess := prepareSession(t, t.Context(), nil)
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     remote,
			Session:   customEventsSession{Session: baseSess, events: customEvs},
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		for _, runErr := range remote.Run(ictx) {
			if runErr != nil {
				t.Fatalf("remote.Run() error = %v", runErr)
			}
		}
		if captured == nil {
			t.Fatal("remote client was not called")
		}
		if captured.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", captured.ContextID, "ctx-1")
		}
		if captured.TaskID != "task-1" {
			t.Errorf("TaskID = %q, want %q", captured.TaskID, "task-1")
		}
	})
}

func TestRemoteAgent_HistoryContinuation_LatestResponseAndNonRemoteSkips(t *testing.T) {
	const agentName = "currency"

	t.Run("a_newer_completed_response_clears_older_pause", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("turn 1"))
		r1 := seedRelayedResponseEvent(agentName, "stale-task", "ctx-1", "input-required", "need input")
		u2 := newEventFromParts("user", genai.NewPartFromText("turn 2"))
		r2 := seedRelayedResponseEvent(agentName, "current-task", "ctx-1", "completed", "done")
		u3 := newEventFromParts("user", genai.NewPartFromText("turn 3"))

		msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, u1, r1, u2, r2, u3)
		if msg.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
		}
		if msg.TaskID != "" {
			t.Errorf("TaskID = %q, want empty string (must not fall back to stale-task)", msg.TaskID)
		}
	})

	t.Run("b_latest_remote_response_with_mismatching_context_id_stops_scan", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("turn 1"))
		r1 := seedRelayedResponseEvent(agentName, "stale-task", "ctx-1", "input-required", "need input")
		r2 := seedRelayedResponseEvent(agentName, "other-task", "ctx-2", "input-required", "other context pause")
		localBoundary := newEventFromParts(agentName, genai.NewPartFromText("local callback reply"))
		localBoundary.CustomMetadata = map[string]any{"a2a:context_id": "ctx-1"}
		u2 := newEventFromParts("user", genai.NewPartFromText("turn 2"))

		msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, u1, r1, r2, localBoundary, u2)
		if msg.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
		}
		if msg.TaskID != "" {
			t.Errorf("TaskID = %q, want empty string when latest remote response has mismatching context_id", msg.TaskID)
		}
	})

	t.Run("c_skips_other_agent_before_run_and_own_credential_request", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("turn 1"))
		r1 := seedRelayedResponseEvent(agentName, "task-1", "ctx-1", "input-required", "need input")
		otherAgent := newEventFromParts("helper", genai.NewPartFromText("helper note"))
		beforeRunReply := newEventFromParts(agentName, genai.NewPartFromText("cached plugin reply"))
		beforeRunReply.CustomMetadata = map[string]any{plugininternal.BeforeRunReplyKey: true}
		ownCredReq := newEventFromParts(agentName, &genai.Part{
			FunctionCall: &genai.FunctionCall{
				ID:   "cred-1",
				Name: toolauth.RequestCredentialFunctionCallName,
			},
		})
		u2 := newEventFromParts("user", genai.NewPartFromText("turn 2"))

		msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, u1, r1, otherAgent, beforeRunReply, ownCredReq, u2)
		if msg.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
		}
		if msg.TaskID != "task-1" {
			t.Errorf("TaskID = %q, want %q", msg.TaskID, "task-1")
		}
	})

	t.Run("d_empty_msg_context_id_behind_local_boundary_stops_scan", func(t *testing.T) {
		r1 := newEventFromParts(agentName, genai.NewPartFromText("pause"))
		r1.CustomMetadata = map[string]any{
			"a2a:task_id":    "task-no-ctx",
			"a2a:context_id": "",
			"a2a:response":   map[string]any{"status": map[string]any{"state": "input-required"}},
		}
		localBoundary := newEventFromParts(agentName, genai.NewPartFromText("local"))
		localBoundary.CustomMetadata = map[string]any{"a2a:context_id": "ctx-1"}
		u2 := newEventFromParts("user", genai.NewPartFromText("follow-up"))

		msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, r1, localBoundary, u2)
		if msg.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
		}
		if msg.TaskID != "" {
			t.Errorf("TaskID = %q, want empty string when latest remote response has empty context_id", msg.TaskID)
		}
	})
}

func TestRemoteAgent_HistoryContinuation_TriggerCallAndScopedFunctionResponse(t *testing.T) {
	const (
		agentName = "currency"
		scope     = "call-2"
	)

	t.Run("a_out_of_scope_trigger_function_call_stops_backward_scan", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("old turn"))
		u1.IsolationScope = scope
		oldPause := seedRelayedResponseEvent(agentName, "task-1", "ctx-1", "input-required", "old pause")
		oldPause.IsolationScope = scope

		triggerCall := newEventFromParts("coordinator", &genai.Part{
			FunctionCall: &genai.FunctionCall{ID: scope, Name: agentName},
		})
		triggerCall.IsolationScope = ""

		localCtx := newEventFromParts(agentName, genai.NewPartFromText("local"))
		localCtx.IsolationScope = scope
		localCtx.CustomMetadata = map[string]any{"a2a:context_id": "ctx-1"}

		u2 := newEventFromParts("user", genai.NewPartFromText("new turn"))
		u2.IsolationScope = scope

		msg := captureOutgoingMessage(t, agentName, scope, A2AConfig{}, u1, oldPause, triggerCall, localCtx, u2)
		if msg.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
		}
		if msg.TaskID != "" {
			t.Errorf("TaskID = %q, want empty string after trigger FunctionCall boundary", msg.TaskID)
		}
	})

	t.Run("b_out_of_scope_other_function_call_does_not_stop_scan", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("turn 1"))
		u1.IsolationScope = scope
		pause := seedRelayedResponseEvent(agentName, "task-1", "ctx-1", "input-required", "paused")
		pause.IsolationScope = scope

		otherCall := newEventFromParts("coordinator", &genai.Part{
			FunctionCall: &genai.FunctionCall{ID: "other-call", Name: agentName},
		})
		otherCall.IsolationScope = ""

		u2 := newEventFromParts("user", genai.NewPartFromText("turn 2"))
		u2.IsolationScope = scope

		msg := captureOutgoingMessage(t, agentName, scope, A2AConfig{}, u1, pause, otherCall, u2)
		if msg.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
		}
		if msg.TaskID != "task-1" {
			t.Errorf("TaskID = %q, want %q", msg.TaskID, "task-1")
		}
	})

	t.Run("c_scoped_function_response_named_agent_stops_scan", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("turn 1"))
		u1.IsolationScope = scope
		pause := seedRelayedResponseEvent(agentName, "task-1", "ctx-1", "input-required", "paused")
		pause.IsolationScope = scope

		completionFR := newEventFromParts("coordinator", &genai.Part{
			FunctionResponse: &genai.FunctionResponse{
				ID:       "d1",
				Name:     agentName,
				Response: map[string]any{"result": "done"},
			},
		})
		completionFR.IsolationScope = scope
		completionFR.CustomMetadata = map[string]any{"a2a:context_id": "ctx-1"}

		u2 := newEventFromParts("user", genai.NewPartFromText("turn 2"))
		u2.IsolationScope = scope

		msg := captureOutgoingMessage(t, agentName, scope, A2AConfig{}, u1, pause, completionFR, u2)
		if msg.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
		}
		if msg.TaskID != "" {
			t.Errorf("TaskID = %q, want empty string when scoped FunctionResponse named %q is latest response", msg.TaskID, agentName)
		}
	})

	t.Run("d_unscoped_function_response_named_agent_is_ignored", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("turn 1"))
		pause := seedRelayedResponseEvent(agentName, "task-1", "ctx-1", "input-required", "paused")

		unscopedFR := newEventFromParts("coordinator", &genai.Part{
			FunctionResponse: &genai.FunctionResponse{
				ID:       "d1",
				Name:     agentName,
				Response: map[string]any{"result": "done"},
			},
		})

		u2 := newEventFromParts("user", genai.NewPartFromText("turn 2"))

		msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, u1, pause, unscopedFR, u2)
		if msg.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
		}
		if msg.TaskID != "task-1" {
			t.Errorf("TaskID = %q, want %q in unscoped run", msg.TaskID, "task-1")
		}
	})

	t.Run("e_scoped_function_response_for_other_tool_does_not_stop_scan", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("turn 1"))
		u1.IsolationScope = scope
		pause := seedRelayedResponseEvent(agentName, "task-1", "ctx-1", "input-required", "paused")
		pause.IsolationScope = scope

		otherToolFR := newEventFromParts("coordinator", &genai.Part{
			FunctionResponse: &genai.FunctionResponse{
				ID:       "tool-1",
				Name:     "exchange_rate_lookup",
				Response: map[string]any{"rate": 0.92},
			},
		})
		otherToolFR.IsolationScope = scope

		u2 := newEventFromParts("user", genai.NewPartFromText("turn 2"))
		u2.IsolationScope = scope

		msg := captureOutgoingMessage(t, agentName, scope, A2AConfig{}, u1, pause, otherToolFR, u2)
		if msg.ContextID != "ctx-1" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "ctx-1")
		}
		if msg.TaskID != "task-1" {
			t.Errorf("TaskID = %q, want %q when scoped FunctionResponse belongs to another tool", msg.TaskID, "task-1")
		}
	})
}

func TestRemoteAgent_HistoryContinuation_IsolationScope(t *testing.T) {
	const (
		agentName = "currency"
		branchA   = "workflow/branch-a"
		branchB   = "workflow/branch-b"
	)

	t.Run("scoped_branch_a_ignores_sibling_branch_b_pause_sharing_context", func(t *testing.T) {
		aInit := newEventFromParts(agentName, genai.NewPartFromText("branch a init"))
		aInit.IsolationScope = branchA
		aInit.CustomMetadata = map[string]any{"a2a:context_id": "shared-ctx"}

		bPause := seedRelayedResponseEvent(agentName, "sib-task", "shared-ctx", "input-required", "branch b pause")
		bPause.IsolationScope = branchB

		aFollow := newEventFromParts("user", genai.NewPartFromText("branch a follow-up"))
		aFollow.IsolationScope = branchA

		msg := captureOutgoingMessage(t, agentName, branchA, A2AConfig{}, aInit, bPause, aFollow)
		if msg.ContextID != "shared-ctx" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "shared-ctx")
		}
		if msg.TaskID != "" {
			t.Errorf("TaskID = %q, want empty string (must not resume sibling scope task)", msg.TaskID)
		}
	})

	t.Run("unscoped_run_ignores_scoped_branch_b_pause_sharing_context", func(t *testing.T) {
		rootInit := newEventFromParts(agentName, genai.NewPartFromText("root init"))
		rootInit.CustomMetadata = map[string]any{"a2a:context_id": "shared-ctx"}

		bPause := seedRelayedResponseEvent(agentName, "sib-task", "shared-ctx", "input-required", "branch b pause")
		bPause.IsolationScope = branchB

		rootFollow := newEventFromParts("user", genai.NewPartFromText("root follow-up"))

		msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, rootInit, bPause, rootFollow)
		if msg.ContextID != "shared-ctx" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "shared-ctx")
		}
		if msg.TaskID != "" {
			t.Errorf("TaskID = %q, want empty string in unscoped run (F2 regression)", msg.TaskID)
		}
	})

	t.Run("scoped_branch_a_resumes_own_pause_behind_sibling_completed_event", func(t *testing.T) {
		aPause := seedRelayedResponseEvent(agentName, "branch-a-task", "shared-ctx", "input-required", "branch a pause")
		aPause.IsolationScope = branchA

		bDone := seedRelayedResponseEvent(agentName, "sib-task", "shared-ctx", "completed", "branch b done")
		bDone.IsolationScope = branchB

		aFollow := newEventFromParts("user", genai.NewPartFromText("branch a answer"))
		aFollow.IsolationScope = branchA

		msg := captureOutgoingMessage(t, agentName, branchA, A2AConfig{}, aPause, bDone, aFollow)
		if msg.ContextID != "shared-ctx" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "shared-ctx")
		}
		if msg.TaskID != "branch-a-task" {
			t.Errorf("TaskID = %q, want %q", msg.TaskID, "branch-a-task")
		}
	})
}

func TestRemoteAgent_HistoryContinuation_FailedRequestBoundary(t *testing.T) {
	const agentName = "currency"

	t.Run("a_non_relayed_failed_request_aborts_task_continuation_and_replays_unsent_turn", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("Convert 10 USD"))
		r1 := seedRelayedResponseEvent(agentName, "currency-task", "currency-context", "input-required", "Which currency?")
		u2 := newEventFromParts("user", genai.NewPartFromText("CAD"))
		failedReq := newEventFromParts(agentName)
		failedReq.ErrorMessage = "A2A request failed: connection lost"
		failedReq.CustomMetadata = map[string]any{
			"a2a:request": map[string]any{"id": "req-1"},
		}
		u3 := newEventFromParts("user", genai.NewPartFromText("Start another conversion"))

		msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, u1, r1, u2, failedReq, u3)
		if msg.ContextID != "currency-context" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "currency-context")
		}
		if msg.TaskID != "" {
			t.Errorf("TaskID = %q, want empty string after failed request event", msg.TaskID)
		}
		if len(msg.Parts) != 2 || msg.Parts[0].Text() != "CAD" || msg.Parts[1].Text() != "Start another conversion" {
			t.Fatalf("Parts = %+v, want [\"CAD\", \"Start another conversion\"]", msg.Parts)
		}
		if msg.Parts[0].Metadata["is_user_input"] != true || msg.Parts[1].Metadata["is_user_input"] != true {
			t.Errorf("Parts metadata = [%v, %v], want is_user_input=true on both", msg.Parts[0].Metadata, msg.Parts[1].Metadata)
		}
	})

	t.Run("b_relayed_peer_failure_with_a2a_response_stops_history_walk_and_clears_task_id", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("Convert 10 USD"))
		r1 := seedRelayedResponseEvent(agentName, "currency-task", "currency-context", "input-required", "Which currency?")
		u2 := newEventFromParts("user", genai.NewPartFromText("CAD"))
		relayedFail := newEventFromParts(agentName)
		relayedFail.ErrorMessage = "peer task failed"
		relayedFail.CustomMetadata = map[string]any{
			"a2a:task_id":    "currency-task",
			"a2a:context_id": "currency-context",
			"a2a:request":    map[string]any{"id": "req-1"},
			"a2a:response":   map[string]any{"status": map[string]any{"state": "failed"}},
		}
		u3 := newEventFromParts("user", genai.NewPartFromText("Start another conversion"))

		msg := captureOutgoingMessage(t, agentName, "", A2AConfig{}, u1, r1, u2, relayedFail, u3)
		if msg.ContextID != "currency-context" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "currency-context")
		}
		if msg.TaskID != "" {
			t.Errorf("TaskID = %q, want empty string", msg.TaskID)
		}
		if len(msg.Parts) != 1 || msg.Parts[0].Text() != "Start another conversion" {
			t.Fatalf("Parts = %+v, want only [\"Start another conversion\"]", msg.Parts)
		}
	})

	t.Run("c_negative_guards_do_not_abort_continuation", func(t *testing.T) {
		u1 := newEventFromParts("user", genai.NewPartFromText("Convert 10 USD"))
		r1 := seedRelayedResponseEvent(agentName, "currency-task", "currency-context", "input-required", "Which currency?")

		otherAuthorErr := newEventFromParts("other_agent")
		otherAuthorErr.ErrorMessage = "failed"
		otherAuthorErr.CustomMetadata = map[string]any{"a2a:request": map[string]any{"id": "req-1"}}

		emptyErrMsg := newEventFromParts(agentName, genai.NewPartFromText("cached"))
		emptyErrMsg.CustomMetadata = map[string]any{
			plugininternal.BeforeRunReplyKey: true,
			"a2a:request":                    map[string]any{"id": "req-1"},
		}

		falsyReqNil := newEventFromParts(agentName, genai.NewPartFromText("cached"))
		falsyReqNil.ErrorMessage = "some error"
		falsyReqNil.CustomMetadata = map[string]any{
			plugininternal.BeforeRunReplyKey: true,
		}

		falsyReqBool := newEventFromParts(agentName, genai.NewPartFromText("cached"))
		falsyReqBool.ErrorMessage = "some error"
		falsyReqBool.CustomMetadata = map[string]any{
			plugininternal.BeforeRunReplyKey: true,
			"a2a:request":                    false,
		}

		falsyReqEmptyMap := newEventFromParts(agentName, genai.NewPartFromText("cached"))
		falsyReqEmptyMap.ErrorMessage = "some error"
		falsyReqEmptyMap.CustomMetadata = map[string]any{
			plugininternal.BeforeRunReplyKey: true,
			"a2a:request":                    map[string]any{},
		}

		u2 := newEventFromParts("user", genai.NewPartFromText("CAD"))

		msg := captureOutgoingMessage(t, agentName, "", A2AConfig{},
			u1, r1, otherAuthorErr, emptyErrMsg, falsyReqNil, falsyReqBool, falsyReqEmptyMap, u2)
		if msg.ContextID != "currency-context" {
			t.Errorf("ContextID = %q, want %q", msg.ContextID, "currency-context")
		}
		if msg.TaskID != "currency-task" {
			t.Errorf("TaskID = %q, want %q", msg.TaskID, "currency-task")
		}
	})
}

func TestRemoteAgent_DefaultResponsePersistence_OverridesAndExplicitResume(t *testing.T) {
	const agentName = "currency"

	noopConverter := func(ctx agent.InvocationContext, _ *a2a.SendMessageRequest, ev a2a.Event, err error) (*session.Event, error) {
		if err != nil {
			return nil, err
		}
		return adka2a.ToSessionEvent(ctx, ev)
	}
	noopA2APartConverter := func(_ context.Context, _ a2a.Event, p *a2a.Part) ([]*genai.Part, error) {
		return adka2a.ToGenAIParts([]*a2a.Part{p})
	}
	noopGenAIPartConverter := func(_ context.Context, _ *session.Event, p *genai.Part) ([]*a2a.Part, error) {
		return adka2a.ToA2AParts([]*genai.Part{p}, nil)
	}
	noopBefore := func(_ agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
		return nil, nil
	}
	noopAfterCB := func(_ agent.Context, _ *a2a.SendMessageRequest, _ *session.Event, _ error) (*session.Event, error) {
		return nil, nil
	}
	passAfterInterceptor := func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
		return resp, nil
	}

	historyCases := []struct {
		name       string
		cfg        A2AConfig
		wantTaskID a2a.TaskID
	}{
		{
			name:       "disables_with_Converter",
			cfg:        A2AConfig{Converter: noopConverter},
			wantTaskID: "",
		},
		{
			name:       "disables_with_A2APartConverter",
			cfg:        A2AConfig{A2APartConverter: noopA2APartConverter},
			wantTaskID: "",
		},
		{
			name:       "disables_with_non_empty_AfterRequestCallbacks",
			cfg:        A2AConfig{AfterRequestCallbacks: []AfterA2ARequestCallback{noopAfterCB}},
			wantTaskID: "",
		},
		{
			name:       "disables_with_RequestInterceptor_AfterRequest",
			cfg:        A2AConfig{RequestInterceptors: []RequestInterceptor{{AfterRequest: passAfterInterceptor}}},
			wantTaskID: "",
		},
		{
			name: "disables_with_RequestInterceptor_BeforeAndAfter",
			cfg: A2AConfig{RequestInterceptors: []RequestInterceptor{
				{BeforeRequest: noopBefore},
				{AfterRequest: passAfterInterceptor},
			}},
			wantTaskID: "",
		},
		{
			name:       "keeps_with_default_config",
			cfg:        A2AConfig{},
			wantTaskID: "currency-task",
		},
		{
			name:       "keeps_with_empty_non_nil_AfterRequestCallbacks",
			cfg:        A2AConfig{AfterRequestCallbacks: []AfterA2ARequestCallback{}},
			wantTaskID: "currency-task",
		},
		{
			name:       "keeps_with_empty_non_nil_RequestInterceptors",
			cfg:        A2AConfig{RequestInterceptors: []RequestInterceptor{}},
			wantTaskID: "currency-task",
		},
		{
			name:       "keeps_with_zero_value_RequestInterceptor",
			cfg:        A2AConfig{RequestInterceptors: []RequestInterceptor{{}}},
			wantTaskID: "currency-task",
		},
		{
			name:       "keeps_with_BeforeRequestCallbacks",
			cfg:        A2AConfig{BeforeRequestCallbacks: []BeforeA2ARequestCallback{noopBefore}},
			wantTaskID: "currency-task",
		},
		{
			name:       "keeps_with_BeforeRequest_only_RequestInterceptor",
			cfg:        A2AConfig{RequestInterceptors: []RequestInterceptor{{BeforeRequest: noopBefore}}},
			wantTaskID: "currency-task",
		},
		{
			name:       "keeps_with_GenAIPartConverter",
			cfg:        A2AConfig{GenAIPartConverter: noopGenAIPartConverter},
			wantTaskID: "currency-task",
		},
	}

	for _, tc := range historyCases {
		t.Run("history/"+tc.name, func(t *testing.T) {
			u1 := newEventFromParts("user", genai.NewPartFromText("Convert 10 USD"))
			r1 := seedRelayedResponseEvent(agentName, "currency-task", "currency-context", "input-required", "Which currency?")
			u2 := newEventFromParts("user", genai.NewPartFromText("CAD"))

			msg := captureOutgoingMessage(t, agentName, "", tc.cfg, u1, r1, u2)
			if msg.ContextID != "currency-context" {
				t.Errorf("ContextID = %q, want %q", msg.ContextID, "currency-context")
			}
			if msg.TaskID != tc.wantTaskID {
				t.Errorf("TaskID = %q, want %q", msg.TaskID, tc.wantTaskID)
			}
		})
	}

	disablingConfigs := []struct {
		name string
		cfg  A2AConfig
	}{
		{name: "Converter", cfg: A2AConfig{Converter: noopConverter}},
		{name: "A2APartConverter", cfg: A2AConfig{A2APartConverter: noopA2APartConverter}},
		{name: "AfterRequestCallbacks", cfg: A2AConfig{AfterRequestCallbacks: []AfterA2ARequestCallback{noopAfterCB}}},
		{name: "RequestInterceptor_AfterRequest", cfg: A2AConfig{RequestInterceptors: []RequestInterceptor{{AfterRequest: passAfterInterceptor}}}},
	}
	for _, tc := range disablingConfigs {
		t.Run("explicit_function_response/"+tc.name, func(t *testing.T) {
			u1 := newEventFromParts("user", genai.NewPartFromText("Convert 10 USD"))
			pauseCall := pauseEvent(agentName, map[string]any{
				"a2a:task_id":    "currency-task",
				"a2a:context_id": "currency-context",
				"a2a:response":   map[string]any{"status": map[string]any{"state": "input-required"}},
			}, call("input", "select_currency"))
			fr := newEventFromParts("user", respPart("input", "select_currency", map[string]any{"currency": "CAD"}))

			msg := captureOutgoingMessage(t, agentName, "", tc.cfg, u1, pauseCall, fr)
			if msg.ContextID != "currency-context" {
				t.Errorf("ContextID = %q, want %q", msg.ContextID, "currency-context")
			}
			if msg.TaskID != "currency-task" {
				t.Errorf("TaskID = %q, want %q on explicit FunctionResponse resume", msg.TaskID, "currency-task")
			}
		})
	}
}

func TestRemoteAgent_AuthRequiredBareStreamAcceptedAndContinued(t *testing.T) {
	const agentName = "currency"

	for _, mode := range []agent.StreamingMode{agent.StreamingModeSSE, agent.StreamingModeNone} {
		t.Run(string(mode), func(t *testing.T) {
			cancelCount := 0
			var gotTurn2Msg *a2a.Message
			turn := 0
			client := &scriptedStreamClient{
				onSend: func(req *a2a.SendMessageRequest) []a2a.Event {
					turn++
					if turn == 1 {
						if mode == agent.StreamingModeSSE {
							return []a2a.Event{
								&a2a.Task{
									ID:        "auth-task",
									ContextID: "auth-ctx",
									Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
								},
								&a2a.TaskStatusUpdateEvent{
									TaskID:    "auth-task",
									ContextID: "auth-ctx",
									Status:    a2a.TaskStatus{State: a2a.TaskStateAuthRequired},
								},
							}
						}
						return []a2a.Event{
							&a2a.Task{
								ID:        "auth-task",
								ContextID: "auth-ctx",
								Status:    a2a.TaskStatus{State: a2a.TaskStateAuthRequired},
							},
						}
					}
					gotTurn2Msg = req.Message
					return []a2a.Event{
						&a2a.Task{
							ID:        "auth-task",
							ContextID: "auth-ctx",
							Status: a2a.TaskStatus{
								State:   a2a.TaskStateCompleted,
								Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("authenticated")),
							},
						},
					}
				},
				onCancel: func(*a2a.CancelTaskRequest) {
					cancelCount++
				},
			}

			remote, err := NewA2A(A2AConfig{
				Name:      agentName,
				AgentCard: &a2a.AgentCard{Name: agentName, SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("http://127.0.0.1:1", a2a.TransportProtocolJSONRPC)}, Capabilities: a2a.AgentCapabilities{Streaming: true}},
				ClientProvider: func(context.Context, *a2a.AgentCard) (A2AClient, error) {
					return client, nil
				},
			})
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             remote,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatalf("runner.New() error = %v", err)
			}

			var turn1Events []*session.Event
			for ev, runErr := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("need auth", genai.RoleUser), agent.RunConfig{StreamingMode: mode}) {
				if runErr != nil {
					t.Fatalf("turn 1 r.Run() error = %v", runErr)
				}
				turn1Events = append(turn1Events, ev)
			}
			wantTurn1Events := 1
			if mode == agent.StreamingModeSSE {
				// The working snapshot gives a content-less event before the paused one.
				wantTurn1Events = 2
			}
			if len(turn1Events) != wantTurn1Events {
				t.Fatalf("turn 1 event count = %d, want %d", len(turn1Events), wantTurn1Events)
			}
			if mode == agent.StreamingModeSSE {
				snapshot := turn1Events[0]
				if snapshot.Content != nil {
					t.Errorf("turn 1 snapshot Content = %+v, want nil", snapshot.Content)
				}
				if snapshot.TurnComplete {
					t.Error("turn 1 snapshot TurnComplete = true, want false")
				}
			}
			ev := turn1Events[wantTurn1Events-1]
			if ev.Content != nil {
				t.Errorf("turn 1 Content = %+v, want nil", ev.Content)
			}
			if !ev.TurnComplete {
				t.Error("turn 1 TurnComplete = false, want true")
			}
			if ev.ErrorMessage != "" {
				t.Errorf("turn 1 ErrorMessage = %q, want empty", ev.ErrorMessage)
			}
			if ev.CustomMetadata["a2a:task_id"] != "auth-task" {
				t.Errorf("turn 1 a2a:task_id = %v, want \"auth-task\"", ev.CustomMetadata["a2a:task_id"])
			}
			if cancelCount != 0 {
				t.Errorf("CancelTask count = %d, want 0", cancelCount)
			}

			for _, runErr := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("here is token", genai.RoleUser), agent.RunConfig{StreamingMode: mode}) {
				if runErr != nil {
					t.Fatalf("turn 2 r.Run() error = %v", runErr)
				}
			}
			if gotTurn2Msg == nil {
				t.Fatal("turn 2 did not reach server")
			}
			if gotTurn2Msg.TaskID != "auth-task" {
				t.Errorf("turn 2 TaskID = %q, want %q", gotTurn2Msg.TaskID, "auth-task")
			}
			if gotTurn2Msg.ContextID != "auth-ctx" {
				t.Errorf("turn 2 ContextID = %q, want %q", gotTurn2Msg.ContextID, "auth-ctx")
			}
		})
	}
}
