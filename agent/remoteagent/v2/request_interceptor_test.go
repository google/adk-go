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
	"slices"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

func appendTextSuffix(resp *session.Event, suffix string) *session.Event {
	cloned := *resp
	if resp.Content != nil && len(resp.Content.Parts) > 0 {
		parts := slices.Clone(resp.Content.Parts)
		first := *parts[0]
		first.Text += suffix
		parts[0] = &first
		cloned.Content = &genai.Content{
			Role:  resp.Content.Role,
			Parts: parts,
		}
	} else {
		cloned.Content = genai.NewContentFromText(suffix, genai.RoleModel)
	}
	return &cloned
}

func TestRemoteAgent_RequestInterceptors_OrderDropErrorAndClone(t *testing.T) {
	const agentName = "currency"

	t.Run("a_order_before_and_reverse_after_with_callbacks", func(t *testing.T) {
		var trace []string
		var gotA2AResp a2a.Event
		var hadResponseMeta bool
		var sawCallContextState bool

		srv := startA2AServer(newA2AEventReplay(t, []a2a.Event{
			a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("reply")),
		}))
		t.Cleanup(srv.Close)

		card := &a2a.AgentCard{
			Name:                agentName,
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(srv.URL, a2a.TransportProtocolJSONRPC)},
		}
		remote, err := NewA2A(A2AConfig{
			Name:      agentName,
			AgentCard: card,
			BeforeRequestCallbacks: []BeforeA2ARequestCallback{
				func(_ agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
					trace = append(trace, "bcb")
					return nil, nil
				},
			},
			RequestInterceptors: []RequestInterceptor{
				{
					BeforeRequest: func(ctx agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
						trace = append(trace, "ri0.before")
						if cc := ClientCallContextFrom(ctx); cc != nil {
							cc.State["ri0"] = "seen"
						}
						return nil, nil
					},
					AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, a2aResp a2a.Event, resp *session.Event) (*session.Event, error) {
						trace = append(trace, "ri0.after")
						return appendTextSuffix(resp, "[ri0]"), nil
					},
				},
				{
					BeforeRequest: func(ctx agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
						trace = append(trace, "ri1.before")
						if cc := ClientCallContextFrom(ctx); cc != nil && cc.State["ri0"] == "seen" {
							sawCallContextState = true
						}
						return nil, nil
					},
					AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, a2aResp a2a.Event, resp *session.Event) (*session.Event, error) {
						trace = append(trace, "ri1.after")
						gotA2AResp = a2aResp
						hadResponseMeta = resp.CustomMetadata["a2a:response"] != nil
						return appendTextSuffix(resp, "[ri1]"), nil
					},
				},
			},
			AfterRequestCallbacks: []AfterA2ARequestCallback{
				func(_ agent.Context, _ *a2a.SendMessageRequest, resp *session.Event, _ error) (*session.Event, error) {
					trace = append(trace, "acb")
					return appendTextSuffix(resp, "[acb]"), nil
				},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		ictx := newInvocationContext(t, []*session.Event{newEventFromParts("user", genai.NewPartFromText("hi"))})
		evs, err := runAndCollect(ictx, remote)
		if err != nil {
			t.Fatalf("runAndCollect() error = %v", err)
		}
		wantTrace := []string{"bcb", "ri0.before", "ri1.before", "ri1.after", "ri0.after", "acb"}
		if !slices.Equal(trace, wantTrace) {
			t.Errorf("trace = %v, want %v", trace, wantTrace)
		}
		if !sawCallContextState {
			t.Error("BeforeRequest interceptors did not share non-nil ClientCallContext")
		}
		if gotA2AResp == nil {
			t.Error("AfterRequest received nil a2aResp, want non-nil *a2a.Message")
		}
		if !hadResponseMeta {
			t.Error("AfterRequest received event without a2a:response metadata")
		}
		if len(evs) != 1 || evs[0].Content == nil || len(evs[0].Content.Parts) != 1 || evs[0].Content.Parts[0].Text != "reply[ri1][ri0][acb]" {
			t.Fatalf("events = %+v, want text \"reply[ri1][ri0][acb]\"", evs)
		}
	})

	t.Run("b_after_request_nil_drops_event_and_skips_earlier_interceptors_and_callbacks", func(t *testing.T) {
		srv := startA2AServer(newA2AEventReplay(t, []a2a.Event{
			a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("drop me")),
		}))
		t.Cleanup(srv.Close)

		card := &a2a.AgentCard{
			Name:                agentName,
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(srv.URL, a2a.TransportProtocolJSONRPC)},
		}
		remote, err := NewA2A(A2AConfig{
			Name:      agentName,
			AgentCard: card,
			RequestInterceptors: []RequestInterceptor{
				{
					AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
						t.Fatal("earlier RequestInterceptor.AfterRequest should not be called after drop")
						return resp, nil
					},
				},
				{
					AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, _ *session.Event) (*session.Event, error) {
						return nil, nil
					},
				},
			},
			AfterRequestCallbacks: []AfterA2ARequestCallback{
				func(_ agent.Context, _ *a2a.SendMessageRequest, _ *session.Event, _ error) (*session.Event, error) {
					t.Fatal("AfterRequestCallbacks should not be called when event is dropped")
					return nil, nil
				},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		sessions := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             remote,
			SessionService:    sessions,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		var got []*session.Event
		for ev, runErr := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
			if runErr != nil {
				t.Fatalf("r.Run() error = %v", runErr)
			}
			got = append(got, ev)
		}
		if len(got) != 0 {
			t.Errorf("yielded %d events, want 0", len(got))
		}
	})

	t.Run("c_before_request_short_circuit_skips_remote_and_acts_as_history_boundary", func(t *testing.T) {
		var gotMsgs []*a2a.Message
		turn := 0
		client := &scriptedStreamClient{
			onSend: func(req *a2a.SendMessageRequest) []a2a.Event {
				gotMsgs = append(gotMsgs, req.Message)
				return []a2a.Event{
					&a2a.TaskStatusUpdateEvent{
						TaskID:    "task-1",
						ContextID: "ctx-1",
						Status: a2a.TaskStatus{
							State:   a2a.TaskStateInputRequired,
							Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("paused")),
						},
					},
				}
			},
		}

		card := &a2a.AgentCard{
			Name:                agentName,
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("http://127.0.0.1:1", a2a.TransportProtocolJSONRPC)},
		}
		remote, err := NewA2A(A2AConfig{
			Name:      agentName,
			AgentCard: card,
			ClientProvider: func(context.Context, *a2a.AgentCard) (A2AClient, error) {
				return client, nil
			},
			RequestInterceptors: []RequestInterceptor{
				{
					BeforeRequest: func(ctx agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
						turn++
						if turn == 2 {
							ev := session.NewEvent(ctx, ctx.InvocationID())
							ev.Author = agentName
							ev.Content = genai.NewContentFromText("short-circuit", genai.RoleModel)
							return ev, nil
						}
						return nil, nil
					},
					AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
						if turn == 2 {
							t.Fatal("AfterRequest should not run when BeforeRequest short-circuits")
						}
						return resp, nil
					},
				},
				{
					BeforeRequest: func(_ agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
						if turn == 2 {
							t.Fatal("second BeforeRequest should not run after first short-circuits")
						}
						return nil, nil
					},
				},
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
		for _, text := range []string{"turn 1", "turn 2", "turn 3"} {
			for _, runErr := range r.Run(t.Context(), "u", "s", genai.NewContentFromText(text, genai.RoleUser), agent.RunConfig{}) {
				if runErr != nil {
					t.Fatalf("r.Run(%q) error = %v", text, runErr)
				}
			}
		}
		if len(gotMsgs) != 2 {
			t.Fatalf("remote call count = %d, want 2 (turn 2 short-circuited)", len(gotMsgs))
		}
		if gotMsgs[1].ContextID != "" || gotMsgs[1].TaskID != "" {
			t.Errorf("turn 3 got (ContextID=%q, TaskID=%q), want both empty after local history boundary", gotMsgs[1].ContextID, gotMsgs[1].TaskID)
		}
	})

	t.Run("d_before_request_error_discards_non_nil_event_on_direct_run", func(t *testing.T) {
		errBoom := errors.New("before boom")
		card := &a2a.AgentCard{
			Name:                agentName,
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("http://127.0.0.1:1", a2a.TransportProtocolJSONRPC)},
		}
		remote, err := NewA2A(A2AConfig{
			Name:      agentName,
			AgentCard: card,
			ClientProvider: func(context.Context, *a2a.AgentCard) (A2AClient, error) {
				return &capturingClient{onSend: func(*a2a.SendMessageRequest) {
					t.Fatal("remote client should not be called on BeforeRequest error")
				}}, nil
			},
			RequestInterceptors: []RequestInterceptor{
				{
					BeforeRequest: func(_ agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
						return &session.Event{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("discard me", genai.RoleModel)}}, errBoom
					},
					AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
						t.Fatal("AfterRequest should not be called on BeforeRequest error")
						return resp, nil
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		ictx := newInvocationContext(t, []*session.Event{newEventFromParts("user", genai.NewPartFromText("hi"))})
		var gotEvents []*session.Event
		var gotErr error
		for ev, runErr := range remote.Run(ictx) {
			if ev != nil {
				gotEvents = append(gotEvents, ev)
			}
			if runErr != nil {
				gotErr = runErr
			}
		}
		if !errors.Is(gotErr, errBoom) {
			t.Fatalf("remote.Run() error = %v, want %v", gotErr, errBoom)
		}
		if len(gotEvents) != 0 {
			t.Errorf("gotEvents = %+v, want 0 non-nil events when BeforeRequest returns error", gotEvents)
		}
	})

	t.Run("e_after_request_error_aborts_run_and_cancels_working_task", func(t *testing.T) {
		errBoom := errors.New("after boom")
		var canceledTaskID a2a.TaskID
		client := &scriptedStreamClient{
			onSend: func(*a2a.SendMessageRequest) []a2a.Event {
				return []a2a.Event{
					&a2a.TaskStatusUpdateEvent{
						TaskID:    "task-working",
						ContextID: "ctx-working",
						Status: a2a.TaskStatus{
							State:   a2a.TaskStateInputRequired,
							Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("working")),
						},
					},
				}
			},
			onCancel: func(req *a2a.CancelTaskRequest) {
				canceledTaskID = req.ID
			},
		}

		card := &a2a.AgentCard{
			Name:                agentName,
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("http://127.0.0.1:1", a2a.TransportProtocolJSONRPC)},
			Capabilities:        a2a.AgentCapabilities{Streaming: true},
		}
		remote, err := NewA2A(A2AConfig{
			Name:      agentName,
			AgentCard: card,
			ClientProvider: func(context.Context, *a2a.AgentCard) (A2AClient, error) {
				return client, nil
			},
			RequestInterceptors: []RequestInterceptor{
				{
					AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, _ *session.Event) (*session.Event, error) {
						return &session.Event{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("discard", genai.RoleModel)}}, errBoom
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		ictx := newInvocationContext(t, []*session.Event{newEventFromParts("user", genai.NewPartFromText("hi"))})
		evs, runErr := runAndCollect(ictx, remote)
		if !errors.Is(runErr, errBoom) {
			t.Fatalf("runAndCollect() error = %v, want %v", runErr, errBoom)
		}
		if len(evs) != 0 {
			t.Errorf("yielded events = %+v, want 0", evs)
		}
		if canceledTaskID != "task-working" {
			t.Errorf("canceledTaskID = %q, want %q", canceledTaskID, "task-working")
		}

		var cleanupCause error
		remoteWithCleanupCB, err := NewA2A(A2AConfig{
			Name:      agentName,
			AgentCard: card,
			ClientProvider: func(context.Context, *a2a.AgentCard) (A2AClient, error) {
				return client, nil
			},
			RemoteTaskCleanupCallback: func(_ context.Context, _ *a2a.AgentCard, _ A2AClient, _ a2a.TaskInfo, cause error) {
				cleanupCause = cause
			},
			RequestInterceptors: []RequestInterceptor{
				{
					AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, _ *session.Event) (*session.Event, error) {
						return nil, errBoom
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A(remoteWithCleanupCB) error = %v", err)
		}
		_, runErr = runAndCollect(newInvocationContext(t, []*session.Event{newEventFromParts("user", genai.NewPartFromText("hi"))}), remoteWithCleanupCB)
		if !errors.Is(runErr, errBoom) {
			t.Fatalf("runAndCollect(remoteWithCleanupCB) error = %v, want %v", runErr, errBoom)
		}
		if !errors.Is(cleanupCause, errBoom) {
			t.Errorf("RemoteTaskCleanupCallback cause = %v, want %v", cleanupCause, errBoom)
		}
	})

	t.Run("f_fresh_event_from_after_request_repopulates_request_and_response_metadata_preserving_relayed_pause", func(t *testing.T) {
		var turn2Msg *a2a.Message
		turn := 0
		client := &scriptedStreamClient{
			onSend: func(req *a2a.SendMessageRequest) []a2a.Event {
				turn++
				if turn == 1 {
					fcPart := a2a.NewDataPart(map[string]any{
						"id":   "confirm-1",
						"name": "adk_request_confirmation",
						"args": map[string]any{"hint": "approve?"},
					})
					fcPart.SetMeta(adka2a.ToA2AMetaKey("type"), "function_call")
					fcPart.SetMeta(adka2a.ToA2AMetaKey("is_long_running"), true)
					msg := a2a.NewMessage(a2a.MessageRoleAgent, fcPart)
					return []a2a.Event{
						&a2a.TaskStatusUpdateEvent{
							TaskID:    "orig-task",
							ContextID: "orig-ctx",
							Status: a2a.TaskStatus{
								State:   a2a.TaskStateInputRequired,
								Message: msg,
							},
						},
					}
				}
				turn2Msg = req.Message
				return []a2a.Event{
					&a2a.TaskStatusUpdateEvent{
						TaskID:    req.Message.TaskID,
						ContextID: req.Message.ContextID,
						Status: a2a.TaskStatus{
							State:   a2a.TaskStateCompleted,
							Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("done")),
						},
					},
				}
			},
		}

		card := &a2a.AgentCard{
			Name:                agentName,
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("http://127.0.0.1:1", a2a.TransportProtocolJSONRPC)},
			Capabilities:        a2a.AgentCapabilities{Streaming: true},
		}
		remote, err := NewA2A(A2AConfig{
			Name:      agentName,
			AgentCard: card,
			ClientProvider: func(context.Context, *a2a.AgentCard) (A2AClient, error) {
				return client, nil
			},
			RequestInterceptors: []RequestInterceptor{
				{
					AfterRequest: func(ctx agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
						fresh := session.NewEvent(ctx, ctx.InvocationID())
						fresh.Author = resp.Author
						fresh.Content = resp.Content
						fresh.LongRunningToolIDs = resp.LongRunningToolIDs
						fresh.TurnComplete = true
						fresh.CustomMetadata = map[string]any{
							"a2a:task_id":    "custom-task",
							"a2a:context_id": "custom-ctx",
							"custom_key":     "custom_val",
						}
						return fresh, nil
					},
				},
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

		var turn1Ev *session.Event
		for ev, runErr := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
			if runErr != nil {
				t.Fatalf("turn 1 r.Run() error = %v", runErr)
			}
			turn1Ev = ev
		}
		if turn1Ev == nil {
			t.Fatal("turn 1 emitted no event")
		}
		if turn1Ev.CustomMetadata["a2a:response"] == nil {
			t.Error("turn 1 fresh event missing re-populated a2a:response metadata")
		}
		if turn1Ev.CustomMetadata["a2a:request"] == nil {
			t.Error("turn 1 fresh event missing re-populated a2a:request metadata")
		}
		if turn1Ev.CustomMetadata["a2a:task_id"] != "custom-task" || turn1Ev.CustomMetadata["a2a:context_id"] != "custom-ctx" || turn1Ev.CustomMetadata["custom_key"] != "custom_val" {
			t.Errorf("turn 1 CustomMetadata clobbered caller keys: %+v", turn1Ev.CustomMetadata)
		}

		ansContent := genai.NewContentFromParts([]*genai.Part{
			respPart("confirm-1", "adk_request_confirmation", map[string]any{"confirmed": true}),
		}, genai.RoleUser)
		for _, runErr := range r.Run(t.Context(), "u", "s", ansContent, agent.RunConfig{}) {
			if runErr != nil {
				t.Fatalf("turn 2 r.Run() error = %v", runErr)
			}
		}
		if turn2Msg == nil {
			t.Fatal("turn 2 did not reach server")
		}
		if turn2Msg.TaskID != "custom-task" || turn2Msg.ContextID != "custom-ctx" {
			t.Errorf("turn 2 (TaskID=%q, ContextID=%q), want (\"custom-task\", \"custom-ctx\")", turn2Msg.TaskID, turn2Msg.ContextID)
		}
		if len(turn2Msg.Parts) != 1 || turn2Msg.Parts[0].Data() == nil {
			t.Errorf("turn 2 Parts = %+v, want structured DataPart (relayed pause preserved by a2a:response)", turn2Msg.Parts)
		}
	})

	t.Run("g_clones_request_interceptors_slice_in_NewA2A", func(t *testing.T) {
		srv := startA2AServer(newA2AEventReplay(t, []a2a.Event{
			a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("orig")),
		}))
		t.Cleanup(srv.Close)

		interceptors := []RequestInterceptor{
			{
				AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
					return appendTextSuffix(resp, "[kept]"), nil
				},
			},
		}
		remote, err := NewA2A(A2AConfig{
			Name:                agentName,
			AgentCard:           &a2a.AgentCard{Name: agentName, SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(srv.URL, a2a.TransportProtocolJSONRPC)}},
			RequestInterceptors: interceptors,
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}
		interceptors[0] = RequestInterceptor{
			AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, _ *session.Event) (*session.Event, error) {
				t.Fatal("mutated slice element must not be called")
				return nil, nil
			},
		}

		ictx := newInvocationContext(t, []*session.Event{newEventFromParts("user", genai.NewPartFromText("hi"))})
		evs, err := runAndCollect(ictx, remote)
		if err != nil {
			t.Fatalf("runAndCollect() error = %v", err)
		}
		if len(evs) != 1 || evs[0].Content.Parts[0].Text != "orig[kept]" {
			t.Errorf("events = %+v, want \"orig[kept]\"", evs)
		}
	})

	t.Run("h_custom_converter_with_after_request_interceptor_populates_metadata_while_without_leaves_untouched", func(t *testing.T) {
		srv := startA2AServer(newA2AEventReplay(t, []a2a.Event{
			a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("peer")),
		}))
		t.Cleanup(srv.Close)

		customConv := func(_ agent.InvocationContext, _ *a2a.SendMessageRequest, _ a2a.Event, err error) (*session.Event, error) {
			if err != nil {
				return nil, err
			}
			return &session.Event{
				Author: agentName,
				LLMResponse: model.LLMResponse{
					Content:      genai.NewContentFromText("custom", genai.RoleModel),
					TurnComplete: true,
				},
			}, nil
		}

		withRI, err := NewA2A(A2AConfig{
			Name:      agentName,
			AgentCard: &a2a.AgentCard{Name: agentName, SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(srv.URL, a2a.TransportProtocolJSONRPC)}},
			Converter: customConv,
			RequestInterceptors: []RequestInterceptor{
				{
					AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
						return resp, nil
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A(withRI) error = %v", err)
		}
		evsWith, err := runAndCollect(newInvocationContext(t, []*session.Event{newEventFromParts("user", genai.NewPartFromText("hi"))}), withRI)
		if err != nil {
			t.Fatalf("runAndCollect(withRI) error = %v", err)
		}
		if len(evsWith) != 1 || evsWith[0].CustomMetadata["a2a:request"] == nil || evsWith[0].CustomMetadata["a2a:response"] == nil {
			t.Errorf("Converter + AfterRequest CustomMetadata = %+v, want both a2a:request and a2a:response populated", evsWith[0].CustomMetadata)
		}

		withoutRI, err := NewA2A(A2AConfig{
			Name:      agentName,
			AgentCard: &a2a.AgentCard{Name: agentName, SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(srv.URL, a2a.TransportProtocolJSONRPC)}},
			Converter: customConv,
		})
		if err != nil {
			t.Fatalf("NewA2A(withoutRI) error = %v", err)
		}
		evsWithout, err := runAndCollect(newInvocationContext(t, []*session.Event{newEventFromParts("user", genai.NewPartFromText("hi"))}), withoutRI)
		if err != nil {
			t.Fatalf("runAndCollect(withoutRI) error = %v", err)
		}
		if len(evsWithout) != 1 || evsWithout[0].CustomMetadata != nil {
			t.Errorf("Converter without RequestInterceptors CustomMetadata = %+v, want nil", evsWithout[0].CustomMetadata)
		}

		withBeforeOnlyRI, err := NewA2A(A2AConfig{
			Name:      agentName,
			AgentCard: &a2a.AgentCard{Name: agentName, SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(srv.URL, a2a.TransportProtocolJSONRPC)}},
			Converter: customConv,
			RequestInterceptors: []RequestInterceptor{
				{
					BeforeRequest: func(_ agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
						return nil, nil
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A(withBeforeOnlyRI) error = %v", err)
		}
		evsBeforeOnly, err := runAndCollect(newInvocationContext(t, []*session.Event{newEventFromParts("user", genai.NewPartFromText("hi"))}), withBeforeOnlyRI)
		if err != nil {
			t.Fatalf("runAndCollect(withBeforeOnlyRI) error = %v", err)
		}
		if len(evsBeforeOnly) != 1 || evsBeforeOnly[0].CustomMetadata != nil {
			t.Errorf("Converter + BeforeRequest-only RequestInterceptor CustomMetadata = %+v, want nil", evsBeforeOnly[0].CustomMetadata)
		}
	})
}

func TestRemoteAgent_RequestInterceptors_AggregatePartial(t *testing.T) {
	const agentName = "currency"

	runStream := func(t *testing.T, streamEvents func(*a2asrv.ExecutorContext) []a2a.Event, after AfterA2ARequestInterceptor) []*session.Event {
		t.Helper()
		srv := startA2AServer(&mockA2AExecutor{
			executeFn: func(_ context.Context, execCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
				return func(yield func(a2a.Event, error) bool) {
					for _, ev := range streamEvents(execCtx) {
						if !yield(ev, nil) {
							return
						}
					}
				}
			},
		})
		t.Cleanup(srv.Close)

		card := &a2a.AgentCard{
			Name:                agentName,
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(srv.URL, a2a.TransportProtocolJSONRPC)},
			Capabilities:        a2a.AgentCapabilities{Streaming: true},
		}
		remote, err := NewA2A(A2AConfig{
			Name:                agentName,
			AgentCard:           card,
			RequestInterceptors: []RequestInterceptor{{AfterRequest: after}},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}
		ictx := newInvocationContext(t, []*session.Event{newEventFromParts("user", genai.NewPartFromText("hi"))})
		evs, err := runAndCollect(ictx, remote)
		if err != nil {
			t.Fatalf("runAndCollect() error = %v", err)
		}
		return evs
	}

	twoChunkStream := func(rc *a2asrv.ExecutorContext) []a2a.Event {
		c1 := a2a.NewArtifactEvent(rc, a2a.NewTextPart("Hel"))
		c2 := a2a.NewArtifactUpdateEvent(rc, c1.Artifact.ID, a2a.NewTextPart("lo"))
		done := a2a.NewStatusUpdateEvent(rc, a2a.TaskStateCompleted, nil)
		return []a2a.Event{
			a2a.NewSubmittedTask(rc, rc.Message),
			c1,
			c2,
			done,
		}
	}

	t.Run("a_append_tag_runs_once_per_emitted_event_without_double_tagging", func(t *testing.T) {
		var sawNilA2ARespOnSynthesized bool
		evs := runStream(t, twoChunkStream, func(_ agent.Context, _ *a2a.SendMessageRequest, a2aResp a2a.Event, resp *session.Event) (*session.Event, error) {
			if !resp.Partial && !resp.TurnComplete && a2aResp == nil {
				sawNilA2ARespOnSynthesized = true
			}
			return appendTextSuffix(resp, "[tag]"), nil
		})
		if !sawNilA2ARespOnSynthesized {
			t.Error("expected a2aResp == nil on synthesized non-partial reassembled artifact event")
		}
		var gotTexts []string
		for _, ev := range evs {
			txt := ""
			if ev.Content != nil && len(ev.Content.Parts) > 0 {
				txt = ev.Content.Parts[0].Text
			}
			gotTexts = append(gotTexts, txt)
		}
		wantTexts := []string{"[tag]", "Hel[tag]", "lo[tag]", "Hello[tag]", "[tag]"}
		if !slices.Equal(gotTexts, wantTexts) {
			t.Errorf("gotTexts = %v, want %v", gotTexts, wantTexts)
		}
		// Verify A3 metadata conditions:
		// evs[0]: content-less event of the submitted snapshot
		// evs[1] and evs[2]: partial chunks (a2aResp != nil, TurnComplete == false) -> a2a:response present, a2a:request absent
		if evs[1].CustomMetadata["a2a:response"] == nil || evs[1].CustomMetadata["a2a:request"] != nil {
			t.Errorf("partial event CustomMetadata = %+v, want a2a:response!=nil and a2a:request==nil", evs[1].CustomMetadata)
		}
		// evs[3]: synthesized reassembled artifact (a2aResp == nil, TurnComplete == false) -> a2a:request absent
		if evs[3].CustomMetadata["a2a:request"] != nil {
			t.Errorf("synthesized event CustomMetadata = %+v, want a2a:request==nil", evs[3].CustomMetadata)
		}
		// evs[4]: terminal status event (a2aResp != nil, TurnComplete == true) -> both present
		if evs[4].CustomMetadata["a2a:response"] == nil || evs[4].CustomMetadata["a2a:request"] == nil {
			t.Errorf("terminal event CustomMetadata = %+v, want both a2a:response and a2a:request", evs[4].CustomMetadata)
		}
	})

	t.Run("b_dropping_partial_preview_chunks_preserves_reassembled_non_partial_event", func(t *testing.T) {
		evs := runStream(t, twoChunkStream, func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
			if resp.Partial {
				return nil, nil
			}
			return resp, nil
		})
		if len(evs) != 3 {
			t.Fatalf("len(evs) = %d, want 3 (content-less snapshot + reassembled artifact + terminal status)", len(evs))
		}
		if evs[1].Partial || evs[1].Content == nil || evs[1].Content.Parts[0].Text != "Hello" {
			t.Errorf("evs[1] = %+v, want non-partial \"Hello\"", evs[1])
		}
		if !evs[2].TurnComplete {
			t.Errorf("evs[2] = %+v, want TurnComplete=true", evs[2])
		}
	})

	t.Run("c_dropping_non_append_replacement_chunk_does_not_leak_stale_buffer", func(t *testing.T) {
		evs := runStream(t, func(rc *a2asrv.ExecutorContext) []a2a.Event {
			stale := &a2a.TaskArtifactUpdateEvent{
				TaskID:    rc.TaskID,
				ContextID: rc.ContextID,
				Artifact:  &a2a.Artifact{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("stale")}},
				Append:    false,
				LastChunk: false,
			}
			replaceLast := &a2a.TaskArtifactUpdateEvent{
				TaskID:    rc.TaskID,
				ContextID: rc.ContextID,
				Artifact:  &a2a.Artifact{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("drop-me")}},
				Append:    false,
				LastChunk: true,
			}
			return []a2a.Event{
				a2a.NewSubmittedTask(rc, rc.Message),
				stale,
				replaceLast,
				a2a.NewStatusUpdateEvent(rc, a2a.TaskStateCompleted, nil),
			}
		}, func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
			if resp.Content != nil && len(resp.Content.Parts) > 0 && resp.Content.Parts[0].Text == "drop-me" {
				return nil, nil
			}
			return resp, nil
		})
		for _, ev := range evs {
			if !ev.Partial && ev.Content != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0].Text == "stale" {
				t.Fatalf("leaked stale non-partial aggregation after dropping non-append replacement: %+v", ev)
			}
		}
	})

	t.Run("d_dropping_terminal_status_event_still_emits_flushed_reassembled_artifact", func(t *testing.T) {
		evs := runStream(t, twoChunkStream, func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
			if resp.TurnComplete {
				return nil, nil
			}
			return resp, nil
		})
		var gotTexts []string
		for _, ev := range evs {
			if ev.Content != nil && len(ev.Content.Parts) > 0 {
				gotTexts = append(gotTexts, ev.Content.Parts[0].Text)
			}
		}
		wantTexts := []string{"Hel", "lo", "Hello"}
		if !slices.Equal(gotTexts, wantTexts) {
			t.Errorf("gotTexts = %v, want %v", gotTexts, wantTexts)
		}
	})

	t.Run("e_dropping_synthesized_event_and_task_snapshot_resets_aggregations", func(t *testing.T) {
		evs := runStream(t, func(rc *a2asrv.ExecutorContext) []a2a.Event {
			stale := a2a.NewArtifactEvent(rc, a2a.NewTextPart("stale"))
			emptyWorkingTask := &a2a.Task{
				ID:        rc.TaskID,
				ContextID: rc.ContextID,
				Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
			}
			c1 := a2a.NewArtifactEvent(rc, a2a.NewTextPart("Hel"))
			c2 := a2a.NewArtifactUpdateEvent(rc, c1.Artifact.ID, a2a.NewTextPart("lo"))
			return []a2a.Event{
				a2a.NewSubmittedTask(rc, rc.Message),
				stale,
				emptyWorkingTask,
				c1,
				c2,
				a2a.NewStatusUpdateEvent(rc, a2a.TaskStateCompleted, nil),
			}
		}, func(_ agent.Context, _ *a2a.SendMessageRequest, a2aResp a2a.Event, resp *session.Event) (*session.Event, error) {
			if a2aResp == nil && !resp.Partial && resp.Content != nil && len(resp.Content.Parts) > 0 && resp.Content.Parts[0].Text == "Hello" {
				return nil, nil
			}
			return resp, nil
		})
		for _, ev := range evs {
			if !ev.Partial && ev.Content != nil && len(ev.Content.Parts) > 0 {
				t.Errorf("unexpected non-partial content event: %+v", ev)
			}
		}
	})
}
