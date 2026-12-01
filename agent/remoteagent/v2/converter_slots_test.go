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

package remoteagent_test

import (
	"context"
	"errors"
	"iter"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

func adkExtMeta() map[string]any {
	return map[string]any{adka2a.ADKExtensionURI: true}
}

func TestRemoteAgent_PerSlotInboundConverters(t *testing.T) {
	const agentName = "slot_peer"

	t.Run("adk_extension_dispatches_all_4_slots_with_raw_events_and_stamps_metadata_before_after_request", func(t *testing.T) {
		var (
			taskCalls     int
			statusCalls   int
			artifactCalls int
			messageCalls  int
			taskSawArts   int
			afterMetaOK   int
		)

		streamEvents := []a2a.Event{
			&a2a.Task{
				ID:        "t-1",
				ContextID: "c-1",
				Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
				Metadata:  adkExtMeta(),
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-1",
				ContextID: "c-1",
				LastChunk: true,
				Artifact: &a2a.Artifact{
					ID:    "art-1",
					Parts: a2a.ContentParts{a2a.NewTextPart("artifact-chunk")},
				},
			},
			&a2a.TaskStatusUpdateEvent{
				TaskID:    "t-1",
				ContextID: "c-1",
				Status: a2a.TaskStatus{
					State:   a2a.TaskStateWorking,
					Message: &a2a.Message{ID: "m-drop", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("drop-me")}},
				},
			},
			&a2a.Task{
				ID:        "t-1",
				ContextID: "c-1",
				Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
				Artifacts: nil,
				Metadata:  adkExtMeta(),
			},
		}

		client := &recordingA2AClient{
			stream: func(context.Context, *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
				return func(yield func(a2a.Event, error) bool) {
					for _, ev := range streamEvents {
						if !yield(ev, nil) {
							return
						}
					}
				}
			},
		}

		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return client, nil
			},
			TaskConverter: func(ctx agent.InvocationContext, task *a2a.Task, pc adka2a.A2APartConverter) (*session.Event, error) {
				taskCalls++
				if pc == nil {
					t.Error("TaskConverter received nil partConverter")
				}
				if task.Status.State == a2a.TaskStateWorking {
					return nil, nil
				}
				taskSawArts = len(task.Artifacts)
				return &session.Event{
					Author:       ctx.Agent().Name(),
					InvocationID: ctx.InvocationID(),
					LLMResponse: model.LLMResponse{
						Content:      genai.NewContentFromText("custom-task-done", genai.RoleModel),
						TurnComplete: true,
					},
				}, nil
			},
			StatusUpdateConverter: func(_ agent.InvocationContext, update *a2a.TaskStatusUpdateEvent, pc adka2a.A2APartConverter) (*session.Event, error) {
				statusCalls++
				if pc == nil {
					t.Error("StatusUpdateConverter received nil partConverter")
				}
				if update.Status.Message != nil && len(update.Status.Message.Parts) > 0 && update.Status.Message.Parts[0].Text() == "drop-me" {
					return nil, nil
				}
				return adka2a.ToSessionEventWithParts(nil, update, pc)
			},
			ArtifactUpdateConverter: func(ctx agent.InvocationContext, update *a2a.TaskArtifactUpdateEvent, pc adka2a.A2APartConverter) (*session.Event, error) {
				artifactCalls++
				if pc == nil {
					t.Error("ArtifactUpdateConverter received nil partConverter")
				}
				gps, convErr := pc(ctx, update, update.Artifact.Parts[0])
				if convErr != nil {
					return nil, convErr
				}
				if len(gps) != 1 {
					return nil, errors.New("partConverter did not return exactly one part")
				}
				gp := gps[0]
				return &session.Event{
					Author:       ctx.Agent().Name(),
					InvocationID: ctx.InvocationID(),
					LLMResponse: model.LLMResponse{
						Content: genai.NewContentFromParts([]*genai.Part{{Text: "art:" + gp.Text}}, genai.RoleModel),
					},
				}, nil
			},
			MessageConverter: func(ctx agent.InvocationContext, msg *a2a.Message, pc adka2a.A2APartConverter) (*session.Event, error) {
				messageCalls++
				return adka2a.ToSessionEventWithParts(ctx, msg, pc)
			},
			RequestInterceptors: []remoteagent.RequestInterceptor{
				{
					AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
						respMap, _ := resp.CustomMetadata["a2a:response"].(map[string]any)
						if resp.CustomMetadata["a2a:task_id"] == "t-1" && resp.CustomMetadata["a2a:context_id"] == "c-1" && respMap["id"] == "t-1" {
							afterMetaOK++
						}
						return resp, nil
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		_, sess := buildTestSession(t, "app", "u1", "s1", makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("hi")))
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     rem,
			Session:   sess,
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		var gotEvents []*session.Event
		for ev, runErr := range rem.Run(ictx) {
			if runErr != nil {
				t.Fatalf("rem.Run() error = %v", runErr)
			}
			gotEvents = append(gotEvents, ev)
		}

		if taskCalls != 2 || statusCalls != 1 || artifactCalls != 1 || messageCalls != 0 {
			t.Errorf("calls = (task:%d, status:%d, art:%d, msg:%d), want (2, 1, 1, 0)", taskCalls, statusCalls, artifactCalls, messageCalls)
		}
		if taskSawArts != 0 {
			t.Errorf("TaskConverter saw %d artifacts on post-artifact bare Task, want 0 (must receive incoming Task payload)", taskSawArts)
		}
		if len(gotEvents) != 2 {
			t.Fatalf("len(gotEvents) = %d, want 2 (working task and status update dropped)", len(gotEvents))
		}
		if afterMetaOK != 2 {
			t.Errorf("afterMetaOK = %d, want 2 (a2a:task_id, a2a:context_id, and a2a:response.id must be populated before AfterRequest)", afterMetaOK)
		}
		if gotEvents[0].Content == nil || gotEvents[0].Content.Parts[0].Text != "art:artifact-chunk" {
			t.Errorf("gotEvents[0] = %+v, want \"art:artifact-chunk\"", gotEvents[0].Content)
		}
		if gotEvents[1].Content == nil || gotEvents[1].Content.Parts[0].Text != "custom-task-done" {
			t.Errorf("gotEvents[1] = %+v, want \"custom-task-done\"", gotEvents[1].Content)
		}
		if gotEvents[1].CustomMetadata["a2a:request"] == nil || gotEvents[1].CustomMetadata["a2a:response"] == nil {
			t.Errorf("final event missing a2a:request or a2a:response: %+v", gotEvents[1].CustomMetadata)
		}
	})

	t.Run("message_converter_stamps_context_id_and_non_extension_bypasses_all_slots", func(t *testing.T) {
		var msgCalls, nonExtCalls int
		extMsg := a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("hello"))
		extMsg.ContextID = "msg-ctx-1"
		extMsg.Metadata = adkExtMeta()

		remExt, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return &recordingA2AClient{
					stream: func(context.Context, *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
						return func(yield func(a2a.Event, error) bool) {
							yield(extMsg, nil)
						}
					},
				}, nil
			},
			MessageConverter: func(ctx agent.InvocationContext, msg *a2a.Message, _ adka2a.A2APartConverter) (*session.Event, error) {
				msgCalls++
				return &session.Event{
					Author:       ctx.Agent().Name(),
					InvocationID: ctx.InvocationID(),
					LLMResponse: model.LLMResponse{
						Content:      genai.NewContentFromText("msg:"+msg.Parts[0].Text(), genai.RoleModel),
						TurnComplete: true,
					},
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A(ext) error = %v", err)
		}
		_, sess := buildTestSession(t, "app", "u1", "s1", makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("hi")))
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     remExt,
			Session:   sess,
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		var extEvs []*session.Event
		for ev, runErr := range remExt.Run(ictx) {
			if runErr != nil {
				t.Fatalf("remExt.Run() error = %v", runErr)
			}
			extEvs = append(extEvs, ev)
		}
		if msgCalls != 1 || len(extEvs) != 1 || extEvs[0].CustomMetadata["a2a:context_id"] != "msg-ctx-1" {
			t.Errorf("MessageConverter result = (calls:%d, evs:%d, meta:%+v), want calls=1, a2a:context_id=\"msg-ctx-1\"", msgCalls, len(extEvs), extEvs[0].CustomMetadata)
		}

		// Non-extension stream must NOT invoke any per-slot converter.
		remLegacy, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return &recordingA2AClient{
					stream: func(context.Context, *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
						return func(yield func(a2a.Event, error) bool) {
							if !yield(&a2a.Task{ID: "t-leg", ContextID: "c-leg", Status: a2a.TaskStatus{State: a2a.TaskStateWorking}}, nil) {
								return
							}
							if !yield(&a2a.TaskArtifactUpdateEvent{
								TaskID:    "t-leg",
								ContextID: "c-leg",
								LastChunk: true,
								Artifact:  &a2a.Artifact{ID: "a-leg", Parts: a2a.ContentParts{a2a.NewTextPart("leg-art")}},
							}, nil) {
								return
							}
							yield(&a2a.TaskStatusUpdateEvent{
								TaskID:    "t-leg",
								ContextID: "c-leg",
								Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
							}, nil)
						}
					},
				}, nil
			},
			TaskConverter: func(agent.InvocationContext, *a2a.Task, adka2a.A2APartConverter) (*session.Event, error) {
				nonExtCalls++
				return nil, nil
			},
			StatusUpdateConverter: func(agent.InvocationContext, *a2a.TaskStatusUpdateEvent, adka2a.A2APartConverter) (*session.Event, error) {
				nonExtCalls++
				return nil, nil
			},
			ArtifactUpdateConverter: func(agent.InvocationContext, *a2a.TaskArtifactUpdateEvent, adka2a.A2APartConverter) (*session.Event, error) {
				nonExtCalls++
				return nil, nil
			},
			MessageConverter: func(agent.InvocationContext, *a2a.Message, adka2a.A2APartConverter) (*session.Event, error) {
				nonExtCalls++
				return nil, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A(legacy) error = %v", err)
		}
		ictxLeg := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     remLegacy,
			Session:   sess,
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		for _, runErr := range remLegacy.Run(ictxLeg) {
			if runErr != nil {
				t.Fatalf("remLegacy.Run() error = %v", runErr)
			}
		}
		if nonExtCalls != 0 {
			t.Errorf("nonExtCalls = %d, want 0 when ADKExtensionURI is absent", nonExtCalls)
		}
	})

	t.Run("slot_converter_error_yields_error_in_mode_unset", func(t *testing.T) {
		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return &recordingA2AClient{
					stream: func(context.Context, *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
						return func(yield func(a2a.Event, error) bool) {
							yield(&a2a.Task{
								ID:        "t-err",
								ContextID: "c-err",
								Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
								Metadata:  adkExtMeta(),
							}, nil)
						}
					},
				}, nil
			},
			TaskConverter: func(agent.InvocationContext, *a2a.Task, adka2a.A2APartConverter) (*session.Event, error) {
				return nil, errors.New("boom-slot")
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}
		_, sess := buildTestSession(t, "app", "u1", "s1", makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("hi")))
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     rem,
			Session:   sess,
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		var gotErr error
		for _, runErr := range rem.Run(ictx) {
			if runErr != nil {
				gotErr = runErr
				break
			}
		}
		if gotErr == nil || !strings.Contains(gotErr.Error(), "boom-slot") {
			t.Errorf("gotErr = %v, want error containing \"boom-slot\"", gotErr)
		}
	})

	t.Run("each_slot_converter_disables_history_continuation_while_keeping_explicit_fr_resume", func(t *testing.T) {
		slots := []struct {
			name  string
			apply func(*remoteagent.A2AConfig)
		}{
			{
				name: "task_converter",
				apply: func(c *remoteagent.A2AConfig) {
					c.TaskConverter = func(ctx agent.InvocationContext, task *a2a.Task, pc adka2a.A2APartConverter) (*session.Event, error) {
						return adka2a.ToSessionEventWithParts(ctx, task, pc)
					}
				},
			},
			{
				name: "status_update_converter",
				apply: func(c *remoteagent.A2AConfig) {
					c.StatusUpdateConverter = func(ctx agent.InvocationContext, u *a2a.TaskStatusUpdateEvent, pc adka2a.A2APartConverter) (*session.Event, error) {
						return adka2a.ToSessionEventWithParts(ctx, u, pc)
					}
				},
			},
			{
				name: "artifact_update_converter",
				apply: func(c *remoteagent.A2AConfig) {
					c.ArtifactUpdateConverter = func(ctx agent.InvocationContext, u *a2a.TaskArtifactUpdateEvent, pc adka2a.A2APartConverter) (*session.Event, error) {
						return adka2a.ToSessionEventWithParts(ctx, u, pc)
					}
				},
			},
			{
				name: "message_converter",
				apply: func(c *remoteagent.A2AConfig) {
					c.MessageConverter = func(ctx agent.InvocationContext, m *a2a.Message, pc adka2a.A2APartConverter) (*session.Event, error) {
						return adka2a.ToSessionEventWithParts(ctx, m, pc)
					}
				},
			},
		}

		for _, sc := range slots {
			t.Run(sc.name, func(t *testing.T) {
				paused := makeSessionEvent(agentName, "", genai.RoleModel, &genai.Part{
					FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "ask_user", Args: map[string]any{}},
				})
				paused.TurnComplete = true
				paused.CustomMetadata = map[string]any{
					"a2a:task_id":    "paused-t1",
					"a2a:context_id": "ctx-1",
					"a2a:response":   map[string]any{"id": "paused-t1", "contextId": "ctx-1", "status": map[string]any{"state": "TASK_STATE_INPUT_REQUIRED"}},
				}

				var captured []*a2a.Message
				cfg := remoteagent.A2AConfig{
					Name:      agentName,
					AgentCard: testStaticCard(agentName),
					ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
						return &recordingA2AClient{
							onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
								captured = append(captured, req.Message)
							},
						}, nil
					},
				}
				sc.apply(&cfg)
				rem, err := remoteagent.NewA2A(cfg)
				if err != nil {
					t.Fatalf("NewA2A() error = %v", err)
				}

				// 1) Explicit FunctionResponse still attaches TaskID and ContextID.
				frAns := makeSessionEvent("user", "", genai.RoleUser, &genai.Part{
					FunctionResponse: &genai.FunctionResponse{ID: "call-1", Name: "ask_user", Response: map[string]any{"answer": "yes"}},
				})
				_, sessFR := buildTestSession(t, "app", "u1", "s-fr", paused, frAns)
				ictxFR := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
					Agent:     rem,
					Session:   sessFR,
					RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
				})
				for _, runErr := range rem.Run(ictxFR) {
					if runErr != nil {
						t.Fatalf("rem.Run(FR) error = %v", runErr)
					}
				}

				// 2) History-path text turn keeps ContextID == "ctx-1" but clears TaskID == "".
				textAns := makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("plain text reply"))
				_, sessHist := buildTestSession(t, "app", "u1", "s-hist", paused, textAns)
				ictxHist := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
					Agent:     rem,
					Session:   sessHist,
					RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
				})
				for _, runErr := range rem.Run(ictxHist) {
					if runErr != nil {
						t.Fatalf("rem.Run(Hist) error = %v", runErr)
					}
				}

				if len(captured) != 2 {
					t.Fatalf("len(captured) = %d, want 2", len(captured))
				}
				if captured[0].TaskID != "paused-t1" || captured[0].ContextID != "ctx-1" {
					t.Errorf("explicit FR routing = (%q, %q), want (\"paused-t1\", \"ctx-1\")", captured[0].TaskID, captured[0].ContextID)
				}
				if captured[1].TaskID != "" || captured[1].ContextID != "ctx-1" {
					t.Errorf("history routing with %s = (%q, %q), want (\"\", \"ctx-1\")", sc.name, captured[1].TaskID, captured[1].ContextID)
				}
			})
		}
	})
}
