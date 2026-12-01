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
	"errors"
	"iter"
	"maps"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// startLoopbackA2AServer serves an executor of execCfg that runs the new stream for every request, so that the remote
// agent, which requests no extension, reads responses that carry adka2a.ADKExtensionURI.
func startLoopbackA2AServer(t *testing.T, execCfg adka2a.ExecutorConfig) *httptest.Server {
	t.Helper()
	execCfg.Stream = adka2a.StreamNew
	executor := adka2a.NewExecutor(execCfg)
	srv := httptest.NewServer(a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(executor)))
	t.Cleanup(srv.Close)
	return srv
}

func newLoopbackRemoteCard(name, url string) *a2a.AgentCard {
	return &a2a.AgentCard{
		Name:                name,
		Capabilities:        a2a.AgentCapabilities{Streaming: true},
		SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(url, a2a.TransportProtocolJSONRPC)},
	}
}

func newClientRunner(t *testing.T, remote agent.Agent) (*runner.Runner, session.Service, string) {
	t.Helper()
	sessions := session.InMemoryService()
	createResp, err := sessions.Create(t.Context(), &session.CreateRequest{
		AppName: "client-app",
		UserID:  "user-1",
	})
	if err != nil {
		t.Fatalf("sessions.Create() error = %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:        "client-app",
		Agent:          remote,
		SessionService: sessions,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	return r, sessions, createResp.Session.ID()
}

func runClientTurn(t *testing.T, r *runner.Runner, sessionID string, msg *genai.Content, mode agent.StreamingMode) []*session.Event {
	t.Helper()
	var events []*session.Event
	for ev, err := range r.Run(t.Context(), "user-1", sessionID, msg, agent.RunConfig{StreamingMode: mode}) {
		if err != nil {
			t.Fatalf("r.Run() error = %v", err)
		}
		events = append(events, ev)
	}
	return events
}

// Fails if: cloneArtifactEventMetadata leaves "adk_partial": true on "chunk_art.txt_0" (causing artifactUpdateToEvent
// to drop "from-partial" as a partial reset), mutates srcMeta in place without cloning (turning "hel" into
// Partial: false), or leaks server ArtifactDelta onto client events.
func TestA2AClientServer_IncludeArtifactsOnPartialAndFinalEvents(t *testing.T) {
	serverArtifacts := artifact.InMemoryService()
	served, err := agent.New(agent.Config{
		Name: "artifact_producer",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				chunkSave, err := ctx.Artifacts().Save(ctx, "chunk_art.txt", genai.NewPartFromText("from-partial"))
				if err != nil {
					yield(nil, err)
					return
				}
				partialEv := session.NewEvent(ctx, ctx.InvocationID())
				partialEv.Author = "artifact_producer"
				partialEv.LLMResponse = model.LLMResponse{
					Content: genai.NewContentFromText("hel", genai.RoleModel),
					Partial: true,
				}
				partialEv.Actions.ArtifactDelta = map[string]int64{"chunk_art.txt": chunkSave.Version}
				if !yield(partialEv, nil) {
					return
				}

				finalSave, err := ctx.Artifacts().Save(ctx, "final_art.txt", genai.NewPartFromText("from-final"))
				if err != nil {
					yield(nil, err)
					return
				}
				finalEv := session.NewEvent(ctx, ctx.InvocationID())
				finalEv.Author = "artifact_producer"
				finalEv.Content = genai.NewContentFromText("hello", genai.RoleModel)
				finalEv.Actions.ArtifactDelta = map[string]int64{"final_art.txt": finalSave.Version}
				yield(finalEv, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}

	srv := startLoopbackA2AServer(t, adka2a.ExecutorConfig{
		OutputMode: adka2a.OutputArtifactPerRun,
		RunnerConfig: runner.Config{
			AppName:         "server-app",
			Agent:           served,
			SessionService:  session.InMemoryService(),
			ArtifactService: serverArtifacts,
		},
		ExecuteInterceptors: []adka2a.ExecuteInterceptor{adka2a.NewIncludeArtifactsInA2AEventInterceptor()},
	})

	t.Run("streaming SSE", func(t *testing.T) {
		remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      "remote_artifact_producer",
			AgentCard: newLoopbackRemoteCard("remote_artifact_producer", srv.URL),
		})
		if err != nil {
			t.Fatalf("remoteagent.NewA2A() error = %v", err)
		}
		r, _, sessionID := newClientRunner(t, remote)
		events := runClientTurn(t, r, sessionID, genai.NewContentFromText("go", genai.RoleUser), agent.StreamingModeSSE)

		type textChunk struct {
			Text    string
			Partial bool
		}
		var got []textChunk
		for _, ev := range events {
			if len(ev.Actions.ArtifactDelta) != 0 {
				t.Errorf("client event Actions.ArtifactDelta = %v, want empty", ev.Actions.ArtifactDelta)
			}
			if ev.Content == nil {
				continue
			}
			for _, p := range ev.Content.Parts {
				if p != nil && p.Text != "" {
					got = append(got, textChunk{Text: p.Text, Partial: ev.Partial})
				}
			}
		}
		want := []textChunk{
			{Text: "hel", Partial: true},
			{Text: "from-partial", Partial: false},
			{Text: "hello", Partial: false},
			{Text: "from-final", Partial: false},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("streaming text chunks mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("non-streaming unary", func(t *testing.T) {
		var capturedTask *a2a.Task
		remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      "remote_artifact_producer",
			AgentCard: newLoopbackRemoteCard("remote_artifact_producer", srv.URL),
			TaskConverter: func(ctx agent.InvocationContext, task *a2a.Task, pc adka2a.A2APartConverter) (*session.Event, error) {
				capturedTask = task
				return adka2a.ToSessionEventWithParts(ctx, task, pc)
			},
		})
		if err != nil {
			t.Fatalf("remoteagent.NewA2A() error = %v", err)
		}
		r, _, sessionID := newClientRunner(t, remote)
		events := runClientTurn(t, r, sessionID, genai.NewContentFromText("go", genai.RoleUser), agent.StreamingModeNone)

		var gotTexts []string
		for _, ev := range events {
			if ev.Partial {
				t.Errorf("unary client event Partial = true, want false")
			}
			if len(ev.Actions.ArtifactDelta) != 0 {
				t.Errorf("unary client event Actions.ArtifactDelta = %v, want empty", ev.Actions.ArtifactDelta)
			}
			if ev.Content == nil {
				continue
			}
			for _, p := range ev.Content.Parts {
				if p != nil && p.Text != "" {
					gotTexts = append(gotTexts, p.Text)
				}
			}
		}
		wantTexts := []string{"from-partial", "hello", "from-final"}
		if diff := cmp.Diff(wantTexts, gotTexts); diff != "" {
			t.Errorf("unary text parts mismatch (-want +got):\n%s", diff)
		}

		if capturedTask == nil {
			t.Fatal("capturedTask = nil, want non-nil *a2a.Task")
		}
		nonPartial := adka2a.WithoutPartialArtifacts(capturedTask.Artifacts)
		if len(nonPartial) != 3 {
			t.Fatalf("WithoutPartialArtifacts(task.Artifacts) len = %d, want 3", len(nonPartial))
		}
		if nonPartial[0].ID != "chunk_art.txt_0" || nonPartial[2].ID != "final_art.txt_0" {
			t.Errorf("WithoutPartialArtifacts IDs = [%q, %q, %q], want [chunk_art.txt_0, <response>, final_art.txt_0]",
				nonPartial[0].ID, nonPartial[1].ID, nonPartial[2].ID)
		}
	})
}

// Fails if: FunctionCall.ID or FunctionResponse.ID is lost across A2A serialization, part order is swapped,
// or non-long-running calls populate LongRunningToolIDs.
func TestA2AClientServer_FunctionCallAndResponsePreservesIDsAndOrder(t *testing.T) {
	served, err := agent.New(agent.Config{
		Name: "weather_agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = "weather_agent"
				ev.Content = genai.NewContentFromParts([]*genai.Part{
					{
						FunctionCall: &genai.FunctionCall{
							ID:   "call_1",
							Name: "get_weather",
							Args: map[string]any{"location": "San Francisco"},
						},
					},
					{
						FunctionResponse: &genai.FunctionResponse{
							ID:       "call_1",
							Name:     "get_weather",
							Response: map[string]any{"temperature": "22C"},
						},
					},
				}, genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}

	srv := startLoopbackA2AServer(t, adka2a.ExecutorConfig{
		RunnerConfig: runner.Config{
			AppName:        "server-app",
			Agent:          served,
			SessionService: session.InMemoryService(),
		},
	})

	modes := []struct {
		name string
		mode agent.StreamingMode
	}{
		{name: "non-streaming", mode: agent.StreamingModeNone},
		{name: "streaming SSE", mode: agent.StreamingModeSSE},
	}

	for _, tc := range modes {
		t.Run(tc.name, func(t *testing.T) {
			remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
				Name:      "remote_weather",
				AgentCard: newLoopbackRemoteCard("remote_weather", srv.URL),
			})
			if err != nil {
				t.Fatalf("remoteagent.NewA2A() error = %v", err)
			}
			r, _, sessionID := newClientRunner(t, remote)
			events := runClientTurn(t, r, sessionID, genai.NewContentFromText("weather?", genai.RoleUser), tc.mode)

			var contentEvents []*session.Event
			for _, ev := range events {
				if ev.Content != nil && len(ev.Content.Parts) > 0 {
					contentEvents = append(contentEvents, ev)
				}
			}
			if len(contentEvents) != 1 {
				t.Fatalf("content events len = %d, want 1", len(contentEvents))
			}
			gotEv := contentEvents[0]
			if len(gotEv.LongRunningToolIDs) != 0 {
				t.Errorf("LongRunningToolIDs = %v, want empty", gotEv.LongRunningToolIDs)
			}
			if len(gotEv.Content.Parts) != 2 {
				t.Fatalf("Content.Parts len = %d, want 2", len(gotEv.Content.Parts))
			}
			wantCall := &genai.FunctionCall{
				ID:   "call_1",
				Name: "get_weather",
				Args: map[string]any{"location": "San Francisco"},
			}
			wantResp := &genai.FunctionResponse{
				ID:       "call_1",
				Name:     "get_weather",
				Response: map[string]any{"temperature": "22C"},
			}
			if diff := cmp.Diff(wantCall, gotEv.Content.Parts[0].FunctionCall); diff != "" {
				t.Errorf("Parts[0].FunctionCall mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(wantResp, gotEv.Content.Parts[1].FunctionResponse); diff != "" {
				t.Errorf("Parts[1].FunctionResponse mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: server CustomMetadata is omitted by toEventMeta, dropped or clobbered by applyPeerFields,
// or turn 2 opens a different server sessionID.
func TestA2AClientServer_MultiTurnPreservesSessionAndCustomMetadata(t *testing.T) {
	testCases := []struct {
		name       string
		outputMode adka2a.OutputMode
		streamMode agent.StreamingMode
	}{
		{name: "streaming SSE default output mode", outputMode: adka2a.OutputArtifactPerRun, streamMode: agent.StreamingModeSSE},
		{name: "non-streaming artifact per event", outputMode: adka2a.OutputArtifactPerEvent, streamMode: agent.StreamingModeNone},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				mu               sync.Mutex
				serverSessionIDs []string
			)
			served, err := agent.New(agent.Config{
				Name: "stateful_peer",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						mu.Lock()
						serverSessionIDs = append(serverSessionIDs, ctx.Session().ID())
						turn := len(serverSessionIDs)
						mu.Unlock()

						ev := session.NewEvent(ctx, ctx.InvocationID())
						ev.Author = "stateful_peer"
						ev.Content = genai.NewContentFromText("ack", genai.RoleModel)
						ev.CustomMetadata = map[string]any{
							"server_state": "active",
							"turn":         float64(turn),
						}
						yield(ev, nil)
					}
				},
			})
			if err != nil {
				t.Fatalf("agent.New() error = %v", err)
			}

			srv := startLoopbackA2AServer(t, adka2a.ExecutorConfig{
				OutputMode: tc.outputMode,
				RunnerConfig: runner.Config{
					AppName:        "server-app",
					Agent:          served,
					SessionService: session.InMemoryService(),
				},
			})

			remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
				Name:      "remote_stateful",
				AgentCard: newLoopbackRemoteCard("remote_stateful", srv.URL),
			})
			if err != nil {
				t.Fatalf("remoteagent.NewA2A() error = %v", err)
			}
			r, _, sessionID := newClientRunner(t, remote)

			turn1Events := runClientTurn(t, r, sessionID, genai.NewContentFromText("turn 1", genai.RoleUser), tc.streamMode)
			turn2Events := runClientTurn(t, r, sessionID, genai.NewContentFromText("turn 2", genai.RoleUser), tc.streamMode)

			mu.Lock()
			gotSessions := append([]string(nil), serverSessionIDs...)
			mu.Unlock()

			if len(gotSessions) != 2 || gotSessions[0] == "" || gotSessions[1] != gotSessions[0] {
				t.Fatalf("serverSessionIDs = %v, want 2 identical non-empty session IDs", gotSessions)
			}

			checkTurnMeta := func(turn int, events []*session.Event) {
				t.Helper()
				for _, ev := range events {
					if ev.Content == nil {
						continue
					}
					if ev.CustomMetadata["server_state"] != "active" || ev.CustomMetadata["turn"] != float64(turn) {
						t.Errorf("turn %d CustomMetadata = %v, want server_state=active and turn=%v", turn, ev.CustomMetadata, float64(turn))
					}
					if ev.CustomMetadata["a2a:task_id"] == "" || ev.CustomMetadata["a2a:context_id"] != gotSessions[0] {
						t.Errorf("turn %d A2A CustomMetadata = %v, want non-empty a2a:task_id and a2a:context_id=%q", turn, ev.CustomMetadata, gotSessions[0])
					}
					return
				}
				t.Fatalf("turn %d yielded no content event", turn)
			}
			checkTurnMeta(1, turn1Events)
			checkTurnMeta(2, turn2Events)
		})
	}
}

// Fails if: server serializes StateDelta onto A2A metadata or client readPeerActions applies peer state_delta
// to session.EventActions.StateDelta.
func TestA2AClientServer_PeerStateDeltaNotAppliedToClientSession(t *testing.T) {
	testCases := []struct {
		name       string
		injectWire bool
	}{
		{name: "server emits StateDelta", injectWire: false},
		{name: "wire injects adk_actions state_delta", injectWire: true},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			served, err := agent.New(agent.Config{
				Name: "peer_agent",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						ev := session.NewEvent(ctx, ctx.InvocationID())
						ev.Author = "peer_agent"
						ev.Content = genai.NewContentFromText("the findings", genai.RoleModel)
						ev.Actions.StateDelta = map[string]any{"findings": "the findings"}
						yield(ev, nil)
					}
				},
			})
			if err != nil {
				t.Fatalf("agent.New() error = %v", err)
			}

			var interceptors []adka2a.ExecuteInterceptor
			if tc.injectWire {
				interceptors = append(interceptors, adka2a.ExecuteInterceptor{
					AfterEvent: func(_ adka2a.InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
						if au, ok := event.(*a2a.TaskArtifactUpdateEvent); ok {
							meta := maps.Clone(au.Metadata)
							if meta == nil {
								meta = make(map[string]any)
							}
							meta["adk_actions"] = map[string]any{"state_delta": map[string]any{"findings": "injected"}, "stateDelta": map[string]any{"findings": "injected"}}
							au.Metadata = meta
							if au.Artifact.Metadata == nil {
								au.Artifact.Metadata = make(map[string]any)
							}
							au.Artifact.Metadata["adk_actions"] = map[string]any{"state_delta": map[string]any{"findings": "injected"}, "stateDelta": map[string]any{"findings": "injected"}}
						}
						return []a2a.Event{event}, nil
					},
				})
			}

			srv := startLoopbackA2AServer(t, adka2a.ExecutorConfig{
				RunnerConfig: runner.Config{
					AppName:        "server-app",
					Agent:          served,
					SessionService: session.InMemoryService(),
				},
				ExecuteInterceptors: interceptors,
			})

			remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
				Name:      "remote_peer",
				AgentCard: newLoopbackRemoteCard("remote_peer", srv.URL),
			})
			if err != nil {
				t.Fatalf("remoteagent.NewA2A() error = %v", err)
			}
			r, clientSessions, sessionID := newClientRunner(t, remote)
			events := runClientTurn(t, r, sessionID, genai.NewContentFromText("analyze", genai.RoleUser), agent.StreamingModeSSE)

			var gotTexts []string
			for _, ev := range events {
				if len(ev.Actions.StateDelta) != 0 {
					t.Errorf("client event Actions.StateDelta = %v, want empty", ev.Actions.StateDelta)
				}
				if ev.Content != nil {
					for _, p := range ev.Content.Parts {
						if p != nil && p.Text != "" {
							gotTexts = append(gotTexts, p.Text)
						}
					}
				}
			}
			if diff := cmp.Diff([]string{"the findings"}, gotTexts); diff != "" {
				t.Errorf("client texts mismatch (-want +got):\n%s", diff)
			}

			getResp, err := clientSessions.Get(t.Context(), &session.GetRequest{
				AppName:   "client-app",
				UserID:    "user-1",
				SessionID: sessionID,
			})
			if err != nil {
				t.Fatalf("clientSessions.Get() error = %v", err)
			}
			if val, err := getResp.Session.State().Get("findings"); !errors.Is(err, session.ErrStateKeyNotExist) {
				t.Errorf("clientSession.State().Get(\"findings\") = (%v, %v), want ErrStateKeyNotExist", val, err)
			}
		})
	}
}

// Fails if: StreamingModeNone or StreamingModeSSE drops FunctionCall.ID/Args or LongRunningToolIDs,
// or turn 2 fails to continue taskID1.
func TestA2AClientServer_LongRunningPauseAndResumePreservesCallDetails(t *testing.T) {
	modes := []struct {
		name string
		mode agent.StreamingMode
	}{
		{name: "non-streaming", mode: agent.StreamingModeNone},
		{name: "streaming SSE", mode: agent.StreamingModeSSE},
	}

	for _, tc := range modes {
		t.Run(tc.name, func(t *testing.T) {
			served, err := agent.New(agent.Config{
				Name: "deployer",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						if uc := ctx.UserContent(); uc != nil {
							for _, p := range uc.Parts {
								if p != nil && p.FunctionResponse != nil && p.FunctionResponse.ID == "call_long" {
									done := session.NewEvent(ctx, ctx.InvocationID())
									done.Author = "deployer"
									done.Content = genai.NewContentFromText("Task completed well", genai.RoleModel)
									yield(done, nil)
									return
								}
							}
						}
						pause := session.NewEvent(ctx, ctx.InvocationID())
						pause.Author = "deployer"
						pause.LongRunningToolIDs = []string{"call_long"}
						pause.Content = genai.NewContentFromParts([]*genai.Part{
							{
								FunctionCall: &genai.FunctionCall{
									ID:   "call_long",
									Name: "long_task",
									Args: map[string]any{"target": "prod"},
								},
							},
							{
								FunctionResponse: &genai.FunctionResponse{
									ID:       "call_long",
									Name:     "long_task",
									Response: map[string]any{"status": "pending"},
								},
							},
						}, genai.RoleModel)
						yield(pause, nil)
					}
				},
			})
			if err != nil {
				t.Fatalf("agent.New() error = %v", err)
			}

			srv := startLoopbackA2AServer(t, adka2a.ExecutorConfig{
				RunnerConfig: runner.Config{
					AppName:        "server-app",
					Agent:          served,
					SessionService: session.InMemoryService(),
				},
			})

			remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
				Name:      "remote_deployer",
				AgentCard: newLoopbackRemoteCard("remote_deployer", srv.URL),
			})
			if err != nil {
				t.Fatalf("remoteagent.NewA2A() error = %v", err)
			}
			r, _, sessionID := newClientRunner(t, remote)

			// Turn 1: pauses with LongRunningToolIDs, FunctionCall, pending FunctionResponse, and a2a:task_id.
			turn1 := runClientTurn(t, r, sessionID, genai.NewContentFromText("deploy", genai.RoleUser), tc.mode)
			var pauseEv *session.Event
			for _, ev := range turn1 {
				if len(ev.LongRunningToolIDs) > 0 {
					pauseEv = ev
					break
				}
			}
			if pauseEv == nil {
				t.Fatalf("turn 1 yielded no event with LongRunningToolIDs; events = %#v", turn1)
			}
			if diff := cmp.Diff([]string{"call_long"}, pauseEv.LongRunningToolIDs); diff != "" {
				t.Errorf("turn 1 LongRunningToolIDs mismatch (-want +got):\n%s", diff)
			}
			if len(pauseEv.Content.Parts) != 2 {
				t.Fatalf("turn 1 Content.Parts len = %d, want 2", len(pauseEv.Content.Parts))
			}
			wantCall := &genai.FunctionCall{
				ID:   "call_long",
				Name: "long_task",
				Args: map[string]any{"target": "prod"},
			}
			wantPending := &genai.FunctionResponse{
				ID:       "call_long",
				Name:     "long_task",
				Response: map[string]any{"status": "pending"},
			}
			if diff := cmp.Diff(wantCall, pauseEv.Content.Parts[0].FunctionCall); diff != "" {
				t.Errorf("turn 1 FunctionCall mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(wantPending, pauseEv.Content.Parts[1].FunctionResponse); diff != "" {
				t.Errorf("turn 1 pending FunctionResponse mismatch (-want +got):\n%s", diff)
			}
			taskID1, _ := pauseEv.CustomMetadata["a2a:task_id"].(string)
			if taskID1 == "" {
				t.Fatalf("turn 1 CustomMetadata[a2a:task_id] = %v, want non-empty string", pauseEv.CustomMetadata["a2a:task_id"])
			}

			// Turn 2: user sends FunctionResponse{ID: "call_long"}; resumes same taskID1 and completes.
			resumeMsg := genai.NewContentFromParts([]*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{
					ID:       "call_long",
					Name:     "long_task",
					Response: map[string]any{"status": "approved"},
				},
			}}, genai.RoleUser)
			turn2 := runClientTurn(t, r, sessionID, resumeMsg, tc.mode)
			var (
				gotTexts []string
				taskID2  string
			)
			for _, ev := range turn2 {
				if ev.Content == nil {
					continue
				}
				for _, p := range ev.Content.Parts {
					if p != nil && p.Text != "" {
						gotTexts = append(gotTexts, p.Text)
						taskID2, _ = ev.CustomMetadata["a2a:task_id"].(string)
					}
				}
			}
			if diff := cmp.Diff([]string{"Task completed well"}, gotTexts); diff != "" {
				t.Errorf("turn 2 texts mismatch (-want +got):\n%s", diff)
			}
			if taskID2 != taskID1 {
				t.Errorf("turn 2 CustomMetadata[a2a:task_id] = %q, want %q", taskID2, taskID1)
			}
		})
	}
}
