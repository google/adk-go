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
	"slices"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

func testStaticCard(name string) *a2a.AgentCard {
	return &a2a.AgentCard{
		Name:                name,
		SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("https://example.com/a2a", a2a.TransportProtocolJSONRPC)},
	}
}

type recordingA2AClient struct {
	onSend      func(ctx context.Context, req *a2a.SendMessageRequest)
	unaryResult a2a.SendMessageResult
	unaryErr    error
	stream      func(ctx context.Context, req *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error]
	onCancel    func(ctx context.Context, req *a2a.CancelTaskRequest)
}

func (c *recordingA2AClient) SendMessage(ctx context.Context, req *a2a.SendMessageRequest) (a2a.SendMessageResult, error) {
	if c.onSend != nil {
		c.onSend(ctx, req)
	}
	if c.unaryResult == nil && c.unaryErr == nil {
		return a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("ok")), nil
	}
	return c.unaryResult, c.unaryErr
}

func (c *recordingA2AClient) SendStreamingMessage(ctx context.Context, req *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
	if c.onSend != nil {
		c.onSend(ctx, req)
	}
	if c.stream != nil {
		return c.stream(ctx, req)
	}
	return func(yield func(a2a.Event, error) bool) {
		yield(a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("ok")), nil)
	}
}

func (c *recordingA2AClient) CancelTask(ctx context.Context, req *a2a.CancelTaskRequest) (*a2a.Task, error) {
	if c.onCancel != nil {
		c.onCancel(ctx, req)
	}
	return &a2a.Task{ID: req.ID, Status: a2a.TaskStatus{State: a2a.TaskStateCanceled}}, nil
}

func (c *recordingA2AClient) Destroy() error { return nil }

func buildTestSession(t *testing.T, appName, userID, sessionID string, events ...*session.Event) (session.Service, session.Session) {
	t.Helper()
	svc := session.InMemoryService()
	createResp, err := svc.Create(t.Context(), &session.CreateRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatalf("svc.Create() error = %v", err)
	}
	sess := createResp.Session
	for _, ev := range events {
		if err := svc.AppendEvent(t.Context(), sess, ev); err != nil {
			t.Fatalf("svc.AppendEvent() error = %v", err)
		}
	}
	getResp, err := svc.Get(t.Context(), &session.GetRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatalf("svc.Get() error = %v", err)
	}
	return svc, getResp.Session
}

func makeSessionEvent(author, scope string, role genai.Role, parts ...*genai.Part) *session.Event {
	ev := session.NewEvent(context.Background(), "inv-seed")
	ev.Author = author
	ev.IsolationScope = scope
	if len(parts) > 0 {
		ev.Content = genai.NewContentFromParts(parts, role)
	}
	return ev
}

func extractA2APartTexts(parts []*a2a.Part) []string {
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if p != nil {
			out = append(out, p.Text())
		}
	}
	return out
}

func TestRemoteAgent_ConfigValidation(t *testing.T) {
	noopCatchAll := func(agent.InvocationContext, *a2a.SendMessageRequest, a2a.Event, error) (*session.Event, error) {
		return nil, nil
	}
	noopTaskConv := func(agent.InvocationContext, *a2a.Task, adka2a.A2APartConverter) (*session.Event, error) {
		return nil, nil
	}
	noopStatusConv := func(agent.InvocationContext, *a2a.TaskStatusUpdateEvent, adka2a.A2APartConverter) (*session.Event, error) {
		return nil, nil
	}
	noopArtifactConv := func(agent.InvocationContext, *a2a.TaskArtifactUpdateEvent, adka2a.A2APartConverter) (*session.Event, error) {
		return nil, nil
	}
	noopMessageConv := func(agent.InvocationContext, *a2a.Message, adka2a.A2APartConverter) (*session.Event, error) {
		return nil, nil
	}

	tests := []struct {
		name    string
		cfg     remoteagent.A2AConfig
		wantErr bool
	}{
		{
			name:    "valid_forwarding_off",
			cfg:     remoteagent.A2AConfig{Name: "w", AgentCard: testStaticCard("w"), SessionContextIDForwarding: remoteagent.SessionContextIDOff},
			wantErr: false,
		},
		{
			name:    "valid_forwarding_raw",
			cfg:     remoteagent.A2AConfig{Name: "w", AgentCard: testStaticCard("w"), SessionContextIDForwarding: remoteagent.SessionContextIDRaw},
			wantErr: false,
		},
		{
			name:    "valid_forwarding_namespaced_and_all_slot_converters",
			cfg:     remoteagent.A2AConfig{Name: "w", AgentCard: testStaticCard("w"), SessionContextIDForwarding: remoteagent.SessionContextIDNamespaced, TaskConverter: noopTaskConv, StatusUpdateConverter: noopStatusConv, ArtifactUpdateConverter: noopArtifactConv, MessageConverter: noopMessageConv},
			wantErr: false,
		},
		{
			name:    "invalid_session_context_id_forwarding",
			cfg:     remoteagent.A2AConfig{Name: "w", AgentCard: testStaticCard("w"), SessionContextIDForwarding: remoteagent.SessionContextIDForwarding("invalid")},
			wantErr: true,
		},
		{
			name:    "invalid_converter_plus_task_converter",
			cfg:     remoteagent.A2AConfig{Name: "w", AgentCard: testStaticCard("w"), Converter: noopCatchAll, TaskConverter: noopTaskConv},
			wantErr: true,
		},
		{
			name:    "invalid_converter_plus_status_converter",
			cfg:     remoteagent.A2AConfig{Name: "w", AgentCard: testStaticCard("w"), Converter: noopCatchAll, StatusUpdateConverter: noopStatusConv},
			wantErr: true,
		},
		{
			name:    "invalid_converter_plus_artifact_converter",
			cfg:     remoteagent.A2AConfig{Name: "w", AgentCard: testStaticCard("w"), Converter: noopCatchAll, ArtifactUpdateConverter: noopArtifactConv},
			wantErr: true,
		},
		{
			name:    "invalid_converter_plus_message_converter",
			cfg:     remoteagent.A2AConfig{Name: "w", AgentCard: testStaticCard("w"), Converter: noopCatchAll, MessageConverter: noopMessageConv},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := remoteagent.NewA2A(tc.cfg)
			if tc.wantErr {
				if err == nil || got != nil {
					t.Fatalf("NewA2A() = (%v, %v), want (nil, non-nil error)", got, err)
				}
				return
			}
			if err != nil || got == nil {
				t.Fatalf("NewA2A() = (%v, %v), want (non-nil agent, nil)", got, err)
			}
		})
	}
}

func TestRemoteAgent_ContextBuilder_ErrorAndResumePrecedence(t *testing.T) {
	const agentName = "cb_peer"

	t.Run("a_context_builder_error_aborts_before_hooks_and_client", func(t *testing.T) {
		beforeRequestCalls := 0
		clientCalls := 0
		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ContextBuilder: func(agent.InvocationContext, string, adka2a.GenAIPartConverter) ([]*a2a.Part, string, error) {
				return nil, "", errors.New("builder-failed")
			},
			BeforeRequestCallbacks: []remoteagent.BeforeA2ARequestCallback{
				func(agent.Context, *a2a.SendMessageRequest) (*session.Event, error) {
					beforeRequestCalls++
					return nil, nil
				},
			},
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return &recordingA2AClient{
					onSend: func(context.Context, *a2a.SendMessageRequest) {
						clientCalls++
					},
				}, nil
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
		var evs []*session.Event
		var gotErr error
		for ev, runErr := range rem.Run(ictx) {
			if runErr != nil {
				gotErr = runErr
				break
			}
			evs = append(evs, ev)
		}
		if gotErr == nil || !strings.Contains(gotErr.Error(), "builder-failed") {
			t.Fatalf("gotErr = %v, want error wrapping \"builder-failed\"", gotErr)
		}
		if len(evs) != 0 {
			t.Errorf("len(evs) = %d, want 0", len(evs))
		}
		if beforeRequestCalls != 0 {
			t.Errorf("beforeRequestCalls = %d, want 0", beforeRequestCalls)
		}
		if clientCalls != 0 {
			t.Errorf("clientCalls = %d, want 0", clientCalls)
		}
	})

	t.Run("b_direct_user_function_response_resume_bypasses_context_builder", func(t *testing.T) {
		builderCalls := 0
		var captured *a2a.Message

		pauseEv := makeSessionEvent(agentName, "", genai.RoleModel, &genai.Part{
			FunctionCall: &genai.FunctionCall{ID: "fc-resume", Name: "ask_user", Args: map[string]any{}},
		})
		pauseEv.TurnComplete = true
		pauseEv.CustomMetadata = map[string]any{
			"a2a:task_id":    "task-paused",
			"a2a:context_id": "ctx-paused",
			"a2a:response":   map[string]any{"id": "task-paused", "contextId": "ctx-paused", "status": map[string]any{"state": "TASK_STATE_INPUT_REQUIRED"}},
		}
		userFR := makeSessionEvent("user", "", genai.RoleUser, &genai.Part{
			FunctionResponse: &genai.FunctionResponse{ID: "fc-resume", Name: "ask_user", Response: map[string]any{"choice": "A"}},
		})
		_, sess := buildTestSession(t, "app", "u1", "s1", pauseEv, userFR)

		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ContextBuilder: func(agent.InvocationContext, string, adka2a.GenAIPartConverter) ([]*a2a.Part, string, error) {
				builderCalls++
				return []*a2a.Part{a2a.NewTextPart("from-builder")}, "builder-ctx", nil
			},
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return &recordingA2AClient{
					onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
						captured = req.Message
					},
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     rem,
			Session:   sess,
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		for _, runErr := range rem.Run(ictx) {
			if runErr != nil {
				t.Fatalf("rem.Run() error = %v", runErr)
			}
		}
		if builderCalls != 0 {
			t.Errorf("builderCalls = %d, want 0 on non-empty user FunctionResponse resume", builderCalls)
		}
		if captured == nil || captured.TaskID != "task-paused" || captured.ContextID != "ctx-paused" {
			t.Errorf("captured = %+v, want TaskID=\"task-paused\", ContextID=\"ctx-paused\"", captured)
		}
	})

	t.Run("c_credential_only_function_response_falls_back_to_context_builder", func(t *testing.T) {
		builderCalls := 0
		var captured *a2a.Message

		credReq := makeSessionEvent(agentName, "", genai.RoleModel, &genai.Part{
			FunctionCall: &genai.FunctionCall{
				ID:   "cred-fc-1",
				Name: toolauth.RequestCredentialFunctionCallName,
				Args: map[string]any{"functionCallId": "cred-fc-1"},
			},
		})
		credAns := makeSessionEvent("user", "", genai.RoleUser, &genai.Part{
			FunctionResponse: &genai.FunctionResponse{
				ID:       "cred-fc-1",
				Name:     toolauth.RequestCredentialFunctionCallName,
				Response: map[string]any{"ok": true},
			},
		})
		_, sess := buildTestSession(t, "app", "u1", "s1", credReq, credAns)

		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ContextBuilder: func(_ agent.InvocationContext, gotName string, _ adka2a.GenAIPartConverter) ([]*a2a.Part, string, error) {
				builderCalls++
				if gotName != agentName {
					t.Errorf("ContextBuilder agentName = %q, want %q", gotName, agentName)
				}
				return []*a2a.Part{a2a.NewTextPart("rebuilt-after-cred")}, "cb-ctx-1", nil
			},
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return &recordingA2AClient{
					onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
						captured = req.Message
					},
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     rem,
			Session:   sess,
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		for _, runErr := range rem.Run(ictx) {
			if runErr != nil {
				t.Fatalf("rem.Run() error = %v", runErr)
			}
		}
		if builderCalls != 1 {
			t.Errorf("builderCalls = %d, want 1 on credential-only FunctionResponse fallback", builderCalls)
		}
		if captured == nil || captured.ContextID != "cb-ctx-1" || !slices.Equal(extractA2APartTexts(captured.Parts), []string{"rebuilt-after-cred"}) {
			t.Errorf("captured = %+v, want text \"rebuilt-after-cred\" and ContextID=\"cb-ctx-1\"", captured)
		}
	})

	t.Run("d_scoped_user_content_does_not_overwrite_context_builder", func(t *testing.T) {
		builderCalls := 0
		var captured *a2a.Message
		_, sess := buildTestSession(t, "app", "u1", "s1")

		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ContextBuilder: func(agent.InvocationContext, string, adka2a.GenAIPartConverter) ([]*a2a.Part, string, error) {
				builderCalls++
				return []*a2a.Part{a2a.NewTextPart("from-builder")}, "cb-ctx-scoped", nil
			},
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return &recordingA2AClient{
					onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
						captured = req.Message
					},
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:          rem,
			Session:        sess,
			IsolationScope: "node-1",
			UserContent:    genai.NewContentFromText("seeded", genai.RoleUser),
			RunConfig:      &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		for _, runErr := range rem.Run(ictx) {
			if runErr != nil {
				t.Fatalf("rem.Run() error = %v", runErr)
			}
		}
		if builderCalls != 1 {
			t.Errorf("builderCalls = %d, want 1", builderCalls)
		}
		if captured == nil || captured.ContextID != "cb-ctx-scoped" || !slices.Equal(extractA2APartTexts(captured.Parts), []string{"from-builder"}) {
			t.Errorf("captured = %+v, want text [\"from-builder\"] and ContextID=\"cb-ctx-scoped\" (not \"seeded\")", captured)
		}
	})
}

func TestRemoteAgent_ContextBuilder_ScrubsCredentialParts(t *testing.T) {
	const agentName = "scrub_peer"

	credReq := makeSessionEvent(agentName, "", genai.RoleModel, &genai.Part{
		FunctionCall: &genai.FunctionCall{
			ID:   "cred-call-9",
			Name: toolauth.RequestCredentialFunctionCallName,
			Args: map[string]any{"functionCallId": "cred-call-9"},
		},
	})
	// Answered under a custom/renamed tool name, matched by ID via agentFunctionCallNamesByID.
	credRespByID := makeSessionEvent("user", "", genai.RoleUser, &genai.Part{
		FunctionResponse: &genai.FunctionResponse{
			ID:       "cred-call-9",
			Name:     "renamed_answer",
			Response: map[string]any{"token": "secret-by-id"},
		},
	})
	// AuthConfig-shaped FunctionResponse under an arbitrary tool name.
	authConfigResp := makeSessionEvent("user", "", genai.RoleUser, &genai.Part{
		FunctionResponse: &genai.FunctionResponse{
			ID:   "other-id",
			Name: "some_tool",
			Response: map[string]any{
				"authScheme":        map[string]any{"type": "apiKey"},
				"rawAuthCredential": map[string]any{"apiKey": "top-secret"},
			},
		},
	})
	plainUser := makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("hello"))

	_, sess := buildTestSession(t, "app", "u1", "s1", credReq, credRespByID, authConfigResp, plainUser)

	customGenAICalls := 0
	var captured *a2a.Message

	rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
		Name:      agentName,
		AgentCard: testStaticCard(agentName),
		GenAIPartConverter: func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			customGenAICalls++
			return adka2a.ToA2AParts([]*genai.Part{part}, nil)
		},
		ContextBuilder: func(ctx agent.InvocationContext, _ string, partConverter adka2a.GenAIPartConverter) ([]*a2a.Part, string, error) {
			var out []*a2a.Part
			evs := ctx.Session().Events()
			for i := range evs.Len() {
				ev := evs.At(i)
				if ev == nil || ev.Content == nil {
					continue
				}
				for _, p := range ev.Content.Parts {
					aps, convErr := partConverter(ctx, ev, p)
					if convErr != nil {
						return nil, "", convErr
					}
					out = append(out, aps...)
				}
			}
			// Also pass a synthetic nil-event credential part and nil-event AuthConfig response!
			synthCredFC := &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   "synth-cred",
					Name: toolauth.RequestCredentialFunctionCallName,
				},
			}
			credParts, convErr := partConverter(ctx, nil, synthCredFC)
			if convErr != nil {
				return nil, "", convErr
			}
			out = append(out, credParts...)
			synthAuthResp := &genai.Part{
				FunctionResponse: &genai.FunctionResponse{
					ID:   "synth-resp",
					Name: "custom_auth",
					Response: map[string]any{
						"exchanged_auth_credential": map[string]any{"access_token": "leak"},
					},
				},
			}
			authParts, convErr := partConverter(ctx, nil, synthAuthResp)
			if convErr != nil {
				return nil, "", convErr
			}
			out = append(out, authParts...)
			return out, "scrubbed-ctx", nil
		},
		ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
			return &recordingA2AClient{
				onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
					captured = req.Message
				},
			}, nil
		},
	})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:     rem,
		Session:   sess,
		RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
	})
	for _, runErr := range rem.Run(ictx) {
		if runErr != nil {
			t.Fatalf("rem.Run() error = %v", runErr)
		}
	}
	if customGenAICalls != 1 {
		t.Errorf("customGenAICalls = %d, want 1 (credential parts must be scrubbed before custom GenAIPartConverter)", customGenAICalls)
	}
	if captured == nil || len(captured.Parts) != 1 || captured.Parts[0].Text() != "hello" {
		t.Fatalf("captured.Parts = %+v, want single text part \"hello\"", captured)
	}
	if captured.ContextID != "scrubbed-ctx" {
		t.Errorf("captured.ContextID = %q, want \"scrubbed-ctx\"", captured.ContextID)
	}
}

type emptyIDSession struct {
	session.Session
}

func (emptyIDSession) ID() string { return "" }

func TestRemoteAgent_SessionContextIDForwarding_Edges(t *testing.T) {
	const agentName = "ctx_peer"

	t.Run("a_utf8_rune_count_sha256_digest", func(t *testing.T) {
		// Hand-derived SHA-256 of "5:app-α\x1f6:user-β\x1f6:sess-γ" (rune counts 5, 6, 6; byte lengths would be 6, 7, 7).
		const wantDigest = "0a478f7ed1adf2470a595427c0d56394a63f29da87140fbf408c96bdef7fd28a"
		_, sess := buildTestSession(t, "app-α", "user-β", "sess-γ", makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("hi")))

		var captured *a2a.Message
		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:                       agentName,
			AgentCard:                  testStaticCard(agentName),
			SessionContextIDForwarding: remoteagent.SessionContextIDNamespaced,
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return &recordingA2AClient{
					onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
						captured = req.Message
					},
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     rem,
			Session:   sess,
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		for _, runErr := range rem.Run(ictx) {
			if runErr != nil {
				t.Fatalf("rem.Run() error = %v", runErr)
			}
		}
		if captured == nil || captured.ContextID != wantDigest {
			t.Errorf("captured.ContextID = %q, want %q", captured.ContextID, wantDigest)
		}
	})

	t.Run("b_delimiter_collision_resistance", func(t *testing.T) {
		cases := []struct {
			name, app, user, sid, want string
		}{
			{
				name: "sep_in_app",
				app:  "a\x1f2:b",
				user: "c",
				sid:  "s-1",
				want: "eafdccd1e9c2e565c81acd654d69b4245e2ad821c9840f5285f30d46b0ae141d",
			},
			{
				name: "sep_in_user",
				app:  "a",
				user: "b\x1f1:c",
				sid:  "s-1",
				want: "e8641de2f31f2a0b8fb434a2dc6471cae69c285dc93539127baf878b6bc7b099",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				_, sess := buildTestSession(t, tc.app, tc.user, tc.sid, makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("hi")))
				var captured *a2a.Message
				rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
					Name:                       agentName,
					AgentCard:                  testStaticCard(agentName),
					SessionContextIDForwarding: remoteagent.SessionContextIDNamespaced,
					ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
						return &recordingA2AClient{
							onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
								captured = req.Message
							},
						}, nil
					},
				})
				if err != nil {
					t.Fatalf("NewA2A() error = %v", err)
				}
				ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
					Agent:     rem,
					Session:   sess,
					RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
				})
				for _, runErr := range rem.Run(ictx) {
					if runErr != nil {
						t.Fatalf("rem.Run() error = %v", runErr)
					}
				}
				if captured == nil || captured.ContextID != tc.want {
					t.Errorf("captured.ContextID = %q, want %q", captured.ContextID, tc.want)
				}
			})
		}
	})

	t.Run("c_empty_session_id_and_nil_session_yield_empty_context_id", func(t *testing.T) {
		_, baseSess := buildTestSession(t, "app", "u1", "s1", makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("hi")))
		for _, mode := range []remoteagent.SessionContextIDForwarding{
			remoteagent.SessionContextIDRaw,
			remoteagent.SessionContextIDNamespaced,
		} {
			var captured []*a2a.Message
			rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
				Name:                       agentName,
				AgentCard:                  testStaticCard(agentName),
				SessionContextIDForwarding: mode,
				ContextBuilder: func(agent.InvocationContext, string, adka2a.GenAIPartConverter) ([]*a2a.Part, string, error) {
					return []*a2a.Part{a2a.NewTextPart("hi")}, "", nil
				},
				ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
					return &recordingA2AClient{
						onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
							captured = append(captured, req.Message)
						},
					}, nil
				},
			})
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}

			// Empty session.ID()
			ictxEmptyID := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
				Agent:     rem,
				Session:   emptyIDSession{Session: baseSess},
				RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
			})
			for _, runErr := range rem.Run(ictxEmptyID) {
				if runErr != nil {
					t.Fatalf("rem.Run(emptyID) error = %v", runErr)
				}
			}

			// Nil session via direct InvocationContextParams{Session: nil}
			ictxNilSess := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
				Agent:     rem,
				Session:   nil,
				RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
			})
			for _, runErr := range rem.Run(ictxNilSess) {
				if runErr != nil {
					t.Fatalf("rem.Run(nilSess) error = %v", runErr)
				}
			}

			if len(captured) != 2 {
				t.Fatalf("mode %q len(captured) = %d, want 2", mode, len(captured))
			}
			if captured[0].ContextID != "" || captured[1].ContextID != "" {
				t.Errorf("mode %q captured ContextIDs = (%q, %q), want (\"\", \"\")", mode, captured[0].ContextID, captured[1].ContextID)
			}
		}
	})

	t.Run("d_pre_fallback_resumable_task_id_isolation_and_existing_context_precedence", func(t *testing.T) {
		stalePause := makeSessionEvent(agentName, "", genai.RoleModel, genai.NewPartFromText("paused"))
		stalePause.TurnComplete = true
		stalePause.CustomMetadata = map[string]any{
			"a2a:task_id":    "t-stale",
			"a2a:context_id": "s-1",
			"a2a:response":   map[string]any{"id": "t-stale", "contextId": "s-1", "status": map[string]any{"state": "TASK_STATE_INPUT_REQUIRED"}},
		}
		_, sess := buildTestSession(t, "app", "u1", "s-1", stalePause)

		cbContextID := ""
		var captured []*a2a.Message
		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:                       agentName,
			AgentCard:                  testStaticCard(agentName),
			SessionContextIDForwarding: remoteagent.SessionContextIDRaw,
			ContextBuilder: func(agent.InvocationContext, string, adka2a.GenAIPartConverter) ([]*a2a.Part, string, error) {
				return []*a2a.Part{a2a.NewTextPart("turn")}, cbContextID, nil
			},
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return &recordingA2AClient{
					onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
						captured = append(captured, req.Message)
					},
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		// Case 1: ContextBuilder returns empty contextID -> msg.ContextID falls back to "s-1",
		// while resumableTaskID received "" so msg.TaskID remains "".
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     rem,
			Session:   sess,
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		for _, runErr := range rem.Run(ictx) {
			if runErr != nil {
				t.Fatalf("rem.Run(empty cb ctx) error = %v", runErr)
			}
		}

		// Case 2: ContextBuilder returns "cb-ctx" -> preserved over SessionContextIDRaw.
		cbContextID = "cb-ctx"
		for _, runErr := range rem.Run(ictx) {
			if runErr != nil {
				t.Fatalf("rem.Run(non-empty cb ctx) error = %v", runErr)
			}
		}

		if len(captured) != 2 {
			t.Fatalf("len(captured) = %d, want 2", len(captured))
		}
		if captured[0].ContextID != "s-1" || captured[0].TaskID != "" {
			t.Errorf("captured[0] = (ctx:%q, task:%q), want (\"s-1\", \"\")", captured[0].ContextID, captured[0].TaskID)
		}
		if captured[1].ContextID != "cb-ctx" || captured[1].TaskID != "" {
			t.Errorf("captured[1] = (ctx:%q, task:%q), want (\"cb-ctx\", \"\")", captured[1].ContextID, captured[1].TaskID)
		}
	})

	t.Run("e_direct_user_function_response_resume_preserves_pause_context_id_without_forwarding", func(t *testing.T) {
		for _, pauseCtx := range []string{"", "pause-ctx"} {
			pauseEv := makeSessionEvent(agentName, "", genai.RoleModel, &genai.Part{
				FunctionCall: &genai.FunctionCall{ID: "fc-1", Name: "ask_user", Args: map[string]any{}},
			})
			pauseEv.TurnComplete = true
			pauseEv.CustomMetadata = map[string]any{
				"a2a:task_id":    "t-pause",
				"a2a:context_id": pauseCtx,
				"a2a:response":   map[string]any{"id": "t-pause", "contextId": pauseCtx, "status": map[string]any{"state": "TASK_STATE_INPUT_REQUIRED"}},
			}
			ans := makeSessionEvent("user", "", genai.RoleUser, &genai.Part{
				FunctionResponse: &genai.FunctionResponse{ID: "fc-1", Name: "ask_user", Response: map[string]any{"ans": "ok"}},
			})
			_, sess := buildTestSession(t, "app", "u1", "session-should-not-forward", pauseEv, ans)

			var captured *a2a.Message
			rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
				Name:                       agentName,
				AgentCard:                  testStaticCard(agentName),
				SessionContextIDForwarding: remoteagent.SessionContextIDRaw,
				ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
					return &recordingA2AClient{
						onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
							captured = req.Message
						},
					}, nil
				},
			})
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}
			ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
				Agent:     rem,
				Session:   sess,
				RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
			})
			for _, runErr := range rem.Run(ictx) {
				if runErr != nil {
					t.Fatalf("rem.Run() error = %v", runErr)
				}
			}
			if captured == nil || captured.ContextID != pauseCtx || captured.TaskID != "t-pause" {
				t.Errorf("pauseCtx=%q: captured = (ctx:%q, task:%q), want (%q, \"t-pause\")", pauseCtx, captured.ContextID, captured.TaskID, pauseCtx)
			}
		}
	})
}
