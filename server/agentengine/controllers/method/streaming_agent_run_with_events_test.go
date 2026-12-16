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

package method

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/server/agentengine/internal/models"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

type agentSpaceStreamResponse struct {
	Events    []simpleEvent `json:"events"`
	SessionID string        `json:"session_id"`
}

type streamAwareLLM struct{}

func (streamAwareLLM) Name() string {
	return "stream-aware-llm"
}

func (streamAwareLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (streamAwareLLM) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if stream {
			if !yield(&model.LLMResponse{
				Content: genai.NewContentFromText("partial response", genai.RoleModel),
				Partial: true,
			}, nil) {
				return
			}
		}
		yield(&model.LLMResponse{
			Content: genai.NewContentFromText("final response", genai.RoleModel),
		}, nil)
	}
}

func TestDecodeStreamingAgentRunWithEventsRequest(t *testing.T) {
	payload := []byte(`{
		"class_method": "streaming_agent_run_with_events",
		"input": {
			"request_json": "{\"message\":{\"role\":\"user\",\"parts\":[{\"text\":\"Hi\"}]},\"session_id\":\"projects/111111111111/locations/global/collections/default_collection/engines/test-engine/sessions/12345678901234567890\",\"user_id\":\"test-user@example.com\"}"
		}
	}`)
	var req models.StreamingAgentRunWithEventsRequest
	if err := json.Unmarshal(payload, &req); err != nil {
		t.Fatalf("json.Unmarshal() failed: %v", err)
	}

	got, requestedSessionID, err := decodeStreamingAgentRunWithEventsRequest(&req)
	if err != nil {
		t.Fatalf("decodeStreamingAgentRunWithEventsRequest() failed: %v", err)
	}

	want := &models.StreamingAgentRunWithEventsRunRequest{
		UserID:    "test-user@example.com",
		SessionID: "projects/111111111111/locations/global/collections/default_collection/engines/test-engine/sessions/12345678901234567890",
		Message: genai.Content{
			Role:  "user",
			Parts: []*genai.Part{{Text: "Hi"}},
		},
	}

	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("decodeStreamingAgentRunWithEventsRequest() mismatch (-want +got):\n%s", diff)
	}
	if requestedSessionID != want.SessionID {
		t.Errorf("requestedSessionID = %q, want %q", requestedSessionID, want.SessionID)
	}
}

func TestEnsureBackendSession_CreateBackendSession(t *testing.T) {
	sessionService := session.InMemoryService()
	handler := NewStreamingAgentRunWithEventsHandler(&launcher.Config{SessionService: sessionService}, "app", "streaming_agent_run_with_events", "async_stream")
	req := &models.StreamingAgentRunWithEventsRunRequest{
		UserID:    "test-user@example.com",
		SessionID: "projects/111111111111/locations/global/collections/default_collection/engines/test-engine/sessions/12345678901234567890",
	}
	requestedSessionID := req.SessionID

	if err := handler.ensureBackendSession(t.Context(), req, requestedSessionID); err != nil {
		t.Fatalf("ensureBackendSession() failed: %v", err)
	}
	if req.SessionID == "" || req.SessionID == requestedSessionID {
		t.Fatalf("SessionID = %q, want generated backend session ID", req.SessionID)
	}

	got, err := sessionService.Get(t.Context(), &session.GetRequest{
		AppName:   "app",
		UserID:    "test-user@example.com",
		SessionID: req.SessionID,
	})
	if err != nil {
		t.Fatalf("Get() failed: %v", err)
	}
	if got.Session.ID() != req.SessionID {
		t.Errorf("stored SessionID = %q, want %q", got.Session.ID(), req.SessionID)
	}
}

func TestEnsureBackendSession_ReuseReturnedBackendSession(t *testing.T) {
	sessionService := session.InMemoryService()
	created, err := sessionService.Create(t.Context(), &session.CreateRequest{
		AppName: "app",
		UserID:  "jan@example.com",
	})
	if err != nil {
		t.Fatalf("Create() failed: %v", err)
	}

	recorder := &testutil.RecordingSessionService{Service: sessionService}
	handler := NewStreamingAgentRunWithEventsHandler(&launcher.Config{SessionService: recorder}, "app", "streaming_agent_run_with_events", "async_stream")
	req := &models.StreamingAgentRunWithEventsRunRequest{
		UserID:    "jan@example.com",
		SessionID: created.Session.ID(),
	}

	if err := handler.ensureBackendSession(t.Context(), req, req.SessionID); err != nil {
		t.Fatalf("ensureBackendSession() failed: %v", err)
	}
	if req.SessionID != created.Session.ID() {
		t.Errorf("SessionID = %q, want existing backend session %q", req.SessionID, created.Session.ID())
	}
	// The runner reads the events when the run starts, so this check must not.
	gets := recorder.Gets()
	if len(gets) != 1 || !gets[0].ExcludeEvents {
		t.Errorf("session reads = %+v, want one read with ExcludeEvents", gets)
	}
}

// getErrorService fails every Get with err, or finds no session if err is nil.
type getErrorService struct {
	session.Service
	err error
}

func (s getErrorService) Get(context.Context, *session.GetRequest) (*session.GetResponse, error) {
	if s.err == nil {
		return &session.GetResponse{}, nil
	}
	return nil, s.err
}

func TestEnsureBackendSession_GetError(t *testing.T) {
	const resourceName = "projects/111111111111/locations/global/collections/default_collection/engines/test-engine/sessions/12345678901234567890"
	errBackend := errors.New("backend unavailable")
	errDenied := status.Error(codes.PermissionDenied, "permission denied")

	tests := []struct {
		name      string
		sessionID string
		getErr    error
		wantErr   error
	}{
		{
			name:      "failed lookup is returned",
			sessionID: "backend-session",
			getErr:    errBackend,
			wantErr:   errBackend,
		},
		{
			name:      "other status code is returned",
			sessionID: "backend-session",
			getErr:    fmt.Errorf("error fetching session: %w", errDenied),
			wantErr:   errDenied,
		},
		{
			name:      "invalid session name starts a new one",
			sessionID: "nonExistent",
			getErr:    fmt.Errorf("error fetching session: %w", status.Error(codes.InvalidArgument, "Invalid Session resource name.")),
		},
		{
			name:      "missing session starts a new one",
			sessionID: "backend-session",
			getErr:    fmt.Errorf("%w: backend-session", session.ErrNotFound),
		},
		{
			name:      "no session and no error starts a new one",
			sessionID: "backend-session",
		},
		{
			// A backend may reject the resource name of a first turn rather
			// than report it missing.
			name:      "rejected resource name starts a new one",
			sessionID: resourceName,
			getErr:    errors.New("invalid session id"),
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			sessions := session.InMemoryService()
			handler := NewStreamingAgentRunWithEventsHandler(&launcher.Config{SessionService: getErrorService{Service: sessions, err: tc.getErr}}, "app", "streaming_agent_run_with_events", "async_stream")
			req := &models.StreamingAgentRunWithEventsRunRequest{UserID: "test-user", SessionID: tc.sessionID}

			err := handler.ensureBackendSession(t.Context(), req, tc.sessionID)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("ensureBackendSession() error = %v, want %v", err, tc.wantErr)
			}

			list, err := sessions.List(t.Context(), &session.ListRequest{AppName: "app", UserID: "test-user"})
			if err != nil {
				t.Fatalf("List() failed: %v", err)
			}
			if tc.wantErr != nil {
				if len(list.Sessions) != 0 || req.SessionID != tc.sessionID {
					t.Errorf("created %d sessions and set SessionID %q, want none and %q", len(list.Sessions), req.SessionID, tc.sessionID)
				}
				return
			}
			if len(list.Sessions) != 1 || req.SessionID != list.Sessions[0].ID() {
				t.Errorf("stored %d sessions and set SessionID %q, want the one new session", len(list.Sessions), req.SessionID)
			}
		})
	}
}

func TestStreamJSONL_AgentSpaceResponseEnvelope(t *testing.T) {
	const (
		appName           = "app"
		userID            = "test-user@example.com"
		externalSessionID = "projects/111111111111/locations/global/collections/default_collection/engines/test-engine/sessions/12345678901234567890"
	)

	a, err := llmagent.New(llmagent.Config{
		Name: "Echo",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(cc agent.Context) (*genai.Content, error) {
				return cc.UserContent(), nil
			},
		},
	})
	if err != nil {
		t.Fatalf("failed to create agent: %v", err)
	}

	config := &launcher.Config{
		AgentLoader:    agent.NewSingleLoader(a),
		SessionService: session.InMemoryService(),
	}
	h := NewStreamingAgentRunWithEventsHandler(config, appName, "streaming_agent_run_with_events", "async_stream")

	requestJSON := `{"message":{"role":"user","parts":[{"text":"Please"}]},"session_id":"` + externalSessionID + `","user_id":"` + userID + `"}`
	payload, err := json.Marshal(models.StreamingAgentRunWithEventsRequest{
		ClassMethod: "streaming_agent_run_with_events",
		Input: models.StreamingAgentRunWithEventsInput{
			RequestJSON: requestJSON,
		},
	})
	if err != nil {
		t.Fatalf("json.Marshal() failed: %v", err)
	}

	w := newStringWriter()
	if err := h.streamJSONL(t.Context(), w, payload); err != nil {
		t.Fatalf("streamJSONL() failed: %v", err)
	}

	var got agentSpaceStreamResponse
	if err := json.Unmarshal([]byte(w.sb.String()), &got); err != nil {
		t.Fatalf("json.Unmarshal() failed: %v", err)
	}
	if got.SessionID == "" || got.SessionID == externalSessionID {
		t.Fatalf("SessionID = %q, want generated backend session ID", got.SessionID)
	}
	if len(got.Events) != 1 {
		t.Fatalf("len(Events) = %d, want 1", len(got.Events))
	}

	wantContent := genai.NewContentFromText("Please", genai.RoleUser)
	if diff := cmp.Diff(wantContent, got.Events[0].Content); diff != "" {
		t.Errorf("event content mismatch (-want +got):\n%s", diff)
	}
}

func TestStreamJSONL_AgentSpaceAcceptsReturnedBackendSessionID(t *testing.T) {
	const (
		appName           = "app"
		userID            = "test-user@example.com"
		externalSessionID = "projects/111111111111/locations/global/collections/default_collection/engines/test-engine/sessions/12345678901234567890"
	)

	a, err := llmagent.New(llmagent.Config{
		Name: "Echo",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(cc agent.Context) (*genai.Content, error) {
				return cc.UserContent(), nil
			},
		},
	})
	if err != nil {
		t.Fatalf("failed to create agent: %v", err)
	}

	config := &launcher.Config{
		AgentLoader:    agent.NewSingleLoader(a),
		SessionService: session.InMemoryService(),
	}
	h := NewStreamingAgentRunWithEventsHandler(config, appName, "streaming_agent_run_with_events", "async_stream")

	run := func(message, sessionID string) agentSpaceStreamResponse {
		t.Helper()
		requestJSON := `{"message":{"role":"user","parts":[{"text":"` + message + `"}]},"session_id":"` + sessionID + `","user_id":"` + userID + `"}`
		payload, err := json.Marshal(models.StreamingAgentRunWithEventsRequest{
			ClassMethod: "streaming_agent_run_with_events",
			Input: models.StreamingAgentRunWithEventsInput{
				RequestJSON: requestJSON,
			},
		})
		if err != nil {
			t.Fatalf("json.Marshal() failed: %v", err)
		}

		w := newStringWriter()
		if err := h.streamJSONL(t.Context(), w, payload); err != nil {
			t.Fatalf("streamJSONL() failed: %v", err)
		}

		var got agentSpaceStreamResponse
		if err := json.Unmarshal([]byte(w.sb.String()), &got); err != nil {
			t.Fatalf("json.Unmarshal() failed: %v", err)
		}
		return got
	}

	first := run("Hi", externalSessionID)
	second := run("Again", first.SessionID)

	if first.SessionID == "" || first.SessionID == externalSessionID {
		t.Fatalf("first SessionID = %q, want generated backend session ID", first.SessionID)
	}
	if second.SessionID != first.SessionID {
		t.Fatalf("second SessionID = %q, want returned backend session ID %q", second.SessionID, first.SessionID)
	}

	list, err := config.SessionService.List(t.Context(), &session.ListRequest{
		AppName: appName,
		UserID:  userID,
	})
	if err != nil {
		t.Fatalf("List() failed: %v", err)
	}
	if len(list.Sessions) != 1 {
		t.Fatalf("len(Sessions) = %d, want 1", len(list.Sessions))
	}
}

func TestStreamJSONL_AgentSpaceUsesNonStreamingMode(t *testing.T) {
	const (
		appName           = "app"
		userID            = "test-user@example.com"
		externalSessionID = "projects/111111111111/locations/global/collections/default_collection/engines/test-engine/sessions/12345678901234567890"
	)

	a, err := llmagent.New(llmagent.Config{
		Name:  "StreamAware",
		Model: streamAwareLLM{},
	})
	if err != nil {
		t.Fatalf("failed to create agent: %v", err)
	}

	config := &launcher.Config{
		AgentLoader:    agent.NewSingleLoader(a),
		SessionService: session.InMemoryService(),
	}
	h := NewStreamingAgentRunWithEventsHandler(config, appName, "streaming_agent_run_with_events", "async_stream")

	requestJSON := `{"message":{"role":"user","parts":[{"text":"What is your capabilities"}]},"session_id":"` + externalSessionID + `","user_id":"` + userID + `"}`
	payload, err := json.Marshal(models.StreamingAgentRunWithEventsRequest{
		ClassMethod: "streaming_agent_run_with_events",
		Input: models.StreamingAgentRunWithEventsInput{
			RequestJSON: requestJSON,
		},
	})
	if err != nil {
		t.Fatalf("json.Marshal() failed: %v", err)
	}

	w := newStringWriter()
	if err := h.streamJSONL(t.Context(), w, payload); err != nil {
		t.Fatalf("streamJSONL() failed: %v", err)
	}

	var got agentSpaceStreamResponse
	if err := json.Unmarshal([]byte(w.sb.String()), &got); err != nil {
		t.Fatalf("json.Unmarshal() failed: %v", err)
	}
	if len(got.Events) != 1 {
		t.Fatalf("len(Events) = %d, want 1", len(got.Events))
	}

	wantContent := genai.NewContentFromText("final response", genai.RoleModel)
	if diff := cmp.Diff(wantContent, got.Events[0].Content); diff != "" {
		t.Errorf("event content mismatch (-want +got):\n%s", diff)
	}
}

func TestStreamingAgentRunWithEventsHandlerMetadata(t *testing.T) {
	handler := NewStreamingAgentRunWithEventsHandler(nil, "", "streaming_agent_run_with_events", "async_stream")

	got, err := handler.Metadata()
	if err != nil {
		t.Fatalf("Metadata() failed: %v", err)
	}

	want := map[string]any{
		"api_mode": "async_stream",
		"name":     "streaming_agent_run_with_events",
		"parameters": map[string]any{
			"properties": map[string]any{
				"request_json": map[string]any{
					"type": "string",
				},
			},
			"required": []any{"request_json"},
			"type":     "object",
		},
	}

	if diff := cmp.Diff(want, got.AsMap(), cmpopts.IgnoreMapEntries(func(k string, _ any) bool {
		return k == "description"
	})); diff != "" {
		t.Errorf("Metadata() mismatch (-want +got):\n%s", diff)
	}
}

// failingSummarizer reports a compaction failure the way a summarizer whose
// model call was rejected does.
type failingSummarizer struct{}

func (failingSummarizer) SummarizeEvents(context.Context, []*session.Event) (compaction.SummarizeResult, error) {
	return compaction.SummarizeResult{}, errors.New("the summarizer model refused the request")
}

// TestStreamJSONL_CompactionFailureDoesNotFailTheTurn pins that Agent Engine
// treats a compaction failure the way the other three serving surfaces do.
//
// Compaction runs after the agent has answered and after its events are
// persisted. Emitting the error and closing the stream told a client that its
// request had failed when it had already received the response, and the only
// thing that actually went wrong is that a later prompt will be larger. REST,
// the triggers and A2A all log and carry on; this surface was the outlier.
func TestStreamJSONL_CompactionFailureDoesNotFailTheTurn(t *testing.T) {
	const (
		appName           = "app"
		userID            = "test-user@example.com"
		externalSessionID = "projects/111111111111/locations/global/collections/default_collection/engines/test-engine/sessions/12345678901234567890"
	)

	a, err := llmagent.New(llmagent.Config{
		Name: "Echo",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(cc agent.Context) (*genai.Content, error) {
				return cc.UserContent(), nil
			},
		},
	})
	if err != nil {
		t.Fatalf("failed to create agent: %v", err)
	}

	config := &launcher.Config{
		AgentLoader:    agent.NewSingleLoader(a),
		SessionService: session.InMemoryService(),
		Compaction: &compaction.Config{
			CompactionInterval: 1,
			Summarizer:         failingSummarizer{},
		},
	}
	h := NewStreamingAgentRunWithEventsHandler(config, appName, "streaming_agent_run_with_events", "async_stream")

	requestJSON := `{"message":{"role":"user","parts":[{"text":"Please"}]},"session_id":"` + externalSessionID + `","user_id":"` + userID + `"}`
	payload, err := json.Marshal(models.StreamingAgentRunWithEventsRequest{
		ClassMethod: "streaming_agent_run_with_events",
		Input: models.StreamingAgentRunWithEventsInput{
			RequestJSON: requestJSON,
		},
	})
	if err != nil {
		t.Fatalf("json.Marshal() failed: %v", err)
	}

	w := newStringWriter()
	if err := h.streamJSONL(t.Context(), w, payload); err != nil {
		t.Fatalf("streamJSONL() failed: %v", err)
	}

	out := w.sb.String()
	if strings.Contains(out, "summarizer model refused") {
		t.Errorf("a compaction failure was reported to the client:\n%s", out)
	}
	var got agentSpaceStreamResponse
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("json.Unmarshal() failed: %v\n%s", err, out)
	}
	if len(got.Events) != 1 {
		t.Fatalf("len(Events) = %d, want the agent's answer to survive the compaction failure", len(got.Events))
	}
	wantContent := genai.NewContentFromText("Please", genai.RoleUser)
	if diff := cmp.Diff(wantContent, got.Events[0].Content); diff != "" {
		t.Errorf("event content mismatch (-want +got):\n%s", diff)
	}
}
