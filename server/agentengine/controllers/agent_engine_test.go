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

package controllers

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"google.golang.org/genai"
	"google.golang.org/protobuf/types/known/structpb"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/server/agentengine/controllers/method"
	"google.golang.org/adk/v2/session"
)

// failingHandler fails every call with an error that is not a bad request.
type failingHandler struct{}

func (failingHandler) Name() string                        { return "fail" }
func (failingHandler) Metadata() (*structpb.Struct, error) { return nil, nil }
func (failingHandler) Handle(context.Context, http.ResponseWriter, []byte) error {
	return errors.New("backend unavailable")
}

func TestQueryStatus(t *testing.T) {
	svc := session.InMemoryService()
	for _, u := range []string{"alice", "bob"} {
		if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "123", UserID: u, SessionID: "s-" + u}); err != nil {
			t.Fatal(err)
		}
	}
	a, err := llmagent.New(llmagent.Config{
		Name: "Echo",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(cc agent.Context) (*genai.Content, error) { return cc.UserContent(), nil },
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	cfg := &launcher.Config{AgentLoader: agent.NewSingleLoader(a), SessionService: svc}
	c, err := NewAgentEngineAPIController(svc, 0, 1<<20, []method.MethodHandler{
		method.NewCreateSessionHandler(svc, "123", "async_create_session", "async"),
		method.NewGetSessionHandler(svc, "123", "async_get_session", "async"),
		method.NewListSessionHandler(svc, "123", "async_list_sessions", "async"),
		method.NewDeleteSessionHandler(svc, "123", "async_delete_session", "async"),
		method.NewStreamQueryHandler(cfg, "123", "async_stream_query", "stream"),
		method.NewStreamingAgentRunWithEventsHandler(cfg, "123", "streaming_agent_run_with_events", "async_stream"),
		failingHandler{},
	})
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name       string
		body       string
		wantStatus int
		wantBody   string
	}{
		{"list without user_id", `{"class_method":"async_list_sessions","input":{}}`, http.StatusBadRequest, "user_id is required"},
		// The streaming handlers must reject before writing any header, or
		// the 400 would go out as a 200.
		{"stream_query without user_id", `{"class_method":"async_stream_query","input":{"session_id":"s-alice","message":"hi"}}`, http.StatusBadRequest, "user_id is required"},
		{"streaming_agent_run without user_id", `{"class_method":"streaming_agent_run_with_events","input":{"request_json":"{\"session_id\":\"s-alice\",\"message\":{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}}"}}`, http.StatusBadRequest, "user_id is required"},
		{"list with user_id", `{"class_method":"async_list_sessions","input":{"user_id":"alice"}}`, http.StatusOK, `"s-alice"`},
		{"unrecognized class_method", `{"class_method":"does_not_exist"}`, http.StatusBadRequest, "unrecognized class method"},
		{"create_session invalid input JSON", `{"class_method":"async_create_session","input":{"user_id":123}}`, http.StatusBadRequest, "invalid request"},
		{"get_session invalid input JSON", `{"class_method":"async_get_session","input":{"user_id":123}}`, http.StatusBadRequest, "invalid request"},
		{"list_sessions invalid input JSON", `{"class_method":"async_list_sessions","input":{"user_id":123}}`, http.StatusBadRequest, "invalid request"},
		{"delete_session invalid input JSON", `{"class_method":"async_delete_session","input":{"user_id":123}}`, http.StatusBadRequest, "invalid request"},
		{"stream_query invalid input JSON", `{"class_method":"async_stream_query","input":{"user_id":123}}`, http.StatusBadRequest, "invalid request"},
		{"streaming_agent_run invalid input JSON", `{"class_method":"streaming_agent_run_with_events","input":{"request_json":123}}`, http.StatusBadRequest, "invalid request"},
		{"streaming_agent_run invalid request_json", `{"class_method":"streaming_agent_run_with_events","input":{"request_json":"{bad"}}`, http.StatusBadRequest, "invalid request"},
		{"handler failure", `{"class_method":"fail"}`, http.StatusInternalServerError, "backend unavailable"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rw := httptest.NewRecorder()
			c.Query(rw, httptest.NewRequest(http.MethodPost, "/api/reasoning_engine", strings.NewReader(tt.body)))
			if rw.Code != tt.wantStatus {
				t.Errorf("Query() status = %d, want %d", rw.Code, tt.wantStatus)
			}
			body := rw.Body.String()
			if !strings.Contains(body, tt.wantBody) {
				t.Errorf("Query() body lacks %q", tt.wantBody)
			}
			if strings.Contains(body, `"s-bob"`) {
				t.Errorf("Query() body contains s-bob, which belongs to another user")
			}
		})
	}
}
