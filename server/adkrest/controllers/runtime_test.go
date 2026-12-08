// Copyright 2025 Google LLC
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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/agent"
	"google.golang.org/adk/plugin"
	"google.golang.org/adk/runner"
	"google.golang.org/adk/server/adkrest/internal/fakes"
	"google.golang.org/adk/server/adkrest/internal/models"
	"google.golang.org/adk/session"
)

func TestNewRuntimeAPIController_PluginsAssignment(t *testing.T) {
	p1, err := plugin.New(plugin.Config{Name: "plugin1"})
	if err != nil {
		t.Fatalf("plugin.New() failed for plugin1: %v", err)
	}

	p2, err := plugin.New(plugin.Config{Name: "plugin2"})
	if err != nil {
		t.Fatalf("plugin.New() failed for plugin2: %v", err)
	}

	tc := []struct {
		name        string
		plugins     []*plugin.Plugin
		wantPlugins int
	}{
		{
			name:        "with no plugins",
			plugins:     nil,
			wantPlugins: 0,
		},
		{
			name:        "with empty plugin list",
			plugins:     []*plugin.Plugin{},
			wantPlugins: 0,
		},
		{
			name:        "with single plugin",
			plugins:     []*plugin.Plugin{p1},
			wantPlugins: 1,
		},
		{
			name:        "with multiple plugins",
			plugins:     []*plugin.Plugin{p1, p2},
			wantPlugins: 2,
		},
	}

	for _, tt := range tc {
		t.Run(tt.name, func(t *testing.T) {
			controller := NewRuntimeAPIController(nil, nil, nil, nil, 10*time.Second, runner.PluginConfig{
				Plugins: tt.plugins,
			}, false)

			if controller == nil {
				t.Fatal("NewRuntimeAPIController returned nil")
			}

			if got := len(controller.pluginConfig.Plugins); got != tt.wantPlugins {
				t.Errorf("NewRuntimeAPIController() plugins count = %v, want %v", got, tt.wantPlugins)
			}
		})
	}
}

type recorderWithDeadline struct {
	*httptest.ResponseRecorder
}

func (r *recorderWithDeadline) SetWriteDeadline(t time.Time) error {
	return nil
}

type testAgentResult struct {
	event *session.Event
	err   error
}

func testAgent(results []testAgentResult) func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			for _, res := range results {
				if !yield(res.event, res.err) {
					return
				}
			}
		}
	}
}

func makeEvent(id, author, text string) *session.Event {
	e := session.NewEventWithContext(context.Background(), id)
	e.Author = author
	e.LLMResponse.Content = &genai.Content{
		Parts: []*genai.Part{{Text: text}},
	}
	return e
}

func TestRunSSEHandler(t *testing.T) {
	tc := []struct {
		name       string
		results    []testAgentResult
		wantStatus int
		wantBody   []string
	}{
		{
			name: "success case",
			results: []testAgentResult{
				// Non-ASCII text: the stream must carry it through as UTF-8.
				{event: makeEvent("invocation-1", "testApp", "Hello from agent: 72°F"), err: nil},
			},
			wantStatus: http.StatusOK,
			wantBody:   []string{"data: {", "Hello from agent: 72°F"},
		},
		{
			name: "error case",
			results: []testAgentResult{
				{err: fmt.Errorf("agent failed")},
			},
			wantStatus: http.StatusOK,
			wantBody:   []string{"event: error\ndata: {\"error\":\"agent failed\"}\n\n"},
		},
		{
			name: "interleaved success and error",
			results: []testAgentResult{
				{event: makeEvent("invocation-1", "testApp", "Hello from agent"), err: nil},
				{err: fmt.Errorf("agent failed")},
				{event: makeEvent("invocation-1", "testApp", "More data"), err: nil},
				{err: fmt.Errorf("agent failed again")},
			},
			wantStatus: http.StatusOK,
			wantBody: []string{
				"data: {", "Hello from agent",
				"event: error\ndata: {\"error\":\"agent failed\"}\n\n",
				"data: {", "More data",
				"event: error\ndata: {\"error\":\"agent failed again\"}\n\n",
			},
		},
	}

	for _, tt := range tc {
		t.Run(tt.name, func(t *testing.T) {
			// Setup fake agent with testAgent(tt.results)
			fakeAgent, err := agent.New(agent.Config{
				Name: "testApp",
				Run:  testAgent(tt.results),
			})
			if err != nil {
				t.Fatalf("agent.New failed: %v", err)
			}

			// Setup fake session service
			id := fakes.SessionKey{
				AppName:   "testApp",
				UserID:    "testUser",
				SessionID: "testSession",
			}
			sessionService := fakes.FakeSessionService{
				Sessions: map[fakes.SessionKey]fakes.TestSession{
					id: {
						Id:            id,
						SessionState:  fakes.TestState{},
						SessionEvents: fakes.TestEvents{},
						UpdatedAt:     time.Now(),
					},
				},
			}

			// Setup controller
			controller := NewRuntimeAPIController(
				&sessionService,
				nil,
				agent.NewSingleLoader(fakeAgent),
				nil,
				10*time.Second,
				runner.PluginConfig{},
				false,
			)

			// Create request
			reqObj := models.RunAgentRequest{
				AppName:   "testApp",
				UserId:    "testUser",
				SessionId: "testSession",
				Streaming: true,
				NewMessage: genai.Content{
					Parts: []*genai.Part{{Text: "Hello"}},
				},
			}
			reqBytes, _ := json.Marshal(reqObj)
			req := httptest.NewRequest(http.MethodPost, "/run-sse", bytes.NewBuffer(reqBytes))

			// Record response
			rr := httptest.NewRecorder()
			w := &recorderWithDeadline{rr}

			// Call handler
			controller.RunSSEHandler(w, req)

			// Verify response
			if rr.Code != tt.wantStatus {
				t.Errorf("expected status %d, got %d", tt.wantStatus, rr.Code)
			}

			// Without the charset, clients that apply the legacy ISO-8859-1
			// default for text/* mojibake every non-ASCII rune in the stream.
			if got, want := rr.Header().Get("Content-Type"), "text/event-stream; charset=UTF-8"; got != want {
				t.Errorf("Content-Type = %q, want %q", got, want)
			}

			body := rr.Body.String()
			for _, s := range tt.wantBody {
				if !strings.Contains(body, s) {
					t.Errorf("expected body to contain %q, got %s", s, body)
				}
			}
		})
	}
}

func TestRunHandlersAutoCreateSession(t *testing.T) {
	tests := []struct {
		name              string
		streaming         bool
		autoCreateSession bool
		wantStatus        int
		wantSession       bool
	}{
		{name: "run creates the session", autoCreateSession: true, wantStatus: http.StatusOK, wantSession: true},
		{name: "run_sse creates the session", streaming: true, autoCreateSession: true, wantStatus: http.StatusOK, wantSession: true},
		{name: "run without auto-create", wantStatus: http.StatusNotFound},
		{name: "run_sse without auto-create", streaming: true, wantStatus: http.StatusNotFound},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fakeAgent, err := agent.New(agent.Config{
				Name: "testApp",
				Run:  testAgent([]testAgentResult{{event: makeEvent("invocation-1", "testApp", "Hello")}}),
			})
			if err != nil {
				t.Fatalf("agent.New failed: %v", err)
			}
			sessionService := session.InMemoryService()
			controller := NewRuntimeAPIController(
				sessionService,
				nil,
				agent.NewSingleLoader(fakeAgent),
				nil,
				10*time.Second,
				runner.PluginConfig{},
				tt.autoCreateSession,
			)

			reqBytes, err := json.Marshal(models.RunAgentRequest{
				AppName:    "testApp",
				UserId:     "testUser",
				SessionId:  "newSession",
				Streaming:  tt.streaming,
				NewMessage: genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "Hello"}}},
			})
			if err != nil {
				t.Fatalf("json.Marshal failed: %v", err)
			}
			req := httptest.NewRequest(http.MethodPost, "/run", bytes.NewBuffer(reqBytes))
			rr := httptest.NewRecorder()
			if tt.streaming {
				controller.RunSSEHandler(&recorderWithDeadline{rr}, req)
			} else {
				NewErrorHandler(controller.RunHandler)(rr, req)
			}

			if rr.Code != tt.wantStatus {
				t.Errorf("status = %d, want %d; body: %s", rr.Code, tt.wantStatus, rr.Body.String())
			}
			_, err = sessionService.Get(t.Context(), &session.GetRequest{AppName: "testApp", UserID: "testUser", SessionID: "newSession"})
			if gotSession := err == nil; gotSession != tt.wantSession {
				t.Errorf("session exists after the run = %v, want %v (Get error: %v)", gotSession, tt.wantSession, err)
			}
		})
	}
}

func TestDecodeRequestBody_DropsNilParts(t *testing.T) {
	body := `{
		"appName": "a",
		"userId": "u",
		"sessionId": "s",
		"newMessage": {"role": "user", "parts": [null, {"text": "hi"}, null, {"text": "there"}]}
	}`
	req := httptest.NewRequest(http.MethodPost, "/run", bytes.NewBufferString(body))

	got, err := decodeRequestBody(req)
	if err != nil {
		t.Fatalf("decodeRequestBody: unexpected error: %v", err)
	}
	parts, err := json.Marshal(got.NewMessage.Parts)
	if err != nil {
		t.Fatalf("json.Marshal: unexpected error: %v", err)
	}
	if want := `[{"text":"hi"},{"text":"there"}]`; string(parts) != want {
		t.Errorf("NewMessage.Parts = %s, want %s", parts, want)
	}
}

func TestRunHandlerNoEventsReturnsEmptyList(t *testing.T) {
	quietAgent, err := agent.New(agent.Config{Name: "testApp", Run: testAgent(nil)})
	if err != nil {
		t.Fatalf("agent.New failed: %v", err)
	}
	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(t.Context(), &session.CreateRequest{AppName: "testApp", UserID: "testUser", SessionID: "testSession"}); err != nil {
		t.Fatalf("Create failed: %v", err)
	}
	controller := NewRuntimeAPIController(
		sessionService,
		nil,
		agent.NewSingleLoader(quietAgent),
		nil,
		10*time.Second,
		runner.PluginConfig{},
		false,
	)

	reqBytes, err := json.Marshal(models.RunAgentRequest{
		AppName:    "testApp",
		UserId:     "testUser",
		SessionId:  "testSession",
		NewMessage: genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "Hello"}}},
	})
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	rr := httptest.NewRecorder()
	NewErrorHandler(controller.RunHandler)(rr, httptest.NewRequest(http.MethodPost, "/run", bytes.NewBuffer(reqBytes)))

	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body: %s", rr.Code, http.StatusOK, rr.Body.String())
	}
	if got, want := strings.TrimSpace(rr.Body.String()), "[]"; got != want {
		t.Errorf("body = %s, want %s", got, want)
	}
}

// failingGetSessionService is a session service whose Get fails for a reason
// other than a missing session.
type failingGetSessionService struct {
	session.Service
}

func (failingGetSessionService) Get(context.Context, *session.GetRequest) (*session.GetResponse, error) {
	return nil, errors.New("session store unavailable")
}

func TestRunHandlersSessionLookupStatus(t *testing.T) {
	tests := []struct {
		name           string
		streaming      bool
		sessionService session.Service
		sessionID      string
		wantStatus     int
	}{
		{name: "run, missing session", sessionService: session.InMemoryService(), sessionID: "testSession", wantStatus: http.StatusNotFound},
		{name: "run_sse, missing session", streaming: true, sessionService: session.InMemoryService(), sessionID: "testSession", wantStatus: http.StatusNotFound},
		// The services reject an empty ID with a validation error rather than
		// session.ErrNotFound; a request that names no session is still a 404.
		{name: "run, no session ID", sessionService: session.InMemoryService(), wantStatus: http.StatusNotFound},
		{name: "run_sse, no session ID", streaming: true, sessionService: session.InMemoryService(), wantStatus: http.StatusNotFound},
		{name: "run, failing session service", sessionService: failingGetSessionService{session.InMemoryService()}, sessionID: "testSession", wantStatus: http.StatusInternalServerError},
		{name: "run_sse, failing session service", streaming: true, sessionService: failingGetSessionService{session.InMemoryService()}, sessionID: "testSession", wantStatus: http.StatusInternalServerError},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fakeAgent, err := agent.New(agent.Config{Name: "testApp", Run: testAgent(nil)})
			if err != nil {
				t.Fatalf("agent.New failed: %v", err)
			}
			controller := NewRuntimeAPIController(
				tt.sessionService,
				nil,
				agent.NewSingleLoader(fakeAgent),
				nil,
				10*time.Second,
				runner.PluginConfig{},
				false,
			)

			reqBytes, err := json.Marshal(models.RunAgentRequest{
				AppName:    "testApp",
				UserId:     "testUser",
				SessionId:  tt.sessionID,
				Streaming:  tt.streaming,
				NewMessage: genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "Hello"}}},
			})
			if err != nil {
				t.Fatalf("json.Marshal failed: %v", err)
			}
			req := httptest.NewRequest(http.MethodPost, "/run", bytes.NewBuffer(reqBytes))
			rr := httptest.NewRecorder()
			if tt.streaming {
				controller.RunSSEHandler(&recorderWithDeadline{rr}, req)
			} else {
				NewErrorHandler(controller.RunHandler)(rr, req)
			}

			if rr.Code != tt.wantStatus {
				t.Errorf("status = %d, want %d; body: %s", rr.Code, tt.wantStatus, rr.Body.String())
			}
		})
	}
}
