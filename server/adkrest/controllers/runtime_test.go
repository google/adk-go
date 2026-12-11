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

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adkrest/internal/fakes"
	"google.golang.org/adk/v2/server/adkrest/internal/models"
	"google.golang.org/adk/v2/server/authn"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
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
			controller := NewRuntimeAPIControllerWithConfig(RuntimeAPIControllerConfig{
				SSETimeout:   10 * time.Second,
				PluginConfig: runner.PluginConfig{Plugins: tt.plugins},
			})

			if controller == nil {
				t.Fatal("NewRuntimeAPIController returned nil")
			}

			if got := len(controller.pluginConfig.Plugins); got != tt.wantPlugins {
				t.Errorf("NewRuntimeAPIControllerWithConfig() plugins count = %v, want %v", got, tt.wantPlugins)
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
	e := session.NewEvent(context.Background(), id)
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
			controller := NewRuntimeAPIControllerWithConfig(RuntimeAPIControllerConfig{
				SessionService: &sessionService,
				AgentLoader:    agent.NewSingleLoader(fakeAgent),
				SSETimeout:     10 * time.Second,
			})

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
			req = req.WithContext(authn.WithCaller(t.Context(), &authn.Caller{UserID: reqObj.UserId}))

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
			controller := NewRuntimeAPIControllerWithConfig(RuntimeAPIControllerConfig{
				SessionService:    sessionService,
				AgentLoader:       agent.NewSingleLoader(fakeAgent),
				SSETimeout:        10 * time.Second,
				AutoCreateSession: tt.autoCreateSession,
			})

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

// The existence check before a run must not read the events, since the runner
// reads them again. One turn therefore costs one events read.
func TestRunHandlersReadEventsOncePerTurn(t *testing.T) {
	for _, streaming := range []bool{false, true} {
		t.Run(fmt.Sprintf("streaming=%v", streaming), func(t *testing.T) {
			fakeAgent, err := agent.New(agent.Config{
				Name: "testApp",
				Run:  testAgent([]testAgentResult{{event: makeEvent("invocation-1", "testApp", "Hello")}}),
			})
			if err != nil {
				t.Fatalf("agent.New failed: %v", err)
			}
			svc := &testutil.RecordingSessionService{Service: session.InMemoryService()}
			if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "testApp", UserID: "testUser", SessionID: "s1"}); err != nil {
				t.Fatalf("Create failed: %v", err)
			}
			controller := NewRuntimeAPIControllerWithConfig(RuntimeAPIControllerConfig{
				SessionService: svc,
				AgentLoader:    agent.NewSingleLoader(fakeAgent),
				SSETimeout:     10 * time.Second,
			})
			reqBytes, err := json.Marshal(models.RunAgentRequest{
				AppName:    "testApp",
				UserId:     "testUser",
				SessionId:  "s1",
				Streaming:  streaming,
				NewMessage: genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "Hello"}}},
			})
			if err != nil {
				t.Fatalf("json.Marshal failed: %v", err)
			}
			req := httptest.NewRequest(http.MethodPost, "/run", bytes.NewBuffer(reqBytes))
			rr := httptest.NewRecorder()
			if streaming {
				controller.RunSSEHandler(&recorderWithDeadline{rr}, req)
			} else {
				NewErrorHandler(controller.RunHandler)(rr, req)
			}
			if rr.Code != http.StatusOK {
				t.Fatalf("status = %d, want %d; body: %s", rr.Code, http.StatusOK, rr.Body.String())
			}

			gets := svc.Gets()
			var full, light int
			for _, g := range gets {
				if g.ExcludeEvents {
					light++
				} else {
					full++
				}
			}
			if full != 1 || light != 1 {
				t.Errorf("session reads = %d with events and %d without, want 1 and 1 (requests: %+v)", full, light, gets)
			}
		})
	}
}

// eventsFailingSessionService answers a Get that skips the events and fails
// one that reads them, as a store whose session row reads but whose events
// query fails does.
type eventsFailingSessionService struct {
	session.Service
}

func (s *eventsFailingSessionService) Get(ctx context.Context, req *session.GetRequest) (*session.GetResponse, error) {
	if !req.ExcludeEvents {
		return nil, errors.New("events query failed")
	}
	return s.Service.Get(ctx, req)
}

// The existence check no longer reads the events, so a failure that only the
// events read hits is reported by the run itself: /run still answers 500, and
// /run_sse, which has already sent its 200 headers by then, streams it as an
// error event. adk-python's /run_sse also reports a failure after its
// existence check inside the stream, as a data line with an error field.
func TestRunHandlersEventsReadFailure(t *testing.T) {
	for _, streaming := range []bool{false, true} {
		t.Run(fmt.Sprintf("streaming=%v", streaming), func(t *testing.T) {
			fakeAgent, err := agent.New(agent.Config{
				Name: "testApp",
				Run:  testAgent([]testAgentResult{{event: makeEvent("invocation-1", "testApp", "Hello")}}),
			})
			if err != nil {
				t.Fatalf("agent.New failed: %v", err)
			}
			svc := &eventsFailingSessionService{Service: session.InMemoryService()}
			if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "testApp", UserID: "testUser", SessionID: "s1"}); err != nil {
				t.Fatalf("Create failed: %v", err)
			}
			controller := NewRuntimeAPIControllerWithConfig(RuntimeAPIControllerConfig{
				SessionService: svc,
				AgentLoader:    agent.NewSingleLoader(fakeAgent),
				SSETimeout:     10 * time.Second,
			})
			reqBytes, err := json.Marshal(models.RunAgentRequest{
				AppName:    "testApp",
				UserId:     "testUser",
				SessionId:  "s1",
				Streaming:  streaming,
				NewMessage: genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "Hello"}}},
			})
			if err != nil {
				t.Fatalf("json.Marshal failed: %v", err)
			}
			req := httptest.NewRequest(http.MethodPost, "/run", bytes.NewBuffer(reqBytes))
			rr := httptest.NewRecorder()
			if streaming {
				controller.RunSSEHandler(&recorderWithDeadline{rr}, req)
			} else {
				NewErrorHandler(controller.RunHandler)(rr, req)
			}

			wantStatus := http.StatusInternalServerError
			if streaming {
				wantStatus = http.StatusOK
			}
			if rr.Code != wantStatus {
				t.Errorf("status = %d, want %d; body: %s", rr.Code, wantStatus, rr.Body.String())
			}
			if body := rr.Body.String(); !strings.Contains(body, "events query failed") {
				t.Errorf("body = %q, want it to report the events read failure", body)
			}
			if streaming && !strings.Contains(rr.Body.String(), "event: error") {
				t.Errorf("body = %q, want an SSE error event", rr.Body.String())
			}
		})
	}
}

func TestDecodeRequestBody_AcceptsFunctionCallEventID(t *testing.T) {
	body := `{
		"appName": "a",
		"userId": "u",
		"sessionId": "s",
		"newMessage": {"role": "user", "parts": [{"text": "hi"}]},
		"functionCallEventId": "fce-1"
	}`
	req := httptest.NewRequest(http.MethodPost, "/run", bytes.NewBufferString(body))

	got, err := decodeRequestBody(req)
	if err != nil {
		t.Fatalf("decodeRequestBody: unexpected error: %v", err)
	}
	if got.FunctionCallEventID == nil || *got.FunctionCallEventID != "fce-1" {
		t.Errorf("FunctionCallEventID = %v, want %q", got.FunctionCallEventID, "fce-1")
	}
}

func TestDecodeRequestBody_RejectsUnknownFields(t *testing.T) {
	body := `{
		"appName": "a",
		"userId": "u",
		"sessionId": "s",
		"newMessage": {},
		"totallyMadeUpField": 123
	}`
	req := httptest.NewRequest(http.MethodPost, "/run", bytes.NewBufferString(body))

	if _, err := decodeRequestBody(req); err == nil {
		t.Errorf("decodeRequestBody: expected error for unknown field, got nil")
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

// TestNewRuntimeAPIController_BackwardCompatible pins that the constructor
// keeps the signature it was released with, and that the options live on a
// sibling rather than on a trailing variadic parameter grown onto it.
//
// The assertion is the declared type of runtimeCtor below, not anything in the
// body. A call expression cannot do this job: it keeps compiling when the
// function it calls gains a trailing variadic, which is exactly the change that
// breaks a caller using the identifier as a value.
func TestNewRuntimeAPIController_BackwardCompatible(t *testing.T) {
	c := runtimeCtor(nil, nil, nil, nil, 10*time.Second, runner.PluginConfig{}, false)
	if c == nil {
		t.Fatal("NewRuntimeAPIController() returned nil")
	}
	if c.eventsCompactionConfig != nil {
		t.Errorf("eventsCompactionConfig = %v, want nil when no option is supplied", c.eventsCompactionConfig)
	}
}

// runtimeCtor fails to compile if [NewRuntimeAPIController] changes shape.
var runtimeCtor NewRuntimeAPIControllerFunc = NewRuntimeAPIController

// NewRuntimeAPIControllerFunc is the released signature of
// [NewRuntimeAPIController].
type NewRuntimeAPIControllerFunc = func(session.Service, memory.Service, agent.Loader, artifact.Service, time.Duration, runner.PluginConfig, bool) *RuntimeAPIController

func TestNewRuntimeAPIControllerCarriesCompaction(t *testing.T) {
	cfg := &compaction.Config{CompactionInterval: 2}
	c := NewRuntimeAPIControllerWithConfig(RuntimeAPIControllerConfig{
		SSETimeout: 10 * time.Second,
		Compaction: cfg,
	})
	if c.eventsCompactionConfig != cfg {
		t.Errorf("eventsCompactionConfig = %v, want the config passed in", c.eventsCompactionConfig)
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
	controller := NewRuntimeAPIControllerWithConfig(RuntimeAPIControllerConfig{
		SessionService: sessionService,
		AgentLoader:    agent.NewSingleLoader(quietAgent),
	})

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

// TestRunLiveHandlerUsesConfiguredCheckOrigin pins that the configured hook
// replaces gorilla/websocket's default same-origin check, which would reject an
// Origin the operator allowed.
func TestRunLiveHandlerUsesConfiguredCheckOrigin(t *testing.T) {
	var got *http.Request
	controller := NewRuntimeAPIControllerWithConfig(RuntimeAPIControllerConfig{
		SessionService: session.InMemoryService(),
		AgentLoader:    agent.NewSingleLoader(nil),
		CheckOrigin: func(r *http.Request) bool {
			got = r
			return false
		},
	})

	req := httptest.NewRequest(http.MethodGet, "/run_live?appName=a&userId=u&sessionId=s", nil)
	req.Header.Set("Connection", "Upgrade")
	req.Header.Set("Upgrade", "websocket")
	req.Header.Set("Sec-Websocket-Version", "13")
	req.Header.Set("Sec-Websocket-Key", "dGhlIHNhbXBsZSBub25jZQ==")
	req.Header.Set("Origin", "http://localhost:4200")
	rr := httptest.NewRecorder()
	NewErrorHandler(controller.RunLiveHandler)(rr, req)

	if got == nil {
		t.Fatal("CheckOrigin was not called, want the upgrader to use it")
	}
	if want := http.StatusForbidden; rr.Code != want {
		t.Errorf("status = %d, want %d (body %q)", rr.Code, want, rr.Body.String())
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
			controller := NewRuntimeAPIControllerWithConfig(RuntimeAPIControllerConfig{
				SessionService: tt.sessionService,
				AgentLoader:    agent.NewSingleLoader(fakeAgent),
				SSETimeout:     10 * time.Second,
			})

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

func TestRunHandlersRejectScopedStateDelta(t *testing.T) {
	tests := []struct {
		name              string
		streaming         bool
		autoCreateSession bool
		delta             map[string]any
		wantStatus        int
	}{
		{name: "run rejects app-scoped key", delta: map[string]any{"app:shared": "x"}, wantStatus: http.StatusBadRequest},
		{name: "run rejects user-scoped key", delta: map[string]any{"user:shared": "x"}, wantStatus: http.StatusBadRequest},
		{name: "run rejects temp-scoped key", delta: map[string]any{"temp:scratch": "x"}, wantStatus: http.StatusBadRequest},
		{name: "run rejects mixed scoped and session key", autoCreateSession: true, delta: map[string]any{"mine": "ok", "app:shared": "x"}, wantStatus: http.StatusBadRequest},
		{name: "run_sse rejects app-scoped key", streaming: true, delta: map[string]any{"app:shared": "x"}, wantStatus: http.StatusBadRequest},
		{name: "run_sse rejects user-scoped key", streaming: true, delta: map[string]any{"user:shared": "x"}, wantStatus: http.StatusBadRequest},
		{name: "run_sse rejects temp-scoped key", streaming: true, autoCreateSession: true, delta: map[string]any{"temp:scratch": "x"}, wantStatus: http.StatusBadRequest},
		{name: "run allows session-scoped key", delta: map[string]any{"mine": "ok"}, wantStatus: http.StatusOK},
		{name: "run_sse allows session-scoped key", streaming: true, delta: map[string]any{"mine": "ok"}, wantStatus: http.StatusOK},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			called := false
			fakeAgent, err := agent.New(agent.Config{
				Name: "testApp",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					called = true
					return testAgent([]testAgentResult{{event: makeEvent("invocation-1", "testApp", "Hello")}})(ctx)
				},
			})
			if err != nil {
				t.Fatalf("agent.New failed: %v", err)
			}
			sessionService := session.InMemoryService()
			sessionID := "existing"
			if tt.autoCreateSession {
				sessionID = "not-created"
			} else if _, err := sessionService.Create(t.Context(), &session.CreateRequest{
				AppName: "testApp", UserID: "testUser", SessionID: sessionID,
			}); err != nil {
				t.Fatalf("Create failed: %v", err)
			}
			controller := NewRuntimeAPIControllerWithConfig(RuntimeAPIControllerConfig{
				SessionService:    sessionService,
				AgentLoader:       agent.NewSingleLoader(fakeAgent),
				SSETimeout:        10 * time.Second,
				AutoCreateSession: tt.autoCreateSession,
			})

			reqBytes, err := json.Marshal(models.RunAgentRequest{
				AppName:    "testApp",
				UserId:     "testUser",
				SessionId:  sessionID,
				Streaming:  tt.streaming,
				NewMessage: genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "Hello"}}},
				StateDelta: &tt.delta,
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
				t.Fatalf("status = %d, want %d; body: %s", rr.Code, tt.wantStatus, rr.Body.String())
			}
			if tt.wantStatus == http.StatusBadRequest {
				if called {
					t.Error("agent ran despite rejected scoped stateDelta")
				}
				if tt.autoCreateSession {
					if _, err := sessionService.Get(t.Context(), &session.GetRequest{
						AppName: "testApp", UserID: "testUser", SessionID: sessionID,
					}); !errors.Is(err, session.ErrNotFound) {
						t.Errorf("Get() after rejected run = %v, want ErrNotFound", err)
					}
				}
				return
			}
			got, err := sessionService.Get(t.Context(), &session.GetRequest{
				AppName: "testApp", UserID: "testUser", SessionID: sessionID,
			})
			if err != nil {
				t.Fatalf("Get() failed: %v", err)
			}
			if val, err := got.Session.State().Get("mine"); err != nil || val != "ok" {
				t.Errorf("session state[mine] = %v, err=%v; want \"ok\"", val, err)
			}
		})
	}
}
