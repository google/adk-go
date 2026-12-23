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
	"net/http/httptest"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/server/agentengine/internal/helper"
	"google.golang.org/adk/v2/session"
)

// strictService wraps a session.Service and fails the test if a handler
// passes it a blank UserID, so the handler's own check is what gets tested,
// whatever the wrapped service would do.
type strictService struct {
	session.Service
	t *testing.T
}

func (w *strictService) check(op, userID string) {
	if strings.TrimSpace(userID) == "" {
		w.t.Errorf("%s reached the session service with a blank UserID", op)
	}
}

func (w *strictService) Create(ctx context.Context, req *session.CreateRequest) (*session.CreateResponse, error) {
	w.check("Create", req.UserID)
	return w.Service.Create(ctx, req)
}

func (w *strictService) Get(ctx context.Context, req *session.GetRequest) (*session.GetResponse, error) {
	w.check("Get", req.UserID)
	return w.Service.Get(ctx, req)
}

func (w *strictService) List(ctx context.Context, req *session.ListRequest) (*session.ListResponse, error) {
	w.check("List", req.UserID)
	return w.Service.List(ctx, req)
}

func (w *strictService) Delete(ctx context.Context, req *session.DeleteRequest) error {
	w.check("Delete", req.UserID)
	return w.Service.Delete(ctx, req)
}

const testAppName = "123"

// newUserIDFixture returns every handler that takes a user_id, wired to a
// session service holding one session each for alice and bob. Each subtest
// builds its own, because delete and create change the stored sessions.
func newUserIDFixture(t *testing.T) (map[string]MethodHandler, session.Service) {
	t.Helper()
	svc := &strictService{Service: session.InMemoryService(), t: t}
	for _, u := range []string{"alice", "bob"} {
		if _, err := svc.Service.Create(t.Context(), &session.CreateRequest{AppName: testAppName, UserID: u, SessionID: "s-" + u}); err != nil {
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
	return map[string]MethodHandler{
		"list":   NewListSessionHandler(svc, testAppName, "async_list_sessions", "async"),
		"get":    NewGetSessionHandler(svc, testAppName, "async_get_session", "async"),
		"delete": NewDeleteSessionHandler(svc, testAppName, "async_delete_session", "async"),
		"create": NewCreateSessionHandler(svc, testAppName, "async_create_session", "async"),
		"stream": NewStreamQueryHandler(cfg, testAppName, "async_stream_query", "stream"),
		"run":    NewStreamingAgentRunWithEventsHandler(cfg, testAppName, "streaming_agent_run_with_events", "async_stream"),
	}, svc.Service
}

func TestHandlersRejectMissingUserID(t *testing.T) {
	// Each handler's payload, built around a user_id fragment: "" omits the
	// key, otherwise the fragment is a `"user_id":<value>,` member.
	payloads := map[string]func(userID string) string{
		"list":   func(u string) string { return `{"input":{` + u + `"x":0}}` },
		"get":    func(u string) string { return `{"input":{` + u + `"session_id":"s-alice"}}` },
		"delete": func(u string) string { return `{"input":{` + u + `"session_id":"s-alice"}}` },
		"create": func(u string) string { return `{"input":{` + u + `"x":0}}` },
		"stream": func(u string) string {
			return `{"input":{` + u + `"session_id":"s-alice","message":{"role":"user","parts":[{"text":"hi"}]}}}`
		},
		"stream text form": func(u string) string { return `{"input":{` + u + `"session_id":"s-alice","message":"hi"}}` },
		"run": func(u string) string {
			inner := `{` + u + `"session_id":"s-alice","message":{"role":"user","parts":[{"text":"hi"}]}}`
			quoted, err := json.Marshal(inner)
			if err != nil {
				t.Fatal(err)
			}
			return `{"input":{"request_json":` + string(quoted) + `}}`
		},
	}
	blanks := map[string]string{
		"absent":             ``,
		"empty":              `"user_id":"",`,
		"null":               `"user_id":null,`,
		"space":              `"user_id":" ",`,
		"tab and newline":    `"user_id":"\t\n ",`,
		"unicode whitespace": `"user_id":"\u00a0\u3000",`,
		// The check reads the decoded value: encoding/json keeps the last
		// duplicate key and matches keys case-insensitively.
		"duplicate key":    `"user_id":"alice","user_id":"",`,
		"case-variant key": `"user_id":"alice","USER_ID":"",`,
		"escaped key":      `"user_id":"alice","\u0075ser_id":"",`,
		"camelCase only":   `"userId":"alice",`,
	}
	type testCase struct{ name, handler, payload string }
	var tests []testCase
	for handler, build := range payloads {
		for blank, fragment := range blanks {
			h := handler
			if h == "stream text form" {
				h = "stream"
			}
			tests = append(tests, testCase{handler + "/" + blank, h, build(fragment)})
		}
	}
	// Whole-input shapes that decode to an empty user_id.
	tests = append(tests,
		testCase{"list/no input", "list", `{}`},
		testCase{"list/null input", "list", `{"input":null}`},
		testCase{"get/null input", "get", `{"input":null}`},
		testCase{"delete/null input", "delete", `{"input":null}`},
		testCase{"create/no input", "create", `{}`},
		testCase{"stream/no session", "stream", `{"input":{"message":"hi"}}`},
		testCase{"run/no session", "run", `{"input":{"request_json":"{\"message\":{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}}"}}`},
		testCase{"run/null request", "run", `{"input":{"request_json":"null"}}`},
		testCase{"run/empty request", "run", `{"input":{"request_json":"{}"}}`},
	)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handlers, _ := newUserIDFixture(t)
			rw := httptest.NewRecorder()
			err := handlers[tt.handler].Handle(t.Context(), rw, []byte(tt.payload))
			if !errors.Is(err, helper.ErrInvalidRequest) {
				t.Fatalf("Handle() error = %v, want %v", err, helper.ErrInvalidRequest)
			}
			if body := rw.Body.String(); body != "" {
				t.Errorf("Handle() wrote %d bytes, want none", len(body))
			}
		})
	}
}

func TestHandlersAcceptUserID(t *testing.T) {
	tests := []struct {
		name        string
		handler     string
		payload     string
		wantBody    []string
		notWantBody []string
	}{
		{"list", "list", `{"input":{"user_id":"alice"}}`, []string{`"s-alice"`}, []string{`"s-bob"`}},
		// A non-blank id is used as given, padding included: it is not trimmed
		// into "alice".
		{"list/padded id", "list", `{"input":{"user_id":" alice "}}`, []string{`"sessions":[]`}, []string{`"s-alice"`, `"s-bob"`}},
		{"get", "get", `{"input":{"user_id":"alice","session_id":"s-alice"}}`, []string{`"s-alice"`}, nil},
		{"delete", "delete", `{"input":{"user_id":"alice","session_id":"s-alice"}}`, nil, nil},
		{"create", "create", `{"input":{"user_id":"alice"}}`, []string{`"user_id":"alice"`}, nil},
		{"stream", "stream", `{"input":{"user_id":"alice","session_id":"s-alice","message":"hi"}}`, []string{`"text":"hi"`}, []string{`"error"`}},
		{"run", "run", `{"input":{"request_json":"{\"user_id\":\"alice\",\"session_id\":\"s-alice\",\"message\":{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}}"}}`, []string{`"text":"hi"`}, []string{`"error"`}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handlers, svc := newUserIDFixture(t)
			rw := httptest.NewRecorder()
			if err := handlers[tt.handler].Handle(t.Context(), rw, []byte(tt.payload)); err != nil {
				t.Fatalf("Handle() error = %v", err)
			}
			body := rw.Body.String()
			for _, want := range tt.wantBody {
				if !strings.Contains(body, want) {
					t.Errorf("Handle() body lacks %s", want)
				}
			}
			for _, notWant := range tt.notWantBody {
				if strings.Contains(body, notWant) {
					t.Errorf("Handle() body contains %s", notWant)
				}
			}
			if tt.handler == "delete" {
				for user, wantErr := range map[string]bool{"alice": true, "bob": false} {
					_, err := svc.Get(t.Context(), &session.GetRequest{AppName: testAppName, UserID: user, SessionID: "s-" + user})
					if (err != nil) != wantErr {
						t.Errorf("Get(s-%s) after delete: error = %v, want error %t", user, err, wantErr)
					}
				}
			}
		})
	}
}
