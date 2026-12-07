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

package adkrest_test

import (
	"encoding/json"
	"fmt"
	"iter"
	"net/http"
	"net/http/httptest"
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/server/adkrest"
	"google.golang.org/adk/v2/server/authn"
	"google.golang.org/adk/v2/server/authz"
	"google.golang.org/adk/v2/session"
)

const scopedStateApp = "app"

// newStrictScopedStateServer serves sessionService with every request
// authenticated as userID and authorized with authz.NewStrict, so a caller
// may act only on its own sessions. The agent answers every run with an empty
// event.
func newStrictScopedStateServer(t *testing.T, sessionService session.Service, userID string) *httptest.Server {
	t.Helper()
	root, err := agent.New(agent.Config{
		Name: scopedStateApp,
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = scopedStateApp
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() failed: %v", err)
	}
	server, err := adkrest.NewServer(adkrest.ServerConfig{
		SessionService: sessionService,
		AgentLoader:    agent.NewSingleLoader(root),
		Authenticator: authn.NewCustom(func(*http.Request) (*authn.Caller, error) {
			return &authn.Caller{UserID: userID}, nil
		}),
		Authorizer: authz.NewStrict(),
	})
	if err != nil {
		t.Fatalf("adkrest.NewServer() failed: %v", err)
	}
	testServer := httptest.NewServer(server)
	t.Cleanup(testServer.Close)
	return testServer
}

// createScopedStateSession creates a session for userID through the REST API
// and returns it as the response decodes.
func createScopedStateSession(t *testing.T, server *httptest.Server, userID, body string) (id string, state map[string]any) {
	t.Helper()
	status, resp := sendSessionRequest(t, server, http.MethodPost, "/apps/"+scopedStateApp+"/users/"+userID+"/sessions", body)
	if status != http.StatusOK {
		t.Fatalf("create session for %s: status = %d, want %d; body: %s", userID, status, http.StatusOK, resp)
	}
	var created struct {
		ID    string         `json:"id"`
		State map[string]any `json:"state"`
	}
	if err := json.Unmarshal([]byte(resp), &created); err != nil {
		t.Fatalf("json.Unmarshal(create response) failed: %v", err)
	}
	return created.ID, created.State
}

// TestClientStateStaysOutOfOtherSessions pins that no REST request field lets
// a client write "app:" state, which every user of the app reads, or "user:"
// state, which every session of that user reads. Each case has alice write
// through her own session, as authz.NewStrict permits, and then reads what
// bob's sessions and alice's other sessions see.
func TestClientStateStaysOutOfOtherSessions(t *testing.T) {
	services := map[string]func(t *testing.T) session.Service{
		"inmemory": func(*testing.T) session.Service { return session.InMemoryService() },
		"sqlite":   newSQLiteSessionService,
	}
	run := func(path string) func(t *testing.T, alice *httptest.Server, state string) int {
		return func(t *testing.T, alice *httptest.Server, state string) int {
			sessionID, _ := createScopedStateSession(t, alice, "alice", "")
			status, _ := sendSessionRequest(t, alice, http.MethodPost, path, fmt.Sprintf(
				`{"appName":%q,"userId":"alice","sessionId":%q,"newMessage":{"role":"user","parts":[{"text":"hi"}]},"stateDelta":%s}`,
				scopedStateApp, sessionID, state))
			return status
		}
	}
	routes := []struct {
		name string
		// write sends state, a JSON object, through the route as alice and
		// returns the status.
		write      func(t *testing.T, alice *httptest.Server, state string) int
		wantStatus int
	}{
		{
			name: "create-session state",
			write: func(t *testing.T, alice *httptest.Server, state string) int {
				status, _ := sendSessionRequest(t, alice, http.MethodPost, "/apps/"+scopedStateApp+"/users/alice/sessions", `{"state":`+state+`}`)
				return status
			},
			// Shared keys in a new session's state are dropped, not refused;
			// see the web UI import case in TestWebUIStateRoundTrips.
			wantStatus: http.StatusOK,
		},
		{name: "/run stateDelta", write: run("/run"), wantStatus: http.StatusBadRequest},
		{name: "/run_sse stateDelta", write: run("/run_sse"), wantStatus: http.StatusBadRequest},
		{
			name: "PATCH stateDelta",
			write: func(t *testing.T, alice *httptest.Server, state string) int {
				sessionID, _ := createScopedStateSession(t, alice, "alice", "")
				status, _ := sendSessionRequest(t, alice, http.MethodPatch, "/apps/"+scopedStateApp+"/users/alice/sessions/"+sessionID, `{"stateDelta":`+state+`}`)
				return status
			},
			wantStatus: http.StatusBadRequest,
		},
	}
	for serviceName, newService := range services {
		for _, route := range routes {
			t.Run(serviceName+"/"+route.name, func(t *testing.T) {
				sessionService := newService(t)
				// The app's own shared state, written server-side.
				if _, err := sessionService.Create(t.Context(), &session.CreateRequest{
					AppName: scopedStateApp, UserID: "alice",
					State: map[string]any{"app:prompt": "set-by-app", "user:tier": "free"},
				}); err != nil {
					t.Fatalf("Create() failed: %v", err)
				}
				alice := newStrictScopedStateServer(t, sessionService, "alice")
				bob := newStrictScopedStateServer(t, sessionService, "bob")
				bobBefore, _ := createScopedStateSession(t, bob, "bob", "")

				if status := route.write(t, alice, `{"app:prompt":"set-by-alice","user:tier":"admin","app:new":"x"}`); status != route.wantStatus {
					t.Errorf("alice's write: status = %d, want %d", status, route.wantStatus)
				}

				_, aliceOther := createScopedStateSession(t, alice, "alice", "")
				_, bobNew := createScopedStateSession(t, bob, "bob", "")
				status, resp := sendSessionRequest(t, bob, http.MethodGet, "/apps/"+scopedStateApp+"/users/bob/sessions/"+bobBefore, "")
				if status != http.StatusOK {
					t.Fatalf("get bob's session: status = %d; body: %s", status, resp)
				}
				var bobOld struct {
					State map[string]any `json:"state"`
				}
				if err := json.Unmarshal([]byte(resp), &bobOld); err != nil {
					t.Fatalf("json.Unmarshal(get response) failed: %v", err)
				}

				for _, read := range []struct {
					name  string
					state map[string]any
					want  map[string]any
				}{
					{"alice's other session", aliceOther, map[string]any{"app:prompt": "set-by-app", "user:tier": "free"}},
					{"bob's new session", bobNew, map[string]any{"app:prompt": "set-by-app"}},
					{"bob's existing session", bobOld.State, map[string]any{"app:prompt": "set-by-app"}},
				} {
					for key, want := range read.want {
						if got := read.state[key]; got != want {
							t.Errorf("%s reads %s = %v, want %v", read.name, key, got, want)
						}
					}
					if got, ok := read.state["app:new"]; ok {
						t.Errorf("%s reads app:new = %v, which alice's request wrote", read.name, got)
					}
				}
			})
		}
	}
}

// TestWebUIStateRoundTrips covers the two places the bundled web UI sends back
// a state map it read. A read merges app- and user-scoped state into a
// session's state, so both carry shared keys the user never touched, and both
// broke for every agent that uses scoped state when those keys were refused.
func TestWebUIStateRoundTrips(t *testing.T) {
	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(t.Context(), &session.CreateRequest{
		AppName: scopedStateApp, UserID: "alice",
		State: map[string]any{"app:prompt": "set-by-app", "user:tier": "free"},
	}); err != nil {
		t.Fatalf("Create() failed: %v", err)
	}
	alice := newStrictScopedStateServer(t, sessionService, "alice")
	sessionID, _ := createScopedStateSession(t, alice, "alice", "")
	sessionPath := "/apps/" + scopedStateApp + "/users/alice/sessions/" + sessionID

	t.Run("Update state sends the state it read as the next run's stateDelta", func(t *testing.T) {
		status, resp := sendSessionRequest(t, alice, http.MethodPost, "/run_sse", fmt.Sprintf(
			`{"appName":%q,"userId":"alice","sessionId":%q,"streaming":true,"newMessage":{"role":"user","parts":[{"text":"hi"}]},`+
				`"stateDelta":{"app:prompt":"set-by-app","user:tier":"free","theme":"dark"}}`,
			scopedStateApp, sessionID))
		if status != http.StatusOK {
			t.Fatalf("run_sse with the echoed state: status = %d, want %d; body: %s", status, http.StatusOK, resp)
		}
		status, resp = sendSessionRequest(t, alice, http.MethodGet, sessionPath, "")
		if status != http.StatusOK {
			t.Fatalf("get session: status = %d; body: %s", status, resp)
		}
		var got struct {
			State map[string]any `json:"state"`
		}
		if err := json.Unmarshal([]byte(resp), &got); err != nil {
			t.Fatalf("json.Unmarshal(get response) failed: %v", err)
		}
		if got.State["theme"] != "dark" {
			t.Errorf("state[theme] = %v after the run, want dark", got.State["theme"])
		}
	})

	t.Run("Import posts an exported session's events and state", func(t *testing.T) {
		status, exported := sendSessionRequest(t, alice, http.MethodGet, sessionPath, "")
		if status != http.StatusOK {
			t.Fatalf("export: status = %d; body: %s", status, exported)
		}
		var session struct {
			State map[string]any `json:"state"`
		}
		if err := json.Unmarshal([]byte(exported), &session); err != nil {
			t.Fatalf("json.Unmarshal(export) failed: %v", err)
		}
		state, err := json.Marshal(session.State)
		if err != nil {
			t.Fatalf("json.Marshal(state) failed: %v", err)
		}
		// The UI posts the exported events too, which the create-session
		// event checks govern. Only the state is under test here.
		_, imported := createScopedStateSession(t, alice, "alice", `{"events":[{"author":"user","content":{"role":"user","parts":[{"text":"hi"}]}}],"state":`+string(state)+`}`)
		for key, want := range map[string]any{"app:prompt": "set-by-app", "user:tier": "free", "theme": "dark"} {
			if got := imported[key]; got != want {
				t.Errorf("imported session reads %s = %v, want %v", key, got, want)
			}
		}
	})
}
