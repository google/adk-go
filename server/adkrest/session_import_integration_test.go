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
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/server/adkrest"
	"google.golang.org/adk/v2/session"
)

// contextRecorder is an A2A agent that records the context of each message.
type contextRecorder struct {
	a2asrv.AgentExecutor

	mu         sync.Mutex
	contextIDs []string
}

func (r *contextRecorder) Execute(_ context.Context, execCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
	return func(yield func(a2a.Event, error) bool) {
		r.mu.Lock()
		r.contextIDs = append(r.contextIDs, execCtx.ContextID)
		r.mu.Unlock()
		yield(a2a.NewMessageForTask(a2a.MessageRoleAgent, execCtx, a2a.NewTextPart("Hello.")), nil)
	}
}

// TestImportedSessionContinuesRemoteConversation exports a session with a
// remote agent, creates a new one from its events, as the web UI's import does,
// and checks that the next message stays in the remote agent's conversation.
// The remote agent is sent only what is new since its last reply, so in another
// conversation it would answer without the history.
func TestImportedSessionContinuesRemoteConversation(t *testing.T) {
	recorder := &contextRecorder{}
	remote := httptest.NewServer(a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(recorder)))
	t.Cleanup(remote.Close)
	root, err := remoteagent.NewA2A(remoteagent.A2AConfig{
		Name: hitlApp,
		AgentCard: &a2a.AgentCard{SupportedInterfaces: []*a2a.AgentInterface{
			a2a.NewAgentInterface(remote.URL, a2a.TransportProtocolJSONRPC),
		}},
	})
	if err != nil {
		t.Fatalf("remoteagent.NewA2A() failed: %v", err)
	}
	handler, err := adkrest.NewServer(adkrest.ServerConfig{
		SessionService: session.InMemoryService(),
		AgentLoader:    agent.NewSingleLoader(root),
	})
	if err != nil {
		t.Fatalf("adkrest.NewServer() failed: %v", err)
	}
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)

	sessionID := createSession(t, server.URL)
	runTurn(t, server.URL, sessionID, genai.NewContentFromText("My name is Ada.", genai.RoleUser))

	sessionsURL := fmt.Sprintf("%s/apps/%s/users/%s/sessions", server.URL, hitlApp, hitlUser)
	resp, err := http.Get(sessionsURL + "/" + sessionID)
	if err != nil {
		t.Fatalf("GET session failed: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	var exported struct {
		Events []json.RawMessage `json:"events"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&exported); err != nil {
		t.Fatalf("decode session: %v", err)
	}
	var imported struct {
		ID string `json:"id"`
	}
	postJSON(t, sessionsURL, map[string]any{"events": exported.Events}, &imported)

	runTurn(t, server.URL, imported.ID, genai.NewContentFromText("What is my name?", genai.RoleUser))

	recorder.mu.Lock()
	defer recorder.mu.Unlock()
	if got := recorder.contextIDs; len(got) != 2 || got[0] == "" || got[0] != got[1] {
		t.Errorf("remote agent got messages in contexts %q, want the same one twice", got)
	}
}
