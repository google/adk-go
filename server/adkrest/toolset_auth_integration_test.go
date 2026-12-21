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
	"fmt"
	"maps"
	"net/http/httptest"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/credentialservice"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/server/adkrest"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolauth"
)

const signInApp = "calendar_assistant"

// signInToolset is an authenticated toolset that needs a bearer sign-in and
// lists no tools.
type signInToolset struct{}

func (signInToolset) Name() string { return "calendar" }

func (signInToolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) { return nil, nil }

func (signInToolset) AuthConfig() *toolauth.Config {
	return &toolauth.Config{
		AuthScheme:    toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"},
		CredentialKey: "calendar-key",
	}
}

// restContentEvent is the part of the REST Event JSON this test reads.
type restContentEvent struct {
	Content *genai.Content `json:"content"`
}

func TestRESTToolsetSignInOutlivesItsMessage(t *testing.T) {
	// The user signs in to the calendar toolset, then sends a new message. A
	// server with a credential service keeps the sign-in, so the new message
	// reaches the model. Without one, the sign-in lasts only for its own
	// message, so the new message asks for the sign-in again.
	tests := []struct {
		name       string
		creds      credentialservice.Service
		wantSignIn bool
		wantReply  string
	}{
		{name: "credential service", creds: credentialservice.InMemoryService(), wantReply: "still signed in"},
		{name: "no credential service", wantSignIn: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			llm := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromText("signed in", genai.RoleModel),
				genai.NewContentFromText("still signed in", genai.RoleModel),
			}}
			a, err := llmagent.New(llmagent.Config{Name: signInApp, Model: llm, Toolsets: []tool.Toolset{signInToolset{}}})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}
			srv, err := adkrest.NewServer(adkrest.ServerConfig{
				SessionService:    session.InMemoryService(),
				AgentLoader:       agent.NewSingleLoader(a),
				CredentialService: tt.creds,
			})
			if err != nil {
				t.Fatalf("adkrest.NewServer() error = %v", err)
			}
			hs := httptest.NewServer(srv)
			defer hs.Close()

			var created struct {
				ID string `json:"id"`
			}
			postJSON(t, fmt.Sprintf("%s/apps/%s/users/%s/sessions", hs.URL, signInApp, hitlUser), map[string]any{}, &created)
			run := func(msg *genai.Content) []restContentEvent {
				var events []restContentEvent
				postJSON(t, hs.URL+"/run", map[string]any{
					"appName":    signInApp,
					"userId":     hitlUser,
					"sessionId":  created.ID,
					"newMessage": msg,
				}, &events)
				return events
			}

			signIn := signInRequest(run(genai.NewContentFromText("what is on my calendar?", genai.RoleUser)))
			if signIn == nil {
				t.Fatal("first message asked for no sign-in")
			}
			answer := maps.Clone(signIn.Args["authConfig"].(map[string]any))
			answer["exchangedAuthCredential"] = map[string]any{"authType": "http", "http": map[string]any{
				"scheme": "bearer", "credentials": map[string]any{"token": "tok"},
			}}
			if got := modelReply(run(&genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
				ID: signIn.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: answer,
			}}}})); got != "signed in" {
				t.Fatalf("reply to the sign-in = %q, want %q", got, "signed in")
			}

			next := run(genai.NewContentFromText("and tomorrow?", genai.RoleUser))

			if got := signInRequest(next) != nil; got != tt.wantSignIn {
				t.Errorf("new message asked for sign-in = %t, want %t", got, tt.wantSignIn)
			}
			if got := modelReply(next); got != tt.wantReply {
				t.Errorf("reply to the new message = %q, want %q", got, tt.wantReply)
			}
		})
	}
}

// signInRequest returns the adk_request_credential call in events, or nil.
func signInRequest(events []restContentEvent) *genai.FunctionCall {
	for _, ev := range events {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == toolauth.RequestCredentialFunctionCallName {
				return p.FunctionCall
			}
		}
	}
	return nil
}

// modelReply returns the first text the model wrote in events, or "".
func modelReply(events []restContentEvent) string {
	for _, ev := range events {
		if ev.Content == nil || ev.Content.Role != genai.RoleModel {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.Text != "" {
				return p.Text
			}
		}
	}
	return ""
}
