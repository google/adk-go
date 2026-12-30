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

package testutil

import (
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

// Replies of the agent CredentialProbeAgent returns.
const (
	CredentialServiceSet  = "credential service: set"
	CredentialServiceNone = "credential service: none"
)

var credentialProbeConfig = &toolauth.Config{
	AuthScheme:    toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Probe"},
	CredentialKey: "credential-probe",
}

// CredentialProbeAgent returns an agent that replies CredentialServiceSet
// when the runner running it has a credential service, and
// CredentialServiceNone when it has none.
func CredentialProbeAgent(t *testing.T) agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{
		Name: "credential_probe",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(ctx agent.Context) (*genai.Content, error) {
				reply := CredentialServiceSet
				if _, err := agent.LoadCredential(ctx, credentialProbeConfig); err != nil {
					reply = CredentialServiceNone
				}
				return genai.NewContentFromText(reply, genai.RoleModel), nil
			},
		},
	})
	if err != nil {
		t.Fatalf("agent.New(credential_probe): %v", err)
	}
	return a
}

// SessionReplies returns the text parts that agents wrote in the sessions
// sessions holds for appName and userID, in session and event order.
func SessionReplies(t *testing.T, sessions session.Service, appName, userID string) []string {
	t.Helper()
	list, err := sessions.List(t.Context(), &session.ListRequest{AppName: appName, UserID: userID})
	if err != nil {
		t.Fatalf("sessions.List(%s, %s): %v", appName, userID, err)
	}
	var replies []string
	for _, s := range list.Sessions {
		got, err := sessions.Get(t.Context(), &session.GetRequest{AppName: appName, UserID: userID, SessionID: s.ID()})
		if err != nil {
			t.Fatalf("sessions.Get(%s): %v", s.ID(), err)
		}
		for ev := range got.Session.Events().All() {
			if ev.Author == "user" || ev.Content == nil {
				continue
			}
			for _, p := range ev.Content.Parts {
				if p.Text != "" {
					replies = append(replies, p.Text)
				}
			}
		}
	}
	return replies
}
