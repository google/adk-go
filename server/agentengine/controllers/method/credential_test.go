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
	"encoding/json"
	"strings"
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/credentialservice"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/server/agentengine/internal/models"
	"google.golang.org/adk/v2/session"
)

// TestHandlersGiveTheirRunnersTheCredentialService pins that both handlers
// build each request's runner with the launcher config's credential service.
func TestHandlersGiveTheirRunnersTheCredentialService(t *testing.T) {
	newConfig := func(t *testing.T) *launcher.Config {
		return &launcher.Config{
			AgentLoader:       agent.NewSingleLoader(testutil.CredentialProbeAgent(t)),
			SessionService:    session.InMemoryService(),
			CredentialService: credentialservice.InMemoryService(),
		}
	}

	t.Run("stream_query", func(t *testing.T) {
		const appName, userID = "123", "u"
		config := newConfig(t)
		sess, err := config.SessionService.Create(t.Context(), &session.CreateRequest{AppName: appName, UserID: userID})
		if err != nil {
			t.Fatalf("session.Create() error = %v", err)
		}
		h := NewStreamQueryHandler(config, appName, "async_stream_query", "")
		payload := `{"class_method":"async_stream_query","input":{"message":"hi","session_id":"` + sess.Session.ID() + `","user_id":"` + userID + `"}}`

		w := newStringWriter()
		if err := h.streamJSONL(t.Context(), w, []byte(payload)); err != nil {
			t.Fatalf("streamJSONL() error = %v", err)
		}

		if got := w.sb.String(); !strings.Contains(got, testutil.CredentialServiceSet) {
			t.Errorf("streamJSONL() wrote %q, want it to contain %q", got, testutil.CredentialServiceSet)
		}
	})

	t.Run("streaming_agent_run_with_events", func(t *testing.T) {
		const externalSessionID = "projects/111111111111/locations/global/collections/default_collection/engines/test-engine/sessions/12345678901234567890"
		h := NewStreamingAgentRunWithEventsHandler(newConfig(t), "app", "streaming_agent_run_with_events", "async_stream")
		requestJSON := `{"message":{"role":"user","parts":[{"text":"hi"}]},"session_id":"` + externalSessionID + `","user_id":"u"}`
		payload, err := json.Marshal(models.StreamingAgentRunWithEventsRequest{
			ClassMethod: "streaming_agent_run_with_events",
			Input:       models.StreamingAgentRunWithEventsInput{RequestJSON: requestJSON},
		})
		if err != nil {
			t.Fatalf("json.Marshal() error = %v", err)
		}

		w := newStringWriter()
		if err := h.streamJSONL(t.Context(), w, payload); err != nil {
			t.Fatalf("streamJSONL() error = %v", err)
		}

		if got := w.sb.String(); !strings.Contains(got, testutil.CredentialServiceSet) {
			t.Errorf("streamJSONL() wrote %q, want it to contain %q", got, testutil.CredentialServiceSet)
		}
	})
}
