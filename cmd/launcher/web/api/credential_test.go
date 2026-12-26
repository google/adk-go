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

package api

import (
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/gorilla/mux"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/credentialservice"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/session"
)

// TestRunHasTheCredentialService pins that the REST API this launcher serves
// runs each request with the config's credential service.
func TestRunHasTheCredentialService(t *testing.T) {
	probe := testutil.CredentialProbeAgent(t)
	sessions := session.InMemoryService()
	l := NewLauncher()
	if _, err := l.Parse([]string{"-webui_address", "localhost:8080", "-path_prefix", "/api"}); err != nil {
		t.Fatalf("Parse() error = %v", err)
	}
	router := mux.NewRouter().StrictSlash(true)
	if err := l.SetupSubrouters(router, &launcher.Config{
		AgentLoader:       agent.NewSingleLoader(probe),
		SessionService:    sessions,
		CredentialService: credentialservice.InMemoryService(),
	}); err != nil {
		t.Fatalf("SetupSubrouters() error = %v", err)
	}
	created, err := sessions.Create(t.Context(), &session.CreateRequest{AppName: probe.Name(), UserID: "u"})
	if err != nil {
		t.Fatalf("sessions.Create() error = %v", err)
	}

	body := `{"appName":"` + probe.Name() + `","userId":"u","sessionId":"` + created.Session.ID() + `","newMessage":{"role":"user","parts":[{"text":"hi"}]}}`
	req := httptest.NewRequest(http.MethodPost, "/api/run", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /api/run status = %d, want %d; body: %s", rec.Code, http.StatusOK, rec.Body)
	}

	if got, want := testutil.SessionReplies(t, sessions, probe.Name(), "u"), []string{testutil.CredentialServiceSet}; !slices.Equal(got, want) {
		t.Errorf("agent replies = %q, want %q", got, want)
	}
}
