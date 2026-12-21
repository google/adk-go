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

package eventarc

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

// TestDeliveryRunnerHasTheCredentialService pins that the launcher hands the
// config's credential service to the runner of each delivery.
func TestDeliveryRunnerHasTheCredentialService(t *testing.T) {
	l := NewLauncher().(*eventarcLauncher)
	if _, err := l.Parse(nil); err != nil {
		t.Fatalf("Parse() failed: %v", err)
	}
	probe := testutil.CredentialProbeAgent(t)
	sessions := session.InMemoryService()
	router := mux.NewRouter()
	if err := l.SetupSubrouters(router, &launcher.Config{
		SessionService:    sessions,
		AgentLoader:       agent.NewSingleLoader(probe),
		CredentialService: credentialservice.InMemoryService(),
	}); err != nil {
		t.Fatalf("SetupSubrouters() failed: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/api/apps/"+probe.Name()+"/trigger/eventarc", strings.NewReader(`{}`))
	req.Header.Set("ce-id", "1")
	req.Header.Set("ce-type", "google.cloud.storage.object.v1.finalized")
	req.Header.Set("ce-source", "probe-user")
	req.Header.Set("ce-specversion", "1.0")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body: %s", rec.Code, http.StatusOK, rec.Body)
	}

	if got, want := testutil.SessionReplies(t, sessions, probe.Name(), "probe-user"), []string{testutil.CredentialServiceSet}; !slices.Equal(got, want) {
		t.Errorf("agent replies = %q, want %q", got, want)
	}
}
