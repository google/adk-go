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

package console

import (
	"context"
	"strings"
	"sync/atomic"
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/credentialservice"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

// countingCredentialService counts the credentials loaded through it.
type countingCredentialService struct {
	credentialservice.Service
	loads atomic.Int32
}

func (s *countingCredentialService) LoadCredential(ctx context.Context, appName, userID string, config *toolauth.Config) (*toolauth.Credential, error) {
	s.loads.Add(1)
	return s.Service.LoadCredential(ctx, appName, userID, config)
}

// TestConsoleGivesItsRunnerACredentialService pins that the runner the
// console builds has the config's credential service, or an in-memory one
// when the config names none, so a user's sign-in outlives the message that
// carried it.
func TestConsoleGivesItsRunnerACredentialService(t *testing.T) {
	t.Run("default", func(t *testing.T) {
		config := &launcher.Config{
			AgentLoader:    agent.NewSingleLoader(testutil.CredentialProbeAgent(t)),
			SessionService: session.InMemoryService(),
		}

		out := runConsole(t, config, "hi\n")

		if !strings.Contains(out, testutil.CredentialServiceSet) {
			t.Errorf("console output = %q, want it to contain %q", out, testutil.CredentialServiceSet)
		}
	})

	t.Run("supplied", func(t *testing.T) {
		creds := &countingCredentialService{Service: credentialservice.InMemoryService()}
		config := &launcher.Config{
			AgentLoader:       agent.NewSingleLoader(testutil.CredentialProbeAgent(t)),
			SessionService:    session.InMemoryService(),
			CredentialService: creds,
		}

		out := runConsole(t, config, "hi\n")

		if !strings.Contains(out, testutil.CredentialServiceSet) {
			t.Errorf("console output = %q, want it to contain %q", out, testutil.CredentialServiceSet)
		}
		if got := creds.loads.Load(); got != 1 {
			t.Errorf("loads through the supplied credential service = %d, want 1", got)
		}
	})
}
