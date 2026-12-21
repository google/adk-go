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

package triggers

import (
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/credentialservice"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/session"
)

// TestRunAgentGivesItsRunnerTheCredentialService pins that each delivery's
// runner has the controller config's credential service.
func TestRunAgentGivesItsRunnerTheCredentialService(t *testing.T) {
	probe := testutil.CredentialProbeAgent(t)
	r := newRetriableRunner(ControllerConfig{
		SessionService:    session.InMemoryService(),
		AgentLoader:       agent.NewSingleLoader(probe),
		CredentialService: credentialservice.InMemoryService(),
		TriggerConfig:     TriggerConfig{MaxConcurrentRuns: 1},
	})

	events, err := r.RunAgent(t.Context(), probe.Name(), "u", "hi")
	if err != nil {
		t.Fatalf("RunAgent() error = %v", err)
	}

	var replies []string
	for _, ev := range events {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.Text != "" {
				replies = append(replies, p.Text)
			}
		}
	}
	if len(replies) != 1 || replies[0] != testutil.CredentialServiceSet {
		t.Errorf("RunAgent() replies = %q, want [%q]", replies, testutil.CredentialServiceSet)
	}
}
