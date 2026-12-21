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

package a2a

import (
	"strconv"
	"testing"
	"time"

	a2acore "github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/a2aproject/a2a-go/v2/a2aclient/agentcard"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/web"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/session"
)

// TestWebLauncher_A2ARunnerHasACredentialService pins that the A2A executor's
// runner gets the credential service the web launcher puts in a config that
// names none.
func TestWebLauncher_A2ARunnerHasACredentialService(t *testing.T) {
	ctx := t.Context()
	port := getFreePort(t)
	l := web.NewLauncher(NewLauncher())
	if _, err := l.Parse([]string{
		"--port", strconv.Itoa(port),
		"a2a", "--a2a_agent_url", "http://localhost:" + strconv.Itoa(port),
	}); err != nil {
		t.Fatalf("Parse() error = %v", err)
	}
	config := &launcher.Config{
		AgentLoader:    agent.NewSingleLoader(testutil.CredentialProbeAgent(t)),
		SessionService: session.InMemoryService(),
	}
	go func() {
		if err := l.Run(ctx, config); err != nil {
			t.Errorf("launcher.Run() error = %v", err)
		}
	}()

	var card *a2acore.AgentCard
	var err error
	for retry := range 3 {
		time.Sleep(10 * time.Millisecond) // give server time to start
		card, err = agentcard.DefaultResolver.Resolve(ctx, "http://localhost:"+strconv.Itoa(port))
		if err == nil {
			break
		}
		if retry == 2 {
			t.Fatalf("agentcard.DefaultResolver.Resolve() error = %v", err)
		}
	}
	client, err := a2aclient.NewFromCard(ctx, card)
	if err != nil {
		t.Fatalf("a2aclient.NewFromCard() error = %v", err)
	}

	got, err := client.SendMessage(ctx, &a2acore.SendMessageRequest{
		Message: a2acore.NewMessage(a2acore.MessageRoleUser, a2acore.NewTextPart("hi")),
	})
	if err != nil {
		t.Fatalf("client.SendMessage() error = %v", err)
	}

	task, ok := got.(*a2acore.Task)
	if !ok {
		t.Fatalf("client.SendMessage() result type = %T, want a2a.Task", got)
	}
	if len(task.Artifacts) != 1 || len(task.Artifacts[0].Parts) != 1 {
		t.Fatalf("task artifacts = %v, want one artifact with one part", task.Artifacts)
	}
	if text := task.Artifacts[0].Parts[0].Text(); text != testutil.CredentialServiceSet {
		t.Errorf("reply = %q, want %q", text, testutil.CredentialServiceSet)
	}
}
