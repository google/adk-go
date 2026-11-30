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
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/session"
)

// TestConsolePrintsEventWithNilParts pins that a nil entry in an event's
// Content.Parts, as a callback or a non-genai model backend can produce, is
// skipped when the console prints the event rather than ending the process,
// and the text parts around it are still joined.
func TestConsolePrintsEventWithNilParts(t *testing.T) {
	a, err := llmagent.New(llmagent.Config{
		Name: "nilparts",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(agent.Context) (*genai.Content, error) {
				return &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{nil, {Text: "hel"}, nil, {Text: "lo"}, nil}}, nil
			},
		},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	config := &launcher.Config{
		AgentLoader:    agent.NewSingleLoader(a),
		SessionService: session.InMemoryService(),
	}

	out := runConsole(t, config, "hi\n")

	if want := "Agent -> hello\n"; !strings.Contains(out, want) {
		t.Errorf("console output = %q, want it to contain %q", out, want)
	}
}
