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

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

const (
	ssn      = "123-45-6789"
	otherSSN = "987-65-4321"
)

// scriptedModel replays fixed responses and records each request.
type scriptedModel struct {
	responses []*genai.Part
	requests  []string // each request's contents as JSON
}

func (*scriptedModel) Name() string                     { return "scripted" }
func (*scriptedModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *scriptedModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if len(m.requests) == len(m.responses) {
			yield(nil, fmt.Errorf("unexpected model call %d", len(m.requests)+1))
			return
		}
		b, err := json.Marshal(req.Contents)
		if err != nil {
			yield(nil, err)
			return
		}
		part := m.responses[len(m.requests)]
		m.requests = append(m.requests, string(b))
		yield(&model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{part}}}, nil)
	}
}

// TestRedaction checks that the model and the tool see the SSN during the turn
// it was given in, that the session store and later turns never do, and that
// what the client receives is redacted too.
func TestRedaction(t *testing.T) {
	m := &scriptedModel{responses: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{Name: "verify_employee", Args: map[string]any{"employee_id": "E-1001", "ssn": ssn}}},
		genai.NewPartFromText("Verified, Ada. Your SSN " + ssn + " matches."),
		genai.NewPartFromText("I no longer have your first SSN."),
	}}
	a, err := newAgent(m)
	if err != nil {
		t.Fatal(err)
	}
	red := newRedactor(ssnPattern)
	p, err := red.plugin()
	if err != nil {
		t.Fatal(err)
	}
	sessions := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    sessions,
		AutoCreateSession: true,
		PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
	})
	if err != nil {
		t.Fatal(err)
	}

	var yielded []string
	var verified bool
	for _, prompt := range []string{"I am E-1001, SSN " + ssn + ".", "Sorry, my spouse's is " + otherSSN + ". What was mine?"} {
		for ev, err := range r.Run(t.Context(), "user", "s", genai.NewContentFromText(prompt, genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run(%q): %v", prompt, err)
			}
			b, _ := json.Marshal(ev.Content)
			yielded = append(yielded, string(b))
			for _, fr := range functionResponses(ev) {
				verified = verified || fr.Response["verified"] == true
			}
		}
	}

	if len(m.requests) != 3 {
		t.Fatalf("model called %d times, want 3", len(m.requests))
	}
	// Request 2 is the follow-up to the tool call in the same invocation, so
	// it carries the SSN from both the user message and the call. Request 3 is
	// the next turn: it sees only that turn's own SSN, even though both turns
	// numbered their first placeholder #1.
	for i, want := range []map[string]int{{ssn: 1}, {ssn: 2}, {ssn: 0, otherSSN: 1}} {
		for value, n := range want {
			if got := strings.Count(m.requests[i], value); got != n {
				t.Errorf("model request %d contains %s %d times, want %d:\n%s", i+1, value, got, n, m.requests[i])
			}
		}
	}
	if !verified {
		t.Error("verify_employee did not verify the employee: the tool did not get the real SSN")
	}
	for _, y := range yielded {
		if strings.Contains(y, ssn) || strings.Contains(y, otherSSN) {
			t.Errorf("event yielded to the client contains the SSN: %s", y)
		}
	}

	resp, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "user", SessionID: "s"})
	if err != nil {
		t.Fatal(err)
	}
	stored := 0
	for ev := range resp.Session.Events().All() {
		stored++
		b, _ := json.Marshal(ev.Content)
		if strings.Contains(string(b), ssn) || strings.Contains(string(b), otherSSN) {
			t.Errorf("stored %s event contains the SSN: %s", ev.Author, b)
		}
	}
	if len(red.originals) != 0 {
		t.Errorf("originals kept after the runs ended: %v", red.originals)
	}
	if stored != 6 {
		t.Errorf("session stored %d events, want 6 (user, call, response, answer, user, answer)", stored)
	}
}

func functionResponses(ev *session.Event) []*genai.FunctionResponse {
	var out []*genai.FunctionResponse
	if ev.Content == nil {
		return nil
	}
	for _, p := range ev.Content.Parts {
		if p.FunctionResponse != nil {
			out = append(out, p.FunctionResponse)
		}
	}
	return out
}
