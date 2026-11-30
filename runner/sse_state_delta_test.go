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

package runner_test

import (
	"context"
	"iter"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

// sseDeltaModel streams one turn of text in two partial chunks and a closing
// chunk.
type sseDeltaModel struct{}

func (sseDeltaModel) Name() string { return "sse-delta" }

func (sseDeltaModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (sseDeltaModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	chunks := []*model.LLMResponse{
		{Content: genai.NewContentFromText("It is ", genai.RoleModel), Partial: true},
		{Content: genai.NewContentFromText("sunny.", genai.RoleModel), Partial: true},
		{Content: genai.NewContentFromText("It is sunny.", genai.RoleModel), FinishReason: genai.FinishReasonStop},
	}
	return func(yield func(*model.LLMResponse, error) bool) {
		for _, c := range chunks {
			if !yield(c, nil) {
				return
			}
		}
	}
}

// A caller of an SSE run may read Actions.StateDelta on every event while the
// run goes on. Each event keeps the delta it was yielded with: no partial
// event shows the agent's OutputKey value, the closing event carries it, and
// the session stores it. Run it with -race: the agent writes OutputKey into
// the closing event while the caller may still read an earlier partial one.
//
// Fails when the events of one model call share one StateDelta map: read
// after the run, the partial events show "It is sunny.".
func TestRun_SSEPartialEventsKeepTheirStateDelta(t *testing.T) {
	const (
		appName   = "sse_app"
		userID    = "sse_user"
		sessionID = "sse_session"
		outputKey = "forecast"
	)
	a, err := llmagent.New(llmagent.Config{
		Name:      "forecaster",
		Model:     sseDeltaModel{},
		OutputKey: outputKey,
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(t.Context(), &session.CreateRequest{AppName: appName, UserID: userID, SessionID: sessionID}); err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	r, err := runner.New(runner.Config{AppName: appName, Agent: a, SessionService: sessionService})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	// seen records the OutputKey value of an event, or "-" when its
	// StateDelta has none.
	type seen struct {
		Partial bool
		Value   any
	}
	read := func(ev *session.Event) seen {
		v, ok := ev.Actions.StateDelta[outputKey]
		if !ok {
			v = "-"
		}
		return seen{Partial: ev.Partial, Value: v}
	}
	var events []*session.Event
	var atYield []seen
	for ev, err := range r.Run(t.Context(), userID, sessionID, genai.NewContentFromText("forecast?", genai.RoleUser), agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		events = append(events, ev)
		atYield = append(atYield, read(ev))
	}
	var afterRun []seen
	for _, ev := range events {
		afterRun = append(afterRun, read(ev))
	}

	want := []seen{
		{Partial: true, Value: "-"},
		{Partial: true, Value: "-"},
		{Value: "It is sunny."},
	}
	if diff := cmp.Diff(want, atYield); diff != "" {
		t.Errorf("StateDelta[%q] read as each event was yielded mismatch (-want +got):\n%s", outputKey, diff)
	}
	if diff := cmp.Diff(want, afterRun); diff != "" {
		t.Errorf("StateDelta[%q] of the events read after the run mismatch (-want +got):\n%s", outputKey, diff)
	}

	got, err := sessionService.Get(t.Context(), &session.GetRequest{AppName: appName, UserID: userID, SessionID: sessionID})
	if err != nil {
		t.Fatalf("Get() error = %v", err)
	}
	stored, err := got.Session.State().Get(outputKey)
	if err != nil {
		t.Fatalf("State().Get(%q) error = %v", outputKey, err)
	}
	if stored != "It is sunny." {
		t.Errorf("session state %q = %q, want %q", outputKey, stored, "It is sunny.")
	}
}
