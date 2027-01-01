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

package runner

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"slices"
	"sync/atomic"
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

func TestHasFunctionResponseWithID(t *testing.T) {
	text := &genai.Part{Text: "hello"}
	tests := []struct {
		name string
		msg  *genai.Content
		want bool
	}{
		{name: "nil_message", msg: nil, want: false},
		{name: "empty_parts", msg: userTurn(), want: false},
		{name: "nil_part_and_text", msg: userTurn(nil, text), want: false},
		{name: "empty_id", msg: userTurn(responsePart("")), want: false},
		{name: "keyed_after_non_matching_parts", msg: userTurn(nil, text, responsePart(""), responsePart("fc-1")), want: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := hasFunctionResponseWithID(tc.msg); got != tc.want {
				t.Errorf("hasFunctionResponseWithID() = %t, want %t", got, tc.want)
			}
		})
	}
}

// countingSession counts Events calls. Each call takes a snapshot of the
// history, and the scan over it is what the resume gate in runNode saves.
type countingSession struct {
	session.Session
	eventsCalls *atomic.Int32
}

func (s countingSession) Events() session.Events {
	s.eventsCalls.Add(1)
	return s.Session.Events()
}

// countingService serves countingSessions. AppendEvent unwraps them because
// the in-memory service accepts only the session type it created.
type countingService struct {
	session.Service
	eventsCalls *atomic.Int32
}

func (s countingService) Get(ctx context.Context, req *session.GetRequest) (*session.GetResponse, error) {
	resp, err := s.Service.Get(ctx, req)
	if err != nil {
		return nil, err
	}
	resp.Session = countingSession{Session: resp.Session, eventsCalls: s.eventsCalls}
	return resp, nil
}

func (s countingService) AppendEvent(ctx context.Context, sess session.Session, ev *session.Event) error {
	return s.Service.AppendEvent(ctx, sess.(countingSession).Session, ev)
}

// eventsCallsBeforeAgent runs one turn and returns how often the session
// history was read between the before-run callback, the last hook ahead of the
// resume gate, and the start of the agent. The history holds an open call fc-1
// from invocation inv-1. With strip, a plugin replaces the first part of msg
// in place, which happens after the turn's invocation ID has been chosen.
func eventsCallsBeforeAgent(t *testing.T, msg *genai.Content, strip bool) int32 {
	t.Helper()
	ctx := t.Context()
	var calls atomic.Int32
	got := int32(-1)

	a, err := llmagent.New(llmagent.Config{
		Name:  "assistant",
		Model: noopModel{},
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{func(agent.Context) (*genai.Content, error) {
			got = calls.Load()
			return genai.NewContentFromText("done", genai.RoleModel), nil
		}},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	p, err := plugin.New(plugin.Config{
		Name: "probe",
		OnUserMessageCallback: func(_ agent.InvocationContext, m *genai.Content) (*genai.Content, error) {
			if strip {
				m.Parts[0] = &genai.Part{Text: "hello"}
			}
			return nil, nil
		},
		BeforeRunCallback: func(agent.InvocationContext) (*genai.Content, error) {
			calls.Store(0)
			return nil, nil
		},
	})
	if err != nil {
		t.Fatalf("plugin.New() error = %v", err)
	}

	svc := countingService{Service: session.InMemoryService(), eventsCalls: &calls}
	created, err := svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "user", SessionID: "session"})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	call := session.NewEvent(ctx, "inv-1")
	call.Author = "assistant"
	call.Content = &genai.Content{Role: genai.RoleModel, Parts: callParts("fc-1")}
	if err := svc.Service.AppendEvent(ctx, created.Session, call); err != nil {
		t.Fatalf("AppendEvent() error = %v", err)
	}

	r, err := New(Config{
		AppName:        "app",
		Agent:          a,
		SessionService: svc,
		PluginConfig:   PluginConfig{Plugins: []*plugin.Plugin{p}},
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	for _, err := range r.Run(ctx, "user", "session", msg, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}
	if got < 0 {
		t.Fatal("agent did not start")
	}
	return got
}

// TestRunNode_ResumeScanGate checks that runNode reads the history for a
// resume only on a turn that can be one. Each case compares two turns that
// take the same path after the gate, so the difference is the two reads the
// gate guards (ReconstructRunState and openLongRunningCallIDs) and does not
// depend on how often the rest of the turn reads the history.
func TestRunNode_ResumeScanGate(t *testing.T) {
	text := func() *genai.Part { return &genai.Part{Text: "hello"} }
	tests := []struct {
		name  string
		skips *genai.Content
		scans *genai.Content
		strip bool
	}{
		{
			// Both turns carry a function response, so both reach
			// answeredInterrupts. If that stops reading the history for
			// empty-ID responses, the difference becomes 3.
			name:  "keyed_function_response",
			skips: userTurn(responsePart("")),
			scans: userTurn(responsePart("no-such-call")),
		},
		{
			// The answer to fc-1 selects inv-1 before the plugin strips it.
			// The turn reaches the gate as plain text, yet the scan still runs
			// because reusedInvocation is true. This case checks only the scan
			// count; TestRunNode_ReusedInvocationPreservesInvalidResumeError
			// checks that reconstruction errors are still surfaced.
			name:  "reused_invocation",
			skips: userTurn(text()),
			scans: userTurn(responsePart("fc-1")),
			strip: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			skipped := eventsCallsBeforeAgent(t, tc.skips, tc.strip)
			scanned := eventsCallsBeforeAgent(t, tc.scans, tc.strip)
			if got := scanned - skipped; got != 2 {
				t.Errorf("Events() calls = %d with resume scans and %d without, difference %d, want 2", scanned, skipped, got)
			}
		})
	}
}

// TestRunNode_ReusedInvocationPreservesInvalidResumeError checks that when a
// plugin strips a keyed function response in place after resolveInvocationID
// already selected an existing invocation, runNode still reconstructs that
// invocation and surfaces ErrInvalidResumeResponse for a stored invalid reply.
func TestRunNode_ReusedInvocationPreservesInvalidResumeError(t *testing.T) {
	ctx := t.Context()
	svc := session.InMemoryService()
	created, err := svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "user", SessionID: "session"})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	pause := session.NewEvent(ctx, "inv-1")
	pause.Author = "assistant"
	pause.LongRunningToolIDs = []string{"fc-1"}
	pause.RequestedInput = &session.RequestInput{
		InterruptID:    "fc-1",
		ResponseSchema: &jsonschema.Schema{Type: "object"},
	}
	pause.Content = &genai.Content{Role: genai.RoleModel, Parts: callParts("fc-1")}
	if err := svc.AppendEvent(ctx, created.Session, pause); err != nil {
		t.Fatalf("AppendEvent(pause) error = %v", err)
	}
	badReply := session.NewEvent(ctx, "inv-1")
	badReply.Author = "user"
	badReply.Content = userTurn(responsePart("fc-1"))
	if err := svc.AppendEvent(ctx, created.Session, badReply); err != nil {
		t.Fatalf("AppendEvent(badReply) error = %v", err)
	}

	a, err := llmagent.New(llmagent.Config{
		Name:  "assistant",
		Model: noopModel{},
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{func(agent.Context) (*genai.Content, error) {
			t.Error("agent started despite invalid stored resume response")
			return genai.NewContentFromText("done", genai.RoleModel), nil
		}},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	p, err := plugin.New(plugin.Config{
		Name: "strip",
		OnUserMessageCallback: func(_ agent.InvocationContext, m *genai.Content) (*genai.Content, error) {
			m.Parts[0] = &genai.Part{Text: "hello"}
			return nil, nil
		},
	})
	if err != nil {
		t.Fatalf("plugin.New() error = %v", err)
	}
	r, err := New(Config{
		AppName:        "app",
		Agent:          a,
		SessionService: svc,
		PluginConfig:   PluginConfig{Plugins: []*plugin.Plugin{p}},
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}

	var gotErr error
	for _, err := range r.Run(ctx, "user", "session", userTurn(responsePart("fc-1")), agent.RunConfig{}) {
		if err != nil {
			gotErr = err
			break
		}
	}
	if !errors.Is(gotErr, workflow.ErrInvalidResumeResponse) {
		t.Fatalf("Run() error = %v, want %v", gotErr, workflow.ErrInvalidResumeResponse)
	}
}

// fixedSession serves the same history on every call, so a benchmark turn
// does not grow it. With clone, Events copies the slice as the database,
// Firestore and Vertex AI sessions do; the in-memory session returns its
// slice as is.
type fixedSession struct {
	session.Session
	events stubEvents
	clone  bool
}

func (s fixedSession) Events() session.Events {
	if s.clone {
		return slices.Clone(s.events)
	}
	return s.events
}

// discardingService drops appended events.
type discardingService struct {
	session.Service
}

func (discardingService) AppendEvent(context.Context, session.Session, *session.Event) error {
	return nil
}

// BenchmarkRunNode_PlainTextTurn measures a plain-text turn through runNode
// against a history of E events. The agent does nothing, so what is left is
// the per-turn work of runNode itself.
func BenchmarkRunNode_PlainTextTurn(b *testing.B) {
	ctx := b.Context()
	a, err := agent.New(agent.Config{
		Name: "assistant",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		b.Fatalf("agent.New() error = %v", err)
	}
	svc := discardingService{Service: session.InMemoryService()}
	created, err := svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "user", SessionID: "session"})
	if err != nil {
		b.Fatalf("Create() error = %v", err)
	}
	r, err := New(Config{AppName: "app", Agent: a, SessionService: svc})
	if err != nil {
		b.Fatalf("New() error = %v", err)
	}
	msg := userTurn(&genai.Part{Text: "hello"})

	for _, clone := range []bool{false, true} {
		kind := "inmemory"
		if clone {
			kind = "cloning"
		}
		for _, n := range []int{100, 1000} {
			history := make(stubEvents, n)
			for i := range history {
				ev := &session.Event{Author: "assistant", InvocationID: fmt.Sprintf("inv-%d", i)}
				ev.Content = genai.NewContentFromText("reply", genai.RoleModel)
				history[i] = ev
			}
			sess := fixedSession{Session: created.Session, events: history, clone: clone}
			b.Run(fmt.Sprintf("%s/E=%d", kind, n), func(b *testing.B) {
				yield := func(_ *session.Event, err error) bool {
					if err != nil {
						b.Fatalf("runNode() error = %v", err)
					}
					return true
				}
				b.ReportAllocs()
				for b.Loop() {
					r.runNode(ctx, sess, a, msg, agent.RunConfig{}, runOptions{}, yield)
				}
			})
		}
	}
}
