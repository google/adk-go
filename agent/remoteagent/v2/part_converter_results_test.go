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

package remoteagent_test

import (
	"context"
	"errors"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// runRemoteWithContent runs a remote agent built from cfg, talking to client,
// for one user turn carrying content, and returns the events it yielded.
func runRemoteWithContent(t *testing.T, cfg remoteagent.A2AConfig, client remoteagent.A2AClient, mode agent.StreamingMode, content *genai.Content) ([]*session.Event, error) {
	t.Helper()
	if cfg.Name == "" {
		cfg.Name = "remote_peer"
	}
	if cfg.AgentCard == nil {
		cfg.AgentCard = &a2a.AgentCard{
			Name:         cfg.Name,
			Capabilities: a2a.AgentCapabilities{Streaming: mode == agent.StreamingModeSSE},
		}
	}
	cfg.ClientProvider = func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
		return client, nil
	}
	rem, err := remoteagent.NewA2A(cfg)
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             rem,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	var events []*session.Event
	for ev, runErr := range r.Run(t.Context(), "user", "s1", content, agent.RunConfig{StreamingMode: mode}) {
		if runErr != nil {
			return events, runErr
		}
		events = append(events, ev)
	}
	return events, nil
}

func a2aPartTexts(parts []*a2a.Part) []string {
	texts := make([]string, 0, len(parts))
	for _, p := range parts {
		texts = append(texts, p.Text())
	}
	return texts
}

func genaiPartTexts(parts []*genai.Part) []string {
	texts := make([]string, 0, len(parts))
	for _, p := range parts {
		texts = append(texts, p.Text)
	}
	return texts
}

func TestRemoteAgent_RequestCarriesEveryConvertedPart(t *testing.T) {
	var requests []*a2a.SendMessageRequest
	client := &recordingA2AClient{onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
		requests = append(requests, req)
	}}
	cfg := remoteagent.A2AConfig{
		GenAIPartConverter: func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			if part.Text == "keep" {
				return []*a2a.Part{a2a.NewTextPart("k1"), a2a.NewTextPart("k2")}, nil
			}
			return []*a2a.Part{}, nil
		},
	}
	content := genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("keep"), genai.NewPartFromText("drop")}, genai.RoleUser)

	if _, err := runRemoteWithContent(t, cfg, client, agent.StreamingModeNone, content); err != nil {
		t.Fatalf("runRemoteWithContent() error = %v", err)
	}

	if len(requests) != 1 {
		t.Fatalf("SendMessage requests = %d, want 1", len(requests))
	}
	gotParts := requests[0].Message.Parts
	if diff := cmp.Diff([]string{"k1", "k2"}, a2aPartTexts(gotParts)); diff != "" {
		t.Errorf("request part texts mismatch (-want +got):\n%s", diff)
	}
	gotMeta := make([]map[string]any, 0, len(gotParts))
	for _, p := range gotParts {
		gotMeta = append(gotMeta, p.Metadata)
	}
	wantMeta := []map[string]any{{"is_user_input": true}, {"is_user_input": true}}
	if diff := cmp.Diff(wantMeta, gotMeta); diff != "" {
		t.Errorf("request part metadata mismatch (-want +got):\n%s", diff)
	}
}

func TestRemoteAgent_HistoryEventWithNilElementIsLeftOut(t *testing.T) {
	var requests []*a2a.SendMessageRequest
	client := &recordingA2AClient{onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
		requests = append(requests, req)
	}}
	cfg := remoteagent.A2AConfig{
		GenAIPartConverter: func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			if part.Text == "keep" {
				return []*a2a.Part{a2a.NewTextPart("k")}, nil
			}
			return []*a2a.Part{nil}, nil
		},
	}
	content := genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("keep"), genai.NewPartFromText("bad")}, genai.RoleUser)

	if _, err := runRemoteWithContent(t, cfg, client, agent.StreamingModeNone, content); err != nil {
		t.Fatalf("runRemoteWithContent() error = %v, want nil", err)
	}

	if len(requests) != 0 {
		t.Errorf("SendMessage requests = %d, want 0 (the only history event is left out)", len(requests))
	}
}

func TestRemoteAgent_HistoryEventWithConverterErrorIsLeftOut(t *testing.T) {
	var requests []*a2a.SendMessageRequest
	client := &recordingA2AClient{onSend: func(_ context.Context, req *a2a.SendMessageRequest) {
		requests = append(requests, req)
	}}
	cfg := remoteagent.A2AConfig{
		GenAIPartConverter: func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			if part.Text == "keep" {
				return []*a2a.Part{a2a.NewTextPart("k")}, nil
			}
			return []*a2a.Part{a2a.NewTextPart("k")}, errors.New("boom")
		},
	}
	content := genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("keep"), genai.NewPartFromText("bad")}, genai.RoleUser)

	if _, err := runRemoteWithContent(t, cfg, client, agent.StreamingModeNone, content); err != nil {
		t.Fatalf("runRemoteWithContent() error = %v, want nil", err)
	}

	if len(requests) != 0 {
		t.Errorf("SendMessage requests = %d, want 0 (the only history event is left out)", len(requests))
	}
}

func TestRemoteAgent_SlotConverterDefaultDropsEmptyPart(t *testing.T) {
	task := &a2a.Task{
		ID:        "t-1",
		ContextID: "c-1",
		Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
		Artifacts: []*a2a.Artifact{{
			ID:    "a-1",
			Parts: a2a.ContentParts{a2a.NewTextPart("a"), &a2a.Part{}},
		}},
		// The task converter slot runs only for an event the peer marks as ADK's.
		Metadata: adkExtMeta(),
	}
	called := false
	cfg := remoteagent.A2AConfig{
		TaskConverter: func(ctx agent.InvocationContext, task *a2a.Task, pc adka2a.A2APartConverter) (*session.Event, error) {
			called = true
			return adka2a.ToSessionEventWithParts(ctx, task, pc)
		},
	}

	events, err := runRemoteWithClient(t, cfg, &scriptedA2AClient{unaryResult: task}, agent.StreamingModeNone)
	if err != nil {
		t.Fatalf("runRemoteWithClient() error = %v", err)
	}

	if !called {
		t.Fatal("TaskConverter was not called")
	}
	if len(events) != 1 || events[0].Content == nil {
		t.Fatalf("events = %+v, want one event with content", events)
	}
	if diff := cmp.Diff([]string{"a"}, genaiPartTexts(events[0].Content.Parts)); diff != "" {
		t.Errorf("event part texts mismatch (-want +got):\n%s", diff)
	}
}

func TestRemoteAgent_ContextBuilderPartConverterSlices(t *testing.T) {
	testCases := []struct {
		name      string
		converter adka2a.GenAIPartConverter
		part      *genai.Part
		wantTexts []string
		wantErr   string
	}{
		{
			name: "several parts are passed on in order",
			converter: func(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) {
				return []*a2a.Part{a2a.NewTextPart("x"), a2a.NewTextPart("y")}, nil
			},
			part:      genai.NewPartFromText("s"),
			wantTexts: []string{"x", "y"},
		},
		{
			name: "a nil element fails the call",
			converter: func(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) {
				return []*a2a.Part{a2a.NewTextPart("x"), nil}, nil
			},
			part:    genai.NewPartFromText("s"),
			wantErr: "part converter returned a nil part at index 1",
		},
		{
			name:      "default conversion drops a blob without data",
			part:      &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png"}},
			wantTexts: []string{},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				called  bool
				gotPart []*a2a.Part
				gotErr  error
			)
			cfg := remoteagent.A2AConfig{
				GenAIPartConverter: tc.converter,
				ContextBuilder: func(ctx agent.InvocationContext, _ string, partConverter adka2a.GenAIPartConverter) ([]*a2a.Part, string, error) {
					called = true
					gotPart, gotErr = partConverter(ctx, nil, tc.part)
					return nil, "", nil
				},
			}

			if _, err := runRemoteWithClient(t, cfg, &recordingA2AClient{}, agent.StreamingModeNone); err != nil {
				t.Fatalf("runRemoteWithClient() error = %v", err)
			}

			if !called {
				t.Fatal("ContextBuilder was not called")
			}
			if tc.wantErr != "" {
				if gotErr == nil || gotErr.Error() != tc.wantErr {
					t.Errorf("partConverter() error = %v, want %q", gotErr, tc.wantErr)
				}
				if gotPart != nil {
					t.Errorf("partConverter() parts = %v, want nil", gotPart)
				}
				return
			}
			if gotErr != nil {
				t.Fatalf("partConverter() error = %v, want nil", gotErr)
			}
			if diff := cmp.Diff(tc.wantTexts, a2aPartTexts(gotPart)); diff != "" {
				t.Errorf("partConverter() part texts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
