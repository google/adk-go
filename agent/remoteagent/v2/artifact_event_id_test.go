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
	"fmt"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

const wantRemoteInv1Art1ID = "aaad57e8-324a-5714-bde1-87455d850c18"

func runRemoteStreamWithInvocationID(t *testing.T, cfg remoteagent.A2AConfig, stream []a2a.Event, invID string) []*session.Event {
	t.Helper()
	if cfg.Name == "" {
		cfg.Name = "remote_peer"
	}
	if cfg.AgentCard == nil {
		cfg.AgentCard = &a2a.AgentCard{
			Name:         cfg.Name,
			Capabilities: a2a.AgentCapabilities{Streaming: true},
		}
	}
	client := &scriptedA2AClient{stream: stream}
	cfg.ClientProvider = func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
		return client, nil
	}
	rem, err := remoteagent.NewA2A(cfg)
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}
	_, sess := buildTestSession(t, "app", "u1", "s1", makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("hi")))
	ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		InvocationID: invID,
		Agent:        rem,
		Session:      sess,
		RunConfig:    &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
	})
	var events []*session.Event
	for ev, runErr := range rem.Run(ictx) {
		if runErr != nil {
			t.Fatalf("rem.Run() error = %v", runErr)
		}
		events = append(events, ev)
	}
	return events
}

func contentEvents(events []*session.Event) []*session.Event {
	var out []*session.Event
	for _, ev := range events {
		if ev.Content != nil {
			out = append(out, ev)
		}
	}
	return out
}

// Fails if: remoteagent overwrites Event.ID after a custom
// ArtifactUpdateConverter or whole-event Converter runs.
func TestRemoteAgent_CustomArtifactUpdateConverterControlsEventID(t *testing.T) {
	stream := []a2a.Event{
		&a2a.Task{
			ID:        "t-1",
			ContextID: "c-1",
			Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
			Metadata:  adkExtMeta(),
		},
		&a2a.TaskArtifactUpdateEvent{
			TaskID:    "t-1",
			ContextID: "c-1",
			Append:    false,
			LastChunk: false,
			Artifact:  &a2a.Artifact{ID: "art-1", Parts: a2a.ContentParts{a2a.NewTextPart("Hello, ")}},
		},
		&a2a.TaskArtifactUpdateEvent{
			TaskID:    "t-1",
			ContextID: "c-1",
			Append:    false,
			LastChunk: true,
			Artifact:  &a2a.Artifact{ID: "art-1", Parts: a2a.ContentParts{a2a.NewTextPart("Hello, world!")}},
		},
	}

	t.Run("artifact_update_converter_slot", func(t *testing.T) {
		var seq int
		cfg := remoteagent.A2AConfig{
			ArtifactUpdateConverter: func(ctx agent.InvocationContext, update *a2a.TaskArtifactUpdateEvent, _ adka2a.A2APartConverter) (*session.Event, error) {
				seq++
				return &session.Event{
					ID:           fmt.Sprintf("custom-art-%d", seq),
					Author:       ctx.Agent().Name(),
					InvocationID: ctx.InvocationID(),
					LLMResponse: model.LLMResponse{
						Content: genai.NewContentFromText(update.Artifact.Parts[0].Text(), genai.RoleModel),
						Partial: !update.LastChunk,
					},
				}, nil
			},
		}
		events := contentEvents(runRemoteStreamWithInvocationID(t, cfg, stream, "inv-1"))
		var gotIDs []string
		for _, ev := range events {
			gotIDs = append(gotIDs, ev.ID)
		}
		wantIDs := []string{"custom-art-1", "custom-art-2"}
		if diff := cmp.Diff(wantIDs, gotIDs); diff != "" {
			t.Errorf("content event IDs mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("whole_event_converter", func(t *testing.T) {
		var seq int
		cfg := remoteagent.A2AConfig{
			Converter: func(ctx agent.InvocationContext, _ *a2a.SendMessageRequest, a2aEvent a2a.Event, err error) (*session.Event, error) {
				if err != nil {
					return nil, err
				}
				update, ok := a2aEvent.(*a2a.TaskArtifactUpdateEvent)
				if !ok {
					return nil, nil
				}
				seq++
				return &session.Event{
					ID:           fmt.Sprintf("whole-%d", seq),
					Author:       ctx.Agent().Name(),
					InvocationID: ctx.InvocationID(),
					LLMResponse: model.LLMResponse{
						Content: genai.NewContentFromText(update.Artifact.Parts[0].Text(), genai.RoleModel),
						Partial: !update.LastChunk,
					},
				}, nil
			},
		}
		events := contentEvents(runRemoteStreamWithInvocationID(t, cfg, stream, "inv-1"))
		var gotIDs []string
		for _, ev := range events {
			gotIDs = append(gotIDs, ev.ID)
		}
		wantIDs := []string{"whole-1", "whole-2"}
		if diff := cmp.Diff(wantIDs, gotIDs); diff != "" {
			t.Errorf("content event IDs mismatch (-want +got):\n%s", diff)
		}
	})
}

// Fails if: synthesized non-partial aggregation events produced by
// buildNonPartialAggregation or flushAggregations reuse the chunk event ID
// instead of keeping a fresh ID, or if chunk events lose their shared ID.
func TestRemoteAgent_AggregatedArtifactEventKeepsFreshID(t *testing.T) {
	t.Run("extension_appending_last_chunk", func(t *testing.T) {
		stream := []a2a.Event{
			&a2a.Task{
				ID:        "t-ext",
				ContextID: "c-ext",
				Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
				Metadata:  adkExtMeta(),
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-ext",
				ContextID: "c-ext",
				Append:    false,
				LastChunk: false,
				Artifact:  &a2a.Artifact{ID: "art-1", Parts: a2a.ContentParts{a2a.NewTextPart("Hello, ")}},
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-ext",
				ContextID: "c-ext",
				Append:    true,
				LastChunk: true,
				Artifact:  &a2a.Artifact{ID: "art-1", Parts: a2a.ContentParts{a2a.NewTextPart("world!")}},
			},
		}
		events := contentEvents(runRemoteStreamWithInvocationID(t, remoteagent.A2AConfig{}, stream, "inv-1"))
		if len(events) != 3 {
			t.Fatalf("len(contentEvents) = %d, want 3", len(events))
		}
		if events[0].ID != wantRemoteInv1Art1ID || !events[0].Partial {
			t.Errorf("chunk 0: ID=%q Partial=%v, want ID=%q Partial=true", events[0].ID, events[0].Partial, wantRemoteInv1Art1ID)
		}
		if events[1].ID != wantRemoteInv1Art1ID || !events[1].Partial {
			t.Errorf("chunk 1: ID=%q Partial=%v, want ID=%q Partial=true", events[1].ID, events[1].Partial, wantRemoteInv1Art1ID)
		}
		if events[2].Partial {
			t.Errorf("aggregated event: Partial = true, want false")
		}
		if events[2].ID == "" || events[2].ID == wantRemoteInv1Art1ID {
			t.Errorf("aggregated event: ID = %q, want non-empty fresh ID distinct from %q", events[2].ID, wantRemoteInv1Art1ID)
		}
	})

	t.Run("legacy_appending_last_chunk", func(t *testing.T) {
		stream := []a2a.Event{
			&a2a.Task{
				ID:        "t-leg",
				ContextID: "c-leg",
				Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-leg",
				ContextID: "c-leg",
				Append:    false,
				LastChunk: false,
				Artifact:  &a2a.Artifact{ID: "art-1", Parts: a2a.ContentParts{a2a.NewTextPart("x")}},
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-leg",
				ContextID: "c-leg",
				Append:    true,
				LastChunk: true,
				Artifact:  &a2a.Artifact{ID: "art-1", Parts: a2a.ContentParts{a2a.NewTextPart("y")}},
			},
		}
		events := contentEvents(runRemoteStreamWithInvocationID(t, remoteagent.A2AConfig{}, stream, "inv-1"))
		if len(events) != 3 {
			t.Fatalf("len(contentEvents) = %d, want 3", len(events))
		}
		if events[0].ID != wantRemoteInv1Art1ID || !events[0].Partial {
			t.Errorf("chunk 0: ID=%q Partial=%v, want ID=%q Partial=true", events[0].ID, events[0].Partial, wantRemoteInv1Art1ID)
		}
		if events[1].ID != wantRemoteInv1Art1ID || events[1].Partial {
			t.Errorf("chunk 1: ID=%q Partial=%v, want ID=%q Partial=false", events[1].ID, events[1].Partial, wantRemoteInv1Art1ID)
		}
		if events[2].Partial {
			t.Errorf("aggregated event: Partial = true, want false")
		}
		if events[2].ID == "" || events[2].ID == wantRemoteInv1Art1ID {
			t.Errorf("aggregated event: ID = %q, want non-empty fresh ID distinct from %q", events[2].ID, wantRemoteInv1Art1ID)
		}
	})

	t.Run("terminal_flush_aggregation", func(t *testing.T) {
		stream := []a2a.Event{
			&a2a.Task{
				ID:        "t-flush",
				ContextID: "c-flush",
				Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
				Metadata:  adkExtMeta(),
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-flush",
				ContextID: "c-flush",
				Append:    false,
				LastChunk: false,
				Artifact:  &a2a.Artifact{ID: "art-1", Parts: a2a.ContentParts{a2a.NewTextPart("partial")}},
			},
			&a2a.TaskStatusUpdateEvent{
				TaskID:    "t-flush",
				ContextID: "c-flush",
				Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
			},
		}
		events := contentEvents(runRemoteStreamWithInvocationID(t, remoteagent.A2AConfig{}, stream, "inv-1"))
		if len(events) != 2 {
			t.Fatalf("len(contentEvents) = %d, want 2", len(events))
		}
		if events[0].ID != wantRemoteInv1Art1ID || !events[0].Partial {
			t.Errorf("chunk 0: ID=%q Partial=%v, want ID=%q Partial=true", events[0].ID, events[0].Partial, wantRemoteInv1Art1ID)
		}
		if events[1].Partial {
			t.Errorf("flushed aggregated event: Partial = true, want false")
		}
		if events[1].ID == "" || events[1].ID == wantRemoteInv1Art1ID {
			t.Errorf("flushed aggregated event: ID = %q, want non-empty fresh ID distinct from %q", events[1].ID, wantRemoteInv1Art1ID)
		}
	})
}
