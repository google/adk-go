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
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// eventContents returns the content of each event, in order.
func eventContents(events []*session.Event) []*genai.Content {
	contents := make([]*genai.Content, 0, len(events))
	for _, ev := range events {
		contents = append(contents, ev.Content)
	}
	return contents
}

// legacyIDs returns the a2a:task_id and a2a:context_id entries the event's
// custom metadata holds, leaving out an absent key.
func legacyIDs(ev *session.Event) map[string]any {
	ids := map[string]any{}
	for _, key := range []string{"a2a:task_id", "a2a:context_id"} {
		if v, ok := ev.CustomMetadata[key]; ok {
			ids[key] = v
		}
	}
	return ids
}

// TestRemoteAgent_LegacySelection_ArtifactUpdateOwnKey verifies that an
// artifact update whose own metadata carries adka2a.ADKExtensionURI is still
// converted with the legacy rules when the aggregated task has no key: the
// working snapshot gives an event without content, and the thought filter
// removes the update's thought part.
func TestRemoteAgent_LegacySelection_ArtifactUpdateOwnKey(t *testing.T) {
	stream := []a2a.Event{
		&a2a.Task{ID: "t-sel-1", ContextID: "c-sel-1", Status: a2a.TaskStatus{State: a2a.TaskStateWorking}},
		&a2a.TaskArtifactUpdateEvent{
			TaskID:    "t-sel-1",
			ContextID: "c-sel-1",
			LastChunk: true,
			Artifact:  &a2a.Artifact{ID: "art-sel-1", Parts: a2a.ContentParts{newThoughtTextPart("r1"), a2a.NewTextPart("a1")}},
			Metadata:  map[string]any{adka2a.ADKExtensionURI: true},
		},
	}
	events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: stream}, agent.StreamingModeSSE)
	if err != nil {
		t.Fatalf("runRemoteWithClient() error = %v", err)
	}
	want := []*genai.Content{
		nil,
		{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "a1"}}},
	}
	if diff := cmp.Diff(want, eventContents(events)); diff != "" {
		t.Errorf("event contents mismatch (-want +got):\n%s", diff)
	}
}

// TestRemoteAgent_LegacySelection_SnapshotWithoutKeyAfterKeyedUpdate verifies
// that a task snapshot without adka2a.ADKExtensionURI replaces the aggregated
// task, so it is converted with the legacy rules even after a keyed status
// update: the part-less working snapshot gives an event without content.
func TestRemoteAgent_LegacySelection_SnapshotWithoutKeyAfterKeyedUpdate(t *testing.T) {
	stream := []a2a.Event{
		&a2a.TaskStatusUpdateEvent{
			TaskID:    "t-sel-2",
			ContextID: "c-sel-2",
			Status:    a2a.TaskStatus{State: a2a.TaskStateWorking, Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("p"))},
			Metadata:  map[string]any{adka2a.ADKExtensionURI: true},
		},
		&a2a.Task{ID: "t-sel-2", ContextID: "c-sel-2", Status: a2a.TaskStatus{State: a2a.TaskStateWorking}},
		&a2a.TaskStatusUpdateEvent{TaskID: "t-sel-2", ContextID: "c-sel-2", Status: a2a.TaskStatus{State: a2a.TaskStateCompleted}},
	}
	events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: stream}, agent.StreamingModeSSE)
	if err != nil {
		t.Fatalf("runRemoteWithClient() error = %v", err)
	}
	if len(events) != 3 {
		t.Fatalf("len(events) = %d, want 3", len(events))
	}
	type snapshotEvent struct {
		Content      *genai.Content
		TurnComplete bool
		TaskID       any
	}
	want := snapshotEvent{TaskID: "t-sel-2"}
	got := snapshotEvent{Content: events[1].Content, TurnComplete: events[1].TurnComplete, TaskID: events[1].CustomMetadata["a2a:task_id"]}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("events[1] mismatch (-want +got):\n%s", diff)
	}
}

// TestRemoteAgent_LegacyMessageCustomMetadata verifies that a message without
// adka2a.ADKExtensionURI gives an event whose custom metadata holds the
// message's context id under a2a:context_id when it is set, and never an
// a2a:task_id.
func TestRemoteAgent_LegacyMessageCustomMetadata(t *testing.T) {
	tests := []struct {
		name      string
		contextID string
		want      map[string]any
	}{
		{name: "with_context_id", contextID: "c-m", want: map[string]any{"a2a:context_id": "c-m"}},
		{name: "without_context_id", contextID: "", want: map[string]any{}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			msg := &a2a.Message{
				ID:        "m-1",
				Role:      a2a.MessageRoleAgent,
				TaskID:    "t-m",
				ContextID: tc.contextID,
				Parts:     a2a.ContentParts{a2a.NewTextPart("hi")},
			}
			events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: msg}, agent.StreamingModeNone)
			if err != nil {
				t.Fatalf("runRemoteWithClient() error = %v", err)
			}
			if len(events) != 1 {
				t.Fatalf("len(events) = %d, want 1", len(events))
			}
			if diff := cmp.Diff(tc.want, legacyIDs(events[0])); diff != "" {
				t.Errorf("legacy ids mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestRemoteAgent_LegacySelection_MessageAfterKeyedTask verifies that a
// message is judged by its own metadata: after a task item that carries
// adka2a.ADKExtensionURI, a message without the key is converted with the
// legacy rules, so its thought part is removed.
func TestRemoteAgent_LegacySelection_MessageAfterKeyedTask(t *testing.T) {
	stream := []a2a.Event{
		&a2a.Task{
			ID:        "t-sel-3",
			ContextID: "c-sel-3",
			Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
			Metadata:  map[string]any{adka2a.ADKExtensionURI: true},
		},
		&a2a.Message{ID: "m-3", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{newThoughtTextPart("r"), a2a.NewTextPart("a")}},
	}
	events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: stream}, agent.StreamingModeSSE)
	if err != nil {
		t.Fatalf("runRemoteWithClient() error = %v", err)
	}
	want := []*genai.Content{
		{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "a"}}},
	}
	if diff := cmp.Diff(want, eventContents(events)); diff != "" {
		t.Errorf("event contents mismatch (-want +got):\n%s", diff)
	}
}

// TestRemoteAgent_LegacyTaskIDsFromAggregate verifies that the event of a
// task or update converted with the legacy rules carries the aggregated
// task's ids: a2a:task_id even when the id is empty, and a2a:context_id when
// it is set.
func TestRemoteAgent_LegacyTaskIDsFromAggregate(t *testing.T) {
	t.Run("empty_task_id", func(t *testing.T) {
		stream := []a2a.Event{
			&a2a.Task{ID: "", ContextID: "c-e", Status: a2a.TaskStatus{State: a2a.TaskStateWorking}},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: stream}, agent.StreamingModeSSE)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 {
			t.Fatalf("len(events) = %d, want 1", len(events))
		}
		if events[0].Content != nil {
			t.Errorf("events[0].Content = %+v, want nil", events[0].Content)
		}
		want := map[string]any{"a2a:task_id": "", "a2a:context_id": "c-e"}
		if diff := cmp.Diff(want, legacyIDs(events[0])); diff != "" {
			t.Errorf("legacy ids mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("empty_context_id", func(t *testing.T) {
		stream := []a2a.Event{
			&a2a.Task{ID: "t-nc", Status: a2a.TaskStatus{State: a2a.TaskStateWorking}},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: stream}, agent.StreamingModeSSE)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 {
			t.Fatalf("len(events) = %d, want 1", len(events))
		}
		want := map[string]any{"a2a:task_id": "t-nc"}
		if diff := cmp.Diff(want, legacyIDs(events[0])); diff != "" {
			t.Errorf("legacy ids mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("update_gets_aggregate_ids", func(t *testing.T) {
		stream := []a2a.Event{
			&a2a.Task{ID: "t-ov", ContextID: "c-ov", Status: a2a.TaskStatus{State: a2a.TaskStateWorking}},
			&a2a.TaskStatusUpdateEvent{
				Status: a2a.TaskStatus{State: a2a.TaskStateWorking, Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("p"))},
			},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: stream}, agent.StreamingModeSSE)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 2 {
			t.Fatalf("len(events) = %d, want 2", len(events))
		}
		want := map[string]any{"a2a:task_id": "t-ov", "a2a:context_id": "c-ov"}
		if diff := cmp.Diff(want, legacyIDs(events[1])); diff != "" {
			t.Errorf("events[1] legacy ids mismatch (-want +got):\n%s", diff)
		}
	})
}

// TestRemoteAgent_LegacyArtifactChunks verifies the events of a chunked
// artifact from a peer without adka2a.ADKExtensionURI: each chunk's event
// holds that chunk's parts and is partial unless it is the last chunk, and
// the reassembled artifact follows the last chunk as its own event.
func TestRemoteAgent_LegacyArtifactChunks(t *testing.T) {
	stream := []a2a.Event{
		&a2a.Task{ID: "t-ch", ContextID: "c-ch", Status: a2a.TaskStatus{State: a2a.TaskStateWorking}},
		&a2a.TaskArtifactUpdateEvent{
			TaskID:    "t-ch",
			ContextID: "c-ch",
			Artifact:  &a2a.Artifact{ID: "art-1", Parts: a2a.ContentParts{a2a.NewTextPart("x")}},
		},
		&a2a.TaskArtifactUpdateEvent{
			TaskID:    "t-ch",
			ContextID: "c-ch",
			Append:    true,
			LastChunk: true,
			Artifact:  &a2a.Artifact{ID: "art-1", Parts: a2a.ContentParts{a2a.NewTextPart("y")}},
		},
	}
	events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: stream}, agent.StreamingModeSSE)
	if err != nil {
		t.Fatalf("runRemoteWithClient() error = %v", err)
	}
	type chunkEvent struct {
		Content *genai.Content
		Partial bool
	}
	want := []chunkEvent{
		{Content: nil, Partial: false},
		{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "x"}}}, Partial: true},
		{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "y"}}}, Partial: false},
		{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "xy"}}}, Partial: false},
	}
	var got []chunkEvent
	for _, ev := range events {
		got = append(got, chunkEvent{Content: ev.Content, Partial: ev.Partial})
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("events mismatch (-want +got):\n%s", diff)
	}
}
