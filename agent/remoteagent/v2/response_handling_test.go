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
	"iter"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

type scriptedA2AClient struct {
	unaryResult a2a.SendMessageResult
	unaryErr    error
	stream      []a2a.Event
}

func (c *scriptedA2AClient) SendMessage(context.Context, *a2a.SendMessageRequest) (a2a.SendMessageResult, error) {
	return c.unaryResult, c.unaryErr
}

func (c *scriptedA2AClient) SendStreamingMessage(context.Context, *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
	return func(yield func(a2a.Event, error) bool) {
		for _, ev := range c.stream {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func (c *scriptedA2AClient) CancelTask(context.Context, *a2a.CancelTaskRequest) (*a2a.Task, error) {
	return &a2a.Task{}, nil
}

func (c *scriptedA2AClient) Destroy() error {
	return nil
}

func newThoughtTextPart(text string) *a2a.Part {
	p := a2a.NewTextPart(text)
	p.SetMeta(adka2a.ToA2AMetaKey("thought"), true)
	return p
}

func runRemoteWithClient(t *testing.T, cfg remoteagent.A2AConfig, client remoteagent.A2AClient, mode agent.StreamingMode) ([]*session.Event, error) {
	t.Helper()
	return runRemoteWithContent(t, cfg, client, mode, genai.NewContentFromText("hello", genai.RoleUser))
}

// TestRemoteAgent_NonExtensionThoughtFiltering verifies that on the
// non-ADKExtensionURI response path, RemoteA2aAgent strips thought parts when
// at least one non-thought part is present on a Task, TaskStatusUpdateEvent,
// TaskArtifactUpdateEvent, or Message, marks every part of a submitted or
// working TaskStatusUpdateEvent as Thought: true before filtering, and
// preserves all parts when every part in the converted event is a thought.
func TestRemoteAgent_NonExtensionThoughtFiltering(t *testing.T) {
	t.Run("completed_task_mixed_strips_thought", func(t *testing.T) {
		task := &a2a.Task{
			ID:        "t-1",
			ContextID: "c-1",
			Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
			Artifacts: []*a2a.Artifact{{
				ID:    "a-1",
				Parts: a2a.ContentParts{newThoughtTextPart("draft"), a2a.NewTextPart("final answer")},
			}},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: task}, agent.StreamingModeNone)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 || events[0].Content == nil {
			t.Fatalf("events = %+v, want 1 event with non-nil Content", events)
		}
		parts := events[0].Content.Parts
		if len(parts) != 1 || parts[0].Text != "final answer" || parts[0].Thought {
			t.Fatalf("Content.Parts = %+v, want single non-thought part \"final answer\"", parts)
		}
	})

	t.Run("completed_task_all_thought_preserved", func(t *testing.T) {
		task := &a2a.Task{
			ID:        "t-2",
			ContextID: "c-2",
			Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
			Artifacts: []*a2a.Artifact{{
				ID:    "a-2",
				Parts: a2a.ContentParts{newThoughtTextPart("step 1"), newThoughtTextPart("step 2")},
			}},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: task}, agent.StreamingModeNone)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 || events[0].Content == nil || !events[0].TurnComplete {
			t.Fatalf("events = %+v, want 1 TurnComplete event with Content", events)
		}
		parts := events[0].Content.Parts
		if len(parts) != 2 || parts[0].Text != "step 1" || !parts[0].Thought || parts[1].Text != "step 2" || !parts[1].Thought {
			t.Fatalf("Content.Parts = %+v, want both thought parts preserved", parts)
		}
	})

	t.Run("completed_status_update_mixed_strips_thought", func(t *testing.T) {
		su := &a2a.TaskStatusUpdateEvent{
			TaskID:    "t-3",
			ContextID: "c-3",
			Status: a2a.TaskStatus{
				State:   a2a.TaskStateCompleted,
				Message: a2a.NewMessage(a2a.MessageRoleAgent, newThoughtTextPart("draft status"), a2a.NewTextPart("final status")),
			},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: []a2a.Event{su}}, agent.StreamingModeSSE)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 || events[0].Content == nil {
			t.Fatalf("events = %+v, want 1 event with Content", events)
		}
		parts := events[0].Content.Parts
		if len(parts) != 1 || parts[0].Text != "final status" || parts[0].Thought {
			t.Fatalf("Content.Parts = %+v, want single non-thought part \"final status\"", parts)
		}
	})

	t.Run("submitted_and_working_status_update_marks_all_parts_thought_and_preserves_text", func(t *testing.T) {
		submittedUpdate := &a2a.TaskStatusUpdateEvent{
			TaskID:    "t-4",
			ContextID: "c-4",
			Status: a2a.TaskStatus{
				State: a2a.TaskStateSubmitted,
				Message: a2a.NewMessage(
					a2a.MessageRoleAgent,
					a2a.NewTextPart("Queued preview..."),
					a2a.NewFileURLPart("https://example.com/queued.png", "image/png"),
				),
			},
		}
		workingUpdate := &a2a.TaskStatusUpdateEvent{
			TaskID:    "t-4",
			ContextID: "c-4",
			Status: a2a.TaskStatus{
				State: a2a.TaskStateWorking,
				Message: a2a.NewMessage(
					a2a.MessageRoleAgent,
					a2a.NewTextPart("Rendering preview..."),
					a2a.NewFileURLPart("https://example.com/preview.png", "image/png"),
				),
			},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: []a2a.Event{submittedUpdate, workingUpdate}}, agent.StreamingModeSSE)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 2 {
			t.Fatalf("len(events) = %d, want 2", len(events))
		}
		wantTexts := []string{"Queued preview...", "Rendering preview..."}
		wantURIs := []string{"https://example.com/queued.png", "https://example.com/preview.png"}
		for i, ev := range events {
			if ev.Content == nil || len(ev.Content.Parts) != 2 {
				t.Fatalf("events[%d].Content = %+v, want 2 parts", i, ev.Content)
			}
			p0, p1 := ev.Content.Parts[0], ev.Content.Parts[1]
			if p0.Text != wantTexts[i] || !p0.Thought {
				t.Errorf("events[%d].Parts[0] = {Text:%q, Thought:%v}, want {Text:%q, Thought:true}", i, p0.Text, p0.Thought, wantTexts[i])
			}
			if p1.FileData == nil || p1.FileData.FileURI != wantURIs[i] || !p1.Thought {
				t.Errorf("events[%d].Parts[1] = {FileData:%+v, Thought:%v}, want URI %q with Thought:true", i, p1.FileData, p1.Thought, wantURIs[i])
			}
		}
	})

	t.Run("artifact_update_last_chunk_mixed_strips_thought", func(t *testing.T) {
		au := &a2a.TaskArtifactUpdateEvent{
			TaskID:    "t-5",
			ContextID: "c-5",
			Artifact: &a2a.Artifact{
				ID:    "a-5",
				Parts: a2a.ContentParts{newThoughtTextPart("draft"), a2a.NewTextPart("final answer")},
			},
			LastChunk: true,
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: []a2a.Event{au}}, agent.StreamingModeSSE)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 || events[0].Content == nil || events[0].Content.Role != genai.RoleModel {
			t.Fatalf("events = %+v, want 1 model event", events)
		}
		parts := events[0].Content.Parts
		if len(parts) != 1 || parts[0].Text != "final answer" || parts[0].Thought {
			t.Fatalf("Content.Parts = %+v, want single non-thought part \"final answer\"", parts)
		}
	})

	t.Run("message_mixed_strips_thought_and_all_thought_preserved", func(t *testing.T) {
		mixedMsg := a2a.NewMessage(a2a.MessageRoleAgent, newThoughtTextPart("thinking"), a2a.NewTextPart("hello"))
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: mixedMsg}, agent.StreamingModeNone)
		if err != nil {
			t.Fatalf("runRemoteWithClient(mixedMsg) error = %v", err)
		}
		if len(events) != 1 || len(events[0].Content.Parts) != 1 || events[0].Content.Parts[0].Text != "hello" || events[0].Content.Parts[0].Thought {
			t.Fatalf("mixedMsg parts = %+v, want [\"hello\" (Thought:false)]", events[0].Content.Parts)
		}

		thoughtMsg := a2a.NewMessage(a2a.MessageRoleAgent, newThoughtTextPart("only thought"))
		events, err = runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: thoughtMsg}, agent.StreamingModeNone)
		if err != nil {
			t.Fatalf("runRemoteWithClient(thoughtMsg) error = %v", err)
		}
		if len(events) != 1 || len(events[0].Content.Parts) != 1 || events[0].Content.Parts[0].Text != "only thought" || !events[0].Content.Parts[0].Thought {
			t.Fatalf("thoughtMsg parts = %+v, want [\"only thought\" (Thought:true)]", events[0].Content.Parts)
		}
	})
}

// TestRemoteAgent_ADKExtensionStream_PreservesThoughtPartsAndSkipsSubmittedFallback
// verifies that truthy ADKExtensionURI metadata on an initial Task, a
// snapshot-less TaskStatusUpdateEvent, or the event itself bypasses legacy
// thought filtering and TaskStateSubmitted fallback, while falsy metadata
// values (false, "", nil, 0, empty map/slice) use the legacy path.
func TestRemoteAgent_ADKExtensionStream_PreservesThoughtPartsAndSkipsSubmittedFallback(t *testing.T) {
	t.Run("task_snapshot_latches_extension_for_artifact_update", func(t *testing.T) {
		stream := []a2a.Event{
			&a2a.Task{
				ID:        "t-ext-1",
				ContextID: "c-ext-1",
				Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
				Metadata:  map[string]any{adka2a.ADKExtensionURI: true},
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-ext-1",
				ContextID: "c-ext-1",
				Artifact: &a2a.Artifact{
					ID:    "a-ext-1",
					Parts: a2a.ContentParts{newThoughtTextPart("r1"), a2a.NewTextPart("a1")},
				},
				LastChunk: true,
			},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: stream}, agent.StreamingModeSSE)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 || events[0].Content == nil || len(events[0].Content.Parts) != 2 {
			t.Fatalf("events = %+v, want 1 event with 2 parts", events)
		}
		p0, p1 := events[0].Content.Parts[0], events[0].Content.Parts[1]
		if p0.Text != "r1" || !p0.Thought || p1.Text != "a1" || p1.Thought {
			t.Fatalf("Parts = [%+v, %+v], want [{r1, Thought:true}, {a1, Thought:false}]", p0, p1)
		}
	})

	t.Run("status_update_latches_extension_for_artifact_update", func(t *testing.T) {
		stream := []a2a.Event{
			&a2a.TaskStatusUpdateEvent{
				TaskID:    "t-ext-2",
				ContextID: "c-ext-2",
				Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
				Metadata:  map[string]any{adka2a.ADKExtensionURI: "enabled"},
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-ext-2",
				ContextID: "c-ext-2",
				Artifact: &a2a.Artifact{
					ID:    "a-ext-2",
					Parts: a2a.ContentParts{newThoughtTextPart("r2"), a2a.NewTextPart("a2")},
				},
				LastChunk: true,
			},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: stream}, agent.StreamingModeSSE)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 || events[0].Content == nil || len(events[0].Content.Parts) != 2 {
			t.Fatalf("events = %+v, want 1 event with 2 parts", events)
		}
		p0, p1 := events[0].Content.Parts[0], events[0].Content.Parts[1]
		if p0.Text != "r2" || !p0.Thought || p1.Text != "a2" || p1.Thought {
			t.Fatalf("Parts = [%+v, %+v], want [{r2, Thought:true}, {a2, Thought:false}]", p0, p1)
		}
	})

	t.Run("submitted_task_with_extension_skips_fallback", func(t *testing.T) {
		task := &a2a.Task{
			ID:        "t-ext-sub",
			ContextID: "c-ext-sub",
			Status: a2a.TaskStatus{
				State:   a2a.TaskStateSubmitted,
				Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("queued")),
			},
			Metadata: map[string]any{adka2a.ADKExtensionURI: true},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: task}, agent.StreamingModeNone)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 0 {
			t.Fatalf("len(events) = %d, want 0", len(events))
		}
	})

	t.Run("message_with_extension_preserves_thought_parts", func(t *testing.T) {
		msg := a2a.NewMessage(a2a.MessageRoleAgent, newThoughtTextPart("msg-thought"), a2a.NewTextPart("msg-answer"))
		msg.Metadata = map[string]any{adka2a.ADKExtensionURI: true}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: msg}, agent.StreamingModeNone)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 || events[0].Content == nil || len(events[0].Content.Parts) != 2 {
			t.Fatalf("events = %+v, want 1 event with 2 parts", events)
		}
		p0, p1 := events[0].Content.Parts[0], events[0].Content.Parts[1]
		if p0.Text != "msg-thought" || !p0.Thought || p1.Text != "msg-answer" || p1.Thought {
			t.Fatalf("Parts = [%+v, %+v], want [{msg-thought, Thought:true}, {msg-answer, Thought:false}]", p0, p1)
		}
	})

	t.Run("status_update_with_extension_keeps_non_text_part_non_thought", func(t *testing.T) {
		su := &a2a.TaskStatusUpdateEvent{
			TaskID:    "t-ext-su",
			ContextID: "c-ext-su",
			Status: a2a.TaskStatus{
				State: a2a.TaskStateWorking,
				Message: a2a.NewMessage(
					a2a.MessageRoleAgent,
					a2a.NewTextPart("Rendering..."),
					a2a.NewFileURLPart("https://example.com/ext.png", "image/png"),
				),
			},
			Metadata: map[string]any{adka2a.ADKExtensionURI: true},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: []a2a.Event{su}}, agent.StreamingModeSSE)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 || events[0].Content == nil || len(events[0].Content.Parts) != 2 {
			t.Fatalf("events = %+v, want 1 event with 2 parts", events)
		}
		p0, p1 := events[0].Content.Parts[0], events[0].Content.Parts[1]
		if p0.Text != "Rendering..." || !p0.Thought {
			t.Errorf("Parts[0] = {Text:%q, Thought:%v}, want {Text:%q, Thought:true}", p0.Text, p0.Thought, "Rendering...")
		}
		if p1.FileData == nil || p1.FileData.FileURI != "https://example.com/ext.png" || p1.Thought {
			t.Errorf("Parts[1] = {FileData:%+v, Thought:%v}, want URI %q with Thought:false", p1.FileData, p1.Thought, "https://example.com/ext.png")
		}
	})

	t.Run("falsy_metadata_values_use_legacy_path", func(t *testing.T) {
		falsyValues := []struct {
			name string
			val  any
		}{
			{name: "bool_false", val: false},
			{name: "empty_string", val: ""},
			{name: "nil_value", val: nil},
			{name: "float64_zero", val: float64(0)},
			{name: "empty_map", val: map[string]any{}},
			{name: "empty_slice", val: []any{}},
		}
		for _, tc := range falsyValues {
			t.Run(tc.name, func(t *testing.T) {
				task := &a2a.Task{
					ID:        "t-falsy",
					ContextID: "c-falsy",
					Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
					Artifacts: []*a2a.Artifact{{
						ID:    "a-falsy",
						Parts: a2a.ContentParts{newThoughtTextPart("r3"), a2a.NewTextPart("a3")},
					}},
					Metadata: map[string]any{adka2a.ADKExtensionURI: tc.val},
				}
				events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: task}, agent.StreamingModeNone)
				if err != nil {
					t.Fatalf("runRemoteWithClient() error = %v", err)
				}
				if len(events) != 1 || events[0].Content == nil || len(events[0].Content.Parts) != 1 {
					t.Fatalf("events = %+v, want 1 event with 1 filtered part", events)
				}
				if got := events[0].Content.Parts[0]; got.Text != "a3" || got.Thought {
					t.Errorf("part = %+v, want {Text:\"a3\", Thought:false}", got)
				}
			})
		}
	})
}

// TestRemoteAgent_ADKExtensionObjectValueSelectsADKPath verifies that the object
// value {adk_agent_executor_v2: true} under ADKExtensionURI, which an ADK
// executor writes, selects the ADK response path: thought parts survive and a
// submitted task's status message is not converted. Fails if the remote agent
// compares the value with true instead of testing its truthiness.
func TestRemoteAgent_ADKExtensionObjectValueSelectsADKPath(t *testing.T) {
	t.Run("task_snapshot_and_artifact_update", func(t *testing.T) {
		stream := []a2a.Event{
			&a2a.Task{
				ID:        "t-obj-1",
				ContextID: "c-obj-1",
				Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
				Metadata:  map[string]any{adka2a.ADKExtensionURI: map[string]any{"adk_agent_executor_v2": true}},
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-obj-1",
				ContextID: "c-obj-1",
				Artifact: &a2a.Artifact{
					ID:    "a-obj-1",
					Parts: a2a.ContentParts{newThoughtTextPart("r-obj"), a2a.NewTextPart("a-obj")},
				},
				LastChunk: true,
			},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{stream: stream}, agent.StreamingModeSSE)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 || events[0].Content == nil || len(events[0].Content.Parts) != 2 {
			t.Fatalf("events = %+v, want 1 event with 2 parts", events)
		}
		p0, p1 := events[0].Content.Parts[0], events[0].Content.Parts[1]
		if p0.Text != "r-obj" || !p0.Thought || p1.Text != "a-obj" || p1.Thought {
			t.Fatalf("Parts = [%+v, %+v], want [{r-obj, Thought:true}, {a-obj, Thought:false}]", p0, p1)
		}
	})

	t.Run("submitted_task_skips_fallback", func(t *testing.T) {
		task := &a2a.Task{
			ID:        "t-obj-sub",
			ContextID: "c-obj-sub",
			Status: a2a.TaskStatus{
				State:   a2a.TaskStateSubmitted,
				Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("queued")),
			},
			Metadata: map[string]any{adka2a.ADKExtensionURI: map[string]any{"adk_agent_executor_v2": true}},
		}
		events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: task}, agent.StreamingModeNone)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 0 {
			t.Fatalf("len(events) = %d, want 0", len(events))
		}
	})
}

// TestRemoteAgent_SubmittedTaskFallback_ConverterMetadataAndEdges verifies
// TaskStateSubmitted status-message conversion, A2APartConverter and
// AfterRequest argument preservation, Task.Metadata ignored and CustomMetadata
// task ids populated, artifact and empty-message boundaries, converter error
// propagation, and nil/typed-nil A2A event validation before reading metadata.
func TestRemoteAgent_SubmittedTaskFallback_ConverterMetadataAndEdges(t *testing.T) {
	t.Run("multipart_message_preserves_original_task_and_ignores_task_metadata", func(t *testing.T) {
		var gotConverterTaskState a2a.TaskState
		var gotAfterInterceptorTaskState a2a.TaskState

		task := &a2a.Task{
			ID:        "t-sub",
			ContextID: "c-sub",
			Status: a2a.TaskStatus{
				State:   a2a.TaskStateSubmitted,
				Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("p1"), a2a.NewTextPart("p2")),
			},
			Metadata: map[string]any{
				adka2a.ToA2AMetaKey("escalate"): true,
			},
		}
		cfg := remoteagent.A2AConfig{
			A2APartConverter: func(_ context.Context, a2aEvent a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
				if tk, ok := a2aEvent.(*a2a.Task); ok {
					gotConverterTaskState = tk.Status.State
				}
				return adka2a.ToGenAIParts([]*a2a.Part{part})
			},
			RequestInterceptors: []remoteagent.RequestInterceptor{{
				AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, a2aResp a2a.Event, resp *session.Event) (*session.Event, error) {
					if tk, ok := a2aResp.(*a2a.Task); ok {
						gotAfterInterceptorTaskState = tk.Status.State
					}
					return resp, nil
				},
			}},
		}
		events, err := runRemoteWithClient(t, cfg, &scriptedA2AClient{unaryResult: task}, agent.StreamingModeNone)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if gotConverterTaskState != a2a.TaskStateSubmitted {
			t.Errorf("gotConverterTaskState = %q, want %q", gotConverterTaskState, a2a.TaskStateSubmitted)
		}
		if gotAfterInterceptorTaskState != a2a.TaskStateSubmitted {
			t.Errorf("gotAfterInterceptorTaskState = %q, want %q", gotAfterInterceptorTaskState, a2a.TaskStateSubmitted)
		}
		if len(events) != 1 {
			t.Fatalf("len(events) = %d, want 1", len(events))
		}
		ev := events[0]
		if ev.TurnComplete || ev.Partial {
			t.Errorf("TurnComplete=%v, Partial=%v, want false, false", ev.TurnComplete, ev.Partial)
		}
		if ev.Actions.Escalate {
			t.Errorf("ev.Actions.Escalate = %v, want false", ev.Actions.Escalate)
		}
		if ev.Content == nil || ev.Content.Role != genai.RoleModel || len(ev.Content.Parts) != 2 {
			t.Fatalf("ev.Content = %+v, want role=model with 2 parts", ev.Content)
		}
		for i, wantText := range []string{"p1", "p2"} {
			p := ev.Content.Parts[i]
			if p.Text != wantText || !p.Thought || p.ThoughtSignature != nil {
				t.Errorf("Parts[%d] = {Text:%q, Thought:%v, Sig:%v}, want {Text:%q, Thought:true, Sig:nil}", i, p.Text, p.Thought, p.ThoughtSignature, wantText)
			}
		}
		if got := ev.CustomMetadata["a2a:task_id"]; got != "t-sub" {
			t.Errorf("a2a:task_id = %v, want \"t-sub\"", got)
		}
		if got := ev.CustomMetadata["a2a:context_id"]; got != "c-sub" {
			t.Errorf("a2a:context_id = %v, want \"c-sub\"", got)
		}
		if _, hasReq := ev.CustomMetadata["a2a:request"]; hasReq {
			t.Errorf("CustomMetadata has unexpected a2a:request on non-TurnComplete event: %v", ev.CustomMetadata["a2a:request"])
		}
		respMeta, _ := ev.CustomMetadata["a2a:response"].(map[string]any)
		statusMeta, _ := respMeta["status"].(map[string]any)
		if gotState := statusMeta["state"]; gotState != "TASK_STATE_SUBMITTED" {
			t.Errorf("a2a:response.status.state = %v, want \"TASK_STATE_SUBMITTED\"", gotState)
		}
	})

	t.Run("dropped_artifact_parts_do_not_fallback_to_status_message", func(t *testing.T) {
		task := &a2a.Task{
			ID:        "t-art",
			ContextID: "c-art",
			Artifacts: []*a2a.Artifact{{
				ID:    "a-1",
				Parts: a2a.ContentParts{a2a.NewTextPart("artifact text")},
			}},
			Status: a2a.TaskStatus{
				State:   a2a.TaskStateSubmitted,
				Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("status fallback")),
			},
		}
		cfg := remoteagent.A2AConfig{
			A2APartConverter: func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
				if part.Text() == "artifact text" {
					return nil, nil
				}
				return adka2a.ToGenAIParts([]*a2a.Part{part})
			},
		}
		events, err := runRemoteWithClient(t, cfg, &scriptedA2AClient{unaryResult: task}, agent.StreamingModeNone)
		if err != nil {
			t.Fatalf("runRemoteWithClient() error = %v", err)
		}
		if len(events) != 1 {
			t.Fatalf("len(events) = %d, want 1", len(events))
		}
		if c := events[0].Content; c == nil || c.Role != genai.RoleModel || len(c.Parts) != 0 {
			t.Errorf("events[0].Content = %+v, want role=model with no parts", c)
		}
	})

	t.Run("nil_or_empty_or_dropped_status_message_yields_one_event", func(t *testing.T) {
		nilMsgTask := &a2a.Task{
			ID:     "t-nil",
			Status: a2a.TaskStatus{State: a2a.TaskStateSubmitted},
		}
		if events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: nilMsgTask}, agent.StreamingModeNone); err != nil || len(events) != 1 || events[0].Content != nil {
			t.Fatalf("nilMsgTask: events=%+v, err=%v, want one event without content, nil", events, err)
		}

		emptyMsgTask := &a2a.Task{
			ID:     "t-empty",
			Status: a2a.TaskStatus{State: a2a.TaskStateSubmitted, Message: &a2a.Message{Role: a2a.MessageRoleAgent}},
		}
		if events, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: emptyMsgTask}, agent.StreamingModeNone); err != nil || len(events) != 1 || events[0].Content != nil {
			t.Fatalf("emptyMsgTask: events=%+v, err=%v, want one event without content, nil", events, err)
		}

		droppedMsgTask := &a2a.Task{
			ID:     "t-drop",
			Status: a2a.TaskStatus{State: a2a.TaskStateSubmitted, Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("dropped"))},
		}
		dropCfg := remoteagent.A2AConfig{
			A2APartConverter: func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) {
				return nil, nil
			},
		}
		if events, err := runRemoteWithClient(t, dropCfg, &scriptedA2AClient{unaryResult: droppedMsgTask}, agent.StreamingModeNone); err != nil || len(events) != 1 || events[0].Content == nil || events[0].Content.Role != genai.RoleModel || len(events[0].Content.Parts) != 0 {
			t.Fatalf("droppedMsgTask: events=%+v, err=%v, want one event with role=model and no parts, nil", events, err)
		}
	})

	t.Run("part_converter_error_returns_wrapped_error", func(t *testing.T) {
		errPartBoom := errors.New("part converter boom")
		task := &a2a.Task{
			ID:        "t-err",
			ContextID: "c-err",
			Status: a2a.TaskStatus{
				State:   a2a.TaskStateSubmitted,
				Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("fail me")),
			},
		}
		cfg := remoteagent.A2AConfig{
			A2APartConverter: func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) {
				return nil, errPartBoom
			},
		}
		events, err := runRemoteWithClient(t, cfg, &scriptedA2AClient{unaryResult: task}, agent.StreamingModeNone)
		if !errors.Is(err, errPartBoom) {
			t.Fatalf("err = %v, want errors.Is(..., errPartBoom)", err)
		}
		if len(events) != 0 {
			t.Fatalf("len(events) = %d, want 0", len(events))
		}
	})

	t.Run("nil_and_typed_nil_a2a_events_return_error_without_panic", func(t *testing.T) {
		_, err := runRemoteWithClient(t, remoteagent.A2AConfig{}, &scriptedA2AClient{unaryResult: nil}, agent.StreamingModeNone)
		if err == nil || !strings.Contains(err.Error(), "failed to convert a2aEvent") {
			t.Fatalf("untyped nil: err = %v, want failed to convert a2aEvent", err)
		}

		typedNilCases := []struct {
			name string
			ev   a2a.Event
		}{
			{name: "typed_nil_task", ev: (*a2a.Task)(nil)},
			{name: "typed_nil_status_update", ev: (*a2a.TaskStatusUpdateEvent)(nil)},
		}
		for _, tc := range typedNilCases {
			t.Run(tc.name, func(t *testing.T) {
				client := &scriptedA2AClient{
					stream: []a2a.Event{
						tc.ev,
						a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("trailing")),
					},
				}
				rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
					Name: "remote_peer",
					AgentCard: &a2a.AgentCard{
						Name:         "remote_peer",
						Capabilities: a2a.AgentCapabilities{Streaming: true},
					},
					ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
						return client, nil
					},
				})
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
				var gotErr error
				for _, runErr := range r.Run(t.Context(), "user", "s1", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
					if runErr != nil {
						gotErr = runErr
						continue
					}
					break
				}
				if gotErr == nil || !strings.Contains(gotErr.Error(), "failed to convert a2aEvent") {
					t.Fatalf("%s: gotErr = %v, want failed to convert a2aEvent", tc.name, gotErr)
				}
			})
		}
	})
}
