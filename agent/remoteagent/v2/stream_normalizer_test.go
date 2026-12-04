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
	"iter"
	"slices"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/session"
)

func TestRemoteAgent_StreamNormalizer_SnapshotAccumulationAndConcurrency(t *testing.T) {
	const agentName = "remote_stream_peer"

	t.Run("accumulates_artifacts_history_thought_updates_and_preserves_overrides", func(t *testing.T) {
		var rawTypes []string
		var beforeOverrideHadResponse []bool

		streamEvents := []a2a.Event{
			&a2a.Task{
				ID:        "t-1",
				ContextID: "c-1",
				Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-1",
				ContextID: "c-1",
				Append:    false,
				LastChunk: false,
				Artifact: &a2a.Artifact{
					ID:    "a1",
					Parts: a2a.ContentParts{a2a.NewTextPart("Hel")},
				},
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-1",
				ContextID: "c-1",
				Append:    true,
				LastChunk: true,
				Artifact: &a2a.Artifact{
					ID:    "a1",
					Parts: a2a.ContentParts{a2a.NewTextPart("lo")},
				},
			},
			&a2a.TaskStatusUpdateEvent{
				TaskID:    "t-1",
				ContextID: "c-1",
				Status: a2a.TaskStatus{
					State: a2a.TaskStateWorking,
					Message: &a2a.Message{
						ID:    "m-work",
						Role:  a2a.MessageRoleAgent,
						Parts: a2a.ContentParts{a2a.NewTextPart("thinking")},
					},
				},
			},
			&a2a.Task{
				ID:        "t-1",
				ContextID: "c-1",
				Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
			},
			&a2a.TaskStatusUpdateEvent{
				TaskID:    "t-1",
				ContextID: "c-1",
				Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: nil},
			},
		}

		client := &recordingA2AClient{
			stream: func(context.Context, *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
				return func(yield func(a2a.Event, error) bool) {
					for _, ev := range streamEvents {
						if !yield(ev, nil) {
							return
						}
					}
				}
			},
		}

		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return client, nil
			},
			RequestInterceptors: []remoteagent.RequestInterceptor{
				{
					AfterRequest: func(_ agent.Context, _ *a2a.SendMessageRequest, a2aResp a2a.Event, resp *session.Event) (*session.Event, error) {
						rawTypes = append(rawTypes, fmt.Sprintf("%T", a2aResp))
						beforeOverrideHadResponse = append(beforeOverrideHadResponse, a2aResp == nil || resp.CustomMetadata["a2a:response"] != nil)
						if resp.CustomMetadata == nil {
							resp.CustomMetadata = map[string]any{}
						}
						resp.CustomMetadata["a2a:task_id"] = "caller-task"
						resp.CustomMetadata["a2a:context_id"] = "caller-context"
						return resp, nil
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		_, sess := buildTestSession(t, "app", "u1", "s1", makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("hi")))
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     rem,
			Session:   sess,
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		var gotEvents []*session.Event
		for ev, runErr := range rem.Run(ictx) {
			if runErr != nil {
				t.Fatalf("rem.Run() error = %v", runErr)
			}
			gotEvents = append(gotEvents, ev)
		}

		// Emitted events:
		// 0: content-less snapshot of the first working Task
		// 1: partial chunk "Hel" (from ArtifactUpdate 1)
		// 2: chunk "lo" (from ArtifactUpdate 2, the last chunk, so not partial)
		// 3: non-partial reassembled "Hello" (a2aResp == nil)
		// 4: working StatusUpdate "thinking" (Thought: true)
		// 5: content-less snapshot of the bare working Task
		// 6: final completed StatusUpdate (TurnComplete: true, Content: nil)
		if len(gotEvents) != 7 {
			t.Fatalf("len(gotEvents) = %d, want 7", len(gotEvents))
		}
		wantRawTypes := []string{
			"*a2a.Task",
			"*a2a.TaskArtifactUpdateEvent",
			"*a2a.TaskArtifactUpdateEvent",
			"<nil>",
			"*a2a.TaskStatusUpdateEvent",
			"*a2a.Task",
			"*a2a.TaskStatusUpdateEvent",
		}
		if !slices.Equal(rawTypes, wantRawTypes) {
			t.Errorf("AfterRequest raw types = %v, want %v", rawTypes, wantRawTypes)
		}
		for i, ok := range beforeOverrideHadResponse {
			if !ok {
				t.Errorf("event[%d] lacked a2a:response before AfterRequest", i)
			}
		}

		// Check snapshot isolation: event 1 had "Hel", event 2 had "Hello", and
		// event 1 was not mutated when event 2 appended "lo".
		ev1Resp, _ := gotEvents[1].CustomMetadata["a2a:response"].(map[string]any)
		ev1Arts, _ := ev1Resp["artifacts"].([]any)
		if len(ev1Arts) != 1 {
			t.Fatalf("ev[1] a2a:response.artifacts = %#v, want 1 artifact", ev1Resp["artifacts"])
		}
		ev1Art0, _ := ev1Arts[0].(map[string]any)
		ev1Parts, _ := ev1Art0["parts"].([]any)
		ev1Part0, _ := ev1Parts[0].(map[string]any)
		if ev1Part0["text"] != "Hel" {
			t.Errorf("ev[1] artifact text = %v, want \"Hel\" (snapshot must be deep-cloned)", ev1Part0["text"])
		}

		ev2Resp, _ := gotEvents[2].CustomMetadata["a2a:response"].(map[string]any)
		ev2Arts, _ := ev2Resp["artifacts"].([]any)
		if len(ev2Arts) != 1 {
			t.Fatalf("ev[2] a2a:response.artifacts = %#v, want 1 artifact", ev2Resp["artifacts"])
		}
		ev2Art0, _ := ev2Arts[0].(map[string]any)
		ev2Parts, _ := ev2Art0["parts"].([]any)
		if len(ev2Parts) != 2 {
			t.Fatalf("ev[2] artifact parts len = %d, want 2 appended parts", len(ev2Parts))
		}
		ev2Part0, _ := ev2Parts[0].(map[string]any)
		ev2Part1, _ := ev2Parts[1].(map[string]any)
		if fmt.Sprintf("%v%v", ev2Part0["text"], ev2Part1["text"]) != "Hello" {
			t.Errorf("ev[2] artifact concatenated text = %q, want \"Hello\"", fmt.Sprintf("%v%v", ev2Part0["text"], ev2Part1["text"]))
		}

		// Working status update text part is marked Thought: true when !isADKExt.
		if gotEvents[4].Content == nil || len(gotEvents[4].Content.Parts) != 1 || !gotEvents[4].Content.Parts[0].Thought || gotEvents[4].Content.Parts[0].Text != "thinking" {
			t.Errorf("ev[4] = %+v, want Thought=true text \"thinking\"", gotEvents[4].Content)
		}

		// Final completed StatusUpdate retains earlier artifacts ("Hello") even
		// after the mid-stream bare Task(working, artifacts:nil), records "thinking"
		// in history (without appending nil status message), and preserves caller
		// overrides on a2a:task_id and a2a:context_id alongside a2a:response.id.
		finalEv := gotEvents[6]
		if finalEv.CustomMetadata["a2a:task_id"] != "caller-task" || finalEv.CustomMetadata["a2a:context_id"] != "caller-context" {
			t.Errorf("final CustomMetadata task/context overrides = (%v, %v), want (\"caller-task\", \"caller-context\")",
				finalEv.CustomMetadata["a2a:task_id"], finalEv.CustomMetadata["a2a:context_id"])
		}
		finalResp, _ := finalEv.CustomMetadata["a2a:response"].(map[string]any)
		if finalResp["id"] != "t-1" {
			t.Errorf("final a2a:response.id = %v, want \"t-1\"", finalResp["id"])
		}
		finalArts, _ := finalResp["artifacts"].([]any)
		if len(finalArts) != 1 {
			t.Fatalf("final a2a:response.artifacts = %#v, want 1 carried-over artifact", finalResp["artifacts"])
		}
		finalArt0, _ := finalArts[0].(map[string]any)
		finalParts, _ := finalArt0["parts"].([]any)
		var finalCombined string
		for _, rawP := range finalParts {
			pm, _ := rawP.(map[string]any)
			s, _ := pm["text"].(string)
			finalCombined += s
		}
		if finalCombined != "Hello" {
			t.Errorf("final artifact text = %q, want \"Hello\"", finalCombined)
		}
		history, _ := finalResp["history"].([]any)
		if len(history) != 1 {
			t.Fatalf("final a2a:response.history len = %d, want 1 (nil status message must not be appended)", len(history))
		}
	})

	t.Run("final_task_item_uses_incoming_payload_snapshot_without_duplicating_artifacts", func(t *testing.T) {
		streamEvents := []a2a.Event{
			&a2a.Task{
				ID:        "t-2",
				ContextID: "c-2",
				Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
			},
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-2",
				ContextID: "c-2",
				Append:    false,
				LastChunk: true,
				Artifact: &a2a.Artifact{
					ID:    "a1",
					Parts: a2a.ContentParts{a2a.NewTextPart("Hello")},
				},
			},
			&a2a.Task{
				ID:        "t-2",
				ContextID: "c-2",
				Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
				Artifacts: nil,
			},
		}

		client := &recordingA2AClient{
			stream: func(context.Context, *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
				return func(yield func(a2a.Event, error) bool) {
					for _, ev := range streamEvents {
						if !yield(ev, nil) {
							return
						}
					}
				}
			},
		}

		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return client, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		_, sess := buildTestSession(t, "app", "u1", "s1", makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("hi")))
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     rem,
			Session:   sess,
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		var gotEvents []*session.Event
		var helloCount int
		for ev, runErr := range rem.Run(ictx) {
			if runErr != nil {
				t.Fatalf("rem.Run() error = %v", runErr)
			}
			if ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p != nil && p.Text == "Hello" {
						helloCount++
					}
				}
			}
			gotEvents = append(gotEvents, ev)
		}

		if helloCount != 1 {
			t.Errorf("helloCount = %d, want 1 (final bare Task must not re-emit streamed artifacts)", helloCount)
		}
		if len(gotEvents) != 3 {
			t.Fatalf("len(gotEvents) = %d, want 3", len(gotEvents))
		}
		taskResp, _ := gotEvents[2].CustomMetadata["a2a:response"].(map[string]any)
		if taskResp["id"] != "t-2" {
			t.Errorf("final Task a2a:response.id = %v, want \"t-2\"", taskResp["id"])
		}
		if arts, hasArts := taskResp["artifacts"]; hasArts && arts != nil {
			t.Errorf("final Task a2a:response.artifacts = %#v, want omitted/empty for incoming payload snapshot", arts)
		}
	})

	t.Run("concurrent_runs_on_shared_agent_have_isolated_snapshots", func(t *testing.T) {
		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return &recordingA2AClient{
					stream: func(_ context.Context, req *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
						tag := req.Message.Parts[0].Text()
						tid := a2a.TaskID("task-" + tag)
						cid := "ctx-" + tag
						return func(yield func(a2a.Event, error) bool) {
							if !yield(&a2a.Task{ID: tid, ContextID: cid, Status: a2a.TaskStatus{State: a2a.TaskStateWorking}}, nil) {
								return
							}
							if !yield(&a2a.TaskArtifactUpdateEvent{
								TaskID:    tid,
								ContextID: cid,
								LastChunk: true,
								Artifact:  &a2a.Artifact{ID: a2a.ArtifactID("art-" + tag), Parts: a2a.ContentParts{a2a.NewTextPart("val-" + tag)}},
							}, nil) {
								return
							}
							yield(&a2a.TaskStatusUpdateEvent{
								TaskID:    tid,
								ContextID: cid,
								Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
							}, nil)
						}
					},
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		const workers = 8
		errs := make(chan error, workers)
		var wg sync.WaitGroup
		for i := range workers {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				tag := fmt.Sprintf("w%d", idx)
				_, sess := buildTestSession(t, "app", "u1", "s-"+tag, makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText(tag)))
				ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
					Agent:     rem,
					Session:   sess,
					RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
				})
				var evs []*session.Event
				for ev, runErr := range rem.Run(ictx) {
					if runErr != nil {
						errs <- runErr
						return
					}
					evs = append(evs, ev)
				}
				if len(evs) != 3 {
					errs <- fmt.Errorf("worker %s got %d events, want 3", tag, len(evs))
					return
				}
				respMeta, _ := evs[2].CustomMetadata["a2a:response"].(map[string]any)
				if respMeta["id"] != "task-"+tag {
					errs <- fmt.Errorf("worker %s got a2a:response.id = %v, want %q", tag, respMeta["id"], "task-"+tag)
					return
				}
				arts, _ := respMeta["artifacts"].([]any)
				if len(arts) != 1 {
					errs <- fmt.Errorf("worker %s got %d artifacts, want 1", tag, len(arts))
					return
				}
			}(i)
		}
		wg.Wait()
		close(errs)
		for e := range errs {
			t.Error(e)
		}
	})

	t.Run("initial_task_artifact_is_deep_cloned_on_append_update", func(t *testing.T) {
		initialArt := &a2a.Artifact{
			ID:       "a1",
			Metadata: map[string]any{"k": "v1"},
			Parts:    a2a.ContentParts{a2a.NewTextPart("Hel")},
		}
		initialTask := &a2a.Task{
			ID:        "t-clone",
			ContextID: "c-clone",
			Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
			Artifacts: []*a2a.Artifact{initialArt},
		}
		streamEvents := []a2a.Event{
			initialTask,
			&a2a.TaskArtifactUpdateEvent{
				TaskID:    "t-clone",
				ContextID: "c-clone",
				Append:    true,
				LastChunk: true,
				Artifact: &a2a.Artifact{
					ID:       "a1",
					Metadata: map[string]any{"k": "v2"},
					Parts:    a2a.ContentParts{a2a.NewTextPart("lo")},
				},
			},
			&a2a.TaskStatusUpdateEvent{
				TaskID:    "t-clone",
				ContextID: "c-clone",
				Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
			},
		}

		client := &recordingA2AClient{
			stream: func(context.Context, *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
				return func(yield func(a2a.Event, error) bool) {
					for _, ev := range streamEvents {
						if !yield(ev, nil) {
							return
						}
					}
				}
			},
		}

		rem, err := remoteagent.NewA2A(remoteagent.A2AConfig{
			Name:      agentName,
			AgentCard: testStaticCard(agentName),
			ClientProvider: func(context.Context, *a2a.AgentCard) (remoteagent.A2AClient, error) {
				return client, nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		_, sess := buildTestSession(t, "app", "u1", "s1", makeSessionEvent("user", "", genai.RoleUser, genai.NewPartFromText("hi")))
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     rem,
			Session:   sess,
			RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		})
		var gotEvents []*session.Event
		for ev, runErr := range rem.Run(ictx) {
			if runErr != nil {
				t.Fatalf("rem.Run() error = %v", runErr)
			}
			gotEvents = append(gotEvents, ev)
		}

		if len(initialArt.Parts) != 1 || initialArt.Parts[0].Text() != "Hel" {
			t.Errorf("caller input initialArt.Parts mutated to %+v, want single part \"Hel\"", initialArt.Parts)
		}
		if initialArt.Metadata["k"] != "v1" {
			t.Errorf("caller input initialArt.Metadata[\"k\"] = %v, want \"v1\"", initialArt.Metadata["k"])
		}
		if len(gotEvents) == 0 {
			t.Fatal("got 0 events, want at least 1 final event")
		}
		finalResp, _ := gotEvents[len(gotEvents)-1].CustomMetadata["a2a:response"].(map[string]any)
		finalArts, _ := finalResp["artifacts"].([]any)
		if len(finalArts) != 1 {
			t.Fatalf("final a2a:response.artifacts = %#v, want 1 artifact", finalResp["artifacts"])
		}
		finalArt0, _ := finalArts[0].(map[string]any)
		finalMeta, _ := finalArt0["metadata"].(map[string]any)
		if finalMeta["k"] != "v2" {
			t.Errorf("final artifact metadata[\"k\"] = %v, want \"v2\"", finalMeta["k"])
		}
		finalParts, _ := finalArt0["parts"].([]any)
		if len(finalParts) != 2 {
			t.Errorf("final artifact parts len = %d, want 2", len(finalParts))
		}
	})
}
