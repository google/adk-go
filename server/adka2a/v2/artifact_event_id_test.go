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

package adka2a_test

import (
	"context"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/platform"
	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

const (
	wantInv1Art1ID = "aaad57e8-324a-5714-bde1-87455d850c18"
	wantInv1Art2ID = "95650ed4-a6c4-5f53-bdb2-4a078deed36f"
	wantInv2Art1ID = "654cb03e-6682-54fd-aefc-46b0a51b78a5"
)

// emptyInvocationIDContext wraps an InvocationContext and reports an empty
// invocation ID to exercise the empty-invocation-ID fallback path.
type emptyInvocationIDContext struct {
	agent.InvocationContext
}

func (emptyInvocationIDContext) InvocationID() string { return "" }

func artifactIDTestContext(t *testing.T, ctx context.Context, invID string) agent.InvocationContext {
	t.Helper()
	agnt, err := agent.New(agent.Config{Name: "remote"})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	return icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		InvocationID: invID,
		Branch:       "main",
		Agent:        agnt,
	})
}

func sequenceUUIDProvider(t *testing.T, ids ...string) func() string {
	t.Helper()
	var mu sync.Mutex
	idx := 0
	return func() string {
		mu.Lock()
		defer mu.Unlock()
		if idx >= len(ids) {
			t.Fatalf("UUID provider exhausted after %d calls", len(ids))
		}
		id := ids[idx]
		idx++
		return id
	}
}

func textArtifactUpdate(artifactID a2a.ArtifactID, appendFlag, lastChunk bool, text string) *a2a.TaskArtifactUpdateEvent {
	return &a2a.TaskArtifactUpdateEvent{
		TaskID:    "t-1",
		ContextID: "c-1",
		Append:    appendFlag,
		LastChunk: lastChunk,
		Artifact: &a2a.Artifact{
			ID:    artifactID,
			Parts: a2a.ContentParts{a2a.NewTextPart(text)},
		},
	}
}

// Fails if: artifactUpdateToEvent omits the deterministic UUIDv5 stamp, uses a
// wrong UUID namespace, hash version, or key delimiter, drops Partial flags, or
// stamps non-artifact A2A event types.
func TestToSessionEventWithParts_ArtifactUpdateDeterministicID(t *testing.T) {
	t.Run("shared_id_across_chunks_and_variants", func(t *testing.T) {
		ctxWithProv := platform.WithUUIDProvider(t.Context(), func() string { return "provider-uuid" })
		inv1Ctx := artifactIDTestContext(t, ctxWithProv, "inv-1")
		inv2Ctx := artifactIDTestContext(t, ctxWithProv, "inv-2")

		partialMetaUpdate := textArtifactUpdate("art-1", false, false, "chunk")
		partialMetaUpdate.Metadata = map[string]any{"adk_partial": true}

		actionOnlyUpdate := &a2a.TaskArtifactUpdateEvent{
			TaskID:    "t-1",
			ContextID: "c-1",
			LastChunk: true,
			Artifact: &a2a.Artifact{
				ID:       "art-1",
				Metadata: map[string]any{"adk_escalate": true},
			},
		}

		tests := []struct {
			name         string
			ctx          agent.InvocationContext
			update       *a2a.TaskArtifactUpdateEvent
			author       string
			wantID       string
			wantPartial  bool
			wantEscalate bool
		}{
			{
				name:        "first_chunk_append_false_last_false",
				ctx:         inv1Ctx,
				update:      textArtifactUpdate("art-1", false, false, "Hello, "),
				wantID:      wantInv1Art1ID,
				wantPartial: true,
			},
			{
				name:        "middle_chunk_append_true_last_false",
				ctx:         inv1Ctx,
				update:      textArtifactUpdate("art-1", true, false, "world!"),
				wantID:      wantInv1Art1ID,
				wantPartial: true,
			},
			{
				name:        "closing_chunk_append_false_last_true",
				ctx:         inv1Ctx,
				update:      textArtifactUpdate("art-1", false, true, "Hello, world!"),
				wantID:      wantInv1Art1ID,
				wantPartial: false,
			},
			{
				name:        "appending_last_chunk_append_true_last_true",
				ctx:         inv1Ctx,
				update:      textArtifactUpdate("art-1", true, true, "!"),
				wantID:      wantInv1Art1ID,
				wantPartial: true,
			},
			{
				name:        "explicit_partial_metadata_non_last",
				ctx:         inv1Ctx,
				update:      partialMetaUpdate,
				wantID:      wantInv1Art1ID,
				wantPartial: true,
			},
			{
				name:         "action_only_artifact_update",
				ctx:          inv1Ctx,
				update:       actionOnlyUpdate,
				wantID:       wantInv1Art1ID,
				wantPartial:  false,
				wantEscalate: true,
			},
			{
				name:        "authored_by_wrapper",
				ctx:         inv1Ctx,
				update:      textArtifactUpdate("art-1", false, true, "authored"),
				author:      "custom_author",
				wantID:      wantInv1Art1ID,
				wantPartial: false,
			},
			{
				name:        "different_artifact_same_invocation",
				ctx:         inv1Ctx,
				update:      textArtifactUpdate("art-2", false, true, "other"),
				wantID:      wantInv1Art2ID,
				wantPartial: false,
			},
			{
				name:        "same_artifact_different_invocation",
				ctx:         inv2Ctx,
				update:      textArtifactUpdate("art-1", false, true, "next"),
				wantID:      wantInv2Art1ID,
				wantPartial: false,
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var (
					ev  *session.Event
					err error
				)
				if tc.author != "" {
					ev, err = adka2a.ToSessionEventAuthoredBy(tc.ctx, tc.update, tc.author, nil)
				} else {
					ev, err = adka2a.ToSessionEventWithParts(tc.ctx, tc.update, nil)
				}
				if err != nil {
					t.Fatalf("conversion error = %v, want nil", err)
				}
				if ev == nil {
					t.Fatalf("conversion returned nil event, want non-nil")
				}
				if ev.ID != tc.wantID {
					t.Errorf("Event.ID = %q, want %q", ev.ID, tc.wantID)
				}
				if ev.Partial != tc.wantPartial {
					t.Errorf("Event.Partial = %v, want %v", ev.Partial, tc.wantPartial)
				}
				if tc.wantEscalate && !ev.Actions.Escalate {
					t.Errorf("Event.Actions.Escalate = false, want true")
				}
				if tc.author != "" && ev.Author != tc.author {
					t.Errorf("Event.Author = %q, want %q", ev.Author, tc.author)
				}
			})
		}
	})

	t.Run("non_artifact_events_use_uuid_provider", func(t *testing.T) {
		ctxWithProv := platform.WithUUIDProvider(t.Context(), sequenceUUIDProvider(t, "prov-1", "prov-2", "prov-3"))
		invCtx := artifactIDTestContext(t, ctxWithProv, "inv-1")

		inputs := []struct {
			name   string
			event  a2a.Event
			wantID string
		}{
			{
				name:   "message",
				event:  &a2a.Message{ID: "m-1", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("hi")}},
				wantID: "prov-1",
			},
			{
				name: "task_with_artifact",
				event: &a2a.Task{
					ID:        "t-1",
					ContextID: "c-1",
					Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
					Artifacts: []*a2a.Artifact{{ID: "art-1", Parts: a2a.ContentParts{a2a.NewTextPart("done")}}},
				},
				wantID: "prov-2",
			},
			{
				name: "status_update",
				event: &a2a.TaskStatusUpdateEvent{
					TaskID:    "t-1",
					ContextID: "c-1",
					Status: a2a.TaskStatus{
						State:   a2a.TaskStateCompleted,
						Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("ok")),
					},
				},
				wantID: "prov-3",
			},
		}

		for _, tc := range inputs {
			ev, err := adka2a.ToSessionEventWithParts(invCtx, tc.event, nil)
			if err != nil {
				t.Fatalf("%s: ToSessionEventWithParts() error = %v", tc.name, err)
			}
			if ev == nil {
				t.Fatalf("%s: ToSessionEventWithParts() = nil, want event", tc.name)
			}
			if ev.ID != tc.wantID {
				t.Errorf("%s: Event.ID = %q, want %q", tc.name, ev.ID, tc.wantID)
			}
		}
	})

	t.Run("partial_reset_update_dropped", func(t *testing.T) {
		invCtx := artifactIDTestContext(t, t.Context(), "inv-1")
		reset := textArtifactUpdate("art-1", false, true, "")
		reset.Metadata = map[string]any{"adk_partial": true}
		ev, err := adka2a.ToSessionEventWithParts(invCtx, reset, nil)
		if err != nil {
			t.Fatalf("ToSessionEventWithParts() error = %v, want nil", err)
		}
		if ev != nil {
			t.Errorf("ToSessionEventWithParts() = %+v, want nil", ev)
		}
	})
}

// Fails if: legacyArtifactUpdateResponse omits the deterministic UUIDv5 stamp,
// alters the UUIDv5 derivation, or stamps non-artifact legacy response items.
func TestLegacyResponseToSessionEvent_ArtifactUpdateDeterministicID(t *testing.T) {
	t.Run("shared_id_across_chunks_and_scopes", func(t *testing.T) {
		ctxWithProv := platform.WithUUIDProvider(t.Context(), func() string { return "legacy-provider-uuid" })
		inv1Ctx := artifactIDTestContext(t, ctxWithProv, "inv-1")
		inv2Ctx := artifactIDTestContext(t, ctxWithProv, "inv-2")

		tests := []struct {
			name        string
			ctx         agent.InvocationContext
			update      *a2a.TaskArtifactUpdateEvent
			wantID      string
			wantPartial bool
		}{
			{
				name:        "first_chunk_append_false_last_false",
				ctx:         inv1Ctx,
				update:      textArtifactUpdate("art-1", false, false, "Hello, "),
				wantID:      wantInv1Art1ID,
				wantPartial: true,
			},
			{
				name:        "appending_last_chunk_append_true_last_true",
				ctx:         inv1Ctx,
				update:      textArtifactUpdate("art-1", true, true, "world!"),
				wantID:      wantInv1Art1ID,
				wantPartial: false,
			},
			{
				name:        "closing_chunk_append_false_last_true",
				ctx:         inv1Ctx,
				update:      textArtifactUpdate("art-1", false, true, "Hello, world!"),
				wantID:      wantInv1Art1ID,
				wantPartial: false,
			},
			{
				name:        "different_artifact_same_invocation",
				ctx:         inv1Ctx,
				update:      textArtifactUpdate("art-2", false, true, "other"),
				wantID:      wantInv1Art2ID,
				wantPartial: false,
			},
			{
				name:        "same_artifact_different_invocation",
				ctx:         inv2Ctx,
				update:      textArtifactUpdate("art-1", false, true, "next"),
				wantID:      wantInv2Art1ID,
				wantPartial: false,
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				ev, err := adka2a.LegacyResponseToSessionEvent(tc.ctx, tc.update, nil)
				if err != nil {
					t.Fatalf("LegacyResponseToSessionEvent() error = %v", err)
				}
				if ev == nil {
					t.Fatalf("LegacyResponseToSessionEvent() = nil, want non-nil")
				}
				if ev.ID != tc.wantID {
					t.Errorf("Event.ID = %q, want %q", ev.ID, tc.wantID)
				}
				if ev.Partial != tc.wantPartial {
					t.Errorf("Event.Partial = %v, want %v", ev.Partial, tc.wantPartial)
				}
			})
		}
	})

	t.Run("non_artifact_items_use_uuid_provider", func(t *testing.T) {
		ctxWithProv := platform.WithUUIDProvider(t.Context(), sequenceUUIDProvider(t, "legprov-1", "legprov-2", "legprov-3"))
		invCtx := artifactIDTestContext(t, ctxWithProv, "inv-1")

		inputs := []struct {
			name   string
			item   a2a.Event
			wantID string
		}{
			{
				name:   "message",
				item:   &a2a.Message{ID: "m-1", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("hi")}},
				wantID: "legprov-1",
			},
			{
				name: "task_with_artifact",
				item: &a2a.Task{
					ID:        "t-1",
					ContextID: "c-1",
					Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
					Artifacts: []*a2a.Artifact{{ID: "art-1", Parts: a2a.ContentParts{a2a.NewTextPart("done")}}},
				},
				wantID: "legprov-2",
			},
			{
				name: "status_update",
				item: &a2a.TaskStatusUpdateEvent{
					TaskID:    "t-1",
					ContextID: "c-1",
					Status: a2a.TaskStatus{
						State:   a2a.TaskStateCompleted,
						Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("ok")),
					},
				},
				wantID: "legprov-3",
			},
		}

		for _, tc := range inputs {
			ev, err := adka2a.LegacyResponseToSessionEvent(invCtx, tc.item, nil)
			if err != nil {
				t.Fatalf("%s: LegacyResponseToSessionEvent() error = %v", tc.name, err)
			}
			if ev == nil {
				t.Fatalf("%s: LegacyResponseToSessionEvent() = nil, want event", tc.name)
			}
			if ev.ID != tc.wantID {
				t.Errorf("%s: Event.ID = %q, want %q", tc.name, ev.ID, tc.wantID)
			}
		}
	})
}

// Fails if: any guard in artifactEventID (empty artifactID, empty InvocationID,
// or nil ctx) is dropped, or an empty return clobbers the fresh Event.ID.
func TestArtifactUpdateEventID_FallbackToFreshUUID(t *testing.T) {
	converters := []struct {
		name string
		fn   func(agent.InvocationContext, a2a.Event) (*session.Event, error)
	}{
		{
			name: "extension",
			fn: func(ctx agent.InvocationContext, ev a2a.Event) (*session.Event, error) {
				return adka2a.ToSessionEventWithParts(ctx, ev, nil)
			},
		},
		{
			name: "legacy",
			fn: func(ctx agent.InvocationContext, ev a2a.Event) (*session.Event, error) {
				return adka2a.LegacyResponseToSessionEvent(ctx, ev, nil)
			},
		},
	}

	for _, conv := range converters {
		t.Run(conv.name, func(t *testing.T) {
			t.Run("empty_artifact_id", func(t *testing.T) {
				ctxWithProv := platform.WithUUIDProvider(t.Context(), sequenceUUIDProvider(t, "fresh-art-1", "fresh-art-2"))
				invCtx := artifactIDTestContext(t, ctxWithProv, "inv-1")
				update := textArtifactUpdate("", false, true, "hello")

				ev1, err := conv.fn(invCtx, update)
				if err != nil {
					t.Fatalf("first call error = %v", err)
				}
				ev2, err := conv.fn(invCtx, update)
				if err != nil {
					t.Fatalf("second call error = %v", err)
				}
				if ev1.ID != "fresh-art-1" || ev2.ID != "fresh-art-2" {
					t.Errorf("got IDs (%q, %q), want (\"fresh-art-1\", \"fresh-art-2\")", ev1.ID, ev2.ID)
				}
			})

			t.Run("empty_invocation_id", func(t *testing.T) {
				ctxWithProv := platform.WithUUIDProvider(t.Context(), sequenceUUIDProvider(t, "fresh-inv-1", "fresh-inv-2"))
				invCtx := emptyInvocationIDContext{InvocationContext: artifactIDTestContext(t, ctxWithProv, "inv-1")}
				update := textArtifactUpdate("art-1", false, true, "hello")

				ev1, err := conv.fn(invCtx, update)
				if err != nil {
					t.Fatalf("first call error = %v", err)
				}
				ev2, err := conv.fn(invCtx, update)
				if err != nil {
					t.Fatalf("second call error = %v", err)
				}
				if ev1.ID != "fresh-inv-1" || ev2.ID != "fresh-inv-2" {
					t.Errorf("got IDs (%q, %q), want (\"fresh-inv-1\", \"fresh-inv-2\")", ev1.ID, ev2.ID)
				}
			})

			t.Run("nil_context", func(t *testing.T) {
				update := textArtifactUpdate("art-1", false, true, "hello")

				ev1, err := conv.fn(nil, update)
				if err != nil {
					t.Fatalf("first call error = %v", err)
				}
				ev2, err := conv.fn(nil, update)
				if err != nil {
					t.Fatalf("second call error = %v", err)
				}
				if ev1 == nil || ev2 == nil {
					t.Fatalf("got nil event(s): ev1=%v ev2=%v", ev1, ev2)
				}
				if ev1.ID == "" || ev2.ID == "" {
					t.Errorf("got empty ID(s): ev1.ID=%q ev2.ID=%q", ev1.ID, ev2.ID)
				}
				if ev1.ID == ev2.ID {
					t.Errorf("nil context calls produced identical ID %q, want distinct fresh IDs", ev1.ID)
				}
			})
		})
	}
}

// Fails if: concurrent calls to artifact update conversion race on shared state
// or mutate the shared TaskArtifactUpdateEvent input.
func TestArtifactUpdateEventID_ConcurrentCalls(t *testing.T) {
	invCtx := artifactIDTestContext(t, t.Context(), "inv-1")
	update1 := textArtifactUpdate("art-1", false, true, "one")
	update2 := textArtifactUpdate("art-2", false, true, "two")

	const workers = 16
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(worker int) {
			defer wg.Done()
			for range 20 {
				var (
					ev1, ev2 *session.Event
					err      error
				)
				if worker%2 == 0 {
					ev1, err = adka2a.ToSessionEventWithParts(invCtx, update1, nil)
					if err != nil {
						t.Errorf("ToSessionEventWithParts(art-1) error = %v", err)
						return
					}
					ev2, err = adka2a.ToSessionEventWithParts(invCtx, update2, nil)
					if err != nil {
						t.Errorf("ToSessionEventWithParts(art-2) error = %v", err)
						return
					}
				} else {
					ev1, err = adka2a.LegacyResponseToSessionEvent(invCtx, update1, nil)
					if err != nil {
						t.Errorf("LegacyResponseToSessionEvent(art-1) error = %v", err)
						return
					}
					ev2, err = adka2a.LegacyResponseToSessionEvent(invCtx, update2, nil)
					if err != nil {
						t.Errorf("LegacyResponseToSessionEvent(art-2) error = %v", err)
						return
					}
				}
				if ev1.ID != wantInv1Art1ID {
					t.Errorf("art-1 Event.ID = %q, want %q", ev1.ID, wantInv1Art1ID)
					return
				}
				if ev2.ID != wantInv1Art2ID {
					t.Errorf("art-2 Event.ID = %q, want %q", ev2.ID, wantInv1Art2ID)
					return
				}
			}
		}(i)
	}
	wg.Wait()
}
