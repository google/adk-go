// Copyright 2025 Google LLC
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

package adka2a

import (
	"maps"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

func TestMetadataTwoWayConversion(t *testing.T) {
	testCases := []struct {
		name    string
		event   *session.Event
		a2aMeta map[string]any
		// wantAfterProcessA2AMeta overrides event for the processA2AMeta
		// direction. Needed only when TransferToAgent is set, since that's
		// never restored from peer metadata (see toEventActions).
		wantAfterProcessA2AMeta *session.Event
	}{
		{
			name: "error code",
			event: &session.Event{
				LLMResponse: model.LLMResponse{ErrorCode: "102"},
			},
			a2aMeta: map[string]any{metadataErrorCodeKey: "102"},
		},
		{
			name: "custom metadata",
			event: &session.Event{
				LLMResponse: model.LLMResponse{CustomMetadata: map[string]any{"nested": map[string]any{"key": "value"}}},
			},
			a2aMeta: map[string]any{metadataCustomMetaKey: map[string]any{"nested": map[string]any{"key": "value"}}},
		},
		{
			name: "usage",
			event: &session.Event{
				LLMResponse: model.LLMResponse{UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
					CacheTokensDetails:      []*genai.ModalityTokenCount{{Modality: "text", TokenCount: 1}},
					PromptTokenCount:        1,
					ToolUsePromptTokenCount: 1,
				}},
			},
			a2aMeta: map[string]any{metadataUsageKey: map[string]any{
				"cacheTokensDetails":      []any{map[string]any{"modality": "text", "tokenCount": float64(1)}},
				"promptTokenCount":        float64(1),
				"toolUsePromptTokenCount": float64(1),
			}},
		},
		{
			name: "grounding",
			event: &session.Event{
				LLMResponse: model.LLMResponse{GroundingMetadata: &genai.GroundingMetadata{
					RetrievalQueries:  []string{"hello"},
					RetrievalMetadata: &genai.RetrievalMetadata{GoogleSearchDynamicRetrievalScore: 23.3},
				}},
			},
			a2aMeta: map[string]any{
				metadataGroundingKey: map[string]any{
					"retrievalQueries":  []any{string("hello")},
					"retrievalMetadata": map[string]any{"googleSearchDynamicRetrievalScore": 23.3},
				},
			},
		},
		{
			name:    "actions",
			event:   &session.Event{Actions: session.EventActions{TransferToAgent: "another", Escalate: true}},
			a2aMeta: map[string]any{metadataTransferToAgentKey: "another", metadataEscalateKey: true},
			// processA2AMeta never restores TransferToAgent from peer metadata.
			wantAfterProcessA2AMeta: &session.Event{Actions: session.EventActions{Escalate: true}},
		},
		{
			name: "composite",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					GroundingMetadata: &genai.GroundingMetadata{
						SourceFlaggingUris: []*genai.GroundingMetadataSourceFlaggingURI{{SourceID: "id1"}},
					},
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						CandidatesTokenCount: 12,
						ThoughtsTokenCount:   42,
					},
					CustomMetadata: map[string]any{
						"nested": map[string]any{"key": "value"},
					},
				},
				Actions: session.EventActions{TransferToAgent: "another", Escalate: true},
			},
			a2aMeta: map[string]any{
				metadataGroundingKey:       map[string]any{"sourceFlaggingUris": []any{map[string]any{"sourceId": "id1"}}},
				metadataUsageKey:           map[string]any{"candidatesTokenCount": float64(12), "thoughtsTokenCount": float64(42)},
				metadataCustomMetaKey:      map[string]any{"nested": map[string]any{"key": "value"}},
				metadataTransferToAgentKey: "another",
				metadataEscalateKey:        true,
			},
			// processA2AMeta never restores TransferToAgent from peer metadata;
			// everything else round-trips.
			wantAfterProcessA2AMeta: &session.Event{
				LLMResponse: model.LLMResponse{
					GroundingMetadata: &genai.GroundingMetadata{
						SourceFlaggingUris: []*genai.GroundingMetadataSourceFlaggingURI{{SourceID: "id1"}},
					},
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						CandidatesTokenCount: 12,
						ThoughtsTokenCount:   42,
					},
					CustomMetadata: map[string]any{
						"nested": map[string]any{"key": "value"},
					},
				},
				Actions: session.EventActions{Escalate: true},
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			meta, err := toEventMeta(invocationMeta{}, tc.event)
			if err != nil {
				t.Errorf("toEventMeta() error = %v, want nil", err)
			}

			meta = setActionsMeta(meta, tc.event.Actions)
			if diff := cmp.Diff(tc.a2aMeta, meta); diff != "" {
				t.Errorf("toEventMeta() wrong result (+got,-want)\ngot = %v\nwant = %v\ndiff = %s", meta, tc.a2aMeta, diff)
			}

			event := &session.Event{}
			// processA2AMeta never restores TransferToAgent from peer
			// metadata (see TransferToAgentFromMeta for how a caller
			// restores it explicitly, after making its own trust decision
			// about the remote peer).
			err = processA2AMeta(&a2a.TaskStatusUpdateEvent{Metadata: meta}, event)
			if err != nil {
				t.Errorf("processA2AMeta() error = %v, want nil", err)
			}
			want := tc.event
			if tc.wantAfterProcessA2AMeta != nil {
				want = tc.wantAfterProcessA2AMeta
			}
			if diff := cmp.Diff(want, event); diff != "" {
				t.Errorf("processA2AMeta() wrong result (+got,-want)\ngot = %v\nwant = %v\ndiff = %s", event, want, diff)
			}
		})
	}
}

func TestProcessA2AMeta_TaskArtifactUpdate(t *testing.T) {
	t.Run("restores actions from artifact metadata when event metadata is nil", func(t *testing.T) {
		event := &session.Event{}
		err := processA2AMeta(&a2a.TaskArtifactUpdateEvent{
			Metadata: nil,
			Artifact: &a2a.Artifact{
				ID:       "a1",
				Metadata: map[string]any{metadataEscalateKey: true},
			},
		}, event)
		if err != nil {
			t.Fatalf("processA2AMeta() error = %v", err)
		}
		if !event.Actions.Escalate {
			t.Errorf("event.Actions.Escalate = false, want true")
		}
	})

	t.Run("does not mutate caller event metadata map", func(t *testing.T) {
		eventMeta := map[string]any{"caller_key": "val"}
		event := &session.Event{}
		err := processA2AMeta(&a2a.TaskArtifactUpdateEvent{
			Metadata: eventMeta,
			Artifact: &a2a.Artifact{
				ID:       "a1",
				Metadata: map[string]any{metadataEscalateKey: true},
			},
		}, event)
		if err != nil {
			t.Fatalf("processA2AMeta() error = %v", err)
		}
		if !event.Actions.Escalate {
			t.Errorf("event.Actions.Escalate = false, want true")
		}
		if _, leaked := eventMeta[metadataEscalateKey]; leaked {
			t.Errorf("processA2AMeta mutated caller Metadata map: %v", eventMeta)
		}
	})

	t.Run("nil artifact does not panic", func(t *testing.T) {
		event := &session.Event{}
		if err := processA2AMeta(&a2a.TaskArtifactUpdateEvent{Artifact: nil}, event); err != nil {
			t.Fatalf("processA2AMeta() error = %v", err)
		}
	})
}

// TestMetadataStripsInternalKeys runs each row through the exported
// converters in both directions: an event leaving through EventToMessage, and
// a peer message arriving through ToSessionEvent.
func TestMetadataStripsInternalKeys(t *testing.T) {
	a2aAgent, err := agent.New(agent.Config{Name: "a2a agent"})
	if err != nil {
		t.Fatalf("agent.New() unexpected error: %v", err)
	}
	ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: a2aAgent})

	testCases := []struct {
		name string
		meta map[string]any
		// want is the custom metadata that crosses the boundary, nil when
		// nothing does.
		want map[string]any
	}{
		{
			name: "internal keys dropped, public kept",
			meta: map[string]any{
				"public":                      "keep",
				"__adk_internal_fc_hmac":      "sig",
				"__adk_internal_harness_pins": map[string]any{"text": "secret system prompt"},
			},
			want: map[string]any{"public": "keep"},
		},
		{
			name: "only internal keys",
			meta: map[string]any{"__adk_internal_fc_hmac": "sig"},
		},
		{
			name: "no internal keys",
			meta: map[string]any{"public": "keep"},
			want: map[string]any{"public": "keep"},
		},
		{
			name: "prefix not at the start",
			meta: map[string]any{"x__adk_internal_fc_hmac": "keep"},
			want: map[string]any{"x__adk_internal_fc_hmac": "keep"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			orig := maps.Clone(tc.meta)
			msg, err := EventToMessage(&session.Event{
				LLMResponse: model.LLMResponse{
					Content:        genai.NewContentFromText("hi", genai.RoleModel),
					CustomMetadata: tc.meta,
				},
			})
			if err != nil {
				t.Fatalf("EventToMessage() unexpected error: %v", err)
			}
			var wantOut any
			if tc.want != nil {
				wantOut = tc.want
			}
			if diff := cmp.Diff(wantOut, msg.Metadata[metadataCustomMetaKey]); diff != "" {
				t.Errorf("EventToMessage() custom metadata mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(orig, tc.meta); diff != "" {
				t.Errorf("EventToMessage() mutated the event's CustomMetadata (-before +after):\n%s", diff)
			}

			in := a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("hi"))
			in.Metadata = map[string]any{metadataCustomMetaKey: tc.meta}
			ev, err := ToSessionEvent(ictx, in)
			if err != nil {
				t.Fatalf("ToSessionEvent() unexpected error: %v", err)
			}
			if diff := cmp.Diff(tc.want, ev.CustomMetadata); diff != "" {
				t.Errorf("ToSessionEvent() CustomMetadata mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestAddMeta_TypedNilSkipsConversion pins the nil check in addMeta. A nil
// pointer yields the same metadata whether or not the check holds, so the
// allocations of the skipped conversion are the only observable difference.
// The test stays serial because testing.AllocsPerRun panics while parallel
// tests are running.
func TestAddMeta_TypedNilSkipsConversion(t *testing.T) {
	result := map[string]any{}
	var citation *genai.CitationMetadata
	var err error
	allocs := testing.AllocsPerRun(100, func() {
		err = addMeta(result, metadataCitationKey, citation)
	})
	if err != nil {
		t.Fatalf("addMeta() error = %v, want nil", err)
	}
	if allocs != 0 {
		t.Errorf("addMeta() on a nil pointer allocated %v times, want 0", allocs)
	}
}

func BenchmarkToEventMeta_NilMetadata(b *testing.B) {
	invMeta := invocationMeta{
		eventMeta: map[string]any{
			ToA2AMetaKey("app_name"):   "app",
			ToA2AMetaKey("user_id"):    "user",
			ToA2AMetaKey("session_id"): "session",
		},
	}
	event := &session.Event{
		InvocationID: "inv-1",
		Author:       "agent",
		Branch:       "main",
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := toEventMeta(invMeta, event); err != nil {
			b.Fatalf("toEventMeta() error = %v", err)
		}
	}
}
