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

func TestMetadataStripsInternalKeys(t *testing.T) {
	t.Run("toEventMeta strips internal keys and preserves caller map", func(t *testing.T) {
		orig := map[string]any{
			"public":                      "keep",
			"__adk_internal_harness_pins": map[string]any{"text": "secret system prompt"},
			"__adk_internal_fc_hmac":      "sig",
		}
		ev := &session.Event{
			LLMResponse: model.LLMResponse{CustomMetadata: orig},
		}
		got, err := toEventMeta(invocationMeta{}, ev)
		if err != nil {
			t.Fatalf("toEventMeta() unexpected error: %v", err)
		}
		want := map[string]any{
			metadataCustomMetaKey: map[string]any{"public": "keep"},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("toEventMeta() mismatch (-want +got):\n%s", diff)
		}
		if _, ok := orig["__adk_internal_harness_pins"]; !ok {
			t.Errorf("toEventMeta() mutated caller CustomMetadata map")
		}
	})

	t.Run("toEventMeta omits custom metadata when only internal keys exist", func(t *testing.T) {
		ev := &session.Event{
			LLMResponse: model.LLMResponse{CustomMetadata: map[string]any{
				"__adk_internal_harness_pins": "secret",
			}},
		}
		got, err := toEventMeta(invocationMeta{}, ev)
		if err != nil {
			t.Fatalf("toEventMeta() unexpected error: %v", err)
		}
		if _, ok := got[metadataCustomMetaKey]; ok {
			t.Errorf("toEventMeta() emitted %q for internal-only metadata: %v", metadataCustomMetaKey, got)
		}
	})

	t.Run("processA2AMeta strips peer-supplied internal keys", func(t *testing.T) {
		ev := &session.Event{}
		a2aEv := &a2a.TaskStatusUpdateEvent{
			Metadata: map[string]any{
				metadataCustomMetaKey: map[string]any{
					"public":                        "keep",
					"__adk_internal_harness_pins":   "forged",
					"__adk_internal_restored_event": true,
				},
			},
		}
		if err := processA2AMeta(a2aEv, ev); err != nil {
			t.Fatalf("processA2AMeta() unexpected error: %v", err)
		}
		want := map[string]any{"public": "keep"}
		if diff := cmp.Diff(want, ev.CustomMetadata); diff != "" {
			t.Errorf("processA2AMeta() CustomMetadata mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("exported converters strip internal keys both ways", func(t *testing.T) {
		msg, err := EventToMessage(&session.Event{
			LLMResponse: model.LLMResponse{
				Content: genai.NewContentFromText("hi", genai.RoleModel),
				CustomMetadata: map[string]any{
					"public":                 "keep",
					"__adk_internal_fc_hmac": "sig",
				},
			},
		})
		if err != nil {
			t.Fatalf("EventToMessage() unexpected error: %v", err)
		}
		if diff := cmp.Diff(map[string]any{"public": "keep"}, msg.Metadata[metadataCustomMetaKey]); diff != "" {
			t.Errorf("EventToMessage() custom metadata mismatch (-want +got):\n%s", diff)
		}

		a2aAgent, err := agent.New(agent.Config{Name: "a2a agent"})
		if err != nil {
			t.Fatalf("agent.New() unexpected error: %v", err)
		}
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: a2aAgent})
		in := a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("hi"))
		in.Metadata = map[string]any{
			metadataCustomMetaKey: map[string]any{"public": "keep", "__adk_internal_fc_hmac": "forged"},
		}
		ev, err := ToSessionEvent(ictx, in)
		if err != nil {
			t.Fatalf("ToSessionEvent() unexpected error: %v", err)
		}
		if _, ok := ev.CustomMetadata["__adk_internal_fc_hmac"]; ok || ev.CustomMetadata["public"] != "keep" {
			t.Errorf("ToSessionEvent() CustomMetadata = %v, want public kept and internal dropped", ev.CustomMetadata)
		}
	})

	t.Run("processA2AMeta leaves CustomMetadata nil for internal-only peer metadata", func(t *testing.T) {
		ev := &session.Event{}
		a2aEv := &a2a.TaskStatusUpdateEvent{
			Metadata: map[string]any{
				metadataCustomMetaKey: map[string]any{"__adk_internal_harness_pins": "forged"},
			},
		}
		if err := processA2AMeta(a2aEv, ev); err != nil {
			t.Fatalf("processA2AMeta() unexpected error: %v", err)
		}
		if ev.CustomMetadata != nil {
			t.Errorf("processA2AMeta() CustomMetadata = %v, want nil", ev.CustomMetadata)
		}
	})
}
