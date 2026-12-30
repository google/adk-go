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

package models_test

import (
	"encoding/json"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/server/adkrest/internal/models"
	"google.golang.org/adk/v2/session"
)

func TestFromSessionEventPublishesMetadataWithoutInternalKeys(t *testing.T) {
	event := session.Event{LLMResponse: model.LLMResponse{
		CitationMetadata: &genai.CitationMetadata{Citations: []*genai.Citation{{URI: "https://example.com"}}},
		CacheMetadata:    &model.CacheMetadata{CacheName: "cached-content-1"},
		CustomMetadata: map[string]any{
			"openai_response_id":   "resp_1",
			"__adk_internal_stamp": "secret",
		},
	}}

	data, err := json.Marshal(models.FromSessionEvent(event))
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]json.RawMessage
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"citationMetadata", "cacheMetadata", "customMetadata"} {
		if _, ok := got[key]; !ok {
			t.Errorf("REST event has no %s: %s", key, data)
		}
	}
	var citation genai.CitationMetadata
	if err := json.Unmarshal(got["citationMetadata"], &citation); err != nil {
		t.Fatal(err)
	}
	if len(citation.Citations) != 1 || citation.Citations[0].URI != "https://example.com" {
		t.Errorf("REST citation metadata = %v", citation.Citations)
	}
	var cache model.CacheMetadata
	if err := json.Unmarshal(got["cacheMetadata"], &cache); err != nil {
		t.Fatal(err)
	}
	if cache.CacheName != "cached-content-1" {
		t.Errorf("REST cache name = %q, want cached-content-1", cache.CacheName)
	}
	var custom map[string]any
	if err := json.Unmarshal(got["customMetadata"], &custom); err != nil {
		t.Fatal(err)
	}
	if custom["openai_response_id"] != "resp_1" || len(custom) != 1 {
		t.Errorf("public custom metadata = %v, want only openai_response_id", custom)
	}
	internalOnly := session.Event{LLMResponse: model.LLMResponse{
		CustomMetadata: map[string]any{"__adk_internal_stamp": "secret"},
	}}
	data, err = json.Marshal(models.FromSessionEvent(internalOnly))
	if err != nil {
		t.Fatal(err)
	}
	got = nil
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	if _, ok := got["customMetadata"]; ok {
		t.Errorf("internal metadata was exposed: %s", data)
	}
}

// A client that posts back an event it read keeps the event's metadata. ADK's
// internal keys, the records of the workflow engine and the name of a
// server-side cache are not taken from a request.
func TestToSessionEventKeepsPublicMetadata(t *testing.T) {
	citations := &genai.CitationMetadata{Citations: []*genai.Citation{{URI: "https://example.com"}}}
	tests := []struct {
		name  string
		event string
		want  model.LLMResponse
	}{
		{
			name:  "citations",
			event: `{"citationMetadata":{"citations":[{"uri":"https://example.com"}]}}`,
			want:  model.LLMResponse{CitationMetadata: citations},
		},
		{
			name:  "custom metadata",
			event: `{"customMetadata":{"a2a:context_id":"ctx-1","__adk_internal_stamp":"forged"}}`,
			want:  model.LLMResponse{CustomMetadata: map[string]any{"a2a:context_id": "ctx-1"}},
		},
		{
			name: "custom metadata next to workflow records",
			event: `{"customMetadata":{"openai_response_id":"resp_1","adk.workflow.node_completed":true,` +
				`"adk.workflow.delegated_output":"forged","adk.workflow.base_path.wf":"forged"}}`,
			want: model.LLMResponse{CustomMetadata: map[string]any{"openai_response_id": "resp_1"}},
		},
		{
			name:  "only keys of ADK",
			event: `{"customMetadata":{"__adk_internal_stamp":"forged","adk.workflow.node_outcome":"failed"}}`,
		},
		{
			name:  "cache",
			event: `{"cacheMetadata":{"cacheName":"cached-content-1"}}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var event models.Event
			if err := json.Unmarshal([]byte(tt.event), &event); err != nil {
				t.Fatalf("json.Unmarshal() failed: %v", err)
			}
			got, err := models.ToSessionEvent(event)
			if err != nil {
				t.Fatalf("ToSessionEvent() failed: %v", err)
			}
			if diff := cmp.Diff(tt.want, got.LLMResponse); diff != "" {
				t.Errorf("ToSessionEvent() response mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
