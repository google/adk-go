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

package method

import (
	"encoding/json"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/server/fileuri"
	"google.golang.org/adk/v2/session"
)

// TestStreamJSONL_MessageKeyCasing checks that a message keeps all its parts
// whichever Gen AI client wrote it. A Python client sends
// content.model_dump(exclude_none=True, mode="json"), which has snake_case keys
// and URL-safe base64; adk-python's AdkApp accepts both spellings.
func TestStreamJSONL_MessageKeyCasing(t *testing.T) {
	image := []byte{0xfb, 0xff, 0xbf, 0x01}
	tests := []struct {
		name    string
		message string
		want    *genai.Content
	}{
		{
			name:    "camelCase",
			message: `{"role":"user","parts":[{"inlineData":{"mimeType":"image/png","data":"+/+/AQ=="}},{"text":"What is this?"}]}`,
			want: genai.NewContentFromParts([]*genai.Part{
				genai.NewPartFromBytes(image, "image/png"), genai.NewPartFromText("What is this?"),
			}, genai.RoleUser),
		},
		{
			name:    "camelCase with URL-safe base64",
			message: `{"role":"user","parts":[{"inlineData":{"mimeType":"image/png","data":"-_-_AQ=="}},{"text":"What is this?"}]}`,
			want: genai.NewContentFromParts([]*genai.Part{
				genai.NewPartFromBytes(image, "image/png"), genai.NewPartFromText("What is this?"),
			}, genai.RoleUser),
		},
		{
			name:    "line breaks in the base64",
			message: `{"role":"user","parts":[{"inlineData":{"mimeType":"image/png","data":"+/+/\nAQ==\n"}},{"text":"What is this?"}]}`,
			want: genai.NewContentFromParts([]*genai.Part{
				genai.NewPartFromBytes(image, "image/png"), genai.NewPartFromText("What is this?"),
			}, genai.RoleUser),
		},
		{
			name:    "snake_case inline data",
			message: `{"role":"user","parts":[{"inline_data":{"mime_type":"image/png","data":"-_-_AQ=="}},{"text":"What is this?"}]}`,
			want: genai.NewContentFromParts([]*genai.Part{
				genai.NewPartFromBytes(image, "image/png"), genai.NewPartFromText("What is this?"),
			}, genai.RoleUser),
		},
		{
			name:    "snake_case file data",
			message: `{"role":"user","parts":[{"file_data":{"file_uri":"gs://bucket/clip.mp4","mime_type":"video/mp4"}},{"text":"Describe the clip"}]}`,
			want: genai.NewContentFromParts([]*genai.Part{
				genai.NewPartFromURI("gs://bucket/clip.mp4", "video/mp4"), genai.NewPartFromText("Describe the clip"),
			}, genai.RoleUser),
		},
		{
			name:    "snake_case function response keeps the tool's own keys",
			message: `{"role":"user","parts":[{"function_response":{"id":"call-1","name":"approve","response":{"is_approved":true}}}]}`,
			want: genai.NewContentFromParts([]*genai.Part{
				{FunctionResponse: &genai.FunctionResponse{ID: "call-1", Name: "approve", Response: map[string]any{"is_approved": true}}},
			}, genai.RoleUser),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got *genai.Content
			a, err := llmagent.New(llmagent.Config{
				Name: "recorder",
				BeforeAgentCallbacks: []agent.BeforeAgentCallback{
					func(ctx agent.Context) (*genai.Content, error) {
						got = ctx.UserContent()
						return genai.NewContentFromText("ok", genai.RoleModel), nil
					},
				},
			})
			if err != nil {
				t.Fatalf("llmagent.New() failed: %v", err)
			}
			config := &launcher.Config{
				AgentLoader:    agent.NewSingleLoader(a),
				SessionService: session.InMemoryService(),
				FileURIPolicy:  fileuri.AllowAll(),
			}

			t.Run("async_stream_query", func(t *testing.T) {
				got = nil
				payload := `{"class_method":"async_stream_query","input":{"user_id":"u","message":` + tt.message + `}}`
				h := NewStreamQueryHandler(config, "app", "async_stream_query", "async_stream")
				if err := h.Handle(t.Context(), newStringWriter(), []byte(payload)); err != nil {
					t.Fatalf("Handle() failed: %v", err)
				}
				if diff := cmp.Diff(tt.want, got); diff != "" {
					t.Errorf("the agent's user content mismatch (-want +got):\n%s", diff)
				}
			})

			t.Run("streaming_agent_run_with_events", func(t *testing.T) {
				got = nil
				requestJSON, err := json.Marshal(`{"user_id":"u","message":` + tt.message + `}`)
				if err != nil {
					t.Fatalf("json.Marshal() failed: %v", err)
				}
				payload := `{"class_method":"streaming_agent_run_with_events","input":{"request_json":` + string(requestJSON) + `}}`
				h := NewStreamingAgentRunWithEventsHandler(config, "app", "streaming_agent_run_with_events", "async_stream")
				if err := h.Handle(t.Context(), newStringWriter(), []byte(payload)); err != nil {
					t.Fatalf("Handle() failed: %v", err)
				}
				if diff := cmp.Diff(tt.want, got); diff != "" {
					t.Errorf("the agent's user content mismatch (-want +got):\n%s", diff)
				}
			})
		})
	}
}
