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

package anthropicmodel_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/loopagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/anthropicmodel"
)

// blankTextServer answers with replies in turn, repeating the last one, and
// rejects blank text as Claude does: an empty text block gets a 400, and so
// does a system prompt or a message that holds nothing but whitespace text.
// Whitespace beside other blocks is accepted. The returned slice holds each
// request's system prompt and messages in short form.
func blankTextServer(t *testing.T, replies ...string) (*anthropicmodel.ClientConfig, *[][]string) {
	t.Helper()
	var requests [][]string
	answered := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		type block struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		var body struct {
			System   []block `json:"system"`
			Messages []struct {
				Role    string  `json:"role"`
				Content []block `json:"content"`
			} `json:"messages"`
		}
		data, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(data, &body); err != nil {
			t.Errorf("decoding request: %v", err)
		}

		var request []string
		rejected := false
		check := func(where string, blocks []block) {
			var short []string
			blank, empty := true, false
			for _, b := range blocks {
				if b.Type != "text" {
					short = append(short, b.Type)
					blank = false
					continue
				}
				short = append(short, fmt.Sprintf("%q", b.Text))
				blank = blank && strings.TrimSpace(b.Text) == ""
				empty = empty || b.Text == ""
			}
			request = append(request, where+": "+strings.Join(short, ", "))
			rejected = rejected || blank || empty
		}
		if body.System != nil {
			check("system", body.System)
		}
		for _, m := range body.Messages {
			check(m.Role, m.Content)
		}
		requests = append(requests, request)

		w.Header().Set("Content-Type", "application/json")
		if rejected {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `{"type":"error","error":{"type":"invalid_request_error","message":"text content blocks must contain non-whitespace text"}}`)
			return
		}
		reply, _ := json.Marshal(replies[min(answered, len(replies)-1)])
		answered++
		_, _ = fmt.Fprintf(w, `{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-5-5","stop_reason":"end_turn","content":[{"type":"text","text":%s}],"usage":{"input_tokens":5,"output_tokens":1}}`, reply)
	}))
	t.Cleanup(srv.Close)
	return &anthropicmodel.ClientConfig{APIKey: "test-key", BaseURL: srv.URL}, &requests
}

func TestBlankTextInRequest(t *testing.T) {
	user := func(parts ...*genai.Part) *genai.Content { return genai.NewContentFromParts(parts, genai.RoleUser) }
	assistant := func(parts ...*genai.Part) *genai.Content { return genai.NewContentFromParts(parts, genai.RoleModel) }
	text := genai.NewPartFromText
	call := &genai.Part{FunctionCall: &genai.FunctionCall{ID: "toolu_1", Name: "lookup"}}
	result := &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "toolu_1", Name: "lookup", Response: map[string]any{"result": "found"}}}
	thinking := &genai.Part{Thought: true, Text: "hmm", ThoughtSignature: []byte("sig")}
	unsignedThinking := &genai.Part{Thought: true, Text: "hmm"}
	image := genai.NewPartFromBytes(samplePNG1x1, "image/png")
	audio := genai.NewPartFromBytes([]byte("audio"), "audio/wav")

	tests := []struct {
		name     string
		system   *genai.Content
		contents []*genai.Content
		want     []string
		wantErrs []error
	}{
		{
			name:     "user turn becomes the placeholder",
			contents: []*genai.Content{user(text(" "), text("\t\u00a0"))},
			want:     []string{`user: "."`},
		},
		{
			name:     "user turn after another user turn becomes the placeholder",
			contents: []*genai.Content{user(text("hi")), user(text(" "))},
			want:     []string{`user: "hi", "."`},
		},
		{
			name:     "assistant turn after another assistant turn is left out",
			contents: []*genai.Content{user(text("hi")), assistant(text("ok")), assistant(text("\n\n")), user(text("bye"))},
			want:     []string{`user: "hi"`, `assistant: "ok"`, `user: "bye"`},
		},
		{
			name:     "assistant turn is left out and its neighbors merge",
			contents: []*genai.Content{user(text("hi")), assistant(text("\n\n")), user(text("still there?"))},
			want:     []string{`user: "hi", "still there?"`},
		},
		{
			name:     "newest assistant turn is left out",
			contents: []*genai.Content{user(text("hi")), assistant(text("\n\n"))},
			want:     []string{`user: "hi"`},
		},
		{
			name:     "assistant turn is left out with its unsigned thinking",
			contents: []*genai.Content{user(text("hi")), assistant(unsignedThinking, text("\n\n")), user(text("still there?"))},
			want:     []string{`user: "hi", "still there?"`},
		},
		{
			name:     "only an assistant turn",
			contents: []*genai.Content{assistant(text("\n\n"))},
			wantErrs: []error{anthropicmodel.ErrNoContent},
		},
		{
			name:     "unsupported media beside it is still reported",
			contents: []*genai.Content{user(text(" "), audio)},
			wantErrs: []error{anthropicmodel.ErrNoContent, anthropicmodel.ErrUnsupportedContent},
		},
		{
			name:     "unsupported media beside it on the newest assistant turn is still reported",
			contents: []*genai.Content{user(text("hi")), assistant(text("\n\n"), image)},
			wantErrs: []error{anthropicmodel.ErrNoContent, anthropicmodel.ErrUnsupportedContent},
		},
		{
			name:     "newest assistant turn with only unsupported media is still reported",
			contents: []*genai.Content{user(text("hi")), assistant(image)},
			wantErrs: []error{anthropicmodel.ErrNoContent, anthropicmodel.ErrUnsupportedContent},
		},
		{
			name:     "whitespace beside other blocks is sent as is",
			contents: []*genai.Content{user(text(" "), text("hi")), assistant(text("\n\n"), call), user(result, text("\n")), assistant(thinking, text("\n\n")), user(text(" "), image)},
			want: []string{
				`user: " ", "hi"`,
				`assistant: "\n\n", tool_use`,
				`user: tool_result, "\n"`,
				`assistant: thinking, "\n\n"`,
				`user: " ", image`,
			},
		},
		{
			name:     "system instruction is left out",
			system:   user(text(" "), text("\n")),
			contents: []*genai.Content{user(text("hi"))},
			want:     []string{`user: "hi"`},
		},
		{
			name:     "whitespace beside other system text is sent as is",
			system:   user(text(" "), text("Be brief.")),
			contents: []*genai.Content{user(text("hi"))},
			want:     []string{`system: " \n\nBe brief."`, `user: "hi"`},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg, requests := blankTextServer(t, "ok")
			m, err := anthropicmodel.NewModel(t.Context(), "claude-sonnet-5-5", *cfg)
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			req := &model.LLMRequest{Contents: tt.contents, Config: &genai.GenerateContentConfig{SystemInstruction: tt.system}}
			var gotErr error
			for _, err := range m.GenerateContent(t.Context(), req, false) {
				gotErr = err
			}
			if len(tt.wantErrs) > 0 {
				for _, want := range tt.wantErrs {
					if !errors.Is(gotErr, want) {
						t.Errorf("GenerateContent() error = %v, want it to wrap %v", gotErr, want)
					}
				}
				if len(*requests) != 0 {
					t.Errorf("server got %d requests, want none", len(*requests))
				}
				return
			}
			if gotErr != nil {
				t.Errorf("GenerateContent() error = %v", gotErr)
			}
			if diff := cmp.Diff([][]string{tt.want}, *requests); diff != "" {
				t.Errorf("request (-want +got):\n%s", diff)
			}
		})
	}
}

// TestAgentRunner_BlankTextDoesNotBreakSession runs whole sessions. A blank
// reply stays in the session history, so when Claude rejects it, every later
// turn that replays it fails too.
func TestAgentRunner_BlankTextDoesNotBreakSession(t *testing.T) {
	tests := []struct {
		name    string
		loop    bool
		replies []string
		turns   []string
		want    []string
	}{
		{
			name:    "blank user message",
			replies: []string{"ok"},
			turns:   []string{"hi", " ", "still there?"},
			want:    []string{"ok", "ok", "ok"},
		},
		{
			name:    "blank model reply",
			replies: []string{"\n\n", "ok"},
			turns:   []string{"hi", "still there?", "hello?"},
			want:    []string{"\n\n", "ok", "ok"},
		},
		{
			name:    "blank model reply before the next loop iteration",
			loop:    true,
			replies: []string{"\n\n", "ok"},
			turns:   []string{"hi"},
			want:    []string{"\n\n", "ok"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg, _ := blankTextServer(t, tt.replies...)
			m, err := anthropicmodel.NewModel(t.Context(), "claude-sonnet-5-5", *cfg)
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			root, err := llmagent.New(llmagent.Config{Name: "worker", Model: m})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}
			if tt.loop {
				root, err = loopagent.New(loopagent.Config{
					AgentConfig:   agent.Config{Name: "loop", SubAgents: []agent.Agent{root}},
					MaxIterations: 2,
				})
				if err != nil {
					t.Fatalf("loopagent.New() error = %v", err)
				}
			}
			r := testutil.NewTestAgentRunner(t, root)
			var got []string
			for i, turn := range tt.turns {
				texts, err := testutil.CollectTextParts(r.Run(t, "s1", turn))
				if err != nil {
					t.Fatalf("turn %d: Run() error = %v", i, err)
				}
				got = append(got, texts...)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("replies (-want +got):\n%s", diff)
			}
		})
	}
}
