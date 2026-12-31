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
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/server/agentengine/internal/helper"
	"google.golang.org/adk/v2/server/agentengine/internal/models"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

type simpleEvent struct {
	Content *genai.Content `json:"content"`
}

// TestSimpleText checks whether a simple message as string gives the same result as genai.Content.
func TestSimpleText(t *testing.T) {
	agentEngineId := 123
	appName := strconv.Itoa(agentEngineId)
	userID := "u"

	// agent invokes BeforeAgent callback which returns the content as provided as an answer
	a, err := llmagent.New(llmagent.Config{
		Name: "Echo",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(cc agent.Context) (*genai.Content, error) {
				return cc.UserContent(), nil
			},
		},
	})
	if err != nil {
		t.Fatalf("failed to create agent: %v", err)
	}

	config := &launcher.Config{
		AgentLoader:    agent.NewSingleLoader(a),
		SessionService: session.InMemoryService(),
	}
	h := NewStreamQueryHandler(config, appName, "async_stream_query", "")

	ctx := t.Context()
	sess, err := config.SessionService.Create(ctx, &session.CreateRequest{AppName: appName, UserID: userID})
	if err != nil {
		t.Fatalf("failed to create session: %v", err)
	}

	wantContent := genai.NewContentFromText("Say hello", genai.RoleUser)
	wantBytes, err := json.Marshal(wantContent)
	if err != nil {
		t.Fatalf("json.Marshal() failed: %v", err)
	}
	want := string(wantBytes)

	tests := []struct {
		name    string
		payload string
	}{
		{
			name: "full content",
			payload: `{
"class_method":"async_stream_query",
"input":{
   "message":{
     "parts":[
        {"text":"Say hello"}
      ],
      "role":"user"
   },
   "session_id":"` + sess.Session.ID() + `",
   "user_id":"` + userID + `"}}`,
		},
		{
			name: "simplified content",
			payload: `{
"class_method":"async_stream_query",
"input":{
   "message":"Say hello",
   "session_id":"` + sess.Session.ID() + `",
   "user_id":"` + userID + `"}}`,
		},
	}

	for _, tt := range tests {
		w := newStringWriter()
		b := []byte(tt.payload)
		err := h.streamJSONL(t.Context(), w, b)
		if err != nil {
			t.Fatalf("streamJSONL() failed: %v", err)
		}

		var ev simpleEvent
		p := w.sb.String()

		err = json.Unmarshal([]byte(p), &ev)
		if err != nil {
			t.Fatalf("json.Unmarshal() failed: %v", err)
		}
		gotBytes, err := json.Marshal(ev.Content)
		if err != nil {
			t.Fatalf("json.Marshal() failed: %v", err)
		}
		got := string(gotBytes)
		if got != want {
			t.Errorf("streamJSONL() = %v, want %v", got, want)
		}
	}
}

// mock writer for http
type stringWriter struct {
	sb strings.Builder
	h  http.Header
}

// Header implements [http.ResponseWriter].
func (s *stringWriter) Header() http.Header {
	return s.h
}

// WriteHeader implements [http.ResponseWriter].
func (s *stringWriter) WriteHeader(statusCode int) {
	s.h = http.Header{"Status": []string{http.StatusText(statusCode)}}
}

// Write implements [http.ResponseWriter].
func (s *stringWriter) Write(p []byte) (n int, err error) {
	return s.sb.Write(p)
}

// Flush implements [http.Flusher]
func (s *stringWriter) Flush() {
	// do nothing
}

var (
	_ http.ResponseWriter = (*stringWriter)(nil)
	_ http.Flusher        = (*stringWriter)(nil)
)

func newStringWriter() *stringWriter {
	return &stringWriter{
		sb: strings.Builder{},
		h:  http.Header{},
	}
}

// countingSummarizer records that compaction reached the summarizer.
type countingSummarizer struct {
	mu    sync.Mutex
	calls int
}

func (c *countingSummarizer) SummarizeEvents(context.Context, []*session.Event) (compaction.SummarizeResult, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.calls++
	return compaction.SummarizeResult{Content: genai.NewContentFromText("a summary", genai.RoleModel)}, nil
}

func (c *countingSummarizer) count() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.calls
}

// TestAgentEngineActuallyRunsCompaction pins that the compaction config this
// surface accepts reaches the runners it builds.
//
// Both Agent Engine methods build a runner.Config per request, and deleting the
// line that copies Compaction into it left the whole server suite
// green. A test that only checks a compaction failure is tolerated cannot tell
// that apart: a surface that never runs compaction tolerates its failures
// perfectly. Counting summarizer calls is what distinguishes the two.
func TestAgentEngineActuallyRunsCompaction(t *testing.T) {
	for _, tc := range []struct {
		name    string
		method  string
		stream  func(*launcher.Config, string) func(context.Context, http.ResponseWriter, []byte) error
		payload func(sessionID, userID string) []byte
	}{
		{
			name:   "stream_query",
			method: "async_stream_query",
			stream: func(c *launcher.Config, app string) func(context.Context, http.ResponseWriter, []byte) error {
				return NewStreamQueryHandler(c, app, "async_stream_query", "").streamJSONL
			},
			payload: func(sessionID, userID string) []byte {
				return []byte(`{"class_method":"async_stream_query","input":{"message":{"parts":[{"text":"hi"}],"role":"user",` +
					`"role":"user"},"session_id":"` + sessionID + `","user_id":"` + userID + `"}}`)
			},
		},
		{
			name:   "streaming_agent_run_with_events",
			method: "async_stream_agent_run_with_events",
			stream: func(c *launcher.Config, app string) func(context.Context, http.ResponseWriter, []byte) error {
				return NewStreamingAgentRunWithEventsHandler(c, app, "async_stream_agent_run_with_events", "").streamJSONL
			},
			// This method carries its request as a JSON string inside the
			// envelope rather than as an object.
			payload: func(sessionID, userID string) []byte {
				inner, err := json.Marshal(map[string]any{
					"message":    map[string]any{"role": "user", "parts": []any{map[string]any{"text": "hi"}}},
					"session_id": sessionID,
					"user_id":    userID,
				})
				if err != nil {
					panic(err)
				}
				outer, err := json.Marshal(map[string]any{
					"class_method": "async_stream_agent_run_with_events",
					"input":        map[string]any{"request_json": string(inner)},
				})
				if err != nil {
					panic(err)
				}
				return outer
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const appName, userID = "123", "u"
			a, err := llmagent.New(llmagent.Config{
				Name: "Echo",
				BeforeAgentCallbacks: []agent.BeforeAgentCallback{
					func(cc agent.Context) (*genai.Content, error) { return cc.UserContent(), nil },
				},
			})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}
			summarizer := &countingSummarizer{}
			config := &launcher.Config{
				AgentLoader:    agent.NewSingleLoader(a),
				SessionService: session.InMemoryService(),
				Compaction: &compaction.Config{
					CompactionInterval: 1,
					Summarizer:         summarizer,
				},
			}
			stream := tc.stream(config, appName)

			ctx := t.Context()
			sess, err := config.SessionService.Create(ctx, &session.CreateRequest{AppName: appName, UserID: userID})
			if err != nil {
				t.Fatalf("Create() error = %v", err)
			}
			payload := tc.payload(sess.Session.ID(), userID)
			if err := stream(ctx, newStringWriter(), payload); err != nil {
				t.Fatalf("streamJSONL() error = %v", err)
			}
			if got := summarizer.count(); got == 0 {
				t.Error("the summarizer was never called, so this surface accepts a compaction config and does nothing with it")
			}
		})
	}
}

func legacyDecodeStreamQueryRequest(payload []byte) (models.StreamQueryRequest, error) {
	var req models.StreamQueryRequest
	err := json.Unmarshal(payload, &req)
	if err == nil {
		return req, nil
	}
	var reqText models.StreamQueryTextRequest
	errText := json.Unmarshal(payload, &reqText)
	if errText != nil {
		return req, fmt.Errorf("%w: json.Unmarshal() failed both for models.StreamQueryRequest (%w) and models.StreamQueryTextRequest (%w)", helper.ErrInvalidRequest, err, errText)
	}
	return models.StreamQueryRequest{
		ClassMethod: reqText.ClassMethod,
		Input: models.StreamQueryInput{
			UserID:    reqText.Input.UserID,
			SessionID: reqText.Input.SessionID,
			Message:   *genai.NewContentFromText(reqText.Input.Message, genai.RoleUser),
		},
	}, nil
}

func TestDecodeStreamQueryRequest(t *testing.T) {
	tests := []struct {
		name string
		data string
	}{
		{name: "missing message", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s"}}`},
		{name: "null message", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":null}}`},
		{name: "empty string message", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":""}}`},
		{name: "non-empty string message", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":"hello"}}`},
		{name: "object message", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[{"text":"hello"}]}}}`},
		{name: "duplicate message string then object", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":"first","message":{"role":"user","parts":[{"text":"second"}]}}}`},
		{name: "duplicate message object then string", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[{"text":"first"}]},"message":"second"}}`},
		{name: "duplicate message string then empty", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":"first","message":""}}`},
		{name: "duplicate input objects merged", data: `{"class_method":"async_stream_query","input":{"user_id":"u"},"input":{"session_id":"s","message":"merged"}}`},
		{name: "nested-only message with missing real message", data: `{"class_method":"async_stream_query","meta":{"message":"nested"},"input":{"user_id":"u","session_id":"s"}}`},
		{name: "case-folded message key", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","MESSAGE":"upper"}}`},
		{name: "escaped message key", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","\u006dessage":"escaped"}}`},
		{name: "double failure numeric message", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":123}}`},
		{name: "double failure array message", data: `{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":[]}}`},
		{name: "double failure malformed JSON", data: `{"class_method":"async_stream_query","input":{"user_id":"u","message":`},
	}

	type multiUnwrapper interface {
		Unwrap() []error
	}

	for _, tt := range tests {
		for _, textFirst := range []bool{true, false} {
			name := fmt.Sprintf("%s/textFirst=%t", tt.name, textFirst)
			t.Run(name, func(t *testing.T) {
				payload := []byte(tt.data)
				want, wantErr := legacyDecodeStreamQueryRequest(payload)
				got, gotErr := decodeStreamQueryRequest(payload, textFirst)

				if (gotErr == nil) != (wantErr == nil) {
					t.Fatalf("case %s (len=%d): err = %v, want %v", name, len(payload), gotErr, wantErr)
				}
				if wantErr == nil {
					if !reflect.DeepEqual(got, want) {
						t.Errorf("case %s (len=%d): result mismatch against legacy decode", name, len(payload))
					}
					return
				}

				if gotErr.Error() != wantErr.Error() {
					t.Errorf("case %s (len=%d): err = %q, want %q", name, len(payload), gotErr.Error(), wantErr.Error())
				}
				if !errors.Is(gotErr, helper.ErrInvalidRequest) {
					t.Errorf("case %s (len=%d): errors.Is(ErrInvalidRequest) = false", name, len(payload))
				}

				var gotUW, wantUW multiUnwrapper
				if !errors.As(gotErr, &gotUW) || !errors.As(wantErr, &wantUW) {
					t.Fatalf("case %s (len=%d): expected multi-error unwrap", name, len(payload))
				}
				gotWrapped := gotUW.Unwrap()
				wantWrapped := wantUW.Unwrap()
				if len(gotWrapped) != len(wantWrapped) {
					t.Fatalf("case %s (len=%d): unwrap len = %d, want %d", name, len(payload), len(gotWrapped), len(wantWrapped))
				}
				for i := range wantWrapped {
					if reflect.TypeOf(gotWrapped[i]) != reflect.TypeOf(wantWrapped[i]) || gotWrapped[i].Error() != wantWrapped[i].Error() {
						t.Errorf("case %s (len=%d): wrapped[%d] = %T(%q), want %T(%q)", name, len(payload), i, gotWrapped[i], gotWrapped[i].Error(), wantWrapped[i], wantWrapped[i].Error())
					}
				}
			})
		}
	}
}

func TestMessageStartsWithQuote(t *testing.T) {
	tests := []struct {
		name string
		data string
		want bool
	}{
		{name: "compact quoted", data: `{"input":{"message":"hi"}}`, want: true},
		{name: "spaced quoted", data: `{"input":{"message" : "hi"}}`, want: true},
		{name: "object", data: `{"input":{"message":{"role":"user"}}}`, want: false},
		{name: "null", data: `{"input":{"message":null}}`, want: false},
		{name: "missing", data: `{"input":{"user_id":"u"}}`, want: false},
		{name: "truncated", data: `{"input":{"message":`, want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := messageStartsWithQuote([]byte(tt.data)); got != tt.want {
				t.Errorf("messageStartsWithQuote(len=%d) = %t, want %t", len(tt.data), got, tt.want)
			}
		})
	}
}

var benchStreamQuerySink models.StreamQueryRequest

func BenchmarkDecodeStreamQueryRequest(b *testing.B) {
	text1K := strings.Repeat("a", 1<<10)
	text256K := strings.Repeat("a", 256<<10)
	inline256K := base64.StdEncoding.EncodeToString(make([]byte, 192<<10))

	var partsBuf strings.Builder
	partsBuf.WriteString(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[`)
	for i := range 1000 {
		if i > 0 {
			partsBuf.WriteByte(',')
		}
		fmt.Fprintf(&partsBuf, `{"text":"part %d"}`, i)
	}
	partsBuf.WriteString(`]}}}`)

	payloads := []struct {
		name    string
		payload []byte
	}{
		{name: "text_1KiB", payload: []byte(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":"` + text1K + `"}}`)},
		{name: "text_256KiB", payload: []byte(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":"` + text256K + `"}}`)},
		{name: "struct_1KiB", payload: []byte(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[{"text":"` + text1K + `"}]}}}`)},
		{name: "struct_256KiB", payload: []byte(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[{"text":"` + text256K + `"}]}}}`)},
		{name: "inline_256KiB", payload: []byte(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[{"inlineData":{"mimeType":"application/octet-stream","data":"` + inline256K + `"}}]}}}`)},
		{name: "parts_1000", payload: []byte(partsBuf.String())},
	}

	for _, tc := range payloads {
		b.Run(tc.name, func(b *testing.B) {
			b.SetBytes(int64(len(tc.payload)))
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				req, err := decodeStreamQueryRequest(tc.payload, messageStartsWithQuote(tc.payload))
				if err != nil {
					b.Fatalf("decodeStreamQueryRequest(%s, len=%d) error = %v", tc.name, len(tc.payload), err)
				}
				benchStreamQuerySink = req
			}
		})
	}
}
