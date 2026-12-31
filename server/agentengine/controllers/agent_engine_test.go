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

package controllers

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"google.golang.org/genai"
	"google.golang.org/protobuf/types/known/structpb"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/server/agentengine/controllers/method"
	"google.golang.org/adk/v2/server/agentengine/internal/models"
	"google.golang.org/adk/v2/session"
)

// failingHandler fails every call with an error that is not a bad request.
type failingHandler struct{}

func (failingHandler) Name() string                        { return "fail" }
func (failingHandler) Metadata() (*structpb.Struct, error) { return nil, nil }
func (failingHandler) Handle(context.Context, http.ResponseWriter, []byte) error {
	return errors.New("backend unavailable")
}

func TestQueryStatus(t *testing.T) {
	svc := session.InMemoryService()
	for _, u := range []string{"alice", "bob"} {
		if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "123", UserID: u, SessionID: "s-" + u}); err != nil {
			t.Fatal(err)
		}
	}
	a, err := llmagent.New(llmagent.Config{
		Name: "Echo",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(cc agent.Context) (*genai.Content, error) { return cc.UserContent(), nil },
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	cfg := &launcher.Config{AgentLoader: agent.NewSingleLoader(a), SessionService: svc}
	c, err := NewAgentEngineAPIController(svc, 0, 1<<20, []method.MethodHandler{
		method.NewCreateSessionHandler(svc, "123", "async_create_session", "async"),
		method.NewGetSessionHandler(svc, "123", "async_get_session", "async"),
		method.NewListSessionHandler(svc, "123", "async_list_sessions", "async"),
		method.NewDeleteSessionHandler(svc, "123", "async_delete_session", "async"),
		method.NewStreamQueryHandler(cfg, "123", "async_stream_query", "stream"),
		method.NewStreamingAgentRunWithEventsHandler(cfg, "123", "streaming_agent_run_with_events", "async_stream"),
		failingHandler{},
	})
	if err != nil {
		t.Fatal(err)
	}

	const overflowPayload = `{"class_method":"fail","input":{"extra":1e400}}`
	var overflowWant models.Query
	overflowErr := json.Unmarshal([]byte(overflowPayload), &overflowWant)
	if overflowErr == nil {
		t.Fatal("expected json.Unmarshal error for overflow payload")
	}

	tests := []struct {
		name       string
		body       string
		wantStatus int
		wantBody   string
	}{
		{"list without user_id", `{"class_method":"async_list_sessions","input":{}}`, http.StatusBadRequest, "user_id is required"},
		// The streaming handlers must reject before writing any header, or
		// the 400 would go out as a 200.
		{"stream_query without user_id", `{"class_method":"async_stream_query","input":{"session_id":"s-alice","message":"hi"}}`, http.StatusBadRequest, "user_id is required"},
		{"streaming_agent_run without user_id", `{"class_method":"streaming_agent_run_with_events","input":{"request_json":"{\"session_id\":\"s-alice\",\"message\":{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}}"}}`, http.StatusBadRequest, "user_id is required"},
		{"list with user_id", `{"class_method":"async_list_sessions","input":{"user_id":"alice"}}`, http.StatusOK, `"s-alice"`},
		{"unrecognized class_method", `{"class_method":"does_not_exist"}`, http.StatusBadRequest, "unrecognized class method"},
		{"create_session invalid input JSON", `{"class_method":"async_create_session","input":{"user_id":123}}`, http.StatusBadRequest, "invalid request"},
		{"get_session invalid input JSON", `{"class_method":"async_get_session","input":{"user_id":123}}`, http.StatusBadRequest, "invalid request"},
		{"list_sessions invalid input JSON", `{"class_method":"async_list_sessions","input":{"user_id":123}}`, http.StatusBadRequest, "invalid request"},
		{"delete_session invalid input JSON", `{"class_method":"async_delete_session","input":{"user_id":123}}`, http.StatusBadRequest, "invalid request"},
		{"stream_query invalid input JSON", `{"class_method":"async_stream_query","input":{"user_id":123}}`, http.StatusBadRequest, "invalid request"},
		{"streaming_agent_run invalid input JSON", `{"class_method":"streaming_agent_run_with_events","input":{"request_json":123}}`, http.StatusBadRequest, "invalid request"},
		{"streaming_agent_run invalid request_json", `{"class_method":"streaming_agent_run_with_events","input":{"request_json":"{bad"}}`, http.StatusBadRequest, "invalid request"},
		{"handler failure", `{"class_method":"fail"}`, http.StatusInternalServerError, "backend unavailable"},
		{"overflow number does not dispatch", overflowPayload, http.StatusBadRequest, overflowErr.Error()},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rw := httptest.NewRecorder()
			c.Query(rw, httptest.NewRequest(http.MethodPost, "/api/reasoning_engine", strings.NewReader(tt.body)))
			if rw.Code != tt.wantStatus {
				t.Errorf("Query() status = %d, want %d", rw.Code, tt.wantStatus)
			}
			body := rw.Body.String()
			if !strings.Contains(body, tt.wantBody) {
				t.Errorf("Query() body lacks %q", tt.wantBody)
			}
			if strings.Contains(body, `"s-bob"`) {
				t.Errorf("Query() body contains s-bob, which belongs to another user")
			}
		})
	}
}

func TestMayContainOverflowNumber(t *testing.T) {
	tests := []struct {
		name string
		data string
		want bool
	}{
		// Normal numbers.
		{name: "decimal", data: `{"x":0.7}`, want: false},
		{name: "unix timestamp", data: `{"x":1735680000}`, want: false},
		{name: "underflow exponent", data: `{"x":1e-400}`, want: false},
		{name: "underflow uppercase exponent", data: `{"x":1E-400}`, want: false},
		{name: "tiny fraction", data: `{"x":0.` + strings.Repeat("0", 330) + `1}`, want: false},
		{name: "exponent inside string", data: `{"message":"1e400"}`, want: false},
		{name: "300 digits", data: `{"x":` + strings.Repeat("9", 300) + `}`, want: false},
		// Overflow and boundary cases.
		{name: "301 digits", data: `{"x":` + strings.Repeat("1", 301) + `}`, want: true},
		{name: "309 nines", data: `{"x":` + strings.Repeat("9", 309) + `}`, want: true},
		{name: "1e400", data: `{"x":1e400}`, want: true},
		{name: "negative 1e400", data: `{"x":-1e400}`, want: true},
		{name: "1.5e400", data: `{"x":1.5e400}`, want: true},
		{name: "1.5E+400", data: `{"x":1.5E+400}`, want: true},
		{name: "400 zeros with negative exponent", data: `{"x":1` + strings.Repeat("0", 400) + `e-50}`, want: true},
		{name: "whitespace after colon", data: "{\"x\": \t\r\n 1e400}", want: true},
		{name: "inside array", data: `{"x":[1e400]}`, want: true},
		{name: "after comma", data: `{"x":[0,1e400]}`, want: true},
		// Truncated and junk bytes must not panic.
		{name: "empty", data: "", want: false},
		{name: "lone colon", data: ":", want: false},
		{name: "colon whitespace", data: ": \t\r\n", want: false},
		{name: "truncated exponent", data: ":1e", want: true},
		{name: "truncated negative exponent", data: ":1e-", want: false},
		{name: "truncated decimal", data: ":1.", want: false},
		{name: "lone minus", data: ":-", want: false},
		{name: "lone bracket", data: "[", want: false},
		{name: "lone comma", data: ",", want: false},
		{name: "junk bytes", data: "\xff:\x00\t-", want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := mayContainOverflowNumber([]byte(tt.data)); got != tt.want {
				t.Errorf("mayContainOverflowNumber(len=%d) = %t, want %t", len(tt.data), got, tt.want)
			}
		})
	}
}

func TestUnmarshalQueryParityAndOverflow(t *testing.T) {
	tests := []struct {
		name string
		data string
	}{
		{name: "top-level array", data: `[]`},
		{name: "top-level string", data: `"str"`},
		{name: "top-level number", data: `123`},
		{name: "top-level null", data: `null`},
		{name: "wrong class_method type", data: `{"class_method":123}`},
		{name: "overflow in ignored field", data: `{"class_method":"ok","extra":1e400}`},
		{name: "overflow in nested input.state", data: `{"class_method":"ok","input":{"state":{"n":1e400}}}`},
		{name: "underflow 1e-400", data: `{"class_method":"ok","input":{"n":1e-400}}`},
		{name: "309 digit int", data: `{"class_method":"ok","input":{"n":` + strings.Repeat("9", 309) + `}}`},
		{name: "400 zeros with negative exponent", data: `{"class_method":"ok","input":{"n":1` + strings.Repeat("0", 400) + `e-50}}`},
		{name: "malformed JSON", data: `{"class_method":"ok",`},
		{name: "duplicate class_method", data: `{"class_method":"first","class_method":"second"}`},
		{name: "overflow with wrong class_method type", data: `{"class_method":123,"input":{"n":1e400}}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			payload := []byte(tt.data)
			var want, got models.Query
			wantErr := json.Unmarshal(payload, &want)
			gotErr := unmarshalQuery(payload, &got)

			if (gotErr == nil) != (wantErr == nil) {
				t.Fatalf("case %s (len=%d): unmarshalQuery err = %v, want err = %v", tt.name, len(payload), gotErr, wantErr)
			}
			if wantErr != nil && gotErr.Error() != wantErr.Error() {
				t.Errorf("case %s (len=%d): unmarshalQuery err = %q, want %q", tt.name, len(payload), gotErr.Error(), wantErr.Error())
			}
			if got.ClassMethod != want.ClassMethod {
				t.Errorf("case %s (len=%d): ClassMethod = %q, want %q", tt.name, len(payload), got.ClassMethod, want.ClassMethod)
			}
		})
	}
}

type noopHandler struct{}

func (noopHandler) Name() string                                              { return "async_stream_query" }
func (noopHandler) Metadata() (*structpb.Struct, error)                       { return nil, nil }
func (noopHandler) Handle(context.Context, http.ResponseWriter, []byte) error { return nil }

type discardResponseWriter struct {
	header http.Header
	status int
}

func (w *discardResponseWriter) Header() http.Header              { return w.header }
func (w *discardResponseWriter) Write(p []byte) (int, error)      { return len(p), nil }
func (w *discardResponseWriter) WriteHeader(statusCode int)       { w.status = statusCode }
func (w *discardResponseWriter) SetWriteDeadline(time.Time) error { return nil }

func buildQueryBenchPayloads() []struct {
	name    string
	payload []byte
} {
	text1K := strings.Repeat("a", 1<<10)
	text256K := strings.Repeat("a", 256<<10)
	inline256K := base64.StdEncoding.EncodeToString(make([]byte, 192<<10))
	escapedChunk := `hello\n\"world\" `
	escaped256K := strings.Repeat(escapedChunk, (256<<10)/len(escapedChunk))

	var numericBuf strings.Builder
	numericBuf.WriteString(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[{"text":"ok"}]},"numbers":[`)
	for i := 0; numericBuf.Len() < 256<<10; i++ {
		if i > 0 {
			numericBuf.WriteByte(',')
		}
		fmt.Fprintf(&numericBuf, "%d.3456789", i%1000)
	}
	numericBuf.WriteString(`]}}`)

	var partsBuf strings.Builder
	partsBuf.WriteString(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[`)
	for i := range 1000 {
		if i > 0 {
			partsBuf.WriteByte(',')
		}
		fmt.Fprintf(&partsBuf, `{"text":"part %d"}`, i)
	}
	partsBuf.WriteString(`]}}}`)

	return []struct {
		name    string
		payload []byte
	}{
		{name: "text_1KiB", payload: []byte(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":"` + text1K + `"}}`)},
		{name: "text_256KiB", payload: []byte(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":"` + text256K + `"}}`)},
		{name: "struct_1KiB", payload: []byte(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[{"text":"` + text1K + `"}]}}}`)},
		{name: "struct_256KiB", payload: []byte(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[{"text":"` + text256K + `"}]}}}`)},
		{name: "struct_256KiB_cm_last", payload: []byte(`{"input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[{"text":"` + text256K + `"}]}},"class_method":"async_stream_query"}`)},
		{name: "inline_256KiB", payload: []byte(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[{"inlineData":{"mimeType":"application/octet-stream","data":"` + inline256K + `"}}]}}}`)},
		{name: "numeric_256KiB", payload: []byte(numericBuf.String())},
		{name: "escaped_256KiB", payload: []byte(`{"class_method":"async_stream_query","input":{"user_id":"u","session_id":"s","message":{"role":"user","parts":[{"text":"` + escaped256K + `"}]}}}`)},
		{name: "parts_1000", payload: []byte(partsBuf.String())},
	}
}

func BenchmarkQueryDecode(b *testing.B) {
	c, err := NewAgentEngineAPIController(session.InMemoryService(), -1, 4<<20, []method.MethodHandler{noopHandler{}})
	if err != nil {
		b.Fatal(err)
	}
	payloads := buildQueryBenchPayloads()
	req := httptest.NewRequest(http.MethodPost, "/api/reasoning_engine", nil)
	rw := &discardResponseWriter{header: make(http.Header)}

	for _, tc := range payloads {
		b.Run(tc.name, func(b *testing.B) {
			var br bytes.Reader
			b.SetBytes(int64(len(tc.payload)))
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				br.Reset(tc.payload)
				req.Body = io.NopCloser(&br)
				rw.status = 0
				c.Query(rw, req)
				if rw.status >= http.StatusBadRequest {
					b.Fatalf("Query(%s, len=%d) returned status %d", tc.name, len(tc.payload), rw.status)
				}
			}
		})
	}
}
