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

package mcptoolset_test

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"golang.org/x/oauth2"

	"google.golang.org/adk/agent"
	icontext "google.golang.org/adk/internal/context"
	"google.golang.org/adk/internal/toolinternal"
	"google.golang.org/adk/tool/mcptoolset"
)

// forbiddingServer serves the weather tool, except that it answers with
// status, contentType and body while forbid returns true for a request, and
// with 404 for the session expired names.
type forbiddingServer struct {
	mcp         http.Handler
	mu          sync.Mutex
	forbid      func(*http.Request) bool
	expired     string
	lastSession string
	status      int
	contentType string
	body        string
	sessions    atomic.Int32
}

func newForbiddingServer(t *testing.T, status int, contentType, body string) (*forbiddingServer, string) {
	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "get_weather", Description: "returns weather in the given city"}, weatherFunc)
	s := &forbiddingServer{
		mcp:         mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil),
		status:      status,
		contentType: contentType,
		body:        body,
	}
	hs := httptest.NewServer(s)
	t.Cleanup(hs.Close)
	return s, hs.URL
}

func (s *forbiddingServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	sid := r.Header.Get("Mcp-Session-Id")
	s.mu.Lock()
	forbid, expired := s.forbid, s.expired
	if sid != "" {
		s.lastSession = sid
	}
	s.mu.Unlock()
	if sid != "" && sid == expired {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	if forbid != nil && forbid(r) {
		w.Header().Set("Content-Type", s.contentType)
		w.WriteHeader(s.status)
		_, _ = io.WriteString(w, s.body)
		return
	}
	if r.Method == http.MethodPost && r.Header.Get("Mcp-Session-Id") == "" {
		s.sessions.Add(1)
	}
	s.mcp.ServeHTTP(w, r)
}

func (s *forbiddingServer) setForbid(f func(*http.Request) bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.forbid = f
}

// expire makes the server answer the last session it saw with 404, and
// returns that session's ID.
func (s *forbiddingServer) expire() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.expired = s.lastSession
	return s.expired
}

func isPOST(r *http.Request) bool { return r.Method == http.MethodPost }

func isToolCall(r *http.Request) bool {
	body, _ := io.ReadAll(r.Body)
	r.Body = io.NopCloser(bytes.NewReader(body))
	return bytes.Contains(body, []byte(`"tools/call"`))
}

func streamableConfig(endpoint string) mcptoolset.Config {
	return mcptoolset.Config{Transport: &mcp.StreamableClientTransport{Endpoint: endpoint}}
}

func weatherTool(t *testing.T, cfg mcptoolset.Config) (toolinternal.FunctionTool, agent.ToolContext) {
	t.Helper()
	ts, err := mcptoolset.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ts.(io.Closer).Close() })
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	tools, err := ts.Tools(icontext.NewReadonlyContext(invCtx))
	if err != nil {
		t.Fatalf("Tools() error = %v", err)
	}
	return tools[0].(toolinternal.FunctionTool), agent.NewToolContext(invCtx, "", nil, nil)
}

func TestForbiddenToolCall(t *testing.T) {
	tests := []struct {
		name        string
		status      int
		contentType string
		body        string
		wantErr     string
		newSession  bool
	}{
		{
			name:        "403 with text body",
			status:      http.StatusForbidden,
			contentType: "text/plain",
			body:        "denied by policy\n",
			wantErr:     "HTTP 403 Forbidden: denied by policy",
			newSession:  true,
		},
		{
			name:        "401 with JSON body",
			status:      http.StatusUnauthorized,
			contentType: "application/json",
			body:        `{"error":"token expired"}`,
			wantErr:     `HTTP 401 Unauthorized: {"error":"token expired"}`,
			newSession:  true,
		},
		{
			name:        "long body",
			status:      http.StatusForbidden,
			contentType: "text/plain",
			body:        strings.Repeat("x", 2000),
			wantErr:     "HTTP 403 Forbidden: " + strings.Repeat("x", 1000),
			newSession:  true,
		},
		{
			name:        "invalid UTF-8",
			status:      http.StatusForbidden,
			contentType: "text/plain",
			body:        strings.Repeat("x", 999) + "é",
			wantErr:     "HTTP 403 Forbidden: " + strings.Repeat("x", 999) + "\uFFFD",
			newSession:  true,
		},
		{
			// Left to the SDK, which reports the status text alone. The
			// failed connection is replaced on the next call.
			name:        "JSON-RPC error body",
			status:      http.StatusForbidden,
			contentType: "application/json",
			body:        `{"jsonrpc":"2.0","id":1,"error":{"code":-32001,"message":"denied by policy"}}`,
			wantErr:     `sending "tools/call": Forbidden`,
			newSession:  true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s, url := newForbiddingServer(t, tc.status, tc.contentType, tc.body)
			weather, ctx := weatherTool(t, streamableConfig(url+"?key=SECRET"))

			s.setForbid(isPOST)
			_, err := weather.Run(ctx, map[string]any{"city": "Paris"})
			if err == nil || !strings.HasSuffix(err.Error(), tc.wantErr) {
				t.Errorf("Run() error = %v, want it to end with %q", err, tc.wantErr)
			}
			if err != nil && strings.Contains(err.Error(), "SECRET") {
				t.Errorf("Run() error = %v, want no endpoint query", err)
			}

			s.setForbid(nil)
			before := s.sessions.Load()
			if _, err := weather.Run(ctx, map[string]any{"city": "Paris"}); err != nil {
				t.Fatalf("Run() after refusal error = %v", err)
			}
			if got := s.sessions.Load() > before; got != tc.newSession {
				t.Errorf("new session after refusal = %v, want %v", got, tc.newSession)
			}
		})
	}
}

func TestForbiddenConnect(t *testing.T) {
	s, url := newForbiddingServer(t, http.StatusForbidden, "text/plain", "denied by policy")
	s.setForbid(isPOST)
	ts, err := mcptoolset.New(streamableConfig(url + "?key=SECRET"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ts.(io.Closer).Close() }()
	ctx := icontext.NewReadonlyContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{}))
	_, err = ts.Tools(ctx)
	if want := "HTTP 403 Forbidden: denied by policy"; err == nil || !strings.HasSuffix(err.Error(), want) {
		t.Errorf("Tools() error = %v, want it to end with %q", err, want)
	}
	if err != nil && strings.Contains(err.Error(), "SECRET") {
		t.Errorf("Tools() error = %v, want no endpoint query", err)
	}
}

func TestForbiddenClosesSessionInBackground(t *testing.T) {
	s, url := newForbiddingServer(t, http.StatusForbidden, "text/plain", "denied by policy")
	ts, err := mcptoolset.New(streamableConfig(url))
	if err != nil {
		t.Fatal(err)
	}
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	tools, err := ts.Tools(icontext.NewReadonlyContext(invCtx))
	if err != nil {
		t.Fatal(err)
	}
	unblock := make(chan struct{})
	var deleted atomic.Bool
	s.setForbid(func(r *http.Request) bool {
		if r.Method == http.MethodDelete {
			<-unblock
			deleted.Store(true)
		}
		return true
	})
	start := time.Now()
	if _, err := tools[0].(toolinternal.FunctionTool).Run(agent.NewToolContext(invCtx, "", nil, nil), map[string]any{"city": "Paris"}); err == nil {
		t.Fatal("Run() error = nil, want the refusal")
	}
	if d := time.Since(start); d > time.Second {
		t.Errorf("Run() took %v, want it not to wait for the session to close", d)
	}

	close(unblock)
	_ = ts.(io.Closer).Close()
	if !deleted.Load() {
		t.Error("Close() returned before the refused session was closed")
	}
}

func TestForbiddenThenListTools(t *testing.T) {
	s, url := newForbiddingServer(t, http.StatusForbidden, "text/plain", "denied by policy")
	ts, err := mcptoolset.New(streamableConfig(url))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ts.(io.Closer).Close() }()
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	tools, err := ts.Tools(icontext.NewReadonlyContext(invCtx))
	if err != nil {
		t.Fatal(err)
	}
	connect := s.sessions.Load()
	s.setForbid(isPOST)
	_, _ = tools[0].(toolinternal.FunctionTool).Run(agent.NewToolContext(invCtx, "", nil, nil), map[string]any{"city": "Paris"})

	s.setForbid(nil)
	if _, err := ts.Tools(icontext.NewReadonlyContext(invCtx)); err != nil {
		t.Fatalf("Tools() error = %v", err)
	}
	if got := s.sessions.Load(); got != 2*connect {
		t.Errorf("connect requests = %d, want %d (one reconnect)", got, 2*connect)
	}
}

func TestForbiddenStreamGET(t *testing.T) {
	s, url := newForbiddingServer(t, http.StatusForbidden, "text/plain", "denied by policy")
	var gets atomic.Int32
	s.setForbid(func(r *http.Request) bool {
		if r.Method != http.MethodGet {
			return false
		}
		gets.Add(1)
		return true
	})
	weather, ctx := weatherTool(t, streamableConfig(url))
	if _, err := weather.Run(ctx, map[string]any{"city": "Paris"}); err != nil {
		t.Fatalf("Run() error = %v", err)
	}
	if gets.Load() == 0 {
		t.Fatal("client sent no stream GET")
	}
}

func TestForbiddenWithOAuthHandler(t *testing.T) {
	s, url := newForbiddingServer(t, http.StatusForbidden, "text/plain", "denied by policy")
	s.setForbid(isPOST)
	h := &failingOAuthHandler{err: errors.New("authorization failed")}
	ts, err := mcptoolset.New(mcptoolset.Config{
		Transport: &mcp.StreamableClientTransport{Endpoint: url, OAuthHandler: h},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ts.(io.Closer).Close() }()
	ctx := icontext.NewReadonlyContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{}))
	if _, err := ts.Tools(ctx); !errors.Is(err, h.err) {
		t.Errorf("Tools() error = %v, want %v", err, h.err)
	}
}

type failingOAuthHandler struct{ err error }

func (h *failingOAuthHandler) TokenSource(context.Context) (oauth2.TokenSource, error) {
	return nil, nil
}

func (h *failingOAuthHandler) Authorize(context.Context, *http.Request, *http.Response) error {
	return h.err
}

func TestForbiddenNilResponse(t *testing.T) {
	for name, rt := range map[string]roundTripFunc{
		"nil response": func(*http.Request) (*http.Response, error) { return nil, nil },
		"nil body": func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: http.StatusForbidden, Header: http.Header{}}, nil
		},
	} {
		t.Run(name, func(t *testing.T) {
			ts, err := mcptoolset.New(mcptoolset.Config{Transport: &mcp.StreamableClientTransport{
				Endpoint:   "http://mcp.example/mcp",
				HTTPClient: &http.Client{Transport: rt},
			}})
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = ts.(io.Closer).Close() }()
			ctx := icontext.NewReadonlyContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{}))
			if _, err := ts.Tools(ctx); err == nil {
				t.Error("Tools() error = nil, want an error")
			}
		})
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestForbiddenReconnect(t *testing.T) {
	s, url := newForbiddingServer(t, http.StatusForbidden, "text/plain", "denied by policy")
	weather, ctx := weatherTool(t, streamableConfig(url+"?key=SECRET"))
	s.expire()
	s.setForbid(isPOST)
	_, err := weather.Run(ctx, map[string]any{"city": "Paris"})
	if want := "HTTP 403 Forbidden: denied by policy)"; err == nil || !strings.HasSuffix(err.Error(), want) {
		t.Errorf("Run() error = %v, want it to end with %q", err, want)
	}
	if err != nil && strings.Contains(err.Error(), "SECRET") {
		t.Errorf("Run() error = %v, want no endpoint query", err)
	}
}

func TestForbiddenAfterReconnect(t *testing.T) {
	s, url := newForbiddingServer(t, http.StatusForbidden, "text/plain", "denied by policy")
	weather, ctx := weatherTool(t, streamableConfig(url))
	// The server refuses the session the client reconnects with, from its
	// first tools/call on.
	old := s.expire()
	var refused atomic.Value
	s.setForbid(func(r *http.Request) bool {
		sid := r.Header.Get("Mcp-Session-Id")
		if sid != "" && sid != old && isToolCall(r) {
			refused.CompareAndSwap(nil, sid)
		}
		return sid != "" && sid == refused.Load()
	})
	if _, err := weather.Run(ctx, map[string]any{"city": "Paris"}); err == nil {
		t.Fatal("Run() error = nil, want the refusal")
	}
	if _, err := weather.Run(ctx, map[string]any{"city": "Paris"}); err != nil {
		t.Errorf("Run() after refusal error = %v, want a new session", err)
	}
}

// TestDroppedToolCallIsNotResent pins the 1.x rule that a tools/call whose
// connection drops after the request went out is reported, not resent. The
// server may have run the tool, so a resend could run it twice. go-sdk v1.6.0
// started wrapping transport errors, which made io.EOF match
// refreshableErrors through the *url.Error http.Client adds.
func TestDroppedToolCallIsNotResent(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "get_weather", Description: "returns weather in the given city"}, weatherFunc)
	h := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil)
	var toolCalls atomic.Int32
	hs := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if isPOST(r) && isToolCall(r) && toolCalls.Add(1) == 1 {
			// The request reached the server. Drop the connection before
			// any response is written.
			conn, _, err := http.NewResponseController(w).Hijack()
			if err != nil {
				t.Errorf("Hijack() failed: %v", err)
				return
			}
			_ = conn.Close()
			return
		}
		h.ServeHTTP(w, r)
	}))
	t.Cleanup(hs.Close)
	weather, ctx := weatherTool(t, streamableConfig(hs.URL))

	_, err := weather.Run(ctx, map[string]any{"city": "Paris"})
	if !errors.Is(err, io.EOF) {
		t.Errorf("Run() error = %v, want io.EOF", err)
	}
	if got := toolCalls.Load(); got != 1 {
		t.Errorf("server received %d tools/call requests, want 1", got)
	}
	if _, err := weather.Run(ctx, map[string]any{"city": "Paris"}); err != nil {
		t.Errorf("Run() after the dropped call error = %v, want the same session to keep working", err)
	}
}

func TestDroppedSSEListToolsReconnects(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "get_weather", Description: "returns weather in the given city"}, weatherFunc)
	h := mcp.NewSSEHandler(func(*http.Request) *mcp.Server { return server }, nil)
	var listCalls atomic.Int32
	hs := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if isPOST(r) && isListTools(r) && listCalls.Add(1) == 1 {
			conn, _, err := http.NewResponseController(w).Hijack()
			if err != nil {
				t.Errorf("Hijack() failed: %v", err)
				return
			}
			_ = conn.Close()
			return
		}
		h.ServeHTTP(w, r)
	}))
	t.Cleanup(hs.Close)

	// go-sdk v1.4.1 already returned this error unformatted over SSE, so 1.x
	// reconnected and retried it. weatherTool fails the test if Tools fails.
	weatherTool(t, mcptoolset.Config{Transport: &mcp.SSEClientTransport{Endpoint: hs.URL}})
}

func isListTools(r *http.Request) bool {
	body, _ := io.ReadAll(r.Body)
	r.Body = io.NopCloser(bytes.NewReader(body))
	return bytes.Contains(body, []byte(`"tools/list"`))
}
