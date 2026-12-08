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

package runner_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

type queueTestLiveLLM struct {
	client *genai.Client
}

func (*queueTestLiveLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *queueTestLiveLLM) Name() string { return "test-live-model" }

func (m *queueTestLiveLLM) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(func(*model.LLMResponse, error) bool) {}
}

func (m *queueTestLiveLLM) Client() *genai.Client { return m.client }

const queueTestPongFrame = `{"serverContent":{"modelTurn":{"parts":[{"text":"pong"}],"role":"model"},"turnComplete":true}}`

const (
	queueWSAEConnAborted = syscall.Errno(10053)
	queueWSAEConnReset   = syscall.Errno(10054)
)

func isQueueLiveServerDisconnect(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, net.ErrClosed) ||
		errors.Is(err, io.EOF) ||
		errors.Is(err, io.ErrUnexpectedEOF) ||
		errors.Is(err, syscall.EPIPE) ||
		errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.ECONNABORTED) ||
		errors.Is(err, queueWSAEConnAborted) ||
		errors.Is(err, queueWSAEConnReset) {
		return true
	}
	if _, ok := errors.AsType[*websocket.CloseError](err); ok {
		return true
	}
	msg := err.Error()
	return strings.Contains(msg, "use of closed network connection") ||
		strings.Contains(msg, "broken pipe") ||
		strings.Contains(msg, "connection reset") ||
		strings.Contains(msg, "connection was aborted")
}

func startQueueTestLiveServer(t *testing.T, serveConn func(connNum int, conn *websocket.Conn)) (*genai.Client, *atomic.Int32) {
	t.Helper()
	testCtx := t.Context()
	var (
		upgrader     websocket.Upgrader
		connCount    atomic.Int32
		closing      atomic.Bool
		handlersWG   sync.WaitGroup
		connsMu      sync.Mutex
		activeConns  = make(map[*websocket.Conn]struct{})
		protocolErrs = make(chan error, 64)
	)
	recordProtocolErr := func(err error) {
		if closing.Load() || testCtx.Err() != nil {
			return
		}
		select {
		case protocolErrs <- err:
		default:
		}
	}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		handlersWG.Add(1)
		defer handlersWG.Done()
		if closing.Load() || testCtx.Err() != nil {
			w.Header().Set("Connection", "close")
			http.Error(w, "server closed", http.StatusServiceUnavailable)
			return
		}
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			if !isQueueLiveServerDisconnect(err) {
				recordProtocolErr(fmt.Errorf("websocket upgrade failed: %w", err))
			}
			return
		}
		connsMu.Lock()
		if closing.Load() || testCtx.Err() != nil {
			connsMu.Unlock()
			_ = conn.Close()
			return
		}
		activeConns[conn] = struct{}{}
		connsMu.Unlock()
		defer func() {
			connsMu.Lock()
			delete(activeConns, conn)
			connsMu.Unlock()
			_ = conn.Close()
		}()
		connNum := int(connCount.Add(1))
		_, setupFrame, err := conn.ReadMessage()
		if err != nil {
			if !isQueueLiveServerDisconnect(err) {
				recordProtocolErr(fmt.Errorf("reading setup frame failed: %w", err))
			}
			return
		}
		if !json.Valid(setupFrame) {
			recordProtocolErr(fmt.Errorf("setup frame is not valid JSON (%d bytes)", len(setupFrame)))
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			if !isQueueLiveServerDisconnect(err) {
				recordProtocolErr(fmt.Errorf("writing setupComplete failed: %w", err))
			}
			return
		}
		if closing.Load() || testCtx.Err() != nil {
			return
		}
		serveConn(connNum, conn)
	}))
	t.Cleanup(func() {
		closing.Store(true)
		_ = ts.Listener.Close()
		ts.CloseClientConnections()
		connsMu.Lock()
		for c := range activeConns {
			_ = c.Close()
		}
		connsMu.Unlock()
		ts.Close()
		handlersWG.Wait()
		for {
			select {
			case err := <-protocolErrs:
				t.Errorf("%v", err)
			default:
				return
			}
		}
	})

	client, err := genai.NewClient(testCtx, &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("genai.NewClient failed: %v", err)
	}
	return client, &connCount
}

func blockQueueTestConn(conn *websocket.Conn) {
	for {
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
	}
}

// liveConnWorkersParkedInSelect reports whether Flow.RunLive's per-connection
// reader and sender goroutines have exited LiveConnection.Recv and parked in
// their select statements, meaning the reader has already read the peer close
// error and is blocked sending it on errChan.
func liveConnWorkersParkedInSelect() bool {
	buf := make([]byte, 1<<20)
	var n int
	for {
		n = runtime.Stack(buf, true)
		if n < len(buf) {
			break
		}
		buf = make([]byte, 2*len(buf))
	}
	workers := 0
	for g := range strings.SplitSeq(string(buf[:n]), "\n\n") {
		if strings.Contains(g, "googlellm.(*LiveConnection).Recv") {
			return false
		}
		if !strings.Contains(g, "llminternal.(*Flow).RunLive") || !strings.Contains(g, "sync.(*WaitGroup).Go") {
			continue
		}
		header, _, _ := strings.Cut(g, "\n")
		if !strings.Contains(header, "[select") {
			return false
		}
		workers++
	}
	return workers == 2
}

type queueClientWireMsg struct {
	ClientContent *struct {
		Turns        []*genai.Content `json:"turns"`
		TurnComplete bool             `json:"turnComplete"`
	} `json:"clientContent"`
	ToolResponse *struct {
		FunctionResponses []*genai.FunctionResponse `json:"functionResponses"`
	} `json:"toolResponse"`
}

func persistedUserTextsAndRoles(t *testing.T, svc session.Service, appName, userID, sessionID string) []string {
	t.Helper()
	got, err := svc.Get(t.Context(), &session.GetRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatalf("session.Get failed: %v", err)
	}
	var out []string
	events := got.Session.Events()
	for i := range events.Len() {
		ev := events.At(i)
		if ev.Author != "user" {
			continue
		}
		role := ""
		text := ""
		if ev.Content != nil {
			role = ev.Content.Role
			if len(ev.Content.Parts) > 0 && ev.Content.Parts[0] != nil {
				text = ev.Content.Parts[0].Text
			}
		}
		out = append(out, role+":"+text)
	}
	return out
}

func TestRunner_RunLive_WithLiveRequestQueue_DrainsFIFOAndPersistsUserContent(t *testing.T) {
	var (
		wireMu   sync.Mutex
		wireSeen []string
	)
	client, _ := startQueueTestLiveServer(t, func(connNum int, conn *websocket.Conn) {
		for {
			_, raw, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var msg queueClientWireMsg
			if err := json.Unmarshal(raw, &msg); err != nil {
				t.Errorf("unmarshaling wire message failed: %v", err)
				return
			}
			wireMu.Lock()
			if msg.ClientContent != nil {
				for _, turn := range msg.ClientContent.Turns {
					if len(turn.Parts) != 1 || turn.Parts[0] == nil {
						wireSeen = append(wireSeen, "unexpected-parts")
						continue
					}
					wireSeen = append(wireSeen, turn.Role+":"+turn.Parts[0].Text)
				}
			}
			if msg.ToolResponse != nil {
				for _, fr := range msg.ToolResponse.FunctionResponses {
					wireSeen = append(wireSeen, "fn:"+fr.Name)
				}
			}
			count := len(wireSeen)
			wireMu.Unlock()
			if count == 3 {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(queueTestPongFrame))
			}
		}
	})

	a, err := llmagent.New(llmagent.Config{
		Name:  "live_root",
		Model: &queueTestLiveLLM{client: client},
	})
	if err != nil {
		t.Fatalf("llmagent.New failed: %v", err)
	}
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    svc,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New failed: %v", err)
	}

	q := agent.NewLiveRequestQueue()
	// 1. Empty Role + nil part: stripped to 1 part and defaulted to Role "user".
	q.Send(agent.LiveRequest{
		Content: &genai.Content{
			Parts: []*genai.Part{nil, genai.NewPartFromText("first")},
		},
	})
	// 2. Convenience SendContent.
	q.SendContent(genai.NewContentFromText("second", genai.RoleUser))
	// 3. FunctionResponse content: sent to model, not persisted as a user text event.
	q.Send(agent.LiveRequest{
		Content: &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{
					Name:     "fn",
					ID:       "c1",
					Response: map[string]any{"ok": true},
				},
			}},
		},
	})

	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	sess, events, err := r.RunLive(ctx, "user-1", "sess-1", agent.LiveRunConfig{}, runner.WithLiveRequestQueue(q))
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	var (
		sawPong   bool
		streamErr error
	)
	for ev, err := range events {
		if err != nil {
			streamErr = err
			break
		}
		if ev != nil && ev.TurnComplete && !sawPong {
			sawPong = true
			// 4. Close sentinel with Content: closes without sending or persisting Content.
			q.Send(agent.LiveRequest{
				Close:   true,
				Content: genai.NewContentFromText("on-close-not-saved", genai.RoleUser),
			})
			// 5. Post-close send: remains unread in q and is neither sent nor persisted.
			q.SendContent(genai.NewContentFromText("after-close-not-saved", genai.RoleUser))
		}
	}
	writeLocalZone()

	if streamErr != nil {
		t.Fatalf("streamErr = %v, want nil", streamErr)
	}
	if !sawPong {
		t.Fatal("never received pong event")
	}
	if !q.Closed() {
		t.Error("q.Closed() = false, want true")
	}

	wireMu.Lock()
	gotWire := slices.Clone(wireSeen)
	wireMu.Unlock()
	wantWire := []string{"user:first", "user:second", "fn:fn"}
	if diff := cmp.Diff(wantWire, gotWire); diff != "" {
		t.Errorf("model wire messages mismatch (-want +got):\n%s", diff)
	}

	gotStored := persistedUserTextsAndRoles(t, svc, "app", "user-1", "sess-1")
	wantStored := []string{"user:first", "user:second"}
	if diff := cmp.Diff(wantStored, gotStored); diff != "" {
		t.Errorf("persisted user events mismatch (-want +got):\n%s", diff)
	}

	// The post-close item stays unread in q behind the consumed Close sentinel.
	remCtx, cancelRem := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancelRem()
	rem, err := q.Get(remCtx)
	if err != nil || rem.Content == nil || len(rem.Content.Parts) != 1 || rem.Content.Parts[0].Text != "after-close-not-saved" {
		t.Errorf("unread item after Close = (%v, %v), want after-close-not-saved", rem, err)
	}
}

func TestRunner_RunLive_WithLiveRequestQueue_RejectsUserFunctionCallOnDequeue(t *testing.T) {
	var wireFrames atomic.Int32
	client, connCount := startQueueTestLiveServer(t, func(connNum int, conn *websocket.Conn) {
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			wireFrames.Add(1)
		}
	})

	a, err := llmagent.New(llmagent.Config{
		Name:  "live_root",
		Model: &queueTestLiveLLM{client: client},
	})
	if err != nil {
		t.Fatalf("llmagent.New failed: %v", err)
	}
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    svc,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New failed: %v", err)
	}

	q := agent.NewLiveRequestQueue()
	q.Send(agent.LiveRequest{
		Content: &genai.Content{
			Role:  genai.RoleUser,
			Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "bad_tool"}}},
		},
	})

	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	sess, events, err := r.RunLive(ctx, "user-1", "sess-1", agent.LiveRunConfig{}, runner.WithLiveRequestQueue(q))
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	var gotErr error
	for _, err := range events {
		if err != nil {
			gotErr = err
		}
	}
	writeLocalZone()

	if gotErr == nil || !strings.Contains(gotErr.Error(), "cannot contain function calls") {
		t.Fatalf("stream error = %v, want wrapping runner.ErrInvalidMessage", gotErr)
	}
	if gotErr.Error() != "user message cannot contain function calls" {
		t.Errorf("gotErr.Error() = %q, want %q", gotErr.Error(), "user message cannot contain function calls")
	}
	if got := wireFrames.Load(); got != 0 {
		t.Errorf("wireFrames received by model = %d, want 0", got)
	}
	if got := connCount.Load(); got != 1 {
		t.Errorf("connCount = %d, want 1", got)
	}
	if gotStored := persistedUserTextsAndRoles(t, svc, "app", "user-1", "sess-1"); len(gotStored) != 0 {
		t.Errorf("persisted user events = %v, want empty", gotStored)
	}
}

type appendGatedSessionService struct {
	session.Service
	gateText    string
	enteredOnce sync.Once
	entered     chan struct{}
	release     chan struct{}
}

func (s *appendGatedSessionService) AppendEvent(ctx context.Context, sess session.Session, ev *session.Event) error {
	if ev != nil && ev.Author == "user" && ev.Content != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0] != nil && ev.Content.Parts[0].Text == s.gateText {
		if err := s.Service.AppendEvent(ctx, sess, ev); err != nil {
			return err
		}
		s.enteredOnce.Do(func() { close(s.entered) })
		select {
		case <-s.release:
		case <-ctx.Done():
		}
		return nil
	}
	return s.Service.AppendEvent(ctx, sess, ev)
}

func TestRunner_RunLive_WithLiveRequestQueue_LiveSessionCloseAndSendInteraction(t *testing.T) {
	t.Run("session_send_persists_once_and_session_close_leaves_queue_open", func(t *testing.T) {
		connClosed := make(chan struct{})
		var connClosedOnce sync.Once
		client, _ := startQueueTestLiveServer(t, func(connNum int, conn *websocket.Conn) {
			defer connClosedOnce.Do(func() { close(connClosed) })
			for {
				_, raw, err := conn.ReadMessage()
				if err != nil {
					return
				}
				if strings.Contains(string(raw), `"via-session"`) {
					_ = conn.WriteMessage(websocket.TextMessage, []byte(queueTestPongFrame))
				}
			}
		})

		a, err := llmagent.New(llmagent.Config{
			Name:  "live_root",
			Model: &queueTestLiveLLM{client: client},
		})
		if err != nil {
			t.Fatalf("llmagent.New failed: %v", err)
		}
		svc := &appendGatedSessionService{
			Service:  session.InMemoryService(),
			gateText: "in-flight-before-close",
			entered:  make(chan struct{}),
			release:  make(chan struct{}),
		}
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             a,
			SessionService:    svc,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New failed: %v", err)
		}

		q := agent.NewLiveRequestQueue()
		ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		defer cancel()
		sess, events, err := r.RunLive(ctx, "user-1", "sess-1", agent.LiveRunConfig{}, runner.WithLiveRequestQueue(q))
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		if err := sess.Send(agent.LiveRequest{Content: genai.NewContentFromText("via-session", genai.RoleUser)}); err != nil {
			t.Fatalf("sess.Send failed: %v", err)
		}

		var (
			sawTurnComplete bool
			streamErr       error
		)
		for ev, err := range events {
			if err != nil {
				streamErr = err
				break
			}
			if ev != nil && ev.TurnComplete && !sawTurnComplete {
				sawTurnComplete = true
				// Hold OnLiveRequestRead inside AppendEvent so queuePump waits on
				// sender demand rather than racing sess.Close() in q.Get.
				q.SendContent(genai.NewContentFromText("in-flight-before-close", genai.RoleUser))
				select {
				case <-svc.entered:
				case <-ctx.Done():
					t.Fatalf("timed out waiting for in-flight AppendEvent: %v", ctx.Err())
				}
				q.SendContent(genai.NewContentFromText("unread-before-session-close", genai.RoleUser))
				closeDone := make(chan error, 1)
				go func() {
					closeDone <- sess.Close()
				}()
				select {
				case <-connClosed:
				case <-ctx.Done():
					close(svc.release)
					t.Fatalf("timed out waiting for connection teardown on sess.Close(): %v", ctx.Err())
				}
				close(svc.release)
				if err := <-closeDone; err != nil {
					t.Fatalf("sess.Close() failed: %v", err)
				}
			}
		}
		writeLocalZone()

		if !sawTurnComplete {
			t.Fatal("never received TurnComplete event")
		}
		if streamErr != nil {
			t.Errorf("streamErr = %v, want nil", streamErr)
		}
		if q.Closed() {
			t.Error("q.Closed() = true after LiveSession.Close(), want false")
		}
		gotStored := persistedUserTextsAndRoles(t, svc, "app", "user-1", "sess-1")
		wantStored := []string{"user:via-session", "user:in-flight-before-close"}
		if diff := cmp.Diff(wantStored, gotStored); diff != "" {
			t.Errorf("persisted user events mismatch (-want +got):\n%s", diff)
		}
		if err := sess.Send(agent.LiveRequest{Content: genai.NewContentFromText("after", genai.RoleUser)}); !errors.Is(err, io.EOF) {
			t.Errorf("sess.Send after sess.Close() = %v, want io.EOF", err)
		}
		q.SendContent(genai.NewContentFromText("queue-still-open", genai.RoleUser))
		if q.Closed() {
			t.Error("q.Closed() = true after q.SendContent, want false")
		}
		remCtx, cancelRem := context.WithTimeout(t.Context(), 100*time.Millisecond)
		defer cancelRem()
		firstUnread, err := q.Get(remCtx)
		if err != nil || firstUnread.Content == nil || len(firstUnread.Content.Parts) != 1 || firstUnread.Content.Parts[0].Text != "unread-before-session-close" {
			t.Errorf("first unread item in q = (%v, %v), want unread-before-session-close", firstUnread, err)
		}
		secondUnread, err := q.Get(remCtx)
		if err != nil || secondUnread.Content == nil || len(secondUnread.Content.Parts) != 1 || secondUnread.Content.Parts[0].Text != "queue-still-open" {
			t.Errorf("second unread item in q = (%v, %v), want queue-still-open", secondUnread, err)
		}
	})

	t.Run("nil_queue_option_and_direct_session_close_suppresses_reconnect_on_1006", func(t *testing.T) {
		conn1Closed := make(chan struct{})
		client, connCount := startQueueTestLiveServer(t, func(connNum int, conn *websocket.Conn) {
			if connNum == 1 {
				_, raw, err := conn.ReadMessage()
				if err != nil {
					return
				}
				if strings.Contains(string(raw), `"via-nil-opt"`) {
					_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"sessionResumptionUpdate":{"newHandle":"h-1"}}`))
					_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"first"}]}}}`))
					_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"second"}]}}}`))
					_ = conn.Close()
					close(conn1Closed)
				}
				return
			}
			blockQueueTestConn(conn)
		})

		a, err := llmagent.New(llmagent.Config{
			Name:  "live_root",
			Model: &queueTestLiveLLM{client: client},
		})
		if err != nil {
			t.Fatalf("llmagent.New failed: %v", err)
		}
		svc := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             a,
			SessionService:    svc,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New failed: %v", err)
		}

		ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
		defer cancel()
		sess, events, err := r.RunLive(ctx, "user-1", "sess-nil", agent.LiveRunConfig{}, runner.WithLiveRequestQueue(nil))
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		sendDone := make(chan error, 1)
		go func() {
			sendDone <- sess.Send(agent.LiveRequest{Content: genai.NewContentFromText("via-nil-opt", genai.RoleUser)})
		}()

		var (
			lastErr   error
			sentClose bool
		)
		for ev, err := range events {
			if err != nil {
				lastErr = err
				continue
			}
			if !sentClose && ev != nil && ev.Content != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0].Text == "first" {
				sentClose = true
				select {
				case <-conn1Closed:
				case <-ctx.Done():
					t.Errorf("timed out waiting for conn 1 close: %v", ctx.Err())
					continue
				}
				// Holding the consumer on "first" blocks Flow.RunLive on
				// pushing "second" to outputCh until the reader goroutine has
				// read the peer 1006 close frame and parked on errChan.
				for !liveConnWorkersParkedInSelect() {
					select {
					case <-ctx.Done():
						t.Errorf("timed out waiting for reader goroutine to park 1006 on errChan: %v", ctx.Err())
						goto nextEvent
					case <-time.After(time.Millisecond):
					}
				}
				if err := sess.Send(agent.LiveRequest{Close: true}); err != nil {
					t.Errorf("sess.Send(Close: true) failed: %v", err)
				}
			nextEvent:
			}
		}
		if sendErr := <-sendDone; sendErr != nil {
			t.Fatalf("sess.Send(via-nil-opt) failed: %v", sendErr)
		}
		writeLocalZone()

		if got := connCount.Load(); got != 1 {
			t.Errorf("connCount = %d, want 1 (direct LiveSession.Send(Close: true) must suppress reconnects)", got)
		}
		closeErr, ok := errors.AsType[*websocket.CloseError](lastErr)
		if !ok || closeErr.Code != websocket.CloseAbnormalClosure {
			t.Errorf("lastErr = %v, want *websocket.CloseError with Code 1006", lastErr)
		}
		gotStored := persistedUserTextsAndRoles(t, svc, "app", "user-1", "sess-nil")
		if diff := cmp.Diff([]string{"user:via-nil-opt"}, gotStored); diff != "" {
			t.Errorf("persisted user events mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("direct_session_send_close_sentinel_ignores_content_and_function_call", func(t *testing.T) {
		connReady := make(chan struct{})
		connDone := make(chan struct{})
		var (
			readyOnce  sync.Once
			doneOnce   sync.Once
			wireFrames atomic.Int32
		)
		client, _ := startQueueTestLiveServer(t, func(connNum int, conn *websocket.Conn) {
			readyOnce.Do(func() { close(connReady) })
			defer doneOnce.Do(func() { close(connDone) })
			for {
				if _, _, err := conn.ReadMessage(); err != nil {
					return
				}
				wireFrames.Add(1)
			}
		})

		a, err := llmagent.New(llmagent.Config{
			Name:  "live_root",
			Model: &queueTestLiveLLM{client: client},
		})
		if err != nil {
			t.Fatalf("llmagent.New failed: %v", err)
		}
		svc := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             a,
			SessionService:    svc,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New failed: %v", err)
		}

		ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		defer cancel()
		sess, events, err := r.RunLive(ctx, "user-1", "sess-direct-close", agent.LiveRunConfig{})
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		select {
		case <-connReady:
		case <-ctx.Done():
			t.Fatalf("timed out waiting for live connection handshake: %v", ctx.Err())
		}
		err = sess.Send(agent.LiveRequest{
			Close: true,
			Content: &genai.Content{
				Role: genai.RoleUser,
				Parts: []*genai.Part{
					genai.NewPartFromText("on-close-not-saved"),
					{FunctionCall: &genai.FunctionCall{Name: "ignored_on_close"}},
				},
			},
		})
		if err != nil {
			t.Fatalf("sess.Send(Close: true with Content + FunctionCall) = %v, want nil", err)
		}

		var streamErr error
		for _, err := range events {
			if err != nil {
				streamErr = err
			}
		}
		_ = sess.Close()
		<-connDone
		writeLocalZone()

		if streamErr != nil {
			t.Errorf("streamErr = %v, want nil", streamErr)
		}
		if got := wireFrames.Load(); got != 0 {
			t.Errorf("wireFrames = %d, want 0", got)
		}
		if gotStored := persistedUserTextsAndRoles(t, svc, "app", "user-1", "sess-direct-close"); len(gotStored) != 0 {
			t.Errorf("persisted user events = %v, want empty", gotStored)
		}
	})
}

const queueLiveInvalidSetupChildEnv = "ADK_QUEUE_LIVE_INVALID_SETUP_CHILD"

func TestStartQueueTestLiveServer_ShutdownAndDisconnectSafety(t *testing.T) {
	t.Run("abandoned_mid_upgrade_and_mid_setup", func(t *testing.T) {
		client, connCount := startQueueTestLiveServer(t, func(_ int, conn *websocket.Conn) {
			blockQueueTestConn(conn)
		})
		wsURL := client.ClientConfig().HTTPOptions.BaseURL
		hostPort := strings.TrimPrefix(wsURL, "ws://")
		tcpAddr, err := net.ResolveTCPAddr("tcp", hostPort)
		if err != nil {
			t.Fatalf("ResolveTCPAddr(%q): %v", hostPort, err)
		}

		// Partial HTTP upgrade followed by immediate RST and clean FIN.
		for _, abortRST := range []bool{true, false} {
			tc, err := net.DialTCP("tcp", nil, tcpAddr)
			if err != nil {
				t.Fatalf("DialTCP partial: %v", err)
			}
			_, _ = tc.Write([]byte("GET / HTTP/1.1\r\nHost: " + hostPort + "\r\nUpgrade: websocket\r\n"))
			if abortRST {
				_ = tc.SetLinger(0)
			}
			_ = tc.Close()
		}

		// Complete HTTP upgrade followed immediately by RST/Close while closing == false.
		reqHeaders := "GET / HTTP/1.1\r\nHost: " + hostPort + "\r\n" +
			"Connection: Upgrade\r\nUpgrade: websocket\r\n" +
			"Sec-WebSocket-Version: 13\r\n" +
			"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
		for i := range 20 {
			tc, err := net.DialTCP("tcp", nil, tcpAddr)
			if err != nil {
				t.Fatalf("DialTCP complete[%d]: %v", i, err)
			}
			_ = tc.SetNoDelay(true)
			_, _ = tc.Write([]byte(reqHeaders))
			runtime.Gosched()
			if i%2 == 0 {
				_ = tc.SetLinger(0)
			}
			_, _ = tc.Write([]byte("\r\n"))
			if delay := time.Duration(i%4) * 5 * time.Microsecond; delay > 0 {
				time.Sleep(delay)
			} else {
				runtime.Gosched()
			}
			_ = tc.Close()
		}

		// Upgraded WebSocket closing via FIN and via RST before sending setup frame.
		wsFIN, _, err := websocket.DefaultDialer.Dial(wsURL, nil)
		if err != nil {
			t.Fatalf("wsFIN Dial: %v", err)
		}
		_ = wsFIN.Close()

		wsRST, _, err := websocket.DefaultDialer.Dial(wsURL, nil)
		if err != nil {
			t.Fatalf("wsRST Dial: %v", err)
		}
		if tc, ok := wsRST.NetConn().(*net.TCPConn); ok {
			_ = tc.SetLinger(0)
		}
		_ = wsRST.Close()

		// Upgraded WebSocket sending setup frame then immediately resetting before reading setupComplete.
		wsSetupRST, _, err := websocket.DefaultDialer.Dial(wsURL, nil)
		if err != nil {
			t.Fatalf("wsSetupRST Dial: %v", err)
		}
		_ = wsSetupRST.WriteMessage(websocket.TextMessage, []byte(`{"setup":{}}`))
		if tc, ok := wsSetupRST.NetConn().(*net.TCPConn); ok {
			_ = tc.SetLinger(0)
		}
		_ = wsSetupRST.Close()

		before := connCount.Load()
		wsOK, _, err := websocket.DefaultDialer.Dial(wsURL, nil)
		if err != nil {
			t.Fatalf("healthy probe Dial: %v", err)
		}
		defer func() { _ = wsOK.Close() }()
		if err := wsOK.WriteMessage(websocket.TextMessage, []byte(`{"setup":{}}`)); err != nil {
			t.Fatalf("healthy probe WriteMessage: %v", err)
		}
		if _, _, err := wsOK.ReadMessage(); err != nil {
			t.Fatalf("healthy probe ReadMessage: %v", err)
		}
		if connCount.Load() <= before {
			t.Errorf("connCount = %d after healthy probe, want > %d", connCount.Load(), before)
		}
	})

	t.Run("immediate_post_dial_return_joins_handlers_and_closes_half_open_http", func(t *testing.T) {
		var (
			outerMu    sync.Mutex
			outerConns []*websocket.Conn
			rawTCP     *net.TCPConn
			dialWG     sync.WaitGroup
		)
		defer func() {
			dialWG.Wait()
			if rawTCP != nil {
				_ = rawTCP.Close()
			}
			outerMu.Lock()
			for _, c := range outerConns {
				_ = c.Close()
			}
			outerMu.Unlock()
		}()

		inServeConn := make(chan struct{})
		var serveOnce sync.Once
		start := time.Now()
		t.Run("ephemeral_subtest", func(t *testing.T) {
			client, _ := startQueueTestLiveServer(t, func(_ int, conn *websocket.Conn) {
				serveOnce.Do(func() { close(inServeConn) })
				blockQueueTestConn(conn)
			})
			wsURL := client.ClientConfig().HTTPOptions.BaseURL
			hostPort := strings.TrimPrefix(wsURL, "ws://")
			tcpAddr, err := net.ResolveTCPAddr("tcp", hostPort)
			if err != nil {
				t.Fatalf("ResolveTCPAddr(%q): %v", hostPort, err)
			}

			// Half-open HTTP connection (partial headers) held open across subtest return:
			// ts.CloseClientConnections() must tear it down without waiting 5s in ts.Close().
			rawTCP, err = net.DialTCP("tcp", nil, tcpAddr)
			if err != nil {
				t.Fatalf("rawTCP DialTCP: %v", err)
			}
			_, _ = rawTCP.Write([]byte("GET / HTTP/1.1\r\nHost: " + hostPort + "\r\n"))

			// Upgraded WebSocket closed via defer (as `defer sess.Close()` does in
			// callers): function defers run before t.Cleanup sets closing=true.
			wsDeferredClose, _, err := websocket.DefaultDialer.DialContext(t.Context(), wsURL, nil)
			if err != nil {
				t.Fatalf("wsDeferredClose DialContext: %v", err)
			}
			defer func() {
				_ = wsDeferredClose.Close()
				time.Sleep(2 * time.Millisecond)
			}()

			// Upgraded WebSocket parked in ReadMessage(setup) across subtest return.
			wsPendingSetup, _, err := websocket.DefaultDialer.Dial(wsURL, nil)
			if err != nil {
				t.Fatalf("wsPendingSetup Dial: %v", err)
			}
			outerMu.Lock()
			outerConns = append(outerConns, wsPendingSetup)
			outerMu.Unlock()

			// Upgraded WebSocket parked in serveConn across subtest return.
			wsInServe, _, err := websocket.DefaultDialer.Dial(wsURL, nil)
			if err != nil {
				t.Fatalf("wsInServe Dial: %v", err)
			}
			outerMu.Lock()
			outerConns = append(outerConns, wsInServe)
			outerMu.Unlock()
			if err := wsInServe.WriteMessage(websocket.TextMessage, []byte(`{"setup":{}}`)); err != nil {
				t.Fatalf("wsInServe WriteMessage: %v", err)
			}
			if _, _, err := wsInServe.ReadMessage(); err != nil {
				t.Fatalf("wsInServe ReadMessage: %v", err)
			}
			<-inServeConn

			for range 4 {
				dialWG.Go(func() {
					c, _, err := websocket.DefaultDialer.Dial(wsURL, nil)
					if err != nil {
						return
					}
					_ = c.WriteMessage(websocket.TextMessage, []byte(`{"setup":{}}`))
					_ = c.Close()
				})
			}
		})
		if elapsed := time.Since(start); elapsed >= 4*time.Second {
			t.Errorf("subtest cleanup took %v, want fast teardown without 5s httptest.Server block", elapsed)
		}

		dialWG.Wait()
		if rawTCP != nil {
			_ = rawTCP.Close()
			rawTCP = nil
		}
		outerMu.Lock()
		for _, c := range outerConns {
			if tc, ok := c.NetConn().(*net.TCPConn); ok {
				_ = tc.SetLinger(0)
			}
			_ = c.Close()
		}
		outerConns = nil
		outerMu.Unlock()
	})
}

func TestStartQueueTestLiveServer_InvalidSetupJSONFails(t *testing.T) {
	if os.Getenv(queueLiveInvalidSetupChildEnv) == "1" {
		client, _ := startQueueTestLiveServer(t, func(int, *websocket.Conn) {})
		wsURL := client.ClientConfig().HTTPOptions.BaseURL
		wsConn, _, err := websocket.DefaultDialer.Dial(wsURL, nil)
		if err != nil {
			t.Fatalf("Dial: %v", err)
		}
		defer func() { _ = wsConn.Close() }()
		if err := wsConn.WriteMessage(websocket.TextMessage, []byte("not-valid-json{{{")); err != nil {
			t.Fatalf("WriteMessage: %v", err)
		}
		_ = wsConn.SetReadDeadline(time.Now().Add(200 * time.Millisecond))
		_, _, _ = wsConn.ReadMessage()
		return
	}

	cmd := exec.CommandContext(
		t.Context(),
		os.Args[0],
		"-test.run=^TestStartQueueTestLiveServer_InvalidSetupJSONFails$",
		"-test.v",
		"-test.count=1",
	)
	cmd.Env = append(os.Environ(), queueLiveInvalidSetupChildEnv+"=1")
	out, err := cmd.CombinedOutput()
	if err == nil {
		t.Fatalf("child test succeeded on invalid JSON setup frame, want failure via protocolErrs:\n%s", out)
	}
	output := string(out)
	if !strings.Contains(output, "setup frame is not valid JSON") {
		t.Errorf("child output missing protocolErrs message:\n%s", output)
	}
	if strings.Contains(output, "panic:") {
		t.Errorf("child test panicked:\n%s", output)
	}
}

// When BeforeAgentCallback bypasses a live workflow LlmAgent node (node1),
// closedLiveSession.Send returns io.EOF so forwardLiveRequests returns any
// dequeued LiveRequest via requests.Return for the downstream live LlmAgent
// node (node2).
// Fails when closedLiveSession.Send returns nil instead of io.EOF, causing
// forwardLiveRequests on bypassed node1 to consume "hello node2".
func summarizeLiveWireFrame(t *testing.T, raw []byte) string {
	t.Helper()
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil {
		t.Fatalf("unmarshaling wire frame %s: %v", raw, err)
	}
	if cc, ok := obj["clientContent"].(map[string]any); ok {
		tc, _ := cc["turnComplete"].(bool)
		var partsDesc []string
		if turns, ok := cc["turns"].([]any); ok {
			for _, tr := range turns {
				tm, _ := tr.(map[string]any)
				role, _ := tm["role"].(string)
				parts, _ := tm["parts"].([]any)
				for _, p := range parts {
					pm, _ := p.(map[string]any)
					if txt, hasTxt := pm["text"].(string); hasTxt {
						partsDesc = append(partsDesc, fmt.Sprintf("%s:%s", role, txt))
					} else {
						partsDesc = append(partsDesc, fmt.Sprintf("%s:part", role))
					}
				}
			}
		}
		return fmt.Sprintf("cc(tc=%v,%s)", tc, strings.Join(partsDesc, "|"))
	}
	if tr, ok := obj["toolResponse"].(map[string]any); ok {
		var names []string
		if frs, ok := tr["functionResponses"].([]any); ok {
			for _, f := range frs {
				fm, _ := f.(map[string]any)
				id, _ := fm["id"].(string)
				name, _ := fm["name"].(string)
				names = append(names, id+":"+name)
			}
		}
		return fmt.Sprintf("tool(%s)", strings.Join(names, "|"))
	}
	if ri, ok := obj["realtimeInput"].(map[string]any); ok {
		if _, ok := ri["activityStart"]; ok {
			return "rt(activityStart)"
		}
		if _, ok := ri["activityEnd"]; ok {
			return "rt(activityEnd)"
		}
		if ase, _ := ri["audioStreamEnd"].(bool); ase {
			return "rt(audioStreamEnd)"
		}
		return "rt(other)"
	}
	return "unknown"
}

type failingUserAppendService struct {
	session.Service
	onUserAppend func() error
}

func (s *failingUserAppendService) AppendEvent(ctx context.Context, sess session.Session, ev *session.Event) error {
	if ev != nil && ev.Author == "user" && s.onUserAppend != nil {
		if err := s.onUserAppend(); err != nil {
			return err
		}
	}
	return s.Service.AppendEvent(ctx, sess, ev)
}

func TestRunner_RunLive_SendAppendFailureKeepsSessionOpen(t *testing.T) {
	var (
		wireMu     sync.Mutex
		wireFrames []string
	)
	connClosed := make(chan struct{})
	client, _ := startQueueTestLiveServer(t, func(connNum int, conn *websocket.Conn) {
		defer close(connClosed)
		for {
			_, raw, err := conn.ReadMessage()
			if err != nil {
				return
			}
			summary := summarizeLiveWireFrame(t, raw)
			wireMu.Lock()
			wireFrames = append(wireFrames, summary)
			wireMu.Unlock()
		}
	})

	ag, err := llmagent.New(llmagent.Config{
		Name:  "append_failure_agent",
		Model: &queueTestLiveLLM{client: client},
	})
	if err != nil {
		t.Fatalf("llmagent.New failed: %v", err)
	}

	errDiskFull := errors.New("disk full on first user send")
	var userAppends atomic.Int32
	baseSvc := session.InMemoryService()
	svc := &failingUserAppendService{
		Service: baseSvc,
		onUserAppend: func() error {
			if userAppends.Add(1) == 1 {
				return errDiskFull
			}
			return nil
		},
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: ag, SessionService: svc, AutoCreateSession: true})
	if err != nil {
		t.Fatalf("runner.New failed: %v", err)
	}

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	sess, events, err := r.RunLive(ctx, "user-1", "sess-append-failure", agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	sendDone := make(chan struct{})
	var firstErr, secondErr, closeErr error
	go func() {
		defer close(sendDone)
		firstErr = sess.Send(agent.LiveRequest{
			Content:    genai.NewContentFromText("dropped", genai.RoleUser),
			StateDelta: map[string]any{"dropped": "yes"},
		})
		secondErr = sess.Send(agent.LiveRequest{
			Content:    genai.NewContentFromText("accepted", genai.RoleUser),
			StateDelta: map[string]any{"accepted": "yes"},
		})
		closeErr = sess.Send(agent.LiveRequest{Close: true})
	}()

	for _, evErr := range events {
		if evErr != nil && !isQueueLiveServerDisconnect(evErr) {
			_ = sess.Close()
			<-sendDone
			t.Fatalf("RunLive stream error: %v", evErr)
		}
	}
	<-sendDone
	<-connClosed

	if !errors.Is(firstErr, errDiskFull) {
		t.Errorf("first sess.Send error = %v, want wrapping %v", firstErr, errDiskFull)
	}
	if secondErr != nil {
		t.Errorf("second sess.Send error = %v, want nil (live session must stay open after a failed append)", secondErr)
	}
	if closeErr != nil {
		t.Errorf("close sess.Send error = %v, want nil", closeErr)
	}

	wireMu.Lock()
	gotWire := slices.Clone(wireFrames)
	wireMu.Unlock()
	if diff := cmp.Diff([]string{"cc(tc=true,user:accepted)"}, gotWire); diff != "" {
		t.Errorf("wire frames mismatch (-want +got):\n%s", diff)
	}

	if diff := cmp.Diff([]string{"user:accepted"}, persistedUserTextsAndRoles(t, baseSvc, "app", "user-1", "sess-append-failure")); diff != "" {
		t.Errorf("persisted user events mismatch (-want +got):\n%s", diff)
	}
	gotSess, err := baseSvc.Get(ctx, &session.GetRequest{AppName: "app", UserID: "user-1", SessionID: "sess-append-failure"})
	if err != nil {
		t.Fatalf("session.Get failed: %v", err)
	}
	if diff := cmp.Diff(map[string]any{"accepted": "yes"}, maps.Collect(gotSess.Session.State().All())); diff != "" {
		t.Errorf("persisted state mismatch (-want +got):\n%s", diff)
	}
}

func TestRunner_RunLive_RejectsFunctionCallBeforeApplyingStateDelta(t *testing.T) {
	connClosed := make(chan struct{})
	client, _ := startQueueTestLiveServer(t, func(connNum int, conn *websocket.Conn) {
		defer close(connClosed)
		blockQueueTestConn(conn)
	})

	ag, err := llmagent.New(llmagent.Config{Name: "fc_guard_agent", Model: &queueTestLiveLLM{client: client}})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{AppName: "app", Agent: ag, SessionService: svc, AutoCreateSession: true})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	sess, events, err := r.RunLive(ctx, "user-1", "sess-fc-direct", agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive: %v", err)
	}
	defer func() { _ = sess.Close() }()

	invalidReqs := []agent.LiveRequest{
		{
			Content:    &genai.Content{Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "fc1"}}}},
			Partial:    true,
			StateDelta: map[string]any{"poison": "p1"},
		},
		{
			Content: &genai.Content{
				Parts: []*genai.Part{
					{FunctionResponse: &genai.FunctionResponse{ID: "1", Name: "fn", Response: map[string]any{"ok": true}}},
					{FunctionCall: &genai.FunctionCall{Name: "fc2"}},
				},
			},
			StateDelta: map[string]any{"poison": "p2"},
		},
		{
			Content:    &genai.Content{Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "fc3"}}}},
			StateDelta: map[string]any{"poison": "p3"},
		},
	}

	errCh := make(chan error, 1)
	go func() {
		for _, bad := range invalidReqs {
			sendErr := sess.Send(bad)
			if sendErr == nil || !strings.Contains(sendErr.Error(), "cannot contain function calls") {
				errCh <- fmt.Errorf("sess.Send(%+v) = %v, want runner.ErrInvalidMessage", bad, sendErr)
				return
			}
		}
		if sendErr := sess.Send(agent.LiveRequest{
			Content:    &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{nil}},
			StateDelta: map[string]any{"clean": "ok"},
		}); sendErr != nil {
			errCh <- fmt.Errorf("sess.Send(all-nil parts) = %v, want nil", sendErr)
			return
		}
		if sendErr := sess.Send(agent.LiveRequest{Close: true}); sendErr != nil {
			errCh <- fmt.Errorf("sess.Send(Close) = %v, want nil", sendErr)
			return
		}
		errCh <- nil
	}()

	for _, evErr := range events {
		if evErr != nil && !isQueueLiveServerDisconnect(evErr) {
			t.Fatalf("stream error: %v", evErr)
		}
	}
	if sendCheckErr := <-errCh; sendCheckErr != nil {
		t.Fatal(sendCheckErr)
	}
	<-connClosed

	gotSess, err := svc.Get(ctx, &session.GetRequest{AppName: "app", UserID: "user-1", SessionID: "sess-fc-direct"})
	if err != nil {
		t.Fatalf("svc.Get: %v", err)
	}
	gotState := maps.Collect(gotSess.Session.State().All())
	if diff := cmp.Diff(map[string]any{"clean": "ok"}, gotState); diff != "" {
		t.Errorf("persisted state mismatch (-want +got):\n%s", diff)
	}
	var userEvents []*session.Event
	for ev := range gotSess.Session.Events().All() {
		if ev.Author == "user" {
			userEvents = append(userEvents, ev)
		}
	}
	if len(userEvents) != 1 || userEvents[0].Content != nil {
		t.Errorf("userEvents = %+v, want 1 content-less event", userEvents)
	}

	// Queue path: invalid FunctionCall on queue dequeue rejects before persisting poison StateDelta.
	qClient, _ := startQueueTestLiveServer(t, func(connNum int, conn *websocket.Conn) {
		blockQueueTestConn(conn)
	})
	qAg, _ := llmagent.New(llmagent.Config{Name: "fc_guard_q_agent", Model: &queueTestLiveLLM{client: qClient}})
	qRunner, _ := runner.New(runner.Config{AppName: "app", Agent: qAg, SessionService: svc, AutoCreateSession: true})
	q := agent.NewLiveRequestQueue()
	q.Send(agent.LiveRequest{
		Content:    &genai.Content{Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "fc_q"}}}},
		Partial:    true,
		StateDelta: map[string]any{"poison": "q"},
	})
	qSess, qEvents, err := qRunner.RunLive(ctx, "user-1", "sess-fc-queue", agent.LiveRunConfig{}, runner.WithLiveRequestQueue(q))
	if err != nil {
		t.Fatalf("RunLive(queue): %v", err)
	}
	defer func() { _ = qSess.Close() }()
	var qStreamErr error
	for _, evErr := range qEvents {
		if evErr != nil {
			qStreamErr = evErr
		}
	}
	if qStreamErr == nil || !strings.Contains(qStreamErr.Error(), "cannot contain function calls") {
		t.Errorf("queue stream error = %v, want runner.ErrInvalidMessage", qStreamErr)
	}
	gotQSess, err := svc.Get(ctx, &session.GetRequest{AppName: "app", UserID: "user-1", SessionID: "sess-fc-queue"})
	if err != nil {
		t.Fatalf("svc.Get(sess-fc-queue): %v", err)
	}
	if gotQSess.Session.Events().Len() != 0 {
		t.Errorf("sess-fc-queue Events().Len() = %d, want 0", gotQSess.Session.Events().Len())
	}
	if _, err := gotQSess.Session.State().Get("poison"); !errors.Is(err, session.ErrStateKeyNotExist) {
		t.Errorf("poison key unexpectedly persisted on queue path: err=%v", err)
	}
}

func TestRunner_RunLive_ClonesStateDeltaAgainstCallerMutation(t *testing.T) {
	connClosed := make(chan struct{})
	client, _ := startQueueTestLiveServer(t, func(connNum int, conn *websocket.Conn) {
		defer close(connClosed)
		blockQueueTestConn(conn)
	})

	ag, err := llmagent.New(llmagent.Config{Name: "clone_delta_agent", Model: &queueTestLiveLLM{client: client}})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{AppName: "app", Agent: ag, SessionService: svc, AutoCreateSession: true})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	q := agent.NewLiveRequestQueue()
	callerMap1 := map[string]any{"k1": "initial-1"}
	q.Send(agent.LiveRequest{StateDelta: callerMap1})
	callerMap1["k1"] = "corrupted-1"
	callerMap1["extra1"] = "bad"

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	sess, events, err := r.RunLive(ctx, "user-1", "sess-clone-delta", agent.LiveRunConfig{}, runner.WithLiveRequestQueue(q))
	if err != nil {
		t.Fatalf("RunLive: %v", err)
	}
	defer func() { _ = sess.Close() }()

	doneMut := make(chan struct{})
	go func() {
		defer close(doneMut)
		callerMap2 := map[string]any{"k2": "initial-2"}
		if sendErr := sess.Send(agent.LiveRequest{
			Content:    genai.NewContentFromText("hi", genai.RoleUser),
			StateDelta: callerMap2,
		}); sendErr != nil {
			t.Errorf("sess.Send: %v", sendErr)
			return
		}
		for i := range 20 {
			callerMap2["k2"] = fmt.Sprintf("corrupted-%d", i)
			callerMap2[fmt.Sprintf("extra-%d", i)] = i
		}
		_ = sess.Send(agent.LiveRequest{Close: true})
	}()

	for _, evErr := range events {
		if evErr != nil && !isQueueLiveServerDisconnect(evErr) {
			t.Fatalf("stream error: %v", evErr)
		}
	}
	<-doneMut
	<-connClosed

	gotSess, err := svc.Get(ctx, &session.GetRequest{AppName: "app", UserID: "user-1", SessionID: "sess-clone-delta"})
	if err != nil {
		t.Fatalf("svc.Get: %v", err)
	}
	gotState := maps.Collect(gotSess.Session.State().All())
	wantState := map[string]any{"k1": "initial-1", "k2": "initial-2"}
	if diff := cmp.Diff(wantState, gotState); diff != "" {
		t.Errorf("persisted state mismatch (-want +got):\n%s", diff)
	}
	for ev := range gotSess.Session.Events().All() {
		if ev.Author != "user" {
			continue
		}
		if v, ok := ev.Actions.StateDelta["k1"]; ok && v != "initial-1" {
			t.Errorf("event StateDelta[k1] = %v, want initial-1", v)
		}
		if v, ok := ev.Actions.StateDelta["k2"]; ok && v != "initial-2" {
			t.Errorf("event StateDelta[k2] = %v, want initial-2", v)
		}
	}
}

func writeLocalZone() {
	old := time.Local
	time.Local = time.FixedZone("live-join-test", 3600)
	time.Local = old
}

type sendAndRecordStubSession struct {
	onSend func(agent.LiveRequest) error
	done   chan struct{}
	once   sync.Once
}

func (s *sendAndRecordStubSession) Send(req agent.LiveRequest) error {
	_, err := s.SendAndRecord(req)
	return err
}

func (s *sendAndRecordStubSession) SendAndRecord(req agent.LiveRequest) (bool, error) {
	if s.onSend != nil {
		if err := s.onSend(req); err != nil {
			return false, err
		}
		return true, nil
	}
	return false, nil
}

func (s *sendAndRecordStubSession) Close() error {
	s.once.Do(func() { close(s.done) })
	return nil
}

type plainLiveStubSession struct {
	errRefuse error
	done      chan struct{}
	once      sync.Once
}

func (s *plainLiveStubSession) Send(req agent.LiveRequest) error {
	if req.StateDelta["refuse"] == true {
		return s.errRefuse
	}
	return nil
}

func (s *plainLiveStubSession) Close() error {
	s.once.Do(func() { close(s.done) })
	return nil
}

func TestRunnerAndSequentialLiveSession_StateDeltaPartialAndPumpJoin(t *testing.T) {
	t.Run("send_and_record_delegation_and_refused_send", func(t *testing.T) {
		sub1Ready := make(chan struct{})
		sub1Stub := &sendAndRecordStubSession{done: make(chan struct{})}
		sub2Ready := make(chan struct{})
		errRefused := errors.New("custom refusal")
		sub2Stub := &plainLiveStubSession{errRefuse: errRefused, done: make(chan struct{})}

		sub1, err := agent.New(agent.Config{
			Name: "sub1",
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				rc := runconfig.FromContext(ic)
				sub1Stub.onSend = rc.OnLiveRequestSend
				return sub1Stub, func(func(*session.Event, error) bool) {
					close(sub1Ready)
					<-sub1Stub.done
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("agent.New(sub1): %v", err)
		}

		var inMemTempVal any
		sub2, err := agent.New(agent.Config{
			Name: "sub2",
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				return sub2Stub, func(func(*session.Event, error) bool) {
					inMemTempVal, _ = ic.Session().State().Get("temp:t1")
					close(sub2Ready)
					<-sub2Stub.done
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("agent.New(sub2): %v", err)
		}

		seqRoot, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{
				Name:      "seq_root",
				SubAgents: []agent.Agent{sub1, sub2},
			},
		})
		if err != nil {
			t.Fatalf("sequentialagent.New: %v", err)
		}

		svc := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             seqRoot,
			SessionService:    svc,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()
		sess, events, err := r.RunLive(ctx, "u1", "s1", agent.LiveRunConfig{})
		if err != nil {
			t.Fatalf("RunLive: %v", err)
		}

		if sendErr := sess.Send(agent.LiveRequest{StateDelta: map[string]any{"pre_start": "bad"}}); sendErr == nil {
			t.Fatalf("Send before iteration started succeeded, want error")
		}

		iterDone := make(chan error, 1)
		go func() {
			for _, evErr := range events {
				if evErr != nil {
					iterDone <- evErr
					return
				}
			}
			iterDone <- nil
		}()

		<-sub1Ready
		if err := sess.Send(agent.LiveRequest{
			Content:    genai.NewContentFromText("partial-1", genai.RoleUser),
			Partial:    true,
			StateDelta: map[string]any{"s1_partial": "v1"},
		}); err != nil {
			t.Fatalf("Send(s1_partial): %v", err)
		}
		if err := sess.Send(agent.LiveRequest{
			Content:    genai.NewContentFromText("hello-s1", genai.RoleUser),
			Partial:    false,
			StateDelta: map[string]any{"s1_full": "v2", "temp:t1": "tv"},
		}); err != nil {
			t.Fatalf("Send(s1_full): %v", err)
		}
		if err := sess.Send(agent.LiveRequest{
			Content: genai.NewContentFromText("partial-no-delta", genai.RoleUser),
			Partial: true,
		}); err != nil {
			t.Fatalf("Send(partial-no-delta): %v", err)
		}
		_ = sub1Stub.Close()

		<-sub2Ready
		if sendErr := sess.Send(agent.LiveRequest{StateDelta: map[string]any{"refuse": true}}); !errors.Is(sendErr, errRefused) {
			t.Fatalf("refused Send error = %v, want %v", sendErr, errRefused)
		}
		if err := sess.Send(agent.LiveRequest{
			Close:      true,
			StateDelta: map[string]any{"closed": "ok"},
		}); err != nil {
			t.Fatalf("Send(Close+StateDelta): %v", err)
		}
		_ = sub2Stub.Close()

		if err := <-iterDone; err != nil {
			t.Fatalf("events stream error: %v", err)
		}
		if inMemTempVal != "tv" {
			t.Errorf("in-memory temp:t1 = %v, want %q", inMemTempVal, "tv")
		}

		gotSess, err := svc.Get(ctx, &session.GetRequest{AppName: "app", UserID: "u1", SessionID: "s1"})
		if err != nil {
			t.Fatalf("svc.Get: %v", err)
		}
		if gotSess.Session.Events().Len() != 3 {
			t.Fatalf("persisted Events().Len() = %d, want 3", gotSess.Session.Events().Len())
		}
		ev0 := gotSess.Session.Events().At(0)
		ev1 := gotSess.Session.Events().At(1)
		ev2 := gotSess.Session.Events().At(2)
		if ev0.Content != nil || !cmp.Equal(map[string]any{"s1_partial": "v1"}, ev0.Actions.StateDelta) {
			t.Errorf("ev0 = (Content=%+v, StateDelta=%v), want nil Content and {s1_partial:v1}", ev0.Content, ev0.Actions.StateDelta)
		}
		if ev1.Content == nil || ev1.Content.Parts[0].Text != "hello-s1" || !cmp.Equal(map[string]any{"s1_full": "v2"}, ev1.Actions.StateDelta) {
			t.Errorf("ev1 = (Content=%+v, StateDelta=%v), want hello-s1 and {s1_full:v2}", ev1.Content, ev0.Actions.StateDelta)
		}
		if ev2.Content != nil || !cmp.Equal(map[string]any{"closed": "ok"}, ev2.Actions.StateDelta) {
			t.Errorf("ev2 = (Content=%+v, StateDelta=%v), want nil Content and {closed:ok}", ev2.Content, ev2.Actions.StateDelta)
		}
		for _, forbidden := range []string{"pre_start", "refuse"} {
			if _, err := gotSess.Session.State().Get(forbidden); !errors.Is(err, session.ErrStateKeyNotExist) {
				t.Errorf("state[%q] unexpectedly persisted (err=%v)", forbidden, err)
			}
		}
	})

	t.Run("context_queue_on_runner_run_live_and_locked_runner_queue", func(t *testing.T) {
		var clearedRC *runconfig.RunConfig
		queueReaderSub, _ := agent.New(agent.Config{
			Name: "queue_reader_sub",
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				rc := runconfig.FromContext(ic)
				return &plainLiveStubSession{done: make(chan struct{})}, func(yield func(*session.Event, error) bool) {
					if rc == nil || rc.LiveRequestQueue == nil || rc.OnLiveRequestRead == nil {
						yield(nil, fmt.Errorf("missing queue or OnLiveRequestRead on rc: %+v", rc))
						return
					}
					for {
						req, err := rc.LiveRequestQueue.Get(ic)
						if err != nil {
							yield(nil, err)
							return
						}
						if err := rc.OnLiveRequestRead(&req); err != nil {
							yield(nil, err)
							return
						}
						if req.Close {
							return
						}
					}
				}, nil
			},
		})
		clearedLeaf, _ := agent.New(agent.Config{
			Name: "cleared_leaf",
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				clearedRC = runconfig.FromContext(ic)
				return &plainLiveStubSession{done: make(chan struct{})}, func(func(*session.Event, error) bool) {}, nil
			},
		})
		clearedInnerSeq, _ := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{Name: "cleared_inner_seq", SubAgents: []agent.Agent{clearedLeaf}},
		})
		clearWrapper, _ := agent.New(agent.Config{
			Name: "clear_wrapper",
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				cNil := agent.WithLiveRequestQueue(ic, nil)
				return agent.RunLive(ic.WithICDelta(&agent.InvocationContextDelta{Context: &cNil}), clearedInnerSeq)
			},
		})
		seqRoot, _ := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{Name: "seq_ctx_q", SubAgents: []agent.Agent{clearWrapper, queueReaderSub}},
		})

		svc := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             seqRoot,
			SessionService:    svc,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		qCtx := agent.NewLiveRequestQueue()
		qCtx.Send(agent.LiveRequest{
			Content:    genai.NewContentFromText("q-msg", genai.RoleUser),
			StateDelta: map[string]any{"q": "1"},
		})
		qCtx.Send(agent.LiveRequest{
			Close:      true,
			StateDelta: map[string]any{"q_close": "2"},
		})
		qCtx.Send(agent.LiveRequest{
			Content:    genai.NewContentFromText("unread-q", genai.RoleUser),
			StateDelta: map[string]any{"unread_q": "never"},
		})

		ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), qCtx), 5*time.Second)
		defer cancel()
		sess, events, err := r.RunLive(ctx, "u1", "s2", agent.LiveRunConfig{})
		if err != nil {
			t.Fatalf("RunLive: %v", err)
		}
		if err := sess.Send(agent.LiveRequest{
			Content:    genai.NewContentFromText("unread-send", genai.RoleUser),
			StateDelta: map[string]any{"unread_send": "never"},
		}); err != nil {
			t.Fatalf("sess.Send behind close sentinel: %v", err)
		}
		for _, evErr := range events {
			if evErr != nil {
				t.Fatalf("events error: %v", evErr)
			}
		}

		if clearedRC == nil || !clearedRC.RunnerManagedLive || clearedRC.LiveRequestQueue != nil {
			t.Errorf("clearedRC = %+v, want non-nil with RunnerManagedLive=true and LiveRequestQueue=nil", clearedRC)
		}
		gotSess, err := svc.Get(ctx, &session.GetRequest{AppName: "app", UserID: "u1", SessionID: "s2"})
		if err != nil {
			t.Fatalf("svc.Get(s2): %v", err)
		}
		if gotSess.Session.Events().Len() != 2 {
			t.Fatalf("s2 Events().Len() = %d, want 2", gotSess.Session.Events().Len())
		}
		for _, k := range []string{"unread_q", "unread_send"} {
			if _, err := gotSess.Session.State().Get(k); !errors.Is(err, session.ErrStateKeyNotExist) {
				t.Errorf("s2 state[%q] unexpectedly persisted", k)
			}
		}

		// RunnerQueueLocked ignores context queue when runner.WithLiveRequestQueue is supplied.
		qLocked := agent.NewLiveRequestQueue()
		qLocked.Send(agent.LiveRequest{Close: true, StateDelta: map[string]any{"locked": "yes"}})
		sessLocked, eventsLocked, err := r.RunLive(ctx, "u1", "s3", agent.LiveRunConfig{}, runner.WithLiveRequestQueue(qLocked))
		if err != nil {
			t.Fatalf("RunLive(locked): %v", err)
		}
		defer func() { _ = sessLocked.Close() }()
		for _, evErr := range eventsLocked {
			if evErr != nil {
				t.Fatalf("eventsLocked error: %v", evErr)
			}
		}
		gotLocked, err := svc.Get(ctx, &session.GetRequest{AppName: "app", UserID: "u1", SessionID: "s3"})
		if err != nil {
			t.Fatalf("svc.Get(s3): %v", err)
		}
		if v, err := gotLocked.Session.State().Get("locked"); err != nil || v != "yes" {
			t.Errorf("s3 state[locked] = (%v, %v), want (yes, nil)", v, err)
		}
	})
}
