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

package llminternal

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

// fakeLiveModel implements model.LLM plus the Client() accessor RunLive
// type-asserts on, backed by a genai client pointed at a fake websocket server.
type fakeLiveModel struct {
	client *genai.Client
}

func (m *fakeLiveModel) Name() string { return "test-live-model" }

func (*fakeLiveModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *fakeLiveModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {}
}

func (m *fakeLiveModel) Client() *genai.Client { return m.client }

const serverContentPong = `{"serverContent":{"modelTurn":{"parts":[{"text":"pong"}],"role":"model"},"turnComplete":true}}`

const serverContentThanks = `{"serverContent":{"modelTurn":{"parts":[{"text":"thanks"}],"role":"model"},"turnComplete":true}}`

// startFakeLiveServer runs a Gemini Live wire-protocol fake: it upgrades the
// websocket, consumes the client's setup frame, replies {"setupComplete":{}},
// then hands the connection to serveConn with a 1-based connection number.
// When serveConn returns, the connection is hard-closed (no close handshake).
func startFakeLiveServer(t *testing.T, serveConn func(connNum int, conn *websocket.Conn)) (*genai.Client, *atomic.Int32) {
	t.Helper()
	client, connCount, _ := startClosableLiveServer(t, serveConn)
	return client, connCount
}

// startClosableLiveServer is startFakeLiveServer plus a func that stops the
// server accepting new connections, so a test can turn a working endpoint into
// one that refuses every later dial. It closes the listener rather than the
// server, which needs no in-flight connection to have finished first.
func startClosableLiveServer(t *testing.T, serveConn func(connNum int, conn *websocket.Conn)) (*genai.Client, *atomic.Int32, func()) {
	t.Helper()
	return startLiveServerWithSetup(t, func(int, []byte) {}, serveConn)
}

// startLiveServerWithSetup is startClosableLiveServer plus onSetup, which
// receives each connection's setup frame before setupComplete is sent.
func startLiveServerWithSetup(t *testing.T, onSetup func(connNum int, frame []byte), serveConn func(connNum int, conn *websocket.Conn)) (*genai.Client, *atomic.Int32, func()) {
	t.Helper()
	var upgrader websocket.Upgrader
	var connCount atomic.Int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			t.Errorf("websocket upgrade failed: %v", err)
			return
		}
		defer func() { _ = conn.Close() }()
		// Count before the setup exchange: a client that saw setupComplete is
		// then guaranteed to observe this connection in the count.
		connNum := int(connCount.Add(1))
		_, setupFrame, err := conn.ReadMessage()
		if err != nil {
			t.Errorf("reading setup frame failed: %v", err)
			return
		}
		onSetup(connNum, setupFrame)
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			t.Errorf("writing setupComplete failed: %v", err)
			return
		}
		serveConn(connNum, conn)
	}))
	t.Cleanup(ts.Close)

	client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("NewClient failed: %v", err)
	}
	return client, &connCount, func() { _ = ts.Listener.Close() }
}

// waitForConns blocks until the fake server has accepted at least n
// connections, failing the test rather than hanging if it never does.
func waitForConns(t *testing.T, connCount *atomic.Int32, n int32) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if connCount.Load() >= n {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("server accepted %d connections, want at least %d", connCount.Load(), n)
}

// blockUntilClientCloses parks the fake connection until the client tears it
// down, so an idle server never triggers a spurious reconnect.
func blockUntilClientCloses(conn *websocket.Conn) {
	for {
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
	}
}

// runLiveStacks returns the goroutine stacks still parked inside RunLive's
// run/connection loops, and their count.
func runLiveStacks() (int, string) {
	// runtime.Stack silently truncates when the dump outgrows buf, which would
	// hide leaked goroutines and turn this helper into a false pass. Grow until
	// the whole dump fits.
	buf := make([]byte, 1<<20)
	var n int
	for {
		n = runtime.Stack(buf, true)
		if n < len(buf) {
			break
		}
		buf = make([]byte, 2*len(buf))
	}
	var leaked []string
	for g := range strings.SplitSeq(string(buf[:n]), "\n\n") {
		if strings.Contains(g, "llminternal.(*Flow).RunLive") ||
			strings.Contains(g, "llminternal.(*liveRun).") ||
			strings.Contains(g, "llminternal.(*liveConnLoop).") {
			leaked = append(leaked, g)
		}
	}
	return len(leaked), strings.Join(leaked, "\n\n")
}

// assertNoRunLiveLeak fails if this test left more RunLive goroutines behind
// than existed at its start. The baseline keeps a leak (a permanently blocked
// goroutine) in one subtest from failing every subsequent subtest too.
func assertNoRunLiveLeak(t *testing.T, baseline int) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	var count int
	var stacks string
	for time.Now().Before(deadline) {
		count, stacks = runLiveStacks()
		if count <= baseline {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("leaked %d RunLive goroutines (baseline %d):\n%s", count-baseline, baseline, stacks)
}

func newLiveInvocationContext(t *testing.T) (agent.InvocationContext, context.CancelFunc) {
	t.Helper()
	testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
	if err != nil {
		t.Fatalf("agent.New failed: %v", err)
	}
	baseCtx, cancel := context.WithCancel(t.Context())
	ctx := icontext.NewInvocationContext(
		runconfig.ToContext(baseCtx, &runconfig.RunConfig{
			StreamingMode: runconfig.StreamingModeBidi,
			Live:          &agent.LiveRunConfig{},
		}),
		icontext.InvocationContextParams{Agent: testAgent},
	)
	return ctx, cancel
}

// liveConfigProcessor is the minimal request processor RunLive needs: it
// populates req.Config, which RunLive dereferences to build the connect config.
func liveConfigProcessor(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
	req.Config = &genai.GenerateContentConfig{}
	return func(yield func(*session.Event, error) bool) {}
}

func TestRunLiveNoGoroutineLeak(t *testing.T) {
	tests := []struct {
		name string
		// serveConn scripts the fake server per connection (post setup-complete).
		serveConn func(connNum int, conn *websocket.Conn)
		// drive consumes the event iterator and steers the session; it must
		// return only when the iterator is exhausted.
		drive     func(t *testing.T, sess agent.LiveSession, seq iter.Seq2[*session.Event, error], cancel context.CancelFunc)
		wantConns int32
	}{
		{
			// Connection 1 dies with an abrupt close (a resumable error).
			// RunLive must reconnect, serve a turn on connection 2, and tear
			// down without stranding either connection's producer goroutines.
			name: "reader resumable error reconnects without leak",
			serveConn: func(connNum int, conn *websocket.Conn) {
				if connNum == 1 {
					return // hard close right after setup => resumable 1006 on the client
				}
				if err := conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong)); err != nil {
					return
				}
				blockUntilClientCloses(conn)
			},
			drive: func(t *testing.T, sess agent.LiveSession, seq iter.Seq2[*session.Event, error], cancel context.CancelFunc) {
				sawTurn := false
				for ev, err := range seq {
					if err != nil {
						continue // the post-cancel context.Canceled error is expected
					}
					if ev != nil && ev.LLMResponse.Content != nil {
						sawTurn = true
						cancel() // got the post-reconnect turn; tear the session down
					}
				}
				if !sawTurn {
					t.Error("never received the post-reconnect model turn")
				}
			},
			wantConns: 2,
		},
		{
			// Connection 1 dies before the client sends anything. The sender
			// goroutine that picks up the queued Send may hit a dead
			// connection; its error must be discarded, not strand the sender,
			// and a retried Send must succeed on connection 2.
			name: "sender error after connection loss does not leak",
			serveConn: func(connNum int, conn *websocket.Conn) {
				if connNum == 1 {
					return
				}
				for {
					if _, _, err := conn.ReadMessage(); err != nil {
						return
					}
					if err := conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong)); err != nil {
						return
					}
				}
			},
			drive: func(t *testing.T, sess agent.LiveSession, seq iter.Seq2[*session.Event, error], cancel context.CancelFunc) {
				stop := make(chan struct{})
				go func() {
					for range 200 {
						select {
						case <-stop:
							return
						default:
						}
						if err := sess.Send(agent.LiveRequest{Content: genai.NewContentFromText("ping", "user")}); err != nil {
							return
						}
						time.Sleep(5 * time.Millisecond)
					}
				}()
				sawTurn := false
				for ev, err := range seq {
					if err != nil {
						continue
					}
					if ev != nil && ev.LLMResponse.Content != nil && !sawTurn {
						sawTurn = true
						close(stop)
						cancel()
					}
				}
				if !sawTurn {
					t.Error("never received a model turn for the retried send")
				}
			},
			wantConns: 2,
		},
		{
			// Same connection-loss shape as the case above, but the queued
			// request carries RealtimeInput rather than Content, so the sender
			// fails inside SendRealtime. Without
			// its guard the sender strands just as it does for SendContent.
			name: "realtime sender error after connection loss does not leak",
			serveConn: func(connNum int, conn *websocket.Conn) {
				if connNum == 1 {
					return
				}
				for {
					if _, _, err := conn.ReadMessage(); err != nil {
						return
					}
					if err := conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong)); err != nil {
						return
					}
				}
			},
			drive: func(t *testing.T, sess agent.LiveSession, seq iter.Seq2[*session.Event, error], cancel context.CancelFunc) {
				stop := make(chan struct{})
				go func() {
					for range 200 {
						select {
						case <-stop:
							return
						default:
						}
						// A fresh Blob per send: SendRealtime fills in an empty
						// MIMEType, so a shared value would be mutated in place.
						req := agent.LiveRequest{RealtimeInput: &genai.Blob{
							Data:     []byte{0x00, 0x01, 0x02, 0x03},
							MIMEType: "audio/pcm",
						}}
						if err := sess.Send(req); err != nil {
							return
						}
						time.Sleep(5 * time.Millisecond)
					}
				}()
				sawTurn := false
				for ev, err := range seq {
					if err != nil {
						continue
					}
					if ev != nil && ev.LLMResponse.Content != nil && !sawTurn {
						sawTurn = true
						close(stop)
						cancel()
					}
				}
				if !sawTurn {
					t.Error("never received a model turn for the retried realtime send")
				}
			},
			wantConns: 2,
		},
		{
			// A close frame with code 1008 (policy violation) reaches
			// isResumable as a *websocket.CloseError and must reconnect.
			name: "policy violation close 1008 reconnects",
			serveConn: func(connNum int, conn *websocket.Conn) {
				if connNum == 1 {
					deadline := time.Now().Add(time.Second)
					_ = conn.WriteControl(websocket.CloseMessage,
						websocket.FormatCloseMessage(websocket.ClosePolicyViolation, "policy violation"), deadline)
					return
				}
				if err := conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong)); err != nil {
					return
				}
				blockUntilClientCloses(conn)
			},
			drive: func(t *testing.T, sess agent.LiveSession, seq iter.Seq2[*session.Event, error], cancel context.CancelFunc) {
				sawTurn := false
				for ev, err := range seq {
					if err != nil {
						continue
					}
					if ev != nil && ev.LLMResponse.Content != nil {
						sawTurn = true
						cancel()
					}
				}
				if !sawTurn {
					t.Error("never received the post-reconnect model turn")
				}
			},
			wantConns: 2,
		},
		{
			// A close frame with a non-resumable code must surface as an error
			// to the caller and terminate the flow after a single connection.
			//
			// This case passes with or without the errCh guards: the sender
			// exits through the existing connCtx.Done() arm, so nothing is
			// stranded. It pins the terminal-path behavior; it is not a
			// regression guard for the leak.
			name: "non-resumable error terminates after one connection",
			serveConn: func(connNum int, conn *websocket.Conn) {
				deadline := time.Now().Add(time.Second)
				_ = conn.WriteControl(websocket.CloseMessage,
					websocket.FormatCloseMessage(websocket.CloseProtocolError, "fatal"), deadline)
			},
			drive: func(t *testing.T, sess agent.LiveSession, seq iter.Seq2[*session.Event, error], cancel context.CancelFunc) {
				sawErr := false
				for _, err := range seq {
					if err != nil && strings.Contains(err.Error(), "1002") {
						sawErr = true
					}
				}
				if !sawErr {
					t.Error("expected the close-1002 error to surface through the iterator")
				}
			},
			wantConns: 1,
		},
		{
			// Canceling the invocation context while the reader is blocked in
			// Recv is the everyday teardown path: cleanup closes the
			// connection, the reader's Recv fails, and its error send must not
			// block forever on the abandoned channel.
			name: "parent ctx cancel exits cleanly",
			serveConn: func(connNum int, conn *websocket.Conn) {
				if err := conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong)); err != nil {
					return
				}
				blockUntilClientCloses(conn)
			},
			drive: func(t *testing.T, sess agent.LiveSession, seq iter.Seq2[*session.Event, error], cancel context.CancelFunc) {
				// Cancel only after the first event (the server's only turn)
				// so the reader is parked in Recv when cleanup tears the
				// connection down.
				first := true
				for range seq { //nolint:errcheck // the canceled reader's error is expected; the test asserts the connection count
					if first {
						first = false
						cancel()
					}
				}
			},
			wantConns: 1,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			baseline, _ := runLiveStacks()
			client, connCount := startFakeLiveServer(t, tc.serveConn)
			f := &Flow{
				Model:             &fakeLiveModel{client: client},
				RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
			}
			ctx, cancel := newLiveInvocationContext(t)
			defer cancel()

			sess, seq, err := f.RunLive(ctx)
			if err != nil {
				t.Fatalf("RunLive failed: %v", err)
			}
			tc.drive(t, sess, seq, cancel)

			if got := connCount.Load(); got != tc.wantConns {
				t.Errorf("connection count = %d, want %d", got, tc.wantConns)
			}
			assertNoRunLiveLeak(t, baseline)
		})
	}
}

// liveHistoryProcessor populates req.Contents with a turn the SDK cannot
// marshal, so RunLive's SendHistory call fails on the client side.
//
// The failure has to be client-side: a broken socket would also fail the send,
// but then there would be no live connection left to observe. json.Marshal
// rejects NaN, so the send fails while the websocket stays healthy.
func liveHistoryProcessor(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
	req.Config = &genai.GenerateContentConfig{}
	req.Contents = []*genai.Content{{
		Role: "user",
		Parts: []*genai.Part{{
			FunctionCall: &genai.FunctionCall{
				Name: "unmarshalable",
				Args: map[string]any{"nan": math.NaN()},
			},
		}},
	}}
	return func(yield func(*session.Event, error) bool) {}
}

// TestRunLiveClosesConnectionOnSendHistoryFailure pins the cleanup discipline
// on RunLive's one early-return path.
//
// Every other return in RunLive's own body releases the attempt through
// cleanup (or cancelConn, before the connection exists). The SendHistory
// failure path returns without either, so the websocket is never closed.
// Canceling the context would not help: genai dials with
// websocket.DefaultDialer.Dial, which takes no context, and nothing in the SDK
// watches one — only an explicit Close releases that socket. So the connection
// survives for the lifetime of the process, not just the invocation.
func TestRunLiveClosesConnectionOnSendHistoryFailure(t *testing.T) {
	// How long the fake server waits for the client's close before concluding
	// the socket was abandoned. Only paid on failure.
	const closeWait = 3 * time.Second

	baseline, _ := runLiveStacks()

	// clientClosed reports whether the client tore the connection down, as
	// opposed to leaving the server parked until its read deadline expired.
	clientClosed := make(chan bool, 1)
	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		_ = conn.SetReadDeadline(time.Now().Add(closeWait))
		_, _, err := conn.ReadMessage()
		var netErr net.Error
		clientClosed <- !(errors.As(err, &netErr) && netErr.Timeout())
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveHistoryProcessor},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	_, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}

	// RunLive pushes the SendHistory error and returns. Stop iterating at that
	// error: nothing closes the session, so ranging further would block.
	var gotErr error
	for _, e := range seq {
		if e != nil {
			gotErr = e
			break
		}
	}
	if gotErr == nil {
		t.Fatal("expected the SendHistory failure to surface through the iterator")
	}
	if !strings.Contains(gotErr.Error(), "history") {
		t.Errorf("surfaced error = %v, want it to mention the history send", gotErr)
	}
	if got := connCount.Load(); got != 1 {
		t.Errorf("connection count = %d, want 1", got)
	}

	select {
	case closed := <-clientClosed:
		if !closed {
			t.Error("RunLive returned without closing the live connection: the socket " +
				"is leaked for the life of the process (missing cleanup on the SendHistory path)")
		}
	case <-time.After(closeWait + 2*time.Second):
		t.Fatal("fake server never reported a connection outcome")
	}

	assertNoRunLiveLeak(t, baseline)
}

func TestRunLiveCloseStopsIdleSession(t *testing.T) {
	baseline, _ := runLiveStacks()

	// connGone fires when the fake server's read returns, i.e. once the client
	// has torn the socket down. Buffered so the handler never blocks, whether
	// the test consumed the signal or gave up and failed.
	connGone := make(chan struct{}, 1)
	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		// One turn to show the connection is up, then an idle server: no
		// further unsolicited traffic.
		if err := conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong)); err != nil {
			t.Errorf("writing the model turn failed: %v", err)
		}
		blockUntilClientCloses(conn)
		connGone <- struct{}{}
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
	}
	// The context is deliberately left alive across the assertions below:
	// this test is about Close standing on its own, with no help from ctx.
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}

	next, stop := iter.Pull2(seq)
	defer stop()

	// The server's only turn. Once it lands the connection is up and the flow
	// is settling into the idle consumer select.
	if _, _, ok := next(); !ok {
		t.Fatal("iterator ended before the model turn; the connection never came up")
	}
	if got := connCount.Load(); got != 1 {
		t.Fatalf("connection count = %d, want 1", got)
	}

	if err := sess.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}

	if _, _, ok := next(); ok {
		t.Error("iterator produced an event after Close")
	}

	select {
	case <-connGone:
	case <-time.After(10 * time.Second):
		_, stacks := runLiveStacks()
		t.Fatalf("Close did not release the live connection: the websocket is still "+
			"open and the flow is still running:\n%s", stacks)
	}

	if got := connCount.Load(); got != 1 {
		t.Errorf("connection count = %d, want 1 (Close must not trigger a reconnect)", got)
	}
	assertNoRunLiveLeak(t, baseline)
}

// TestRunLiveSkipsNilRealtimeInput checks that a nil pointer of a documented
// RealtimeInput type sends nothing. The sender goroutine used to dereference a
// nil *genai.Blob, and its panic ended the process.
func TestRunLiveSkipsNilRealtimeInput(t *testing.T) {
	tests := []struct {
		name   string
		inputs []any
		want   []string
	}{
		{
			name:   "nil pointers",
			inputs: []any{(*genai.Blob)(nil), (*genai.ActivityStart)(nil), (*genai.ActivityEnd)(nil)},
		},
		{
			name:   "non-nil pointers",
			inputs: []any{&genai.Blob{Data: []byte{1, 2}, MIMEType: "audio/pcm"}, &genai.ActivityStart{}, &genai.ActivityEnd{}},
			want: []string{
				`{"realtimeInput":{"mediaChunks":[{"data":"AQI=","mimeType":"audio/pcm"}]}}`,
				`{"realtimeInput":{"activityStart":{}}}`,
				`{"realtimeInput":{"activityEnd":{}}}`,
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			frames := make(chan string, len(tc.inputs)+1)
			client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
				for {
					_, msg, err := conn.ReadMessage()
					if err != nil {
						return
					}
					frames <- string(msg)
				}
			})
			f := &Flow{
				Model:             &fakeLiveModel{client: client},
				RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
			}
			ctx, cancel := newLiveInvocationContext(t)
			defer cancel()

			sess, seq, err := f.RunLive(ctx)
			if err != nil {
				t.Fatalf("RunLive failed: %v", err)
			}
			defer func() { _ = sess.Close() }()
			// Drain the events. While an event waits for a reader, the flow
			// reads no sender errors, so a failed send would hang the next
			// Send.
			go func() {
				for range seq { //nolint:errcheck // a background drain cannot fail the test; the frames below carry the outcome
				}
			}()

			for _, in := range tc.inputs {
				if err := sess.Send(agent.LiveRequest{RealtimeInput: in}); err != nil {
					t.Fatalf("Send(%T) failed: %v", in, err)
				}
			}
			// Requests are sent in order, so every frame before this turn's
			// came from the inputs. The nil Blob checks that a skipped
			// RealtimeInput does not drop the Content sent with it.
			if err := sess.Send(agent.LiveRequest{Content: genai.NewContentFromText("done", "user"), RealtimeInput: (*genai.Blob)(nil)}); err != nil {
				t.Fatalf("Send(Content) failed: %v", err)
			}
			var got []string
		read:
			for {
				select {
				case msg := <-frames:
					if strings.Contains(msg, `"clientContent"`) {
						break read
					}
					got = append(got, msg)
				case <-time.After(10 * time.Second):
					t.Fatalf("the turn after the inputs was never sent; %d other frames arrived", len(got))
				}
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("frames sent for the inputs mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestHasRealtimeInput(t *testing.T) {
	tests := []struct {
		name string
		in   any
		want bool
	}{
		{"untyped nil", nil, false},
		{"nil blob", (*genai.Blob)(nil), false},
		{"nil activity start", (*genai.ActivityStart)(nil), false},
		{"nil activity end", (*genai.ActivityEnd)(nil), false},
		{"blob", &genai.Blob{}, true},
		{"activity start", &genai.ActivityStart{}, true},
		{"activity end", &genai.ActivityEnd{}, true},
		// Passed on, so that SendRealtime reports it as unsupported.
		{"unsupported type", genai.Blob{}, true},
		{"nil unsupported pointer", (*genai.Content)(nil), true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := hasRealtimeInput(tc.in); got != tc.want {
				t.Errorf("hasRealtimeInput(%T) = %v, want %v", tc.in, got, tc.want)
			}
		})
	}
}

// TestRunLiveSkipsEmptyResponses checks which server messages become events.
// The fake server always sends setupComplete first, which carries nothing and
// so must never surface as an event.
func TestRunLiveSkipsEmptyResponses(t *testing.T) {
	tests := []struct {
		name string
		msg  string
		// want is the event msg produces, or nil when it must be skipped.
		want *model.LLMResponse
	}{
		{
			name: "empty server content",
			msg:  `{"serverContent":{}}`,
		},
		{
			name: "turn complete",
			msg:  `{"serverContent":{"turnComplete":true}}`,
			want: &model.LLMResponse{TurnComplete: true},
		},
		{
			name: "interrupted",
			msg:  `{"serverContent":{"interrupted":true}}`,
			want: &model.LLMResponse{Interrupted: true},
		},
		{
			name: "input transcription",
			msg:  `{"serverContent":{"inputTranscription":{"text":"hi"}}}`,
			want: &model.LLMResponse{InputTranscription: &genai.Transcription{Text: "hi"}, Partial: true},
		},
		{
			name: "output transcription",
			msg:  `{"serverContent":{"outputTranscription":{"text":"hello"}}}`,
			want: &model.LLMResponse{OutputTranscription: &genai.Transcription{Text: "hello"}, Partial: true},
		},
		{
			name: "usage metadata",
			msg:  `{"usageMetadata":{"promptTokenCount":3}}`,
			want: &model.LLMResponse{UsageMetadata: &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 3}},
		},
		{
			name: "session resumption update",
			msg:  `{"sessionResumptionUpdate":{"newHandle":"handle-1","resumable":true}}`,
			want: &model.LLMResponse{SessionResumptionHandle: "handle-1"},
		},
	}
	// The end marker carries no turnComplete, which would flush the
	// transcription cases' accumulated text as an extra event.
	const endMarker = `{"serverContent":{"modelTurn":{"parts":[{"text":"end"}],"role":"model"}}}`
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
				if err := conn.WriteMessage(websocket.TextMessage, []byte(tc.msg)); err != nil {
					return
				}
				if err := conn.WriteMessage(websocket.TextMessage, []byte(endMarker)); err != nil {
					return
				}
				blockUntilClientCloses(conn)
			})
			f := &Flow{
				Model:             &fakeLiveModel{client: client},
				RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
			}
			ctx, cancel := newLiveInvocationContext(t)
			defer cancel()

			sess, seq, err := f.RunLive(ctx)
			if err != nil {
				t.Fatalf("RunLive failed: %v", err)
			}
			defer func() { _ = sess.Close() }()

			var got []*model.LLMResponse
			for ev, err := range seq {
				if err != nil {
					t.Fatalf("iterator error: %v", err)
				}
				if ev.LLMResponse.Content != nil {
					break
				}
				got = append(got, &ev.LLMResponse)
			}
			var want []*model.LLMResponse
			if tc.want != nil {
				want = []*model.LLMResponse{tc.want}
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("events before the model turn mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestIsEmptyLiveResponse(t *testing.T) {
	tests := []struct {
		name string
		in   *model.LLMResponse
		want bool
	}{
		{"zero value", &model.LLMResponse{}, true},
		{"partial only", &model.LLMResponse{Partial: true}, true},
		{"content", &model.LLMResponse{Content: &genai.Content{Role: "model"}}, false},
		{"error code", &model.LLMResponse{ErrorCode: "RESOURCE_EXHAUSTED"}, false},
		{"grounding metadata", &model.LLMResponse{GroundingMetadata: &genai.GroundingMetadata{}}, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := isEmptyLiveResponse(tc.in); got != tc.want {
				t.Errorf("isEmptyLiveResponse(%+v) = %v, want %v", tc.in, got, tc.want)
			}
		})
	}
}

type longRunningMockTool struct{ mockFunctionTool }

func (*longRunningMockTool) IsLongRunning() bool { return true }

// TestRunLiveToolResponseSharesSenderGoroutine pins that a tool response
// reaches the model through the sender goroutine — the same single writer that
// sends user input.
//
// Before the fix the event loop wrote the function response directly with
// liveConn.SendContent (base_flow.go), a second concurrent writer on one
// gorilla/websocket connection. gorilla documents one concurrent writer and
// panics on two, and go.yml's -race run reports the two stacks touching the
// writer state on every execution of this scenario, even when the writes do
// not collide in wall-clock time.
func TestRunLiveToolResponseSharesSenderGoroutine(t *testing.T) {
	baseline, _ := runLiveStacks()

	const toolCall = `{"toolCall":{"functionCalls":[{"id":"t1","name":"slow_tool","args":{}}]}}`

	toolStarted := make(chan struct{})
	toolRelease := make(chan struct{})

	// payloads collects the JSON of every client message after the tool call,
	// in arrival order, so the test can check the user send and the tool
	// response both reached the wire, response after input.
	var mu sync.Mutex
	var payloads []string

	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(toolCall)); err != nil {
			t.Errorf("writing toolCall failed: %v", err)
			return
		}
		for {
			_, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			mu.Lock()
			payloads = append(payloads, string(data))
			mu.Unlock()
		}
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		Tools: []tool.Tool{
			&mockFunctionTool{name: "slow_tool", runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
				close(toolStarted)
				<-toolRelease
				return map[string]any{"ok": true}, nil
			}},
		},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	next, stop := iter.Pull2(seq)
	defer stop()

	for {
		ev, err, ok := next()
		if !ok {
			t.Fatal("iterator ended before the function call event")
		}
		if err != nil {
			t.Fatalf("RunLive yielded an error: %v", err)
		}
		if ev != nil && len(utils.FunctionCalls(ev.LLMResponse.Content)) > 0 {
			break
		}
	}

	select {
	case <-toolStarted:
	case <-time.After(10 * time.Second):
		t.Fatal("slow_tool never started")
	}

	// User input while the tool runs: the sender goroutine writes it. When the
	// tool then returns, the event loop used to write the function response
	// directly on the same connection — the second writer this test pins.
	if err := sess.Send(agent.LiveRequest{Content: genai.NewContentFromText("ping", "user")}); err != nil {
		t.Fatalf("Send failed: %v", err)
	}
	close(toolRelease)

	// The tool response event, pushed once the tool returns. Consuming it
	// keeps pushEvent from blocking the event loop before the response write.
	for {
		ev, err, ok := next()
		if !ok {
			t.Fatal("iterator ended before the tool response event")
		}
		if err != nil {
			t.Fatalf("RunLive yielded an error: %v", err)
		}
		if ev == nil || ev.LLMResponse.Content == nil {
			continue
		}
		hasResponse := false
		for _, part := range ev.LLMResponse.Content.Parts {
			if part.FunctionResponse != nil {
				hasResponse = true
				break
			}
		}
		if hasResponse {
			break
		}
	}

	deadline := time.Now().Add(10 * time.Second)
	for {
		mu.Lock()
		done := false
		for _, p := range payloads {
			if strings.Contains(p, "functionResponse") {
				done = true
				break
			}
		}
		mu.Unlock()
		if done {
			break
		}
		if time.Now().After(deadline) {
			mu.Lock()
			snapshot := append([]string(nil), payloads...)
			mu.Unlock()
			t.Fatalf("tool response never reached the wire; payloads: %v", snapshot)
		}
		time.Sleep(5 * time.Millisecond)
	}

	cancel()
	// Pull to exhaustion through next(): seq is already owned by Pull2, and
	// ranging it here would drive the same iterator from a second goroutine,
	// which never finishes and parks RunLive's goroutines for the leak assert.
	for {
		if _, _, ok := next(); !ok {
			break
		}
	}

	mu.Lock()
	defer mu.Unlock()
	userIdx, respIdx := -1, -1
	for i, p := range payloads {
		if userIdx == -1 && strings.Contains(p, `"text":"ping"`) {
			userIdx = i
		}
		if respIdx == -1 && strings.Contains(p, "functionResponse") {
			respIdx = i
		}
	}
	if userIdx == -1 {
		t.Errorf("user send never reached the wire; payloads: %v", payloads)
	}
	if respIdx == -1 {
		t.Errorf("tool response never reached the wire; payloads: %v", payloads)
	}
	if userIdx != -1 && respIdx != -1 && respIdx < userIdx {
		t.Errorf("tool response (payload %d) arrived before the user send (payload %d)", respIdx, userIdx)
	}
	if got := connCount.Load(); got != 1 {
		t.Errorf("connection count = %d, want 1 (scenario needs no reconnect)", got)
	}
	assertNoRunLiveLeak(t, baseline)
}

// TestRunLiveMarksLongRunningCalls checks that a call to a long-running tool
// received in live mode is recorded with its ID in LongRunningToolIDs. The
// tool returns no response, so without the marker prompt assembly would treat
// the pending call as unanswered and drop it on a later turn.
func TestRunLiveMarksLongRunningCalls(t *testing.T) {
	const toolCall = `{"toolCall":{"functionCalls":[{"id":"lr_1","name":"long_job","args":{}},{"id":"plain_1","name":"plain_job","args":{}}]}}`
	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(toolCall)); err != nil {
			t.Errorf("writing toolCall failed: %v", err)
			return
		}
		blockUntilClientCloses(conn)
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		Tools: []tool.Tool{
			&longRunningMockTool{mockFunctionTool{name: "long_job"}},
			&mockFunctionTool{name: "plain_job", runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
				return map[string]any{"ok": true}, nil
			}},
		},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()
	next, stop := iter.Pull2(seq)
	defer stop()

	for {
		ev, err, ok := next()
		if !ok {
			t.Fatal("iterator ended before the function call event")
		}
		if err != nil {
			t.Fatalf("RunLive yielded an error: %v", err)
		}
		if ev == nil || len(utils.FunctionCalls(ev.LLMResponse.Content)) == 0 {
			continue
		}
		if diff := cmp.Diff([]string{"lr_1"}, ev.LongRunningToolIDs); diff != "" {
			t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
		}
		return
	}
}

// A write failure on the function-response path must end the session the way
// it does on main: no caller blocked in Send. On the failing branch the
// sender goroutine returned after reporting the write error, nobody read
// inputCh anymore, and Send parked forever waiting on it.
func TestSendAfterToolWriteFailure(t *testing.T) {
	const toolCall = `{"toolCall":{"functionCalls":[{"id":"t1","name":"bad_tool","args":{}}]}}`

	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.TextMessage, []byte(toolCall))
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	})
	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		Tools: []tool.Tool{&mockFunctionTool{name: "bad_tool", runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
			return map[string]any{"v": math.NaN()}, nil // json.Marshal rejects NaN
		}}},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = sess.Close() }()
	next, stop := iter.Pull2(seq)
	defer stop()

	for { // pull up to the function-response event
		ev, err, ok := next()
		if !ok || err != nil {
			t.Fatalf("ended early: ok=%v err=%v", ok, err)
		}
		if ev != nil && ev.LLMResponse.Content != nil && len(utils.FunctionCalls(ev.LLMResponse.Content)) == 0 {
			if slices.ContainsFunc(ev.LLMResponse.Content.Parts, func(p *genai.Part) bool { return p.FunctionResponse != nil }) {
				break
			}
		}
	}

	time.Sleep(300 * time.Millisecond)
	done := make(chan error, 1)
	go func() { done <- sess.Send(agent.LiveRequest{Content: genai.NewContentFromText("hi", "user")}) }()
	select {
	case <-done: //nolint:errcheck // the failed write may surface here; the test only pins that Send returns
	case <-time.After(3 * time.Second):
		t.Error("Send blocked after the function-response write failed")
		_ = sess.Close()
	}
}

// Pins the pendingSend hold-and-clear logic in the live event loop: after
// the server acknowledges one functionResponse, it pushes a model frame;
// the consumer must receive that frame, and no further functionResponse may
// reach the wire (a stuck pendingSend would resend the same response in a
// tight loop and the model frame would never surface).
func TestRunLiveToolResponseClearsPendingSend(t *testing.T) {
	const toolCall = `{"toolCall":{"functionCalls":[{"id":"t1","name":"counted_tool","args":{}}]}}`

	var mu sync.Mutex
	var functionResponses int32

	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(toolCall)); err != nil {
			t.Errorf("writing toolCall failed: %v", err)
			return
		}
		for {
			_, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			if strings.Contains(string(data), "functionResponse") {
				mu.Lock()
				functionResponses++
				mu.Unlock()
				if err := conn.WriteMessage(websocket.TextMessage, []byte(serverContentThanks)); err != nil {
					return
				}
			}
		}
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		Tools: []tool.Tool{
			&mockFunctionTool{name: "counted_tool", runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
				return map[string]any{"ok": true}, nil
			}},
		},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()
	next, stop := iter.Pull2(seq)
	defer stop()

	for { // pull up to the function-response event
		ev, err, ok := next()
		if !ok || err != nil {
			t.Fatalf("ended early: ok=%v err=%v", ok, err)
		}
		if ev != nil && ev.LLMResponse.Content != nil {
			for _, part := range ev.LLMResponse.Content.Parts {
				if part.FunctionResponse != nil {
					goto gotResponse
				}
			}
		}
	}
gotResponse:
	for { // next() must now surface the model frame, not another response
		ev, err, ok := next()
		if !ok {
			t.Fatal("iterator ended before the model frame")
		}
		if err != nil {
			t.Fatalf("RunLive yielded an error: %v", err)
		}
		if ev == nil || ev.LLMResponse.Content == nil {
			continue
		}
		var text string
		for _, part := range ev.LLMResponse.Content.Parts {
			if part.Text != "" {
				text = part.Text
			}
		}
		if text == "thanks" {
			break
		}
	}

	// Give a hypothetical stuck sender a window to show its behavior; in the
	// fixed flow none can appear.
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		mu.Lock()
		got := functionResponses
		mu.Unlock()
		if got > 1 {
			cancel()
			t.Fatalf("functionResponse reached the wire %d times, want exactly 1", got)
		}
		time.Sleep(5 * time.Millisecond)
	}
	cancel()
	for {
		if _, _, ok := next(); !ok {
			break
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if got := functionResponses; got != 1 {
		t.Fatalf("functionResponse reached the wire %d times, want exactly 1", got)
	}
	if got := connCount.Load(); got != 1 {
		t.Errorf("connection count = %d, want 1 (scenario needs no reconnect)", got)
	}
}

// TestRunLiveEventsCarryUsageMetadata checks that the token usage the Live API
// reports reaches the event RunLive yields, with the Live API's response token
// count mapped to CandidatesTokenCount.
func TestRunLiveEventsCarryUsageMetadata(t *testing.T) {
	const turnWithUsage = `{"serverContent":{"turnComplete":true},"usageMetadata":{"promptTokenCount":174,"responseTokenCount":146,"totalTokenCount":320}}`
	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(turnWithUsage)); err != nil {
			t.Errorf("writing usage message failed: %v", err)
			return
		}
		blockUntilClientCloses(conn)
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()
	next, stop := iter.Pull2(seq)
	defer stop()

	for {
		ev, err, ok := next()
		if !ok {
			t.Fatal("iterator ended before the turn-complete event")
		}
		if err != nil {
			t.Fatalf("RunLive yielded an error: %v", err)
		}
		if ev == nil || !ev.LLMResponse.TurnComplete {
			continue
		}
		want := &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:     174,
			CandidatesTokenCount: 146,
			TotalTokenCount:      320,
		}
		if diff := cmp.Diff(want, ev.LLMResponse.UsageMetadata); diff != "" {
			t.Errorf("UsageMetadata mismatch (-want +got):\n%s", diff)
		}
		return
	}
}

// A reconnect sends the latest resumption handle in its setup frame, and that
// handle stays out of the LiveRunConfig the caller passed in, which the caller
// may reuse for another session.
func TestRunLiveKeepsResumptionHandleOutOfCallerConfig(t *testing.T) {
	const handleUpdate = `{"sessionResumptionUpdate":{"newHandle":"server-handle","resumable":true}}`
	setups := make(chan []byte, 2)
	client, _, _ := startLiveServerWithSetup(t, func(_ int, frame []byte) { setups <- frame }, func(connNum int, conn *websocket.Conn) {
		if connNum > 1 {
			blockUntilClientCloses(conn)
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(handleUpdate)); err != nil {
			t.Errorf("writing resumption update failed: %v", err)
		}
		// Returning hard-closes the connection, which the flow resumes from.
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	callerConfig := &genai.SessionResumptionConfig{}
	runconfig.FromContext(ctx).Live.SessionResumption = callerConfig

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	go func() {
		for range seq { //nolint:errcheck // a background drain cannot fail the test; the frames below carry the outcome
		}
	}()

	var got [2]string
	for i := range got {
		select {
		case frame := <-setups:
			var msg struct {
				Setup struct {
					SessionResumption struct {
						Handle string `json:"handle"`
					} `json:"sessionResumption"`
				} `json:"setup"`
			}
			if err := json.Unmarshal(frame, &msg); err != nil {
				t.Fatalf("decoding setup frame %q: %v", frame, err)
			}
			got[i] = msg.Setup.SessionResumption.Handle
		case <-time.After(10 * time.Second):
			t.Fatalf("connection %d never sent its setup frame", i+1)
		}
	}
	if err := sess.Close(); err != nil {
		t.Logf("closing session: %v", err)
	}

	if want := [2]string{"", "server-handle"}; got != want {
		t.Errorf("setup handles = %q, want %q", got, want)
	}
	if callerConfig.Handle != "" {
		t.Errorf("caller's SessionResumption.Handle = %q, want it left empty", callerConfig.Handle)
	}
}

func newLiveBlobInvocationContext(t *testing.T, saveLiveBlob bool, arts agent.Artifacts, branch string) (agent.InvocationContext, context.CancelFunc) {
	t.Helper()
	testAgent, err := agent.New(agent.Config{Name: "test_agent"})
	if err != nil {
		t.Fatalf("agent.New failed: %v", err)
	}
	sessSvc := session.InMemoryService()
	created, err := sessSvc.Create(t.Context(), &session.CreateRequest{
		AppName:   "app1",
		UserID:    "user1",
		SessionID: "sess1",
	})
	if err != nil {
		t.Fatalf("session.Create failed: %v", err)
	}
	baseCtx, cancel := context.WithCancel(t.Context())
	ctx := icontext.NewInvocationContext(
		runconfig.ToContext(baseCtx, &runconfig.RunConfig{
			StreamingMode: runconfig.StreamingModeBidi,
			Live:          &agent.LiveRunConfig{SaveLiveBlob: saveLiveBlob},
		}),
		icontext.InvocationContextParams{
			Agent:     testAgent,
			Session:   created.Session,
			Artifacts: arts,
			Branch:    branch,
		},
	)
	return ctx, cancel
}

func classifyLiveFlushEvent(ev *session.Event) string {
	switch {
	case ev.LLMResponse.Interrupted && ev.LLMResponse.TurnComplete:
		return "interrupted_and_turn_complete"
	case ev.LLMResponse.Interrupted:
		return "interrupted"
	case ev.LLMResponse.TurnComplete:
		return "turn_complete"
	case ev.LLMResponse.Content != nil && len(ev.LLMResponse.Content.Parts) > 0 && ev.LLMResponse.Content.Parts[0].FileData != nil:
		uri := ev.LLMResponse.Content.Parts[0].FileData.FileURI
		switch {
		case strings.Contains(uri, "input_audio"):
			return "flush_user_audio"
		case strings.Contains(uri, "output_audio"):
			return "flush_model_audio"
		}
		return "flush_other"
	case ev.LLMResponse.Content != nil:
		return "content"
	default:
		return "other"
	}
}

func pullLiveEventsUntil(t *testing.T, next func() (*session.Event, error, bool), stopAt func(*session.Event) bool) []*session.Event {
	t.Helper()
	var events []*session.Event
	done := make(chan struct{})
	var pullErr error
	go func() {
		defer close(done)
		for {
			ev, err, ok := next()
			if !ok {
				return
			}
			if err != nil {
				pullErr = err
				return
			}
			if ev != nil {
				events = append(events, ev)
				if stopAt(ev) {
					return
				}
			}
		}
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for live events")
	}
	if pullErr != nil {
		t.Fatalf("unexpected live stream error: %v", pullErr)
	}
	return events
}

func TestRunLive_SaveLiveBlobFlushOrder(t *testing.T) {
	modelAudioB64 := base64.StdEncoding.EncodeToString([]byte("model_audio"))
	modelAudioFrame := `{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"` + modelAudioB64 + `"}}]}}}`

	tests := []struct {
		name               string
		saveLiveBlob       bool
		serverFrames       []string
		stopTurnCompletes  int
		wantKinds          []string
		wantSavedArtifacts int
		wantBranch         string
	}{
		{
			name:         "turn_complete_flushes_user_and_model_before_turn_complete",
			saveLiveBlob: true,
			serverFrames: []string{
				modelAudioFrame,
				`{"serverContent":{"turnComplete":true}}`,
			},
			stopTurnCompletes:  1,
			wantKinds:          []string{"content", "flush_user_audio", "flush_model_audio", "turn_complete"},
			wantSavedArtifacts: 2,
			wantBranch:         "root.test_agent",
		},
		{
			name:         "barge_in_emits_interrupted_before_flushing_model_and_keeps_user_until_turn_complete",
			saveLiveBlob: true,
			serverFrames: []string{
				modelAudioFrame,
				`{"serverContent":{"interrupted":true}}`,
				`{"serverContent":{"turnComplete":true}}`,
			},
			stopTurnCompletes:  1,
			wantKinds:          []string{"content", "interrupted", "flush_model_audio", "flush_user_audio", "turn_complete"},
			wantSavedArtifacts: 2,
			wantBranch:         "root.test_agent",
		},
		{
			name:         "interrupted_and_turn_complete_flushes_model_only_before_control_event",
			saveLiveBlob: true,
			serverFrames: []string{
				modelAudioFrame,
				`{"serverContent":{"interrupted":true,"turnComplete":true}}`,
				`{"serverContent":{"turnComplete":true}}`,
			},
			stopTurnCompletes:  2,
			wantKinds:          []string{"content", "flush_model_audio", "interrupted_and_turn_complete", "flush_user_audio", "turn_complete"},
			wantSavedArtifacts: 2,
			wantBranch:         "root.test_agent",
		},
		{
			name:         "save_live_blob_false_does_not_cache_or_flush",
			saveLiveBlob: false,
			serverFrames: []string{
				modelAudioFrame,
				`{"serverContent":{"turnComplete":true}}`,
			},
			stopTurnCompletes:  1,
			wantKinds:          []string{"content", "turn_complete"},
			wantSavedArtifacts: 0,
			wantBranch:         "",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			baseline, _ := runLiveStacks()
			client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
				// Wait for the user audio realtime frame before sending model responses.
				if _, _, err := conn.ReadMessage(); err != nil {
					return
				}
				for _, frame := range tc.serverFrames {
					if err := conn.WriteMessage(websocket.TextMessage, []byte(frame)); err != nil {
						return
					}
				}
				blockUntilClientCloses(conn)
			})

			art := &scriptedAudioArtifacts{}
			ctx, cancel := newLiveBlobInvocationContext(t, tc.saveLiveBlob, art, tc.wantBranch)
			defer cancel()

			f := &Flow{
				Model:             &fakeLiveModel{client: client},
				RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
			}
			sess, seq, err := f.RunLive(ctx)
			if err != nil {
				t.Fatalf("RunLive failed: %v", err)
			}
			defer func() { _ = sess.Close() }()

			if err := sess.Send(agent.LiveRequest{
				RealtimeInput: &genai.Blob{Data: []byte("user_audio"), MIMEType: "audio/pcm"},
			}); err != nil {
				t.Fatalf("Send failed: %v", err)
			}

			next, stop := iter.Pull2(seq)
			defer stop()

			seenTC := 0
			events := pullLiveEventsUntil(t, next, func(ev *session.Event) bool {
				if ev.LLMResponse.TurnComplete {
					seenTC++
					return seenTC >= tc.stopTurnCompletes
				}
				return false
			})

			// When SaveLiveBlob is false, RunLive leaves audioCache nil so any
			// accidental caching or flushing call panics immediately.

			_ = sess.Close()
			for {
				if _, _, ok := next(); !ok {
					break
				}
			}

			var gotKinds []string
			for _, ev := range events {
				kind := classifyLiveFlushEvent(ev)
				gotKinds = append(gotKinds, kind)
				if (kind == "flush_user_audio" || kind == "flush_model_audio") && ev.Branch != tc.wantBranch {
					t.Errorf("%s event Branch = %q, want %q", kind, ev.Branch, tc.wantBranch)
				}
			}
			if diff := cmp.Diff(tc.wantKinds, gotKinds); diff != "" {
				t.Errorf("event order mismatch (-want +got):\n%s", diff)
			}
			if len(art.saved) != tc.wantSavedArtifacts {
				t.Errorf("saved artifacts count = %d, want %d", len(art.saved), tc.wantSavedArtifacts)
			}
			assertNoRunLiveLeak(t, baseline)
		})
	}
}

func TestRunLive_SaveLiveBlobMimeFiltering(t *testing.T) {
	imgB64 := base64.StdEncoding.EncodeToString([]byte("model_image"))
	emptyMimeB64 := base64.StdEncoding.EncodeToString([]byte("unlabeled_model_blob"))
	audioB64 := base64.StdEncoding.EncodeToString([]byte("model_audio"))

	tests := []struct {
		name           string
		userBlobs      []*genai.Blob
		serverFrames   []string
		wantSaved      []savedAudioArtifact
		wantFileEvents int
		wantNameSuffix string
	}{
		{
			name: "empty_mime_realtime_input_sent_to_model_but_not_cached",
			userBlobs: []*genai.Blob{
				{Data: []byte("input1"), MIMEType: ""},
			},
			serverFrames: []string{
				`{"serverContent":{"turnComplete":true}}`,
			},
			wantSaved:      nil,
			wantFileEvents: 0,
		},
		{
			name: "non_audio_realtime_input_not_cached",
			userBlobs: []*genai.Blob{
				{Data: []byte("img_bytes"), MIMEType: "image/jpeg"},
				{Data: []byte("vid_bytes"), MIMEType: "video/mp4"},
			},
			serverFrames: []string{
				`{"serverContent":{"turnComplete":true}}`,
			},
			wantSaved:      nil,
			wantFileEvents: 0,
		},
		{
			name: "model_output_caches_only_audio_parts_and_drops_mime_params_from_filename",
			serverFrames: []string{
				`{"serverContent":{"modelTurn":{"role":"model","parts":[` +
					`null,` +
					`{"inlineData":{"mimeType":"image/png","data":"` + imgB64 + `"}},` +
					`{"inlineData":{"mimeType":"","data":"` + emptyMimeB64 + `"}},` +
					`{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"` + audioB64 + `"}}` +
					`]}}}`,
				`{"serverContent":{"turnComplete":true}}`,
			},
			wantSaved: []savedAudioArtifact{
				{data: []byte("model_audio"), mimeType: "audio/pcm;rate=24000"},
			},
			wantFileEvents: 1,
			wantNameSuffix: ".pcm",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			baseline, _ := runLiveStacks()
			var receivedClientFrames atomic.Int32
			client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
				for range len(tc.userBlobs) {
					if _, _, err := conn.ReadMessage(); err != nil {
						return
					}
					receivedClientFrames.Add(1)
				}
				for _, frame := range tc.serverFrames {
					if err := conn.WriteMessage(websocket.TextMessage, []byte(frame)); err != nil {
						return
					}
				}
				blockUntilClientCloses(conn)
			})

			art := &scriptedAudioArtifacts{}
			ctx, cancel := newLiveBlobInvocationContext(t, true, art, "")
			defer cancel()

			f := &Flow{
				Model:             &fakeLiveModel{client: client},
				RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
			}
			sess, seq, err := f.RunLive(ctx)
			if err != nil {
				t.Fatalf("RunLive failed: %v", err)
			}
			defer func() { _ = sess.Close() }()

			for _, blob := range tc.userBlobs {
				if err := sess.Send(agent.LiveRequest{RealtimeInput: blob}); err != nil {
					t.Fatalf("Send failed: %v", err)
				}
			}

			next, stop := iter.Pull2(seq)
			defer stop()

			events := pullLiveEventsUntil(t, next, func(ev *session.Event) bool {
				return ev.LLMResponse.TurnComplete
			})
			_ = sess.Close()
			for {
				if _, _, ok := next(); !ok {
					break
				}
			}

			if got := int(receivedClientFrames.Load()); got != len(tc.userBlobs) {
				t.Errorf("server received %d client realtime frames, want %d", got, len(tc.userBlobs))
			}

			fileEvents := 0
			for _, ev := range events {
				if ev.LLMResponse.Content != nil {
					for _, p := range ev.LLMResponse.Content.Parts {
						if p != nil && p.FileData != nil {
							fileEvents++
						}
					}
				}
			}
			if fileEvents != tc.wantFileEvents {
				t.Errorf("file-data event count = %d, want %d", fileEvents, tc.wantFileEvents)
			}
			if len(art.saved) != len(tc.wantSaved) {
				t.Fatalf("saved artifacts count = %d, want %d (%+v)", len(art.saved), len(tc.wantSaved), art.saved)
			}
			for i, want := range tc.wantSaved {
				got := art.saved[i]
				if !bytes.Equal(got.data, want.data) {
					t.Errorf("saved[%d].data = %q, want %q", i, got.data, want.data)
				}
				if got.mimeType != want.mimeType {
					t.Errorf("saved[%d].mimeType = %q, want %q", i, got.mimeType, want.mimeType)
				}
				if tc.wantNameSuffix != "" && !strings.HasSuffix(got.name, tc.wantNameSuffix) {
					t.Errorf("saved[%d].name = %q, want suffix %q", i, got.name, tc.wantNameSuffix)
				}
			}
			assertNoRunLiveLeak(t, baseline)
		})
	}
}

func TestRunLive_SaveLiveBlobFailedFlushDropsCacheAndContinues(t *testing.T) {
	firstTurnB64 := base64.StdEncoding.EncodeToString([]byte("first_turn"))
	secondTurnB64 := base64.StdEncoding.EncodeToString([]byte("second_turn"))

	t.Run("first_turn_save_failure_drops_cache_and_continues_to_second_turn", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
			frames := []string{
				`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"` + firstTurnB64 + `"}}]}}}`,
				`{"serverContent":{"turnComplete":true}}`,
				`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"` + secondTurnB64 + `"}}]}}}`,
				`{"serverContent":{"turnComplete":true}}`,
			}
			for _, frame := range frames {
				if err := conn.WriteMessage(websocket.TextMessage, []byte(frame)); err != nil {
					return
				}
			}
			blockUntilClientCloses(conn)
		})

		realSvc := artifact.InMemoryService()
		realArt := &artifactinternal.Artifacts{
			Service:   realSvc,
			AppName:   "app1",
			UserID:    "user1",
			SessionID: "sess1",
		}
		art := &scriptedAudioArtifacts{}
		art.saveFn = func(ctx context.Context, name string, data *genai.Part) (*artifact.SaveResponse, error) {
			if art.saveCalls == 1 {
				return nil, errors.New("transient first save failure")
			}
			return realArt.Save(ctx, name, data)
		}

		ctx, cancel := newLiveBlobInvocationContext(t, true, art, "")
		defer cancel()

		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		}
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		next, stop := iter.Pull2(seq)
		defer stop()

		turnCompletes := 0
		events := pullLiveEventsUntil(t, next, func(ev *session.Event) bool {
			if ev.LLMResponse.TurnComplete {
				turnCompletes++
				return turnCompletes == 2
			}
			return false
		})
		_ = sess.Close()
		for {
			if _, _, ok := next(); !ok {
				break
			}
		}

		if turnCompletes != 2 {
			t.Fatalf("turnCompletes = %d, want 2", turnCompletes)
		}
		if art.saveCalls != 2 {
			t.Errorf("saveCalls = %d, want 2", art.saveCalls)
		}
		if len(art.saved) != 1 {
			t.Fatalf("saved artifacts = %d, want 1 (%+v)", len(art.saved), art.saved)
		}
		if !bytes.Equal(art.saved[0].data, []byte("second_turn")) {
			t.Errorf("saved[0].data = %q, want %q", art.saved[0].data, "second_turn")
		}
		if art.saved[0].mimeType != "audio/pcm" {
			t.Errorf("saved[0].mimeType = %q, want audio/pcm", art.saved[0].mimeType)
		}
		var kinds []string
		for _, ev := range events {
			kinds = append(kinds, classifyLiveFlushEvent(ev))
		}
		wantKinds := []string{"content", "turn_complete", "content", "flush_model_audio", "turn_complete"}
		if diff := cmp.Diff(wantKinds, kinds); diff != "" {
			t.Errorf("event order mismatch (-want +got):\n%s", diff)
		}
		assertNoRunLiveLeak(t, baseline)
	})

	t.Run("partial_save_failure_still_emits_surviving_cache_event", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			frames := []string{
				`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"` + firstTurnB64 + `"}}]}}}`,
				`{"serverContent":{"turnComplete":true}}`,
			}
			for _, frame := range frames {
				if err := conn.WriteMessage(websocket.TextMessage, []byte(frame)); err != nil {
					return
				}
			}
			blockUntilClientCloses(conn)
		})

		art := &scriptedAudioArtifacts{
			saveFn: func(_ context.Context, name string, _ *genai.Part) (*artifact.SaveResponse, error) {
				if strings.Contains(name, "input_audio") {
					return nil, errors.New("input save failed")
				}
				return &artifact.SaveResponse{Version: 1}, nil
			},
		}
		ctx, cancel := newLiveBlobInvocationContext(t, true, art, "")
		defer cancel()

		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		}
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		if err := sess.Send(agent.LiveRequest{
			RealtimeInput: &genai.Blob{Data: []byte("user_audio"), MIMEType: "audio/pcm"},
		}); err != nil {
			t.Fatalf("Send failed: %v", err)
		}

		next, stop := iter.Pull2(seq)
		defer stop()

		events := pullLiveEventsUntil(t, next, func(ev *session.Event) bool {
			return ev.LLMResponse.TurnComplete
		})
		_ = sess.Close()
		for {
			if _, _, ok := next(); !ok {
				break
			}
		}

		var kinds []string
		for _, ev := range events {
			kinds = append(kinds, classifyLiveFlushEvent(ev))
		}
		wantKinds := []string{"content", "flush_model_audio", "turn_complete"}
		if diff := cmp.Diff(wantKinds, kinds); diff != "" {
			t.Errorf("event order mismatch (-want +got):\n%s", diff)
		}
		assertNoRunLiveLeak(t, baseline)
	})

	t.Run("missing_artifact_service_does_not_panic_or_fail", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			frames := []string{
				`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"` + firstTurnB64 + `"}}]}}}`,
				`{"serverContent":{"turnComplete":true}}`,
			}
			for _, frame := range frames {
				if err := conn.WriteMessage(websocket.TextMessage, []byte(frame)); err != nil {
					return
				}
			}
			blockUntilClientCloses(conn)
		})

		ctx, cancel := newLiveBlobInvocationContext(t, true, nil, "")
		defer cancel()

		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		}
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		if err := sess.Send(agent.LiveRequest{
			RealtimeInput: &genai.Blob{Data: []byte("user_audio"), MIMEType: "audio/pcm"},
		}); err != nil {
			t.Fatalf("Send failed: %v", err)
		}

		next, stop := iter.Pull2(seq)
		defer stop()

		events := pullLiveEventsUntil(t, next, func(ev *session.Event) bool {
			return ev.LLMResponse.TurnComplete
		})
		_ = sess.Close()
		for {
			if _, _, ok := next(); !ok {
				break
			}
		}

		var kinds []string
		for _, ev := range events {
			kinds = append(kinds, classifyLiveFlushEvent(ev))
		}
		wantKinds := []string{"content", "turn_complete"}
		if diff := cmp.Diff(wantKinds, kinds); diff != "" {
			t.Errorf("event order mismatch (-want +got):\n%s", diff)
		}
		assertNoRunLiveLeak(t, baseline)
	})
}

// TestRunLive_SaveLiveBlobNoTurnBleedAcrossBargeIn pins that model output
// audio is cached on the main event loop rather than in the reader goroutine.
//
// While the consumer pauses after reading turn 1's audio, the main loop blocks
// trying to deliver the barge-in interrupted event and the reader goroutine
// reads turn 2's audio off the socket. If CacheOutput ran in the reader
// goroutine, turn 2's audio would land in the cache before turn 1's barge-in
// flush runs, merging both turns into turn 1's artifact.
func TestRunLive_SaveLiveBlobNoTurnBleedAcrossBargeIn(t *testing.T) {
	baseline, _ := runLiveStacks()
	turn1B64 := base64.StdEncoding.EncodeToString([]byte("turn1_audio"))
	turn2B64 := base64.StdEncoding.EncodeToString([]byte("turn2_audio"))

	allFramesSent := make(chan struct{})
	client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
		frames := []string{
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"` + turn1B64 + `"}}]}}}`,
			`{"serverContent":{"interrupted":true}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"` + turn2B64 + `"}}]}}}`,
			`{"serverContent":{"turnComplete":true}}`,
		}
		for _, frame := range frames {
			if err := conn.WriteMessage(websocket.TextMessage, []byte(frame)); err != nil {
				return
			}
		}
		close(allFramesSent)
		blockUntilClientCloses(conn)
	})

	art := &scriptedAudioArtifacts{}
	ctx, cancel := newLiveBlobInvocationContext(t, true, art, "")
	defer cancel()

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
	}
	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	next, stop := iter.Pull2(seq)
	defer stop()

	// Pull turn 1's audio chunk, then pause after the server has written all
	// frames so the reader goroutine advances to turn 2's audio while the main
	// loop is blocked pushing the barge-in interrupted event.
	ev1, err1, ok := next()
	if !ok || err1 != nil || ev1 == nil {
		t.Fatalf("first event = (%v, %v, %v), want turn 1 audio", ev1, err1, ok)
	}
	<-allFramesSent
	time.Sleep(30 * time.Millisecond)

	rest := pullLiveEventsUntil(t, next, func(ev *session.Event) bool {
		return ev.LLMResponse.TurnComplete
	})
	_ = sess.Close()
	for {
		if _, _, ok := next(); !ok {
			break
		}
	}

	var kinds []string
	for _, ev := range append([]*session.Event{ev1}, rest...) {
		kinds = append(kinds, classifyLiveFlushEvent(ev))
	}
	wantKinds := []string{"content", "interrupted", "flush_model_audio", "content", "flush_model_audio", "turn_complete"}
	if diff := cmp.Diff(wantKinds, kinds); diff != "" {
		t.Errorf("event order mismatch (-want +got):\n%s", diff)
	}
	if len(art.saved) != 2 {
		t.Fatalf("saved artifacts = %d, want 2 (%+v)", len(art.saved), art.saved)
	}
	if !bytes.Equal(art.saved[0].data, []byte("turn1_audio")) {
		t.Errorf("turn 1 saved data = %q, want %q", art.saved[0].data, "turn1_audio")
	}
	if !bytes.Equal(art.saved[1].data, []byte("turn2_audio")) {
		t.Errorf("turn 2 saved data = %q, want %q", art.saved[1].data, "turn2_audio")
	}
	assertNoRunLiveLeak(t, baseline)
}

func TestRunLive_SaveLiveBlobTeardownDuringFlush(t *testing.T) {
	audioB64 := base64.StdEncoding.EncodeToString([]byte("model_audio"))

	tests := []struct {
		name              string
		firstSaveSucceeds bool
		teardown          func(sess agent.LiveSession, cancel context.CancelFunc)
		wantErr           error
		wantSaveCalls     int
	}{
		{
			name:              "session_close_during_flush",
			firstSaveSucceeds: false,
			teardown: func(sess agent.LiveSession, _ context.CancelFunc) {
				_ = sess.Close()
			},
			wantErr:       nil,
			wantSaveCalls: 1,
		},
		{
			name:              "context_cancel_during_flush",
			firstSaveSucceeds: true,
			teardown: func(_ agent.LiveSession, cancel context.CancelFunc) {
				cancel()
			},
			wantErr:       context.Canceled,
			wantSaveCalls: 1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			baseline, _ := runLiveStacks()
			client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
				// Wait for the user audio frame so both input and output caches are populated.
				if _, _, err := conn.ReadMessage(); err != nil {
					return
				}
				frames := []string{
					`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"` + audioB64 + `"}}]}}}`,
					`{"serverContent":{"turnComplete":true}}`,
				}
				for _, frame := range frames {
					if err := conn.WriteMessage(websocket.TextMessage, []byte(frame)); err != nil {
						return
					}
				}
				blockUntilClientCloses(conn)
			})

			saveStarted := make(chan struct{})
			art := &scriptedAudioArtifacts{}
			art.saveFn = func(saveCtx context.Context, _ string, _ *genai.Part) (*artifact.SaveResponse, error) {
				if art.saveCalls == 1 {
					close(saveStarted)
					<-saveCtx.Done()
					if tc.firstSaveSucceeds {
						return &artifact.SaveResponse{Version: 1}, nil
					}
					return nil, saveCtx.Err()
				}
				return &artifact.SaveResponse{Version: 1}, nil
			}

			ctx, cancel := newLiveBlobInvocationContext(t, true, art, "")
			defer cancel()

			f := &Flow{
				Model:             &fakeLiveModel{client: client},
				RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
			}
			sess, seq, err := f.RunLive(ctx)
			if err != nil {
				t.Fatalf("RunLive failed: %v", err)
			}
			defer func() { _ = sess.Close() }()

			if err := sess.Send(agent.LiveRequest{
				RealtimeInput: &genai.Blob{Data: []byte("user_audio"), MIMEType: "audio/pcm"},
			}); err != nil {
				t.Fatalf("Send failed: %v", err)
			}

			next, stop := iter.Pull2(seq)
			defer stop()

			// Consume the first model audio chunk so the flow advances to turnComplete.
			ev, evErr, ok := next()
			if !ok || evErr != nil || ev == nil {
				t.Fatalf("first event = (%v, %v, %v), want content event", ev, evErr, ok)
			}

			select {
			case <-saveStarted:
			case <-time.After(10 * time.Second):
				t.Fatal("timed out waiting for flush Save to start")
			}

			tc.teardown(sess, cancel)

			var (
				afterTeardown []*session.Event
				streamErr     error
			)
			for {
				ev, err, ok := next()
				if !ok {
					break
				}
				if err != nil && streamErr == nil {
					streamErr = err
				}
				if ev != nil {
					afterTeardown = append(afterTeardown, ev)
				}
			}
			if len(afterTeardown) != 0 {
				t.Errorf("received %d events after teardown during flush, want 0", len(afterTeardown))
			}
			if tc.wantErr == nil {
				if streamErr != nil {
					t.Errorf("stream error = %v, want nil", streamErr)
				}
			} else if !errors.Is(streamErr, tc.wantErr) {
				t.Errorf("stream error = %v, want %v", streamErr, tc.wantErr)
			}
			if art.saveCalls != tc.wantSaveCalls {
				t.Errorf("saveCalls = %d, want %d (second cache save must be skipped after teardown)", art.saveCalls, tc.wantSaveCalls)
			}
			assertNoRunLiveLeak(t, baseline)
		})
	}
}

func TestFlushLiveAudio_PreTeardown(t *testing.T) {
	tests := []struct {
		name         string
		cancelCtx    bool
		closeSess    bool
		wantFinalErr error
	}{
		{
			name:         "pre_canceled_ctx_skips_flush_and_records_error",
			cancelCtx:    true,
			wantFinalErr: context.Canceled,
		},
		{
			name:         "pre_closed_session_skips_flush_without_error",
			closeSess:    true,
			wantFinalErr: nil,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			art := &scriptedAudioArtifacts{}
			ctx, cancel := newLiveBlobInvocationContext(t, true, art, "")
			defer cancel()

			sess := newLiveSessionImpl()
			audioCache := NewAudioCacheManager()
			audioCache.CacheOutput(t.Context(), []byte("pending"), "audio/pcm")

			if tc.cancelCtx {
				cancel()
			}
			if tc.closeSess {
				_ = sess.Close()
			}

			if flushLiveAudio(ctx, sess, audioCache, false) {
				t.Error("flushLiveAudio() = true, want false on pre-torn-down state")
			}
			if art.saveCalls != 0 {
				t.Errorf("saveCalls = %d, want 0 (must not call Save when already torn down)", art.saveCalls)
			}
			finalErr := sess.takeFinalError()
			if tc.wantFinalErr == nil {
				if finalErr != nil {
					t.Errorf("finalErr = %v, want nil", finalErr)
				}
			} else if !errors.Is(finalErr, tc.wantFinalErr) {
				t.Errorf("finalErr = %v, want %v", finalErr, tc.wantFinalErr)
			}
		})
	}
}

func TestRunLiveSendDoesNotDeadlockOnTerminalErrors(t *testing.T) {
	sendUntilEOF := func(t *testing.T, sess agent.LiveSession) {
		t.Helper()
		done := make(chan error, 1)
		go func() {
			req := agent.LiveRequest{Content: genai.NewContentFromText("hi", "user")}
			for {
				if err := sess.Send(req); err != nil {
					done <- err
					return
				}
			}
		}()
		select {
		case err := <-done:
			if !errors.Is(err, io.EOF) {
				t.Fatalf("Send() = %v, want io.EOF", err)
			}
		case <-time.After(5 * time.Second):
			_ = sess.Close()
			t.Fatal("Send deadlocked on terminal error while iterator was not yet drained")
		}
	}

	t.Run("preprocess_error", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
			blockUntilClientCloses(conn)
		})
		wantErr := errors.New("preprocess boom")
		f := &Flow{
			Model: &fakeLiveModel{client: client},
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
				func(agent.InvocationContext, *model.LLMRequest, *Flow) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						yield(nil, wantErr)
					}
				},
			},
		}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		sendUntilEOF(t, sess)

		_, gotErr := drainLive(t, seq)
		if !errors.Is(gotErr, wantErr) {
			t.Errorf("iterator err = %v, want %v", gotErr, wantErr)
		}
		assertNoRunLiveLeak(t, baseline)
	})

	t.Run("first_connect_dial_error", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		client, _, stopServer := startClosableLiveServer(t, func(_ int, conn *websocket.Conn) {
			blockUntilClientCloses(conn)
		})
		stopServer()

		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		sendUntilEOF(t, sess)

		_, gotErr := drainLive(t, seq)
		if gotErr == nil || !strings.Contains(gotErr.Error(), "failed to connect live session") {
			t.Errorf("iterator err = %v, want failed to connect live session", gotErr)
		}
		assertNoRunLiveLeak(t, baseline)
	})

	t.Run("send_history_error", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
			blockUntilClientCloses(conn)
		})
		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveHistoryProcessor},
		}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		sendUntilEOF(t, sess)

		_, gotErr := drainLive(t, seq)
		if gotErr == nil || !strings.Contains(gotErr.Error(), "history") {
			t.Errorf("iterator err = %v, want history send error", gotErr)
		}
		assertNoRunLiveLeak(t, baseline)
	})

	t.Run("reconnect_exhausted", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		var stopServer func()
		client, _, stop := startClosableLiveServer(t, func(connNum int, _ *websocket.Conn) {
			if connNum == 1 {
				stopServer()
			}
		})
		stopServer = stop

		f := newReconnectFlow(client, testLiveReconnectPolicy(1, 1))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		sendUntilEOF(t, sess)

		_, gotErr := drainLive(t, seq)
		if !errors.Is(gotErr, errLiveReconnectExhausted) {
			t.Errorf("iterator err = %v, want %v", gotErr, errLiveReconnectExhausted)
		}
		assertNoRunLiveLeak(t, baseline)
	})

	t.Run("ctx_cancel", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		client, connCount := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
			blockUntilClientCloses(conn)
		})
		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		waitForConns(t, connCount, 1)
		cancel()
		sendUntilEOF(t, sess)

		_, gotErr := drainLive(t, seq)
		if !errors.Is(gotErr, context.Canceled) {
			t.Errorf("iterator err = %v, want %v", gotErr, context.Canceled)
		}
		assertNoRunLiveLeak(t, baseline)
	})

	t.Run("ctx_cancel_while_event_pending", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		serverSawClose := make(chan struct{})
		client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
			_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
			blockUntilClientCloses(conn)
			close(serverSawClose)
		})
		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}

		// Wait until liveRun is parked inside pushEvent waiting on unbuffered outputCh.
		deadline := time.Now().Add(5 * time.Second)
		for {
			_, stacks := runLiveStacks()
			if strings.Contains(stacks, "(*liveSessionImpl).pushEvent") {
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("liveRun never parked in pushEvent; stacks:\n%s", stacks)
			}
			time.Sleep(time.Millisecond)
		}

		cancel()
		sendUntilEOF(t, sess)

		select {
		case <-serverSawClose:
		case <-time.After(5 * time.Second):
			t.Error("server never observed socket close after ctx cancel during pushEvent")
		}
		_, gotErr := drainLive(t, seq)
		if !errors.Is(gotErr, context.Canceled) {
			t.Errorf("iterator err = %v, want %v", gotErr, context.Canceled)
		}
		assertNoRunLiveLeak(t, baseline)
	})
}

func TestLiveConnLoopDialAndServeJoinsPumpsBeforeReturn(t *testing.T) {
	baseline, _ := runLiveStacks()
	sendClose := make(chan struct{})
	serverSawTCPClose := make(chan struct{})
	client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
		<-sendClose
		_ = conn.WriteControl(
			websocket.CloseMessage,
			websocket.FormatCloseMessage(websocket.ClosePolicyViolation, "transient"),
			time.Now().Add(time.Second),
		)
		// Drain until the client closes the underlying TCP socket in dialAndServe's defer.
		buf := make([]byte, 64)
		for {
			if _, err := conn.UnderlyingConn().Read(buf); err != nil {
				close(serverSawTCPClose)
				return
			}
		}
	})

	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	audioCache := NewAudioCacheManager()
	sess := newLiveSessionImpl()
	defer func() { _ = sess.Close() }()
	r := &liveRun{
		flow:       &Flow{Model: &fakeLiveModel{client: client}},
		sess:       sess,
		streams:    newToolStreams(sess.Send),
		audioCache: audioCache,
	}

	dialDone := make(chan liveConnResult, 1)
	go func() {
		dialDone <- r.newConnLoop().dialAndServe(ctx, client, &genai.LiveConnectConfig{}, nil)
	}()

	// Hold audioCache.mu so sendToServer blocks inside CacheInput after
	// receiving our request from unbuffered sess.inputCh.
	audioCache.mu.Lock()
	unlocked := false
	defer func() {
		if !unlocked {
			audioCache.mu.Unlock()
		}
	}()

	if err := sess.Send(agent.LiveRequest{
		RealtimeInput: &genai.Blob{Data: []byte{1, 2, 3}, MIMEType: "audio/pcm"},
	}); err != nil {
		t.Fatalf("Send failed: %v", err)
	}

	// Trigger a resumable close and wait until dialAndServe's defer has
	// closed the client socket (meaning it is now at wg.Wait()).
	close(sendClose)
	select {
	case <-serverSawTCPClose:
	case <-time.After(5 * time.Second):
		t.Fatal("server never observed client socket close")
	}

	select {
	case res := <-dialDone:
		t.Fatalf("dialAndServe returned (%+v) while sendToServer was still running", res)
	case <-time.After(50 * time.Millisecond):
	}

	audioCache.mu.Unlock()
	unlocked = true

	select {
	case res := <-dialDone:
		if res.resumableErr == nil {
			t.Errorf("res.resumableErr = nil, want non-nil resumable error")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("dialAndServe did not return after sendToServer was unblocked")
	}
	assertNoRunLiveLeak(t, baseline)
}

func TestRunLiveDeliversQueuedFramesBeforeReadError(t *testing.T) {
	const frames = 16
	closed := make(chan struct{})
	client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
		defer close(closed)
		for range frames {
			if !writeFrames(t, conn, serverContentPong) {
				return
			}
		}
		err := conn.WriteControl(websocket.CloseMessage,
			websocket.FormatCloseMessage(websocket.CloseNormalClosure, ""), time.Now().Add(time.Second))
		if err != nil {
			t.Errorf("sending close frame failed: %T", err)
			return
		}
		blockUntilClientCloses(conn)
	})
	f := &Flow{Model: &fakeLiveModel{client: client}, RequestProcessors: liveOnlyProcessors}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	sess, events, err := f.RunLive(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = sess.Close() }()

	// Hold the consumer until the reader has acknowledged the close.
	select {
	case <-closed:
	case <-time.After(5 * time.Second):
		t.Fatal("reader did not reach the close frame")
	}
	got, err := drainLive(t, events)
	var closeErr *websocket.CloseError
	if got != frames || !errors.As(err, &closeErr) || closeErr.Code != websocket.CloseNormalClosure {
		t.Fatalf("got %d events and error type %T, want %d events followed by a normal close", got, err, frames)
	}
}

func TestRunLiveRecvErrorWaitsForTeardown(t *testing.T) {
	t.Run("recvIter_waits_for_close_before_delivering_finalErr", func(t *testing.T) {
		sess := newLiveSessionImpl()
		wantErr := errors.New("terminal failure")
		sess.setFinalError(wantErr)

		yielded := make(chan error, 1)
		go func() {
			var got error
			for _, err := range sess.recvIter() {
				if err != nil {
					got = err
				}
			}
			yielded <- got
		}()

		select {
		case err := <-yielded:
			t.Fatalf("recvIter yielded %v before sess.Close() closed done", err)
		case <-time.After(50 * time.Millisecond):
		}

		_ = sess.Close()
		select {
		case got := <-yielded:
			if !errors.Is(got, wantErr) {
				t.Errorf("recvIter yielded %v, want %v", got, wantErr)
			}
		case <-time.After(5 * time.Second):
			t.Fatal("recvIter did not exit after sess.Close()")
		}
	})

	t.Run("runLive_closes_session_before_yielding_terminal_error", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
			_ = conn.WriteControl(
				websocket.CloseMessage,
				websocket.FormatCloseMessage(websocket.CloseUnsupportedData, "unsupported"),
				time.Now().Add(time.Second),
			)
			blockUntilClientCloses(conn)
		})
		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		impl := sess.(*liveSessionImpl)

		var gotErr error
		for _, err := range seq {
			if err != nil {
				gotErr = err
				select {
				case <-impl.done:
				default:
					t.Error("sess.done was still open when terminal error was yielded")
				}
			}
		}
		if gotErr == nil {
			t.Fatal("expected terminal error from non-resumable close")
		}
		assertNoRunLiveLeak(t, baseline)
	})
}

// TestRunLivePanicDetailOnSpanOnly checks that a panic before the model is
// dialed ends the live run with an error that does not carry the panic value,
// which reaches a span only when content capture on spans is enabled.
func TestRunLivePanicDetailOnSpanOnly(t *testing.T) {
	const secret, stackMarker = "secret-user-data-123", "\nstack: goroutine "
	for _, tc := range []struct {
		capture    string
		wantDetail bool
	}{
		{capture: "", wantDetail: false},
		{capture: "SPAN_ONLY", wantDetail: true},
	} {
		t.Run(fmt.Sprintf("capture=%q", tc.capture), func(t *testing.T) {
			// Registered before Setenv so, with last-in-first-out cleanups, the
			// environment is restored before the capture mode is re-read.
			t.Cleanup(telemetry.ApplyEnv)
			t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", tc.capture)
			telemetry.ApplyEnv()
			exp := tracetest.NewInMemoryExporter()
			telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(exp)))

			f := &Flow{
				Model: &fakeLiveModel{},
				RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
					func(agent.InvocationContext, *model.LLMRequest, *Flow) iter.Seq2[*session.Event, error] {
						panic(secret)
					},
				},
			}
			ctx, cancel := newLiveInvocationContext(t)
			defer cancel()
			spanCtx, span := telemetry.StartTrace(ctx, "live run")

			_, seq, err := f.RunLive(ctx.WithContext(spanCtx))
			if err != nil {
				t.Fatalf("RunLive failed: %v", err)
			}
			_, err = drainLive(t, seq)
			span.End()
			if want := `agent "test-live-agent" panicked`; err == nil || err.Error() != want {
				t.Errorf("RunLive yielded error %.300v, want %q", err, want)
			}

			var valueOn, stackOn []string
			for _, s := range exp.GetSpans() {
				if strings.Contains(s.Status.Description, secret) || strings.Contains(s.Status.Description, stackMarker) {
					t.Errorf("span %q status description = %.200q, want it without the panic detail", s.Name, s.Status.Description)
				}
				for _, ev := range s.Events {
					for _, a := range ev.Attributes {
						if strings.Contains(a.Value.Emit(), secret) {
							valueOn = append(valueOn, s.Name+": "+ev.Name)
							if want := `agent "test-live-agent" panicked: ` + secret; !strings.HasPrefix(a.Value.Emit(), want) {
								t.Errorf("%s %s = %.100q, want it to start with %q", s.Name, a.Key, a.Value.Emit(), want)
							}
						}
						if strings.Contains(a.Value.Emit(), stackMarker) {
							stackOn = append(stackOn, s.Name+": "+ev.Name)
						}
					}
				}
			}
			var want []string
			if tc.wantDetail {
				want = []string{"live run: exception"}
			}
			if !slices.Equal(valueOn, want) || !slices.Equal(stackOn, want) {
				t.Errorf("panic value on %q, stack on %q, want both on %q", valueOn, stackOn, want)
			}
		})
	}
}

type panickingLongRunningTool struct{ mockFunctionTool }

func (*panickingLongRunningTool) IsLongRunning() bool { panic("boom") }

// TestRunLivePanicMidSessionClosesConnection checks that a panic while the
// session is serving a tool call ends the live run with an error, and leaves
// neither the connection to the model nor a RunLive goroutine behind.
func TestRunLivePanicMidSessionClosesConnection(t *testing.T) {
	baseline, _ := runLiveStacks()

	const toolCall = `{"toolCall":{"functionCalls":[{"id":"t1","name":"long_job","args":{}}]}}`
	connClosed := make(chan struct{})
	client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
		defer close(connClosed)
		if err := conn.WriteMessage(websocket.TextMessage, []byte(toolCall)); err != nil {
			t.Errorf("writing toolCall failed: %v", err)
			return
		}
		blockUntilClientCloses(conn)
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		Tools:             []tool.Tool{&panickingLongRunningTool{mockFunctionTool{name: "long_job"}}},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	_, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	_, err = drainLive(t, seq)
	if want := `agent "test-live-agent" panicked`; err == nil || err.Error() != want {
		t.Errorf("RunLive yielded error %.300v, want %q", err, want)
	}
	select {
	case <-connClosed:
	case <-time.After(10 * time.Second):
		t.Error("the connection to the model was not closed")
	}
	assertNoRunLiveLeak(t, baseline)
}

// TestRunLiveTaskCompletedYieldsNoError checks that a live run ended by a
// task_completed call yields no error. SequentialAgent goes on to its next
// sub-agent only then.
func TestRunLiveTaskCompletedYieldsNoError(t *testing.T) {
	const toolCall = `{"toolCall":{"functionCalls":[{"id":"t1","name":"task_completed","args":{}}]}}`
	client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(toolCall)); err != nil {
			t.Errorf("writing toolCall failed: %v", err)
			return
		}
		blockUntilClientCloses(conn)
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		Tools:             []tool.Tool{okTool("task_completed")},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	_, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	if _, err := drainLive(t, seq); err != nil {
		t.Errorf("RunLive yielded error %v, want none", err)
	}
}

func TestLiveConnLoopSendToServerSkipsCacheWhenCanceled(t *testing.T) {
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	audioCache := NewAudioCacheManager()
	sess := newLiveSessionImpl()
	defer func() { _ = sess.Close() }()

	connCtx, cancelConn := context.WithCancel(ctx)
	cancelConn()

	loop := &liveConnLoop{
		run: &liveRun{
			sess:       sess,
			audioCache: audioCache,
		},
		// conn intentionally nil: reaching SendRealtime would panic.
	}

	req := agent.LiveRequest{
		RealtimeInput: &genai.Blob{Data: []byte{1, 2, 3}, MIMEType: "audio/pcm"},
	}
	for range 100 {
		done := make(chan struct{})
		go func() {
			defer close(done)
			loop.sendToServer(ctx, connCtx)
		}()
		in := liveInput{LiveRequest: req, accepted: make(chan error, 1)}
		select {
		case sess.inputCh <- in:
			<-done
			select {
			case err := <-in.accepted:
				if !errors.Is(err, io.EOF) {
					t.Errorf("canceled request returned %v, want io.EOF", err)
				}
			default:
				t.Fatal("canceled writer left Send blocked")
			}
		case <-done:
		}
	}

	audioCache.mu.Lock()
	cached := len(audioCache.inputCache)
	audioCache.mu.Unlock()
	if cached != 0 {
		t.Errorf("audioCache.inputCache len = %d after canceled sendToServer, want 0", cached)
	}
}

func startLiveSend(s *liveSessionImpl) <-chan error {
	sent := make(chan error, 1)
	go func() {
		sent <- s.Send(agent.LiveRequest{Content: genai.NewContentFromText("continue", genai.RoleUser)})
	}()
	synctest.Wait()
	return sent
}

func TestLiveConnLoopSendDuringWriteFailure(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newLiveSessionImpl()
		defer func() { _ = s.Close() }()
		c := (&liveRun{sess: s}).newConnLoop()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		close(c.dispatching)
		want := &net.OpError{Op: "write", Err: io.ErrClosedPipe}
		go c.reportErr(ctx, want)

		// The consumer can call Send from a yielded event, both before the
		// loop reads the failure and while it drains the remaining events.
		checkSend := func() {
			t.Helper()
			select {
			case err := <-startLiveSend(s):
				if !errors.Is(err, want) {
					t.Fatalf("Send returned %T, want the original write error", err)
				}
			default:
				t.Fatal("Send blocked after a write failure")
			}
		}
		checkSend()
		select {
		case got := <-c.errCh:
			if !errors.Is(got.err, want) {
				t.Fatalf("loop received %T, want the original write error", got.err)
			}
		default:
			t.Fatal("Send consumed the loop's write failure")
		}
		checkSend()
		select {
		case <-c.errCh:
			t.Fatal("loop received the write failure twice")
		default:
		}

		cancel()
		synctest.Wait()
		sent := startLiveSend(s)
		select {
		case <-s.inputCh:
			if err := <-sent; err != nil {
				t.Fatalf("Send after reconnect returned %T", err)
			}
		default:
			t.Fatal("next writer did not receive the request")
		}
	})
}

func TestLiveConnLoopSendBeforeFirstEvent(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newLiveSessionImpl()
		c := (&liveRun{sess: s}).newConnLoop()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		want := &net.OpError{Op: "write", Err: io.ErrClosedPipe}
		go c.reportErr(ctx, want)
		sent := startLiveSend(s)
		if got := <-c.errCh; !errors.Is(got.err, want) {
			t.Errorf("loop received %T, want the original write error", got.err)
		}
		synctest.Wait()
		if len(sent) != 0 {
			t.Error("Send returned before reconnect or shutdown")
		}
		_ = s.Close()
		if err := <-sent; !errors.Is(err, io.EOF) {
			t.Fatalf("Send before first event returned %T, want io.EOF", err)
		}
	})
}

// Closing a connection can fail an in-flight write. Its local shutdown
// error must not reach a caller already waiting in Send.
func TestLiveConnLoopSendDuringTeardown(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newLiveSessionImpl()
		c := (&liveRun{sess: s}).newConnLoop()
		close(c.dispatching)
		ctx, cancel := context.WithCancel(t.Context())
		sent := startLiveSend(s)
		cancel()
		// Both the canceled context and the waiting sender are ready.
		for range 128 {
			c.reportErr(ctx, net.ErrClosed)
		}
		_ = s.Close()
		if err := <-sent; !errors.Is(err, io.EOF) {
			t.Fatalf("Send during teardown returned %T, want io.EOF", err)
		}
	})
}
