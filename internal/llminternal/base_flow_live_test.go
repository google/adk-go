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
	"context"
	"encoding/json"
	"errors"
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
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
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
// producer/consumer closures, and their count.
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
		if strings.Contains(g, "llminternal.(*Flow).RunLive") {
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
			// fails inside SendRealtime — the third errChan send site. Without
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
			// This case passes with or without the errChan guards: the sender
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
		{"go away", &model.LLMResponse{GoAway: &genai.LiveServerGoAway{}}, false},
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

func writeCloseFrame(conn *websocket.Conn, code int, reason string) {
	_ = conn.WriteControl(
		websocket.CloseMessage,
		websocket.FormatCloseMessage(code, reason),
		time.Now().Add(time.Second),
	)
}

func decodeSetupResumptionHandle(t *testing.T, frame []byte) string {
	t.Helper()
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
	return msg.Setup.SessionResumption.Handle
}

func contextWithTestTimeout(ctx agent.InvocationContext, d time.Duration) (agent.InvocationContext, context.CancelFunc) {
	tctx, cancel := context.WithTimeout(ctx, d)
	return ctx.WithContext(tctx), cancel
}

func TestRunLiveGoAway(t *testing.T) {
	t.Run("stops reading open connection immediately and reconnects without yielding GoAway", func(t *testing.T) {
		t.Parallel()
		var setupMu sync.Mutex
		var setups [][]byte
		client, connCount, _ := startLiveServerWithSetup(t, func(_ int, frame []byte) {
			setupMu.Lock()
			setups = append(setups, slices.Clone(frame))
			setupMu.Unlock()
		}, func(connNum int, conn *websocket.Conn) {
			if connNum == 1 {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"goAway":{"timeLeft":"5s"}}`))
				_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
				writeCloseFrame(conn, websocket.CloseProtocolError, "should not be read")
				blockUntilClientCloses(conn)
				return
			}
			_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentThanks))
			writeCloseFrame(conn, websocket.CloseProtocolError, "done")
		})

		f := newReconnectFlow(client, testLiveReconnectPolicy(3, 10))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		ctx, timeoutCancel := contextWithTestTimeout(ctx, 5*time.Second)
		defer timeoutCancel()
		runconfig.FromContext(ctx).Live.SessionResumption = &genai.SessionResumptionConfig{Handle: "old-h"}

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		var gotTexts []string
		var gotErr error
		for ev, evErr := range seq {
			if evErr != nil {
				gotErr = evErr
				continue
			}
			if ev.GoAway != nil {
				t.Errorf("unexpected GoAway event yielded: %+v", ev.GoAway)
			}
			if ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p != nil && p.Text != "" {
						gotTexts = append(gotTexts, p.Text)
					}
				}
			}
		}

		if gotErr == nil || !strings.Contains(gotErr.Error(), "done") {
			t.Errorf("got error %v, want conn 2 terminal error", gotErr)
		}
		if got := connCount.Load(); got != 2 {
			t.Fatalf("connection count = %d, want 2", got)
		}
		if diff := cmp.Diff([]string{"thanks"}, gotTexts); diff != "" {
			t.Errorf("texts mismatch (-want +got):\n%s", diff)
		}
		setupMu.Lock()
		gotHandle := decodeSetupResumptionHandle(t, setups[1])
		setupMu.Unlock()
		if gotHandle != "old-h" {
			t.Errorf("conn 2 handle = %q, want %q", gotHandle, "old-h")
		}
	})

	t.Run("reconnects without handle and yields no GoAway event", func(t *testing.T) {
		t.Parallel()
		client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			if connNum == 1 {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"goAway":{}}`))
				blockUntilClientCloses(conn)
				return
			}
			_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
			writeCloseFrame(conn, websocket.CloseProtocolError, "done")
		})

		f := newReconnectFlow(client, testLiveReconnectPolicy(3, 10))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		ctx, timeoutCancel := contextWithTestTimeout(ctx, 5*time.Second)
		defer timeoutCancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		var gotTexts []string
		var gotErr error
		for ev, evErr := range seq {
			if evErr != nil {
				gotErr = evErr
				continue
			}
			if ev.GoAway != nil {
				t.Errorf("unexpected GoAway event yielded: %+v", ev.GoAway)
			}
			if ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p != nil && p.Text != "" {
						gotTexts = append(gotTexts, p.Text)
					}
				}
			}
		}

		if gotErr == nil || !strings.Contains(gotErr.Error(), "done") {
			t.Errorf("got error %v, want conn 2 terminal error", gotErr)
		}
		if got := connCount.Load(); got != 2 {
			t.Errorf("connection count = %d, want 2", got)
		}
		if diff := cmp.Diff([]string{"pong"}, gotTexts); diff != "" {
			t.Errorf("texts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("co-occurring resumption handle and GoAway uses new handle on reconnect", func(t *testing.T) {
		t.Parallel()
		var setupMu sync.Mutex
		var setups [][]byte
		client, connCount, _ := startLiveServerWithSetup(t, func(_ int, frame []byte) {
			setupMu.Lock()
			setups = append(setups, slices.Clone(frame))
			setupMu.Unlock()
		}, func(connNum int, conn *websocket.Conn) {
			if connNum == 1 {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"sessionResumptionUpdate":{"newHandle":"fresh-h","resumable":true},"goAway":{"timeLeft":"2s"}}`))
				blockUntilClientCloses(conn)
				return
			}
			_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentThanks))
			writeCloseFrame(conn, websocket.CloseProtocolError, "done")
		})

		f := newReconnectFlow(client, testLiveReconnectPolicy(3, 10))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		ctx, timeoutCancel := contextWithTestTimeout(ctx, 5*time.Second)
		defer timeoutCancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		var gotHandles []string
		var gotTexts []string
		var gotErr error
		for ev, evErr := range seq {
			if evErr != nil {
				gotErr = evErr
				continue
			}
			if ev.GoAway != nil {
				t.Errorf("unexpected GoAway event yielded: %+v", ev.GoAway)
			}
			if ev.SessionResumptionHandle != "" {
				gotHandles = append(gotHandles, ev.SessionResumptionHandle)
			}
			if ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p != nil && p.Text != "" {
						gotTexts = append(gotTexts, p.Text)
					}
				}
			}
		}

		if gotErr == nil || !strings.Contains(gotErr.Error(), "done") {
			t.Errorf("got error %v, want conn 2 terminal error containing %q", gotErr, "done")
		}
		if got := connCount.Load(); got != 2 {
			t.Fatalf("connection count = %d, want 2", got)
		}
		if diff := cmp.Diff([]string{"fresh-h"}, gotHandles); diff != "" {
			t.Errorf("resumption handle events mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"thanks"}, gotTexts); diff != "" {
			t.Errorf("texts mismatch (-want +got):\n%s", diff)
		}
		setupMu.Lock()
		gotHandle := decodeSetupResumptionHandle(t, setups[1])
		setupMu.Unlock()
		if gotHandle != "fresh-h" {
			t.Errorf("conn 2 handle = %q, want %q", gotHandle, "fresh-h")
		}
	})

	t.Run("reader stops immediately on GoAway and ignores trailing resumption handle", func(t *testing.T) {
		t.Parallel()
		var setupMu sync.Mutex
		var setups [][]byte
		client, connCount, _ := startLiveServerWithSetup(t, func(_ int, frame []byte) {
			setupMu.Lock()
			setups = append(setups, slices.Clone(frame))
			setupMu.Unlock()
		}, func(connNum int, conn *websocket.Conn) {
			if connNum == 1 {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"sessionResumptionUpdate":{"newHandle":"old-h","resumable":true}}`))
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"goAway":{}}`))
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"sessionResumptionUpdate":{"newHandle":"late-h","resumable":true}}`))
				blockUntilClientCloses(conn)
				return
			}
			_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentThanks))
			writeCloseFrame(conn, websocket.CloseProtocolError, "done")
		})

		f := newReconnectFlow(client, testLiveReconnectPolicy(3, 10))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		ctx, timeoutCancel := contextWithTestTimeout(ctx, 5*time.Second)
		defer timeoutCancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		var gotHandles []string
		var gotErr error
		for ev, evErr := range seq {
			if evErr != nil {
				gotErr = evErr
				continue
			}
			if ev.SessionResumptionHandle != "" {
				gotHandles = append(gotHandles, ev.SessionResumptionHandle)
			}
		}

		if gotErr == nil || !strings.Contains(gotErr.Error(), "done") {
			t.Errorf("got error %v, want conn 2 terminal error containing %q", gotErr, "done")
		}
		if got := connCount.Load(); got != 2 {
			t.Fatalf("connection count = %d, want 2", got)
		}
		if diff := cmp.Diff([]string{"old-h"}, gotHandles); diff != "" {
			t.Errorf("resumption handle events mismatch (-want +got):\n%s", diff)
		}
		setupMu.Lock()
		gotHandle := decodeSetupResumptionHandle(t, setups[1])
		setupMu.Unlock()
		if gotHandle != "old-h" {
			t.Errorf("conn 2 handle = %q, want %q (must ignore post-GoAway handle)", gotHandle, "old-h")
		}
	})

	t.Run("brief GoAway after content charges short-lived ceiling", func(t *testing.T) {
		t.Parallel()
		client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"goAway":{"timeLeft":"1s"}}`))
			blockUntilClientCloses(conn)
		})
		f := newReconnectFlow(client, testLiveReconnectPolicy(4, 6))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		events, lastErr := drainLive(t, seq)
		if !errors.Is(lastErr, errLiveReconnectExhausted) {
			t.Errorf("got error %v, want errLiveReconnectExhausted", lastErr)
		}
		if !errors.Is(lastErr, errServerGoAway) {
			t.Errorf("got error %v, want errServerGoAway", lastErr)
		}
		if lastErr == nil || !strings.Contains(lastErr.Error(), "short-lived connections") {
			t.Errorf("err %v does not name the short-lived-connection bound", lastErr)
		}
		if got, want := connCount.Load(), int32(7); got != want {
			t.Errorf("connection count = %d, want %d", got, want)
		}
		if events == 0 {
			t.Error("caller received no content events, so the consecutive reset path was never taken")
		}
	})

	t.Run("brief GoAway ceiling ignores consumer latency", func(t *testing.T) {
		t.Parallel()
		client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"serverContent":{"turnComplete":true}}`))
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"goAway":{"timeLeft":"1s"}}`))
			blockUntilClientCloses(conn)
		})
		// maxAttempts well above maxTotal so the short-lived ceiling is what fires.
		p := testLiveReconnectPolicy(100, 3)
		p.healthyUptime = 20 * time.Millisecond
		f := newReconnectFlow(client, p)
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		var wg sync.WaitGroup
		var streamErr error
		wg.Go(func() {
			for _, evErr := range seq {
				if evErr != nil {
					streamErr = evErr
				}
				// Far slower than healthyUptime: must not be credited as uptime.
				time.Sleep(10 * p.healthyUptime)
			}
		})

		done := make(chan struct{})
		go func() { wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(drainTimeout):
			t.Fatalf("still reconnecting after %v (%d dials): consumer latency credited as connection uptime",
				drainTimeout, connCount.Load())
		}
		if !errors.Is(streamErr, errLiveReconnectExhausted) {
			t.Errorf("got error %v, want errLiveReconnectExhausted", streamErr)
		}
		if !errors.Is(streamErr, errServerGoAway) {
			t.Errorf("got error %v, want errServerGoAway", streamErr)
		}
		if streamErr == nil || !strings.Contains(streamErr.Error(), "short-lived connections") {
			t.Errorf("session ended with %v, want short-lived-connection ceiling to fire", streamErr)
		}
	})

	t.Run("repeated brief GoAway is bounded by reconnect policy", func(t *testing.T) {
		t.Parallel()
		client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"goAway":{"timeLeft":"1s"}}`))
			blockUntilClientCloses(conn)
		})
		f := newReconnectFlow(client, testLiveReconnectPolicy(3, 10))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		_, lastErr := drainLive(t, seq)
		if !errors.Is(lastErr, errLiveReconnectExhausted) {
			t.Errorf("got error %v, want errLiveReconnectExhausted", lastErr)
		}
		if !errors.Is(lastErr, errServerGoAway) {
			t.Errorf("got error %v, want errServerGoAway", lastErr)
		}
		if got, want := connCount.Load(), int32(4); got != want {
			t.Errorf("connection count = %d, want %d", got, want)
		}
	})

	t.Run("brief GoAway exhaustion after resumable drop reports GoAway not stale conn1 error", func(t *testing.T) {
		t.Parallel()
		client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			if connNum == 1 {
				writeCloseFrame(conn, websocket.ClosePolicyViolation, "conn1-stale-error")
				return
			}
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"goAway":{"timeLeft":"1s"}}`))
			blockUntilClientCloses(conn)
		})
		f := newReconnectFlow(client, testLiveReconnectPolicy(3, 10))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		ctx, timeoutCancel := contextWithTestTimeout(ctx, 5*time.Second)
		defer timeoutCancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		_, lastErr := drainLive(t, seq)
		if !errors.Is(lastErr, errLiveReconnectExhausted) {
			t.Errorf("got error %v, want errLiveReconnectExhausted", lastErr)
		}
		if !errors.Is(lastErr, errServerGoAway) {
			t.Errorf("got error %v, want errServerGoAway", lastErr)
		}
		if strings.Contains(lastErr.Error(), "conn1-stale-error") {
			t.Errorf("got error %v, must not leak stale conn 1 error", lastErr)
		}
		if _, ok := errors.AsType[*websocket.CloseError](lastErr); ok {
			t.Errorf("got error %v, must not wrap conn 1 *websocket.CloseError", lastErr)
		}
		if got, want := connCount.Load(), int32(4); got != want {
			t.Errorf("connection count = %d, want %d", got, want)
		}
	})

	t.Run("long-lived GoAway after healthyUptime spares maxAttempts and maxTotal", func(t *testing.T) {
		t.Parallel()
		const connLifetime = 60 * time.Millisecond
		client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			time.Sleep(connLifetime)
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"goAway":{"timeLeft":"5s"}}`))
			blockUntilClientCloses(conn)
		})
		p := testLiveReconnectPolicy(2, 1)
		p.healthyUptime = connLifetime / 4
		f := newReconnectFlow(client, p)
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		drained := startDrain(seq)
		deadline := time.Now().Add(5 * time.Second)
		for connCount.Load() < 4 && time.Now().Before(deadline) {
			select {
			case r := <-drained:
				t.Fatalf("session ended early after %d connections with err=%v", connCount.Load(), r.err)
			case <-time.After(10 * time.Millisecond):
			}
		}
		_ = sess.Close()
		_, streamErr := awaitDrain(t, drained)

		if streamErr != nil {
			t.Errorf("long-lived GoAway session failed with %v, want nil", streamErr)
		}
		if got := connCount.Load(); got < 4 {
			t.Errorf("connection count = %d, want at least 4", got)
		}
	})
}
