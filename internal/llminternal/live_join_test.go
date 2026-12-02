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
	"errors"
	"io"
	"iter"
	"log"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

// The tests in this file prove that a live run has stopped when Close or the
// end of its event stream returns. Where the proof is the race detector, a
// test writes time.Local or reads a log buffer after the run has ended: a
// goroutine of the run still calling time.Now or logging then races with it.
// Those tests must not run in parallel.

// hangTimeout bounds waits that only a hang would exceed: none of them is a
// guess at how long the code under test takes.
const hangTimeout = 10 * time.Second

const slowToolCall = `{"toolCall":{"functionCalls":[{"id":"t1","name":"slow_tool","args":{}}]}}`

// closeOrFail calls sess.Close on its own goroutine and fails the test if it
// does not return within hangTimeout.
func closeOrFail(t *testing.T, sess agent.LiveSession, hang string) {
	t.Helper()
	closed := make(chan struct{})
	go func() {
		_ = sess.Close()
		close(closed)
	}()
	select {
	case <-closed:
	case <-time.After(hangTimeout):
		t.Fatalf("Close did not return within %v: %s", hangTimeout, hang)
	}
}

// hasGoroutine reports whether one goroutine's stack holds every string in
// want.
func hasGoroutine(want ...string) bool {
	buf := make([]byte, 1<<20)
	for {
		n := runtime.Stack(buf, true)
		if n < len(buf) {
			buf = buf[:n]
			break
		}
		buf = make([]byte, 2*len(buf))
	}
	for g := range strings.SplitSeq(string(buf), "\n\n") {
		found := true
		for _, w := range want {
			if !strings.Contains(g, w) {
				found = false
				break
			}
		}
		if found {
			return true
		}
	}
	return false
}

// waitForGoroutine polls the goroutine dump until one goroutine's stack holds
// every string in want. It returns false if stop is closed first, and fails
// the test after hangTimeout.
func waitForGoroutine(t *testing.T, stop <-chan struct{}, want ...string) bool {
	t.Helper()
	deadline := time.Now().Add(hangTimeout)
	for time.Now().Before(deadline) {
		select {
		case <-stop:
			return false
		default:
		}
		if hasGoroutine(want...) {
			return true
		}
		time.Sleep(5 * time.Millisecond)
	}
	_, stacks := runLiveStacks()
	t.Fatalf("no goroutine with %q within %v; RunLive goroutines:\n%s", want, hangTimeout, stacks)
	return false
}

// waitForNoGoroutine polls the goroutine dump until no goroutine's stack holds
// every string in want, and fails the test after hangTimeout.
func waitForNoGoroutine(t *testing.T, want ...string) {
	t.Helper()
	deadline := time.Now().Add(hangTimeout)
	for time.Now().Before(deadline) {
		if !hasGoroutine(want...) {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("a goroutine with %q still runs after %v", want, hangTimeout)
}

// writeLocalZone writes time.Local and puts it back. Under the race detector
// it fails the test if a goroutine of a live run that has ended still calls
// time.Now.
func writeLocalZone() {
	old := time.Local
	time.Local = time.FixedZone("live-join-test", 3600)
	time.Local = old
}

func newSlowToolFlow(client *genai.Client, run func(agent.Context) (map[string]any, error)) *Flow {
	return &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		Tools: []tool.Tool{
			&mockFunctionTool{name: "slow_tool", runFunc: func(ctx agent.Context, _ map[string]any) (map[string]any, error) {
				return run(ctx)
			}},
		},
	}
}

func TestRunLiveCloseCancelsAndJoinsUserCode(t *testing.T) {
	t.Run("a tool canceled by Close gets no error or after-tool callback", func(t *testing.T) {
		client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			_ = conn.WriteMessage(websocket.TextMessage, []byte(slowToolCall))
			blockUntilClientCloses(conn)
		})
		toolStarted := make(chan struct{})
		f := newSlowToolFlow(client, func(ctx agent.Context) (map[string]any, error) {
			close(toolStarted)
			<-ctx.Done()
			return nil, ctx.Err()
		})
		var onErrorCalls, afterCalls atomic.Int32
		f.OnToolErrorCallbacks = []OnToolErrorCallback{func(agent.Context, tool.Tool, map[string]any, error) (map[string]any, error) {
			onErrorCalls.Add(1)
			return nil, nil
		}}
		f.AfterToolCallbacks = []AfterToolCallback{func(agent.Context, tool.Tool, map[string]any, map[string]any, error) (map[string]any, error) {
			afterCalls.Add(1)
			return nil, nil
		}}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		drained := startDrain(seq)
		<-toolStarted

		closeOrFail(t, sess, "the running tool's context was not canceled")

		if _, err := awaitDrain(t, drained); err != nil {
			t.Errorf("stream ended with error %v, want none after Close", err)
		}
		if got := onErrorCalls.Load(); got != 0 {
			t.Errorf("on-tool-error callback ran %d times, want 0", got)
		}
		if got := afterCalls.Load(); got != 0 {
			t.Errorf("after-tool callback ran %d times, want 0", got)
		}
	})

	t.Run("Close waits for a tool that ignores cancellation and the stream does not", func(t *testing.T) {
		client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			_ = conn.WriteMessage(websocket.TextMessage, []byte(slowToolCall))
			blockUntilClientCloses(conn)
		})
		toolStarted := make(chan struct{})
		release := make(chan struct{})
		f := newSlowToolFlow(client, func(agent.Context) (map[string]any, error) {
			close(toolStarted)
			<-release
			return map[string]any{"ok": true}, nil
		})
		var afterRan atomic.Bool
		f.AfterToolCallbacks = []AfterToolCallback{func(agent.Context, tool.Tool, map[string]any, map[string]any, error) (map[string]any, error) {
			afterRan.Store(true)
			return nil, nil
		}}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		drained := startDrain(seq)
		var drainErr error
		drainEnded := make(chan struct{})
		go func() {
			drainErr = (<-drained).err
			close(drainEnded)
		}()
		<-toolStarted

		closeReturned := make(chan struct{})
		go func() {
			_ = sess.Close()
			close(closeReturned)
		}()
		// Close parked on the run is the order this subtest needs: the tool
		// is released only once Close is known to be waiting for it.
		if !waitForGoroutine(t, closeReturned, "[chan receive", "(*liveSessionImpl).Close") {
			close(release)
			t.Fatal("Close returned while the tool was still running")
		}
		// The tool still runs, and the stream ends anyway.
		select {
		case <-drainEnded:
		case <-time.After(hangTimeout):
			close(release)
			t.Fatal("the event stream did not end after Close while the tool was still running")
		}
		close(release)
		select {
		case <-closeReturned:
		case <-time.After(hangTimeout):
			t.Fatal("Close did not return after the tool did")
		}
		if !afterRan.Load() {
			t.Error("Close returned before the after-tool callback ran")
		}
		if drainErr != nil {
			t.Errorf("stream ended with error %v, want none after Close", drainErr)
		}
	})

	t.Run("Close cancels a request processor", func(t *testing.T) {
		client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			blockUntilClientCloses(conn)
		})
		entered := make(chan struct{})
		blocking := func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				close(entered)
				<-ctx.Done()
				yield(nil, ctx.Err())
			}
		}
		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor, blocking},
		}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		<-entered

		closeOrFail(t, sess, "the request processor's context was not canceled")

		// The processor's own report of the cancellation is not the
		// stream's terminal error.
		if _, err := drainLive(t, seq); err != nil {
			t.Errorf("stream ended with error %v, want none after Close", err)
		}
		if got := connCount.Load(); got != 0 {
			t.Errorf("server accepted %d connections, want 0: the run went on after Close", got)
		}
	})

	t.Run("Close cancels a response processor", func(t *testing.T) {
		client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
			blockUntilClientCloses(conn)
		})
		entered := make(chan struct{})
		blocking := func(ctx agent.InvocationContext, _ *model.LLMRequest, _ *model.LLMResponse) error {
			close(entered)
			<-ctx.Done()
			return nil
		}
		f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
		f.ResponseProcessors = []func(ctx agent.InvocationContext, req *model.LLMRequest, resp *model.LLMResponse) error{blocking}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		drained := startDrain(seq)
		<-entered

		closeOrFail(t, sess, "the response processor's context was not canceled")

		if _, err := awaitDrain(t, drained); err != nil {
			t.Errorf("stream ended with error %v, want none after Close", err)
		}
	})
}

// lockedBuffer is a log destination that is safe to read while a goroutine
// may still log into it.
type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func TestRunLiveCloseDuringRedialDoesNotWaitForTheDial(t *testing.T) {
	redialing := make(chan struct{})
	release := make(chan struct{})
	var releaseOnce sync.Once
	releaseDial := func() { releaseOnce.Do(func() { close(release) }) }
	lateConnClosed := make(chan struct{})
	client, _, _ := startLiveServerWithSetup(t,
		func(connNum int, _ []byte) {
			if connNum == 2 {
				// Hold the redial's setupComplete: genai's Connect waits for
				// it with no deadline and no context.
				close(redialing)
				<-release
			}
		},
		func(connNum int, conn *websocket.Conn) {
			if connNum == 2 {
				blockUntilClientCloses(conn)
				close(lateConnClosed)
			}
			// Connection 1 returns at once: a hard close, which the flow
			// resumes from.
		})
	// Registered after the server, so that it runs first and no handler
	// stays parked when the test fails early.
	t.Cleanup(releaseDial)
	f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	drained := startDrain(seq)
	select {
	case <-redialing:
	case <-time.After(hangTimeout):
		t.Fatal("the flow never redialed")
	}

	// Everything the flow logs from here on is logged during or after
	// teardown.
	var logs lockedBuffer
	origOut := log.Writer()
	log.SetOutput(&logs)
	defer log.SetOutput(origOut)

	closeOrFail(t, sess, "Close waited for the dial")
	if _, err := awaitDrain(t, drained); err != nil {
		t.Errorf("stream ended with error %v, want none after Close", err)
	}

	releaseDial()
	select {
	case <-lateConnClosed:
	case <-time.After(hangTimeout):
		t.Fatal("the connection the abandoned dial completed was never closed")
	}
	log.SetOutput(origOut)
	if got := logs.String(); got != "" {
		t.Errorf("the flow logged after Close was called:\n%s", got)
	}
}

// historyReplayConn holds SendHistory open until the replay is interrupted.
// With honorCtx set, only canceling SendHistory's context interrupts it.
// Otherwise only Close does, like a transport write that ignores its context
// but fails once the socket is closed.
type historyReplayConn struct {
	*customLiveConn
	honorCtx bool
	started  chan struct{}
}

func (c *historyReplayConn) SendHistory(ctx context.Context, _ []*genai.Content) error {
	close(c.started)
	if c.honorCtx {
		<-ctx.Done()
		return ctx.Err()
	}
	<-c.closedCh
	return model.ErrLiveConnectionClosed
}

func TestRunLiveCloseInterruptsHistoryReplay(t *testing.T) {
	for _, tc := range []struct {
		name     string
		honorCtx bool
	}{
		{name: "the replay's context is canceled", honorCtx: true},
		{name: "the connection is closed under a replay that ignores its context", honorCtx: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			conn := &historyReplayConn{customLiveConn: newCustomLiveConn(nil), honorCtx: tc.honorCtx, started: make(chan struct{})}
			f := &Flow{
				Model: &customLiveConnectorModel{
					name: "custom-live",
					connectFn: func(context.Context, *model.LLMRequest) (model.LiveConnection, error) {
						return conn, nil
					},
				},
				RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
					liveConfigProcessor,
					func(_ agent.InvocationContext, req *model.LLMRequest, _ *Flow) iter.Seq2[*session.Event, error] {
						return func(func(*session.Event, error) bool) {
							req.Contents = []*genai.Content{genai.NewContentFromText("earlier turn", genai.RoleUser)}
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
			drained := startDrain(seq)
			select {
			case <-conn.started:
			case <-time.After(hangTimeout):
				t.Fatal("the flow never replayed the history")
			}

			var logs lockedBuffer
			origOut := log.Writer()
			log.SetOutput(&logs)
			defer log.SetOutput(origOut)

			closeOrFail(t, sess, "Close waited for the history replay")

			log.SetOutput(origOut)
			if got := logs.String(); got != "" {
				t.Errorf("the flow logged after Close was called:\n%s", got)
			}
			if _, err := awaitDrain(t, drained); err != nil {
				t.Errorf("stream ended with error %v, want none after Close", err)
			}
			if !conn.closed.Load() {
				t.Error("the model connection was not closed")
			}
		})
	}
}

// slowCloseReplayConn ends a replay as soon as its first Close starts, then
// holds that Close until release is closed. Later Close calls return at once,
// without waiting for the first one.
type slowCloseReplayConn struct {
	*customLiveConn
	started      chan struct{}
	closeStarted chan struct{}
	release      chan struct{}
	closing      atomic.Bool
}

func (c *slowCloseReplayConn) SendHistory(context.Context, []*genai.Content) error {
	close(c.started)
	<-c.closedCh
	return model.ErrLiveConnectionClosed
}

func (c *slowCloseReplayConn) Close() error {
	if !c.closing.CompareAndSwap(false, true) {
		return nil
	}
	_ = c.customLiveConn.Close()
	close(c.closeStarted)
	<-c.release
	return nil
}

func TestRunLiveCloseWaitsForTheCloseThatEndsAReplay(t *testing.T) {
	conn := &slowCloseReplayConn{
		customLiveConn: newCustomLiveConn(nil),
		started:        make(chan struct{}),
		closeStarted:   make(chan struct{}),
		release:        make(chan struct{}),
	}
	var releaseOnce sync.Once
	releaseClose := func() { releaseOnce.Do(func() { close(conn.release) }) }
	t.Cleanup(releaseClose)
	f := &Flow{
		Model: &customLiveConnectorModel{
			name: "custom-live",
			connectFn: func(context.Context, *model.LLMRequest) (model.LiveConnection, error) {
				return conn, nil
			},
		},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
			liveConfigProcessor,
			func(_ agent.InvocationContext, req *model.LLMRequest, _ *Flow) iter.Seq2[*session.Event, error] {
				return func(func(*session.Event, error) bool) {
					req.Contents = []*genai.Content{genai.NewContentFromText("earlier turn", genai.RoleUser)}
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
	drained := startDrain(seq)
	select {
	case <-conn.started:
	case <-time.After(hangTimeout):
		t.Fatal("the flow never replayed the history")
	}

	closeReturned := make(chan struct{})
	go func() {
		_ = sess.Close()
		close(closeReturned)
	}()
	select {
	case <-conn.closeStarted:
	case <-time.After(hangTimeout):
		t.Fatal("Close did not close the connection under the replay")
	}
	// The run must be parked in sendLiveHistory itself, waiting for the
	// connection's Close, rather than in the replay that Close just ended.
	if !waitForGoroutine(t, closeReturned, "[chan receive]:\ngoogle.golang.org/adk/v2/internal/llminternal.sendLiveHistory(") {
		t.Fatal("Close returned while the connection that ended the replay was still closing")
	}
	releaseClose()
	select {
	case <-closeReturned:
	case <-time.After(hangTimeout):
		t.Fatal("Close did not return after the connection closed")
	}
	if _, err := awaitDrain(t, drained); err != nil {
		t.Errorf("stream ended with error %v, want none after Close", err)
	}
}

func TestRunLiveCancelWithoutCloseEndsTheRun(t *testing.T) {
	t.Run("break then cancel closes the connection", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		serverConnDone := make(chan struct{})
		client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			defer close(serverConnDone)
			for range 3 {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
			}
			blockUntilClientCloses(conn)
		})
		f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		for ev, err := range seq {
			if err != nil {
				t.Fatalf("stream error before the first answer: %v", err)
			}
			if ev != nil && ev.LLMResponse.Content != nil {
				break
			}
		}
		// The flow goroutine is pushing the next answer that nobody will
		// read.
		waitForGoroutine(t, nil, "llminternal.(*Flow).RunLive", "(*liveSessionImpl).pushEvent")

		cancel()

		select {
		case <-serverConnDone:
		case <-time.After(hangTimeout):
			t.Fatal("the connection stayed open after the caller stopped reading and canceled")
		}
		assertNoRunLiveLeak(t, baseline)
		// Neither the cancellation nor the goroutine dump orders the run's
		// end before what runs next; Close does, so the race checks of later
		// tests see only their own run.
		closeOrFail(t, sess, "Close after the cancellation")
	})

	t.Run("a canceled stream ends with the cancellation after the run", func(t *testing.T) {
		client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			for range 2 {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
			}
			blockUntilClientCloses(conn)
		})
		f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		_, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		var lastErr error
		canceled := false
		for ev, err := range seq {
			if err != nil {
				lastErr = err
			}
			if ev != nil && ev.TurnComplete && !canceled {
				canceled = true
				// Cancel while the run is pushing the second answer to a
				// caller that is still busy with the first, and read on
				// only once the cancellation has refused that push.
				waitForGoroutine(t, nil, "llminternal.(*Flow).RunLive", "(*liveSessionImpl).pushEvent")
				cancel()
				waitForNoGoroutine(t, "(*liveSessionImpl).pushEvent")
			}
		}
		if !errors.Is(lastErr, context.Canceled) {
			t.Errorf("stream ended with %v, want context.Canceled", lastErr)
		}
		// The reader reads the clock once its socket is closed.
		writeLocalZone()
	})
}

func TestRunLiveTerminalErrorEndsTheRunFirst(t *testing.T) {
	t.Run("a caller parked in Send is released", func(t *testing.T) {
		client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			blockUntilClientCloses(conn)
		})
		// SendHistory fails on this history before the sender starts, so
		// nothing but the end of the run can answer Send.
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
		defer func() { _ = sess.Close() }()

		sent := make(chan error, 1)
		go func() {
			sent <- sess.Send(agent.LiveRequest{Content: genai.NewContentFromText("hello", genai.RoleUser)})
		}()
		select {
		case err := <-sent:
			if !errors.Is(err, io.EOF) {
				t.Errorf("Send = %v, want io.EOF", err)
			}
		case <-time.After(hangTimeout):
			t.Fatal("Send did not return: the run is parked delivering its terminal error")
		}
		_, gotErr := drainLive(t, seq)
		if gotErr == nil || !strings.Contains(gotErr.Error(), "history") {
			t.Errorf("stream error = %v, want the history send failure", gotErr)
		}
	})

	t.Run("the connection is torn down before the error arrives", func(t *testing.T) {
		client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
			blockUntilClientCloses(conn)
		})
		failing := func(agent.InvocationContext, *model.LLMRequest, *model.LLMResponse) error {
			return errors.New("response processor failed")
		}
		f := &Flow{
			Model:              &fakeLiveModel{client: client},
			RequestProcessors:  []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
			ResponseProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, resp *model.LLMResponse) error{failing},
		}
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		_, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		var gotErr error
		for _, err := range seq {
			if err != nil {
				gotErr = err
				break
			}
		}
		if gotErr == nil || gotErr.Error() != "response processor failed" {
			t.Fatalf("stream error = %v, want the response processor's", gotErr)
		}
		// The caller stops at the error without Close: the reader must have
		// returned already.
		writeLocalZone()
	})
}

func TestRunLiveCloseJoinsReaderAndSender(t *testing.T) {
	t.Run("reader", func(t *testing.T) {
		client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
			blockUntilClientCloses(conn)
		})
		f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		for ev, err := range seq {
			if err != nil {
				t.Fatalf("stream error: %v", err)
			}
			if ev != nil && ev.TurnComplete {
				break
			}
		}

		closeOrFail(t, sess, "the run did not stop")

		// The reader reads the clock once its socket is closed.
		writeLocalZone()
		if err := sess.Send(agent.LiveRequest{Content: genai.NewContentFromText("late", genai.RoleUser)}); !errors.Is(err, io.EOF) {
			t.Errorf("Send after Close = %v, want io.EOF", err)
		}
	})

	t.Run("sender", func(t *testing.T) {
		client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
			blockUntilClientCloses(conn)
		})
		f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		runconfig.FromContext(ctx).Live = &agent.LiveRunConfig{SaveLiveBlob: true}
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		drained := startDrain(seq)
		// The sender caches an audio blob before it writes it. Holding the
		// cache's lock parks the sender there, so it does its writing, and
		// reads the clock, only after Close has started tearing down.
		audio := sess.(*liveSessionImpl).audioMgr
		audio.mu.Lock()
		var unlockOnce sync.Once
		unlock := func() { unlockOnce.Do(audio.mu.Unlock) }
		defer unlock()
		if err := sess.Send(agent.LiveRequest{RealtimeInput: &genai.Blob{Data: []byte{0, 0}, MIMEType: "audio/pcm"}}); err != nil {
			t.Fatalf("Send failed: %v", err)
		}
		waitForGoroutine(t, nil, "llminternal.(*Flow).RunLive", "(*AudioCacheManager).CacheInput")

		closeReturned := make(chan struct{})
		go func() {
			_ = sess.Close()
			close(closeReturned)
		}()
		if !waitForGoroutine(t, closeReturned, "[chan receive", "(*liveSessionImpl).Close") {
			unlock()
			t.Fatal("Close returned while the sender was still running")
		}
		unlock()
		select {
		case <-closeReturned:
		case <-time.After(hangTimeout):
			t.Fatal("Close did not return after the sender was released")
		}
		writeLocalZone()
		if _, err := awaitDrain(t, drained); err != nil {
			t.Errorf("stream ended with error %v, want none after Close", err)
		}
	})
}

type blockingArtifacts struct {
	agent.Artifacts
	save func(ctx context.Context, name string, data *genai.Part) (*artifact.SaveResponse, error)
}

func (a *blockingArtifacts) Save(ctx context.Context, name string, data *genai.Part) (*artifact.SaveResponse, error) {
	return a.save(ctx, name, data)
}

func TestRunLiveCloseSuppressesReconnectAnnouncementLog(t *testing.T) {
	dropConn1 := make(chan struct{})
	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if connNum == 1 {
			<-dropConn1
			return
		}
		blockUntilClientCloses(conn)
	})
	f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	runconfig.FromContext(ctx).Live = &agent.LiveRunConfig{SaveLiveBlob: true}
	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	drained := startDrain(seq)
	waitForConns(t, connCount, 1)

	// Hold audioMgr.mu so the sender stays inside CacheInput while connection 1
	// drops and cleanup() parks in connWG.Wait().
	audio := sess.(*liveSessionImpl).audioMgr
	audio.mu.Lock()
	var unlockOnce sync.Once
	unlock := func() { unlockOnce.Do(audio.mu.Unlock) }
	defer unlock()

	if err := sess.Send(agent.LiveRequest{RealtimeInput: &genai.Blob{Data: []byte{0, 0}, MIMEType: "audio/pcm"}}); err != nil {
		t.Fatalf("Send failed: %v", err)
	}
	waitForGoroutine(t, nil, "llminternal.(*Flow).RunLive", "(*AudioCacheManager).CacheInput")

	close(dropConn1)
	waitForGoroutine(t, nil, "llminternal.(*Flow).RunLive", "(*WaitGroup).Wait")

	var logs lockedBuffer
	origOut := log.Writer()
	log.SetOutput(&logs)
	defer log.SetOutput(origOut)

	closeReturned := make(chan struct{})
	go func() {
		_ = sess.Close()
		close(closeReturned)
	}()
	if !waitForGoroutine(t, closeReturned, "[chan receive", "(*liveSessionImpl).Close") {
		unlock()
		t.Fatal("Close returned while cleanup was still waiting for the sender")
	}

	unlock()
	select {
	case <-closeReturned:
	case <-time.After(hangTimeout):
		t.Fatal("Close did not return after the sender was released")
	}
	writeLocalZone()
	if _, err := awaitDrain(t, drained); err != nil {
		t.Errorf("stream ended with error %v, want none after Close", err)
	}
	log.SetOutput(origOut)
	if got := logs.String(); strings.Contains(got, "reconnect attempt") {
		t.Errorf("Flow.RunLive logged reconnect announcement after Close:\n%s", got)
	}
	if got := connCount.Load(); got != 1 {
		t.Errorf("connCount = %d, want 1", got)
	}
}

func TestRunLiveCloseCancelsFlushCachesWithoutError(t *testing.T) {
	const modelAudioTurn = `{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm","data":"AAEC"}}],"role":"model"},"turnComplete":true}}`
	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.TextMessage, []byte(modelAudioTurn))
		blockUntilClientCloses(conn)
	})

	saveStarted := make(chan struct{})
	unblockSave := make(chan struct{})
	var unblockOnce sync.Once
	releaseSave := func() { unblockOnce.Do(func() { close(unblockSave) }) }
	t.Cleanup(releaseSave)

	var (
		saveMu        sync.Mutex
		gotSaveCtxErr error
	)
	artifacts := &blockingArtifacts{
		save: func(ctx context.Context, _ string, _ *genai.Part) (*artifact.SaveResponse, error) {
			close(saveStarted)
			select {
			case <-ctx.Done():
				saveMu.Lock()
				gotSaveCtxErr = ctx.Err()
				saveMu.Unlock()
				return nil, ctx.Err()
			case <-unblockSave:
				return nil, errors.New("save unblocked without context cancellation")
			}
		},
	}

	testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
	if err != nil {
		t.Fatalf("agent.New failed: %v", err)
	}
	created, err := session.InMemoryService().Create(t.Context(), &session.CreateRequest{
		AppName: "app",
		UserID:  "user",
	})
	if err != nil {
		t.Fatalf("session.Create failed: %v", err)
	}
	baseCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	ctx := icontext.NewInvocationContext(
		runconfig.ToContext(baseCtx, &runconfig.RunConfig{
			StreamingMode: runconfig.StreamingModeBidi,
			Live:          &agent.LiveRunConfig{SaveLiveBlob: true},
		}),
		icontext.InvocationContextParams{
			Agent:     testAgent,
			Session:   created.Session,
			Artifacts: artifacts,
		},
	)

	f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	drained := startDrain(seq)
	select {
	case <-saveStarted:
	case <-time.After(hangTimeout):
		t.Fatal("FlushCaches never called Artifacts.Save")
	}

	closed := make(chan struct{})
	go func() {
		_ = sess.Close()
		close(closed)
	}()
	select {
	case <-closed:
	case <-time.After(2 * time.Second):
		releaseSave()
		<-closed
		t.Fatal("Close did not cancel FlushCaches within 2s")
	}
	writeLocalZone()
	if _, err := awaitDrain(t, drained); err != nil {
		t.Errorf("stream ended with error %v, want nil after Close", err)
	}
	saveMu.Lock()
	saveErr := gotSaveCtxErr
	saveMu.Unlock()
	if !errors.Is(saveErr, context.Canceled) {
		t.Errorf("FlushCaches Save ctx.Err() = %v, want context.Canceled", saveErr)
	}
}
