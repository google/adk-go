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
	"fmt"
	"iter"
	"math"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// drainTimeout bounds how long a test waits for RunLive's iterator to finish.
// Every reconnect test drives a bounded policy, so an iterator that has not
// drained by now is not terminating at all.
const drainTimeout = 30 * time.Second

// intermediaryWebsocketTimeout is how long a working websocket survives behind
// an intermediary that caps total connection duration rather than idle time. A
// Google Cloud load balancer does exactly that, on the backend service's
// timeoutSec, which defaults to 30 seconds; a session behind one is cut and
// redialled at a little under that for as long as the call runs.
//
// intermediaryHeadroom is the margin healthyUptime keeps from that interval, so
// that an intermediary configured tighter than the default still reads as
// ordinary service.
const (
	intermediaryWebsocketTimeout = 25 * time.Second
	intermediaryHeadroom         = 4
)

// testLiveReconnectPolicy is the default policy with the delays shrunk, so a
// test that exercises the bounds does not also sleep through the production
// backoff.
func testLiveReconnectPolicy(maxAttempts, maxTotal int) *liveReconnectPolicy {
	return &liveReconnectPolicy{
		initialBackoff: time.Millisecond,
		maxBackoff:     10 * time.Millisecond,
		jitter:         0,
		maxAttempts:    maxAttempts,
		maxTotal:       maxTotal,
		// Every connection a fake server makes dies in milliseconds, so this
		// only has to exceed that for them all to count as short-lived.
		healthyUptime: time.Second,
	}
}

func newReconnectFlow(client *genai.Client, policy *liveReconnectPolicy) *Flow {
	return &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		reconnect:         policy,
	}
}

type drainResult struct {
	err    error
	events int
}

// startDrain consumes seq to exhaustion on its own goroutine. Draining has to
// begin before the flow is expected to make progress: outputCh is unbuffered,
// so an undrained iterator parks the flow in pushEvent on the first event
// rather than wherever the test means to observe it.
func startDrain(seq iter.Seq2[*session.Event, error]) <-chan drainResult {
	done := make(chan drainResult, 1)
	go func() {
		var r drainResult
		for ev, err := range seq {
			if err != nil {
				r.err = err
			}
			if ev != nil {
				r.events++
			}
		}
		done <- r
	}()
	return done
}

func awaitDrain(t *testing.T, done <-chan drainResult) (events int, lastErr error) {
	t.Helper()
	select {
	case r := <-done:
		return r.events, r.err
	case <-time.After(drainTimeout):
		t.Fatal("iterator never drained: the flow is not terminating")
		return 0, nil
	}
}

// drainLive drains seq and waits for it to finish.
func drainLive(t *testing.T, seq iter.Seq2[*session.Event, error]) (events int, lastErr error) {
	t.Helper()
	return awaitDrain(t, startDrain(seq))
}

// waitForReconnectBackoff blocks until a RunLive goroutine is parked in the
// reconnect wait, so a teardown test is observing the wait and not some earlier
// point in the loop.
func waitForReconnectBackoff(t *testing.T) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		_, stacks := runLiveStacks()
		if strings.Contains(stacks, "llminternal.waitBeforeReconnect") {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("no RunLive goroutine ever reached the reconnect backoff")
}

// TestRunLiveBoundsADeadEndpoint pins the bug this policy exists for: an
// endpoint that completes the websocket handshake and then hangs up must not
// redial without limit, and the caller must be told the session is over.
func TestRunLiveBoundsADeadEndpoint(t *testing.T) {
	t.Parallel()
	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		// Hard close straight after setupComplete.
	})
	f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	_, lastErr := drainLive(t, seq)

	if !errors.Is(lastErr, errLiveReconnectExhausted) {
		t.Errorf("caller got err %v, want one wrapping errLiveReconnectExhausted", lastErr)
	}
	if !strings.Contains(fmt.Sprint(lastErr), "consecutive") {
		t.Errorf("err %q does not name the consecutive-attempt bound", lastErr)
	}
	// One initial dial plus maxAttempts retries.
	if got, want := connCount.Load(), int32(5); got != want {
		t.Errorf("dialled %d times, want %d", got, want)
	}
}

// TestRunLiveBoundsAOneFramePerConnectionBackend covers the hole the
// consecutive-attempt budget alone leaves: a backend that serves one content
// frame and then hangs up resets that budget on every connection, so only the
// invocation-wide ceiling ends the session.
func TestRunLiveBoundsAOneFramePerConnectionBackend(t *testing.T) {
	t.Parallel()
	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
		// Give the flow time to consume the frame and reset the consecutive
		// budget before the connection dies.
		time.Sleep(20 * time.Millisecond)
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
		t.Errorf("caller got err %v, want one wrapping errLiveReconnectExhausted", lastErr)
	}
	if !strings.Contains(fmt.Sprint(lastErr), "short-lived connections") {
		t.Errorf("err %q does not name the invocation-wide bound", lastErr)
	}
	// The consecutive budget keeps resetting, so the session must stop on the
	// ceiling: 1 initial dial + maxTotal retries.
	if got, want := connCount.Load(), int32(7); got != want {
		t.Errorf("dialled %d times, want %d", got, want)
	}
	if events == 0 {
		t.Error("caller received no events, so the reset path was never taken")
	}
}

// TestRunLiveReconnectSurvivesATransientDrop guards the other direction: the
// bounds must not kill a session that recovers.
func TestRunLiveReconnectSurvivesATransientDrop(t *testing.T) {
	t.Parallel()
	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if connNum == 1 {
			return // one abrupt drop
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong)); err != nil {
			return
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

	// Key on content, not on any event: the turn that proves recovery is the
	// pong from a connection after the drop.
	sawTurn := make(chan struct{})
	var wg sync.WaitGroup
	var streamErr error
	wg.Go(func() {
		once := false
		for ev, err := range seq {
			if err != nil {
				streamErr = err
			}
			if ev != nil && ev.LLMResponse.Content != nil && !once {
				once = true
				close(sawTurn)
			}
		}
	})
	select {
	case <-sawTurn:
	case <-time.After(drainTimeout):
		t.Fatal("never served a turn after the transient drop")
	}
	_ = sess.Close()
	// Wait for the drain goroutine before asserting, so it cannot log after
	// the test returns and so streamErr is safe to read.
	wg.Wait()

	if streamErr != nil {
		t.Errorf("caller got an error after a recoverable drop: %v", streamErr)
	}
	if got := connCount.Load(); got != 2 {
		t.Errorf("dialled %d times, want 2", got)
	}
}

// TestRunLiveResumedConnectionDoesNotReplayHistory pins that a reconnect which
// resumes the session with the server's handle does not send the conversation
// history again. The server already holds it, and SendHistory ends a history
// whose last turn is the user's with turnComplete, so a replay would also have
// the model answer that turn a second time. The server reports the session as
// not resumable just before the drop, as it does while the model is answering,
// so the reconnect also has to keep the handle it was offered before that.
func TestRunLiveResumedConnectionDoesNotReplayHistory(t *testing.T) {
	t.Parallel()
	const handle = "handle-1"
	firstConnFrame := make(chan string, 1)
	resumedConnSetup := make(chan []byte, 1)
	resumedConnFrames := make(chan []string, 1)
	client, connCount, _ := startLiveServerWithSetup(t, func(connNum int, frame []byte) {
		if connNum == 2 {
			resumedConnSetup <- frame
		}
	}, func(connNum int, conn *websocket.Conn) {
		switch connNum {
		case 1:
			_, frame, err := conn.ReadMessage()
			if err != nil {
				t.Errorf("reading the first connection's history failed: %v", err)
				return
			}
			firstConnFrame <- string(frame)
			for _, update := range []string{
				`{"sessionResumptionUpdate":{"newHandle":"` + handle + `","resumable":true}}`,
				`{"sessionResumptionUpdate":{"resumable":false}}`,
			} {
				if err := conn.WriteMessage(websocket.TextMessage, []byte(update)); err != nil {
					return
				}
			}
			// Then the connection drops.
		case 2:
			if err := conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong)); err != nil {
				return
			}
			// Everything the client sends until it closes. A history replay is
			// written before the client reads the turn above, so it is here.
			var frames []string
			for {
				_, frame, err := conn.ReadMessage()
				if err != nil {
					break
				}
				frames = append(frames, string(frame))
			}
			resumedConnFrames <- frames
		}
	})
	f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
	f.RequestProcessors = append(f.RequestProcessors, func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
		req.Contents = []*genai.Content{genai.NewContentFromText("Book a table for two.", genai.RoleUser)}
		return func(yield func(*session.Event, error) bool) {}
	})
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	done := startDrainClosingOnContent(sess, seq)

	select {
	case frame := <-firstConnFrame:
		if !strings.Contains(frame, `"clientContent"`) {
			t.Fatalf("first connection got %s, want the history as clientContent", frame)
		}
	case <-time.After(drainTimeout):
		t.Fatal("the first connection never received the history")
	}
	select {
	case frames := <-resumedConnFrames:
		for _, frame := range frames {
			if strings.Contains(frame, `"clientContent"`) {
				t.Errorf("resumed connection replayed the history: %s", frame)
			}
		}
	case <-time.After(drainTimeout):
		t.Fatal("the session never resumed on a second connection")
	}
	if _, err := awaitDrain(t, done); err != nil {
		t.Errorf("caller got an error after a resumed drop: %v", err)
	}

	select {
	case setupFrame := <-resumedConnSetup:
		if got := decodeSetupResumptionHandle(t, setupFrame); got != handle {
			t.Errorf("resumed connection setup handle = %q, want %q", got, handle)
		}
	case <-time.After(drainTimeout):
		t.Fatal("the second connection never sent a setup frame")
	}
	if got := connCount.Load(); got != 2 {
		t.Errorf("dialled %d times, want 2", got)
	}
}

type wrappedInvocationContext struct {
	agent.InvocationContext
}

func (w *wrappedInvocationContext) WithContext(ctx context.Context) agent.InvocationContext {
	return &wrappedInvocationContext{InvocationContext: w.InvocationContext.WithContext(ctx)}
}

func decodeSetupResumptionHandle(t *testing.T, setupFrame []byte) string {
	t.Helper()
	var msg struct {
		Setup struct {
			SessionResumption struct {
				Handle string `json:"handle"`
			} `json:"sessionResumption"`
		} `json:"setup"`
	}
	if err := json.Unmarshal(setupFrame, &msg); err != nil {
		t.Fatalf("decoding setup frame %q: %v", setupFrame, err)
	}
	return msg.Setup.SessionResumption.Handle
}

func TestRunLiveResumptionWorksWithCustomInvocationContext(t *testing.T) {
	t.Parallel()
	const handle = "custom-ctx-handle"
	resumedConnSetup := make(chan []byte, 1)
	client, connCount, _ := startLiveServerWithSetup(t, func(connNum int, frame []byte) {
		if connNum == 2 {
			resumedConnSetup <- frame
		}
	}, func(connNum int, conn *websocket.Conn) {
		switch connNum {
		case 1:
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"sessionResumptionUpdate":{"newHandle":"`+handle+`","resumable":true}}`))
		case 2:
			_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
			blockUntilClientCloses(conn)
		}
	})

	f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
	baseCtx, cancel := newLiveInvocationContext(t)
	defer cancel()
	ctx := &wrappedInvocationContext{InvocationContext: baseCtx}

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	done := startDrainClosingOnContent(sess, seq)

	select {
	case setupFrame := <-resumedConnSetup:
		if got := decodeSetupResumptionHandle(t, setupFrame); got != handle {
			t.Errorf("resumed connection setup handle = %q, want %q", got, handle)
		}
	case <-time.After(drainTimeout):
		t.Fatal("the second connection never sent a setup frame")
	}
	if _, err := awaitDrain(t, done); err != nil {
		t.Errorf("caller got an error after resumed drop: %v", err)
	}
	if got := connCount.Load(); got != 2 {
		t.Errorf("dialled %d times, want 2", got)
	}
}

func TestRunLiveResumptionUpdateConcurrentWithAudioFlush(t *testing.T) {
	t.Parallel()
	const finalHandle = "rotated-handle-10"
	resumedConnSetup := make(chan []byte, 1)
	client, connCount, _ := startLiveServerWithSetup(t, func(connNum int, frame []byte) {
		if connNum == 2 {
			resumedConnSetup <- frame
		}
	}, func(connNum int, conn *websocket.Conn) {
		switch connNum {
		case 1:
			for i := 1; i <= 10; i++ {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm","data":"AQID"}}],"role":"model"},"turnComplete":true}}`))
				_ = conn.WriteMessage(websocket.TextMessage, []byte(fmt.Sprintf(`{"sessionResumptionUpdate":{"newHandle":"rotated-handle-%d","resumable":true}}`, i)))
			}
		case 2:
			_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
			blockUntilClientCloses(conn)
		}
	})

	f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
	ctx, cancel := newLiveBlobInvocationContext(t, true, &scriptedAudioArtifacts{}, "")
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	done := startDrain(seq)

	select {
	case setupFrame := <-resumedConnSetup:
		if got := decodeSetupResumptionHandle(t, setupFrame); got != finalHandle {
			t.Errorf("resumed connection setup handle = %q, want %q", got, finalHandle)
		}
	case <-time.After(drainTimeout):
		t.Fatal("the second connection never sent a setup frame")
	}
	_ = sess.Close()
	if _, err := awaitDrain(t, done); err != nil {
		t.Errorf("caller got an error: %v", err)
	}
	if got := connCount.Load(); got != 2 {
		t.Errorf("dialled %d times, want 2", got)
	}
}

// TestRunLiveCallerHandleDoesNotReplayHistory covers the other way a
// connection resumes: the caller hands RunLive a handle from an earlier run in
// LiveRunConfig.SessionResumption. That first connection resumes the session
// too, so it must not replay the history either.
func TestRunLiveCallerHandleDoesNotReplayHistory(t *testing.T) {
	t.Parallel()
	frames := make(chan []string, 1)
	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong)); err != nil {
			return
		}
		var got []string
		for {
			_, frame, err := conn.ReadMessage()
			if err != nil {
				break
			}
			got = append(got, string(frame))
		}
		frames <- got
	})
	f := newReconnectFlow(client, testLiveReconnectPolicy(4, 20))
	f.RequestProcessors = append(f.RequestProcessors, func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
		req.Contents = []*genai.Content{genai.NewContentFromText("Book a table for two.", genai.RoleUser)}
		return func(yield func(*session.Event, error) bool) {}
	})
	testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
	if err != nil {
		t.Fatalf("agent.New failed: %v", err)
	}
	ctx := icontext.NewInvocationContext(
		runconfig.ToContext(t.Context(), &runconfig.RunConfig{
			StreamingMode: runconfig.StreamingModeBidi,
			Live: &agent.LiveRunConfig{
				SessionResumption: &genai.SessionResumptionConfig{Handle: "earlier-run-handle"},
			},
		}),
		icontext.InvocationContextParams{Agent: testAgent},
	)

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	done := startDrainClosingOnContent(sess, seq)

	select {
	case got := <-frames:
		for _, frame := range got {
			if strings.Contains(frame, `"clientContent"`) {
				t.Errorf("connection resuming the caller's handle replayed the history: %s", frame)
			}
		}
	case <-time.After(drainTimeout):
		t.Fatal("the connection never closed")
	}
	if _, err := awaitDrain(t, done); err != nil {
		t.Errorf("caller got an error: %v", err)
	}
}

// startDrainClosingOnContent is startDrain that closes sess once the first
// event with content arrives, which ends a session the server keeps open.
func startDrainClosingOnContent(sess agent.LiveSession, seq iter.Seq2[*session.Event, error]) <-chan drainResult {
	done := make(chan drainResult, 1)
	go func() {
		var r drainResult
		for ev, err := range seq {
			if err != nil {
				r.err = err
			}
			if ev != nil {
				r.events++
				if ev.LLMResponse.Content != nil {
					_ = sess.Close()
				}
			}
		}
		done <- r
	}()
	return done
}

// TestRunLiveReconnectStopsOnTeardown pins that neither Close nor cancellation
// waits out the backoff, and that neither dials again afterwards.
func TestRunLiveReconnectStopsOnTeardown(t *testing.T) {
	tests := []struct {
		name     string
		teardown func(sess agent.LiveSession, cancel context.CancelFunc)
		wantErr  bool
	}{
		{
			name:     "close",
			teardown: func(sess agent.LiveSession, cancel context.CancelFunc) { _ = sess.Close() },
		},
		{
			name:     "cancel",
			teardown: func(sess agent.LiveSession, cancel context.CancelFunc) { cancel() },
			wantErr:  true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			baseline, _ := runLiveStacks()
			client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {})
			// A backoff far longer than the test, so the flow is certain to be
			// parked in the wait when teardown lands.
			p := testLiveReconnectPolicy(100, 100)
			p.initialBackoff = time.Hour
			p.maxBackoff = time.Hour
			f := newReconnectFlow(client, p)
			ctx, cancel := newLiveInvocationContext(t)
			defer cancel()

			sess, seq, err := f.RunLive(ctx)
			if err != nil {
				t.Fatalf("RunLive failed: %v", err)
			}
			drained := startDrain(seq)
			waitForConns(t, connCount, 1)
			waitForReconnectBackoff(t)
			tc.teardown(sess, cancel)

			_, lastErr := awaitDrain(t, drained)
			if tc.wantErr && !errors.Is(lastErr, context.Canceled) {
				t.Errorf("caller got err %v, want context.Canceled", lastErr)
			}
			if !tc.wantErr && lastErr != nil {
				t.Errorf("Close reported err %v, want none", lastErr)
			}
			if got := connCount.Load(); got != 1 {
				t.Errorf("dialled %d times, want 1: a torn-down session must not redial", got)
			}
			// The iterator ends on Close whether or not the flow goroutine
			// noticed, so the drain above proves nothing on its own. This is
			// what pins the wait as interruptible: an uninterruptible one
			// leaves the goroutine parked for the full hour.
			assertNoRunLiveLeak(t, baseline)
		})
	}
}

// TestRunLiveChargesAFailedRedialToTheBudget covers the path where the endpoint
// stops accepting connections partway through a session. Without this the
// backoff is unreachable in the outage it exists for, because the first failed
// dial would end the session outright.
func TestRunLiveChargesAFailedRedialToTheBudget(t *testing.T) {
	t.Parallel()
	client, connCount, closeServer := startClosableLiveServer(t, func(connNum int, conn *websocket.Conn) {})
	f := newReconnectFlow(client, testLiveReconnectPolicy(3, 20))
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	waitForConns(t, connCount, 1)
	closeServer() // every later dial is refused

	_, lastErr := drainLive(t, seq)
	if !errors.Is(lastErr, errLiveReconnectExhausted) {
		t.Errorf("caller got err %v, want one wrapping errLiveReconnectExhausted: a refused redial must be charged to the budget, not end the session", lastErr)
	}
}

// TestRunLiveFirstConnectFailureIsFatal pins the opposite rule: nothing ever
// connected, so this is bad credentials or an unknown model, and retrying only
// delays a permanent error.
func TestRunLiveFirstConnectFailureIsFatal(t *testing.T) {
	t.Parallel()
	client, connCount, closeServer := startClosableLiveServer(t, func(connNum int, conn *websocket.Conn) {})
	closeServer()

	f := newReconnectFlow(client, testLiveReconnectPolicy(5, 20))
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	_, lastErr := drainLive(t, seq)
	if lastErr == nil {
		t.Fatal("caller got no error for a connection that never succeeded")
	}
	if errors.Is(lastErr, errLiveReconnectExhausted) {
		t.Errorf("err %v means the first dial was retried; it must fail fast", lastErr)
	}
	if got := connCount.Load(); got != 0 {
		t.Errorf("server accepted %d connections, want 0", got)
	}
}

func TestLiveReconnectPolicyNextBackoff(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		p    *liveReconnectPolicy
		in   time.Duration
		want time.Duration
	}{
		{
			name: "doubles",
			p:    &liveReconnectPolicy{maxBackoff: time.Minute},
			in:   250 * time.Millisecond,
			want: 500 * time.Millisecond,
		},
		{
			name: "saturates at the cap",
			p:    &liveReconnectPolicy{maxBackoff: 5 * time.Second},
			in:   4 * time.Second,
			want: 5 * time.Second,
		},
		{
			name: "saturates rather than overshooting the cap",
			p:    &liveReconnectPolicy{maxBackoff: 5 * time.Second},
			in:   3 * time.Second,
			want: 5 * time.Second,
		},
		{
			// Doubling near the top of the range wraps negative, which would
			// fire the next timer at once and restore the hot loop.
			name: "a delay at the top of the range cannot wrap",
			p:    &liveReconnectPolicy{maxBackoff: math.MaxInt64},
			in:   time.Duration(math.MaxInt64 - 1),
			want: time.Duration(math.MaxInt64),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.p.nextBackoff(tc.in); got != tc.want {
				t.Errorf("nextBackoff(%v) = %v, want %v", tc.in, got, tc.want)
			}
		})
	}
}

func TestLiveReconnectPolicyJittered(t *testing.T) {
	t.Parallel()
	t.Run("stays within the band and varies", func(t *testing.T) {
		p := &liveReconnectPolicy{jitter: 0.2}
		const base = time.Second
		lo, hi := time.Duration(0.8*float64(base)), time.Duration(1.2*float64(base))
		seen := map[time.Duration]bool{}
		for range 200 {
			got := p.jittered(base)
			if got < lo || got > hi {
				t.Fatalf("jittered(%v) = %v, want within [%v, %v]", base, got, lo, hi)
			}
			seen[got] = true
		}
		// Without spread every client that dropped together redials together,
		// which is the behavior the jitter exists to prevent.
		if len(seen) < 2 {
			t.Error("jittered returned a single value: delays are not being spread")
		}
	})

	degenerate := []struct {
		name string
		p    *liveReconnectPolicy
		in   time.Duration
		want time.Duration
	}{
		{name: "no jitter is exact", p: &liveReconnectPolicy{}, in: time.Second, want: time.Second},
		{name: "zero delay", p: &liveReconnectPolicy{jitter: 0.2}, in: 0, want: 0},
		{name: "negative delay", p: &liveReconnectPolicy{jitter: 0.2}, in: -time.Second, want: 0},
	}
	for _, tc := range degenerate {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.p.jittered(tc.in); got != tc.want {
				t.Errorf("jittered(%v) = %v, want %v", tc.in, got, tc.want)
			}
		})
	}
}

func TestDefaultLiveReconnectPolicy(t *testing.T) {
	t.Parallel()
	p := defaultLiveReconnectPolicy()
	if p.maxAttempts <= 0 || p.maxTotal <= 0 {
		t.Fatalf("policy has no bound: maxAttempts=%d maxTotal=%d", p.maxAttempts, p.maxTotal)
	}
	if p.initialBackoff <= 0 {
		t.Errorf("initialBackoff = %v: a non-positive delay restores the hot loop", p.initialBackoff)
	}
	if p.jitter <= 0 {
		t.Errorf("jitter = %v: without spread every client redials in lockstep", p.jitter)
	}
	// The cap has to be reachable within the consecutive budget, or it is dead
	// configuration that only bites if maxAttempts is later raised.
	d := p.initialBackoff
	for range p.maxAttempts - 1 {
		d = p.nextBackoff(d)
	}
	if d < p.maxBackoff {
		t.Errorf("backoff reaches only %v in %d attempts, so maxBackoff %v is unreachable", d, p.maxAttempts, p.maxBackoff)
	}
	// The worst case a caller waits before learning the session is dead, which
	// is also how long Send can stall, since no writer goroutine exists while
	// the flow is backing off.
	var worst time.Duration
	d = p.initialBackoff
	for range p.maxAttempts {
		worst += d
		d = p.nextBackoff(d)
	}
	if worst > 30*time.Second {
		t.Errorf("worst-case reconnect window is %v; that is how long Send blocks with no way for the caller to bound it", worst)
	}
	// healthyUptime decides which connections spend the ceiling, so it has to
	// clear both of the intervals it sits between. Above it, a connection an
	// intermediary cut is ordinary service: charging those spends the whole
	// ceiling on a session that is working.
	if p.healthyUptime*intermediaryHeadroom > intermediaryWebsocketTimeout {
		t.Errorf("healthyUptime = %v, want at most %v (%dx under the %v an intermediary cycles a working connection at); at this setting such a session ends after %v",
			p.healthyUptime, intermediaryWebsocketTimeout/intermediaryHeadroom, intermediaryHeadroom,
			intermediaryWebsocketTimeout, time.Duration(p.maxTotal+1)*intermediaryWebsocketTimeout)
	}
	// Below it, a backend that hangs up after every frame: content restarts the
	// backoff, so it comes back every initialBackoff, and the ceiling reaches it
	// only while that cycle still reads as short-lived.
	if p.healthyUptime <= intermediaryHeadroom*p.initialBackoff {
		t.Errorf("healthyUptime = %v, want well above initialBackoff %v: a backend that hangs up after every frame returns at that pace and no bound reaches it",
			p.healthyUptime, p.initialBackoff)
	}
}

func TestTornDown(t *testing.T) {
	t.Parallel()
	t.Run("open session", func(t *testing.T) {
		if tornDown(t.Context(), newLiveSessionImpl()) {
			t.Error("tornDown = true for a live session and an uncancelled context")
		}
	})
	t.Run("closed session", func(t *testing.T) {
		sess := newLiveSessionImpl()
		_ = sess.Close()
		if !tornDown(t.Context(), sess) {
			t.Error("tornDown = false after Close")
		}
	})
	t.Run("cancelled context", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if !tornDown(ctx, newLiveSessionImpl()) {
			t.Error("tornDown = false after the invocation was cancelled")
		}
	})
}

func TestWaitBeforeReconnect(t *testing.T) {
	t.Parallel()
	t.Run("proceeds when nothing tore down", func(t *testing.T) {
		if err := waitBeforeReconnect(t.Context(), make(chan struct{}), time.Millisecond); err != nil {
			t.Errorf("waitBeforeReconnect = %v, want nil with open stop channel and active context", err)
		}
	})

	// A teardown that lands as the timer fires leaves the select with two ready
	// cases, and select picks uniformly among them. Without the re-check after
	// the timer this returns nil about half the time and dials a socket nobody
	// reads, so one call proves nothing: repeat until a coin-flip bug cannot
	// survive.
	const flips = 200
	t.Run("refuses a closed session even when the timer is already ready", func(t *testing.T) {
		for i := range flips {
			stop := make(chan struct{})
			close(stop)
			if err := waitBeforeReconnect(t.Context(), stop, 0); !errors.Is(err, errLiveSessionClosed) {
				t.Fatalf("iteration %d: waitBeforeReconnect = %v, want errLiveSessionClosed", i, err)
			}
		}
	})
	t.Run("refuses a cancelled context even when the timer is already ready", func(t *testing.T) {
		for i := range flips {
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			if err := waitBeforeReconnect(ctx, make(chan struct{}), 0); !errors.Is(err, context.Canceled) {
				t.Fatalf("iteration %d: waitBeforeReconnect = %v, want context.Canceled", i, err)
			}
		}
	})
}

// TestRunLiveCeilingSparesLongLivedConnections covers the other side of the
// invocation-wide ceiling. The Live API cycles a connection as ordinary
// lifecycle, so counting every reconnect would end a long healthy call once it
// had been cycled maxTotal times.
func TestRunLiveCeilingSparesLongLivedConnections(t *testing.T) {
	t.Parallel()
	const connLifetime = 120 * time.Millisecond
	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
		time.Sleep(connLifetime)
	})
	p := testLiveReconnectPolicy(100, 2)
	p.healthyUptime = connLifetime / 4
	f := newReconnectFlow(client, p)
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	var wg sync.WaitGroup
	var streamErr error
	wg.Go(func() {
		for _, err := range seq {
			if err != nil {
				streamErr = err
			}
		}
	})

	// Long enough for many more cycles than maxTotal.
	time.Sleep(10 * connLifetime)
	got := connCount.Load()
	_ = sess.Close()
	wg.Wait()

	if streamErr != nil {
		t.Errorf("session ended with %v; connections that served past healthyUptime must not spend the ceiling", streamErr)
	}
	if want := int32(p.maxTotal + 1); got <= want {
		t.Errorf("dialled %d times, want more than %d: the ceiling stopped a healthy session", got, want)
	}
}

// TestRunLiveCeilingSparesAnIntermediaryCycledSession models a working session
// behind an intermediary that caps how long a websocket may live. The model
// serves content throughout and every connection dies on the intermediary's
// clock rather than on anything wrong with the backend, so none of them may
// spend a ceiling slot: a session that pays one per cycle is over within
// minutes.
//
// Both the intermediary's interval and healthyUptime are divided by the same
// factor, because what decides this is the margin between the two and not their
// absolute size. At full scale the session dies eight minutes in, which is no
// use as a test.
func TestRunLiveCeilingSparesAnIntermediaryCycledSession(t *testing.T) {
	t.Parallel()
	const (
		scale        = 100
		connLifetime = intermediaryWebsocketTimeout / scale
	)
	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
		time.Sleep(connLifetime)
	})
	// A ceiling this low ends a misclassified session inside the test rather
	// than after the twenty cycles the default would take.
	p := testLiveReconnectPolicy(100, 2)
	p.healthyUptime = defaultLiveReconnectHealthyUptime / scale
	f := newReconnectFlow(client, p)
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	var wg sync.WaitGroup
	var streamErr error
	wg.Go(func() {
		for _, err := range seq {
			if err != nil {
				streamErr = err
			}
		}
	})

	// Long enough for more cycles than the ceiling would allow.
	time.Sleep(6 * connLifetime)
	got := connCount.Load()
	_ = sess.Close()
	wg.Wait()

	if streamErr != nil {
		t.Errorf("session ended with %v; a connection an intermediary cut after %v of service must not spend the ceiling", streamErr, connLifetime)
	}
	if want := int32(p.maxTotal + 1); got <= want {
		t.Errorf("dialled %d times, want more than %d: the ceiling ended a session that was serving content", got, want)
	}
}

// TestRunLiveConsecutiveBudgetSparesASilentSession covers the session the
// consecutive budget must not end: nobody is speaking, so the model sends no
// content, and the Live API cycles the connection as ordinary lifecycle. With
// no content to reset that budget, how long each connection lasts is the only
// thing separating this session from a backend that hangs up on every dial.
func TestRunLiveConsecutiveBudgetSparesASilentSession(t *testing.T) {
	t.Parallel()
	const connLifetime = 120 * time.Millisecond
	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		// No content on any connection, only the setup exchange and a drop.
		time.Sleep(connLifetime)
	})
	// A ceiling far above the dials this test can reach, so the
	// consecutive-attempt bound is the only one that can fire.
	p := testLiveReconnectPolicy(2, 1000)
	p.healthyUptime = connLifetime / 4
	f := newReconnectFlow(client, p)
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	var wg sync.WaitGroup
	var streamErr error
	wg.Go(func() {
		for _, err := range seq {
			if err != nil {
				streamErr = err
			}
		}
	})

	// Long enough for many more cycles than maxAttempts.
	time.Sleep(10 * connLifetime)
	got := connCount.Load()
	_ = sess.Close()
	wg.Wait()

	if streamErr != nil {
		t.Errorf("session ended with %v; a connection that served past healthyUptime must not spend the consecutive budget", streamErr)
	}
	if want := int32(p.maxAttempts + 1); got <= want {
		t.Errorf("dialled %d times, want more than %d: the consecutive budget killed a silent session", got, want)
	}
}

// TestRunLiveCeilingIgnoresConsumerLatency pins where a connection's life is
// measured. The consumer loop blocks on the caller between dequeuing the error
// and acting on it, so reading the clock there charges the caller's own
// slowness to the connection: a backend that dies at once then reads as healthy
// and spends none of the ceiling.
//
// The server sends one turnComplete frame per connection, so each connection
// produces exactly one event. The frame has no content, so it does not reset
// the consecutive budget. The reader hands the event off and is free again
// before it meets the error, which is what puts the caller's delay after the
// error is stamped rather than before.
func TestRunLiveCeilingIgnoresConsumerLatency(t *testing.T) {
	t.Parallel()
	client, connCount := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"serverContent":{"turnComplete":true}}`))
	})
	// maxAttempts well above maxTotal, so the ceiling is what fires.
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
		for _, err := range seq {
			if err != nil {
				streamErr = err
			}
			// Far slower than healthyUptime, which is the whole point.
			time.Sleep(10 * p.healthyUptime)
		}
	})

	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(drainTimeout):
		t.Fatalf("still reconnecting after %v (%d dials): the caller's latency is being credited as connection uptime",
			drainTimeout, connCount.Load())
	}
	// Name the bound, not just the sentinel: with the clock read at the wrong
	// place these connections look healthy, the ceiling never fires, and the
	// session ends far later on the consecutive-attempt bound instead.
	if !strings.Contains(fmt.Sprint(streamErr), "short-lived connections") {
		t.Errorf("session ended with %v, want the short-lived-connection ceiling to fire", streamErr)
	}
}

func TestResumptionConfig(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name       string
		existing   *genai.SessionResumptionConfig
		handle     string
		isVertexAI bool
		want       *genai.SessionResumptionConfig
	}{
		{
			name:       "empty handle keeps nil existing",
			existing:   nil,
			handle:     "",
			isVertexAI: true,
			want:       nil,
		},
		{
			name:       "empty handle preserves existing handle",
			existing:   &genai.SessionResumptionConfig{Handle: "prev-handle"},
			handle:     "",
			isVertexAI: false,
			want:       &genai.SessionResumptionConfig{Handle: "prev-handle"},
		},
		{
			name:       "new handle creates config on Gemini API",
			existing:   nil,
			handle:     "h1",
			isVertexAI: false,
			want:       &genai.SessionResumptionConfig{Handle: "h1"},
		},
		{
			name:       "new handle sets Transparent on Vertex AI",
			existing:   nil,
			handle:     "h1",
			isVertexAI: true,
			want:       &genai.SessionResumptionConfig{Handle: "h1", Transparent: true},
		},
		{
			name:       "rotates handle without mutating existing and preserves Transparent",
			existing:   &genai.SessionResumptionConfig{Handle: "h1", Transparent: true},
			handle:     "h2",
			isVertexAI: false,
			want:       &genai.SessionResumptionConfig{Handle: "h2", Transparent: true},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var origCopy genai.SessionResumptionConfig
			if tc.existing != nil {
				origCopy = *tc.existing
			}
			got := resumptionConfig(tc.existing, tc.handle, tc.isVertexAI)
			if tc.want == nil {
				if got != nil {
					t.Fatalf("resumptionConfig() = %+v, want nil", got)
				}
				return
			}
			if got == nil {
				t.Fatalf("resumptionConfig() = nil, want %+v", tc.want)
			}
			if *got != *tc.want {
				t.Errorf("resumptionConfig() = %+v, want %+v", *got, *tc.want)
			}
			if tc.existing != nil && *tc.existing != origCopy {
				t.Errorf("existing was mutated: got %+v, want %+v", *tc.existing, origCopy)
			}
		})
	}
}
