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
	"encoding/base64"
	"errors"
	"iter"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

func TestRunLive_GoAwayReconnectAndVoiceActivityEvents(t *testing.T) {
	var dials atomic.Int32
	client := startLiveServerWithSetupComplete(t, func(connNum int) string {
		return `{"setupComplete":{"sessionId":"live-s` + string(rune('0'+connNum)) + `"}}`
	}, func(connNum int, conn *websocket.Conn) {
		dials.Add(1)
		if connNum == 1 {
			if !writeFrames(t, conn,
				`{"sessionResumptionUpdate":{"newHandle":"h-goaway","resumable":true}}`,
				`{"voiceActivity":{"voiceActivityType":"ACTIVITY_START"}}`,
				`{"goAway":{"timeLeft":"3s"}}`,
			) {
				return
			}
			blockUntilClientCloses(conn)
			return
		}
		if writeFrames(t, conn, serverContentThanks) {
			blockUntilClientCloses(conn)
		}
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: liveOnlyProcessors,
		reconnect:         testLiveReconnectPolicy(3, 10),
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

	events := pullLiveUntil(t, next, func(ev *session.Event) bool {
		return ev.TurnComplete
	})
	cancelAndDrainLive(cancel, next)

	if got := dials.Load(); got != 2 {
		t.Fatalf("dial count = %d, want 2 after GoAway reconnect", got)
	}
	sawVoiceActivity := false
	for _, ev := range events {
		if ev.GoAway != nil {
			t.Errorf("GoAway leaked as session event: %+v", ev)
		}
		if ev.VoiceActivity != nil {
			sawVoiceActivity = true
			if ev.LiveSessionID != "" {
				t.Errorf("standalone VoiceActivity event LiveSessionID = %q, want empty", ev.LiveSessionID)
			}
		}
	}
	if !sawVoiceActivity {
		t.Errorf("expected VoiceActivity event in stream")
	}
}

func TestRunLive_BargeInFlushAndVisualFrameZipArchive(t *testing.T) {
	audioB64 := base64.StdEncoding.EncodeToString([]byte{1, 2, 3, 4})
	userFrameReceived := make(chan struct{})
	client := startLiveServerWithSetupComplete(t, func(int) string {
		return `{"setupComplete":{"sessionId":"s-blob"}}`
	}, func(_ int, conn *websocket.Conn) {
		for range 2 {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
		close(userFrameReceived)
		if !writeFrames(t, conn,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"`+audioB64+`"}}]}}}`,
			`{"serverContent":{"interrupted":true}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"done"}]},"turnComplete":true}}`,
		) {
			return
		}
		blockUntilClientCloses(conn)
	})

	artSvc := artifact.InMemoryService()
	sessSvc := session.InMemoryService()
	created, err := sessSvc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u1", SessionID: "s1"})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	liveCfg := &agent.LiveRunConfig{SaveLiveBlob: true}
	baseCtx, cancel := context.WithCancel(runconfig.ToContext(t.Context(), &runconfig.RunConfig{
		StreamingMode: runconfig.StreamingModeBidi,
		Live:          liveCfg,
	}))
	defer cancel()
	ctx := icontext.NewInvocationContext(baseCtx, icontext.InvocationContextParams{
		Session: created.Session,
		Agent:   &mockAgent{name: "live_agent"},
		Artifacts: &artifactinternal.Artifacts{
			Service:   artSvc,
			AppName:   "app",
			UserID:    "u1",
			SessionID: "s1",
		},
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: liveOnlyProcessors,
	}
	liveSess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = liveSess.Close() }()

	if err := liveSess.Send(agent.LiveRequest{RealtimeInput: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{9, 8}}}); err != nil {
		t.Fatalf("Send audio: %v", err)
	}
	if err := liveSess.Send(agent.LiveRequest{RealtimeInput: &genai.Blob{MIMEType: "image/jpeg", Data: []byte{0xff, 0xd8, 0xff}}}); err != nil {
		t.Fatalf("Send image: %v", err)
	}
	<-userFrameReceived

	next, stop := iter.Pull2(seq)
	defer stop()
	events := pullLiveUntil(t, next, func(ev *session.Event) bool {
		return ev.TurnComplete
	})
	cancelAndDrainLive(cancel, next)

	var kinds []string
	for _, ev := range events {
		switch {
		case ev.Interrupted:
			kinds = append(kinds, "interrupted")
		case ev.Content != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0].FileData != nil:
			uri := ev.Content.Parts[0].FileData.FileURI
			switch {
			case strings.Contains(uri, "output_audio"):
				kinds = append(kinds, "flush_model_audio")
			case strings.Contains(uri, "input_audio"):
				kinds = append(kinds, "flush_user_audio")
			case strings.Contains(uri, "input_visual"):
				kinds = append(kinds, "flush_user_visual")
			}
		case ev.TurnComplete:
			kinds = append(kinds, "turn_complete")
		}
	}
	wantOrder := []string{"interrupted", "flush_model_audio", "flush_user_audio", "flush_user_visual", "turn_complete"}
	if diff := cmp.Diff(wantOrder, kinds); diff != "" {
		t.Errorf("barge-in and turn-complete flush event order mismatch (-want +got):\n%s", diff)
	}
}

func TestStopStreaming_NonStringErrorAndTimeoutStatus(t *testing.T) {
	sess := newLiveSessionImpl()
	if _, err := stopStreaming(t.Context(), sess, 123); err == nil || !strings.Contains(err.Error(), "stop_streaming requires a string function_name") {
		t.Errorf("stopStreaming(non-string) err = %v, want non-string function_name error", err)
	}

	// Register a task whose done channel stays open across a short deadline.
	stuckDone := make(chan struct{})
	var canceled atomic.Bool
	sess.RegisterStreamingTool("slow_stream", "c1", func() { canceled.Store(true) }, stuckDone)
	res, err := stopStreaming(t.Context(), sess, "slow_stream")
	if err != nil {
		t.Fatalf("stopStreaming(slow_stream) err = %v", err)
	}
	if !canceled.Load() {
		t.Errorf("expected cancel to be called on slow_stream")
	}
	if got := res["status"]; got != "The task is not cancelled yet for slow_stream." {
		t.Errorf("status = %v, want timeout status", got)
	}
	close(stuckDone)
	sess.UnregisterStreamingTool("slow_stream", stuckDone)
}

func TestOutputSchemaProcessor_SkippedInLiveRun(t *testing.T) {
	dummyTool, err := functiontool.New(functiontool.Config{Name: "t1", Description: "d"}, func(agent.Context, struct{}) (map[string]any, error) {
		return map[string]any{"ok": true}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	baseAgent := utils.Must(agent.New(agent.Config{Name: "schema_agent"}))
	ag := &mockLLMAgent{
		Agent: baseAgent,
		s: &State{
			Model:        &mockLLM{name: "gemini-2.5-flash"},
			OutputSchema: &genai.Schema{Type: genai.TypeObject},
			Tools:        []tool.Tool{dummyTool},
		},
	}
	f := &Flow{
		Model:             &mockLLM{name: "gemini-2.5-flash"},
		RequestProcessors: []func(agent.InvocationContext, *model.LLMRequest, *Flow) iter.Seq2[*session.Event, error]{basicRequestProcessor, outputSchemaRequestProcessor},
	}
	baseCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent: ag,
	})
	liveCtx := withLiveSettings(baseCtx, f, &agent.LiveRunConfig{})
	req := &model.LLMRequest{Model: "gemini-2.5-flash"}
	for _, procErr := range f.preprocess(liveCtx, req) {
		if procErr != nil && !errors.Is(procErr, context.Canceled) {
			t.Fatalf("preprocess(liveCtx) error = %v", procErr)
		}
	}
	if req.Config != nil && req.Config.ResponseSchema != nil {
		t.Errorf("live request Config.ResponseSchema = %+v, want nil", req.Config.ResponseSchema)
	}
	if _, packed := req.Tools["set_model_response"]; packed {
		t.Errorf("live request packed set_model_response tool, want skipped")
	}
}

func TestRunLive_GoAwayReconnectObeysPolicy(t *testing.T) {
	newGoAwayCtx := func(t *testing.T, timeout time.Duration) (agent.InvocationContext, context.CancelFunc) {
		t.Helper()
		testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
		if err != nil {
			t.Fatal(err)
		}
		baseCtx, cancel := context.WithTimeout(t.Context(), timeout)
		return icontext.NewInvocationContext(
			runconfig.ToContext(baseCtx, &runconfig.RunConfig{
				StreamingMode: runconfig.StreamingModeBidi,
				Live:          &agent.LiveRunConfig{},
			}),
			icontext.InvocationContextParams{Agent: testAgent, InvocationID: "inv-goaway-policy"},
		), cancel
	}

	t.Run("consecutive_goaway_without_content_stops_at_max_attempts", func(t *testing.T) {
		var dials atomic.Int32
		m := &customLiveConnectorModel{
			name: "custom-live",
			connectFn: func(context.Context, *model.LLMRequest) (model.LiveConnection, error) {
				dials.Add(1)
				var sent atomic.Bool
				var conn *customLiveConn
				conn = newCustomLiveConn(func(ctx context.Context) (*model.LLMResponse, error) {
					if sent.CompareAndSwap(false, true) {
						return &model.LLMResponse{GoAway: &genai.LiveServerGoAway{}}, nil
					}
					select {
					case <-conn.closedCh:
						return nil, model.ErrLiveConnectionClosed
					case <-ctx.Done():
						return nil, ctx.Err()
					}
				})
				return conn, nil
			},
		}
		ctx, cancel := newGoAwayCtx(t, 2*time.Second)
		defer cancel()
		f := &Flow{
			Model:             m,
			RequestProcessors: liveOnlyProcessors,
			reconnect:         testLiveReconnectPolicy(4, 20),
		}
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = sess.Close() }()

		_, lastErr := drainLive(t, seq)
		if !errors.Is(lastErr, errLiveReconnectExhausted) {
			t.Fatalf("lastErr = %v, want errLiveReconnectExhausted", lastErr)
		}
		if !strings.Contains(lastErr.Error(), "consecutive") {
			t.Errorf("lastErr = %q, want consecutive-attempt bound", lastErr)
		}
		if got, want := dials.Load(), int32(5); got != want {
			t.Errorf("dials = %d, want %d (1 initial + 4 retries)", got, want)
		}
	})

	t.Run("short_lived_goaway_with_content_stops_at_max_total", func(t *testing.T) {
		var dials atomic.Int32
		m := &customLiveConnectorModel{
			name: "custom-live",
			connectFn: func(context.Context, *model.LLMRequest) (model.LiveConnection, error) {
				dials.Add(1)
				var step atomic.Int32
				var conn *customLiveConn
				conn = newCustomLiveConn(func(ctx context.Context) (*model.LLMResponse, error) {
					switch step.Add(1) {
					case 1:
						return &model.LLMResponse{Content: genai.NewContentFromText("ping", genai.RoleModel)}, nil
					case 2:
						return &model.LLMResponse{GoAway: &genai.LiveServerGoAway{}}, nil
					}
					select {
					case <-conn.closedCh:
						return nil, model.ErrLiveConnectionClosed
					case <-ctx.Done():
						return nil, ctx.Err()
					}
				})
				return conn, nil
			},
		}
		ctx, cancel := newGoAwayCtx(t, 2*time.Second)
		defer cancel()
		f := &Flow{
			Model:             m,
			RequestProcessors: liveOnlyProcessors,
			reconnect:         testLiveReconnectPolicy(4, 6),
		}
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = sess.Close() }()

		events, lastErr := drainLive(t, seq)
		if !errors.Is(lastErr, errLiveReconnectExhausted) {
			t.Fatalf("lastErr = %v, want errLiveReconnectExhausted", lastErr)
		}
		if !strings.Contains(lastErr.Error(), "short-lived connections") {
			t.Errorf("lastErr = %q, want short-lived-connections bound", lastErr)
		}
		if got, want := dials.Load(), int32(7); got != want {
			t.Errorf("dials = %d, want %d (1 initial + 6 retries)", got, want)
		}
		if events == 0 {
			t.Error("events = 0, want content events delivered before ceiling")
		}
	})

	t.Run("default_policy_paces_goaway_reconnects", func(t *testing.T) {
		var dials atomic.Int64
		m := &customLiveConnectorModel{
			name: "custom-live",
			connectFn: func(context.Context, *model.LLMRequest) (model.LiveConnection, error) {
				dials.Add(1)
				var sent atomic.Bool
				var conn *customLiveConn
				conn = newCustomLiveConn(func(ctx context.Context) (*model.LLMResponse, error) {
					if sent.CompareAndSwap(false, true) {
						return &model.LLMResponse{GoAway: &genai.LiveServerGoAway{}}, nil
					}
					select {
					case <-conn.closedCh:
						return nil, model.ErrLiveConnectionClosed
					case <-ctx.Done():
						return nil, ctx.Err()
					}
				})
				return conn, nil
			},
		}
		ctx, cancel := newGoAwayCtx(t, 5*time.Second)
		defer cancel()
		f := &Flow{
			Model:             m,
			RequestProcessors: liveOnlyProcessors,
		}
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatal(err)
		}
		done := startDrain(seq)
		// Default initialBackoff is 250ms with ±20% jitter (>=200ms), so after
		// 120ms the flow must still be waiting on its first backoff.
		time.Sleep(120 * time.Millisecond)
		got := dials.Load()
		_ = sess.Close()
		_, _ = awaitDrain(t, done)

		if got != 1 {
			t.Errorf("dials in 120ms with default policy = %d, want 1", got)
		}
	})

	t.Run("healthy_uptime_goaway_does_not_spend_budget", func(t *testing.T) {
		var dials atomic.Int32
		m := &customLiveConnectorModel{
			name: "custom-live",
			connectFn: func(context.Context, *model.LLMRequest) (model.LiveConnection, error) {
				connNum := dials.Add(1)
				var step atomic.Int32
				var conn *customLiveConn
				conn = newCustomLiveConn(func(ctx context.Context) (*model.LLMResponse, error) {
					n := step.Add(1)
					if connNum <= 4 {
						if n == 1 {
							time.Sleep(25 * time.Millisecond)
							return &model.LLMResponse{GoAway: &genai.LiveServerGoAway{}}, nil
						}
					} else if n == 1 {
						return &model.LLMResponse{
							Content:      genai.NewContentFromText("ready", genai.RoleModel),
							TurnComplete: true,
						}, nil
					}
					select {
					case <-conn.closedCh:
						return nil, model.ErrLiveConnectionClosed
					case <-ctx.Done():
						return nil, ctx.Err()
					}
				})
				return conn, nil
			},
		}
		ctx, cancel := newGoAwayCtx(t, 5*time.Second)
		defer cancel()
		p := testLiveReconnectPolicy(2, 2)
		p.healthyUptime = 10 * time.Millisecond
		f := &Flow{
			Model:             m,
			RequestProcessors: liveOnlyProcessors,
			reconnect:         p,
		}
		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatal(err)
		}
		done := startDrainClosingOnContent(sess, seq)
		events, lastErr := awaitDrain(t, done)
		if lastErr != nil {
			t.Errorf("lastErr = %v, want nil across healthy GoAway rotations", lastErr)
		}
		if events == 0 {
			t.Error("events = 0, want final content turn")
		}
		if got, want := dials.Load(), int32(5); got != want {
			t.Errorf("dials = %d, want %d", got, want)
		}
	})
}

func TestRunLive_ToolCallThenGoAwayThenClientCloseEndsStream(t *testing.T) {
	for _, tc := range []struct {
		name     string
		useQueue bool
	}{
		{name: "session_send_close", useQueue: false},
		{name: "queue_close", useQueue: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var dials atomic.Int32
			goAwaySent := make(chan struct{})
			var goAwayOnce sync.Once
			m := &customLiveConnectorModel{
				name: "custom-live",
				connectFn: func(context.Context, *model.LLMRequest) (model.LiveConnection, error) {
					dials.Add(1)
					var n atomic.Int32
					var conn *customLiveConn
					conn = newCustomLiveConn(func(ctx context.Context) (*model.LLMResponse, error) {
						switch n.Add(1) {
						case 1:
							return &model.LLMResponse{
								Content: &genai.Content{
									Role: genai.RoleModel,
									Parts: []*genai.Part{{
										FunctionCall: &genai.FunctionCall{
											ID:   "c1",
											Name: "end_call",
											Args: map[string]any{},
										},
									}},
								},
							}, nil
						case 2:
							goAwayOnce.Do(func() { close(goAwaySent) })
							return &model.LLMResponse{GoAway: &genai.LiveServerGoAway{}}, nil
						}
						select {
						case <-conn.closedCh:
							return nil, model.ErrLiveConnectionClosed
						case <-ctx.Done():
							return nil, ctx.Err()
						}
					})
					return conn, nil
				},
			}

			q := agent.NewLiveRequestQueue()
			var sessPtr atomic.Pointer[agent.LiveSession]
			f := &Flow{
				Model:             m,
				RequestProcessors: liveOnlyProcessors,
				Tools: []tool.Tool{&mockFunctionTool{name: "end_call", runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
					<-goAwaySent
					// Let the receiver enqueue the GoAway event and exit before
					// the client close stops the sender.
					time.Sleep(20 * time.Millisecond)
					if tc.useQueue {
						q.Close()
					} else if s := sessPtr.Load(); s != nil {
						_ = (*s).Send(agent.LiveRequest{Close: true})
					}
					time.Sleep(20 * time.Millisecond)
					return map[string]any{"ok": true}, nil
				}}},
			}

			ctx, cancel := newLiveInvocationContext(t)
			defer cancel()
			if tc.useQueue {
				ctx = ctx.WithContext(agent.WithLiveRequestQueue(ctx, q))
			}

			sess, seq, err := f.RunLive(ctx)
			if err != nil {
				t.Fatal(err)
			}
			sessPtr.Store(&sess)

			var (
				streamErr error
				events    []*session.Event
			)
			done := make(chan struct{})
			go func() {
				defer close(done)
				for ev, err := range seq {
					if err != nil {
						streamErr = err
					}
					if ev != nil {
						events = append(events, ev)
					}
				}
			}()

			select {
			case <-done:
			case <-time.After(2 * time.Second):
				t.Errorf("stream did not end within 2s after the client sent Close")
				_ = sess.Close()
				<-done
			}

			if streamErr != nil {
				t.Errorf("stream error = %v, want nil", streamErr)
			}
			if got := dials.Load(); got != 1 {
				t.Errorf("dials = %d, want 1 (must not redial after client Close)", got)
			}
			if len(events) != 2 {
				t.Errorf("events count = %d, want 2 (function call and function response)", len(events))
			}
			for _, ev := range events {
				if ev.GoAway != nil {
					t.Errorf("GoAway leaked as session event: %+v", ev)
				}
			}
		})
	}
}
