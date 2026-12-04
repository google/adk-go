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
	"errors"
	"iter"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

type customLiveConn struct {
	mu            sync.Mutex
	historyCalls  [][]*genai.Content
	realtimeCalls []any
	contentCalls  []struct {
		content *genai.Content
		partial bool
	}
	closed   atomic.Bool
	closedCh chan struct{}
	recvFn   func(ctx context.Context) (*model.LLMResponse, error)
}

func newCustomLiveConn(recvFn func(ctx context.Context) (*model.LLMResponse, error)) *customLiveConn {
	return &customLiveConn{
		closedCh: make(chan struct{}),
		recvFn:   recvFn,
	}
}

func (c *customLiveConn) SendHistory(_ context.Context, history []*genai.Content) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.historyCalls = append(c.historyCalls, slices.Clone(history))
	return nil
}

func (c *customLiveConn) SendContent(_ context.Context, content *genai.Content, partial bool) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.contentCalls = append(c.contentCalls, struct {
		content *genai.Content
		partial bool
	}{content: content, partial: partial})
	return nil
}

func (c *customLiveConn) SendRealtime(_ context.Context, input any) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.realtimeCalls = append(c.realtimeCalls, input)
	return nil
}

func (c *customLiveConn) SendAudioStreamEnd(context.Context) error { return nil }

func (c *customLiveConn) SendContextUpdate(context.Context, model.LiveContextUpdate) error {
	return nil
}

func (c *customLiveConn) Recv(ctx context.Context) (*model.LLMResponse, error) {
	if c.recvFn != nil {
		return c.recvFn(ctx)
	}
	select {
	case <-c.closedCh:
		return nil, model.ErrLiveConnectionClosed
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (c *customLiveConn) Close() error {
	if c.closed.CompareAndSwap(false, true) {
		close(c.closedCh)
	}
	return nil
}

type customLiveConnectorModel struct {
	name        string
	clientCalls atomic.Int32
	connectFn   func(ctx context.Context, req *model.LLMRequest) (model.LiveConnection, error)
}

func (*customLiveConnectorModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *customLiveConnectorModel) Name() string { return m.name }

func (m *customLiveConnectorModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(nil, errors.New("unused"))
	}
}

func (m *customLiveConnectorModel) Client() *genai.Client {
	m.clientCalls.Add(1)
	return nil
}

func (m *customLiveConnectorModel) Connect(ctx context.Context, req *model.LLMRequest) (model.LiveConnection, error) {
	return m.connectFn(ctx, req)
}

type nonLiveModel struct{}

func (*nonLiveModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (*nonLiveModel) Name() string { return "plain-llm" }

func (*nonLiveModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(nil, errors.New("unused"))
	}
}

func TestRunLive_CustomLiveConnectorLifecycleAndResumption(t *testing.T) {
	t.Run("prefers_live_connector_over_client_sends_history_and_resumes_on_clean_close", func(t *testing.T) {
		var (
			mu          sync.Mutex
			connectReqs []*model.LLMRequest
			conns       []*customLiveConn
		)
		activitySeen := make(chan struct{})
		var activityOnce sync.Once

		m := &customLiveConnectorModel{
			name: "custom-live",
			connectFn: func(_ context.Context, req *model.LLMRequest) (model.LiveConnection, error) {
				mu.Lock()
				callNum := len(connectReqs) + 1
				connectReqs = append(connectReqs, req)
				mu.Unlock()

				var step atomic.Int32
				var conn *customLiveConn
				conn = newCustomLiveConn(func(ctx context.Context) (*model.LLMResponse, error) {
					n := step.Add(1)
					if callNum == 1 {
						switch n {
						case 1:
							return &model.LLMResponse{SessionResumptionHandle: "h-1"}, nil
						default:
							select {
							case <-activitySeen:
							case <-ctx.Done():
								return nil, ctx.Err()
							}
							return nil, model.ErrLiveConnectionClosed
						}
					}
					switch n {
					case 1:
						return &model.LLMResponse{Content: genai.NewContentFromText("resumed-ok", genai.RoleModel)}, nil
					case 2:
						return &model.LLMResponse{TurnComplete: true}, nil
					default:
						select {
						case <-conn.closedCh:
							return nil, model.ErrLiveConnectionClosed
						case <-ctx.Done():
							return nil, ctx.Err()
						}
					}
				})

				origSendRealtime := conn.SendRealtime
				_ = origSendRealtime
				wrapped := &activityNotifyingConn{
					customLiveConn: conn,
					onRealtime: func(any) {
						activityOnce.Do(func() { close(activitySeen) })
					},
				}

				mu.Lock()
				conns = append(conns, conn)
				mu.Unlock()
				return wrapped, nil
			},
		}

		seedProc := func(_ agent.InvocationContext, req *model.LLMRequest, _ *Flow) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {
				req.Contents = []*genai.Content{genai.NewContentFromText("seed", genai.RoleUser)}
			}
		}

		q := agent.NewLiveRequestQueue()
		q.Send(agent.LiveRequest{RealtimeInput: &genai.ActivityStart{}})

		testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
		if err != nil {
			t.Fatalf("agent.New failed: %v", err)
		}
		baseCtx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()
		ctx := icontext.NewInvocationContext(
			runconfig.ToContext(baseCtx, &runconfig.RunConfig{
				StreamingMode:    runconfig.StreamingModeBidi,
				Live:             &agent.LiveRunConfig{},
				LiveRequestQueue: q,
			}),
			icontext.InvocationContextParams{Agent: testAgent, InvocationID: "inv-live-connector"},
		)

		f := &Flow{
			Model:             m,
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor, seedProc},
			reconnect:         testLiveReconnectPolicy(3, 10),
		}

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive() error = %v", err)
		}
		defer func() { _ = sess.Close() }()

		var gotTexts []string
		for ev, err := range seq {
			if err != nil {
				t.Fatalf("stream error = %v, want nil", err)
			}
			if ev == nil {
				continue
			}
			if ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p != nil && p.Text != "" {
						gotTexts = append(gotTexts, p.Text)
					}
				}
			}
			if ev.TurnComplete {
				q.Close()
			}
		}

		if got := m.clientCalls.Load(); got != 0 {
			t.Errorf("Client() called %d times, want 0 when LiveConnector is implemented", got)
		}
		if diff := cmp.Diff([]string{"resumed-ok"}, gotTexts); diff != "" {
			t.Errorf("texts mismatch (-want +got):\n%s", diff)
		}

		mu.Lock()
		defer mu.Unlock()
		if len(connectReqs) != 2 {
			t.Fatalf("connect calls = %d, want 2", len(connectReqs))
		}
		if got := connectReqs[1].LiveConnectConfig.SessionResumption; got == nil || got.Handle != "h-1" {
			t.Errorf("connection 2 SessionResumption = %+v, want Handle \"h-1\"", got)
		}

		conns[0].mu.Lock()
		conn1History := conns[0].historyCalls
		conn1Realtime := conns[0].realtimeCalls
		conns[0].mu.Unlock()
		if len(conn1History) != 1 || len(conn1History[0]) != 1 || conn1History[0][0].Parts[0].Text != "seed" {
			t.Errorf("connection 1 SendHistory = %+v, want single seeded user turn \"seed\"", conn1History)
		}
		if len(conn1Realtime) != 1 {
			t.Errorf("connection 1 SendRealtime count = %d, want 1", len(conn1Realtime))
		} else if _, ok := conn1Realtime[0].(*genai.ActivityStart); !ok {
			t.Errorf("connection 1 SendRealtime[0] = %T, want *genai.ActivityStart", conn1Realtime[0])
		}

		conns[1].mu.Lock()
		conn2HistoryLen := len(conns[1].historyCalls)
		conns[1].mu.Unlock()
		if conn2HistoryLen != 0 {
			t.Errorf("connection 2 SendHistory calls = %d, want 0 on resumed connection", conn2HistoryLen)
		}
	})

	t.Run("slow_connect_canceled_by_close_closes_late_connection", func(t *testing.T) {
		dialEntered := make(chan struct{})
		releaseDial := make(chan struct{})
		lateConn := newCustomLiveConn(nil)

		m := &customLiveConnectorModel{
			name: "slow-live",
			connectFn: func(context.Context, *model.LLMRequest) (model.LiveConnection, error) {
				close(dialEntered)
				<-releaseDial
				return lateConn, nil
			},
		}

		testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
		if err != nil {
			t.Fatalf("agent.New failed: %v", err)
		}
		ctx := icontext.NewInvocationContext(
			runconfig.ToContext(t.Context(), &runconfig.RunConfig{
				StreamingMode: runconfig.StreamingModeBidi,
				Live:          &agent.LiveRunConfig{},
			}),
			icontext.InvocationContextParams{Agent: testAgent, InvocationID: "inv-slow-dial"},
		)
		f := &Flow{
			Model:             m,
			RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		}

		sess, seq, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive() error = %v", err)
		}
		<-dialEntered
		if err := sess.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
		for _, err := range seq {
			if err != nil {
				t.Fatalf("stream error = %v, want nil", err)
			}
		}
		close(releaseDial)

		select {
		case <-lateConn.closedCh:
		case <-time.After(2 * time.Second):
			t.Fatal("late-returned LiveConnection was not closed after dialLive returned early")
		}
	})

	t.Run("model_without_live_connector_or_client_returns_unsupported_error", func(t *testing.T) {
		testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
		if err != nil {
			t.Fatalf("agent.New failed: %v", err)
		}
		ctx := icontext.NewInvocationContext(
			runconfig.ToContext(t.Context(), &runconfig.RunConfig{
				StreamingMode: runconfig.StreamingModeBidi,
				Live:          &agent.LiveRunConfig{},
			}),
			icontext.InvocationContextParams{Agent: testAgent, InvocationID: "inv-no-live"},
		)
		f := &Flow{Model: &nonLiveModel{}}
		_, _, err = f.RunLive(ctx)
		if err == nil || err.Error() != "model does not support live connection" {
			t.Fatalf("RunLive() error = %v, want %q", err, "model does not support live connection")
		}
	})
}

type activityNotifyingConn struct {
	*customLiveConn
	onRealtime func(any)
}

func (c *activityNotifyingConn) SendRealtime(ctx context.Context, input any) error {
	err := c.customLiveConn.SendRealtime(ctx, input)
	if c.onRealtime != nil {
		c.onRealtime(input)
	}
	return err
}
