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

package sequentialagent_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/agent/parentmap"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/session"
)

type callerInvocationContext struct {
	context.Context
	ag          agent.Agent
	sess        session.Session
	invID       string
	branch      string
	scope       string
	userContent *genai.Content
	runCfg      *agent.RunConfig
	ended       *atomic.Bool
}

func newCallerInvocationContext(t *testing.T, ctx context.Context, rc *agent.RunConfig) *callerInvocationContext {
	t.Helper()
	svc := session.InMemoryService()
	created, err := svc.Create(t.Context(), &session.CreateRequest{
		AppName:   "app",
		UserID:    "user-1",
		SessionID: "sess-1",
	})
	if err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	return &callerInvocationContext{
		Context: ctx,
		sess:    created.Session,
		invID:   "inv-seq-direct-1",
		branch:  "main.seq",
		runCfg:  rc,
		ended:   &atomic.Bool{},
	}
}

func (c *callerInvocationContext) Agent() agent.Agent              { return c.ag }
func (c *callerInvocationContext) Artifacts() agent.Artifacts      { return nil }
func (c *callerInvocationContext) Memory() agent.Memory            { return nil }
func (c *callerInvocationContext) Session() session.Session        { return c.sess }
func (c *callerInvocationContext) InvocationID() string            { return c.invID }
func (c *callerInvocationContext) Branch() string                  { return c.branch }
func (c *callerInvocationContext) IsolationScope() string          { return c.scope }
func (c *callerInvocationContext) UserContent() *genai.Content     { return c.userContent }
func (c *callerInvocationContext) RunConfig() *agent.RunConfig     { return c.runCfg }
func (c *callerInvocationContext) EndInvocation()                  { c.ended.Store(true) }
func (c *callerInvocationContext) Ended() bool                     { return c.ended.Load() }
func (c *callerInvocationContext) ResumedInput(string) (any, bool) { return nil, false }

func (c *callerInvocationContext) WithContext(ctx context.Context) agent.InvocationContext {
	cp := *c
	cp.Context = ctx
	return &cp
}

func (c *callerInvocationContext) WithICDelta(d *agent.InvocationContextDelta) agent.InvocationContext {
	if d == nil {
		return c
	}
	cp := *c
	if d.Context != nil {
		cp.Context = *d.Context
	}
	if d.UserContent != nil {
		cp.userContent = *d.UserContent
	}
	if d.Agent != nil {
		cp.ag = *d.Agent
	}
	if d.Branch != nil {
		cp.branch = *d.Branch
	}
	if d.IsolationScope != nil {
		cp.scope = *d.IsolationScope
	}
	return &cp
}

type fakeStageSession struct {
	inputCh       chan agent.LiveRequest
	done          chan struct{}
	closeOnce     sync.Once
	consumedClose atomic.Bool
}

func newFakeStageSession() *fakeStageSession {
	return &fakeStageSession{
		inputCh: make(chan agent.LiveRequest, 8),
		done:    make(chan struct{}),
	}
}

func (s *fakeStageSession) Send(req agent.LiveRequest) error {
	select {
	case <-s.done:
		return io.EOF
	default:
	}
	select {
	case s.inputCh <- req:
		return nil
	case <-s.done:
		return io.EOF
	}
}

func (s *fakeStageSession) Close() error {
	s.closeOnce.Do(func() { close(s.done) })
	return nil
}

func (s *fakeStageSession) ConsumedQueueClose() bool {
	return s.consumedClose.Load()
}

// newFakeStageLiveAgent builds a LiveAgent that reads user turns from the
// active LiveRequestQueue (resolved from runconfig or context) or from direct
// LiveSession.Send calls when no queue is attached. When stopAfterTurn is true,
// the stage exits after responding to its first user turn; otherwise it reads
// until a Close request arrives.
func newFakeStageLiveAgent(
	t *testing.T,
	name string,
	replyText string,
	stopAfterTurn bool,
	onInspect func(agent.InvocationContext),
) (agent.Agent, func() []string, <-chan struct{}) {
	t.Helper()
	var (
		mu        sync.Mutex
		turns     []string
		stageDone = make(chan struct{})
		doneOnce  sync.Once
	)
	ag, err := agent.New(agent.Config{
		Name: name,
		RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			if onInspect != nil {
				onInspect(ic)
			}
			var q *agent.LiveRequestQueue
			if rc := runconfig.FromContext(ic); rc != nil && rc.LiveRequestQueue != nil {
				q = rc.LiveRequestQueue
			} else {
				q = agent.LiveRequestQueueFromContext(ic)
			}
			sess := newFakeStageSession()
			readNext := func() (agent.LiveRequest, error) {
				if q != nil {
					return q.Get(ic)
				}
				select {
				case req := <-sess.inputCh:
					return req, nil
				case <-sess.done:
					return agent.LiveRequest{}, io.EOF
				case <-ic.Done():
					return agent.LiveRequest{}, ic.Err()
				}
			}
			seq := func(yield func(*session.Event, error) bool) {
				defer func() {
					_ = sess.Close()
					doneOnce.Do(func() { close(stageDone) })
				}()
				for {
					req, err := readNext()
					if err != nil {
						if !errors.Is(err, io.EOF) {
							yield(nil, err)
						}
						return
					}
					if req.Close {
						sess.consumedClose.Store(true)
						return
					}
					if req.Content == nil {
						continue
					}
					mu.Lock()
					for _, p := range req.Content.Parts {
						if p != nil && p.Text != "" {
							turns = append(turns, fmt.Sprintf("%s:%s", req.Content.Role, p.Text))
						}
					}
					mu.Unlock()

					ev := session.NewEvent(ic, ic.InvocationID())
					ev.Author = ic.Agent().Name()
					ev.Branch = ic.Branch()
					ev.Content = genai.NewContentFromText(replyText, genai.RoleModel)
					ev.TurnComplete = true
					if !yield(ev, nil) || stopAfterTurn {
						return
					}
				}
			}
			return sess, seq, nil
		},
	})
	if err != nil {
		t.Fatalf("agent.New(%s): %v", name, err)
	}
	getTurns := func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), turns...)
	}
	return ag, getTurns, stageDone
}

func TestSequentialAgent_RunLive_DirectInvocationWithLiveRequestQueue(t *testing.T) {
	t.Run("pre-iteration Send and shared LiveRequestQueue handoff across sub-agents", func(t *testing.T) {
		sub1, sub1Turns, sub1Closed := newFakeStageLiveAgent(t, "sub1", "done-sub1", true, nil)
		sub2, sub2Turns, _ := newFakeStageLiveAgent(t, "sub2", "done-sub2", false, nil)
		var sub3Started atomic.Bool
		sub3, _, _ := newFakeStageLiveAgent(t, "sub3", "done-sub3", false, func(agent.InvocationContext) {
			sub3Started.Store(true)
		})

		seq, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{
				Name:      "direct_seq",
				SubAgents: []agent.Agent{sub1, sub2, sub3},
			},
		})
		if err != nil {
			t.Fatalf("sequentialagent.New: %v", err)
		}

		q := agent.NewLiveRequestQueue()
		ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q), 5*time.Second)
		defer cancel()
		ic := newCallerInvocationContext(t, ctx, &agent.RunConfig{})

		sess, events, err := agent.RunLive(ic, seq)
		if err != nil {
			t.Fatalf("agent.RunLive(ic, seq) error = %v", err)
		}
		defer func() { _ = sess.Close() }()

		// Pre-iteration Send before ranging events must enqueue onto q rather
		// than failing with "no active sub-agent live session".
		if err := sess.Send(agent.LiveRequest{
			Content: &genai.Content{Parts: []*genai.Part{genai.NewPartFromText("for-sub1")}},
		}); err != nil {
			t.Fatalf("pre-iteration sess.Send error = %v", err)
		}
		go func() {
			select {
			case <-sub1Closed:
				q.SendContent(genai.NewContentFromText("for-sub2", genai.RoleUser))
			case <-ctx.Done():
			}
		}()

		var (
			finalAuthor string
			finalText   string
			streamErr   error
		)
		for ev, evErr := range events {
			if evErr != nil {
				streamErr = evErr
				break
			}
			if ev != nil && ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p != nil && p.Text == "done-sub2" {
						finalAuthor = ev.Author
						finalText = p.Text
						q.Close()
					}
				}
			}
		}
		if streamErr != nil {
			t.Fatalf("streamErr = %v, want nil", streamErr)
		}
		if diff := cmp.Diff([]string{"user:for-sub1"}, sub1Turns()); diff != "" {
			t.Errorf("sub1Turns mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"user:for-sub2"}, sub2Turns()); diff != "" {
			t.Errorf("sub2Turns mismatch (-want +got):\n%s", diff)
		}
		if finalAuthor != "sub2" || finalText != "done-sub2" {
			t.Errorf("final model event = {Author: %q, Text: %q}, want {Author: %q, Text: %q}",
				finalAuthor, finalText, "sub2", "done-sub2")
		}
		if sub3Started.Load() {
			t.Errorf("sub3 started after sub2 consumed the queue close sentinel")
		}
		if sendAfter := sess.Send(agent.LiveRequest{AudioStreamEnd: true}); !errors.Is(sendAfter, io.EOF) {
			t.Errorf("sess.Send after sequence ended = %v, want io.EOF", sendAfter)
		}
	})

	t.Run("direct LiveAgent.RunLive with nil or enclosing parent Agent on InvocationContext", func(t *testing.T) {
		parentWithoutSubs, err := agent.New(agent.Config{Name: "enclosing_parent"})
		if err != nil {
			t.Fatalf("agent.New(enclosing_parent): %v", err)
		}
		for _, tc := range []struct {
			name       string
			initialAg  agent.Agent
			wantBranch string
		}{
			{name: "nil Agent on InvocationContext", initialAg: nil, wantBranch: "main.seq"},
			{name: "enclosing parent Agent on InvocationContext", initialAg: parentWithoutSubs, wantBranch: "main.seq"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var (
					seenBranch    string
					seenAgentName string
					seenParent    agent.Agent
				)
				leaf, subTurns, _ := newFakeStageLiveAgent(t, "leaf_sub", "direct-ok", false, func(ic agent.InvocationContext) {
					seenBranch = ic.Branch()
					seenAgentName = ic.Agent().Name()
					if pm := parentmap.FromContext(ic); pm != nil {
						seenParent = pm[ic.Agent().Name()]
					}
				})
				seq, err := sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{
						Name:      "direct_method_seq",
						SubAgents: []agent.Agent{leaf},
					},
				})
				if err != nil {
					t.Fatalf("sequentialagent.New: %v", err)
				}
				la, ok := seq.(agent.LiveAgent)
				if !ok {
					t.Fatalf("seq.(agent.LiveAgent) = false, want true")
				}

				q := agent.NewLiveRequestQueue()
				q.SendContent(genai.NewContentFromText("ping", genai.RoleUser))
				ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q), 5*time.Second)
				defer cancel()
				ic := newCallerInvocationContext(t, ctx, &agent.RunConfig{})
				ic.ag = tc.initialAg

				sess, events, err := la.RunLive(ic)
				if err != nil {
					t.Fatalf("la.RunLive(ic) error = %v", err)
				}
				defer func() { _ = sess.Close() }()

				var gotTexts []string
				for ev, evErr := range events {
					if evErr != nil {
						t.Fatalf("events error = %v", evErr)
					}
					if ev != nil && ev.Content != nil {
						for _, p := range ev.Content.Parts {
							if p != nil && p.Text != "" {
								gotTexts = append(gotTexts, fmt.Sprintf("%s:%s", ev.Author, p.Text))
								q.Close()
							}
						}
					}
				}
				if seenAgentName != "leaf_sub" || seenBranch != tc.wantBranch {
					t.Errorf("leaf_sub context = {AgentName: %q, Branch: %q}, want {AgentName: %q, Branch: %q}",
						seenAgentName, seenBranch, "leaf_sub", tc.wantBranch)
				}
				if seenParent != seq {
					t.Errorf("parentmap[leaf_sub] = %v, want %v (seq)", seenParent, seq)
				}
				if diff := cmp.Diff([]string{"user:ping"}, subTurns()); diff != "" {
					t.Errorf("subTurns mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff([]string{"leaf_sub:direct-ok"}, gotTexts); diff != "" {
					t.Errorf("gotTexts mismatch (-want +got):\n%s", diff)
				}
			})
		}
	})

	t.Run("custom sub-agent overriding or clearing WithLiveRequestQueue reaches leaf", func(t *testing.T) {
		leafOverride, overrideTurns, _ := newFakeStageLiveAgent(t, "leaf_override", "override-ok", true, nil)
		leafCleared, clearedTurns, _ := newFakeStageLiveAgent(t, "leaf_cleared", "cleared-ok", false, nil)

		innerOverrideSeq, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{Name: "inner_override_seq", SubAgents: []agent.Agent{leafOverride}},
		})
		if err != nil {
			t.Fatalf("sequentialagent.New(inner_override_seq): %v", err)
		}
		innerClearedSeq, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{Name: "inner_cleared_seq", SubAgents: []agent.Agent{leafCleared}},
		})
		if err != nil {
			t.Fatalf("sequentialagent.New(inner_cleared_seq): %v", err)
		}

		qOuter := agent.NewLiveRequestQueue()
		qOuter.SendContent(genai.NewContentFromText("wrong-outer", genai.RoleUser))

		qInner := agent.NewLiveRequestQueue()
		qInner.SendContent(genai.NewContentFromText("from-q-inner", genai.RoleUser))

		overrideSub, err := agent.New(agent.Config{
			Name:      "override_sub",
			SubAgents: []agent.Agent{innerOverrideSeq},
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				c2 := agent.WithLiveRequestQueue(ic, qInner)
				return agent.RunLive(ic.WithICDelta(&agent.InvocationContextDelta{Context: &c2}), innerOverrideSeq)
			},
		})
		if err != nil {
			t.Fatalf("agent.New(override_sub): %v", err)
		}
		clearSub, err := agent.New(agent.Config{
			Name:      "clear_sub",
			SubAgents: []agent.Agent{innerClearedSeq},
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				cNil := agent.WithLiveRequestQueue(ic, nil)
				sess, events, err := agent.RunLive(ic.WithICDelta(&agent.InvocationContextDelta{Context: &cNil}), innerClearedSeq)
				if err != nil {
					return nil, nil, err
				}
				wrapped := func(yield func(*session.Event, error) bool) {
					next, stop := iter.Pull2(events)
					defer stop()
					type pullRes struct {
						ev  *session.Event
						err error
						ok  bool
					}
					firstCh := make(chan pullRes, 1)
					go func() {
						ev, pullErr, ok := next()
						firstCh <- pullRes{ev: ev, err: pullErr, ok: ok}
					}()
					// Wait until leafCleared is active inside innerClearedSeq.
					deadline := time.Now().Add(2 * time.Second)
					for {
						sendErr := sess.Send(agent.LiveRequest{
							Content: genai.NewContentFromText("from-direct-send", genai.RoleUser),
						})
						if sendErr == nil {
							break
						}
						if time.Now().After(deadline) {
							yield(nil, sendErr)
							return
						}
						time.Sleep(time.Millisecond)
					}
					first := <-firstCh
					if !first.ok {
						return
					}
					if !yield(first.ev, first.err) || first.err != nil {
						return
					}
					if first.ev != nil && first.ev.TurnComplete {
						_ = sess.Send(agent.LiveRequest{Close: true})
					}
					for {
						ev, pullErr, ok := next()
						if !ok {
							return
						}
						if !yield(ev, pullErr) || pullErr != nil {
							return
						}
					}
				}
				return sess, wrapped, nil
			},
		})
		if err != nil {
			t.Fatalf("agent.New(clear_sub): %v", err)
		}

		seq, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{
				Name:      "seq_queue_precedence",
				SubAgents: []agent.Agent{overrideSub, clearSub},
			},
		})
		if err != nil {
			t.Fatalf("sequentialagent.New: %v", err)
		}

		ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), qOuter), 5*time.Second)
		defer cancel()
		ic := newCallerInvocationContext(t, ctx, &agent.RunConfig{})

		sess, events, err := agent.RunLive(ic, seq)
		if err != nil {
			t.Fatalf("agent.RunLive(ic, seq): %v", err)
		}
		defer func() { _ = sess.Close() }()

		for _, evErr := range events {
			if evErr != nil {
				t.Fatalf("events error = %v", evErr)
			}
		}
		if diff := cmp.Diff([]string{"user:from-q-inner"}, overrideTurns()); diff != "" {
			t.Errorf("overrideTurns mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"user:from-direct-send"}, clearedTurns()); diff != "" {
			t.Errorf("clearedTurns mismatch (-want +got):\n%s", diff)
		}
		// Neither sub-agent reads from qOuter: override_sub binds qInner and
		// clear_sub binds a nil queue.
		getCtx, cancelGet := context.WithTimeout(t.Context(), 500*time.Millisecond)
		defer cancelGet()
		rem, err := qOuter.Get(getCtx)
		if err != nil || rem.Content == nil || len(rem.Content.Parts) != 1 || rem.Content.Parts[0].Text != "wrong-outer" {
			t.Errorf("qOuter remaining item = (%+v, %v), want untouched \"wrong-outer\"", rem, err)
		}
	})
}

type clientTurnWire struct {
	ClientContent *struct {
		Turns []*genai.Content `json:"turns"`
	} `json:"clientContent"`
}

// startSubAgentLiveServer runs a fake WebSocket Live server for one LLM
// sub-agent: it records "<role>:<text>" for every clientContent turn received,
// sends serverFrames once the first clientContent arrives, and closes connDone
// when the first connection closes.
func startSubAgentLiveServer(t *testing.T, serverFrames ...string) (model.LLM, func() []string, <-chan struct{}) {
	t.Helper()
	var (
		mu        sync.Mutex
		turns     []string
		upgrader  websocket.Upgrader
		connDone  = make(chan struct{})
		closeOnce sync.Once
	)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() {
			_ = conn.Close()
			closeOnce.Do(func() { close(connDone) })
		}()
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		responded := false
		for {
			_, raw, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var msg clientTurnWire
			if err := json.Unmarshal(raw, &msg); err != nil || msg.ClientContent == nil {
				continue
			}
			mu.Lock()
			for _, turn := range msg.ClientContent.Turns {
				if turn == nil {
					continue
				}
				for _, p := range turn.Parts {
					if p != nil && p.Text != "" {
						turns = append(turns, fmt.Sprintf("%s:%s", turn.Role, p.Text))
					}
				}
			}
			mu.Unlock()
			if !responded {
				responded = true
				for _, frame := range serverFrames {
					if err := conn.WriteMessage(websocket.TextMessage, []byte(frame)); err != nil {
						return
					}
				}
			}
		}
	}))
	t.Cleanup(ts.Close)
	wsURL := "ws" + strings.TrimPrefix(ts.URL, "http")
	m, err := gemini.NewModel(t.Context(), "gemini-live-2.5-flash-preview", &genai.ClientConfig{
		Backend: genai.BackendGeminiAPI,
		APIKey:  "test-api-key",
		HTTPOptions: genai.HTTPOptions{
			BaseURL:    wsURL,
			APIVersion: "v1beta",
		},
	})
	if err != nil {
		t.Fatalf("gemini.NewModel: %v", err)
	}
	getTurns := func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), turns...)
	}
	return m, getTurns, connDone
}

func TestSequentialAgent_RunLive_DirectInvocationWithLLMAgents(t *testing.T) {
	t.Run("pre-iteration Send and shared LiveRequestQueue handoff across LLM sub-agents", func(t *testing.T) {
		m1, sub1Turns, sub1Closed := startSubAgentLiveServer(t,
			`{"toolCall":{"functionCalls":[{"id":"tc-sub1","name":"task_completed","args":{}}]}}`,
		)
		m2, sub2Turns, _ := startSubAgentLiveServer(t,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"done-sub2"}]},"turnComplete":true}}`,
		)

		sub1, err := llmagent.New(llmagent.Config{
			Name:        "sub1",
			Description: "first stage",
			Model:       m1,
		})
		if err != nil {
			t.Fatalf("llmagent.New(sub1): %v", err)
		}
		sub2, err := llmagent.New(llmagent.Config{
			Name:        "sub2",
			Description: "second stage",
			Model:       m2,
		})
		if err != nil {
			t.Fatalf("llmagent.New(sub2): %v", err)
		}
		seq, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{
				Name:      "direct_seq",
				SubAgents: []agent.Agent{sub1, sub2},
			},
		})
		if err != nil {
			t.Fatalf("sequentialagent.New: %v", err)
		}

		q := agent.NewLiveRequestQueue()
		ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q), 15*time.Second)
		defer cancel()
		ic := newCallerInvocationContext(t, ctx, &agent.RunConfig{})

		sess, events, err := agent.RunLive(ic, seq)
		if err != nil {
			t.Fatalf("agent.RunLive(ic, seq): %v", err)
		}
		defer func() { _ = sess.Close() }()

		if err := sess.Send(agent.LiveRequest{
			Content: &genai.Content{Parts: []*genai.Part{genai.NewPartFromText("for-sub1")}},
		}); err != nil {
			t.Fatalf("pre-iteration sess.Send error = %v", err)
		}
		go func() {
			select {
			case <-sub1Closed:
				q.SendContent(genai.NewContentFromText("for-sub2", genai.RoleUser))
			case <-ctx.Done():
			}
		}()

		var (
			finalAuthor string
			finalText   string
			streamErr   error
		)
		for ev, evErr := range events {
			if evErr != nil {
				streamErr = evErr
				break
			}
			if ev != nil && ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p != nil && p.Text == "done-sub2" {
						finalAuthor = ev.Author
						finalText = p.Text
						q.Close()
					}
				}
			}
		}
		if streamErr != nil {
			t.Fatalf("streamErr = %v, want nil", streamErr)
		}
		if diff := cmp.Diff([]string{"user:for-sub1"}, sub1Turns()); diff != "" {
			t.Errorf("sub1Turns mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"user:for-sub2"}, sub2Turns()); diff != "" {
			t.Errorf("sub2Turns mismatch (-want +got):\n%s", diff)
		}
		if finalAuthor != "sub2" || finalText != "done-sub2" {
			t.Errorf("final model event = {Author: %q, Text: %q}, want {Author: %q, Text: %q}",
				finalAuthor, finalText, "sub2", "done-sub2")
		}
	})

	t.Run("direct LiveAgent.RunLive with nil or enclosing parent Agent on InvocationContext", func(t *testing.T) {
		parentWithoutSubs, err := agent.New(agent.Config{Name: "enclosing_parent"})
		if err != nil {
			t.Fatalf("agent.New(enclosing_parent): %v", err)
		}
		for _, tc := range []struct {
			name       string
			initialAg  agent.Agent
			wantBranch string
		}{
			{name: "nil Agent on InvocationContext", initialAg: nil, wantBranch: "main.seq"},
			{name: "enclosing parent Agent on InvocationContext", initialAg: parentWithoutSubs, wantBranch: "main.seq"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				m, subTurns, _ := startSubAgentLiveServer(t,
					`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"direct-ok"}]},"turnComplete":true}}`,
				)
				var seenBranch, seenAgentName string
				leaf, err := llmagent.New(llmagent.Config{
					Name:  "leaf_sub",
					Model: m,
					InstructionProvider: func(rctx agent.ReadonlyContext) (string, error) {
						seenBranch = rctx.Branch()
						seenAgentName = rctx.AgentName()
						return "be helpful", nil
					},
				})
				if err != nil {
					t.Fatalf("llmagent.New(leaf_sub): %v", err)
				}
				seq, err := sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{
						Name:      "direct_method_seq",
						SubAgents: []agent.Agent{leaf},
					},
				})
				if err != nil {
					t.Fatalf("sequentialagent.New: %v", err)
				}
				la, ok := seq.(agent.LiveAgent)
				if !ok {
					t.Fatalf("seq.(agent.LiveAgent) = false, want true")
				}

				q := agent.NewLiveRequestQueue()
				q.SendContent(genai.NewContentFromText("ping", genai.RoleUser))
				ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q), 10*time.Second)
				defer cancel()
				ic := newCallerInvocationContext(t, ctx, &agent.RunConfig{})
				ic.ag = tc.initialAg

				sess, events, err := la.RunLive(ic)
				if err != nil {
					t.Fatalf("la.RunLive(ic) error = %v", err)
				}
				defer func() { _ = sess.Close() }()

				var gotTexts []string
				for ev, evErr := range events {
					if evErr != nil {
						t.Fatalf("events error = %v", evErr)
					}
					if ev != nil && ev.Content != nil {
						for _, p := range ev.Content.Parts {
							if p != nil && p.Text != "" {
								gotTexts = append(gotTexts, fmt.Sprintf("%s:%s", ev.Author, p.Text))
								q.Close()
							}
						}
					}
				}
				if seenAgentName != "leaf_sub" || seenBranch != tc.wantBranch {
					t.Errorf("leaf_sub context = {AgentName: %q, Branch: %q}, want {AgentName: %q, Branch: %q}",
						seenAgentName, seenBranch, "leaf_sub", tc.wantBranch)
				}
				if diff := cmp.Diff([]string{"user:ping"}, subTurns()); diff != "" {
					t.Errorf("subTurns mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff([]string{"leaf_sub:direct-ok"}, gotTexts); diff != "" {
					t.Errorf("gotTexts mismatch (-want +got):\n%s", diff)
				}
			})
		}
	})

	t.Run("custom sub-agent overriding or clearing WithLiveRequestQueue reaches LLM leaf", func(t *testing.T) {
		mOverride, overrideTurns, _ := startSubAgentLiveServer(t,
			`{"toolCall":{"functionCalls":[{"id":"tc-ov","name":"task_completed","args":{}}]}}`,
		)
		mCleared, clearedTurns, _ := startSubAgentLiveServer(t,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"cleared-ok"}]},"turnComplete":true}}`,
		)

		leafOverride, err := llmagent.New(llmagent.Config{Name: "leaf_override", Model: mOverride})
		if err != nil {
			t.Fatalf("llmagent.New(leaf_override): %v", err)
		}
		leafCleared, err := llmagent.New(llmagent.Config{Name: "leaf_cleared", Model: mCleared})
		if err != nil {
			t.Fatalf("llmagent.New(leaf_cleared): %v", err)
		}

		qOuter := agent.NewLiveRequestQueue()
		qOuter.SendContent(genai.NewContentFromText("wrong-outer", genai.RoleUser))
		qInner := agent.NewLiveRequestQueue()
		qInner.SendContent(genai.NewContentFromText("from-q-inner", genai.RoleUser))

		overrideSub, err := agent.New(agent.Config{
			Name:      "override_sub",
			SubAgents: []agent.Agent{leafOverride},
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				c2 := agent.WithLiveRequestQueue(ic, qInner)
				return agent.RunLive(ic.WithICDelta(&agent.InvocationContextDelta{Context: &c2}), leafOverride)
			},
		})
		if err != nil {
			t.Fatalf("agent.New(override_sub): %v", err)
		}
		clearSub, err := agent.New(agent.Config{
			Name:      "clear_sub",
			SubAgents: []agent.Agent{leafCleared},
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				cNil := agent.WithLiveRequestQueue(ic, nil)
				sess, events, err := agent.RunLive(ic.WithICDelta(&agent.InvocationContextDelta{Context: &cNil}), leafCleared)
				if err != nil {
					return nil, nil, err
				}
				wrapped := func(yield func(*session.Event, error) bool) {
					if sendErr := sess.Send(agent.LiveRequest{
						Content: genai.NewContentFromText("from-direct-send", genai.RoleUser),
					}); sendErr != nil {
						yield(nil, sendErr)
						return
					}
					for ev, evErr := range events {
						if !yield(ev, evErr) || evErr != nil {
							return
						}
						if ev != nil && ev.TurnComplete {
							_ = sess.Send(agent.LiveRequest{Close: true})
						}
					}
				}
				return sess, wrapped, nil
			},
		})
		if err != nil {
			t.Fatalf("agent.New(clear_sub): %v", err)
		}

		seq, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{
				Name:      "seq_queue_precedence_llm",
				SubAgents: []agent.Agent{overrideSub, clearSub},
			},
		})
		if err != nil {
			t.Fatalf("sequentialagent.New: %v", err)
		}

		ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), qOuter), 15*time.Second)
		defer cancel()
		ic := newCallerInvocationContext(t, ctx, &agent.RunConfig{})

		sess, events, err := agent.RunLive(ic, seq)
		if err != nil {
			t.Fatalf("agent.RunLive(ic, seq): %v", err)
		}
		defer func() { _ = sess.Close() }()

		for _, evErr := range events {
			if evErr != nil {
				t.Fatalf("events error = %v", evErr)
			}
		}
		if diff := cmp.Diff([]string{"user:from-q-inner"}, overrideTurns()); diff != "" {
			t.Errorf("overrideTurns mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"user:from-direct-send"}, clearedTurns()); diff != "" {
			t.Errorf("clearedTurns mismatch (-want +got):\n%s", diff)
		}
	})
}
