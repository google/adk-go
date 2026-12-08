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

package llmagent_test

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/artifact"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

// xferEnd says what a fake Live server does after a step's messages.

type xferEnd int

const (
	xferKeepReading xferEnd = iota // keep reading until the client closes
	xferDrop                       // close the socket without a close frame
	xferNormalClose                // send a normal close frame, then read until the client closes
)

// xferStep is one step of an xferServer script: once ready holds for the
// messages the connection has received, the server sends send and then does
// what end says.
type xferStep struct {
	ready func(received []wireMessage) bool
	send  []string
	end   xferEnd
}

// xferServer is a fake Gemini Live API server for transfer tests. Connection
// i runs scripts[i] (no script past the last one) and the server records each
// connection's setup message, the messages after it, and when it was dialed.
type xferServer struct {
	client  *genai.Client
	scripts [][]xferStep

	mu         sync.Mutex
	setups     []map[string]any
	received   [][]wireMessage
	dialedAt   []time.Time
	lastRecvAt []time.Time // per connection, when the last message after the setup arrived
	endedAt    []time.Time // per connection, when the server stopped reading it
}

func startXferServer(t *testing.T, backend genai.Backend, scripts ...[]xferStep) *xferServer {
	t.Helper()
	s := &xferServer{scripts: scripts}
	var upgrader websocket.Upgrader
	// httptest.Server.Close does not wait for a handler whose connection was
	// hijacked, so the server tracks its handlers itself: cleanup closes
	// their connections and waits for them, and no handler outlives the
	// test to race with a later one (for example on time.Local). connsMu
	// guards closing and conns, and orders every handlers.Add before the
	// cleanup's handlers.Wait.
	var (
		handlers sync.WaitGroup
		connsMu  sync.Mutex
		closing  bool
		conns    = make(map[*websocket.Conn]struct{})
	)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		connsMu.Lock()
		if closing {
			connsMu.Unlock()
			http.Error(w, "server closed", http.StatusServiceUnavailable)
			return
		}
		handlers.Add(1)
		connsMu.Unlock()
		defer handlers.Done()
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		connsMu.Lock()
		if closing {
			connsMu.Unlock()
			_ = conn.Close()
			return
		}
		conns[conn] = struct{}{}
		connsMu.Unlock()
		defer func() {
			connsMu.Lock()
			delete(conns, conn)
			connsMu.Unlock()
			_ = conn.Close()
		}()
		_, frame, err := conn.ReadMessage()
		if err != nil {
			return
		}
		var raw map[string]any
		_ = json.Unmarshal(frame, &raw) // A frame that does not parse leaves no setup to check.
		setup, _ := raw["setup"].(map[string]any)
		s.mu.Lock()
		idx := len(s.setups)
		s.setups = append(s.setups, setup)
		s.received = append(s.received, nil)
		s.dialedAt = append(s.dialedAt, time.Now())
		s.lastRecvAt = append(s.lastRecvAt, time.Time{})
		s.endedAt = append(s.endedAt, time.Time{})
		s.mu.Unlock()
		defer func() {
			s.mu.Lock()
			s.endedAt[idx] = time.Now()
			s.mu.Unlock()
		}()
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		var script []xferStep
		if idx < len(s.scripts) {
			script = s.scripts[idx]
		}
		next := 0
		for {
			for next < len(script) && script[next].ready(s.recv(idx)) {
				step := script[next]
				next++
				for _, m := range step.send {
					if err := conn.WriteMessage(websocket.TextMessage, []byte(m)); err != nil {
						return
					}
				}
				switch step.end {
				case xferDrop:
					return
				case xferNormalClose:
					_ = conn.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, "done"))
					for {
						if _, _, err := conn.ReadMessage(); err != nil {
							return
						}
					}
				}
			}
			_, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var m wireMessage
			_ = json.Unmarshal(data, &m) // An unparsed message records as empty.
			s.mu.Lock()
			s.received[idx] = append(s.received[idx], m)
			s.lastRecvAt[idx] = time.Now()
			s.mu.Unlock()
		}
	}))
	t.Cleanup(func() {
		connsMu.Lock()
		closing = true
		for c := range conns {
			_ = c.Close()
		}
		connsMu.Unlock()
		ts.Close()
		handlers.Wait()
	})
	cfg := &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	}
	if backend == genai.BackendVertexAI {
		cfg = &genai.ClientConfig{
			Backend:     genai.BackendVertexAI,
			Project:     "test-project",
			Location:    "us-central1",
			HTTPClient:  &http.Client{},
			HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1), APIVersion: "v1beta1"},
		}
	}
	client, err := genai.NewClient(t.Context(), cfg)
	if err != nil {
		t.Fatalf("genai.NewClient: %v", err)
	}
	s.client = client
	return s
}

func (s *xferServer) dials() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.setups)
}

// setup returns connection idx's setup message, or nil.
func (s *xferServer) setup(idx int) map[string]any {
	s.mu.Lock()
	defer s.mu.Unlock()
	if idx >= len(s.setups) {
		return nil
	}
	return s.setups[idx]
}

// recv returns what connection idx received after its setup, or nil.
func (s *xferServer) recv(idx int) []wireMessage {
	s.mu.Lock()
	defer s.mu.Unlock()
	if idx >= len(s.received) {
		return nil
	}
	return append([]wireMessage(nil), s.received[idx]...)
}

// waitFor polls cond until it holds or d has passed, and returns its last
// result. The fake servers record frames on their own goroutines, so a test
// that reads them right after the event stream ends must wait for them.
func transferCall(id, target string) string {
	return toolCall(id, "transfer_to_agent", fmt.Sprintf(`{"agent_name":%q}`, target))
}

func resumptionUpdate(handle string) string {
	return fmt.Sprintf(`{"sessionResumptionUpdate":{"newHandle":%q,"resumable":true}}`, handle)
}

// setupInstruction returns the text of a setup message's system instruction.
func setupResumption(setup map[string]any) (handle string, transparent bool) {
	sr, _ := setup["sessionResumption"].(map[string]any)
	handle, _ = sr["handle"].(string)
	transparent, _ = sr["transparent"].(bool)
	return handle, transparent
}

// setupFunctions returns the names of the functions a setup message declares.
func summary(ev *session.Event) string {
	if ev.InputTranscription != nil && ev.InputTranscription.Text != "" {
		kind := "in"
		if ev.Partial {
			kind = "partial_in"
		}
		return fmt.Sprintf("%s:%s(%s)", ev.Author, kind, ev.InputTranscription.Text)
	}
	if ev.Content == nil {
		return ""
	}
	var calls, resps, texts []string
	for _, p := range ev.Content.Parts {
		switch {
		case p == nil:
		case p.FunctionCall != nil:
			calls = append(calls, p.FunctionCall.Name)
		case p.FunctionResponse != nil:
			resps = append(resps, p.FunctionResponse.Name)
		case p.Text != "":
			texts = append(texts, p.Text)
		}
	}
	switch {
	case len(calls) > 0:
		return fmt.Sprintf("%s:call(%s)", ev.Author, strings.Join(calls, ","))
	case len(resps) > 0:
		return fmt.Sprintf("%s:resp(%s)", ev.Author, strings.Join(resps, ","))
	case len(texts) > 0:
		return fmt.Sprintf("%s:text(%s)", ev.Author, strings.Join(texts, ""))
	}
	return ""
}

func summaries(events []*session.Event) []string {
	var out []string
	for _, ev := range events {
		if s := summary(ev); s != "" {
			out = append(out, s)
		}
	}
	return out
}

func isResponse(ev *session.Event, name string) bool {
	return len(functionResponseIDs([]*session.Event{ev}, name)) > 0
}

func isCall(ev *session.Event, name string) bool {
	if ev.Content == nil {
		return false
	}
	for _, p := range ev.Content.Parts {
		if p != nil && p.FunctionCall != nil && p.FunctionCall.Name == name {
			return true
		}
	}
	return false
}

// sameTurnTrials is how many independent runs each same-turn subcase makes.
func stopAtText(author, text string) func(*session.Event) bool {
	return func(ev *session.Event) bool {
		return ev.Author == author && hasEventWithText([]*session.Event{ev}, text)
	}
}

// streamResult is what collectStream read.
type streamResult struct {
	events   []*session.Event
	errs     []error
	timedOut bool
}

// collectStream reads events until the stream ends or onEvent returns true.
// When neither happens within limit it closes sess, so a run that hangs
// fails the test's assertions instead of stalling it.
func collectStream(t *testing.T, sess agent.LiveSession, events iter.Seq2[*session.Event, error], limit time.Duration, onEvent func(*session.Event) bool) streamResult {
	t.Helper()
	var (
		mu  sync.Mutex
		res streamResult
	)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for ev, err := range events {
			mu.Lock()
			if ev != nil {
				res.events = append(res.events, ev)
			}
			if err != nil {
				res.errs = append(res.errs, err)
			}
			mu.Unlock()
			if ev != nil && onEvent != nil && onEvent(ev) {
				return
			}
		}
	}()
	select {
	case <-done:
	case <-time.After(limit):
		mu.Lock()
		res.timedOut = true
		mu.Unlock()
		go func() { _ = sess.Close() }()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatalf("the event stream is still open 5s after LiveSession.Close")
		}
	}
	mu.Lock()
	defer mu.Unlock()
	return streamResult{events: slices.Clone(res.events), errs: slices.Clone(res.errs), timedOut: res.timedOut}
}

// closeWithin closes sess and fails the test when Close takes longer than d.
func closeWithin(t *testing.T, sess agent.LiveSession, d time.Duration) {
	t.Helper()
	done := make(chan error, 1)
	go func() { done <- sess.Close() }()
	select {
	case err := <-done:
		if err != nil {
			t.Errorf("LiveSession.Close() = %v, want nil", err)
		}
	case <-time.After(d):
		t.Errorf("LiveSession.Close() has not returned %v later", d)
	}
}

// xferRunConfig configures startXferRun.
type xferRunConfig struct {
	live      agent.LiveRunConfig
	plugins   []*plugin.Plugin
	opts      []runner.RunOption
	svc       session.Service
	artifacts artifact.Service
	seed      []*session.Event
}

// xferRun is a live run through runner.RunLive.
type xferRun struct {
	sess   agent.LiveSession
	events iter.Seq2[*session.Event, error]
	svc    session.Service
}

func startXferRun(t *testing.T, root agent.Agent, cfg xferRunConfig) xferRun {
	t.Helper()
	svc := cfg.svc
	if svc == nil {
		svc = session.InMemoryService()
	}
	created, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	for _, ev := range cfg.seed {
		if err := svc.AppendEvent(t.Context(), created.Session, ev); err != nil {
			t.Fatalf("session.AppendEvent: %v", err)
		}
	}
	r, err := runner.New(runner.Config{
		AppName:         "app",
		Agent:           root,
		SessionService:  svc,
		ArtifactService: cfg.artifacts,
		PluginConfig:    runner.PluginConfig{Plugins: cfg.plugins},
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	t.Cleanup(cancel)
	sess, events, err := r.RunLive(ctx, "u", "s", cfg.live, cfg.opts...)
	if err != nil {
		t.Fatalf("runner.RunLive: %v", err)
	}
	t.Cleanup(func() { closeWithin(t, sess, 5*time.Second) })
	return xferRun{sess: sess, events: events, svc: svc}
}

func storedState(t *testing.T, svc session.Service, key string) any {
	t.Helper()
	resp, err := svc.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("session.Get: %v", err)
	}
	v, err := resp.Session.State().Get(key)
	if err != nil {
		return nil
	}
	return v
}

// newDirectContext returns an invocation context for agent.RunLive outside a
// runner, over a new in-memory session.
func newDirectContext(t *testing.T, ctx context.Context, root agent.Agent, rc *agent.RunConfig, branch string, arts agent.Artifacts) agent.InvocationContext {
	t.Helper()
	svc := session.InMemoryService()
	created, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	return icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		Agent:        root,
		Session:      created.Session,
		RunConfig:    rc,
		Branch:       branch,
		Artifacts:    arts,
		InvocationID: "inv-xfer",
	})
}

func startDirectRun(t *testing.T, ictx agent.InvocationContext, a agent.Agent) (agent.LiveSession, iter.Seq2[*session.Event, error]) {
	t.Helper()
	sess, events, err := agent.RunLive(ictx, a)
	if err != nil {
		t.Fatalf("agent.RunLive(%q): %v", a.Name(), err)
	}
	t.Cleanup(func() { closeWithin(t, sess, 5*time.Second) })
	return sess, events
}

func TestRunLive_BranchPropagatedOnModelAndAudioCacheEvents(t *testing.T) {
	type authorBranch struct{ Author, Kind, Branch string }
	kindOf := func(ev *session.Event) string {
		if ev.Content == nil {
			return ""
		}
		for _, p := range ev.Content.Parts {
			switch {
			case p == nil:
			case p.FileData != nil && strings.Contains(p.FileData.FileURI, "input_audio"):
				return "input_audio"
			case p.FileData != nil && strings.Contains(p.FileData.FileURI, "output_audio"):
				return "output_audio"
			case p.InlineData != nil:
				return "inline_audio"
			case p.Text != "":
				return "text"
			}
		}
		return ""
	}

	t.Run("direct_run_with_saved_audio", func(t *testing.T) {
		const audio = `{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm","data":"AQI="}}],"role":"model"}}}`
		srv := startXferServer(t, genai.BackendGeminiAPI, []xferStep{{ready: afterRealtime(1), send: []string{audio, liveText("worker_said", true)}}})
		worker := newLiveAgent(t, llmagent.Config{Name: "worker", Model: &liveModel{client: srv.client}})
		q := agent.NewLiveRequestQueue()
		q.Send(blobRequest("user-pcm"))
		ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q), 15*time.Second)
		defer cancel()
		arts := &artifactinternal.Artifacts{Service: artifact.InMemoryService(), AppName: "app", UserID: "u", SessionID: "s"}
		ictx := newDirectContext(t, ctx, worker, &agent.RunConfig{Live: &agent.LiveRunConfig{SaveLiveBlob: true}}, "coord.worker@1", arts)
		sess, events := startDirectRun(t, ictx, worker)
		var got []authorBranch

		res := collectStream(t, sess, events, 5*time.Second, func(ev *session.Event) bool {
			if k := kindOf(ev); k != "" {
				got = append(got, authorBranch{ev.Author, k, ev.Branch})
			} else if ev.TurnComplete {
				got = append(got, authorBranch{ev.Author, "turn_complete", ev.Branch})
			}
			return ev.TurnComplete
		})

		if res.timedOut {
			t.Errorf("the turn-complete event did not arrive within 5s")
		}
		for _, want := range []authorBranch{
			{"user", "input_audio", "coord.worker@1"},
			{"worker", "inline_audio", "coord.worker@1"},
			{"worker", "text", "coord.worker@1"},
			{"worker", "output_audio", "coord.worker@1"},
			{"worker", "turn_complete", "coord.worker@1"},
		} {
			if !slices.Contains(got, want) {
				t.Errorf("events (author, kind, branch) = %+v, want them to hold %+v", got, want)
			}
		}
		inputIdx := slices.Index(got, authorBranch{"user", "input_audio", "coord.worker@1"})
		outputIdx := slices.Index(got, authorBranch{"worker", "output_audio", "coord.worker@1"})
		turnCompleteIdx := slices.Index(got, authorBranch{"worker", "turn_complete", "coord.worker@1"})
		if inputIdx >= turnCompleteIdx || outputIdx >= turnCompleteIdx {
			t.Errorf("flushed audio events must precede turn-complete event: got %+v", got)
		}
	})
}

const parentDropTrials = 12

func TestRunLive_TaskCompletedProceedsWhenPeerDropsDuringFlush(t *testing.T) {
	for i := range parentDropTrials {
		t.Run(fmt.Sprintf("trial_%d", i), func(t *testing.T) {
			sub1Srv := startXferServer(t, genai.BackendGeminiAPI,
				[]xferStep{{ready: now(), send: []string{resumptionUpdate("server_handle")}, end: xferDrop}},
				[]xferStep{{ready: now(), send: []string{toolCall("d1", "task_completed", `{}`)}, end: xferDrop}},
			)
			sub2Srv := startXferServer(t, genai.BackendGeminiAPI, []xferStep{{ready: now(), send: []string{liveText("from_sub2", true)}}})
			sub1 := newLiveAgent(t, llmagent.Config{Name: "sub1", Model: &liveModel{client: sub1Srv.client}})
			sub2 := newLiveAgent(t, llmagent.Config{Name: "sub2", Model: &liveModel{client: sub2Srv.client}})
			seq, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "seq", SubAgents: []agent.Agent{sub1, sub2}}})
			if err != nil {
				t.Fatalf("sequentialagent.New: %v", err)
			}
			ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
			defer cancel()
			rc := &agent.RunConfig{
				Live: &agent.LiveRunConfig{
					SessionResumption: &genai.SessionResumptionConfig{Handle: "caller_handle"},
				},
			}
			ictx := newDirectContext(t, ctx, seq, rc, "", nil)
			sess, events := startDirectRun(t, ictx, seq)

			res := collectStream(t, sess, events, 5*time.Second, func(ev *session.Event) bool {
				if ev.Author == "sub1" && isCall(ev, "task_completed") {
					// Holding the call event lets the reader report the drop
					// before the flow flushes the task_completed response, so
					// the drop and the flush are both ready when handOff runs.
					time.Sleep(50 * time.Millisecond)
				}
				return ev.Author == "sub2" && hasEventWithText([]*session.Event{ev}, "from_sub2")
			})

			if res.timedOut || len(res.errs) > 0 {
				t.Errorf("stream timed out = %v, errors = %v; want sub2's text and no error (streamed %q)", res.timedOut, res.errs, summaries(res.events))
			}
			if got := sub2Srv.dials(); got != 1 {
				t.Errorf("sub2's live connections = %d, want 1", got)
			}
			if handle, _ := setupResumption(sub2Srv.setup(0)); handle != "caller_handle" {
				t.Errorf("sub2 setup sessionResumption handle = %q, want %q", handle, "caller_handle")
			}
			if got := rc.Live.SessionResumption.Handle; got != "caller_handle" {
				t.Errorf("caller RunConfig.Live.SessionResumption.Handle = %q, want %q", got, "caller_handle")
			}
			want := []string{"sub1:call(task_completed)", "sub1:resp(task_completed)", "sub2:text(from_sub2)"}
			if diff := cmp.Diff(want, summaries(res.events)); diff != "" {
				t.Errorf("streamed events mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestRunLive_MultiHopTransferAndOutputKey(t *testing.T) {
	helperSrv := startXferServer(t, genai.BackendGeminiAPI,
		[]xferStep{{ready: afterContentText("follow_up"), send: []string{liveText("helper_final", true)}}},
	)
	rootSrv := startXferServer(t, genai.BackendGeminiAPI,
		[]xferStep{{ready: now(), send: []string{liveText("root_intro", false), transferCall("t1", "helper")}}},
	)
	helper := newLiveAgent(t, llmagent.Config{
		Name:      "helper",
		Model:     &liveModel{client: helperSrv.client},
		OutputKey: "helper_out",
	})
	root := newLiveAgent(t, llmagent.Config{
		Name:      "root",
		Model:     &liveModel{client: rootSrv.client},
		OutputKey: "root_out",
		SubAgents: []agent.Agent{helper},
	})

	run := startXferRun(t, root, xferRunConfig{})
	next, stop := iter.Pull2(run.events)
	defer stop()

	// Pull until transfer response event arrives, then send user message to transferred target.
	for {
		ev, err, ok := next()
		if !ok || err != nil {
			t.Fatalf("stream ended before transfer response: ok=%v err=%v", ok, err)
		}
		if isResponse(ev, "transfer_to_agent") {
			break
		}
	}
	if err := run.sess.Send(agent.LiveRequest{Content: genai.NewContentFromText("follow_up", genai.RoleUser)}); err != nil {
		t.Fatalf("Send after transfer failed: %v", err)
	}

	var tail []*session.Event
	for {
		ev, err, ok := next()
		if !ok {
			t.Fatalf("stream ended before helper_final: %v", summaries(tail))
		}
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		if ev != nil {
			tail = append(tail, ev)
			if stopAtText("helper", "helper_final")(ev) {
				break
			}
		}
	}
	_ = run.sess.Close()
	for {
		if _, _, ok := next(); !ok {
			break
		}
	}

	if got := storedState(t, run.svc, "helper_out"); got != "helper_final" {
		t.Errorf("state[helper_out] = %v, want helper_final", got)
	}
}
