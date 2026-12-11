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
	"iter"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

// startLiveServerWithSetupComplete runs the Gemini Live wire-protocol fake of
// startLiveServerWithSetup, answering each connection's setup frame with the
// message setupComplete returns for its 1-based connection number, so a test
// can give each connection its own session id.
func startLiveServerWithSetupComplete(t *testing.T, setupComplete func(connNum int) string, serveConn func(connNum int, conn *websocket.Conn)) *genai.Client {
	t.Helper()
	var upgrader websocket.Upgrader
	var mu sync.Mutex
	var wg sync.WaitGroup
	var closing atomic.Bool
	connCount := 0
	conns := make(map[*websocket.Conn]struct{})
	reportErr := func(format string, args ...any) {
		if !closing.Load() && !t.Failed() {
			t.Errorf(format, args...)
		}
	}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		wg.Add(1)
		defer wg.Done()
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			reportErr("websocket upgrade failed: %v", err)
			return
		}
		mu.Lock()
		if closing.Load() {
			mu.Unlock()
			_ = conn.Close()
			return
		}
		conns[conn] = struct{}{}
		connCount++
		connNum := connCount
		mu.Unlock()
		defer func() {
			mu.Lock()
			delete(conns, conn)
			mu.Unlock()
			_ = conn.Close()
		}()
		if _, _, err := conn.ReadMessage(); err != nil {
			reportErr("reading setup frame failed: %v", err)
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(setupComplete(connNum))); err != nil {
			reportErr("writing setupComplete failed: %v", err)
			return
		}
		serveConn(connNum, conn)
	}))
	t.Cleanup(func() {
		// httptest.Server.Close does not track hijacked WebSocket handlers, so
		// close active sockets and wait for every handler goroutine before t ends.
		closing.Store(true)
		ts.Close()
		mu.Lock()
		active := make([]*websocket.Conn, 0, len(conns))
		for c := range conns {
			active = append(active, c)
		}
		mu.Unlock()
		for _, c := range active {
			_ = c.Close()
		}
		wg.Wait()
	})

	client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("NewClient failed: %v", err)
	}
	return client
}

// writeFrames writes each frame to conn, reporting a failure on t unless the
// test is already failing.
func writeFrames(t *testing.T, conn *websocket.Conn, frames ...string) bool {
	for _, f := range frames {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(f)); err != nil {
			if !t.Failed() {
				t.Errorf("writing frame failed: %v", err)
			}
			return false
		}
	}
	return true
}

// awaitFunctionResponse reads client frames until one carries a function
// response and reports whether one came before the client closed.
func awaitFunctionResponse(conn *websocket.Conn) bool {
	for {
		_, data, err := conn.ReadMessage()
		if err != nil {
			return false
		}
		if strings.Contains(string(data), "functionResponse") {
			return true
		}
	}
}

// liveOnlyProcessors is the smallest request processor list a live call
// needs.
var liveOnlyProcessors = []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor}

// pullLiveUntil pulls events from next until last reports true for one, and
// returns every non-nil event pulled, that one included.
func pullLiveUntil(t *testing.T, next func() (*session.Event, error, bool), last func(*session.Event) bool) []*session.Event {
	t.Helper()
	var events []*session.Event
	for {
		ev, err, ok := next()
		if !ok {
			t.Fatalf("iterator ended after %v", describeLiveIDEvents(events))
		}
		if err != nil {
			t.Fatalf("RunLive yielded an error: %v", err)
		}
		if ev == nil {
			continue
		}
		events = append(events, ev)
		if last(ev) {
			return events
		}
	}
}

// cancelAndDrainLive cancels the run and pulls next to exhaustion, so RunLive's
// goroutines end before the test does.
func cancelAndDrainLive(cancel func(), next func() (*session.Event, error, bool)) {
	cancel()
	for {
		if _, _, ok := next(); !ok {
			return
		}
	}
}

func isThanksEvent(ev *session.Event) bool {
	return ev.Content != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0].Text == "thanks"
}

// liveIDEvent is an event reduced to its kind and its live session id.
type liveIDEvent struct {
	Kind          string
	LiveSessionID string
}

// describeLiveIDEvent names the kind of ev: its calls or responses by id, its
// text, its transcription, its resumption handle, turn complete, or empty.
func describeLiveIDEvent(ev *session.Event) liveIDEvent {
	var ids []string
	for _, fc := range utils.FunctionCalls(ev.Content) {
		ids = append(ids, fc.ID)
	}
	if len(ids) > 0 {
		return liveIDEvent{"call " + strings.Join(ids, ","), ev.LiveSessionID}
	}
	for _, fr := range utils.FunctionResponses(ev.Content) {
		ids = append(ids, fr.ID)
	}
	kind := "empty"
	switch {
	case len(ids) > 0:
		kind = "response " + strings.Join(ids, ",")
	case ev.Content != nil && len(ev.Content.Parts) > 0:
		kind = "text " + ev.Content.Parts[0].Text
	case ev.InputTranscription != nil:
		kind = "input " + ev.InputTranscription.Text
		if ev.InputTranscription.Finished {
			kind += " finished"
		}
	case ev.OutputTranscription != nil:
		kind = "output " + ev.OutputTranscription.Text
		if ev.OutputTranscription.Finished {
			kind += " finished"
		}
	case ev.SessionResumptionHandle != "":
		kind = "resumption " + ev.SessionResumptionHandle
	case ev.TurnComplete:
		kind = "turn complete"
	}
	return liveIDEvent{kind, ev.LiveSessionID}
}

func describeLiveIDEvents(evs []*session.Event) []liveIDEvent {
	var out []liveIDEvent
	for _, ev := range evs {
		out = append(out, describeLiveIDEvent(ev))
	}
	return out
}

// withContent keeps the events that have content.
func withContent(evs []*session.Event) []*session.Event {
	var out []*session.Event
	for _, ev := range evs {
		if ev.Content != nil {
			out = append(out, ev)
		}
	}
	return out
}

func okTool(name string) tool.Tool {
	return &mockFunctionTool{name: name, runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
		return map[string]any{"ok": true}, nil
	}}
}

// The response event built for the calls of a live model event carries that
// event's live session id, for one call and for parallel calls merged into one
// event, "" when the connection has no id, and the new connection's id after
// a reconnect. Only events with content are compared: whether the empty
// setupComplete event is yielded is not part of this contract.
func TestRunLivePreservesLiveSessionIDOnSingleAndParallelFunctionResponses(t *testing.T) {
	const (
		callC1   = `{"toolCall":{"functionCalls":[{"id":"c1","name":"tool_a","args":{}}]}}`
		callC2C3 = `{"toolCall":{"functionCalls":[{"id":"c2","name":"tool_a","args":{}},{"id":"c3","name":"tool_b","args":{}}]}}`
		callC2   = `{"toolCall":{"functionCalls":[{"id":"c2","name":"tool_b","args":{}}]}}`
		resume   = `{"sessionResumptionUpdate":{"newHandle":"h1","resumable":true}}`
	)
	// answer writes each call in turn, waiting for the function response of
	// each before the next, and reports whether the client stayed connected.
	answer := func(t *testing.T, conn *websocket.Conn, calls ...string) bool {
		for _, c := range calls {
			if !writeFrames(t, conn, c) {
				return false
			}
			if !awaitFunctionResponse(conn) {
				return false
			}
		}
		return true
	}
	tests := []struct {
		name          string
		setupComplete func(connNum int) string
		serveConn     func(t *testing.T, connNum int, conn *websocket.Conn)
		want          []liveIDEvent
	}{
		{
			name:          "single call and parallel calls carry the connection liveSessionId",
			setupComplete: func(int) string { return `{"setupComplete":{"sessionId":"live-sess-1"}}` },
			serveConn: func(t *testing.T, _ int, conn *websocket.Conn) {
				if answer(t, conn, callC1, callC2C3) && writeFrames(t, conn, serverContentThanks) {
					blockUntilClientCloses(conn)
				}
			},
			want: []liveIDEvent{
				{"call c1", "live-sess-1"},
				{"response c1", "live-sess-1"},
				{"call c2,c3", "live-sess-1"},
				{"response c2,c3", "live-sess-1"},
				{"text thanks", "live-sess-1"},
			},
		},
		{
			name:          "empty setupComplete leaves model and response events with empty LiveSessionID",
			setupComplete: func(int) string { return `{"setupComplete":{}}` },
			serveConn: func(t *testing.T, _ int, conn *websocket.Conn) {
				if answer(t, conn, callC1) && writeFrames(t, conn, serverContentThanks) {
					blockUntilClientCloses(conn)
				}
			},
			want: []liveIDEvent{
				{"call c1", ""},
				{"response c1", ""},
				{"text thanks", ""},
			},
		},
		{
			name: "reconnect switches to the new connection's liveSessionId",
			setupComplete: func(connNum int) string {
				if connNum == 1 {
					return `{"setupComplete":{"sessionId":"live-sess-conn1"}}`
				}
				return `{"setupComplete":{"sessionId":"live-sess-conn2"}}`
			},
			serveConn: func(t *testing.T, connNum int, conn *websocket.Conn) {
				if connNum == 1 {
					// Returning hard-closes the connection, which the flow
					// resumes from.
					if writeFrames(t, conn, resume) {
						answer(t, conn, callC1)
					}
					return
				}
				if answer(t, conn, callC2) && writeFrames(t, conn, serverContentThanks) {
					blockUntilClientCloses(conn)
				}
			},
			want: []liveIDEvent{
				{"call c1", "live-sess-conn1"},
				{"response c1", "live-sess-conn1"},
				{"call c2", "live-sess-conn2"},
				{"response c2", "live-sess-conn2"},
				{"text thanks", "live-sess-conn2"},
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			client := startLiveServerWithSetupComplete(t, tc.setupComplete, func(connNum int, conn *websocket.Conn) {
				tc.serveConn(t, connNum, conn)
			})
			f := &Flow{
				Model:             &fakeLiveModel{client: client},
				RequestProcessors: liveOnlyProcessors,
				Tools:             []tool.Tool{okTool("tool_a"), okTool("tool_b")},
				reconnect:         testLiveReconnectPolicy(3, 3),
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

			events := withContent(pullLiveUntil(t, next, isThanksEvent))
			cancelAndDrainLive(cancel, next)

			if diff := cmp.Diff(tc.want, describeLiveIDEvents(events)); diff != "" {
				t.Errorf("events mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Transcription events, partial and finished, and session resumption events
// carry no live session id; the call, response and turn complete events of
// the same connection carry it.
func TestRunLiveTranscriptionAndResumptionEventsCarryNoLiveSessionID(t *testing.T) {
	client := startLiveServerWithSetupComplete(t, func(int) string { return `{"setupComplete":{"sessionId":"s"}}` }, func(_ int, conn *websocket.Conn) {
		if !writeFrames(t, conn,
			`{"serverContent":{"inputTranscription":{"text":"in-txt"}}}`,
			`{"serverContent":{"outputTranscription":{"text":"out-txt"}}}`,
			`{"sessionResumptionUpdate":{"newHandle":"h-1","resumable":true}}`,
			`{"toolCall":{"functionCalls":[{"id":"c1","name":"tool_a","args":{}}]}}`,
		) {
			return
		}
		if !awaitFunctionResponse(conn) {
			return
		}
		if writeFrames(t, conn, `{"serverContent":{"turnComplete":true}}`) {
			blockUntilClientCloses(conn)
		}
	})
	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: liveOnlyProcessors,
		Tools:             []tool.Tool{okTool("tool_a")},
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

	events := pullLiveUntil(t, next, func(ev *session.Event) bool { return ev.TurnComplete })
	cancelAndDrainLive(cancel, next)

	var got []liveIDEvent
	for _, d := range describeLiveIDEvents(events) {
		// The empty setupComplete event is not part of this contract.
		if d.Kind != "empty" {
			got = append(got, d)
		}
	}
	want := []liveIDEvent{
		{"input in-txt", ""},
		{"output out-txt", ""},
		{"resumption h-1", ""},
		{"call c1", "s"},
		{"response c1", "s"},
		{"input in-txt finished", ""},
		{"output out-txt finished", ""},
		{"turn complete", "s"},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("events mismatch (-want +got):\n%s", diff)
	}
}

// A message that carries content, a turn-complete signal or an interrupted
// signal keeps the connection's live session id even when it also carries a
// transcription; a transcription alone carries none.
func TestRunLiveTranscriptionWithContentOrSignalKeepsLiveSessionID(t *testing.T) {
	tests := []struct {
		name  string
		frame string
		// match picks the event whose id the case checks.
		match func(*session.Event) bool
		want  string
	}{
		{
			name:  "model content with an output transcription",
			frame: `{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm","data":"AAAA"}}],"role":"model"},"outputTranscription":{"text":"hi"}}}`,
			match: func(ev *session.Event) bool { return ev.Content != nil && len(ev.Content.Parts) > 0 },
			want:  "s",
		},
		{
			name:  "input transcription with turn complete",
			frame: `{"serverContent":{"inputTranscription":{"text":"hi"},"turnComplete":true}}`,
			match: func(ev *session.Event) bool { return ev.TurnComplete },
			want:  "s",
		},
		{
			name:  "output transcription with interrupted",
			frame: `{"serverContent":{"outputTranscription":{"text":"hi"},"interrupted":true}}`,
			match: func(ev *session.Event) bool { return ev.Interrupted },
			want:  "s",
		},
		{
			name:  "transcription only",
			frame: `{"serverContent":{"inputTranscription":{"text":"hi"}}}`,
			match: func(ev *session.Event) bool { return ev.InputTranscription != nil },
			want:  "",
		},
		{
			name:  "usage metadata only",
			frame: `{"usageMetadata":{"promptTokenCount":1,"responseTokenCount":1,"totalTokenCount":2}}`,
			match: func(ev *session.Event) bool { return ev.UsageMetadata != nil },
			want:  "s",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			client := startLiveServerWithSetupComplete(t, func(int) string { return `{"setupComplete":{"sessionId":"s"}}` }, func(_ int, conn *websocket.Conn) {
				if writeFrames(t, conn, tc.frame) {
					blockUntilClientCloses(conn)
				}
			})
			f := &Flow{
				Model:             &fakeLiveModel{client: client},
				RequestProcessors: liveOnlyProcessors,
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

			events := pullLiveUntil(t, next, tc.match)
			cancelAndDrainLive(cancel, next)

			if got := events[len(events)-1].LiveSessionID; got != tc.want {
				t.Errorf("LiveSessionID = %q, want %q", got, tc.want)
			}
		})
	}
}

// Once RunLive yields a function-call event, the consumer owns that *session.Event
// (for example, OnEvent plugins rewrite events in place). Mutating the yielded call
// event while its tool is still executing must neither race with RunLive nor strip
// the connection's live session id from the resulting function-response event.
func TestRunLiveFunctionResponseKeepsLiveSessionIDWhenConsumerMutatesCallEvent(t *testing.T) {
	const callC1 = `{"toolCall":{"functionCalls":[{"id":"c1","name":"tool_a","args":{"k":"v","nested":{"nk":"nv"},"items":["a"]}}]}}`

	t.Run("deterministic overwrite while tool runs", func(t *testing.T) {
		toolEntered := make(chan struct{})
		unblockTool := make(chan struct{})

		client := startLiveServerWithSetupComplete(t, func(int) string {
			return `{"setupComplete":{"sessionId":"live-sess-race"}}`
		}, func(_ int, conn *websocket.Conn) {
			if !writeFrames(t, conn, callC1) {
				return
			}
			if !awaitFunctionResponse(conn) {
				return
			}
			if writeFrames(t, conn, serverContentThanks) {
				blockUntilClientCloses(conn)
			}
		})

		blockingTool := &mockFunctionTool{
			name: "tool_a",
			runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
				close(toolEntered)
				<-unblockTool
				return map[string]any{"ok": true}, nil
			},
		}
		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: liveOnlyProcessors,
			Tools:             []tool.Tool{blockingTool},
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

		callEvents := pullLiveUntil(t, next, func(ev *session.Event) bool {
			return len(utils.FunctionCalls(ev.Content)) > 0
		})
		callEv := callEvents[len(callEvents)-1]
		if callEv.LiveSessionID != "live-sess-race" {
			t.Fatalf("call event LiveSessionID = %q, want %q", callEv.LiveSessionID, "live-sess-race")
		}

		<-toolEntered
		*callEv = session.Event{ID: callEv.ID, Author: callEv.Author}
		close(unblockTool)

		rest := pullLiveUntil(t, next, isThanksEvent)
		cancelAndDrainLive(cancel, next)

		var respIDs []string
		for _, ev := range rest {
			if len(utils.FunctionResponses(ev.Content)) > 0 {
				respIDs = append(respIDs, ev.LiveSessionID)
			}
		}
		if diff := cmp.Diff([]string{"live-sess-race"}, respIDs); diff != "" {
			t.Errorf("function response LiveSessionID mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("unsynchronized concurrent consumer mutation", func(t *testing.T) {
		client := startLiveServerWithSetupComplete(t, func(int) string {
			return `{"setupComplete":{"sessionId":"live-sess-race"}}`
		}, func(_ int, conn *websocket.Conn) {
			if !writeFrames(t, conn, callC1) {
				return
			}
			if !awaitFunctionResponse(conn) {
				return
			}
			if writeFrames(t, conn, serverContentThanks) {
				blockUntilClientCloses(conn)
			}
		})

		f := &Flow{
			Model:             &fakeLiveModel{client: client},
			RequestProcessors: liveOnlyProcessors,
			Tools:             []tool.Tool{okTool("tool_a")},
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

		callEvents := pullLiveUntil(t, next, func(ev *session.Event) bool {
			return len(utils.FunctionCalls(ev.Content)) > 0
		})
		callEv := callEvents[len(callEvents)-1]
		// Mutate the yielded call event and its nested Content/Parts/Args without
		// any synchronization barrier against RunLive's post-push handling.
		callEv.Content.Parts[0].FunctionCall.Args["nested"].(map[string]any)["nk"] = "mutated"
		callEv.Content.Parts[0].FunctionCall.Args["items"].([]any)[0] = "mutated"
		callEv.Content.Parts[0].FunctionCall.Args["k"] = "mutated"
		callEv.Content.Parts[0] = &genai.Part{Text: "scrubbed"}
		*callEv = session.Event{ID: callEv.ID, Author: callEv.Author}

		rest := pullLiveUntil(t, next, isThanksEvent)
		cancelAndDrainLive(cancel, next)

		var respIDs []string
		for _, ev := range rest {
			if len(utils.FunctionResponses(ev.Content)) > 0 {
				respIDs = append(respIDs, ev.LiveSessionID)
			}
		}
		if diff := cmp.Diff([]string{"live-sess-race"}, respIDs); diff != "" {
			t.Errorf("function response LiveSessionID mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestMergeParallelFunctionResponseEventsPreservesLiveSessionID(t *testing.T) {
	ev := func(id, callID, liveSessionID string) *session.Event {
		return &session.Event{
			ID:     id,
			Author: "agent",
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  "user",
					Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: callID, Name: "tool_a", Response: map[string]any{"ok": true}}}},
				},
				LiveSessionID: liveSessionID,
			},
		}
	}

	t.Run("preserves non-empty id across nil leading entry", func(t *testing.T) {
		merged, err := mergeParallelFunctionResponseEvents([]*session.Event{
			nil,
			ev("e1", "c1", "live-sess-merge"),
			ev("e2", "c2", "live-sess-merge"),
		})
		if err != nil {
			t.Fatalf("mergeParallelFunctionResponseEvents failed: %v", err)
		}
		if merged.LiveSessionID != "live-sess-merge" {
			t.Errorf("merged.LiveSessionID = %q, want %q", merged.LiveSessionID, "live-sess-merge")
		}
	})

	t.Run("leaves empty id empty", func(t *testing.T) {
		merged, err := mergeParallelFunctionResponseEvents([]*session.Event{
			ev("e1", "c1", ""),
			ev("e2", "c2", ""),
		})
		if err != nil {
			t.Fatalf("mergeParallelFunctionResponseEvents failed: %v", err)
		}
		if merged.LiveSessionID != "" {
			t.Errorf("merged.LiveSessionID = %q, want \"\"", merged.LiveSessionID)
		}
	})
}

func TestHandleFunctionCallsNonLiveOmitsLiveSessionID(t *testing.T) {
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	f := &Flow{}
	toolsDict := map[string]tool.Tool{
		"tool_a": okTool("tool_a"),
		"tool_b": okTool("tool_b"),
	}

	for _, tc := range []struct {
		name  string
		parts []*genai.Part
	}{
		{
			name: "single call",
			parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "tool_a", Args: map[string]any{}}},
			},
		},
		{
			name: "parallel calls",
			parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "tool_a", Args: map[string]any{}}},
				{FunctionCall: &genai.FunctionCall{ID: "c2", Name: "tool_b", Args: map[string]any{}}},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resp := &model.LLMResponse{
				Content:       &genai.Content{Role: genai.RoleModel, Parts: tc.parts},
				LiveSessionID: "spurious-non-live-id",
			}
			got, err := f.handleFunctionCalls(ctx, toolsDict, resp, nil, nil)
			if err != nil {
				t.Fatalf("handleFunctionCalls failed: %v", err)
			}
			if got == nil {
				t.Fatal("handleFunctionCalls returned nil event")
			}
			if got.LiveSessionID != "" {
				t.Errorf("non-live function response LiveSessionID = %q, want \"\"", got.LiveSessionID)
			}
		})
	}
}

// Cleanup of startLiveServerWithSetupComplete closes hijacked WebSocket
// connections and waits for serveConn to return before the subtest ends.
func TestStartLiveServerWithSetupCompleteWaitsForHijackedHandlerOnClose(t *testing.T) {
	var handlerDone atomic.Bool
	t.Run("subtest", func(t *testing.T) {
		client := startLiveServerWithSetupComplete(t, func(int) string {
			return `{"setupComplete":{"sessionId":"s"}}`
		}, func(_ int, conn *websocket.Conn) {
			blockUntilClientCloses(conn)
			handlerDone.Store(true)
		})
		liveSess, err := client.Live.Connect(t.Context(), "gemini-2.0-flash-live-001", &genai.LiveConnectConfig{})
		if err != nil {
			t.Fatalf("Live.Connect failed: %v", err)
		}
		// Leave liveSess open so only t.Cleanup tears down the hijacked socket.
		_ = liveSess
	})
	if !handlerDone.Load() {
		t.Errorf("hijacked WebSocket handler was still running after subtest cleanup returned")
	}
}
