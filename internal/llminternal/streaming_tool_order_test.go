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
	"fmt"
	"io"
	"iter"
	"net"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// A streaming tool fails at once while a second call in the same turn takes
// 50ms. The server should see call_1's pending response before its error.
func TestLiveErrorFollowUpOrder(t *testing.T) {
	testLiveFollowUpOrder(t, true)
}

func TestLiveChunkFollowUpOrder(t *testing.T) {
	testLiveFollowUpOrder(t, false)
}

func testLiveFollowUpOrder(t *testing.T, fail bool) {
	t.Helper()
	const toolCall = `{"toolCall":{"functionCalls":[` +
		`{"id":"call_1","name":"lookup","args":{"value":"x"}},` +
		`{"id":"call_2","name":"slow","args":{}}]}}`
	got := make(chan string, 4)
	client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(toolCall)); err != nil {
			return
		}
		for {
			_, msg, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var m struct {
				ToolResponse struct {
					FunctionResponses []struct {
						ID       string         `json:"id"`
						Response map[string]any `json:"response"`
					} `json:"functionResponses"`
				} `json:"toolResponse"`
				ClientContent struct {
					Turns []struct {
						Parts []struct {
							Text string `json:"text"`
						} `json:"parts"`
					} `json:"turns"`
				} `json:"clientContent"`
			}
			_ = json.Unmarshal(msg, &m)
			for _, fr := range m.ToolResponse.FunctionResponses {
				if fr.ID == "call_1" && fr.Response["status"] != nil {
					got <- "pending"
				} else if fr.ID == "call_1" && fr.Response["error"] != nil {
					got <- "error"
				}
			}
			for _, turn := range m.ClientContent.Turns {
				for _, part := range turn.Parts {
					if part.Text == "Function lookup returned: chunk" {
						got <- "chunk"
					}
				}
			}
		}
	})
	type args struct {
		Value string `json:"value"`
	}
	lookup, _ := functiontool.NewStreaming(functiontool.Config{Name: "lookup"},
		func(agent.Context, args) iter.Seq2[string, error] {
			return func(yield func(string, error) bool) {
				if fail {
					panic("boom")
				}
				yield("chunk", nil)
			}
		})
	slow := &mockFunctionTool{name: "slow", runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
		time.Sleep(50 * time.Millisecond)
		return map[string]any{"ok": true}, nil
	}}
	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(agent.InvocationContext, *model.LLMRequest, *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		Tools:             []tool.Tool{lookup, slow},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = sess.Close() }()
	done := startDrain(seq)
	followUp := "chunk"
	if fail {
		followUp = "error"
	}
	for _, want := range []string{"pending", followUp} {
		select {
		case result := <-done:
			t.Fatalf("live stream ended early with error type %T", result.err)
		case response := <-got:
			if response != want {
				t.Fatalf("response kind = %q, want %q", response, want)
			}
		case <-time.After(3 * time.Second):
			t.Fatalf("missing %s response for call_1", want)
		}
	}
}

// Returning EOF during request encoding makes the live sender reconnect
// before it can accept another response on the first connection.
type reconnectOnMarshal struct{}

func (reconnectOnMarshal) MarshalJSON() ([]byte, error) { return nil, io.EOF }

// If a connection drops after RunLive queues pendingSend for a streaming tool
// call and before the sender accepts it, reconnect discards pendingSend with the
// dead socket. The pending gate must still open so the streaming tool's chunk
// reaches the new connection.
func TestLiveReconnectDropsQueuedPendingResponseReleasesTool(t *testing.T) {
	const toolCall = `{"toolCall":{"functionCalls":[` +
		`{"id":"call_1","name":"lookup","args":{"value":"x"}},` +
		`{"id":"call_2","name":"slow","args":{}}]}}`
	chunkReady := make(chan struct{})
	var chunkReadyOnce sync.Once
	sessReady := make(chan struct{})
	gotOnConn2 := make(chan string, 4)

	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if connNum == 1 {
			<-sessReady
			_ = conn.WriteMessage(websocket.TextMessage, []byte(toolCall))
			_, _, _ = conn.ReadMessage()
			return
		}
		chunkReadyOnce.Do(func() { close(chunkReady) })
		for {
			_, msg, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var m struct {
				ClientContent struct {
					Turns []struct {
						Parts []struct {
							Text string `json:"text"`
						} `json:"parts"`
					} `json:"turns"`
				} `json:"clientContent"`
			}
			_ = json.Unmarshal(msg, &m)
			for _, turn := range m.ClientContent.Turns {
				for _, part := range turn.Parts {
					if part.Text != "" {
						gotOnConn2 <- part.Text
					}
				}
			}
		}
	})

	type args struct {
		Value string `json:"value"`
	}
	var sess agent.LiveSession
	lookup, _ := functiontool.NewStreaming(functiontool.Config{Name: "lookup"},
		func(ctx agent.Context, _ args) iter.Seq2[string, error] {
			return func(yield func(string, error) bool) {
				select {
				case <-chunkReady:
				case <-ctx.Done():
					return
				}
				yield("after-reconnect", nil)
			}
		})
	slow := &mockFunctionTool{name: "slow", runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
		err := sess.Send(agent.LiveRequest{Content: &genai.Content{Parts: []*genai.Part{{
			FunctionResponse: &genai.FunctionResponse{
				Name: "disconnect", Response: map[string]any{"value": reconnectOnMarshal{}},
			},
		}}}})
		if err != nil {
			return nil, err
		}
		return map[string]any{"ok": true}, nil
	}}

	f := newReconnectFlow(client, testLiveReconnectPolicy(4, 10))
	f.Tools = []tool.Tool{lookup, slow}

	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	var seq iter.Seq2[*session.Event, error]
	var err error
	sess, seq, err = f.RunLive(ctx)
	if err != nil {
		t.Fatal(err)
	}
	close(sessReady)
	defer func() { _ = sess.Close() }()
	done := startDrain(seq)

	select {
	case result := <-done:
		t.Fatalf("live stream ended early with error type %T", result.err)
	case text := <-gotOnConn2:
		if text != "Function lookup returned: after-reconnect" {
			t.Fatal("streaming tool chunk changed after reconnect")
		}
	case <-time.After(3 * time.Second):
		t.Fatal("streaming tool chunk never reached reconnected session (pending gate stuck)")
	}
}

// The server drops connection 1 while a streaming tool sits in waitPendingSent,
// so liveConn.Recv is what triggers the reconnect and connection 1's sender is
// still parked on inputCh. A pending gate opened before the pending response is
// on the wire, or before that sender has exited, lets the sender dequeue the
// tool's error follow-up and write it to the closed socket: Send reports nil,
// the tool goroutine exits, and connection 2 never sees the follow-up. The gate
// must open only once the pending response is written, and after the sender of
// a connection that dropped has exited. The interleaving is a matter of
// scheduling, so the scenario is repeated.
func TestLiveReconnectWaitsForOldSenderBeforeReleasingPending(t *testing.T) {
	for i := range 8 {
		t.Run(fmt.Sprintf("run%d", i), func(t *testing.T) {
			followUpAfterServerDrop(t, i%2 == 0)
		})
	}
}

// followUpAfterServerDrop runs one connection-1-drops scenario and fails
// unless lookup's sanitized error follow-up reaches connection 2.
func followUpAfterServerDrop(t *testing.T, halfClose bool) {
	t.Helper()
	const toolCall = `{"toolCall":{"functionCalls":[` +
		`{"id":"call_1","name":"lookup","args":{"value":"x"}},` +
		`{"id":"call_2","name":"slow","args":{}}]}}`
	sessReady := make(chan struct{})
	followUps := make(chan *genai.FunctionResponse, 4)

	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if connNum == 1 {
			<-sessReady
			_ = conn.WriteMessage(websocket.TextMessage, []byte(toolCall))
			if halfClose {
				// Deliver EOF while the server can still read. A successful write
				// here must not release a follow-up to the old connection.
				if err := conn.UnderlyingConn().(*net.TCPConn).CloseWrite(); err != nil {
					t.Error(err)
					return
				}
				if _, _, err := conn.ReadMessage(); err == nil {
					t.Error("sent a pending response after the disconnect")
				}
				return
			}
			_ = conn.Close()
			return
		}
		for {
			_, msg, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var m struct {
				ToolResponse struct {
					FunctionResponses []struct {
						ID       string `json:"id"`
						Name     string `json:"name"`
						Response struct {
							Error any `json:"error"`
						} `json:"response"`
					} `json:"functionResponses"`
				} `json:"toolResponse"`
			}
			_ = json.Unmarshal(msg, &m)
			for _, fr := range m.ToolResponse.FunctionResponses {
				if fr.Response.Error != nil {
					followUps <- &genai.FunctionResponse{ID: fr.ID, Name: fr.Name, Response: map[string]any{"error": fr.Response.Error}}
				}
			}
		}
	})

	type args struct {
		Value string `json:"value"`
	}
	lookup, _ := functiontool.NewStreaming(functiontool.Config{Name: "lookup"},
		func(_ agent.Context, a args) iter.Seq2[string, error] {
			return func(func(string, error) bool) { panic("lookup failed for " + a.Value) }
		})
	// Observe dispatch even when closing the socket wins the race with
	// the actual write. The marshaler never blocks in this test.
	release := make(chan struct{})
	close(release)
	attempt := &blockedPendingMarshal{started: make(chan struct{}), release: release}
	slow := &mockFunctionTool{name: "slow", runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
		time.Sleep(30 * time.Millisecond)
		return map[string]any{"ok": attempt}, nil
	}}

	f := newReconnectFlow(client, testLiveReconnectPolicy(4, 10))
	f.Tools = []tool.Tool{lookup, slow}

	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatal(err)
	}
	close(sessReady)
	defer func() { _ = sess.Close() }()
	done := startDrain(seq)

	select {
	case result := <-done:
		t.Fatalf("live stream ended early with error type %T", result.err)
	case fr := <-followUps:
		select {
		case <-attempt.started:
			t.Error("dispatched a pending response after the reader reported a disconnect")
		default:
		}
		if fr.ID != "call_1" || fr.Name != "lookup" {
			t.Fatal("reconnected follow-up has the wrong call ID or tool name")
		}
		if fr.Response["error"] != streamingToolInternalError("lookup") {
			t.Fatal("conn 2 error did not match the sanitized internal error")
		}
	case <-time.After(3 * time.Second):
		t.Fatal("lookup's error follow-up never reached the reconnected session")
	}
}

// Concurrent user writes must never consume the acknowledgment for the
// pending response or leave a stream waiting for it indefinitely.
func TestLiveConcurrentUserWriteDoesNotLosePendingReport(t *testing.T) {
	for i := range 8 {
		t.Run(fmt.Sprintf("run%d", i), func(t *testing.T) {
			concurrentUserWriteKeepsPendingReport(t)
		})
	}
}

// concurrentUserWriteKeepsPendingReport runs one tool-call-plus-user-text
// scenario and fails unless the server's reply arrives, which it cannot while
// RunLive is stuck holding a gate that was never reported.
func concurrentUserWriteKeepsPendingReport(t *testing.T) {
	t.Helper()
	const toolCall = `{"toolCall":{"functionCalls":[{"id":"call_1","name":"slow","args":{}}]}}`
	pongs := make(chan struct{}, 4)

	client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(toolCall)); err != nil {
			return
		}
		for {
			_, msg, err := conn.ReadMessage()
			if err != nil {
				return
			}
			// Once the tool response is in, the model has what it needs and
			// answers. The answer is the proof that the gate opened.
			// The client sends function responses; the model's reply travels
			// the other way and is read by the client's reader. Signal when the
			// reply is sent, and let the session's events prove it arrived.
			if strings.Contains(string(msg), `"functionResponses"`) {
				pongs <- struct{}{}
				_ = conn.WriteMessage(websocket.TextMessage,
					[]byte(`{"serverContent":{"modelTurn":{"parts":[{"text":"pong"}]}}}`))
			}
		}
	})

	slow := &mockFunctionTool{name: "slow", runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
		// Give the user writes time to be queued and written while the tool
		// runs, so they are in flight as the response is named and dequeued.
		time.Sleep(30 * time.Millisecond)
		return map[string]any{"ok": true}, nil
	}}
	f := newReconnectFlow(client, testLiveReconnectPolicy(4, 10))
	f.Tools = []tool.Tool{slow}

	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatal(err)
	}
	events := make(chan *session.Event, 16)
	go func() {
		for ev, err := range seq {
			if err != nil {
				return
			}
			events <- ev
		}
	}()

	// Keep user writes active while the tool response is queued and written.
	// Stop and join every writer on exit.
	var writes sync.WaitGroup
	stop := make(chan struct{})
	defer func() {
		close(stop)
		_ = sess.Close() // Unblock writers already waiting inside Send.
		writes.Wait()
	}()
	for range 4 {
		writes.Go(func() {
			for {
				select {
				case <-stop:
					return
				default:
				}
				_ = sess.Send(agent.LiveRequest{Content: genai.NewContentFromText("ping", "user")})
			}
		})
	}

	select {
	case <-pongs:
		// The server wrote the reply. That alone is not proof: the session
		// must deliver it, which it cannot while RunLive is stuck holding a
		// gate that was never reported.
		// The function-call event arrives first; look past it for the reply.
		deadline := time.After(3 * time.Second)
		for {
			select {
			case ev := <-events:
				if ev != nil && ev.LLMResponse.Content != nil {
					for _, part := range ev.LLMResponse.Content.Parts {
						if part.Text == "pong" {
							return
						}
					}
				}
			case <-deadline:
				t.Fatal("server replied but the session never delivered it: RunLive is stuck")
			}
		}
	case <-time.After(3 * time.Second):
		t.Fatal("RunLive never delivered the model's reply: the pending report was lost to a concurrent user write")
	}
}

// A pending follow-up stops when its invocation or session ends, even if the
// model never acknowledges the pending response.
func TestPendingResponseWaitEndsWithSessionLifecycle(t *testing.T) {
	for _, name := range []string{"invocation canceled", "session closed", "response delivered"} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				sess := newLiveSessionImpl()
				defer func() { _ = sess.Close() }()
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				streams := newToolStreams(sess.send)
				streams.done = sess.done
				gate := streams.beginBatch()
				result := make(chan bool, 1)
				go func() { result <- streams.waitPendingSent(ctx, gate) }()
				synctest.Wait()
				select {
				case <-result:
					t.Fatal("follow-up released before the pending response")
				default:
				}
				switch name {
				case "invocation canceled":
					cancel()
				case "session closed":
					_ = sess.Close()
				case "response delivered":
					close(gate)
				}
				synctest.Wait()
				select {
				case got := <-result:
					if got != (name == "response delivered") {
						t.Fatal("pending waiter reported the wrong delivery state")
					}
				default:
					t.Fatal("pending waiter did not finish with its lifecycle")
				}
			})
		})
	}
}

func TestPendingBatchesHaveSeparateAcknowledgments(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		streams := newToolStreams(nil)
		tool := &argsCapturingStreamTool{gotArgs: make(chan any, 2)}
		first := streams.beginBatch()
		earlier := streams.register(tool.Name(), nil)
		close(first)
		second := streams.beginBatch()
		later := streams.register(tool.Name(), nil)
		// Both workers start after the live loop has advanced to batch two.
		run := func(stream *toolStream, id string) {
			streams.run(stream, agent.NewToolContext(ctx, id, nil, nil), tool, map[string]any{"id": id})
		}
		go run(earlier, "first")
		go run(later, "second")
		synctest.Wait()
		if len(tool.gotArgs) != 1 || (<-tool.gotArgs).(map[string]any)["id"] != "first" {
			t.Error("only the first batch should run before the second acknowledgment")
		}
		close(second)
		synctest.Wait()
		if len(tool.gotArgs) != 1 || (<-tool.gotArgs).(map[string]any)["id"] != "second" {
			t.Error("second batch did not run after acknowledgment")
		}
	})
}

// The sender can acknowledge a batch before a scheduled waiter looks up
// its acknowledgment. A prior stop or close must still prevent handler side effects.
func TestPendingDeliveredBeforeWaiterStarts(t *testing.T) {
	for _, name := range []string{"canceled", "closed", "active"} {
		t.Run(name, func(t *testing.T) {
			sess := newLiveSessionImpl()
			defer func() { _ = sess.Close() }()
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			streams := newToolStreams(sess.send)
			streams.done = sess.done
			gate := streams.beginBatch()
			switch name {
			case "canceled":
				cancel()
			case "closed":
				_ = sess.Close()
			}
			close(gate)
			if got := streams.waitPendingSent(ctx, gate); got != (name == "active") {
				t.Errorf("allowed stream to start = %t, want %t", got, !got)
			}
		})
	}
}

// blockedPendingMarshal holds the sender inside the pending response's actual
// serialization, after dequeue but before the socket write can finish.
type blockedPendingMarshal struct {
	started chan struct{}
	release <-chan struct{}
	once    sync.Once
}

func (m *blockedPendingMarshal) MarshalJSON() ([]byte, error) {
	m.once.Do(func() { close(m.started) })
	<-m.release
	return []byte(`true`), nil
}

func TestLivePendingWriteMustFinishBeforeFollowUpsProceed(t *testing.T) {
	for _, name := range []string{"write acknowledgment", "sender retirement", "cancel during retirement"} {
		reconnect := name != "write acknowledgment"
		t.Run(name, func(t *testing.T) {
			const toolCall = `{"toolCall":{"functionCalls":[{"id":"call_1","name":"lookup","args":{}}]}}`
			release := make(chan struct{})
			var releaseOnce sync.Once
			releasePending := func() { releaseOnce.Do(func() { close(release) }) }
			defer releasePending()
			pending := &blockedPendingMarshal{started: make(chan struct{}), release: release}
			drop := make(chan struct{})
			var dropOnce sync.Once
			dropFirst := func() { dropOnce.Do(func() { close(drop) }) }
			defer dropFirst()
			firstClosed := make(chan struct{})
			secondConnected := make(chan struct{})
			sessReady := make(chan struct{})
			followUp := make(chan struct{}, 1)
			client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
				switch connNum {
				case 1:
					<-sessReady
					if err := conn.WriteMessage(websocket.TextMessage, []byte(toolCall)); err != nil {
						return
					}
					if reconnect {
						<-drop
						_ = conn.Close()
						close(firstClosed)
						return
					}
				case 2:
					close(secondConnected)
				}
				for {
					_, msg, err := conn.ReadMessage()
					if err != nil {
						return
					}
					if strings.Contains(string(msg), "edited_nested") {
						t.Error("published response mutation reached the wire")
					}
					if strings.Contains(string(msg), "Function lookup returned: chunk") {
						followUp <- struct{}{}
						return
					}
				}
			})
			started := make(chan struct{})
			lookup, err := functiontool.NewStreaming(functiontool.Config{Name: "lookup"},
				func(agent.Context, map[string]any) iter.Seq2[string, error] {
					close(started)
					return func(yield func(string, error) bool) { yield("chunk", nil) }
				})
			if err != nil {
				t.Fatalf("create streaming tool: error type %T", err)
			}
			f := newReconnectFlow(client, testLiveReconnectPolicy(4, 10))
			f.Tools = []tool.Tool{lookup}
			publishedCall := make(chan *genai.FunctionCall, 1)
			f.AfterToolCallbacks = []AfterToolCallback{
				func(_ agent.Context, _ tool.Tool, _, result map[string]any, err error) (map[string]any, error) {
					// Simulate a plugin rewriting the published call after the
					// tool is registered but before the pending event is constructed.
					select {
					case call := <-publishedCall:
						call.ID = "edited_call"
					case <-time.After(3 * time.Second):
						t.Error("missing function call event")
					}
					result["blocked_write"] = pending
					result["nested"] = []any{map[string]any{"value": "original"}}
					result["typed"] = map[string][]string{"key": {"original"}}
					result["structured"] = [1]struct{ Labels []string }{{[]string{"original"}}}
					return result, err
				},
			}
			ctx, cancel := newLiveInvocationContext(t)
			defer cancel()
			sess, seq, err := f.RunLive(ctx)
			if err != nil {
				t.Fatalf("start live flow: error type %T", err)
			}
			defer func() { _ = sess.Close() }()
			published := make(chan *genai.FunctionResponse, 1)
			done := make(chan struct{})
			go func() {
				defer close(done)
				for ev, err := range seq {
					if err != nil || ev == nil || ev.LLMResponse.Content == nil {
						continue
					}
					for _, part := range ev.LLMResponse.Content.Parts {
						if part.FunctionCall != nil {
							publishedCall <- part.FunctionCall
						}
						if part.FunctionResponse != nil {
							published <- part.FunctionResponse
						}
					}
				}
			}()
			close(sessReady)
			select {
			case <-pending.started:
			case <-time.After(3 * time.Second):
				t.Fatal("pending response never reached the sender")
			}
			// An event callback may rewrite the exposed response in place
			// while the sender is blocked. It must not change the wire response.
			select {
			case response := <-published:
				if response.ID != "call_1" {
					t.Error("published call mutation changed the pending response ID")
				}
				response.ID = "rewritten"
				response.Response["nested"].([]any)[0].(map[string]any)["value"] = "edited_nested"
				response.Response["typed"].(map[string][]string)["key"][0] = "edited_nested"
				response.Response["structured"].([1]struct{ Labels []string })[0].Labels[0] = "edited_nested"
			case <-time.After(3 * time.Second):
				t.Fatal("missing pending event")
			}
			if reconnect {
				dropFirst()
				select {
				case <-firstClosed:
				case <-time.After(3 * time.Second):
					t.Fatal("first connection was not closed")
				}
				select {
				case <-secondConnected:
					t.Fatal("reconnected while the old sender still owned the pending response")
				case <-time.After(50 * time.Millisecond):
				}
			} else {
				select {
				case <-started:
					t.Fatal("stream started while its pending response was still being written")
				case <-time.After(50 * time.Millisecond):
				}
			}
			if name == "cancel during retirement" {
				cancel()
				select {
				case <-done:
				case <-time.After(3 * time.Second):
					t.Fatal("canceled session still waiting for a blocked sender")
				}
				return
			}
			releasePending()
			select {
			case <-followUp:
			case <-done:
				t.Fatal("live flow ended before the follow-up arrived")
			case <-time.After(3 * time.Second):
				t.Fatal("follow-up did not arrive after the pending writer finished")
			}
		})
	}
}

// A sibling call must be able to acquire the same resource before the batch
// can send its pending response. Waiting inside yield holds the resource
// indefinitely, since that response depends on the sibling finishing.
func TestLiveStreamStartsAfterPending(t *testing.T) {
	for _, stop := range []bool{false, true} {
		t.Run(fmt.Sprintf("stop=%t", stop), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var resource sync.Mutex
				started := false
				lookup, err := functiontool.NewStreaming(functiontool.Config{Name: "lookup"},
					func(agent.Context, map[string]any) iter.Seq2[string, error] {
						return func(yield func(string, error) bool) {
							resource.Lock()
							defer resource.Unlock()
							started = true
							yield("chunk", nil)
						}
					})
				if err != nil {
					t.Fatal(err)
				}
				ctx, cancel := newLiveInvocationContext(t)
				defer cancel()
				streams := newToolStreams(nil)
				gate := streams.beginBatch()
				resp := &model.LLMResponse{Content: &genai.Content{Parts: []*genai.Part{
					{FunctionCall: &genai.FunctionCall{ID: "call_1", Name: "lookup", Args: map[string]any{}}},
				}}}
				event, err := (&Flow{}).handleLiveFunctionCalls(ctx, map[string]tool.Tool{"lookup": lookup}, resp, streams)
				if err != nil {
					t.Fatal(err)
				}
				synctest.Wait()
				if !resource.TryLock() {
					t.Error("stream holds the resource a sibling needs to finish before the pending response")
				} else {
					resource.Unlock()
				}
				if started {
					t.Error("stream started before the pending response")
				}
				if stop {
					if !streams.cancelAllFor("lookup") {
						t.Fatal("stream was not registered while waiting")
					}
					synctest.Wait()
				}
				if event == nil {
					t.Fatal("missing pending event")
				}
				close(gate)
				synctest.Wait()
				if started == stop {
					t.Errorf("stream started = %t, want %t", started, !stop)
				}
			})
		})
	}
}

func TestLiveResponseSnapshotCycles(t *testing.T) {
	m := map[string]any{}
	m["self"] = m
	list := make([]any, 1)
	list[0] = list
	for _, value := range []any{m, list} {
		snapshot := cloneArgs(map[string]any{"result": value})
		if _, err := json.Marshal(snapshot); err == nil {
			t.Error("cyclic tool output should still fail serialization")
		}
	}
	values := []any{"first", "second"}
	snapshot := cloneArgs(map[string]any{"short": values[:1], "long": values})
	values[0] = "edited"
	if short, long := snapshot["short"].([]any), snapshot["long"].([]any); len(short) != 1 || len(long) != 2 || short[0] != "first" || long[0] != "first" {
		t.Error("copied response lost slice bounds or shares data with the original")
	}
}

func TestStopWhileLiveFailureWaitsForSender(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sess := newLiveSessionImpl()
		defer func() {
			if err := sess.Close(); err != nil {
				t.Errorf("close live session: %v", err)
			}
		}()
		streams := newToolStreams(sess.send)
		inv, cancel := newLiveInvocationContext(t)
		defer cancel()
		ctx := agent.NewToolContext(inv, "call", nil, nil)
		waiting, stop := ctx.WithAgentCancel()
		lookup := &failingCustomStream{Tool: &mockFunctionTool{name: "lookup"}, failure: fmt.Errorf("lookup failed")}
		stream := streams.register(lookup.Name(), stop)
		exited := make(chan struct{})
		go func() {
			defer close(exited)
			streams.run(stream, &cancelledToolContext{Context: ctx, cancelCtx: waiting}, lookup, nil)
		}()
		synctest.Wait()
		if !streams.cancelAllFor(lookup.Name()) {
			t.Fatal("no worker waiting for the sender")
		}
		synctest.Wait()
		select {
		case <-exited:
		default:
			t.Error("stopped stream is still waiting to send its error")
		}
		select {
		case <-sess.inputCh:
			t.Error("stopped stream sent a stale response")
		default:
		}
	})
}

func TestTypedLiveResponseSnapshot(t *testing.T) {
	fields := map[string][]string{"key": {"original"}}
	result := cloneArgs(map[string]any{"fields": fields})
	fields["key"][0] = "edited"
	if result["fields"].(map[string][]string)["key"][0] != "original" {
		t.Error("snapshot shares typed data with caller")
	}
}

func TestLiveStreamOutlivesDispatchTask(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		ctx = ctx.WithContext(platform.WithTaskRunner(ctx, func(parent context.Context, tasks []func(context.Context)) {
			for _, task := range tasks {
				child, done := context.WithCancel(parent)
				task(child)
				done()
			}
		}))
		lookup := &argsCapturingStreamTool{gotArgs: make(chan any, 1)}
		streams := newToolStreams(nil)
		pending := streams.beginBatch()
		resp := &model.LLMResponse{Content: &genai.Content{Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: "call", Name: lookup.Name()}},
		}}}
		if _, err := (&Flow{}).handleLiveFunctionCalls(ctx, map[string]tool.Tool{lookup.Name(): lookup}, resp, streams); err != nil {
			t.Fatal(err)
		}
		close(pending)
		synctest.Wait()
		if len(lookup.gotArgs) != 1 {
			t.Fatal("dispatch task cancellation discarded the pending stream")
		}
	})
}

func TestLivePointerSnapshot(t *testing.T) {
	type detail struct {
		Labels []string
		Next   *detail
	}
	src := &detail{Labels: []string{"original"}}
	src.Next = src
	got := cloneArgs(map[string]any{"detail": src})["detail"].(*detail)
	src.Labels[0] = "edited"
	if got.Labels[0] != "original" || got.Next != got {
		t.Fatal("pointer snapshot shared labels or broke the cycle")
	}
}

func TestStreamChildLifetime(t *testing.T) {
	type taskKey struct{}
	parent, end := newLiveInvocationContext(t)
	defer end()
	task, finish := context.WithCancel(context.WithValue(parent, taskKey{}, "task"))
	stream, stop := context.WithCancel(parent)
	defer stop()
	ctx := &cancelledToolContext{Context: agent.NewToolContext(parent.WithContext(task), "call", &session.EventActions{}, nil), cancelCtx: stream}
	finish()
	child, cancel := ctx.WithAgentCancel()
	defer cancel()
	timed, expire := ctx.WithAgentTimeout(time.Minute)
	defer expire()
	for _, c := range []agent.Context{ctx, child, timed} {
		if c.Err() != nil || c.Value(taskKey{}) != "task" {
			t.Fatal("lost task values or inherited dispatch cancellation")
		}
	}
	stop()
	if child.Err() == nil || timed.Err() == nil {
		t.Fatal("stream cancellation did not reach its children")
	}
}
