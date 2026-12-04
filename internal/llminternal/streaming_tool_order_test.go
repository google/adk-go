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
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// A streaming tool fails at once while a second call in the same turn takes
// 50ms. The server should see call_1's pending response before its error.
func TestLiveErrorFollowUpOrder(t *testing.T) {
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
			}
			_ = json.Unmarshal(msg, &m)
			for _, fr := range m.ToolResponse.FunctionResponses {
				if fr.ID == "call_1" && fr.Response["status"] != nil {
					got <- "pending"
				} else if fr.ID == "call_1" && fr.Response["error"] != nil {
					got <- "error"
				}
			}
		}
	})
	type args struct {
		Value string `json:"value"`
	}
	lookup, _ := functiontool.NewStreaming(functiontool.Config{Name: "lookup"},
		func(agent.Context, args) iter.Seq2[string, error] {
			return func(func(string, error) bool) { panic("boom") }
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
	for _, want := range []string{"pending", "error"} {
		select {
		case result := <-done:
			t.Fatalf("live stream ended early: %v", result.err)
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
// call and before inputCh drains it, reconnect discards pendingSend with the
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
		t.Fatalf("live stream ended early: %v", result.err)
	case text := <-gotOnConn2:
		if text != "Function lookup returned: after-reconnect" {
			t.Fatalf("conn 2 text = %q, want %q", text, "Function lookup returned: after-reconnect")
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
			followUpAfterServerDrop(t)
		})
	}
}

// followUpAfterServerDrop runs one connection-1-drops scenario and fails
// unless lookup's sanitized error follow-up reaches connection 2.
func followUpAfterServerDrop(t *testing.T) {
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
			// Drop the socket at once, without reading the pending response:
			// the tool is still in waitPendingSent when Recv errors, so the
			// gate is held and the reconnect has to carry it.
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
	slow := &mockFunctionTool{name: "slow", runFunc: func(agent.Context, map[string]any) (map[string]any, error) {
		time.Sleep(30 * time.Millisecond)
		return map[string]any{"ok": true}, nil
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
		t.Fatalf("live stream ended early: %v", result.err)
	case fr := <-followUps:
		if fr.ID != "call_1" || fr.Name != "lookup" {
			t.Fatalf("conn 2 follow-up = %s/%s, want call_1/lookup", fr.ID, fr.Name)
		}
		if fr.Response["error"] != streamingToolInternalError("lookup") {
			t.Fatalf("conn 2 error = %v, want the sanitized internal error", fr.Response["error"])
		}
	case <-time.After(3 * time.Second):
		t.Fatal("lookup's error follow-up never reached the reconnected session")
	}
}

// A user write that lands between RunLive naming pendingSend as the one to
// report and the sender dequeuing it must not consume the report. The sender
// used to take reportTarget after every successful write and drop a value
// that was not its own, so the pending response was written but never
// reported, the gate never opened and RunLive hung in its select. Ordinary
// traffic must never cost the gate its report. The interleaving is a matter
// of scheduling, so the scenario is repeated.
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
	defer func() { _ = sess.Close() }()
	events := make(chan *session.Event, 16)
	go func() {
		for ev, err := range seq {
			if err != nil {
				return
			}
			events <- ev
		}
	}()

	// Fire user text for the whole window in which the tool runs and its
	// response is named, handed to the sender and written.
	//
	// The writers are stopped by a defer, so they end with this function
	// however it ends. On the path that matters, the model's reply arriving,
	// the function returns from inside the select below; a cleanup that ran
	// only after it left all four writers running, and they sent as fast as
	// they could for the rest of the binary's life. Eight runs leaked
	// thirty-two goroutines, and TestStreamingResponseAggregatorDoesNotRecopyText
	// reads TotalAlloc for the whole process, so it measured their bytes as
	// its own and failed. Every send builds its own Content, because the
	// sender names the pending response by pointer and a shared payload would
	// let a user write pass for the response and open the gate under test.
	var writes sync.WaitGroup
	stop := make(chan struct{})
	defer func() {
		close(stop)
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
