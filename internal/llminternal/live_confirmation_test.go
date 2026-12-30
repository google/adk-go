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
	"errors"
	"io"
	"iter"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

func runLiveConfirmations(t *testing.T, client *genai.Client, tools []tool.Tool, handle func(agent.LiveSession, *session.Event), history ...*genai.Content) {
	t.Helper()
	f := &Flow{
		Model:     &namedFakeLiveModel{fakeLiveModel: fakeLiveModel{client: client}, name: "gemini-3.8-live"},
		Tools:     tools,
		reconnect: testLiveReconnectPolicy(2, 2),
	}
	f.RequestProcessors = append(f.RequestProcessors, func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
		req.Contents = history
		return liveConfigProcessor(ctx, req, f)
	})
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	defer time.AfterFunc(5*time.Second, cancel).Stop()
	sess, events, err := f.RunLive(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = sess.Close() }()
	for ev, err := range events {
		if err != nil {
			t.Fatalf("RunLive error: %T", err)
		}
		if isThanksEvent(ev) {
			_ = sess.Close()
			late := genai.NewContentFromFunctionResponse(toolconfirmation.FunctionCallName, map[string]any{"confirmed": true}, genai.RoleUser)
			if err := sess.Send(agent.LiveRequest{Content: late}); !errors.Is(err, io.EOF) {
				t.Errorf("late confirmation error = %T, want EOF", err)
			}
			return
		}
		handle(sess, ev)
	}
	t.Fatal("live session ended before the model received the tool result")
}

func reservationTool(t *testing.T, ran *atomic.Int32) tool.Tool {
	t.Helper()
	reserve, err := functiontool.New(functiontool.Config{Name: "reserve", RequireConfirmation: true},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			ran.Add(1)
			return map[string]any{"ok": true, "call_id": ctx.FunctionCallID()}, nil
		})
	if err != nil {
		t.Fatal(err)
	}
	return reserve
}

func sendDecision(t *testing.T, sess agent.LiveSession, id string, confirmed bool) {
	t.Helper()
	part := confirmationPart(id, map[string]any{"confirmed": confirmed})
	if err := sess.Send(agent.LiveRequest{Content: genai.NewContentFromParts([]*genai.Part{part}, genai.RoleUser)}); err != nil {
		t.Fatal(err)
	}
}

func TestRunLiveToolConfirmation(t *testing.T) {
	const call = `{"toolCall":{"functionCalls":[{"id":"c1","name":"reserve","args":{}}]}}`
	for _, tc := range []struct {
		name                      string
		beforeLookup, afterLookup string
		callFrame                 string
		wantChunk                 bool
		wantInput, wantOutput     bool
		inputText                 string
	}{
		{
			name:         "ordinary tool does not split speech",
			beforeLookup: `{"serverContent":{"inputTranscription":{"text":"book"}}}`,
			afterLookup:  `{"serverContent":{"inputTranscription":{"text":" seat"},"outputTranscription":{"text":"checking"}}}`,
			wantInput:    true, wantOutput: true, inputText: "book seat",
		},
		{
			name:         "empty input transcript",
			beforeLookup: `{"serverContent":{"inputTranscription":{"finished":true}}}`,
			afterLookup:  `{"serverContent":{}}`,
			wantInput:    true,
		},
		{
			name:         "call with partial input",
			wantChunk:    true,
			beforeLookup: `{"serverContent":{}}`,
			afterLookup:  `{"serverContent":{}}`,
			callFrame:    `{"serverContent":{"inputTranscription":{"text":"book"},"modelTurn":{"role":"model","parts":[{"functionCall":{"id":"c1","name":"reserve"}}]}}}`,
			wantInput:    true, inputText: "book",
		},
		{
			name:         "call with partial output",
			wantChunk:    true,
			beforeLookup: `{"serverContent":{}}`,
			afterLookup:  `{"serverContent":{}}`,
			callFrame:    `{"serverContent":{"outputTranscription":{"text":"checking"},"modelTurn":{"role":"model","parts":[{"functionCall":{"id":"c1","name":"reserve"}}]}}}`,
			wantOutput:   true,
		},
		{
			name:         "call with final output",
			beforeLookup: `{"serverContent":{}}`,
			afterLookup:  `{"serverContent":{}}`,
			callFrame:    `{"serverContent":{"turnComplete":true,"outputTranscription":{"text":"checking"},"modelTurn":{"role":"model","parts":[{"functionCall":{"id":"c1","name":"reserve"}}]}}}`,
			wantOutput:   true,
		},
		{
			name:         "output only",
			beforeLookup: `{"serverContent":{}}`,
			afterLookup:  `{"serverContent":{"outputTranscription":{"text":"checking"}}}`,
			wantOutput:   true,
		},
		{
			name:         "previous turn completed with input",
			beforeLookup: `{"serverContent":{"inputTranscription":{"text":"earlier","finished":true},"turnComplete":true}}`,
			afterLookup:  `{"serverContent":{}}`,
			wantInput:    true, inputText: "earlier",
		},
		{
			name:         "previous turn interrupted with output",
			beforeLookup: `{"serverContent":{"outputTranscription":{"text":"checking","finished":true},"interrupted":true}}`,
			afterLookup:  `{"serverContent":{}}`,
			wantOutput:   true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var ran atomic.Int32
			reserve := reservationTool(t, &ran)

			client := startLiveServerWithSetupComplete(t, func(int) string { return `{"setupComplete":{"sessionId":"s"}}` }, func(_ int, conn *websocket.Conn) {
				if !writeFrames(t, conn, tc.beforeLookup,
					`{"toolCall":{"functionCalls":[{"id":"deferred","name":"deferred"}]}}`,
					`{"toolCall":{"functionCalls":[{"id":"lookup","name":"lookup","args":{}}]}}`) || !awaitFunctionResponse(conn) {
					return
				}
				frame := tc.callFrame
				if frame == "" {
					frame = call
				}
				if !writeFrames(t, conn, tc.afterLookup, frame) {
					return
				}
				var msg genai.LiveClientMessage
				if err := conn.ReadJSON(&msg); err != nil {
					return
				}
				if msg.ToolResponse == nil || len(msg.ToolResponse.FunctionResponses) != 1 {
					t.Error("want one tool response")
				} else if resp := msg.ToolResponse.FunctionResponses[0]; resp.ID != "c1" || resp.Name != "reserve" || resp.Response["ok"] != true {
					t.Error("model did not receive the approved tool result")
				}
				if writeFrames(t, conn, serverContentThanks) {
					blockUntilClientCloses(conn)
				}
			})
			var asked, transcribed, output, answered, partial, sawChunk bool
			deferred := &longRunningMockTool{mockFunctionTool{name: "deferred"}}
			runLiveConfirmations(t, client, []tool.Tool{reserve, deferred, okTool("lookup")}, func(sess agent.LiveSession, ev *session.Event) {
				if ev.InputTranscription != nil || ev.OutputTranscription != nil {
					partial = ev.Partial
					sawChunk = sawChunk || ev.Partial
				} else if isEmptyLiveResponse(&ev.LLMResponse) {
					t.Error("received an empty event instead of a transcript or a call")
				}
				if (ev.TurnComplete || ev.Interrupted) && (partial || transcribed != tc.wantInput || output != tc.wantOutput) {
					t.Error("expected final transcripts before the end of the previous turn")
				}
				if ev.InputTranscription != nil && !ev.Partial {
					if transcribed || !ev.InputTranscription.Finished || ev.InputTranscription.Text != tc.inputText {
						t.Error("want one complete input transcription")
					}
					transcribed = true
				}
				if ev.OutputTranscription != nil && !ev.Partial {
					if output || !ev.OutputTranscription.Finished || ev.OutputTranscription.Text != "checking" {
						t.Error("want one complete output transcription")
					}
					output = true
				}
				for fr := range ev.LLMResponse.FunctionResponses() {
					if fr.Name == "reserve" && fr.Response["ok"] == true {
						// Event callbacks may edit a result while the writer sends it.
						fr.Response["ok"] = false
					}
					if fr.Name == toolconfirmation.FunctionCallName && ev.Author == "user" && fr.Response["confirmed"] == true {
						answered = true
					}
				}
				for fc := range ev.LLMResponse.FunctionCalls() {
					if fc.Name == "reserve" && (ev.Partial || ev.InputTranscription != nil || ev.OutputTranscription != nil) {
						t.Error("partial transcription would keep the call out of history")
					}
					if fc.Name != toolconfirmation.FunctionCallName {
						continue
					}
					if tc.wantChunk && !sawChunk {
						t.Error("missing partial transcript before the call")
					}
					if partial || transcribed != tc.wantInput || output != tc.wantOutput {
						t.Error("the runner would buffer the prompt until the turn ends")
					}
					asked = true
					if ev.LiveSessionID != "s" || fc.ID == "" || len(ev.LongRunningToolIDs) != 1 || ev.LongRunningToolIDs[0] != fc.ID || ran.Load() != 0 {
						t.Fatal("want a pending confirmation with a long-running call ID")
					}
					// Only a lone "response" key is an ADK Web wrapper.
					answer := genai.NewContentFromFunctionResponse(fc.Name, map[string]any{"confirmed": true, "response": nil}, genai.RoleUser)
					answer.Parts[0].FunctionResponse.ID = fc.ID
					if err := sess.Send(agent.LiveRequest{Content: answer}); err != nil {
						t.Fatal(err)
					}
					answer.Parts[0].FunctionResponse.Response["confirmed"] = false
				}
			})
			if !asked {
				t.Error("no adk_request_confirmation event")
			}
			if !answered {
				t.Error("missing user decision in the event stream")
			}
			if n := ran.Load(); n != 1 {
				t.Errorf("tool executions = %d, want 1", n)
			}
		})
	}
}

// A live run can end after the tool starts but before the result is stored.
// Reopening that history must not turn its decision into a second dispatch.
func TestRunLiveConfirmationNotReplayed(t *testing.T) {
	var ran atomic.Int32
	reserve := reservationTool(t, &ran)
	client := startLiveServerWithSetupComplete(t, func(int) string { return `{"setupComplete":{}}` }, func(_ int, conn *websocket.Conn) {
		if writeFrames(t, conn, `{"toolCall":{"functionCalls":[{"id":"x","name":"reserve"}]}}`) && awaitFunctionResponse(conn) {
			writeFrames(t, conn, serverContentThanks)
			blockUntilClientCloses(conn)
		}
	})
	svc := session.InMemoryService()
	created, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "user"})
	if err != nil {
		t.Fatal(err)
	}
	var answered bool
	var author, liveID string
	runLiveConfirmations(t, client, []tool.Tool{reserve}, func(sess agent.LiveSession, ev *session.Event) {
		if answered {
			return
		}
		if err := svc.AppendEvent(t.Context(), created.Session, ev); err != nil {
			t.Fatal(err)
		}
		answered = ev.Author == "user"
		for fc := range ev.LLMResponse.FunctionCalls() {
			if fc.Name == toolconfirmation.FunctionCallName {
				author, liveID = ev.Author, fc.ID
				sendDecision(t, sess, fc.ID, true)
			}
		}
	})
	if !answered || ran.Load() != 1 {
		t.Fatal("want one live approval and one execution")
	}
	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:   &mockLLMAgent{Agent: utils.Must(agent.New(agent.Config{Name: author})), s: &State{}},
		Session: created.Session,
	})
	flow := &Flow{Tools: []tool.Tool{reserve}}
	for _, err := range RequestConfirmationRequestProcessor(ctx, &model.LLMRequest{}, flow) {
		t.Fatalf("ordinary run resumed a live decision, executions = %d, error type = %T", ran.Load(), err)
	}

	// An ordinary approval in the same history must still work, even if
	// the client repeats the live decision alongside it.
	request := session.NewEvent(ctx, "next")
	request.Author = author
	request.Content = genai.NewContentFromFunctionCall(toolconfirmation.FunctionCallName, map[string]any{
		"originalFunctionCall": &genai.FunctionCall{Name: "reserve", ID: "ordinary"},
	}, genai.RoleModel)
	request.Content.Parts[0].FunctionCall.ID = "confirmation"
	reply := session.NewEvent(ctx, "next")
	reply.Author = "user"
	reply.Content = genai.NewContentFromParts([]*genai.Part{
		confirmationPart(liveID, map[string]any{"confirmed": true}),
		confirmationPart("confirmation", map[string]any{"confirmed": true}),
	}, genai.RoleUser)
	for _, ev := range []*session.Event{request, reply} {
		if err := svc.AppendEvent(t.Context(), created.Session, ev); err != nil {
			t.Fatal(err)
		}
	}
	for ev, err := range RequestConfirmationRequestProcessor(ctx, &model.LLMRequest{}, flow) {
		if err != nil || ev.Content.Parts[0].FunctionResponse.ID != "ordinary" {
			t.Fatalf("unexpected confirmation result, error type = %T", err)
		}
	}
	if n := ran.Load(); n != 2 {
		t.Errorf("tool executions = %d, want one live and one ordinary", n)
	}
}

func TestRunLiveParallelToolConfirmations(t *testing.T) {
	const calls = `{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"checking"},null]}},"toolCall":{"functionCalls":[
		{"name":"reserve","args":{"items":["A"]}},
		{"id":"adk-original","name":"lookup","args":{}},
		{"id":"adk-original","name":"reserve","args":{"items":["B"]}}
	]}}`
	type input struct {
		Items []string `json:"items"`
	}
	var ran atomic.Int32
	reserve, err := functiontool.New(functiontool.Config{Name: "reserve", RequireConfirmation: true},
		func(ctx agent.Context, in input) (map[string]any, error) {
			ran.Add(1)
			return map[string]any{"ok": len(in.Items) == 1 && in.Items[0] == "A" &&
				ctx.ToolConfirmation().Payload == "seat" && ctx.FunctionCallID() != ""}, nil
		})
	if err != nil {
		t.Fatal(err)
	}
	client := startLiveServerWithSetupComplete(t, func(int) string { return `{"setupComplete":{}}` }, func(_ int, conn *websocket.Conn) {
		if !writeFrames(t, conn, calls) {
			return
		}
		for i := range 2 {
			var msg genai.LiveClientMessage
			if err := conn.ReadJSON(&msg); err != nil {
				return
			}
			if msg.ToolResponse == nil || len(msg.ToolResponse.FunctionResponses) != i+1 {
				t.Errorf("wrong number of results in response %d", i)
				break
			}
			results := msg.ToolResponse.FunctionResponses
			if i == 0 {
				if results[0].Name != "lookup" || results[0].ID != "adk-original" || results[0].Response["ok"] != true {
					t.Error("want only the ordinary lookup result before approval")
				}
				continue
			}
			if results[0].Name != "reserve" || results[0].ID != "" || results[0].Response["ok"] != true {
				t.Error("want the approved action with its original arguments and no wire ID")
			}
			rejection, _ := results[1].Response["error"].(string)
			if results[1].Name != "reserve" || results[1].ID != "adk-original" || !strings.Contains(rejection, tool.ErrConfirmationRejected.Error()) {
				t.Error("want the rejection for the other action with its original wire ID")
			}
		}
		if writeFrames(t, conn, serverContentThanks) {
			blockUntilClientCloses(conn)
		}
	})
	var asked bool
	runLiveConfirmations(t, client, []tool.Tool{reserve, okTool("lookup")}, func(sess agent.LiveSession, ev *session.Event) {
		fcs := utils.FunctionCalls(ev.Content)
		if len(fcs) > 0 && fcs[0].Name == "reserve" {
			// The caller can edit the model event before the tool starts.
			fcs[0].Args["items"].([]any)[0] = "changed"
			return
		}
		if len(fcs) == 0 || fcs[0].Name != toolconfirmation.FunctionCallName {
			return
		}
		asked = true
		if len(fcs) != 2 || fcs[0].ID == fcs[1].ID || len(ev.LongRunningToolIDs) != 2 {
			t.Fatal("want two independently answerable confirmations")
		}
		for _, fc := range fcs {
			original, err := toolconfirmation.OriginalCallFrom(fc)
			if err != nil || original.ID == "" || original.ID == "adk-original" {
				t.Fatal("want a distinct local ID for each missing or repeated call ID")
			}
			// An event consumer can change even the nested arguments after delivery.
			original.Args["items"].([]any)[0] = "edited"
		}
		// Responses may arrive in a different order from the requests.
		answers := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
			confirmationPart(fcs[1].ID, `{"confirmed":false}`),
			confirmationPart(fcs[0].ID, map[string]any{"confirmed": true, "payload": "seat"}),
		}}
		if err := sess.Send(agent.LiveRequest{Content: answers}); err != nil {
			t.Fatal(err)
		}
	})
	if !asked || ran.Load() != 1 {
		t.Errorf("asked = %t, executions = %d, want true, 1", asked, ran.Load())
	}
}

func confirmationPart(id string, value any) *genai.Part {
	return &genai.Part{FunctionResponse: &genai.FunctionResponse{
		ID: id, Name: toolconfirmation.FunctionCallName, Response: map[string]any{"response": value},
	}}
}

func TestRunLiveConfirmationCancellation(t *testing.T) {
	prompted := make(chan struct{})
	var ran atomic.Int32
	reserve, err := functiontool.New(functiontool.Config{Name: "reserve", RequireConfirmation: true},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			ran.Add(1)
			return map[string]any{"ok": ctx.FunctionCallID() == "kept"}, nil
		})
	if err != nil {
		t.Fatal(err)
	}

	client := startLiveServerWithSetupComplete(t, func(int) string { return `{"setupComplete":{}}` }, func(_ int, conn *websocket.Conn) {
		if !writeFrames(t, conn, `{"toolCall":{"functionCalls":[{"id":"cancel","name":"reserve"},{"id":"kept","name":"reserve"},{"id":"later","name":"reserve"}]}}`) {
			return
		}
		select {
		case <-prompted:
		case <-t.Context().Done():
			return
		}
		if !writeFrames(t, conn, `{"toolCallCancellation":{"ids":["cancel"]}}`, serverContentPong) {
			return
		}
		for _, want := range []string{"external", "audio", "kept", "later"} {
			var msg genai.LiveClientMessage
			if err := conn.ReadJSON(&msg); err != nil {
				return
			}
			if want == "audio" {
				if msg.RealtimeInput == nil || msg.RealtimeInput.ActivityEnd == nil {
					t.Error("lost realtime input accompanying confirmation")
				}
				continue
			}
			if msg.ToolResponse == nil || len(msg.ToolResponse.FunctionResponses) != 1 || msg.ToolResponse.FunctionResponses[0].ID != want {
				t.Error("unexpected response after cancellation")
				break
			}
			result := msg.ToolResponse.FunctionResponses[0].Response
			if want == "later" {
				if result["error"] == nil {
					t.Error("missing rejection of the remaining action")
				}
			} else if result["ok"] != true {
				t.Error("missing successful result")
			}
			if want == "kept" && !writeFrames(t, conn, serverContentPong) {
				return
			}
		}
		if writeFrames(t, conn, serverContentThanks) {
			blockUntilClientCloses(conn)
		}
	})
	var ids []string
	approved := map[string]any{"confirmed": true}
	var sent bool
	runLiveConfirmations(t, client, []tool.Tool{reserve}, func(sess agent.LiveSession, ev *session.Event) {
		if len(ev.LongRunningToolIDs) != 0 {
			ids = ev.LongRunningToolIDs
			close(prompted)
		}
		if !ev.TurnComplete {
			return
		}
		if len(ids) != 3 {
			t.Fatal("missing confirmations")
		}
		send := func(parts ...*genai.Part) error {
			return sess.Send(agent.LiveRequest{Content: genai.NewContentFromParts(parts, genai.RoleUser)})
		}
		if sent {
			if err := send(confirmationPart(ids[2], map[string]any{"confirmed": false})); err != nil {
				t.Fatal(err)
			}
			return
		}
		sent = true
		for _, invalid := range []map[string]any{
			{"response": "{"},
			{"response": nil},
			{"response": make(chan int)},
			{"confirmed": "invalid"},
			{"payload": make(chan int)},
		} {
			part := confirmationPart(ids[1], nil)
			part.FunctionResponse.Response = invalid
			if err := send(part); err == nil {
				t.Error("want a send error for a malformed confirmation")
			}
		}
		mixed := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
			confirmationPart(ids[0], approved), confirmationPart("unknown", approved),
			{FunctionResponse: &genai.FunctionResponse{ID: "external", Name: "other", Response: map[string]any{"ok": true}}},
		}}
		if err := sess.Send(agent.LiveRequest{Content: mixed}); err != nil {
			t.Fatal(err)
		}
		retry := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{confirmationPart(ids[0], approved)}}
		if err := sess.Send(agent.LiveRequest{Content: retry, RealtimeInput: &genai.ActivityEnd{}}); err != nil {
			t.Fatal(err)
		}
		// The loop may already be yielding the decision to this caller. A
		// concurrent retry must neither wait for the event nor rerun the tool.
		var retries sync.WaitGroup
		for range 4 {
			retries.Go(func() {
				if err := send(confirmationPart(ids[1], approved), confirmationPart(ids[1], map[string]any{"confirmed": false})); err != nil {
					t.Errorf("Send failed: %T", err)
				}
			})
		}
		retries.Wait()
	})
	if n := ran.Load(); n != 1 {
		t.Errorf("tool executions = %d, want 1", n)
	}
}

// The reader must process cancellations while the live loop is busy inside
// another tool. Ping/pong puts the approval after the cancellation was read.
func TestRunLiveConfirmationCancellationDuringTool(t *testing.T) {
	started, canceled, release := make(chan struct{}), make(chan struct{}), make(chan struct{})
	var ran atomic.Int32
	reserve := reservationTool(t, &ran)
	lookup := &mockFunctionTool{name: "lookup", runFunc: func(ctx agent.Context, _ map[string]any) (map[string]any, error) {
		close(started)
		select {
		case <-release:
			return map[string]any{"ok": true}, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}}
	const reserveCall = `{"toolCall":{"functionCalls":[{"id":"reused","name":"reserve"}]}}`
	client := startLiveServerWithSetupComplete(t, func(int) string { return `{"setupComplete":{}}` }, func(_ int, conn *websocket.Conn) {
		if !writeFrames(t, conn, reserveCall, `{"serverContent":{"inputTranscription":{"text":"wait"}}}`,
			`{"toolCall":{"functionCalls":[{"id":"query","name":"lookup"},{"id":"in-flight","name":"reserve"}]}}`) {
			return
		}
		select {
		case <-started:
		case <-t.Context().Done():
			return
		}
		conn.SetPongHandler(func(string) error {
			close(canceled)
			return nil
		})
		if !writeFrames(t, conn,
			`{"serverContent":{"inputTranscription":{"text":"pause"}}}`,
			`{"serverContent":{"interrupted":true}}`,
			`{"toolCall":{"functionCalls":[{"id":"queued","name":"reserve"}]}}`,
			`{"toolCallCancellation":{"ids":["reused","in-flight","queued"]}}`) ||
			conn.WriteControl(websocket.PingMessage, nil, time.Now().Add(time.Second)) != nil {
			return
		}
		for _, id := range []string{"query", "reused"} {
			var msg genai.LiveClientMessage
			if conn.ReadJSON(&msg) != nil {
				return
			}
			if msg.ToolResponse == nil || len(msg.ToolResponse.FunctionResponses) != 1 || msg.ToolResponse.FunctionResponses[0].ID != id {
				t.Error("unexpected result for a canceled call")
				return
			}
			if id == "query" && !writeFrames(t, conn, reserveCall) {
				return
			}
		}
		if writeFrames(t, conn, serverContentThanks) {
			blockUntilClientCloses(conn)
		}
	})
	var firstID, reserveID string
	var prompts, finals int
	runLiveConfirmations(t, client, []tool.Tool{reserve, lookup}, func(sess agent.LiveSession, ev *session.Event) {
		if tr := ev.InputTranscription; tr != nil && !ev.Partial {
			want := []string{"wait", "pause"}
			if finals >= len(want) || tr.Text != want[finals] {
				t.Error("read-ahead changed which chunks belong to the tool or interruption")
			}
			finals++
		}
		if ev.Content != nil && len(ev.Content.Parts) == 0 {
			t.Error("empty confirmation after all pending calls were canceled")
		}
		for fc := range ev.LLMResponse.FunctionCalls() {
			var id string
			switch fc.Name {
			case "reserve":
				if fc.ID != "in-flight" && fc.ID != "queued" {
					reserveID = fc.ID
				}
				continue
			case "lookup":
				defer close(release)
				select {
				case <-canceled:
				case <-time.After(2 * time.Second):
					t.Fatal("reader blocked on a cancellation while the tool was running")
				}
				id = firstID
			case toolconfirmation.FunctionCallName:
				call, err := toolconfirmation.OriginalCallFrom(fc)
				if err != nil || call.ID != reserveID {
					t.Fatal("asked for approval of a call canceled during lookup")
				}
				prompts++
				if firstID == "" {
					firstID = fc.ID
					continue
				}
				id = fc.ID
			default:
				continue
			}
			sendDecision(t, sess, id, true)
		}
	})
	if n := ran.Load(); n != 1 || prompts != 2 {
		t.Fatalf("prompts = %d, executions = %d, want two prompts and only the new call executed", prompts, n)
	}
	if finals != 2 {
		t.Errorf("final transcripts = %d, want 2", finals)
	}
}

// The runner waits for a final transcript before forwarding a tool prompt,
// even when the prompt comes from a different connection.
func TestRunLiveConfirmationAfterReconnect(t *testing.T) {
	for _, name := range []string{"fresh", "resumed"} {
		t.Run(name, func(t *testing.T) {
			client := startLiveServerWithSetupComplete(t, func(int) string { return `{"setupComplete":{"sessionId":"s"}}` }, func(n int, conn *websocket.Conn) {
				if n == 1 {
					if name == "resumed" && !writeFrames(t, conn, `{"sessionResumptionUpdate":{"newHandle":"h","resumable":true}}`) {
						return
					}
					writeFrames(t, conn,
						`{"serverContent":{"inputTranscription":{"text":"bo"}}}`,
						`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"-"}]}}}`,
						`{"serverContent":{"inputTranscription":{"text":"ok"},"outputTranscription":{"text":"checking"}}}`)
					return
				}
				if writeFrames(t, conn, `{"toolCall":{"functionCalls":[{"id":"x","name":"reserve"}]}}`) &&
					awaitFunctionResponse(conn) && writeFrames(t, conn, serverContentThanks) {
					blockUntilClientCloses(conn)
				}
			})
			var ran atomic.Int32
			var chunks, finals string
			runLiveConfirmations(t, client, []tool.Tool{reservationTool(t, &ran)}, func(sess agent.LiveSession, ev *session.Event) {
				for _, tr := range []*genai.Transcription{ev.InputTranscription, ev.OutputTranscription} {
					if tr != nil {
						if tr.Finished == ev.Partial || ev.LiveSessionID != "" {
							t.Error("want partial chunks followed by a finished transcript")
						}
						if ev.Partial {
							chunks += tr.Text
						} else {
							finals += tr.Text
						}
					}
				}
				if ev.Content != nil {
					for _, part := range ev.Content.Parts {
						chunks += part.Text
					}
				}
				for fc := range ev.LLMResponse.FunctionCalls() {
					if fc.Name == toolconfirmation.FunctionCallName {
						if chunks != "bo-okchecking" || finals != "bookchecking" {
							t.Error("expected ordered chunks and both final transcripts before the prompt")
						}
						sendDecision(t, sess, fc.ID, true)
					}
				}
			})
			if n := ran.Load(); n != 1 {
				t.Errorf("executions = %d, want 1", n)
			}
		})
	}
}

// Call IDs from different model messages may collide. Only a reconnect
// with a resumption handle still has the first call outstanding.
func TestRunLiveConfirmationLifetime(t *testing.T) {
	const call = `{"toolCall":{"functionCalls":[{"name":"reserve","id":"same"}]}}`
	for _, tc := range []struct {
		name              string
		reconnect, resume bool
		prior             bool
	}{
		{name: "same connection"},
		{name: "resumed", reconnect: true, resume: true},
		{name: "fresh", reconnect: true},
		{name: "prior history", prior: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var ran atomic.Int32
			reserve := reservationTool(t, &ran)
			client := startLiveServerWithSetupComplete(t, func(int) string { return `{"setupComplete":{}}` }, func(n int, conn *websocket.Conn) {
				if n == 1 {
					if tc.prior {
						var history genai.LiveClientMessage
						if conn.ReadJSON(&history) != nil || history.ClientContent == nil {
							t.Error("expected the previous exchange")
							return
						}
					}
					if tc.resume && !writeFrames(t, conn, `{"sessionResumptionUpdate":{"newHandle":"h","resumable":true}}`) {
						return
					}
					if !writeFrames(t, conn, call) || tc.reconnect {
						return
					}
				}
				if !writeFrames(t, conn, call) {
					return
				}
				if !tc.reconnect || tc.resume {
					var first genai.LiveClientMessage
					if conn.ReadJSON(&first) != nil {
						return
					}
					if first.ToolResponse == nil || len(first.ToolResponse.FunctionResponses) != 1 || first.ToolResponse.FunctionResponses[0].ID != "same" ||
						first.ToolResponse.FunctionResponses[0].Response["error"] == nil {
						t.Error("want a separate rejection of the first call")
						writeFrames(t, conn, serverContentThanks)
						blockUntilClientCloses(conn)
						return
					}
				}
				var last genai.LiveClientMessage
				if conn.ReadJSON(&last) != nil {
					return
				}
				if last.ToolResponse == nil || len(last.ToolResponse.FunctionResponses) != 1 || last.ToolResponse.FunctionResponses[0].ID != "same" ||
					last.ToolResponse.FunctionResponses[0].Response["ok"] != true || last.ToolResponse.FunctionResponses[0].Response["call_id"] == "same" {
					t.Error("want the second call approved on the active connection")
				}
				if writeFrames(t, conn, serverContentThanks) {
					blockUntilClientCloses(conn)
				}
			})
			var ids, calls []string
			var history []*genai.Content
			if tc.prior {
				call := genai.NewContentFromFunctionCall("reserve", nil, genai.RoleModel)
				call.Parts[0].FunctionCall.ID = "same"
				reply := genai.NewContentFromFunctionResponse("reserve", map[string]any{"ok": true}, genai.RoleUser)
				reply.Parts[0].FunctionResponse.ID = "same"
				history = []*genai.Content{call, reply}
			}
			results := make(map[string]bool)
			runLiveConfirmations(t, client, []tool.Tool{reserve}, func(sess agent.LiveSession, ev *session.Event) {
				for fc := range ev.LLMResponse.FunctionCalls() {
					if fc.Name == "reserve" {
						calls = append(calls, fc.ID)
					} else if original, err := toolconfirmation.OriginalCallFrom(fc); err != nil || original.ID != calls[len(calls)-1] {
						t.Fatal("confirmation does not identify the latest call in history")
					}
				}
				for fr := range ev.LLMResponse.FunctionResponses() {
					if fr.Name != "reserve" {
						continue
					}
					if len(ev.Actions.RequestedToolConfirmations) > 0 {
						if _, ok := ev.Actions.RequestedToolConfirmations[fr.ID]; !ok || len(ev.Actions.RequestedToolConfirmations) != 1 || fr.ID != calls[len(calls)-1] {
							t.Fatal("placeholder does not match its call and confirmation")
						}
						continue
					}
					if fr.Response["ok"] == true && fr.Response["call_id"] != fr.ID {
						t.Error("approved tool was invoked with a different ID than its recorded call")
					}
					results[fr.ID] = fr.Response["ok"] == true
				}
				// While the loop yields the first decision, the second one
				// is still queued. A conflicting retry must not replace it.
				if ev.Author == "user" && len(ids) == 2 {
					for fr := range ev.LLMResponse.FunctionResponses() {
						if fr.ID == ids[0] {
							sendDecision(t, sess, ids[1], false)
						}
					}
				}
				if len(ev.LongRunningToolIDs) == 0 {
					return
				}
				ids = append(ids, ev.LongRunningToolIDs...)
				if len(ids) == 2 {
					if err := sess.Send(agent.LiveRequest{Content: &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
						confirmationPart(ids[0], map[string]any{"confirmed": false}),
						confirmationPart(ids[1], `{"confirmed":true}`),
					}}}); err != nil {
						t.Fatal(err)
					}
				}
			}, history...)
			if n := ran.Load(); n != 1 {
				t.Errorf("tool executions = %d, want 1", n)
			}
			// History pairs calls with their last response by ID. Reusing
			// the wire ID here would replace the rejection with an approval.
			if len(calls) != 2 || calls[0] == calls[1] || !results[calls[1]] || (tc.prior && calls[0] == "same") {
				t.Fatal("want two distinct calls in history with the second approved")
			}
			if ok, found := results[calls[0]]; ok || found != (!tc.reconnect || tc.resume) {
				t.Error("the first call should be rejected only on the original or resumed session")
			}
		})
	}
}

func pendingLiveRun(t *testing.T, ran *atomic.Int32) *liveRun {
	t.Helper()
	s := newLiveSessionImpl()
	s.confirmations.pending = []liveConfirmation{{
		batch: &liveToolBatch{wireIDs: map[string]string{"call": "x"}, active: map[string]bool{"x": true}},
		id:    "prompt",
		call:  genai.FunctionCall{ID: "call", Name: "reserve"},
	}}
	return &liveRun{flow: &Flow{}, sess: s, tools: map[string]tool.Tool{"reserve": reservationTool(t, ran)}}
}

// A slow tool must not hold a connection open after Close or prevent the
// reader from failing closed when it can no longer see cancellations.
func TestRunLiveConfirmationBlockedTool(t *testing.T) {
	for _, name := range []string{"close", "overflow"} {
		t.Run(name, func(t *testing.T) {
			baseline, _ := runLiveStacks()
			started, approved := make(chan struct{}), make(chan struct{})
			lookup := &mockFunctionTool{name: "lookup", runFunc: func(ctx agent.Context, _ map[string]any) (map[string]any, error) {
				close(started)
				<-ctx.Done()
				return nil, ctx.Err()
			}}
			client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
				if !writeFrames(t, conn,
					`{"toolCall":{"functionCalls":[{"id":"book","name":"reserve"}]}}`,
					`{"toolCall":{"functionCalls":[{"id":"query","name":"lookup"}]}}`) {
					return
				}
				if name == "overflow" {
					select {
					case <-approved:
					case <-t.Context().Done():
						return
					}
					for range 65 {
						if conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong)) != nil {
							return
						}
					}
				}
				blockUntilClientCloses(conn)
			})
			var ran atomic.Int32
			f := &Flow{Model: &fakeLiveModel{client: client}, Tools: []tool.Tool{reservationTool(t, &ran), lookup}, RequestProcessors: liveOnlyProcessors}
			ctx, cancel := newLiveInvocationContext(t)
			defer cancel()
			defer time.AfterFunc(3*time.Second, cancel).Stop()
			sess, events, err := f.RunLive(ctx)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = sess.Close() }()
			var prompt string
			var terminal error
			for ev, err := range events {
				if err != nil {
					terminal = err
					break
				}
				for fc := range ev.LLMResponse.FunctionCalls() {
					switch fc.Name {
					case toolconfirmation.FunctionCallName:
						prompt = fc.ID
					case "lookup":
						select {
						case <-started:
						case <-ctx.Done():
							t.Fatal("tool did not start")
						}
						sendDecision(t, sess, prompt, true)
						close(approved)
						if name == "close" {
							_ = sess.Close()
						}
					}
				}
			}
			assertNoRunLiveLeak(t, baseline)
			if prompt == "" || ctx.Err() != nil || ran.Load() != 0 {
				t.Fatalf("expected shutdown with a queued approval and no execution, executions = %d", ran.Load())
			}
			if name == "overflow" && !errors.Is(terminal, errLiveEventQueueFull) || name == "close" && terminal != nil {
				t.Errorf("unexpected terminal error type = %T", terminal)
			}
		})
	}
}

func TestRunLiveConfirmationQueueBackpressure(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		s := newLiveSessionImpl()
		s.cancel = cancel
		c := (&liveRun{sess: s}).newConnLoop()
		if cap(c.eventsCh) != 64 {
			t.Fatalf("live event queue capacity = %d, want 64", cap(c.eventsCh))
		}
		for range 64 {
			c.eventsCh <- liveServerEvent{}
		}
		queued := make(chan bool, 1)
		enqueue := func(ctx agent.InvocationContext) {
			go func() { queued <- c.enqueue(ctx, liveServerEvent{}) }()
			synctest.Wait()
			if len(queued) != 0 {
				t.Fatal("full queue did not wait for a slow consumer")
			}
		}
		enqueue(ctx)
		<-c.eventsCh
		if !<-queued {
			t.Fatal("lost a frame after space became available")
		}

		waitCtx, stop := newLiveInvocationContext(t)
		enqueue(waitCtx)
		stop()
		synctest.Wait()
		if len(queued) == 0 || <-queued {
			t.Fatal("reader did not stop on connection teardown")
		}

		// A tool can request confirmation after the reader has blocked.
		enqueue(ctx)
		request := &session.Event{}
		request.Content = genai.NewContentFromFunctionCall(toolconfirmation.FunctionCallName, map[string]any{
			"originalFunctionCall": &genai.FunctionCall{ID: "x"},
		}, genai.RoleModel)
		s.confirmations.register(request, &liveToolBatch{
			wireIDs: map[string]string{"x": "x"}, active: map[string]bool{"x": true},
		})
		synctest.Wait()
		if ctx.Err() == nil || <-queued || !errors.Is(s.takeFinalError(), errLiveEventQueueFull) || len(s.confirmations.pending) != 0 {
			t.Fatal("full queue left an approval active with no reader for cancellations")
		}
	})
}

// A rejected mixed Send must not win over a subsequent valid decision.
func TestRunLiveConfirmationFailedInput(t *testing.T) {
	for _, plainText := range []bool{false, true} {
		var ran atomic.Int32
		s := pendingLiveRun(t, &ran).sess
		s.writeErr = make(chan error, 1)
		s.writeErr <- io.ErrClosedPipe
		approval := confirmationPart("prompt", map[string]any{"confirmed": true})
		req := agent.LiveRequest{Content: genai.NewContentFromParts([]*genai.Part{approval}, genai.RoleUser)}
		if plainText {
			req.Content.Parts = append(req.Content.Parts, &genai.Part{Text: "go"})
		} else {
			req.RealtimeInput = &genai.ActivityEnd{}
		}
		if err := s.Send(req); !errors.Is(err, io.ErrClosedPipe) {
			t.Fatalf("mixed Send returned %T, want io.ErrClosedPipe", err)
		}
		sendDecision(t, s, "prompt", false)
		if answer := s.confirmations.pending[0].answer; answer == nil || answer.decision.Confirmed {
			t.Error("failed Send overrode the rejection")
		}
		_ = s.Close()
	}
}

func TestRunLiveConfirmationCopiesResponses(t *testing.T) {
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	var ran atomic.Int32
	run := pendingLiveRun(t, &ran)
	s := run.sess
	defer func() { _ = s.Close() }()
	s.outputCh = make(chan *session.Event, 2)

	// Reusing an ADK Web response after Send must not change the decision
	// recorded in history or the one used to execute the tool.
	approval := map[string]bool{"confirmed": true}
	answer := confirmationPart("prompt", approval)
	if err := s.Send(agent.LiveRequest{Content: genai.NewContentFromParts([]*genai.Part{answer}, genai.RoleUser)}); err != nil {
		t.Fatal(err)
	}
	approval["confirmed"] = false
	parts := s.confirmations.decisions()
	if len(parts) != 1 {
		t.Fatalf("got %d decisions, want 1", len(parts))
	}
	recorded, _ := parts[0].FunctionResponse.Response["response"].(map[string]bool)
	if !recorded["confirmed"] || !s.confirmations.pending[0].answer.decision.Confirmed {
		t.Error("the recorded or executable decision lost the approval")
	}

	// A callback can also edit the event while its result awaits a write.
	call := &model.LLMResponse{Content: genai.NewContentFromFunctionCall("reserve", nil, genai.RoleModel)}
	call.Content.Parts[0].FunctionCall.ID = "call"
	body := genai.NewContentFromFunctionResponse("reserve", map[string]any{"seats": []string{"window"}}, genai.RoleUser)
	body.Parts[0].FunctionResponse.ID = "call"
	ev := &session.Event{LLMResponse: model.LLMResponse{Content: body}}
	result, stop, err := run.newConnLoop().finishToolCalls(ctx, call, ev, s.confirmations.pending[0].batch)
	if stop || err != nil || result == nil || len(s.outputCh) != 1 {
		t.Fatalf("unexpected stop = %t, error type = %T, want an event and a tool result", stop, err)
	}
	(<-s.outputCh).Content.Parts[0].FunctionResponse.Response["seats"].([]string)[0] = "aisle"
	seats, _ := result.Parts[0].FunctionResponse.Response["seats"].([]string)
	if len(seats) != 1 || seats[0] != "window" {
		t.Error("editing the event changed the result awaiting transmission")
	}
}

func TestRunLiveConfirmationStaleNotification(t *testing.T) {
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	var ran atomic.Int32
	run := pendingLiveRun(t, &ran)
	s := run.sess
	defer func() { _ = s.Close() }()
	s.outputCh = make(chan *session.Event, 2)
	mixed := &genai.Content{Parts: []*genai.Part{
		{Text: "continue"}, nil, confirmationPart("unrelated", map[string]any{"confirmed": true}),
	}}
	rest, answers, err := splitLiveConfirmations(mixed)
	s.confirmations.accept(answers)
	if err != nil || rest == nil || len(rest.Parts) != 1 || rest.Parts[0].Text != "continue" {
		t.Fatalf("unmatched decision changed unrelated content, error type = %T", err)
	}
	if len(s.confirmations.ready) != 0 {
		t.Error("unmatched decision woke the live loop")
	}
	sendDecision(t, s, "prompt", true)
	// The server can cancel the call after Send has woken the live loop.
	s.confirmations.cancel([]string{"x"}, nil)
	result, stop, err := run.newConnLoop().resumeConfirmedTools(ctx)
	if result != nil || stop || err != nil || len(s.outputCh) != 0 || ran.Load() != 0 {
		t.Fatal("stale notification produced an event, tool execution or terminal result")
	}
}

func TestRunLiveConfirmationReadyAtClose(t *testing.T) {
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	var ran atomic.Int32
	// Both delivery and shutdown can be ready when pushEvent selects.
	// Exercise both choices without relying on the goroutine scheduler.
	for i := range 64 {
		run := pendingLiveRun(t, &ran)
		sendDecision(t, run.sess, "prompt", true)
		if i%2 == 1 {
			// The previous connection had already delivered the answer
			// when it dropped. Close now races the resumed connection.
			q := &run.sess.confirmations
			if len(q.decisions()) != 1 {
				t.Fatal("expected a decision before reconnect")
			}
			q.setConnected(false)
			q.setConnected(true)
		}
		run.sess.outputCh = make(chan *session.Event, 2)
		_ = run.sess.Close()
		_, stop, err := run.newConnLoop().resumeConfirmedTools(ctx)
		if ran.Load() != 0 || !stop || err != nil {
			t.Fatalf("closed session ran tool %d times, stop=%t, error type=%T", ran.Load(), stop, err)
		}
	}
}

func TestRunLiveConfirmationCanceledDuringDelivery(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		var ran atomic.Int32
		run := pendingLiveRun(t, &ran)
		// An earlier notification can still be queued after a cancellation.
		// Sending the next decision must not wait for the loop to drain it.
		run.sess.confirmations.notify()
		sendDecision(t, run.sess, "prompt", true)
		go func() {
			defer func() { _ = run.sess.Close() }()
			if _, _, err := run.newConnLoop().resumeConfirmedTools(ctx); err != nil {
				t.Errorf("resume error type = %T", err)
			}
		}()
		// The live loop has started yielding the decision. The consumer
		// has not read it yet, so the tool must still be cancelable.
		synctest.Wait()
		run.sess.confirmations.cancel([]string{"x"}, nil)
		for ev, err := range run.sess.recvIter() {
			if err != nil || ev.Author != "user" {
				t.Errorf("unexpected tool result after cancellation, error type = %T", err)
			}
		}
		if n := ran.Load(); n != 0 {
			t.Errorf("tool executions = %d, want 0 after cancellation during delivery", n)
		}
	})
}

type deferredLiveTool struct{ mockFunctionTool }

func (*deferredLiveTool) DefersResponse() bool { return true }

// LiveSession.Send can also carry results produced outside the live loop.
// History needs distinct IDs even when the peer repeats or omits them.
func TestRunLiveConfirmationDeferredReplies(t *testing.T) {
	const call = `{"toolCall":{"functionCalls":[{"name":"deferred","id":"reused"}]}}`
	const missing = `{"toolCall":{"functionCalls":[{"name":"deferred"}]}}`
	const external = `{"toolCall":{"functionCalls":[{"name":"defer_tool","id":"reused"}]}}`
	const unnamed = `{"toolCall":{"functionCalls":[{"name":"defer_tool"}]}}`
	client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
		for i, frame := range []string{call, call, missing, external, unnamed} {
			if !writeFrames(t, conn, frame) {
				return
			}
			expected := "reused"
			if frame == missing || frame == unnamed {
				expected = ""
			}
			replies := 1
			if i == 1 {
				replies = 2
			}
			for range replies {
				var msg genai.LiveClientMessage
				if err := conn.ReadJSON(&msg); err != nil {
					return
				}
				if msg.ToolResponse == nil || len(msg.ToolResponse.FunctionResponses) != 1 {
					t.Error("missing external response")
					return
				}
				fr := msg.ToolResponse.FunctionResponses[0]
				if fr.ID != expected || fr.Response["external"] != true {
					t.Errorf("reply %d did not use the server ID or payload", i)
				}
			}
		}
		// A later internal response already uses the server ID. Do not
		// filter it as a duplicate of the earlier external response.
		if !writeFrames(t, conn, `{"toolCall":{"functionCalls":[{"name":"lookup","id":"reused"}]}}`) || !awaitFunctionResponse(conn) {
			return
		}
		if writeFrames(t, conn, serverContentThanks) {
			blockUntilClientCloses(conn)
		}
	})
	deferred := &longRunningMockTool{mockFunctionTool{name: "deferred"}}
	seen := make(map[string]bool)
	externalTool := &deferredLiveTool{mockFunctionTool{name: "defer_tool"}}
	runLiveConfirmations(t, client, []tool.Tool{deferred, externalTool, okTool("lookup")}, func(sess agent.LiveSession, ev *session.Event) {
		for fc := range ev.LLMResponse.FunctionCalls() {
			if fc.Name == "lookup" {
				continue
			}
			id := fc.ID
			if fc.Name == "deferred" && (len(ev.LongRunningToolIDs) != 1 || ev.LongRunningToolIDs[0] != id) ||
				fc.Name == "defer_tool" && len(ev.LongRunningToolIDs) != 0 {
				t.Fatal("unexpected long-running IDs on a deferred call")
			}
			if id == "" || seen[id] {
				t.Fatal("expected a distinct call ID")
			}
			seen[id] = true
			reply := func(more bool) {
				content := genai.NewContentFromFunctionResponse(fc.Name, map[string]any{"external": true}, genai.RoleUser)
				fr := content.Parts[0].FunctionResponse
				fr.ID = id
				if more {
					fr.WillContinue = new(true)
				}
				if err := sess.Send(agent.LiveRequest{Content: content}); err != nil {
					t.Fatal(err)
				}
				if fr.ID != id {
					t.Error("Send mutated caller's content")
				}
			}
			if len(seen) == 2 {
				reply(true)
			}
			reply(false)
			if len(seen) == 2 {
				reply(false) // a duplicate final result must not reach the next call
			}
		}
	})
	if len(seen) != 5 {
		t.Fatalf("received %d deferred calls, want 5", len(seen))
	}
}

// A long-running tool can ask for confirmation after the client has
// already offered a result. Only calls that need no approval may use it.
func TestLiveDeferredReplyBeforePrompt(t *testing.T) {
	s := newLiveSessionImpl()
	defer func() { _ = s.Close() }()
	q := &s.confirmations
	batch := &liveToolBatch{
		wireIDs: map[string]string{"ask": "x", "plain": "y", "slow": "z"},
		active:  map[string]bool{"x": true, "y": true, "z": true},
	}
	offer := func(id string, more bool) {
		t.Helper()
		reply := genai.NewContentFromFunctionResponse("job", map[string]any{"id": id}, genai.RoleUser)
		fr := reply.Parts[0].FunctionResponse
		fr.ID = id
		fr.WillContinue = &more
		if got, _ := q.externalReply(reply, false); got != nil {
			t.Fatal("a result overtook dispatch or a previous fragment")
		}
	}
	for id := range batch.wireIDs {
		q.recordDeferred(batch, id, deferringTool{})
		offer(id, true)
	}
	q.finishDeferred("ask", true)
	q.finishDeferred("plain", false)
	offer("plain", false)
	if len(q.released) != 1 {
		t.Fatal("no notification for the ordinary call")
	}
	<-q.released
	replies := q.releasedReplies()
	if len(replies) != 2 {
		t.Fatalf("got %d replies, want just the two ordinary fragments", len(replies))
	}
	for i, r := range replies {
		got, completed := q.externalReply(r, true)
		if got == nil || got.Parts[0].FunctionResponse.ID != "y" || len(completed) != i {
			t.Error("ordinary fragments were rewritten or retired out of order")
		}
		q.sent(completed)
	}
	q.cancel([]string{"z"}, nil)
	if len(q.released) != 1 {
		t.Fatal("cancellation did not wake the writer to recheck queued replies")
	}
	if len(q.releasedReplies()) != 0 {
		t.Error("canceled call retained an early result")
	}
}

func TestLiveDeferredReplyMixedBatch(t *testing.T) {
	for _, prompt := range []bool{true, false} {
		s := newLiveSessionImpl()
		q := &s.confirmations
		batch := &liveToolBatch{
			wireIDs: map[string]string{"ready": "x", "new": "y"},
			active:  map[string]bool{"x": true, "y": true},
		}
		q.recordDeferred(batch, "ready", deferringTool{})
		q.recordDeferred(batch, "new", deferringTool{})
		prefix := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{ID: "ready", WillContinue: new(true)}},
		}}
		if got, _ := q.externalReply(prefix, false); got != nil {
			t.Fatal("first fragment escaped before dispatch")
		}
		seats := []any{"window"}
		available := map[string]bool{"window": true}
		payload := map[string]any{"seats": seats, "available": available}
		message := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{
				ID: "ready", WillContinue: new(true), Response: map[string]any{"result": payload},
			}},
			{FunctionResponse: &genai.FunctionResponse{ID: "new"}},
		}}
		if got, completed := q.externalReply(message, false); got != nil || len(completed) != 0 {
			t.Fatal("part of a mixed reply escaped before the new call returned")
		}
		// The caller can reuse the containers after Send returns.
		available["window"] = false
		seats[0] = "aisle"
		delete(payload, "seats")
		q.finishDeferred("ready", false)
		first := q.releasedReplies()
		if len(first) != 1 {
			t.Fatalf("released %d messages, want only the first fragment", len(first))
		}
		if got, done := q.externalReply(first[0], true); got == nil || got.Parts[0].FunctionResponse.ID != "x" || len(done) != 0 {
			t.Fatal("the mixed message blocked its own prefix")
		}
		if got, _ := q.externalReply(prefix, false); got != nil || len(q.releasedReplies()) != 0 {
			t.Fatal("a later reply overtook an earlier fragment in a mixed message")
		}
		q.finishDeferred("new", prompt)
		// The new call may already have been approved before the writer
		// runs. That must not revive a result offered before approval.
		if prompt {
			q.finishDeferred("new", false)
		}
		replies := q.releasedReplies()
		if len(replies) != 2 {
			t.Fatalf("got %d messages from two sends", len(replies))
		}
		got, completed := q.externalReply(replies[0], true)
		want := 2
		if prompt {
			want = 1
		}
		if got == nil || len(got.Parts) != want || len(completed) != want-1 ||
			got.Parts[0].FunctionResponse.ID != "x" || (!prompt && got.Parts[1].FunctionResponse.ID != "y") {
			t.Fatal("unexpected ID, order or number of replies after tool dispatch")
		}
		result, _ := got.Parts[0].FunctionResponse.Response["result"].(map[string]any)
		gotSeats, _ := result["seats"].([]any)
		gotAvailable, _ := result["available"].(map[string]bool)
		if len(gotSeats) != 1 || gotSeats[0] != "window" || !gotAvailable["window"] {
			t.Error("queued response changed when the caller reused its payload")
		}
		if got, done := q.externalReply(replies[1], true); got == nil || len(done) != 0 || got.Parts[0].FunctionResponse.ID != "x" {
			t.Error("lost the fragment after the mixed message")
		}
		last := genai.NewContentFromFunctionResponse("job", map[string]any{"done": true}, genai.RoleUser)
		last.Parts[0].FunctionResponse.ID = "ready"
		if got, done := q.externalReply(last, false); got == nil || !done["ready"] || got.Parts[0].FunctionResponse.ID != "x" {
			t.Error("the drained queue blocked the final result for the first call")
		}
		if message.Parts[0].FunctionResponse.ID != "ready" || message.Parts[1].FunctionResponse.ID != "new" {
			t.Error("the original reply changed")
		}
		_ = s.Close()
	}
}

// A subsequent Send can approve the job. The earlier reply must already
// have been classified by that point, even if the writer was preempted.
func TestLiveDeferredReplyHandoff(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newLiveSessionImpl()
		defer func() { _ = s.Close() }()
		sent := make(chan error, 1)
		go func() {
			result := genai.NewContentFromFunctionResponse("job", map[string]any{"done": true}, genai.RoleUser)
			sent <- s.Send(agent.LiveRequest{Content: result})
		}()
		in := <-s.inputCh
		synctest.Wait()
		select {
		case err := <-sent:
			t.Fatalf("Send returned %v before the writer classified the reply", err)
		default:
		}
		in.accepted <- io.EOF
		if err := <-sent; !errors.Is(err, io.EOF) {
			t.Fatalf("Send returned %v, want io.EOF", err)
		}
	})
}

func TestLiveDeferredReplyRetry(t *testing.T) {
	s := newLiveSessionImpl()
	defer func() { _ = s.Close() }()
	batch := &liveToolBatch{wireIDs: map[string]string{"local": "server"}, active: map[string]bool{"server": true}}
	s.confirmations.recordDeferred(batch, "local", deferringTool{})
	s.confirmations.finishDeferred("local", false)
	req := agent.LiveRequest{Content: genai.NewContentFromFunctionResponse("job", map[string]any{"ok": true}, genai.RoleUser)}
	req.Content.Parts[0].FunctionResponse.ID = "local"

	// The current writer rejects input while draining a failed connection.
	s.writeErr = make(chan error, 1)
	s.writeErr <- io.ErrClosedPipe
	if err := s.Send(req); !errors.Is(err, io.ErrClosedPipe) {
		t.Fatalf("Send returned %T, want io.ErrClosedPipe", err)
	}
	// The resumed writer still needs the original mapping for the retry.
	got, _ := s.confirmations.externalReply(req.Content, false)
	if got == nil || got.Parts[0].FunctionResponse.ID != "server" {
		t.Fatal("failed Send consumed the pending result")
	}

	// The writer can also accept the input and then fail in SendContent.
	// Exercise both pumps against an already closed SDK connection.
	client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) { blockUntilClientCloses(conn) })
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	defer time.AfterFunc(3*time.Second, cancel).Stop()
	raw, err := client.Live.Connect(ctx, "gemini-live", &genai.LiveConnectConfig{})
	if err != nil {
		t.Fatal(err)
	}
	c := (&liveRun{sess: s}).newConnLoop()
	c.conn = googlellm.NewLiveConnection(raw, "gemini-live")
	if err := c.conn.Close(); err != nil {
		t.Fatal(err)
	}
	c.receiveFromServer(ctx, ctx)
	if c.readErr.err == nil || !s.confirmations.paused {
		t.Fatal("read error did not pause pending decisions")
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		c.sendToServer(ctx, ctx)
	}()
	if err := s.Send(req); err != nil {
		t.Fatalf("input was not handed to the writer: %T", err)
	}
	select {
	case <-c.errCh:
	case <-ctx.Done():
		t.Fatal("missing write failure")
	}
	cancel()
	<-done
	if retry, _ := s.confirmations.externalReply(req.Content, false); retry == nil || retry.Parts[0].FunctionResponse.ID != "server" {
		t.Fatal("a failed write consumed the pending result")
	}
}

// A user can send multiple results, with other content, in one message.
// Unknown replies pass through. A completed call must not get a second result.
func TestLiveDeferredReplyLifetime(t *testing.T) {
	var q liveConfirmations
	calls := &liveToolBatch{
		wireIDs: map[string]string{"first": "a", "second": "b", "ordinary": "c", "same": "same"},
		active:  map[string]bool{"a": true, "b": true, "c": true, "same": true},
	}
	q.recordDeferred(calls, "first", deferringTool{})
	q.recordDeferred(calls, "second", &longRunningMockTool{})
	q.recordDeferred(calls, "ordinary", &mockFunctionTool{})
	q.recordDeferred(calls, "unknown", nil)
	q.recordDeferred(calls, "same", deferringTool{})
	for id := range calls.wireIDs {
		q.finishDeferred(id, false)
	}
	response := func(id string) *genai.Part {
		return &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id}}
	}
	parts := []*genai.Part{nil, {Text: "context"}, response("ordinary"), response("first"), response("second"), response("first"), response("unknown")}
	parts[3].FunctionResponse.WillContinue = new(false)
	msg := &genai.Content{Parts: parts}
	got, completed := q.externalReply(msg, false)
	if len(got.Parts) != 5 || got.Parts[0].Text != "context" || got.Parts[1].FunctionResponse.ID != "ordinary" ||
		got.Parts[2].FunctionResponse.ID != "a" || got.Parts[3].FunctionResponse.ID != "b" || got.Parts[4].FunctionResponse.ID != "unknown" {
		t.Error("mixed results did not retain the expected call IDs")
	}
	if parts[3].FunctionResponse.ID != "first" || parts[4].FunctionResponse.ID != "second" {
		t.Error("original response IDs changed")
	}
	// A failed write must not retire either ID. The writer can retry
	// both, but only within the same resumed session.
	if retry, _ := q.externalReply(msg, false); retry == nil || len(retry.Parts) != 5 || len(completed) != 2 {
		t.Fatal("resolving IDs consumed a result before the write succeeded")
	}
	q.sent(completed)
	if got, _ := q.externalReply(msg, false); len(got.Parts) != 3 || got.Parts[1].FunctionResponse.ID != "ordinary" || got.Parts[2].FunctionResponse.ID != "unknown" {
		t.Error("a duplicate result was sent")
	}
	other := &genai.Content{Parts: []*genai.Part{response("same")}}
	if got, _ := q.externalReply(other, false); got == nil {
		t.Error("sending one response retired a different call")
	}
	q.clear()
	if got, _ := q.externalReply(other, false); got != nil {
		t.Error("a new server session accepted an old reply")
	}
}

// Cancel can arrive before the queued call is processed, or after work starts.
// Rejecting a prompt also retires the call, but approval keeps the mapping.
func TestLiveDeferredReplyCancellation(t *testing.T) {
	batch := &liveToolBatch{
		wireIDs: map[string]string{"x": "x", "denied": "y", "accepted": "z", "queued": "x"},
		active:  map[string]bool{"x": true, "y": true, "z": true},
	}
	var q liveConfirmations
	for _, id := range []string{"x", "denied", "accepted"} {
		q.recordDeferred(batch, id, deferringTool{})
	}
	q.cancel([]string{"x"}, map[*liveToolBatch]bool{batch: true})
	q.recordDeferred(batch, "queued", deferringTool{})
	q.finishDeferred("queued", false)
	q.finishDeferred("denied", true)
	q.finishDeferred("accepted", true)
	q.pending = []liveConfirmation{
		{batch: batch, id: "deny", call: genai.FunctionCall{ID: "denied"}},
		{batch: batch, id: "approve", call: genai.FunctionCall{ID: "accepted"}},
	}
	before := &genai.Content{Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: "accepted"}}}}
	if got, _ := q.externalReply(before, false); got != nil {
		t.Error("forwarded a result for a call still awaiting confirmation")
	}
	_, answers, err := splitLiveConfirmations(&genai.Content{Parts: []*genai.Part{
		confirmationPart("deny", map[string]any{"confirmed": false}),
		confirmationPart("approve", map[string]any{"confirmed": true}),
	}})
	if err != nil {
		t.Fatal(err)
	}
	q.accept(answers)
	// An approved handler can ask another question. Keep the reply
	// provisional until we know that it has finished.
	if got, _ := q.externalReply(before, false); got != nil {
		t.Error("an early reply overtook the approved handler")
	}
	q.decisions()
	q.take(make(map[*liveToolBatch]bool))
	q.finishDeferred("denied", false)
	q.finishDeferred("accepted", false)
	if replies := q.releasedReplies(); len(replies) != 1 || replies[0].Parts[0].FunctionResponse.ID != "accepted" {
		t.Error("approved call lost its early reply")
	}
	// The peer now reuses the first call's ID. Only the new result can use x.
	next := &liveToolBatch{wireIDs: map[string]string{"current": "x"}, active: map[string]bool{"x": true}}
	q.recordDeferred(next, "current", deferringTool{})
	q.finishDeferred("current", false)
	input := &genai.Content{}
	for _, id := range []string{"x", "queued", "denied", "accepted", "current"} {
		input.Parts = append(input.Parts, &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id}})
	}
	got, _ := q.externalReply(input, false)
	if got == nil || len(got.Parts) != 2 || got.Parts[0].FunctionResponse.ID != "z" || got.Parts[1].FunctionResponse.ID != "x" {
		t.Error("expected only the approved and replacement calls to receive results")
	}
}

// A deferred nil result in a non-live run still takes the ordinary path.
func TestLiveDeferredReplyOrdinaryRun(t *testing.T) {
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	var requested bool
	job := &longRunningMockTool{mockFunctionTool{name: "job", runFunc: func(ctx agent.Context, _ map[string]any) (map[string]any, error) {
		requested = true
		return nil, ctx.RequestConfirmation("proceed", nil)
	}}}
	content := genai.NewContentFromFunctionCall("job", nil, genai.RoleModel)
	content.Parts[0].FunctionCall.ID = "x"
	ev, err := (&Flow{}).handleFunctionCalls(ctx, map[string]tool.Tool{"job": job}, &model.LLMResponse{Content: content}, nil)
	if !requested || err != nil || ev != nil {
		t.Fatalf("unexpected non-live result, called = %t, event = %t, error type = %T", requested, ev != nil, err)
	}
}

// A worker may finish before the app reads the initial resource ID.
// Both results must reach the model, in that order.
func TestRunLiveConfirmationEarlyCompletion(t *testing.T) {
	for _, mode := range []string{"separate", "premature", "together"} {
		t.Run(mode, func(t *testing.T) {
			job, err := functiontool.New(functiontool.Config{Name: "job", RequireConfirmation: true, IsLongRunning: true},
				func(agent.Context, struct{}) (map[string]any, error) {
					return map[string]any{"ticket": true}, nil
				})
			if err != nil {
				t.Fatal(err)
			}
			client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
				if !writeFrames(t, conn, `{"toolCall":{"functionCalls":[{"name":"job","id":"x"}]}}`) {
					return
				}
				for _, key := range []string{"ticket", "complete"} {
					var msg genai.LiveClientMessage
					if err := conn.ReadJSON(&msg); err != nil {
						return
					}
					if msg.ToolResponse == nil || len(msg.ToolResponse.FunctionResponses) != 1 {
						t.Error("missing long-running result")
						return
					}
					if fr := msg.ToolResponse.FunctionResponses[0]; fr.ID != "x" || fr.Response[key] != true {
						t.Errorf("missing or out of order %s response", key)
					}
				}
				if writeFrames(t, conn, serverContentThanks) {
					blockUntilClientCloses(conn)
				}
			})
			runLiveConfirmations(t, client, []tool.Tool{job}, func(s agent.LiveSession, ev *session.Event) {
				for fc := range ev.LLMResponse.FunctionCalls() {
					if fc.Name != toolconfirmation.FunctionCallName {
						continue
					}
					if mode == "premature" {
						early := genai.NewContentFromFunctionResponse("job", map[string]any{"stale": true}, genai.RoleUser)
						early.Parts[0].FunctionResponse.ID = "x"
						if err := s.Send(agent.LiveRequest{Content: early}); err != nil {
							t.Fatal(err)
						}
					}
					result := genai.NewContentFromFunctionResponse("job", map[string]any{"complete": true}, genai.RoleUser)
					result.Parts[0].FunctionResponse.ID = "x"
					if mode == "together" {
						approval := confirmationPart(fc.ID, map[string]any{"confirmed": true})
						result.Parts = append(result.Parts, approval)
					} else {
						sendDecision(t, s, fc.ID, true)
					}
					if err := s.Send(agent.LiveRequest{Content: result}); err != nil {
						t.Fatal(err)
					}
				}
			})
		})
	}
}

func TestRunLiveConfirmationFollowUp(t *testing.T) {
	for _, tc := range []struct {
		name      string
		cancel    bool
		long      bool
		wantCalls int32
	}{
		{name: "finish speech before asking for a seat", wantCalls: 2},
		{name: "long-running tool with no placeholder", long: true, wantCalls: 2},
		{name: "server cancels before the follow-up", cancel: true, wantCalls: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			started, canceled := make(chan struct{}), make(chan struct{})
			var attempts atomic.Int32
			reserve, err := functiontool.New(functiontool.Config{Name: "reserve", RequireConfirmation: true, IsLongRunning: tc.long},
				func(ctx agent.Context, _ struct{}) (map[string]any, error) {
					if attempts.Add(1) > 1 {
						if ctx.ToolConfirmation().Payload != "A" {
							t.Error("missing seat selection on the second approval")
						}
						return map[string]any{"ok": true}, nil
					}
					if tc.cancel {
						close(started)
						select {
						case <-canceled:
						case <-ctx.Done():
							return nil, ctx.Err()
						}
					}
					if tc.long {
						return nil, ctx.RequestConfirmation("select a seat", nil)
					}
					return map[string]any{"pending": true}, ctx.RequestConfirmation("select a seat", nil)
				})
			if err != nil {
				t.Fatal(err)
			}

			client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
				if !writeFrames(t, conn, `{"toolCall":{"functionCalls":[{"id":"x","name":"reserve"}]}}`,
					`{"serverContent":{"inputTranscription":{"text":"yes"}}}`) {
					return
				}
				if tc.cancel {
					select {
					case <-started:
					case <-t.Context().Done():
						return
					}
					// Release the tool only after the reader has consumed the cancellation.
					conn.SetPongHandler(func(string) error {
						close(canceled)
						return nil
					})
					if !writeFrames(t, conn, `{"toolCallCancellation":{"ids":["x"]}}`) ||
						conn.WriteControl(websocket.PingMessage, nil, time.Now().Add(time.Second)) != nil {
						return
					}
				} else {
					var msg genai.LiveClientMessage
					if err := conn.ReadJSON(&msg); err != nil {
						return
					}
					if msg.ToolResponse == nil || len(msg.ToolResponse.FunctionResponses) != 1 || msg.ToolResponse.FunctionResponses[0].Response["ok"] != true {
						t.Error("expected only the approved result after choosing a seat")
					}
				}
				if writeFrames(t, conn, serverContentThanks) {
					blockUntilClientCloses(conn)
				}
			})

			var first string
			var prompts int32
			var finished bool
			runLiveConfirmations(t, client, []tool.Tool{reserve}, func(sess agent.LiveSession, ev *session.Event) {
				if tr := ev.InputTranscription; tr != nil {
					if ev.Partial {
						sendDecision(t, sess, first, true)
					} else {
						finished = tr.Finished && tr.Text == "yes"
					}
				}
				for fc := range ev.LLMResponse.FunctionCalls() {
					if tc.long && fc.Name == "reserve" {
						early := genai.NewContentFromFunctionResponse("reserve", map[string]any{"early": true}, genai.RoleUser)
						early.Parts[0].FunctionResponse.ID = fc.ID
						if err := sess.Send(agent.LiveRequest{Content: early}); err != nil {
							t.Fatal(err)
						}
					}
					if fc.Name != toolconfirmation.FunctionCallName {
						continue
					}
					prompts++
					if prompts == 1 {
						first = fc.ID
						continue
					}
					if !tc.cancel && !finished {
						t.Error("follow-up prompt arrived before the final input transcript")
					}
					part := confirmationPart(fc.ID, map[string]any{"confirmed": true, "payload": "A"})
					answer := genai.NewContentFromParts([]*genai.Part{part}, genai.RoleUser)
					if err := sess.Send(agent.LiveRequest{Content: answer}); err != nil {
						t.Fatal(err)
					}
				}
			})
			if n := attempts.Load(); prompts != tc.wantCalls || n != tc.wantCalls {
				t.Errorf("prompts = %d, handler calls = %d, want %d each", prompts, n, tc.wantCalls)
			}
		})
	}
}

// Disconnecting while the runner stores an answer must not execute the tool
// on the dead socket. A resumed session already has the decision in history.
func TestRunLiveConfirmationDisconnectDuringDelivery(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := newLiveInvocationContext(t)
		defer cancel()
		var ran atomic.Int32
		run := pendingLiveRun(t, &ran)
		s := run.sess
		defer func() { _ = s.Close() }()
		s.confirmations.setConnected(false)
		sendDecision(t, s, "prompt", true)
		<-s.confirmations.ready
		if len(s.confirmations.decisions()) != 0 {
			t.Fatal("delivered a decision while disconnected")
		}
		s.confirmations.setConnected(true)
		<-s.confirmations.ready
		done := make(chan struct{})
		go func() {
			defer close(done)
			if reply, stop, err := run.newConnLoop().resumeConfirmedTools(ctx); reply != nil || stop || err != nil {
				t.Error("disconnected socket consumed the approval")
			}
		}()
		synctest.Wait()
		s.confirmations.setConnected(false)
		if ev := <-s.outputCh; ev.Author != "user" {
			t.Fatal("expected a user decision")
		}
		synctest.Wait()
		if ran.Load() != 0 || len(s.confirmations.pending) != 1 {
			t.Fatal("decision did not survive the disconnect")
		}
		<-done
		s.outputCh = make(chan *session.Event, 2)
		s.confirmations.setConnected(true)
		if len(s.confirmations.ready) != 1 {
			t.Fatal("resuming the connection did not wake the loop")
		}
		reply, stop, err := run.newConnLoop().resumeConfirmedTools(ctx)
		if err != nil || stop || reply == nil || len(reply.Parts) != 1 || reply.Parts[0].FunctionResponse.ID != "x" ||
			ran.Load() != 1 || len(s.outputCh) != 1 || (<-s.outputCh).Author == "user" {
			t.Error("want one tool result without recording a second decision")
		}
	})
}

// A connection can close while the caller is reading the approval prompt.
// Consume earlier frames in order, but never spend a decision on that socket.
func TestRunLiveConfirmationWhileDraining(t *testing.T) {
	for _, mode := range []string{"fresh", "resumed"} {
		t.Run(mode, func(t *testing.T) {
			client, _ := startFakeLiveServer(t, func(n int, conn *websocket.Conn) {
				if n == 1 {
					if mode == "resumed" && !writeFrames(t, conn, `{"sessionResumptionUpdate":{"newHandle":"h","resumable":true}}`) {
						return
					}
					if !writeFrames(t, conn, `{"toolCall":{"functionCalls":[{"name":"reserve","id":"x"}]}}`) {
						return
					}
					for range 8 {
						if !writeFrames(t, conn, serverContentPong) {
							return
						}
					}
					closeMsg := websocket.FormatCloseMessage(websocket.ClosePolicyViolation, "")
					if err := conn.WriteControl(websocket.CloseMessage, closeMsg, time.Now().Add(time.Second)); err != nil {
						t.Errorf("close failed: %T", err)
						return
					}
					blockUntilClientCloses(conn)
					return
				}
				if mode == "resumed" && !awaitFunctionResponse(conn) {
					return
				}
				if writeFrames(t, conn, serverContentThanks) {
					blockUntilClientCloses(conn)
				}
			})
			var ran atomic.Int32
			var prompts, decisions, frames int
			runLiveConfirmations(t, client, []tool.Tool{reservationTool(t, &ran)}, func(s agent.LiveSession, ev *session.Event) {
				if ev.Author == "user" {
					decisions++
					if frames != 8 {
						t.Error("decision overtook previously received frames")
					}
				}
				if ev.TurnComplete {
					frames++
				}
				for _, id := range ev.LongRunningToolIDs {
					prompts++
					// The SDK acknowledges a close frame before Receive returns.
					// Wait for the reader to observe it, while this caller still
					// holds the prompt and prevents the next dial.
					q := &s.(*liveSessionImpl).confirmations
					deadline := time.Now().Add(2 * time.Second)
					for {
						q.mu.Lock()
						paused := q.paused
						q.mu.Unlock()
						if paused {
							break
						}
						if time.Now().After(deadline) {
							t.Fatal("reader did not report the disconnect")
						}
						time.Sleep(time.Millisecond)
					}
					sendDecision(t, s, id, true)
				}
			})
			want := 0
			if mode == "resumed" {
				want = 1
			}
			if prompts != 1 || frames != 8 || decisions != want || int(ran.Load()) != want {
				t.Fatalf("prompts = %d, frames = %d, decisions = %d, executions = %d", prompts, frames, decisions, ran.Load())
			}
		})
	}
}

// The model-facing history strips client-style IDs. The stored events still
// use those IDs to pair each call with the decision and result that follow it.
func TestRunLiveConfirmationStoredID(t *testing.T) {
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()
	defer time.AfterFunc(3*time.Second, cancel).Stop()
	svc := session.InMemoryService()
	created, err := svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "user"})
	if err != nil {
		t.Fatal(err)
	}
	old := session.NewEvent(ctx, "earlier")
	old.Author = ctx.Agent().Name()
	old.Content = genai.NewContentFromFunctionCall("reserve", nil, genai.RoleModel)
	old.Content.Parts[0].FunctionCall.ID = "adk-original"
	if err := svc.AppendEvent(ctx, created.Session, old); err != nil {
		t.Fatal(err)
	}
	ctx = icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{Agent: ctx.Agent(), Session: created.Session})
	client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
		if writeFrames(t, conn, `{"toolCall":{"functionCalls":[{"id":"adk-original","name":"reserve"}]}}`) {
			blockUntilClientCloses(conn)
		}
	})
	var ran atomic.Int32
	f := &Flow{Model: &fakeLiveModel{client: client}, RequestProcessors: liveOnlyProcessors, Tools: []tool.Tool{reservationTool(t, &ran)}}
	s, events, err := f.RunLive(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = s.Close() }()
	for ev, err := range events {
		if err != nil {
			t.Fatal(err)
		}
		for fc := range ev.LLMResponse.FunctionCalls() {
			if fc.Name == toolconfirmation.FunctionCallName {
				call, err := toolconfirmation.OriginalCallFrom(fc)
				if err != nil || call.ID == "" || call.ID == "adk-original" {
					t.Fatal("reopened session reused a previous call ID")
				}
				return
			}
		}
	}
	t.Fatal("no approval prompt")
}
