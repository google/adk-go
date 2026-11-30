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
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

type responseProcessor = func(agent.InvocationContext, *model.LLMRequest, *model.LLMResponse) iter.Seq2[*session.Event, error]

// noteProcessor emits one event with the text note and rewrites the text of
// the response's first part to "rewritten".
func noteProcessor(note string) responseProcessor {
	return func(ctx agent.InvocationContext, _ *model.LLMRequest, resp *model.LLMResponse) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			if resp.Content == nil || len(resp.Content.Parts) == 0 {
				return
			}
			resp.Content.Parts[0].Text = "rewritten"
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Author = "processor"
			ev.Content = genai.NewContentFromText(note, genai.RoleModel)
			yield(ev, nil)
		}
	}
}

func answerModel(calls *int) model.LLM {
	return &mockModelForTest{
		name: "answer-model",
		generateContent: func(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
			return func(yield func(*model.LLMResponse, error) bool) {
				*calls++
				yield(&model.LLMResponse{
					Content:      genai.NewContentFromText("answer", genai.RoleModel),
					FinishReason: genai.FinishReasonStop,
				}, nil)
			}
		},
	}
}

func runFlowForTest(t *testing.T, f *Flow) ([]string, error) {
	t.Helper()
	ctx := icontext.NewInvocationContext(
		runconfig.ToContext(t.Context(), &runconfig.RunConfig{}),
		icontext.InvocationContextParams{
			InvocationID: "inv_1",
			Agent:        &mockAgent{name: "agent_1"},
		},
	)
	var got []string
	for ev, err := range f.Run(ctx) {
		if err != nil {
			return got, err
		}
		for _, p := range ev.Content.Parts {
			got = append(got, ev.Author+": "+p.Text)
		}
		if len(got) > 10 {
			t.Fatalf("Run() yielded more than 10 parts: %v", got)
		}
	}
	return got, nil
}

func TestRunOneStep_ResponseProcessorEventsPrecedeModelEvent(t *testing.T) {
	calls := 0
	f := &Flow{
		Model:              answerModel(&calls),
		ResponseProcessors: []responseProcessor{noteProcessor("first"), noteProcessor("second")},
	}

	got, err := runFlowForTest(t, f)
	if err != nil {
		t.Fatalf("Run() error = %v", err)
	}
	want := []string{"processor: first", "processor: second", "agent_1: rewritten"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Run() event texts mismatch (-want +got):\n%s", diff)
	}
	if calls != 1 {
		t.Errorf("model called %d times, want 1", calls)
	}
}

func TestRunOneStep_ResponseProcessorErrorEndsStep(t *testing.T) {
	errProcessor := errors.New("processor failed")
	failing := func(agent.InvocationContext, *model.LLMRequest, *model.LLMResponse) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) { yield(nil, errProcessor) }
	}
	calls := 0
	laterRan := false
	later := func(agent.InvocationContext, *model.LLMRequest, *model.LLMResponse) iter.Seq2[*session.Event, error] {
		return func(func(*session.Event, error) bool) { laterRan = true }
	}
	f := &Flow{
		Model:              answerModel(&calls),
		ResponseProcessors: []responseProcessor{noteProcessor("before"), failing, later},
	}

	got, err := runFlowForTest(t, f)

	if !errors.Is(err, errProcessor) {
		t.Fatalf("Run() error = %v, want %v", err, errProcessor)
	}
	if diff := cmp.Diff([]string{"processor: before"}, got); diff != "" {
		t.Errorf("Run() event texts before the error mismatch (-want +got):\n%s", diff)
	}
	if laterRan {
		t.Error("processor after the failing one ran, want it skipped")
	}
}

func TestRunLive_ResponseProcessorEventsPrecedeLiveEvent(t *testing.T) {
	const textTurn = `{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"live"}]},"turnComplete":true}}`
	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(textTurn)); err != nil {
			t.Errorf("writing text message failed: %v", err)
			return
		}
		blockUntilClientCloses(conn)
	})
	f := &Flow{
		Model:              &fakeLiveModel{client: client},
		RequestProcessors:  []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		ResponseProcessors: []responseProcessor{noteProcessor("note")},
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

	// Collect texts up to and including the live event itself, which is the
	// one the agent authors.
	var got []string
	for done := false; !done; {
		ev, err, ok := next()
		if !ok {
			t.Fatalf("iterator ended after %v, before the live event", got)
		}
		if err != nil {
			t.Fatalf("RunLive yielded an error: %v", err)
		}
		if ev == nil || ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			got = append(got, ev.Author+": "+p.Text)
		}
		done = ev.Author == "test-live-agent"
	}
	want := []string{"processor: note", "test-live-agent: rewritten"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("RunLive event texts mismatch (-want +got):\n%s", diff)
	}
}

func TestRunLive_ResponseProcessorClearsContentSkipsEmptyEvent(t *testing.T) {
	const firstTurn = `{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"consume"}]}}}`
	const secondTurn = `{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"done"}]},"turnComplete":true}}`
	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(firstTurn)); err != nil {
			t.Errorf("writing first turn failed: %v", err)
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(secondTurn)); err != nil {
			t.Errorf("writing second turn failed: %v", err)
			return
		}
		blockUntilClientCloses(conn)
	})
	consumer := func(ctx agent.InvocationContext, _ *model.LLMRequest, resp *model.LLMResponse) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			if resp.Content == nil || len(resp.Content.Parts) == 0 || resp.Content.Parts[0].Text != "consume" {
				return
			}
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Author = "processor"
			ev.Content = genai.NewContentFromText("replaced", genai.RoleModel)
			if !yield(ev, nil) {
				return
			}
			resp.Content = nil
		}
	}
	f := &Flow{
		Model:              &fakeLiveModel{client: client},
		RequestProcessors:  []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		ResponseProcessors: []responseProcessor{consumer},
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

	var got []string
	for done := false; !done; {
		ev, err, ok := next()
		if !ok {
			t.Fatalf("iterator ended after %v, before the final live event", got)
		}
		if err != nil {
			t.Fatalf("RunLive yielded an error: %v", err)
		}
		if ev == nil || ev.Content == nil {
			got = append(got, "<empty>")
			continue
		}
		for _, p := range ev.Content.Parts {
			got = append(got, ev.Author+": "+p.Text)
		}
		done = ev.TurnComplete
	}
	want := []string{"processor: replaced", "test-live-agent: done"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("RunLive events mismatch (-want +got):\n%s", diff)
	}
}

func TestRunLive_ResponseProcessorClearsContentStillResetsReconnectBudget(t *testing.T) {
	const consumedTurn = `{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"consume"}]}}}`
	const finalTurn = `{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"final"}]},"turnComplete":true}}`
	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if connNum <= 2 {
			if err := conn.WriteMessage(websocket.TextMessage, []byte(consumedTurn)); err != nil {
				t.Errorf("conn %d write failed: %v", connNum, err)
				return
			}
			_ = conn.Close()
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(finalTurn)); err != nil {
			t.Errorf("conn %d write failed: %v", connNum, err)
			return
		}
		blockUntilClientCloses(conn)
	})
	consumer := func(ctx agent.InvocationContext, _ *model.LLMRequest, resp *model.LLMResponse) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			if resp.Content == nil || len(resp.Content.Parts) == 0 || resp.Content.Parts[0].Text != "consume" {
				return
			}
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Author = "processor"
			ev.Content = genai.NewContentFromText("handled", genai.RoleModel)
			if !yield(ev, nil) {
				return
			}
			resp.Content = nil
		}
	}
	f := &Flow{
		Model:              &fakeLiveModel{client: client},
		RequestProcessors:  []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		ResponseProcessors: []responseProcessor{consumer},
		reconnect:          testLiveReconnectPolicy(1, 5),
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

	var got []string
	for done := false; !done; {
		ev, err, ok := next()
		if !ok {
			t.Fatalf("iterator ended after %v, before the final live event", got)
		}
		if err != nil {
			t.Fatalf("RunLive yielded an error after %v: %v", got, err)
		}
		if ev == nil || ev.Content == nil {
			got = append(got, "<empty>")
			continue
		}
		for _, p := range ev.Content.Parts {
			got = append(got, ev.Author+": "+p.Text)
		}
		done = ev.TurnComplete
	}
	want := []string{"processor: handled", "processor: handled", "test-live-agent: final"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("RunLive events across reconnects mismatch (-want +got):\n%s", diff)
	}
}

func TestRunLive_ResponseProcessorRunsOnEmptyLiveResponse(t *testing.T) {
	const emptyFrame = `{"serverContent":{}}`
	const finalTurn = `{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"done"}]},"turnComplete":true}}`
	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(emptyFrame)); err != nil {
			t.Errorf("writing empty frame failed: %v", err)
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(finalTurn)); err != nil {
			t.Errorf("writing final turn failed: %v", err)
			return
		}
		blockUntilClientCloses(conn)
	})
	emitted := false
	emptyObserver := func(ctx agent.InvocationContext, _ *model.LLMRequest, resp *model.LLMResponse) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			if emitted || !isEmptyLiveResponse(resp) {
				return
			}
			emitted = true
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Author = "processor"
			ev.Content = genai.NewContentFromText("saw-empty", genai.RoleModel)
			yield(ev, nil)
		}
	}
	f := &Flow{
		Model:              &fakeLiveModel{client: client},
		RequestProcessors:  []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		ResponseProcessors: []responseProcessor{emptyObserver},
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

	var got []string
	for done := false; !done; {
		ev, err, ok := next()
		if !ok {
			t.Fatalf("iterator ended after %v, before the final live event", got)
		}
		if err != nil {
			t.Fatalf("RunLive yielded an error: %v", err)
		}
		if ev == nil || ev.Content == nil {
			got = append(got, "<empty>")
			continue
		}
		for _, p := range ev.Content.Parts {
			got = append(got, ev.Author+": "+p.Text)
		}
		done = ev.TurnComplete
	}
	want := []string{"processor: saw-empty", "test-live-agent: done"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("RunLive events mismatch (-want +got):\n%s", diff)
	}
}

func TestRunLive_ResponseProcessorErrorEndsSession(t *testing.T) {
	const textTurn = `{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"live"}]},"turnComplete":true}}`
	client, _ := startFakeLiveServer(t, func(connNum int, conn *websocket.Conn) {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(textTurn)); err != nil {
			t.Errorf("writing text message failed: %v", err)
			return
		}
		blockUntilClientCloses(conn)
	})
	errProcessor := errors.New("live processor failed")
	failing := func(_ agent.InvocationContext, _ *model.LLMRequest, resp *model.LLMResponse) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			if resp.Content == nil {
				return
			}
			yield(nil, errProcessor)
		}
	}
	laterRan := false
	later := func(_ agent.InvocationContext, _ *model.LLMRequest, resp *model.LLMResponse) iter.Seq2[*session.Event, error] {
		return func(func(*session.Event, error) bool) {
			if resp.Content != nil {
				laterRan = true
			}
		}
	}
	f := &Flow{
		Model:              &fakeLiveModel{client: client},
		RequestProcessors:  []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
		ResponseProcessors: []responseProcessor{noteProcessor("before"), failing, later},
	}
	ctx, cancel := newLiveInvocationContext(t)
	defer cancel()

	sess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	var got []string
	var gotErr error
	for ev, err := range seq {
		if err != nil {
			gotErr = err
			break
		}
		if ev != nil && ev.Content != nil {
			for _, p := range ev.Content.Parts {
				got = append(got, ev.Author+": "+p.Text)
			}
		}
	}
	if !errors.Is(gotErr, errProcessor) {
		t.Fatalf("RunLive error = %v, want %v", gotErr, errProcessor)
	}
	if diff := cmp.Diff([]string{"processor: before"}, got); diff != "" {
		t.Errorf("RunLive event texts before the error mismatch (-want +got):\n%s", diff)
	}
	if laterRan {
		t.Error("processor after the failing one ran, want it skipped")
	}
}
