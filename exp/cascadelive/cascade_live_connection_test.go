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

package cascadelive_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/exp/cascadelive"
	"google.golang.org/adk/v2/model"
)

type funcIngress func(ctx context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error]

func (f funcIngress) Transcribe(ctx context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
	return f(ctx, audio)
}

type funcEgress func(ctx context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error]

func (f funcEgress) Synthesize(ctx context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
	return f(ctx, text)
}

type funcLLM struct {
	name string
	fn   func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error]
}

func (*funcLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *funcLLM) Name() string { return m.name }

func (m *funcLLM) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return m.fn(ctx, req, stream)
}

func recvUntilTurnComplete(t *testing.T, ctx context.Context, conn model.LiveConnection) []*model.LLMResponse {
	t.Helper()
	var resps []*model.LLMResponse
	for {
		resp, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv() unexpected error before TurnComplete: %v (got %d responses)", err, len(resps))
		}
		resps = append(resps, resp)
		if resp.TurnComplete {
			return resps
		}
	}
}

func recvUntilPredicate(t *testing.T, ctx context.Context, conn model.LiveConnection, stop func(*model.LLMResponse) bool) []*model.LLMResponse {
	t.Helper()
	var resps []*model.LLMResponse
	for {
		resp, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv() unexpected error: %v (got %d responses)", err, len(resps))
		}
		resps = append(resps, resp)
		if stop(resp) {
			return resps
		}
	}
}

func describeContents(contents []*genai.Content) []string {
	out := make([]string, 0, len(contents))
	for _, c := range contents {
		if c == nil {
			out = append(out, "<nil>")
			continue
		}
		var parts []string
		for _, p := range c.Parts {
			switch {
			case p == nil:
				parts = append(parts, "<nil-part>")
			case p.FunctionCall != nil:
				parts = append(parts, "call:"+p.FunctionCall.Name)
			case p.FunctionResponse != nil:
				parts = append(parts, "resp:"+p.FunctionResponse.Name)
			case p.Thought:
				parts = append(parts, "thought:"+p.Text)
			default:
				parts = append(parts, "text:"+p.Text)
			}
		}
		out = append(out, fmt.Sprintf("%s[%s]", c.Role, strings.Join(parts, ",")))
	}
	return out
}

func TestCascadeLiveConnection_IngressSegmentsFilteringAndTranscriptions(t *testing.T) {
	t.Run("ActivityEnd closes active segment so next audio opens segment 2", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var (
			mu       sync.Mutex
			sessions int
			heard    []string
		)
		ingress := funcIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			mu.Lock()
			sessions++
			mu.Unlock()
			return func(yield func(cascadelive.IngressEvent, error) bool) {
				for blob := range audio {
					text := string(blob.Data)
					mu.Lock()
					heard = append(heard, text)
					mu.Unlock()
					if !yield(cascadelive.UserTurnFinished{Text: text}, nil) {
						return
					}
				}
			}
		})
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("ok", genai.RoleModel)}, nil)
				}
			},
		}
		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: ingress,
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("first")}); err != nil {
			t.Fatalf("SendRealtime(first) error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)

		if err := conn.SendRealtime(ctx, &genai.ActivityEnd{}); err != nil {
			t.Fatalf("SendRealtime(ActivityEnd) error = %v", err)
		}
		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("second")}); err != nil {
			t.Fatalf("SendRealtime(second) error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)

		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}

		mu.Lock()
		defer mu.Unlock()
		if sessions != 2 {
			t.Errorf("sttSessions = %d, want 2", sessions)
		}
		wantHeard := []string{"first", "second"}
		if !slices.Equal(heard, wantHeard) {
			t.Errorf("heard = %v, want %v", heard, wantHeard)
		}
	})

	t.Run("repeated idle AudioStreamEnd opens zero STT sessions", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var sessions atomic.Int32
		ingress := funcIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			sessions.Add(1)
			return func(yield func(cascadelive.IngressEvent, error) bool) {
				for blob := range audio {
					if !yield(cascadelive.UserTurnFinished{Text: string(blob.Data)}, nil) {
						return
					}
				}
			}
		})
		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   &stubLLM{name: "gemini-2.5-flash", reply: "ok"},
			Ingress: ingress,
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		if err := conn.SendAudioStreamEnd(ctx); err != nil {
			t.Fatalf("SendAudioStreamEnd(1) error = %v", err)
		}
		if err := conn.SendAudioStreamEnd(ctx); err != nil {
			t.Fatalf("SendAudioStreamEnd(2) error = %v", err)
		}
		if err := conn.SendRealtime(ctx, &genai.ActivityEnd{}); err != nil {
			t.Fatalf("SendRealtime(ActivityEnd) error = %v", err)
		}
		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("after")}); err != nil {
			t.Fatalf("SendRealtime(after) error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)
		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
		if got := sessions.Load(); got != 1 {
			t.Errorf("sttSessions = %d, want 1", got)
		}
	})

	t.Run("non-audio blobs dropped silently mid-segment without ending STT session", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var (
			mu       sync.Mutex
			sessions int
			heard    []string
			llmCalls atomic.Int32
		)
		ingress := funcIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			mu.Lock()
			sessions++
			mu.Unlock()
			return func(yield func(cascadelive.IngressEvent, error) bool) {
				for blob := range audio {
					text := string(blob.Data)
					mu.Lock()
					heard = append(heard, text)
					mu.Unlock()
					if !yield(cascadelive.UserTurnFinished{Text: text}, nil) {
						return
					}
				}
			}
		})
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				llmCalls.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("ack", genai.RoleModel)}, nil)
				}
			},
		}
		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: ingress,
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("first")}); err != nil {
			t.Fatalf("SendRealtime(first) error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)

		for _, drop := range []*genai.Blob{
			{MIMEType: "image/jpeg", Data: []byte("img")},
			{MIMEType: "video/mp4", Data: []byte("vid")},
			{MIMEType: "", Data: []byte("empty-mime")},
		} {
			if err := conn.SendRealtime(ctx, drop); err != nil {
				t.Fatalf("SendRealtime(%q) error = %v", drop.MIMEType, err)
			}
		}

		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("second")}); err != nil {
			t.Fatalf("SendRealtime(second) error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)
		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}

		mu.Lock()
		defer mu.Unlock()
		if sessions != 1 {
			t.Errorf("sttSessions = %d, want 1", sessions)
		}
		wantHeard := []string{"first", "second"}
		if !slices.Equal(heard, wantHeard) {
			t.Errorf("heard = %v, want %v", heard, wantHeard)
		}
		if got := llmCalls.Load(); got != 2 {
			t.Errorf("llmCalls = %d, want 2", got)
		}
	})

	t.Run("PartialTranscript, ActivityStart, UserSpeechStarted, and unsupported realtime input", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var llmCalls atomic.Int32
		ingress := funcIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			return func(yield func(cascadelive.IngressEvent, error) bool) {
				for range audio {
					if !yield(cascadelive.UserSpeechStarted{}, nil) {
						return
					}
					if !yield(cascadelive.PartialTranscript{Text: "what is"}, nil) {
						return
					}
					if !yield(cascadelive.PartialTranscript{Text: "what is the"}, nil) {
						return
					}
				}
			}
		})
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				llmCalls.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("never", genai.RoleModel)}, nil)
				}
			},
		}
		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: ingress,
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart) error = %v", err)
		}
		if err := conn.SendRealtime(ctx, 123); err == nil {
			t.Fatal("SendRealtime(123) error = nil, want non-nil")
		}
		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("speech")}); err != nil {
			t.Fatalf("SendRealtime(audio) error = %v", err)
		}

		r1, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv(1) error = %v", err)
		}
		r2, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv(2) error = %v", err)
		}

		if r1.InputTranscription == nil || r1.InputTranscription.Text != "what is" || r1.InputTranscription.Finished || !r1.Partial {
			t.Errorf("r1 = %+v, want {InputTranscription:{Text:\"what is\",Finished:false}, Partial:true}", r1)
		}
		if r2.InputTranscription == nil || r2.InputTranscription.Text != "what is the" || r2.InputTranscription.Finished || !r2.Partial {
			t.Errorf("r2 = %+v, want {InputTranscription:{Text:\"what is the\",Finished:false}, Partial:true}", r2)
		}
		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
		if got := llmCalls.Load(); got != 0 {
			t.Errorf("llmCalls = %d, want 0", got)
		}
	})
}

func TestCascadeLiveConnection_HistorySeedingMidTurnRerunAndDialContext(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	var (
		mu               sync.Mutex
		capturedHistory  [][]string
		activeLLM        atomic.Int32
		maxConcurrentLLM atomic.Int32
		callNum          atomic.Int32
	)
	turn1Entered := make(chan struct{})
	releaseTurn1 := make(chan struct{})

	llm := &funcLLM{
		name: "gemini-2.5-flash",
		fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
			cur := activeLLM.Add(1)
			for {
				prev := maxConcurrentLLM.Load()
				if cur <= prev || maxConcurrentLLM.CompareAndSwap(prev, cur) {
					break
				}
			}
			n := callNum.Add(1)
			mu.Lock()
			capturedHistory = append(capturedHistory, describeContents(req.Contents))
			mu.Unlock()

			return func(yield func(*model.LLMResponse, error) bool) {
				defer activeLLM.Add(-1)
				if n == 1 {
					close(turn1Entered)
					<-releaseTurn1
					yield(&model.LLMResponse{Content: genai.NewContentFromText("a1", genai.RoleModel)}, nil)
					return
				}
				if n == 2 {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("a2", genai.RoleModel)}, nil)
					return
				}
				yield(&model.LLMResponse{Content: genai.NewContentFromText("a3", genai.RoleModel)}, nil)
			}
		},
	}

	cascade, err := cascadelive.New(cascadelive.Config{
		Model:   llm,
		Ingress: &stubIngress{},
		Egress:  &stubEgress{},
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}

	// Derive dialCtx and cancel it right after Connect returns.
	dialCtx, dialCancel := context.WithCancel(ctx)
	conn, err := cascade.Connect(dialCtx, &model.LLMRequest{
		Contents: []*genai.Content{
			nil,
			genai.NewContentFromText("initial-ignored-after-send-history", genai.RoleUser),
		},
	})
	if err != nil {
		t.Fatalf("Connect() error = %v", err)
	}
	dialCancel()
	defer func() { _ = conn.Close() }()

	history := []*genai.Content{
		nil,
		genai.NewContentFromText("seed", genai.RoleUser),
		genai.NewContentFromText("seed-reply", genai.RoleModel),
	}
	if err := conn.SendHistory(ctx, history); err != nil {
		t.Fatalf("SendHistory() error = %v", err)
	}
	// Mutate caller slice to verify SendHistory cloned it.
	history[1] = genai.NewContentFromText("mutated", genai.RoleUser)

	// Connect seeding and SendHistory ending with a model turn must not start reasoning.
	if got := callNum.Load(); got != 0 {
		t.Fatalf("llmCalls after Connect and model-ending SendHistory = %d, want 0", got)
	}

	// Empty and nil non-partial SendContent must fail.
	if err := conn.SendContent(ctx, nil, false); err == nil {
		t.Error("SendContent(nil, false) error = nil, want non-nil")
	}
	if err := conn.SendContent(ctx, &genai.Content{}, false); err == nil {
		t.Error("SendContent(empty, false) error = nil, want non-nil")
	}

	// Partial SendContent must be ignored without triggering reasoning.
	if err := conn.SendContent(ctx, genai.NewContentFromText("partial-draft", genai.RoleUser), true); err != nil {
		t.Fatalf("SendContent(partial) error = %v", err)
	}
	if got := callNum.Load(); got != 0 {
		t.Fatalf("llmCalls after partial SendContent = %d, want 0", got)
	}

	// Trigger Turn 1, then send q2 mid-turn to exercise rerunRequested serialization.
	if err := conn.SendContent(ctx, genai.NewContentFromText("q1", genai.RoleUser), false); err != nil {
		t.Fatalf("SendContent(q1) error = %v", err)
	}
	select {
	case <-turn1Entered:
	case <-ctx.Done():
		t.Fatal("timed out waiting for Turn 1 to start")
	}

	if err := conn.SendContent(ctx, genai.NewContentFromText("q2", genai.RoleUser), false); err != nil {
		t.Fatalf("SendContent(q2) error = %v", err)
	}
	close(releaseTurn1)

	turn1Resps := recvUntilTurnComplete(t, ctx, conn)
	turn2Resps := recvUntilTurnComplete(t, ctx, conn)

	var turn1Final string
	for _, r := range turn1Resps {
		if r.OutputTranscription != nil && r.OutputTranscription.Finished {
			turn1Final = r.OutputTranscription.Text
		}
	}
	if turn1Final != "a1" {
		t.Errorf("Turn 1 final output transcription = %q, want %q", turn1Final, "a1")
	}
	var turn2Final string
	for _, r := range turn2Resps {
		if r.OutputTranscription != nil && r.OutputTranscription.Finished {
			turn2Final = r.OutputTranscription.Text
		}
	}
	if turn2Final != "a2" {
		t.Errorf("Turn 2 final output transcription = %q, want %q", turn2Final, "a2")
	}

	// Follow-up Turn 3 after Turn 2 completes verifies post-turn history order.
	if err := conn.SendContent(ctx, genai.NewContentFromText("q3", genai.RoleUser), false); err != nil {
		t.Fatalf("SendContent(q3) error = %v", err)
	}
	recvUntilTurnComplete(t, ctx, conn)

	if got := maxConcurrentLLM.Load(); got != 1 {
		t.Errorf("maxConcurrentLLM = %d, want 1", got)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(capturedHistory) != 3 {
		t.Fatalf("capturedHistory len = %d, want 3", len(capturedHistory))
	}
	wantTurn1 := []string{"user[text:seed]", "model[text:seed-reply]", "user[text:q1]"}
	if !slices.Equal(capturedHistory[0], wantTurn1) {
		t.Errorf("Turn 1 Contents = %v, want %v", capturedHistory[0], wantTurn1)
	}
	// q2 arrived while Turn 1 was in flight, so q2 was appended before Turn 1 recorded a1.
	wantTurn2 := []string{"user[text:seed]", "model[text:seed-reply]", "user[text:q1]", "user[text:q2]", "model[text:a1]"}
	if !slices.Equal(capturedHistory[1], wantTurn2) {
		t.Errorf("Turn 2 Contents = %v, want %v", capturedHistory[1], wantTurn2)
	}
	wantTurn3 := []string{"user[text:seed]", "model[text:seed-reply]", "user[text:q1]", "user[text:q2]", "model[text:a1]", "model[text:a2]", "user[text:q3]"}
	if !slices.Equal(capturedHistory[2], wantTurn3) {
		t.Errorf("Turn 3 Contents = %v, want %v", capturedHistory[2], wantTurn3)
	}
}

func TestCascadeLiveConnection_EarlyTTSStopEmptyChunksAndSilentEgress(t *testing.T) {
	t.Run("early-returning TTS closes LLM stream before TurnComplete", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var llmClosed atomic.Bool
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					defer llmClosed.Store(true)
					for _, chunk := range []string{"one ", "two ", "three"} {
						if !yield(&model.LLMResponse{
							Content: genai.NewContentFromText(chunk, genai.RoleModel),
							Partial: true,
						}, nil) {
							return
						}
					}
				}
			},
		}
		earlyEgress := funcEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
			return func(yield func(cascadelive.EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					yield(cascadelive.AgentSpokenOutput{Text: chunk}, nil)
					return // stop after the first chunk
				}
			}
		})

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: &stubIngress{},
			Egress:  earlyEgress,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("go", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent() error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)
		if !llmClosed.Load() {
			t.Fatal("llm stream was not closed before TurnComplete was emitted")
		}
	})

	t.Run("streamed dedup, thoughts excluded, and empty chunks do not set streamed", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var (
			mu          sync.Mutex
			synthesized []string
			turn        atomic.Int32
		)
		recordingEgress := funcEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
			return func(yield func(cascadelive.EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					mu.Lock()
					synthesized = append(synthesized, chunk)
					mu.Unlock()
					if !yield(cascadelive.AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
				}
			}
		})
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				n := turn.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					if n == 1 {
						// Empty, nil, and thought-only partial frames must not set streamed.
						if !yield(&model.LLMResponse{Content: nil, Partial: true}, nil) {
							return
						}
						if !yield(&model.LLMResponse{
							Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{Text: ""}}},
							Partial: true,
						}, nil) {
							return
						}
						if !yield(&model.LLMResponse{
							Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "hidden", Thought: true}}},
							Partial: true,
						}, nil) {
							return
						}
						yield(&model.LLMResponse{
							Content: genai.NewContentFromText("Answer.", genai.RoleModel),
							Partial: false,
						}, nil)
						return
					}
					// Turn 2: streamed fragments + thought + non-partial aggregate repeat.
					if !yield(&model.LLMResponse{
						Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "plan", Thought: true}, {Text: "Hello "}}},
						Partial: true,
					}, nil) {
						return
					}
					if !yield(&model.LLMResponse{
						Content: genai.NewContentFromText("world.", genai.RoleModel),
						Partial: true,
					}, nil) {
						return
					}
					yield(&model.LLMResponse{
						Content: genai.NewContentFromText("Hello world.", genai.RoleModel),
						Partial: false,
					}, nil)
				}
			},
		}

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: &stubIngress{},
			Egress:  recordingEgress,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("t1", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(t1) error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)

		if err := conn.SendContent(ctx, genai.NewContentFromText("t2", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(t2) error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)

		mu.Lock()
		defer mu.Unlock()
		want := []string{"Answer.", "Hello ", "world."}
		if !slices.Equal(synthesized, want) {
			t.Errorf("synthesized = %v, want %v", synthesized, want)
		}
	})

	t.Run("silent egress records zero assistant text and emits no OutputTranscription", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var (
			mu        sync.Mutex
			histories [][]string
		)
		silentEgress := funcEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
			return func(yield func(cascadelive.EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if !yield(cascadelive.AudioChunk{
						Blob: &genai.Blob{MIMEType: "audio/pcm", Data: []byte(chunk)},
					}, nil) {
						return
					}
				}
			}
		})
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				mu.Lock()
				histories = append(histories, describeContents(req.Contents))
				mu.Unlock()
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("audio-only", genai.RoleModel)}, nil)
				}
			},
		}

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: &stubIngress{},
			Egress:  silentEgress,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("q1", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(q1) error = %v", err)
		}
		resps1 := recvUntilTurnComplete(t, ctx, conn)
		for _, r := range resps1 {
			if r.OutputTranscription != nil {
				t.Errorf("unexpected OutputTranscription on silent egress: %+v", r.OutputTranscription)
			}
		}

		if err := conn.SendContent(ctx, genai.NewContentFromText("q2", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(q2) error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)

		mu.Lock()
		defer mu.Unlock()
		wantTurn2 := []string{"user[text:q1]", "user[text:q2]"}
		if len(histories) != 2 || !slices.Equal(histories[1], wantTurn2) {
			t.Errorf("Turn 2 Contents = %v, want %v", histories, wantTurn2)
		}
	})

	t.Run("pendingFunctionCall stashed before preamble and shallow-copied without mutating original", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		origResp := &model.LLMResponse{
			Content: &genai.Content{
				Role: genai.RoleModel,
				Parts: []*genai.Part{
					{Text: "hidden thought", Thought: true},
					{Text: "pre"},
					{FunctionCall: &genai.FunctionCall{Name: "lookup", Args: map[string]any{"k": "v"}}},
				},
			},
			UsageMetadata: &genai.GenerateContentResponseUsageMetadata{TotalTokenCount: 42},
			ModelVersion:  "m-v1",
		}
		var (
			mu        sync.Mutex
			histories [][]string
			turn      atomic.Int32
		)
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				mu.Lock()
				histories = append(histories, describeContents(req.Contents))
				mu.Unlock()
				n := turn.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					if n == 1 {
						// Partial function call fragment must be ignored.
						if !yield(&model.LLMResponse{
							Content: &genai.Content{
								Role:  genai.RoleModel,
								Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "lookup", Args: map[string]any{}}}},
							},
							Partial: true,
						}, nil) {
							return
						}
						yield(origResp, nil)
						return
					}
					yield(&model.LLMResponse{Content: genai.NewContentFromText("done", genai.RoleModel)}, nil)
				}
			},
		}
		// Stop reading text early after seeing the preamble to verify pendingFunctionCall was stashed first.
		earlyEgress := funcEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
			return func(yield func(cascadelive.EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if !yield(cascadelive.AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
					return
				}
			}
		})

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: &stubIngress{},
			Egress:  earlyEgress,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("find it", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(user) error = %v", err)
		}

		resps := recvUntilPredicate(t, ctx, conn, func(r *model.LLMResponse) bool {
			return len(slices.Collect(r.FunctionCalls())) > 0
		})
		callResp := resps[len(resps)-1]
		if callResp.TurnComplete {
			t.Errorf("call response has TurnComplete = true, want false")
		}
		if callResp.Content == nil || len(callResp.Content.Parts) != 1 || callResp.Content.Parts[0].FunctionCall == nil || callResp.Content.Parts[0].FunctionCall.Name != "lookup" {
			t.Fatalf("call response Content = %+v, want single FunctionCall 'lookup'", callResp.Content)
		}
		if callResp.UsageMetadata == nil || callResp.UsageMetadata.TotalTokenCount != 42 {
			t.Errorf("call response UsageMetadata = %+v, want TotalTokenCount 42", callResp.UsageMetadata)
		}
		if callResp.ModelVersion != "m-v1" {
			t.Errorf("call response ModelVersion = %q, want %q", callResp.ModelVersion, "m-v1")
		}
		if len(origResp.Content.Parts) != 3 {
			t.Errorf("original reasoner response was mutated: len(Parts) = %d, want 3", len(origResp.Content.Parts))
		}

		// Close the tool loop and inspect Turn 2 history order.
		toolResp := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{
					Name:     "lookup",
					Response: map[string]any{"res": "found"},
				},
			}},
		}
		if err := conn.SendContent(ctx, toolResp, false); err != nil {
			t.Fatalf("SendContent(toolResp) error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)

		mu.Lock()
		defer mu.Unlock()
		wantTurn2 := []string{
			"user[text:find it]",
			"model[text:pre]",
			"model[call:lookup]",
			"user[resp:lookup]",
		}
		if len(histories) != 2 || !slices.Equal(histories[1], wantTurn2) {
			t.Errorf("Turn 2 Contents = %v, want %v", histories, wantTurn2)
		}
	})
}

func TestCascadeLiveConnection_LLMErrorPathsPostCloseRecvAndSendErrorRace(t *testing.T) {
	t.Run("LLM iterator error commits spoken text even if egress swallows error, emits CASCADE_TURN_FAILED, and recovers", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var (
			mu        sync.Mutex
			histories [][]string
			turn      atomic.Int32
		)
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				mu.Lock()
				histories = append(histories, describeContents(req.Contents))
				mu.Unlock()
				n := turn.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					if n == 1 {
						if !yield(&model.LLMResponse{
							Content: genai.NewContentFromText("First. ", genai.RoleModel),
							Partial: true,
						}, nil) {
							return
						}
						yield(nil, errors.New("boom"))
						return
					}
					yield(&model.LLMResponse{
						Content: genai.NewContentFromText("Recovered.", genai.RoleModel),
					}, nil)
				}
			},
		}
		// Custom egress exits cleanly on text error without re-yielding the error.
		swallowingEgress := funcEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
			return func(yield func(cascadelive.EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						return
					}
					if !yield(cascadelive.AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
				}
			}
		})

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: &stubIngress{},
			Egress:  swallowingEgress,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("turn1", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(turn1) error = %v", err)
		}
		resps1 := recvUntilTurnComplete(t, ctx, conn)
		var sawFinalSpoken bool
		for _, r := range resps1 {
			if r.OutputTranscription != nil && r.OutputTranscription.Finished && r.OutputTranscription.Text == "First. " {
				sawFinalSpoken = true
			}
		}
		if !sawFinalSpoken {
			t.Errorf("Turn 1 did not emit finished OutputTranscription for %q: %+v", "First. ", resps1)
		}
		last := resps1[len(resps1)-1]
		if last.ErrorCode != "CASCADE_TURN_FAILED" || last.ErrorMessage != "Cascaded reasoning turn encountered an error." || !last.TurnComplete {
			t.Errorf("Turn 1 terminal response = %+v, want CASCADE_TURN_FAILED with TurnComplete", last)
		}

		// Turn 2 must succeed on the same open connection with "First. " in history.
		if err := conn.SendContent(ctx, genai.NewContentFromText("turn2", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(turn2) error = %v", err)
		}
		resps2 := recvUntilTurnComplete(t, ctx, conn)
		var turn2Final string
		for _, r := range resps2 {
			if r.OutputTranscription != nil && r.OutputTranscription.Finished {
				turn2Final = r.OutputTranscription.Text
			}
		}
		if turn2Final != "Recovered." {
			t.Errorf("Turn 2 final output transcription = %q, want %q", turn2Final, "Recovered.")
		}

		mu.Lock()
		defer mu.Unlock()
		wantTurn2 := []string{"user[text:turn1]", "model[text:First. ]", "user[text:turn2]"}
		if len(histories) != 2 || !slices.Equal(histories[1], wantTurn2) {
			t.Errorf("Turn 2 Contents = %v, want %v", histories, wantTurn2)
		}
	})

	t.Run("LLM response with ErrorCode is forwarded directly followed by TurnComplete", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{
						ErrorCode:    "SAFETY",
						ErrorMessage: "blocked",
					}, nil)
				}
			},
		}
		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: &stubIngress{},
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("unsafe", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent() error = %v", err)
		}
		resps := recvUntilTurnComplete(t, ctx, conn)
		if len(resps) != 2 {
			t.Fatalf("len(resps) = %d, want 2: %+v", len(resps), resps)
		}
		if resps[0].ErrorCode != "SAFETY" || resps[0].ErrorMessage != "blocked" {
			t.Errorf("resps[0] = %+v, want {ErrorCode:\"SAFETY\", ErrorMessage:\"blocked\"}", resps[0])
		}
		if !resps[1].TurnComplete || resps[1].ErrorCode != "" {
			t.Errorf("resps[1] = %+v, want plain {TurnComplete:true}", resps[1])
		}
	})

	t.Run("post-close Recv repeats ErrLiveConnectionClosed and honors callCtx cancellation", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   &stubLLM{name: "gemini-2.5-flash", reply: "ok"},
			Ingress: &stubIngress{},
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}

		callCtx, callCancel := context.WithCancel(ctx)
		callCancel()
		if _, err := conn.Recv(callCtx); !errors.Is(err, context.Canceled) {
			t.Fatalf("Recv(canceled) err = %v, want context.Canceled", err)
		}

		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
		for i := range 3 {
			if _, err := conn.Recv(ctx); !errors.Is(err, model.ErrLiveConnectionClosed) {
				t.Fatalf("post-close Recv #%d err = %v, want ErrLiveConnectionClosed", i+1, err)
			}
		}
	})

	t.Run("Send* returns stored STT fatal error ahead of ErrLiveConnectionClosed under concurrent multi-blob burst", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()

		sttErr := errors.New("invalid API key")
		failingIngress := funcIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			return func(yield func(cascadelive.IngressEvent, error) bool) {
				for range audio {
					yield(nil, sttErr)
					return
				}
			}
		})
		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   &stubLLM{name: "gemini-2.5-flash", reply: "never"},
			Ingress: failingIngress,
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}

		// Direct connection check: Send* returns sttErr rather than ErrLiveConnectionClosed.
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("a")}); err != nil {
			t.Fatalf("SendRealtime(first) error = %v", err)
		}
		if _, err := conn.Recv(ctx); !errors.Is(err, sttErr) {
			t.Fatalf("Recv() err = %v, want %v", err, sttErr)
		}
		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("b")}); !errors.Is(err, sttErr) {
			t.Errorf("SendRealtime after STT error = %v, want %v", err, sttErr)
		}
		if err := conn.SendAudioStreamEnd(ctx); !errors.Is(err, sttErr) {
			t.Errorf("SendAudioStreamEnd after STT error = %v, want %v", err, sttErr)
		}
		if err := conn.SendContent(ctx, genai.NewContentFromText("hi", genai.RoleUser), false); !errors.Is(err, sttErr) {
			t.Errorf("SendContent after STT error = %v, want %v", err, sttErr)
		}
		if err := conn.SendHistory(ctx, nil); !errors.Is(err, sttErr) {
			t.Errorf("SendHistory after STT error = %v, want %v", err, sttErr)
		}
		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}

		// Repeated concurrent multi-blob bursts must always surface sttErr rather than ErrLiveConnectionClosed.
		for i := range 20 {
			burstConn, err := cascade.Connect(ctx, nil)
			if err != nil {
				t.Fatalf("run %d Connect() error = %v", i, err)
			}
			sendErrCh := make(chan error, 6)
			var sendWG sync.WaitGroup
			sendWG.Go(func() {
				for j := range 5 {
					if sErr := burstConn.SendRealtime(ctx, &genai.Blob{
						MIMEType: "audio/pcm",
						Data:     fmt.Appendf(nil, "chunk-%d", j),
					}); sErr != nil {
						sendErrCh <- sErr
					}
				}
				if sErr := burstConn.SendAudioStreamEnd(ctx); sErr != nil {
					sendErrCh <- sErr
				}
			})

			_, recvErr := burstConn.Recv(ctx)
			sendWG.Wait()
			close(sendErrCh)
			_ = burstConn.Close()

			if !errors.Is(recvErr, sttErr) {
				t.Fatalf("run %d Recv() err = %v, want %v", i, recvErr, sttErr)
			}
			for sErr := range sendErrCh {
				if !errors.Is(sErr, sttErr) {
					t.Fatalf("run %d Send* err = %v, want %v", i, sErr, sttErr)
				}
			}
		}
	})
}

func TestCascadeLiveConnection_CloseJoinsGoroutinesOnSTTErrorAndInFlightTurn(t *testing.T) {
	t.Run("Close cancels and joins blocking ingress and turn goroutines synchronously", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		ingressStarted := make(chan struct{})
		turnStarted := make(chan struct{})
		var (
			ingressExited atomic.Bool
			turnExited    atomic.Bool
		)

		blockingIngress := funcIngress(func(inCtx context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			return func(_ func(cascadelive.IngressEvent, error) bool) {
				defer ingressExited.Store(true)
				close(ingressStarted)
				for range audio {
					<-inCtx.Done()
					return
				}
			}
		})
		blockingEgress := funcEgress(func(egCtx context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
			return func(_ func(cascadelive.EgressEvent, error) bool) {
				defer turnExited.Store(true)
				close(turnStarted)
				for _, err := range text {
					if err != nil {
						return
					}
					<-egCtx.Done()
					return
				}
			}
		})

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   &stubLLM{name: "gemini-2.5-flash", reply: "streaming"},
			Ingress: blockingIngress,
			Egress:  blockingEgress,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}

		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("audio")}); err != nil {
			t.Fatalf("SendRealtime() error = %v", err)
		}
		if err := conn.SendContent(ctx, genai.NewContentFromText("start", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent() error = %v", err)
		}

		select {
		case <-ingressStarted:
		case <-ctx.Done():
			t.Fatal("timed out waiting for ingress to start")
		}
		select {
		case <-turnStarted:
		case <-ctx.Done():
			t.Fatal("timed out waiting for turn to start")
		}

		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
		if !ingressExited.Load() {
			t.Error("ingress goroutine had not exited when Close() returned")
		}
		if !turnExited.Load() {
			t.Error("turn goroutine had not exited when Close() returned")
		}
		if err := conn.Close(); err != nil {
			t.Fatalf("second Close() error = %v", err)
		}
	})

	t.Run("STT error triggers non-blocking shutdown without deadlocking pumpIngress", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var ingressExited atomic.Bool
		sttBoom := errors.New("stt boom")
		failingIngress := funcIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			return func(yield func(cascadelive.IngressEvent, error) bool) {
				defer ingressExited.Store(true)
				for range audio {
					yield(nil, sttBoom)
					return
				}
			}
		})

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   &stubLLM{name: "gemini-2.5-flash", reply: "ok"},
			Ingress: failingIngress,
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("boom")}); err != nil {
			t.Fatalf("SendRealtime() error = %v", err)
		}

		recvCtx, recvCancel := context.WithTimeout(ctx, time.Second)
		defer recvCancel()
		if _, err := conn.Recv(recvCtx); !errors.Is(err, sttBoom) {
			t.Fatalf("Recv() err = %v, want %v", err, sttBoom)
		}
		if err := conn.Close(); err != nil {
			t.Fatalf("first Close() error = %v", err)
		}
		if !ingressExited.Load() {
			t.Error("ingress goroutine had not exited when Close() returned")
		}
		if err := conn.Close(); err != nil {
			t.Fatalf("second Close() error = %v", err)
		}
	})

	t.Run("ingress and turn panics are isolated without crashing the process", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		// 1. A panicking LiveIngress closes only that connection and surfaces the panic as an error.
		panicIngress := funcIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			return func(_ func(cascadelive.IngressEvent, error) bool) {
				for range audio {
					panic("stt index out of range")
				}
			}
		})
		inCascade, err := cascadelive.New(cascadelive.Config{
			Model:   &stubLLM{name: "gemini-2.5-flash", reply: "never"},
			Ingress: panicIngress,
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New(panicIngress) error = %v", err)
		}
		inConn, err := inCascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect(panicIngress) error = %v", err)
		}
		if err := inConn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("x")}); err != nil {
			t.Fatalf("SendRealtime() error = %v", err)
		}
		_, recvErr := inConn.Recv(ctx)
		if recvErr == nil || !strings.Contains(recvErr.Error(), "stt index out of range") {
			t.Fatalf("Recv() after ingress panic = %v, want error containing %q", recvErr, "stt index out of range")
		}
		if sErr := inConn.SendContent(ctx, genai.NewContentFromText("hi", genai.RoleUser), false); sErr == nil || !strings.Contains(sErr.Error(), "stt index out of range") {
			t.Errorf("SendContent() after ingress panic = %v, want error containing %q", sErr, "stt index out of range")
		}
		if err := inConn.Close(); err != nil {
			t.Fatalf("Close(panicIngress) error = %v", err)
		}

		// 2. A panicking LLM or LiveEgress emits CASCADE_TURN_FAILED, preserves spoken text, and recovers on the next turn.
		var turn atomic.Int32
		var mu sync.Mutex
		var histories [][]string
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				mu.Lock()
				histories = append(histories, describeContents(req.Contents))
				mu.Unlock()
				n := turn.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					switch n {
					case 1:
						if !yield(&model.LLMResponse{Content: genai.NewContentFromText("Before llm panic. ", genai.RoleModel), Partial: true}, nil) {
							return
						}
						panic("llm stream panic")
					case 2:
						yield(&model.LLMResponse{Content: genai.NewContentFromText("trigger-tts-panic", genai.RoleModel)}, nil)
					default:
						yield(&model.LLMResponse{Content: genai.NewContentFromText("Healthy.", genai.RoleModel)}, nil)
					}
				}
			},
		}
		egress := funcEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
			return func(yield func(cascadelive.EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if chunk == "trigger-tts-panic" {
						panic("tts synth panic")
					}
					if !yield(cascadelive.AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
				}
			}
		})
		turnCascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: &stubIngress{},
			Egress:  egress,
		})
		if err != nil {
			t.Fatalf("New(turnCascade) error = %v", err)
		}
		turnConn, err := turnCascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect(turnCascade) error = %v", err)
		}
		defer func() { _ = turnConn.Close() }()

		// Turn 1: LLM panics after streaming one sentence -> CASCADE_TURN_FAILED, sentence kept.
		if err := turnConn.SendContent(ctx, genai.NewContentFromText("t1", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(t1) error = %v", err)
		}
		resps1 := recvUntilTurnComplete(t, ctx, turnConn)
		if last := resps1[len(resps1)-1]; last.ErrorCode != "CASCADE_TURN_FAILED" {
			t.Fatalf("Turn 1 last response = %+v, want CASCADE_TURN_FAILED", last)
		}

		// Turn 2: TTS panics -> CASCADE_TURN_FAILED, connection stays alive.
		if err := turnConn.SendContent(ctx, genai.NewContentFromText("t2", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(t2) error = %v", err)
		}
		resps2 := recvUntilTurnComplete(t, ctx, turnConn)
		if last := resps2[len(resps2)-1]; last.ErrorCode != "CASCADE_TURN_FAILED" {
			t.Fatalf("Turn 2 last response = %+v, want CASCADE_TURN_FAILED", last)
		}

		// Turn 3: recovers cleanly on the same connection.
		if err := turnConn.SendContent(ctx, genai.NewContentFromText("t3", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(t3) error = %v", err)
		}
		resps3 := recvUntilTurnComplete(t, ctx, turnConn)
		var final3 string
		for _, r := range resps3 {
			if r.OutputTranscription != nil && r.OutputTranscription.Finished {
				final3 = r.OutputTranscription.Text
			}
		}
		if final3 != "Healthy." {
			t.Errorf("Turn 3 final transcription = %q, want %q", final3, "Healthy.")
		}
		mu.Lock()
		defer mu.Unlock()
		wantTurn3 := []string{"user[text:t1]", "model[text:Before llm panic. ]", "user[text:t2]", "user[text:t3]"}
		if len(histories) != 3 || !slices.Equal(histories[2], wantTurn3) {
			t.Errorf("Turn 3 Contents = %v, want %v", histories, wantTurn3)
		}
	})
}

func TestCascadeLiveConnection_ConcurrentOperationsRaceFree(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()

	type snapshot struct {
		slice []*genai.Content
		want  []string
	}
	var (
		snapMu    sync.Mutex
		snapshots []snapshot
	)

	llm := &funcLLM{
		name: "gemini-2.5-flash",
		fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
			snapMu.Lock()
			snapshots = append(snapshots, snapshot{
				slice: req.Contents,
				want:  describeContents(req.Contents),
			})
			snapMu.Unlock()
			return func(yield func(*model.LLMResponse, error) bool) {
				yield(&model.LLMResponse{
					Content: genai.NewContentFromText("reply", genai.RoleModel),
				}, nil)
			}
		},
	}

	cascade, err := cascadelive.New(cascadelive.Config{
		Model:   llm,
		Ingress: &stubIngress{},
		Egress:  &stubEgress{},
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	conn, err := cascade.Connect(ctx, nil)
	if err != nil {
		t.Fatalf("Connect() error = %v", err)
	}

	// Single Recv reader running concurrently with 30 Send* goroutines and a Close goroutine.
	var readerWG sync.WaitGroup
	readerWG.Go(func() {
		for {
			_, err := conn.Recv(ctx)
			if err != nil {
				return
			}
		}
	})

	start := make(chan struct{})
	var workers sync.WaitGroup
	for i := range 30 {
		workers.Add(1)
		go func(id int) {
			defer workers.Done()
			<-start
			switch id % 6 {
			case 0:
				_ = conn.SendHistory(ctx, []*genai.Content{
					genai.NewContentFromText(fmt.Sprintf("hist-%d", id), genai.RoleUser),
				})
			case 1:
				_ = conn.SendContent(ctx, genai.NewContentFromText(fmt.Sprintf("msg-%d", id), genai.RoleUser), false)
			case 2:
				_ = conn.SendContent(ctx, genai.NewContentFromText(fmt.Sprintf("partial-%d", id), genai.RoleUser), true)
			case 3:
				_ = conn.SendRealtime(ctx, &genai.Blob{
					MIMEType: "audio/pcm",
					Data:     fmt.Appendf(nil, "audio-%d", id),
				})
			case 4:
				_ = conn.SendRealtime(ctx, &genai.ActivityStart{})
				_ = conn.SendRealtime(ctx, &genai.Blob{MIMEType: "image/jpeg", Data: []byte("img")})
				_ = conn.SendRealtime(ctx, &genai.ActivityEnd{})
			case 5:
				_ = conn.SendAudioStreamEnd(ctx)
			}
		}(i)
	}

	close(start)
	workers.Wait()

	// Concurrent Close calls.
	var closeWG sync.WaitGroup
	for range 2 {
		closeWG.Go(func() {
			_ = conn.Close()
		})
	}
	closeWG.Wait()
	readerWG.Wait()

	if _, err := conn.Recv(ctx); !errors.Is(err, model.ErrLiveConnectionClosed) {
		t.Fatalf("post-close Recv() err = %v, want ErrLiveConnectionClosed", err)
	}

	snapMu.Lock()
	defer snapMu.Unlock()
	for i, snap := range snapshots {
		got := describeContents(snap.slice)
		if !slices.Equal(got, snap.want) {
			t.Errorf("snapshot %d mutated after dispatch: got %v, want %v", i, got, snap.want)
		}
	}
}

func TestCascadeLiveConnection_NilGuardsDoNotPanic(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	var (
		mu          sync.Mutex
		synthesized []string
		turn        atomic.Int32
	)

	nilEventIngress := funcIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
		return func(yield func(cascadelive.IngressEvent, error) bool) {
			for range audio {
				var (
					nilPartial *cascadelive.PartialTranscript
					nilSpeech  *cascadelive.UserSpeechStarted
					nilTurn    *cascadelive.UserTurnFinished
				)
				if !yield(nil, nil) {
					return
				}
				if !yield(nilPartial, nil) {
					return
				}
				if !yield(nilSpeech, nil) {
					return
				}
				if !yield(nilTurn, nil) {
					return
				}
			}
		}
	})

	nilEventEgress := funcEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
		return func(yield func(cascadelive.EgressEvent, error) bool) {
			var (
				nilChunk  *cascadelive.AudioChunk
				nilSpoken *cascadelive.AgentSpokenOutput
			)
			for chunk, err := range text {
				if err != nil {
					yield(nil, err)
					return
				}
				mu.Lock()
				synthesized = append(synthesized, chunk)
				mu.Unlock()
				if !yield(nil, nil) {
					return
				}
				if !yield(nilChunk, nil) {
					return
				}
				if !yield(nilSpoken, nil) {
					return
				}
				if !yield(cascadelive.AudioChunk{Blob: nil}, nil) {
					return
				}
				if !yield(cascadelive.AgentSpokenOutput{Text: chunk}, nil) {
					return
				}
			}
		}
	})

	llm := &funcLLM{
		name: "gemini-2.5-flash",
		fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
			n := turn.Add(1)
			return func(yield func(*model.LLMResponse, error) bool) {
				if !yield(nil, nil) {
					return
				}
				if n == 1 {
					yield(&model.LLMResponse{
						Content: &genai.Content{
							Role: genai.RoleModel,
							Parts: []*genai.Part{
								nil,
								{Text: "ok"},
								nil,
								{FunctionCall: &genai.FunctionCall{Name: "fn"}},
							},
						},
					}, nil)
					return
				}
				yield(&model.LLMResponse{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{
							nil,
							{Text: "done"},
						},
					},
				}, nil)
			}
		},
	}

	cascade, err := cascadelive.New(cascadelive.Config{
		Model:   llm,
		Ingress: nilEventIngress,
		Egress:  nilEventEgress,
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	conn, err := cascade.Connect(ctx, nil)
	if err != nil {
		t.Fatalf("Connect() error = %v", err)
	}
	defer func() { _ = conn.Close() }()

	// Nil and typed-nil realtime inputs must not panic.
	var (
		nilBlob  *genai.Blob
		nilStart *genai.ActivityStart
		nilEnd   *genai.ActivityEnd
	)
	for _, in := range []any{nil, nilBlob, nilStart, nilEnd} {
		if err := conn.SendRealtime(ctx, in); err != nil {
			t.Fatalf("SendRealtime(%T) error = %v", in, err)
		}
	}

	// Trigger nil ingress events safely.
	if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("ping")}); err != nil {
		t.Fatalf("SendRealtime(audio) error = %v", err)
	}
	if err := conn.SendAudioStreamEnd(ctx); err != nil {
		t.Fatalf("SendAudioStreamEnd() error = %v", err)
	}

	// Nil elements in SendHistory and SendContent.Parts must not panic.
	if err := conn.SendHistory(ctx, []*genai.Content{nil, genai.NewContentFromText("seed", genai.RoleModel), nil}); err != nil {
		t.Fatalf("SendHistory() error = %v", err)
	}
	if err := conn.SendContent(ctx, &genai.Content{
		Role:  genai.RoleUser,
		Parts: []*genai.Part{nil, {Text: "go"}, nil},
	}, false); err != nil {
		t.Fatalf("SendContent() error = %v", err)
	}

	turn1Resps := recvUntilPredicate(t, ctx, conn, func(r *model.LLMResponse) bool {
		return len(slices.Collect(r.FunctionCalls())) > 0
	})
	toolCalls := 0
	for _, r := range turn1Resps {
		if r.Content != nil {
			for _, p := range r.Content.Parts {
				if p == nil {
					t.Errorf("received nil Part in response: %+v", r)
				}
				if p != nil && p.InlineData != nil && p.InlineData.Data == nil && p.InlineData.MIMEType == "" {
					t.Errorf("received empty InlineData from nil AudioChunk.Blob: %+v", r)
				}
				if p != nil && p.FunctionCall != nil {
					toolCalls++
					if p.FunctionCall.Name != "fn" {
						t.Errorf("FunctionCall.Name = %q, want %q", p.FunctionCall.Name, "fn")
					}
				}
			}
		}
	}
	if toolCalls != 1 {
		t.Fatalf("toolCalls = %d, want 1", toolCalls)
	}

	if err := conn.SendContent(ctx, &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{{
			FunctionResponse: &genai.FunctionResponse{
				Name:     "fn",
				Response: map[string]any{"status": "ok"},
			},
		}},
	}, false); err != nil {
		t.Fatalf("SendContent(toolResp) error = %v", err)
	}
	turn2Resps := recvUntilTurnComplete(t, ctx, conn)
	for _, r := range turn2Resps {
		if r.Content != nil {
			t.Errorf("unexpected model Content event when AudioChunk.Blob was nil: %+v", r.Content)
		}
	}

	mu.Lock()
	defer mu.Unlock()
	wantSynthesized := []string{"ok", "done"}
	if !slices.Equal(synthesized, wantSynthesized) {
		t.Errorf("synthesized = %v, want %v", synthesized, wantSynthesized)
	}
}

func TestCascadeLiveConnection_SendContextUpdateIsNoOp(t *testing.T) {
	t.Run("open_and_closed_make_zero_model_calls", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var llmCalls, sttCalls, ttsCalls atomic.Int32
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				llmCalls.Add(1)
				return func(func(*model.LLMResponse, error) bool) {}
			},
		}
		ingress := funcIngress(func(_ context.Context, _ iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			sttCalls.Add(1)
			return func(func(cascadelive.IngressEvent, error) bool) {}
		})
		egress := funcEgress(func(_ context.Context, _ iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
			ttsCalls.Add(1)
			return func(func(cascadelive.EgressEvent, error) bool) {}
		})

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: ingress,
			Egress:  egress,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, &model.LLMRequest{})
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}

		if err := conn.SendContextUpdate(ctx, model.LiveContextUpdate{
			SystemInstruction: "Be brief.",
			Tools: []*genai.Tool{
				{FunctionDeclarations: []*genai.FunctionDeclaration{{Name: "lookup"}}},
			},
		}); err != nil {
			t.Fatalf("SendContextUpdate(instruction+tools) error = %v, want nil", err)
		}
		if err := conn.SendContextUpdate(ctx, model.LiveContextUpdate{
			Tools: []*genai.Tool{},
		}); err != nil {
			t.Fatalf("SendContextUpdate(clear tools) error = %v, want nil", err)
		}
		if gotLLM, gotSTT, gotTTS := llmCalls.Load(), sttCalls.Load(), ttsCalls.Load(); gotLLM != 0 || gotSTT != 0 || gotTTS != 0 {
			t.Fatalf("calls while open: llm=%d stt=%d tts=%d, want all 0", gotLLM, gotSTT, gotTTS)
		}

		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
		if err := conn.SendContextUpdate(ctx, model.LiveContextUpdate{
			SystemInstruction: "After close.",
		}); err != nil {
			t.Fatalf("SendContextUpdate(after close) error = %v, want nil", err)
		}
		if gotLLM, gotSTT, gotTTS := llmCalls.Load(), sttCalls.Load(), ttsCalls.Load(); gotLLM != 0 || gotSTT != 0 || gotTTS != 0 {
			t.Fatalf("calls after close: llm=%d stt=%d tts=%d, want all 0", gotLLM, gotSTT, gotTTS)
		}
	})

	t.Run("after_ingress_error_returns_nil", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		ingressErr := errors.New("stt failed")
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				return func(func(*model.LLMResponse, error) bool) {}
			},
		}
		ingress := funcIngress(func(_ context.Context, _ iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			return func(yield func(cascadelive.IngressEvent, error) bool) {
				yield(nil, ingressErr)
			}
		})
		egress := funcEgress(func(_ context.Context, _ iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
			return func(func(cascadelive.EgressEvent, error) bool) {}
		})

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: ingress,
			Egress:  egress,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, &model.LLMRequest{})
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("hello")}); err != nil {
			t.Fatalf("SendRealtime() error = %v", err)
		}
		if _, err := conn.Recv(ctx); !errors.Is(err, ingressErr) {
			t.Fatalf("Recv() error = %v, want errors.Is(_, %v)", err, ingressErr)
		}
		if err := conn.SendContextUpdate(ctx, model.LiveContextUpdate{
			SystemInstruction: "After ingress error.",
		}); err != nil {
			t.Fatalf("SendContextUpdate(after ingress error) error = %v, want nil", err)
		}
	})

	t.Run("concurrent_with_send_recv_and_close", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("hi", genai.RoleModel)}, nil)
				}
			},
		}
		ingress := funcIngress(func(_ context.Context, _ iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			return func(func(cascadelive.IngressEvent, error) bool) {}
		})
		egress := funcEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
			return func(yield func(cascadelive.EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						return
					}
					if !yield(cascadelive.AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
				}
			}
		})

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: ingress,
			Egress:  egress,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, &model.LLMRequest{})
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}

		var wg sync.WaitGroup
		errs := make(chan error, 8)
		wg.Add(3)
		go func() {
			defer wg.Done()
			for i := range 20 {
				if err := conn.SendContextUpdate(ctx, model.LiveContextUpdate{
					SystemInstruction: fmt.Sprintf("update-%d", i),
				}); err != nil {
					errs <- err
					return
				}
			}
		}()
		go func() {
			defer wg.Done()
			_ = conn.SendContent(ctx, genai.NewContentFromText("ping", genai.RoleUser), false)
			_, _ = conn.Recv(ctx)
		}()
		go func() {
			defer wg.Done()
			_ = conn.Close()
		}()
		wg.Wait()
		close(errs)
		for err := range errs {
			t.Errorf("concurrent SendContextUpdate() error = %v, want nil", err)
		}
	})
}

func TestCascadeLiveConnection_SendHistoryFilteringAndAutoReply(t *testing.T) {
	t.Run("Connect filters media without mutating caller input and does not auto-start", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var (
			mu       sync.Mutex
			seen     [][]string
			llmCalls atomic.Int32
		)
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				llmCalls.Add(1)
				mu.Lock()
				var desc []string
				for _, c := range req.Contents {
					var parts []string
					for _, p := range c.Parts {
						switch {
						case p.Text != "":
							parts = append(parts, "text:"+p.Text)
						case p.InlineData != nil:
							parts = append(parts, "inline:"+p.InlineData.MIMEType)
						case p.FileData != nil:
							parts = append(parts, "file:"+p.FileData.FileURI+":"+p.FileData.MIMEType)
						}
					}
					desc = append(desc, fmt.Sprintf("%s[%s]", c.Role, strings.Join(parts, ",")))
				}
				seen = append(seen, desc)
				mu.Unlock()
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("reply", genai.RoleModel)}, nil)
				}
			},
		}

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: &stubIngress{},
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}

		seedUser := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{
				{Text: "seed"},
				{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte("raw")}},
				{FileData: &genai.FileData{FileURI: "files/clip", MIMEType: "audio/wav"}},
				{FileData: &genai.FileData{FileURI: "artifact://app/u/s/_adk_live/frames.zip#0", MIMEType: "application/zip"}},
				{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte("img")}},
			},
		}
		req := &model.LLMRequest{
			Contents: []*genai.Content{
				seedUser,
				{Role: genai.RoleUser, Parts: []*genai.Part{
					{FileData: &genai.FileData{FileURI: "artifact://app/u/s/_adk_live/audio.pcm#0", MIMEType: "audio/pcm"}},
				}},
			},
		}
		conn, err := cascade.Connect(ctx, req)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		time.Sleep(50 * time.Millisecond)
		if got := llmCalls.Load(); got != 0 {
			t.Fatalf("llmCalls after Connect seeding trailing user turn = %d, want 0", got)
		}
		if len(seedUser.Parts) != 5 {
			t.Errorf("caller req.Contents[0].Parts mutated: len = %d, want 5", len(seedUser.Parts))
		}

		if err := conn.SendContent(ctx, genai.NewContentFromText("next", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(next) error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)

		mu.Lock()
		defer mu.Unlock()
		want := []string{"user[text:seed,inline:image/png]", "user[text:next]"}
		if len(seen) != 1 || !slices.Equal(seen[0], want) {
			t.Errorf("Turn 1 Contents = %v, want [%v]", seen, want)
		}
	})

	t.Run("SendHistory ending with user turn auto-replies immediately", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var llmCalls atomic.Int32
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				llmCalls.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("Opening.", genai.RoleModel)}, nil)
				}
			},
		}
		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: &stubIngress{},
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if err := conn.SendHistory(ctx, []*genai.Content{
			genai.NewContentFromText("hello", genai.RoleUser),
		}); err != nil {
			t.Fatalf("SendHistory() error = %v", err)
		}

		resps := recvUntilTurnComplete(t, ctx, conn)
		if got := llmCalls.Load(); got != 1 {
			t.Errorf("llmCalls = %d, want 1", got)
		}
		var sawAudio, sawPartial, sawFinal bool
		for _, r := range resps {
			if r.Content != nil && len(r.Content.Parts) == 1 && r.Content.Parts[0].InlineData != nil {
				sawAudio = true
			}
			if r.OutputTranscription != nil && r.OutputTranscription.Text == "Opening." {
				if r.Partial && !r.OutputTranscription.Finished {
					sawPartial = true
				}
				if !r.Partial && r.OutputTranscription.Finished {
					sawFinal = true
				}
			}
		}
		if !sawAudio || !sawPartial || !sawFinal {
			t.Errorf("auto-reply events incomplete: sawAudio=%t sawPartial=%t sawFinal=%t resps=%+v", sawAudio, sawPartial, sawFinal, resps)
		}
	})

	t.Run("SendHistory ending with model or media-only user turn waits for input", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var (
			mu        sync.Mutex
			histories [][]string
			llmCalls  atomic.Int32
		)
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				llmCalls.Add(1)
				mu.Lock()
				histories = append(histories, describeContents(req.Contents))
				mu.Unlock()
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("reply", genai.RoleModel)}, nil)
				}
			},
		}
		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: &stubIngress{},
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		// Trailing user content has only audio and internal live artifact parts;
		// after filtering, the surviving history ends with the model turn.
		if err := conn.SendHistory(ctx, []*genai.Content{
			genai.NewContentFromText("q1", genai.RoleUser),
			genai.NewContentFromText("a1", genai.RoleModel),
			{
				Role: genai.RoleUser,
				Parts: []*genai.Part{
					{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte("pcm")}},
					{FileData: &genai.FileData{FileURI: "files/clip.wav", MIMEType: "audio/wav"}},
					{FileData: &genai.FileData{FileURI: "artifact://app/u/s/_adk_live/frames.zip#0", MIMEType: "application/zip"}},
				},
			},
		}); err != nil {
			t.Fatalf("SendHistory() error = %v", err)
		}

		time.Sleep(100 * time.Millisecond)
		if got := llmCalls.Load(); got != 0 {
			t.Fatalf("llmCalls after media-only trailing user SendHistory = %d, want 0", got)
		}

		if err := conn.SendContent(ctx, genai.NewContentFromText("follow-up", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(follow-up) error = %v", err)
		}
		recvUntilTurnComplete(t, ctx, conn)

		mu.Lock()
		defer mu.Unlock()
		want := []string{"user[text:q1]", "model[text:a1]", "user[text:follow-up]"}
		if len(histories) != 1 || !slices.Equal(histories[0], want) {
			t.Errorf("Turn 1 Contents = %v, want [%v]", histories, want)
		}
	})

	t.Run("SendHistory honors canceled context, fatal STT error, and clean Close", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   &stubLLM{name: "gemini-2.5-flash", reply: "ok"},
			Ingress: &stubIngress{},
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		conn, err := cascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}

		canceledCtx, cancelFn := context.WithCancel(ctx)
		cancelFn()
		if err := conn.SendHistory(canceledCtx, []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)}); !errors.Is(err, context.Canceled) {
			t.Errorf("SendHistory(canceled) = %v, want context.Canceled", err)
		}
		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
		if err := conn.SendHistory(ctx, []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)}); !errors.Is(err, model.ErrLiveConnectionClosed) {
			t.Errorf("SendHistory(closed) = %v, want ErrLiveConnectionClosed", err)
		}

		sttErr := errors.New("stt boom")
		failIngress := funcIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
			return func(yield func(cascadelive.IngressEvent, error) bool) {
				for range audio {
					yield(nil, sttErr)
					return
				}
			}
		})
		failCascade, err := cascadelive.New(cascadelive.Config{
			Model:   &stubLLM{name: "gemini-2.5-flash", reply: "ok"},
			Ingress: failIngress,
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		failConn, err := failCascade.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = failConn.Close() }()
		if err := failConn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("a")}); err != nil {
			t.Fatalf("SendRealtime() error = %v", err)
		}
		if _, err := failConn.Recv(ctx); !errors.Is(err, sttErr) {
			t.Fatalf("Recv() = %v, want %v", err, sttErr)
		}
		if err := failConn.SendHistory(ctx, []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)}); !errors.Is(err, sttErr) {
			t.Errorf("SendHistory(after fatal STT error) = %v, want %v", err, sttErr)
		}
	})

	t.Run("per-turn request clones Config so model adapter mutations do not leak", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var (
			mu          sync.Mutex
			seenHeaders []string
		)
		llm := &funcLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				mu.Lock()
				seenHeaders = append(seenHeaders, req.Config.HTTPOptions.Headers.Get("X-Caller"))
				mu.Unlock()
				req.Config.HTTPOptions.Headers.Set("X-Caller", "mutated-by-adapter")
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("ok", genai.RoleModel)}, nil)
				}
			},
		}
		cascade, err := cascadelive.New(cascadelive.Config{
			Model:   llm,
			Ingress: &stubIngress{},
			Egress:  &stubEgress{},
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		callerCfg := &genai.GenerateContentConfig{
			HTTPOptions: &genai.HTTPOptions{
				Headers: http.Header{"X-Caller": {"keep"}},
			},
		}
		conn, err := cascade.Connect(ctx, &model.LLMRequest{Config: callerCfg})
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		for _, prompt := range []string{"t1", "t2"} {
			if err := conn.SendContent(ctx, genai.NewContentFromText(prompt, genai.RoleUser), false); err != nil {
				t.Fatalf("SendContent(%s) error = %v", prompt, err)
			}
			recvUntilTurnComplete(t, ctx, conn)
		}

		if got := callerCfg.HTTPOptions.Headers.Get("X-Caller"); got != "keep" {
			t.Errorf("caller Config header = %q, want %q", got, "keep")
		}
		mu.Lock()
		defer mu.Unlock()
		wantSeen := []string{"keep", "keep"}
		if !slices.Equal(seenHeaders, wantSeen) {
			t.Errorf("seenHeaders = %v, want %v", seenHeaders, wantSeen)
		}
	})
}
