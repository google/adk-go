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

package cascadelive

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"math"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

type fakeClock struct {
	mu  sync.Mutex
	cur time.Time
}

func newFakeClock() *fakeClock {
	return &fakeClock{cur: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)}
}

func (fc *fakeClock) Now() time.Time {
	fc.mu.Lock()
	defer fc.mu.Unlock()
	return fc.cur
}

func (fc *fakeClock) Advance(d time.Duration) {
	fc.mu.Lock()
	fc.cur = fc.cur.Add(d)
	fc.mu.Unlock()
}

type bargeFuncIngress func(ctx context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[IngressEvent, error]

func (f bargeFuncIngress) Transcribe(ctx context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[IngressEvent, error] {
	return f(ctx, audio)
}

type bargeFuncEgress func(ctx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error]

func (f bargeFuncEgress) Synthesize(ctx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
	return f(ctx, text)
}

type bargeFuncLLM struct {
	name string
	fn   func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error]
}

func (*bargeFuncLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *bargeFuncLLM) Name() string { return m.name }

func (m *bargeFuncLLM) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return m.fn(ctx, req, stream)
}

func pcmBlobForMs(ms, rate int) *genai.Blob {
	// 16-bit mono PCM: 2 bytes per sample.
	nBytes := rate * ms / 1000 * 2
	return &genai.Blob{
		MIMEType: fmt.Sprintf("audio/pcm;rate=%d", rate),
		Data:     make([]byte, nBytes),
	}
}

func fastPCMBlob(label string) *genai.Blob {
	return &genai.Blob{
		MIMEType: "audio/pcm;rate=1000000000",
		Data:     []byte(label),
	}
}

func recvUntil(t *testing.T, ctx context.Context, conn *cascadeLiveConnection, stop func(*model.LLMResponse) bool) []*model.LLMResponse {
	t.Helper()
	var out []*model.LLMResponse
	for {
		resp, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv() unexpected error: %v (received %d responses)", err, len(out))
		}
		out = append(out, resp)
		if stop(resp) {
			return out
		}
	}
}

func describeInternalContents(contents []*genai.Content) []string {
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
			default:
				parts = append(parts, "text:"+p.Text)
			}
		}
		out = append(out, fmt.Sprintf("%s[%s]", c.Role, strings.Join(parts, ",")))
	}
	return out
}

func newTestConnection(t *testing.T, ctx context.Context, llm model.LLM, ingress LiveIngress, egress LiveEgress, clk *fakeClock) *cascadeLiveConnection {
	t.Helper()
	if ingress == nil {
		ingress = bargeFuncIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[IngressEvent, error] {
			return func(yield func(IngressEvent, error) bool) {
				for blob := range audio {
					if !yield(UserTurnFinished{Text: string(blob.Data)}, nil) {
						return
					}
				}
			}
		})
	}
	if egress == nil {
		egress = bargeFuncEgress(func(egCtx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				if egCtx.Err() != nil {
					return
				}
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if egCtx.Err() != nil {
						return
					}
					if !yield(AudioChunk{Blob: fastPCMBlob(chunk)}, nil) {
						return
					}
					if !yield(AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
				}
			}
		})
	}
	cascade, err := New(Config{
		Model:   llm,
		Ingress: ingress,
		Egress:  egress,
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	rawConn, err := cascade.Connect(ctx, nil)
	if err != nil {
		t.Fatalf("Connect() error = %v", err)
	}
	conn := rawConn.(*cascadeLiveConnection)
	if clk != nil {
		conn.mu.Lock()
		conn.now = clk.Now
		conn.mu.Unlock()
	}
	return conn
}

func TestCascadeLiveConnection_BargeInCancelsTurnAndKeepsHeardPrefix(t *testing.T) {
	t.Run("idle speech onset is a no-op before turn, after TurnComplete, after FunctionCall, and on duplicate onset", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var turn atomic.Int32
		windDownBlocked := make(chan struct{})
		releaseWindDown := make(chan struct{})
		onsetProcessed := make(chan struct{}, 4)

		ingress := bargeFuncIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[IngressEvent, error] {
			return func(yield func(IngressEvent, error) bool) {
				for blob := range audio {
					txt := string(blob.Data)
					if txt == "<onset>" {
						if !yield(UserSpeechStarted{}, nil) {
							return
						}
						onsetProcessed <- struct{}{}
						continue
					}
					if !yield(UserTurnFinished{Text: txt}, nil) {
						return
					}
				}
			}
		})
		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				n := turn.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					switch n {
					case 1:
						yield(&model.LLMResponse{Content: genai.NewContentFromText("Reply one.", genai.RoleModel)}, nil)
					case 2:
						yield(&model.LLMResponse{
							Content: &genai.Content{
								Role:  genai.RoleModel,
								Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "ping"}}},
							},
						}, nil)
					case 3:
						yield(&model.LLMResponse{Content: genai.NewContentFromText("hold-winddown", genai.RoleModel)}, nil)
					default:
						yield(&model.LLMResponse{Content: genai.NewContentFromText("Final.", genai.RoleModel)}, nil)
					}
				}
			},
		}
		egress := bargeFuncEgress(func(egCtx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if chunk == "hold-winddown" {
						if !yield(AudioChunk{Blob: pcmBlobForMs(60000, 100)}, nil) {
							return
						}
						<-egCtx.Done()
						close(windDownBlocked)
						<-releaseWindDown
						return
					}
					if !yield(AudioChunk{Blob: fastPCMBlob(chunk)}, nil) {
						return
					}
					if !yield(AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
				}
			}
		})

		conn := newTestConnection(t, ctx, llm, ingress, egress, nil)
		defer func() { _ = conn.Close() }()

		// Before Turn 1: both client ActivityStart and STT UserSpeechStarted are no-ops.
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart) error = %v", err)
		}
		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("<onset>")}); err != nil {
			t.Fatalf("SendRealtime(onset) error = %v", err)
		}
		<-onsetProcessed
		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("turn1")}); err != nil {
			t.Fatalf("SendRealtime(turn1) error = %v", err)
		}
		resps1 := recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })
		for _, r := range resps1 {
			if r.Interrupted {
				t.Fatalf("unexpected Interrupted before/during Turn 1: %+v", resps1)
			}
		}

		// After TurnComplete: speech onset is a no-op.
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart after TurnComplete) error = %v", err)
		}
		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("<onset>")}); err != nil {
			t.Fatalf("SendRealtime(onset after TurnComplete) error = %v", err)
		}
		<-onsetProcessed
		if err := conn.SendContent(ctx, genai.NewContentFromText("call-tool", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(call-tool) error = %v", err)
		}
		resps2 := recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return len(slices.Collect(r.FunctionCalls())) > 0 })
		for _, r := range resps2 {
			if r.Interrupted {
				t.Fatalf("unexpected Interrupted after TurnComplete: %+v", resps2)
			}
		}

		// After FunctionCall handoff (now in phaseListening): speech onset is a no-op.
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart after FunctionCall) error = %v", err)
		}
		if err := conn.SendContent(ctx, &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{Name: "ping", Response: map[string]any{"ok": true}},
			}},
		}, false); err != nil {
			t.Fatalf("SendContent(toolResp) error = %v", err)
		}
		// Wait for Turn 3's AudioChunk so we are in phaseAgentSpeaking, then barge in.
		resps3 := recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool {
			return r.Content != nil && len(r.Content.Parts) > 0 && r.Content.Parts[0].InlineData != nil
		})
		for _, r := range resps3 {
			if r.Interrupted {
				t.Fatalf("unexpected Interrupted after FunctionCall: %+v", resps3)
			}
		}
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(barge-in 1) error = %v", err)
		}
		<-windDownBlocked
		// Duplicate onset while Turn 3 is still winding down must emit no second Interrupted.
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(duplicate onset) error = %v", err)
		}
		close(releaseWindDown)

		interruptResp, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv(interrupt) error = %v", err)
		}
		if !interruptResp.Interrupted {
			t.Fatalf("expected Interrupted response, got %+v", interruptResp)
		}

		// Next turn must run cleanly without any extra Interrupted ahead of it.
		if err := conn.SendContent(ctx, genai.NewContentFromText("after-dup", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(after-dup) error = %v", err)
		}
		resps4 := recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })
		for _, r := range resps4 {
			if r.Interrupted {
				t.Fatalf("duplicate onset emitted a second Interrupted: %+v", resps4)
			}
		}
	})

	t.Run("barge-in during thinking before first audio records nothing", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var (
			mu        sync.Mutex
			histories [][]string
			turn      atomic.Int32
		)
		turn1Blocked := make(chan struct{})
		var turn1CtxCanceled atomic.Bool

		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(llmCtx context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				mu.Lock()
				histories = append(histories, describeInternalContents(req.Contents))
				mu.Unlock()
				n := turn.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					if n == 1 {
						close(turn1Blocked)
						<-llmCtx.Done()
						turn1CtxCanceled.Store(true)
						return
					}
					yield(&model.LLMResponse{Content: genai.NewContentFromText("Sure.", genai.RoleModel)}, nil)
				}
			},
		}

		conn := newTestConnection(t, ctx, llm, nil, nil, nil)
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("hi", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(hi) error = %v", err)
		}
		<-turn1Blocked

		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart) error = %v", err)
		}
		resp, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv() error = %v", err)
		}
		if !resp.Interrupted || resp.TurnComplete || resp.OutputTranscription != nil || resp.ErrorCode != "" {
			t.Fatalf("barge-in response = %+v, want plain {Interrupted:true}", resp)
		}

		if err := conn.SendContent(ctx, genai.NewContentFromText("second", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(second) error = %v", err)
		}
		recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })

		if !turn1CtxCanceled.Load() {
			t.Errorf("Turn 1 context was not canceled on barge-in")
		}
		mu.Lock()
		defer mu.Unlock()
		wantTurn2 := []string{"user[text:hi]", "user[text:second]"}
		if len(histories) != 2 || !slices.Equal(histories[1], wantTurn2) {
			t.Errorf("Turn 2 Contents = %v, want %v", histories, wantTurn2)
		}
	})

	t.Run("barge-in during synthesis burst keeps heard prefix, clears rerunRequested, and drops pendingFunctionCall", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		clk := newFakeClock()
		var (
			mu        sync.Mutex
			histories [][]string
			turn      atomic.Int32
		)
		gateReached := make(chan struct{})

		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				mu.Lock()
				histories = append(histories, describeInternalContents(req.Contents))
				mu.Unlock()
				n := turn.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					if n == 1 {
						for _, s := range []string{"one ", "two ", "three ", "four ", "five "} {
							if !yield(&model.LLMResponse{
								Content: genai.NewContentFromText(s, genai.RoleModel),
								Partial: true,
							}, nil) {
								return
							}
						}
						yield(&model.LLMResponse{
							Content: &genai.Content{
								Role: genai.RoleModel,
								Parts: []*genai.Part{
									{FunctionCall: &genai.FunctionCall{Name: "get_weather"}},
								},
							},
						}, nil)
						return
					}
					yield(&model.LLMResponse{Content: genai.NewContentFromText("next-ok", genai.RoleModel)}, nil)
				}
			},
		}
		egress := bargeFuncEgress(func(egCtx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				if egCtx.Err() != nil {
					return
				}
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if chunk == "next-ok" {
						if !yield(AudioChunk{Blob: fastPCMBlob(chunk)}, nil) {
							return
						}
						if !yield(AgentSpokenOutput{Text: chunk}, nil) {
							return
						}
						continue
					}
					if !yield(AudioChunk{Blob: pcmBlobForMs(1000, 100)}, nil) {
						return
					}
					if !yield(AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
					if chunk == "five " {
						close(gateReached)
						<-egCtx.Done()
						return
					}
				}
			}
		})

		conn := newTestConnection(t, ctx, llm, nil, egress, clk)
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("start", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(start) error = %v", err)
		}
		<-gateReached

		// Queue a mid-turn rerun via SendContent before barge-in; barge-in must clear rerunRequested.
		if err := conn.SendContent(ctx, genai.NewContentFromText("queued-mid-turn", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(queued-mid-turn) error = %v", err)
		}

		// Advance clock to 2.5s: "one " (0..1000) and "two " (1000..2000) finished;
		// "three " (2000..3000) is 50% in -> 6 runes * 0.5 = 3.0 < 5 ("three") -> dropped.
		clk.Advance(2500 * time.Millisecond)
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart) error = %v", err)
		}

		resps := recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.Interrupted })
		if len(resps) < 2 {
			t.Fatalf("expected final OutputTranscription before Interrupted, got %+v", resps)
		}
		finalTx := resps[len(resps)-2]
		if finalTx.OutputTranscription == nil || !finalTx.OutputTranscription.Finished || finalTx.Partial || finalTx.OutputTranscription.Text != "one two " {
			t.Errorf("final OutputTranscription before Interrupted = %+v, want {Text:%q, Finished:true, Partial:false}", finalTx, "one two ")
		}
		for _, r := range resps {
			if r.TurnComplete {
				t.Errorf("unexpected TurnComplete on interrupted turn: %+v", r)
			}
			if len(slices.Collect(r.FunctionCalls())) > 0 {
				t.Errorf("pendingFunctionCall leaked on barge-in: %+v", r)
			}
		}

		// Verify queued rerun was cleared by barge-in (still only 1 LLM call).
		time.Sleep(60 * time.Millisecond)
		if got := turn.Load(); got != 1 {
			t.Fatalf("LLM calls after barge-in = %d, want 1 (rerunRequested should have been cleared)", got)
		}

		// Trigger Turn 2 and verify Turn 2 history carries "one two " and NO function call.
		if err := conn.SendContent(ctx, genai.NewContentFromText("after-barge", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(after-barge) error = %v", err)
		}
		recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })

		mu.Lock()
		defer mu.Unlock()
		wantTurn2 := []string{"user[text:start]", "user[text:queued-mid-turn]", "model[text:one two ]", "user[text:after-barge]"}
		if len(histories) != 2 || !slices.Equal(histories[1], wantTurn2) {
			t.Errorf("Turn 2 Contents = %v, want %v", histories, wantTurn2)
		}
	})

	t.Run("barge-in during post-synthesis playback hold keeps heard prefix without TurnComplete", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		clk := newFakeClock()
		var (
			mu        sync.Mutex
			histories [][]string
			turn      atomic.Int32
		)
		synthDone := make(chan struct{})

		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				mu.Lock()
				histories = append(histories, describeInternalContents(req.Contents))
				mu.Unlock()
				n := turn.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					if n == 1 {
						for _, s := range []string{"one ", "two ", "three ", "four ", "five "} {
							if !yield(&model.LLMResponse{Content: genai.NewContentFromText(s, genai.RoleModel), Partial: true}, nil) {
								return
							}
						}
						return
					}
					yield(&model.LLMResponse{Content: genai.NewContentFromText("after", genai.RoleModel)}, nil)
				}
			},
		}
		egress := bargeFuncEgress(func(egCtx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				if egCtx.Err() != nil {
					return
				}
				isTurn1 := false
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if chunk == "after" {
						if !yield(AudioChunk{Blob: fastPCMBlob(chunk)}, nil) {
							return
						}
						if !yield(AgentSpokenOutput{Text: chunk}, nil) {
							return
						}
						continue
					}
					isTurn1 = true
					if !yield(AudioChunk{Blob: pcmBlobForMs(60000, 10)}, nil) {
						return
					}
					if !yield(AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
				}
				if isTurn1 {
					close(synthDone)
				}
			}
		})

		conn := newTestConnection(t, ctx, llm, nil, egress, clk)
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("q1", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(q1) error = %v", err)
		}
		<-synthDone
		// Drain the 10 synthesis events (5 audio + 5 partial output transcriptions).
		for range 10 {
			r, err := conn.Recv(ctx)
			if err != nil {
				t.Fatalf("Recv() error = %v", err)
			}
			if r.TurnComplete {
				t.Fatalf("turn completed prematurely before playback hold elapsed: %+v", r)
			}
		}

		// Advance clock to 150s (2.5 sentences of 60s each -> "one two ").
		clk.Advance(150 * time.Second)
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart) error = %v", err)
		}

		finalTx, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv(finalTx) error = %v", err)
		}
		if finalTx.OutputTranscription == nil || !finalTx.OutputTranscription.Finished || finalTx.Partial || finalTx.OutputTranscription.Text != "one two " {
			t.Fatalf("final OutputTranscription = %+v, want %q", finalTx, "one two ")
		}
		interrupted, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv(interrupted) error = %v", err)
		}
		if !interrupted.Interrupted || interrupted.TurnComplete {
			t.Fatalf("interrupted = %+v, want {Interrupted:true, TurnComplete:false}", interrupted)
		}

		if err := conn.SendContent(ctx, genai.NewContentFromText("q2", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(q2) error = %v", err)
		}
		recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })

		mu.Lock()
		defer mu.Unlock()
		wantTurn2 := []string{"user[text:q1]", "model[text:one two ]", "user[text:q2]"}
		if len(histories) != 2 || !slices.Equal(histories[1], wantTurn2) {
			t.Errorf("Turn 2 Contents = %v, want %v", histories, wantTurn2)
		}
	})

	t.Run("post-TTS-failure playback hold interrupts on barge-in and fails cleanly without barge-in", func(t *testing.T) {
		t.Run("with barge-in during post-failure playback hold", func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()

			clk := newFakeClock()
			var (
				mu        sync.Mutex
				histories [][]string
				turn      atomic.Int32
			)
			ttsFailed := make(chan struct{})

			llm := &bargeFuncLLM{
				name: "gemini-2.5-flash",
				fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
					mu.Lock()
					histories = append(histories, describeInternalContents(req.Contents))
					mu.Unlock()
					n := turn.Add(1)
					return func(yield func(*model.LLMResponse, error) bool) {
						if n == 1 {
							for _, s := range []string{"one ", "two ", "three ", "four "} {
								if !yield(&model.LLMResponse{Content: genai.NewContentFromText(s, genai.RoleModel), Partial: true}, nil) {
									return
								}
							}
							return
						}
						yield(&model.LLMResponse{Content: genai.NewContentFromText("ok", genai.RoleModel)}, nil)
					}
				},
			}
			egress := bargeFuncEgress(func(egCtx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
				return func(yield func(EgressEvent, error) bool) {
					for chunk, err := range text {
						if err != nil {
							yield(nil, err)
							return
						}
						if chunk == "ok" {
							if !yield(AudioChunk{Blob: fastPCMBlob(chunk)}, nil) {
								return
							}
							if !yield(AgentSpokenOutput{Text: chunk}, nil) {
								return
							}
							continue
						}
						if chunk == "four " {
							close(ttsFailed)
							yield(nil, errors.New("tts boom"))
							return
						}
						if !yield(AudioChunk{Blob: pcmBlobForMs(60000, 10)}, nil) {
							return
						}
						if !yield(AgentSpokenOutput{Text: chunk}, nil) {
							return
						}
					}
				}
			})

			conn := newTestConnection(t, ctx, llm, nil, egress, clk)
			defer func() { _ = conn.Close() }()

			if err := conn.SendContent(ctx, genai.NewContentFromText("q1", genai.RoleUser), false); err != nil {
				t.Fatalf("SendContent(q1) error = %v", err)
			}
			<-ttsFailed
			// Drain 6 events (3 audio + 3 partial transcriptions).
			for range 6 {
				r, err := conn.Recv(ctx)
				if err != nil {
					t.Fatalf("Recv() error = %v", err)
				}
				if r.ErrorCode != "" || r.TurnComplete {
					t.Fatalf("premature failure/completion while audio still playing: %+v", r)
				}
			}

			// Advance to 90s: "one " (0..60s) finished, "two " (60..120s) halfway -> "one ".
			clk.Advance(90 * time.Second)
			if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
				t.Fatalf("SendRealtime(ActivityStart) error = %v", err)
			}
			finalTx, err := conn.Recv(ctx)
			if err != nil {
				t.Fatalf("Recv(finalTx) error = %v", err)
			}
			if finalTx.OutputTranscription == nil || !finalTx.OutputTranscription.Finished || finalTx.OutputTranscription.Text != "one " {
				t.Fatalf("final OutputTranscription = %+v, want %q", finalTx, "one ")
			}
			interrupted, err := conn.Recv(ctx)
			if err != nil {
				t.Fatalf("Recv(interrupted) error = %v", err)
			}
			if !interrupted.Interrupted || interrupted.TurnComplete || interrupted.ErrorCode != "" {
				t.Fatalf("interrupted = %+v, want plain {Interrupted:true}", interrupted)
			}

			if err := conn.SendContent(ctx, genai.NewContentFromText("q2", genai.RoleUser), false); err != nil {
				t.Fatalf("SendContent(q2) error = %v", err)
			}
			resps2 := recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })
			for _, r := range resps2 {
				if r.ErrorCode == cascadeTurnFailedCode {
					t.Fatalf("CASCADE_TURN_FAILED leaked after barge-in: %+v", resps2)
				}
			}

			mu.Lock()
			defer mu.Unlock()
			wantTurn2 := []string{"user[text:q1]", "model[text:one ]", "user[text:q2]"}
			if len(histories) != 2 || !slices.Equal(histories[1], wantTurn2) {
				t.Errorf("Turn 2 Contents = %v, want %v", histories, wantTurn2)
			}
		})

		t.Run("without barge-in completes playback hold and emits CASCADE_TURN_FAILED", func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()

			var (
				mu        sync.Mutex
				histories [][]string
				turn      atomic.Int32
			)
			llm := &bargeFuncLLM{
				name: "gemini-2.5-flash",
				fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
					mu.Lock()
					histories = append(histories, describeInternalContents(req.Contents))
					mu.Unlock()
					n := turn.Add(1)
					return func(yield func(*model.LLMResponse, error) bool) {
						if n == 1 {
							for _, s := range []string{"one ", "two ", "three ", "four "} {
								if !yield(&model.LLMResponse{Content: genai.NewContentFromText(s, genai.RoleModel), Partial: true}, nil) {
									return
								}
							}
							return
						}
						yield(&model.LLMResponse{Content: genai.NewContentFromText("recovered", genai.RoleModel)}, nil)
					}
				},
			}
			egress := bargeFuncEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
				return func(yield func(EgressEvent, error) bool) {
					for chunk, err := range text {
						if err != nil {
							yield(nil, err)
							return
						}
						if chunk == "recovered" {
							if !yield(AudioChunk{Blob: fastPCMBlob(chunk)}, nil) {
								return
							}
							if !yield(AgentSpokenOutput{Text: chunk}, nil) {
								return
							}
							continue
						}
						if chunk == "four " {
							yield(nil, errors.New("tts boom"))
							return
						}
						// 3 x 20ms = 60ms real playback hold.
						if !yield(AudioChunk{Blob: pcmBlobForMs(20, 1000)}, nil) {
							return
						}
						if !yield(AgentSpokenOutput{Text: chunk}, nil) {
							return
						}
					}
				}
			})

			conn := newTestConnection(t, ctx, llm, nil, egress, nil)
			defer func() { _ = conn.Close() }()

			start := time.Now()
			if err := conn.SendContent(ctx, genai.NewContentFromText("q1", genai.RoleUser), false); err != nil {
				t.Fatalf("SendContent(q1) error = %v", err)
			}
			resps := recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })
			if elapsed := time.Since(start); elapsed < 45*time.Millisecond {
				t.Errorf("post-failure playback hold returned too early: %v, want >= 45ms", elapsed)
			}
			if len(resps) < 2 {
				t.Fatalf("expected final transcription and CASCADE_TURN_FAILED, got %+v", resps)
			}
			finalTx := resps[len(resps)-2]
			if finalTx.OutputTranscription == nil || !finalTx.OutputTranscription.Finished || finalTx.OutputTranscription.Text != "one two three " {
				t.Errorf("final OutputTranscription = %+v, want %q", finalTx, "one two three ")
			}
			last := resps[len(resps)-1]
			if last.ErrorCode != cascadeTurnFailedCode || last.ErrorMessage != cascadeTurnFailedMessage || !last.TurnComplete {
				t.Errorf("last = %+v, want CASCADE_TURN_FAILED + TurnComplete", last)
			}

			if err := conn.SendContent(ctx, genai.NewContentFromText("q2", genai.RoleUser), false); err != nil {
				t.Fatalf("SendContent(q2) error = %v", err)
			}
			recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })

			mu.Lock()
			defer mu.Unlock()
			wantTurn2 := []string{"user[text:q1]", "model[text:one two three ]", "user[text:q2]"}
			if len(histories) != 2 || !slices.Equal(histories[1], wantTurn2) {
				t.Errorf("Turn 2 Contents = %v, want %v", histories, wantTurn2)
			}
		})

		t.Run("LLM iterator error during speaking holds playback and allows barge-in", func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()

			clk := newFakeClock()
			llmFailed := make(chan struct{})
			llm := &bargeFuncLLM{
				name: "gemini-2.5-flash",
				fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
					return func(yield func(*model.LLMResponse, error) bool) {
						if !yield(&model.LLMResponse{Content: genai.NewContentFromText("one ", genai.RoleModel), Partial: true}, nil) {
							return
						}
						if !yield(&model.LLMResponse{Content: genai.NewContentFromText("two ", genai.RoleModel), Partial: true}, nil) {
							return
						}
						close(llmFailed)
						yield(nil, errors.New("llm stream error"))
					}
				},
			}
			egress := bargeFuncEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
				return func(yield func(EgressEvent, error) bool) {
					for chunk, err := range text {
						if err != nil {
							return // swallow error; connection still tracks llmIterErr
						}
						if !yield(AudioChunk{Blob: pcmBlobForMs(60000, 10)}, nil) {
							return
						}
						if !yield(AgentSpokenOutput{Text: chunk}, nil) {
							return
						}
					}
				}
			})

			conn := newTestConnection(t, ctx, llm, nil, egress, clk)
			defer func() { _ = conn.Close() }()

			if err := conn.SendContent(ctx, genai.NewContentFromText("q1", genai.RoleUser), false); err != nil {
				t.Fatalf("SendContent(q1) error = %v", err)
			}
			<-llmFailed
			for range 4 {
				r, err := conn.Recv(ctx)
				if err != nil {
					t.Fatalf("Recv() error = %v", err)
				}
				if r.ErrorCode != "" || r.TurnComplete {
					t.Fatalf("premature failure while audio still playing: %+v", r)
				}
			}

			clk.Advance(90 * time.Second)
			if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
				t.Fatalf("SendRealtime(ActivityStart) error = %v", err)
			}
			finalTx, err := conn.Recv(ctx)
			if err != nil {
				t.Fatalf("Recv(finalTx) error = %v", err)
			}
			if finalTx.OutputTranscription == nil || finalTx.OutputTranscription.Text != "one " {
				t.Fatalf("final OutputTranscription = %+v, want %q", finalTx, "one ")
			}
			interrupted, err := conn.Recv(ctx)
			if err != nil {
				t.Fatalf("Recv(interrupted) error = %v", err)
			}
			if !interrupted.Interrupted || interrupted.ErrorCode != "" || interrupted.TurnComplete {
				t.Fatalf("interrupted = %+v, want plain {Interrupted:true}", interrupted)
			}
		})
	})

	t.Run("egress reading text in a separate goroutine cancels cleanly on barge-in without CASCADE_TURN_FAILED", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		chunkSent := make(chan struct{})
		readerDone := make(chan struct{})
		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(llmCtx context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					if !yield(&model.LLMResponse{Content: genai.NewContentFromText("Hello ", genai.RoleModel), Partial: true}, nil) {
						return
					}
					<-llmCtx.Done()
					yield(nil, llmCtx.Err())
				}
			},
		}
		egress := bargeFuncEgress(func(egCtx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				ch := make(chan string, 1)
				go func() {
					defer close(readerDone)
					defer close(ch)
					for chunk, err := range text {
						if err != nil {
							return
						}
						select {
						case ch <- chunk:
						case <-egCtx.Done():
							return
						}
					}
				}()
				chunk, ok := <-ch
				if !ok {
					return
				}
				if !yield(AudioChunk{Blob: pcmBlobForMs(60000, 10)}, nil) {
					return
				}
				if !yield(AgentSpokenOutput{Text: chunk}, nil) {
					return
				}
				close(chunkSent)
				<-egCtx.Done()
			}
		})

		conn := newTestConnection(t, ctx, llm, nil, egress, nil)
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("go", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(go) error = %v", err)
		}
		<-chunkSent
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart) error = %v", err)
		}
		resps := recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.Interrupted })
		for _, r := range resps {
			if r.ErrorCode != "" || r.TurnComplete {
				t.Errorf("unexpected error or TurnComplete on canceled separate-goroutine egress: %+v", r)
			}
		}
		select {
		case <-readerDone:
		case <-ctx.Done():
			t.Fatal("timed out waiting for separate egress text reader goroutine to exit")
		}
	})

	t.Run("barge-in during turn 1 wind-down interrupts queued turn 2 and coalesces pending SendContent", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var (
			mu        sync.Mutex
			histories [][]string
			llmCalls  atomic.Int32
		)
		turn1Speaking := make(chan struct{})
		turn1WindingDown := make(chan struct{})
		releaseWindDown := make(chan struct{})

		ingress := bargeFuncIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[IngressEvent, error] {
			return func(yield func(IngressEvent, error) bool) {
				for blob := range audio {
					if !yield(UserTurnFinished{Text: string(blob.Data)}, nil) {
						return
					}
				}
			}
		})
		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				n := llmCalls.Add(1)
				mu.Lock()
				histories = append(histories, describeInternalContents(req.Contents))
				mu.Unlock()
				return func(yield func(*model.LLMResponse, error) bool) {
					if n == 1 {
						yield(&model.LLMResponse{Content: genai.NewContentFromText("turn1-hold", genai.RoleModel)}, nil)
						return
					}
					yield(&model.LLMResponse{Content: genai.NewContentFromText("turn3-reply", genai.RoleModel)}, nil)
				}
			},
		}
		egress := bargeFuncEgress(func(egCtx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				if egCtx.Err() != nil {
					return
				}
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if chunk == "turn1-hold" {
						if !yield(AudioChunk{Blob: pcmBlobForMs(60000, 10)}, nil) {
							return
						}
						close(turn1Speaking)
						<-egCtx.Done()
						close(turn1WindingDown)
						<-releaseWindDown
						return
					}
					if !yield(AudioChunk{Blob: fastPCMBlob(chunk)}, nil) {
						return
					}
					if !yield(AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
				}
			}
		})

		conn := newTestConnection(t, ctx, llm, ingress, egress, nil)
		defer func() { _ = conn.Close() }()

		// Start Turn 1 and wait until it is actively speaking.
		if err := conn.SendContent(ctx, genai.NewContentFromText("turn1", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(turn1) error = %v", err)
		}
		<-turn1Speaking

		// First barge-in puts Turn 1 into wind-down (held on releaseWindDown).
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart #1) error = %v", err)
		}
		<-turn1WindingDown
		resps1 := recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.Interrupted })
		if !resps1[len(resps1)-1].Interrupted {
			t.Fatalf("expected first Interrupted, got %+v", resps1)
		}

		// Deliver Turn 2 via STT while Turn 1 is still winding down.
		if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("turn2")}); err != nil {
			t.Fatalf("SendRealtime(turn2) error = %v", err)
		}
		tx2, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv(turn2 InputTranscription) error = %v", err)
		}
		if tx2.InputTranscription == nil || tx2.InputTranscription.Text != "turn2" || !tx2.InputTranscription.Finished {
			t.Fatalf("expected Turn 2 InputTranscription, got %+v", tx2)
		}

		// Second barge-in immediately after Turn 2's InputTranscription while Turn 1 is STILL winding down.
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart #2) error = %v", err)
		}
		interrupted2, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv(Interrupted #2) error = %v", err)
		}
		if !interrupted2.Interrupted {
			t.Fatalf("expected second Interrupted, got %+v", interrupted2)
		}

		// Queue two back-to-back SendContent calls while Turn 1 is still winding down;
		// they must coalesce into a single Turn 3 rather than spawning a spurious Turn 4.
		if err := conn.SendContent(ctx, genai.NewContentFromText("turn3a", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(turn3a) error = %v", err)
		}
		if err := conn.SendContent(ctx, genai.NewContentFromText("turn3b", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(turn3b) error = %v", err)
		}

		close(releaseWindDown)

		recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })
		time.Sleep(60 * time.Millisecond)

		if got := llmCalls.Load(); got != 2 {
			t.Fatalf("llmCalls = %d, want 2 (Turn 1 + single coalesced Turn 3; Turn 2 must never call GenerateContent)", got)
		}
		mu.Lock()
		defer mu.Unlock()
		wantTurn3 := []string{"user[text:turn1]", "user[text:turn2]", "user[text:turn3a]", "user[text:turn3b]"}
		if len(histories) != 2 || !slices.Equal(histories[1], wantTurn3) {
			t.Errorf("Turn 3 Contents = %v, want %v", histories, wantTurn3)
		}
	})

	t.Run("pre-entry barge-in never invokes GenerateContent with a subsequent turn's content", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var (
			mu        sync.Mutex
			histories [][]string
			llmCalls  atomic.Int32
		)
		turn1Blocked := make(chan struct{})
		turn1WindingDown := make(chan struct{})
		releaseWindDown := make(chan struct{})

		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				n := llmCalls.Add(1)
				mu.Lock()
				histories = append(histories, describeInternalContents(req.Contents))
				mu.Unlock()
				return func(yield func(*model.LLMResponse, error) bool) {
					if n == 1 {
						yield(&model.LLMResponse{Content: genai.NewContentFromText("block-me", genai.RoleModel)}, nil)
						return
					}
					yield(&model.LLMResponse{Content: genai.NewContentFromText("answered", genai.RoleModel)}, nil)
				}
			},
		}
		egress := bargeFuncEgress(func(egCtx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				if egCtx.Err() != nil {
					return
				}
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if chunk == "block-me" {
						close(turn1Blocked)
						<-egCtx.Done()
						close(turn1WindingDown)
						<-releaseWindDown
						return
					}
					if !yield(AudioChunk{Blob: fastPCMBlob(chunk)}, nil) {
						return
					}
					if !yield(AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
				}
			}
		})

		conn := newTestConnection(t, ctx, llm, nil, egress, nil)
		defer func() { _ = conn.Close() }()

		// Put driveTurns inside Turn 1 wind-down, then execute back-to-back
		// SendContent("first") -> ActivityStart -> SendContent("second") before
		// driveTurns can enter runTurn for "first".
		if err := conn.SendContent(ctx, genai.NewContentFromText("setup", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(setup) error = %v", err)
		}
		<-turn1Blocked
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart setup) error = %v", err)
		}
		<-turn1WindingDown
		recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.Interrupted })

		if err := conn.SendContent(ctx, genai.NewContentFromText("first", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(first) error = %v", err)
		}
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart first) error = %v", err)
		}
		if err := conn.SendContent(ctx, genai.NewContentFromText("second", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(second) error = %v", err)
		}
		close(releaseWindDown)

		recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.Interrupted })
		recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })

		if got := llmCalls.Load(); got != 2 {
			t.Fatalf("llmCalls = %d, want 2 (setup + second; canceled first must never invoke GenerateContent)", got)
		}
		mu.Lock()
		defer mu.Unlock()
		want := []string{"user[text:setup]", "user[text:first]", "user[text:second]"}
		if len(histories) != 2 || !slices.Equal(histories[1], want) {
			t.Errorf("second LLM call Contents = %v, want %v", histories, want)
		}

		// Also verify direct pre-canceled runTurn entry does not call Synthesize or
		// GenerateContent even when egress ranges over text without checking ctx first.
		var directCalls, directEgressCalls atomic.Int32
		directConn := newTestConnection(t, ctx, &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				directCalls.Add(1)
				return func(_ func(*model.LLMResponse, error) bool) {}
			},
		}, nil, bargeFuncEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			directEgressCalls.Add(1)
			return func(_ func(EgressEvent, error) bool) {
				for _, err := range text {
					if err != nil {
						return
					}
				}
			}
		}), nil)
		defer func() { _ = directConn.Close() }()

		directConn.mu.Lock()
		h := directConn.beginTurnLocked()
		directConn.turnCanceled = true
		directConn.mu.Unlock()
		h.cancel()
		directConn.runTurn(h.ctx, h.seq)
		if got := directEgressCalls.Load(); got != 0 {
			t.Errorf("canceled runTurn entry invoked Synthesize %d times, want 0", got)
		}
		if got := directCalls.Load(); got != 0 {
			t.Errorf("canceled runTurn entry invoked GenerateContent %d times, want 0", got)
		}
	})

	t.Run("rerunRequested cleared on pendingTurn claim and runTurn request snapshot", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		waitTurnIdle := func(c *cascadeLiveConnection) {
			t.Helper()
			for {
				c.mu.Lock()
				active := c.turnActive
				c.mu.Unlock()
				if !active {
					return
				}
				select {
				case <-ctx.Done():
					t.Fatal("timed out waiting for driveTurns to become idle")
				case <-time.After(time.Millisecond):
				}
			}
		}

		// newPausedWhiteBoxConn builds a cascadeLiveConnection whose driveTurns
		// loop has not started yet, so white-box tests can set internal turn
		// fields without racing driveTurns' initial idle iteration.
		newPausedWhiteBoxConn := func(llm model.LLM) (*cascadeLiveConnection, func()) {
			connCtx, connCancel := context.WithCancel(context.WithoutCancel(ctx))
			c := &cascadeLiveConnection{
				llmReq: &model.LLMRequest{},
				llm:    llm,
				ingress: bargeFuncIngress(func(_ context.Context, _ iter.Seq[*genai.Blob]) iter.Seq2[IngressEvent, error] {
					return func(func(IngressEvent, error) bool) {}
				}),
				egress: bargeFuncEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
					return func(yield func(EgressEvent, error) bool) {
						for chunk, err := range text {
							if err != nil {
								yield(nil, err)
								return
							}
							if !yield(AudioChunk{Blob: fastPCMBlob(chunk)}, nil) {
								return
							}
							if !yield(AgentSpokenOutput{Text: chunk}, nil) {
								return
							}
						}
					}
				}),
				ctx:      connCtx,
				cancel:   connCancel,
				now:      time.Now,
				phase:    phaseListening,
				turnWake: make(chan struct{}, 1),
			}
			started := false
			startLoop := func() {
				if !started {
					started = true
					c.wg.Add(1)
					go c.driveTurns()
				}
			}
			return c, startLoop
		}

		// Case 1: claiming a pendingTurn in beginTurnLocked while phaseListening
		// and rerunRequested is set must clear rerunRequested immediately.
		var (
			mu1        sync.Mutex
			histories1 [][]string
			llmCalls1  atomic.Int32
		)
		llm1 := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				llmCalls1.Add(1)
				mu1.Lock()
				histories1 = append(histories1, describeInternalContents(req.Contents))
				mu1.Unlock()
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("a2", genai.RoleModel)}, nil)
				}
			},
		}
		conn1, startLoop1 := newPausedWhiteBoxConn(llm1)
		defer func() {
			startLoop1()
			_ = conn1.Close()
		}()

		conn1.mu.Lock()
		conn1.contents = []*genai.Content{
			genai.NewContentFromText("q1", genai.RoleUser),
			genai.NewContentFromText("q2", genai.RoleUser),
			genai.NewContentFromText("a1", genai.RoleModel),
			genai.NewContentFromText("q3", genai.RoleUser),
		}
		conn1.turnActive = true
		conn1.phase = phaseListening
		conn1.rerunRequested = true
		wake := conn1.startReasoningLocked()
		gotPending := conn1.pendingTurn != nil
		gotRerunAfterClaim := conn1.rerunRequested
		conn1.mu.Unlock()

		if !wake || !gotPending {
			t.Fatalf("startReasoningLocked() wake=%v pending=%v, want true, true", wake, gotPending)
		}
		if gotRerunAfterClaim {
			t.Errorf("rerunRequested = true after startReasoningLocked claimed pendingTurn, want false")
		}

		startLoop1()
		conn1.signalTurnWake()
		recvUntil(t, ctx, conn1, func(r *model.LLMResponse) bool { return r.TurnComplete })
		waitTurnIdle(conn1)

		if got := llmCalls1.Load(); got != 1 {
			t.Fatalf("Case 1 llmCalls = %d, want 1 (stale rerunRequested must not trigger a spurious turn)", got)
		}
		mu1.Lock()
		want1 := []string{"user[text:q1]", "user[text:q2]", "model[text:a1]", "user[text:q3]"}
		if len(histories1) != 1 || !slices.Equal(histories1[0], want1) {
			t.Errorf("Case 1 Contents = %v, want [%v]", histories1, want1)
		}
		mu1.Unlock()

		// Case 2: an input arriving after driveTurns pops pendingTurn and before
		// runTurn snapshots buildRequestLocked sets rerunRequested, then runTurn
		// includes it in req.Contents and clears rerunRequested so zero spurious
		// turn fires.
		var (
			mu2        sync.Mutex
			histories2 [][]string
			llmCalls2  atomic.Int32
		)
		llm2 := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				llmCalls2.Add(1)
				mu2.Lock()
				histories2 = append(histories2, describeInternalContents(req.Contents))
				mu2.Unlock()
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("reply1", genai.RoleModel)}, nil)
				}
			},
		}
		conn2, startLoop2 := newPausedWhiteBoxConn(llm2)
		defer func() {
			startLoop2()
			_ = conn2.Close()
		}()

		conn2.mu.Lock()
		conn2.contents = []*genai.Content{genai.NewContentFromText("msg1", genai.RoleUser)}
		h := conn2.beginTurnLocked()
		conn2.turnActive = true
		conn2.mu.Unlock()

		if err := conn2.SendContent(ctx, genai.NewContentFromText("msg2", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(msg2) error = %v", err)
		}
		conn2.mu.Lock()
		gotRerunBeforeRun := conn2.rerunRequested
		conn2.mu.Unlock()
		if !gotRerunBeforeRun {
			t.Fatalf("rerunRequested = false after SendContent in driveTurns-to-runTurn window, want true")
		}

		conn2.runTurn(h.ctx, h.seq)
		h.cancel()

		conn2.mu.Lock()
		gotRerunAfterRun := conn2.rerunRequested
		conn2.mu.Unlock()
		if gotRerunAfterRun {
			t.Errorf("rerunRequested = true after runTurn snapshotted msg2, want false")
		}

		startLoop2()
		conn2.signalTurnWake()
		recvUntil(t, ctx, conn2, func(r *model.LLMResponse) bool { return r.TurnComplete })
		waitTurnIdle(conn2)

		if got := llmCalls2.Load(); got != 1 {
			t.Fatalf("Case 2 llmCalls = %d, want 1 (msg2 was snapshotted by runTurn; zero spurious turn)", got)
		}
		mu2.Lock()
		want2 := []string{"user[text:msg1]", "user[text:msg2]"}
		if len(histories2) != 1 || !slices.Equal(histories2[0], want2) {
			t.Errorf("Case 2 Contents = %v, want [%v]", histories2, want2)
		}
		mu2.Unlock()
	})
}

func TestCascadeLiveConnection_HeardPrefixTruncationAndTimelineEdges(t *testing.T) {
	t.Run("straddled ASCII sentence keeps only finished words", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		clk := newFakeClock()
		var (
			mu        sync.Mutex
			histories [][]string
			turn      atomic.Int32
		)
		synthDone := make(chan struct{})

		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				mu.Lock()
				histories = append(histories, describeInternalContents(req.Contents))
				mu.Unlock()
				n := turn.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					if n == 1 {
						yield(&model.LLMResponse{Content: genai.NewContentFromText("alpha bravo charlie", genai.RoleModel)}, nil)
						return
					}
					yield(&model.LLMResponse{Content: genai.NewContentFromText("ok", genai.RoleModel)}, nil)
				}
			},
		}
		egress := bargeFuncEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if chunk == "ok" {
						if !yield(AudioChunk{Blob: fastPCMBlob(chunk)}, nil) {
							return
						}
						if !yield(AgentSpokenOutput{Text: chunk}, nil) {
							return
						}
						continue
					}
					if !yield(AudioChunk{Blob: pcmBlobForMs(3000, 100)}, nil) {
						return
					}
					if !yield(AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
					close(synthDone)
				}
			}
		})

		conn := newTestConnection(t, ctx, llm, nil, egress, clk)
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("q1", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(q1) error = %v", err)
		}
		<-synthDone
		for range 2 {
			if _, err := conn.Recv(ctx); err != nil {
				t.Fatalf("Recv() error = %v", err)
			}
		}

		clk.Advance(2000 * time.Millisecond)
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart) error = %v", err)
		}
		finalTx, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv(finalTx) error = %v", err)
		}
		if finalTx.OutputTranscription == nil || finalTx.OutputTranscription.Text != "alpha bravo" {
			t.Fatalf("heard prefix = %+v, want %q", finalTx, "alpha bravo")
		}
		interrupted, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv(interrupted) error = %v", err)
		}
		if !interrupted.Interrupted {
			t.Fatalf("expected Interrupted, got %+v", interrupted)
		}

		if err := conn.SendContent(ctx, genai.NewContentFromText("q2", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(q2) error = %v", err)
		}
		recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })

		mu.Lock()
		defer mu.Unlock()
		want := []string{"user[text:q1]", "model[text:alpha bravo]", "user[text:q2]"}
		if len(histories) != 2 || !slices.Equal(histories[1], want) {
			t.Errorf("Turn 2 Contents = %v, want %v", histories, want)
		}
	})

	t.Run("straddled multi-byte UTF-8 sentence counts runes not bytes", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		// "café naïve résumé": 17 runes (21 UTF-8 bytes).
		// At 0.5 -> rune budget = 8.5 ("café" ends at rune 4, "naïve" ends at rune 10 > 8.5) -> "café".
		// Byte-based math would give byte budget 10.5 (or 11) and keep "café naïve" or split a rune.
		if got := playedPrefix("café naïve résumé", 0.5); got != "café" {
			t.Errorf("playedPrefix(UTF-8, 0.5) = %q, want %q", got, "café")
		}

		clk := newFakeClock()
		synthDone := make(chan struct{})
		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("café naïve résumé", genai.RoleModel)}, nil)
				}
			},
		}
		egress := bargeFuncEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if !yield(AudioChunk{Blob: pcmBlobForMs(2000, 100)}, nil) {
						return
					}
					if !yield(AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
					close(synthDone)
				}
			}
		})

		conn := newTestConnection(t, ctx, llm, nil, egress, clk)
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("utf8", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent() error = %v", err)
		}
		<-synthDone
		for range 2 {
			if _, err := conn.Recv(ctx); err != nil {
				t.Fatalf("Recv() error = %v", err)
			}
		}

		clk.Advance(1000 * time.Millisecond)
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart) error = %v", err)
		}
		finalTx, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv(finalTx) error = %v", err)
		}
		if finalTx.OutputTranscription == nil || finalTx.OutputTranscription.Text != "café" {
			t.Fatalf("heard UTF-8 prefix = %+v, want %q", finalTx, "café")
		}
	})

	t.Run("trailing audio for next not-yet-finished sentence does not stretch last finished sentence endMs", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		clk := newFakeClock()
		trailingChunkSent := make(chan struct{})
		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("Hello there. ", genai.RoleModel)}, nil)
				}
			},
		}
		egress := bargeFuncEgress(func(egCtx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					// Sentence 1: 1000ms audio + AgentSpokenOutput (sentenceStartMs advances to 1000).
					if !yield(AudioChunk{Blob: pcmBlobForMs(1000, 100)}, nil) {
						return
					}
					if !yield(AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
					// Next sentence's audio starts streaming (500ms more -> turnAudioMs = 1500),
					// but its AgentSpokenOutput has not arrived yet.
					if !yield(AudioChunk{Blob: pcmBlobForMs(500, 100)}, nil) {
						return
					}
					close(trailingChunkSent)
					<-egCtx.Done()
					return
				}
			}
		})

		conn := newTestConnection(t, ctx, llm, nil, egress, clk)
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("go", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent() error = %v", err)
		}
		<-trailingChunkSent
		for range 3 {
			if _, err := conn.Recv(ctx); err != nil {
				t.Fatalf("Recv() error = %v", err)
			}
		}

		// Barge-in at 1250ms: sentence 1 ended at 1000ms (sentenceStartMs), NOT 1500ms (turnAudioMs).
		clk.Advance(1250 * time.Millisecond)
		if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
			t.Fatalf("SendRealtime(ActivityStart) error = %v", err)
		}
		finalTx, err := conn.Recv(ctx)
		if err != nil {
			t.Fatalf("Recv(finalTx) error = %v", err)
		}
		if finalTx.OutputTranscription == nil || finalTx.OutputTranscription.Text != "Hello there. " {
			t.Fatalf("heard prefix = %+v, want full %q", finalTx, "Hello there. ")
		}
	})

	t.Run("completed turn records full spoken text even when clock is frozen at zero", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		clk := newFakeClock()
		var (
			mu        sync.Mutex
			histories [][]string
			turn      atomic.Int32
		)
		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				mu.Lock()
				histories = append(histories, describeInternalContents(req.Contents))
				mu.Unlock()
				n := turn.Add(1)
				return func(yield func(*model.LLMResponse, error) bool) {
					if n == 1 {
						for _, s := range []string{"one ", "two ", "three "} {
							if !yield(&model.LLMResponse{Content: genai.NewContentFromText(s, genai.RoleModel), Partial: true}, nil) {
								return
							}
						}
						return
					}
					yield(&model.LLMResponse{Content: genai.NewContentFromText("done", genai.RoleModel)}, nil)
				}
			},
		}
		// Zero-length audio chunks so playback hold is 0ms while clock stays frozen at 0.
		egress := bargeFuncEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				for chunk, err := range text {
					if err != nil {
						yield(nil, err)
						return
					}
					if !yield(AudioChunk{Blob: &genai.Blob{MIMEType: "audio/pcm;rate=24000", Data: nil}}, nil) {
						return
					}
					if !yield(AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
				}
			}
		})

		conn := newTestConnection(t, ctx, llm, nil, egress, clk)
		defer func() { _ = conn.Close() }()

		if err := conn.SendContent(ctx, genai.NewContentFromText("q1", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(q1) error = %v", err)
		}
		resps := recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })
		var finalText string
		for _, r := range resps {
			if r.OutputTranscription != nil && r.OutputTranscription.Finished {
				finalText = r.OutputTranscription.Text
			}
		}
		if finalText != "one two three " {
			t.Errorf("completed turn final OutputTranscription = %q, want %q", finalText, "one two three ")
		}

		if err := conn.SendContent(ctx, genai.NewContentFromText("q2", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent(q2) error = %v", err)
		}
		recvUntil(t, ctx, conn, func(r *model.LLMResponse) bool { return r.TurnComplete })

		mu.Lock()
		defer mu.Unlock()
		want := []string{"user[text:q1]", "model[text:one two three ]", "user[text:q2]"}
		if len(histories) != 2 || !slices.Equal(histories[1], want) {
			t.Errorf("Turn 2 Contents = %v, want %v", histories, want)
		}
	})

	t.Run("Close during 60s playback hold unblocks immediately and joins goroutines", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		var turnExited atomic.Bool
		synthDone := make(chan struct{})
		llm := &bargeFuncLLM{
			name: "gemini-2.5-flash",
			fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{Content: genai.NewContentFromText("long", genai.RoleModel)}, nil)
				}
			},
		}
		egress := bargeFuncEgress(func(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
			return func(yield func(EgressEvent, error) bool) {
				defer turnExited.Store(true)
				for chunk, err := range text {
					if err != nil {
						return
					}
					if !yield(AudioChunk{Blob: pcmBlobForMs(60000, 10)}, nil) {
						return
					}
					if !yield(AgentSpokenOutput{Text: chunk}, nil) {
						return
					}
				}
				close(synthDone)
			}
		})

		conn := newTestConnection(t, ctx, llm, nil, egress, nil)
		if err := conn.SendContent(ctx, genai.NewContentFromText("hold", genai.RoleUser), false); err != nil {
			t.Fatalf("SendContent() error = %v", err)
		}
		<-synthDone
		for range 2 {
			if _, err := conn.Recv(ctx); err != nil {
				t.Fatalf("Recv() error = %v", err)
			}
		}

		start := time.Now()
		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
		if elapsed := time.Since(start); elapsed > 500*time.Millisecond {
			t.Errorf("Close() took %v during 60s playback hold, want <= 500ms", elapsed)
		}
		if !turnExited.Load() {
			t.Errorf("egress had not exited when Close() returned")
		}
		if _, err := conn.Recv(ctx); !errors.Is(err, model.ErrLiveConnectionClosed) {
			t.Errorf("post-Close Recv() = %v, want ErrLiveConnectionClosed", err)
		}
	})
}

func TestCascadeLiveConnection_PCMDurationRateValidation(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		blob *genai.Blob
		want float64
	}{
		{name: "NilBlob", blob: nil, want: 0.0},
		{name: "EmptyData", blob: &genai.Blob{MIMEType: "audio/pcm;rate=16000", Data: nil}, want: 0.0},
		{name: "ZeroRateFallsBackToDefault24000", blob: &genai.Blob{MIMEType: "audio/pcm;rate=0", Data: make([]byte, 48000)}, want: 1000.0},
		{name: "NegativeRateFallsBackToDefault24000", blob: &genai.Blob{MIMEType: "audio/pcm;rate=-16000", Data: make([]byte, 48000)}, want: 1000.0},
		{name: "MalformedRateFallsBackToDefault24000", blob: &genai.Blob{MIMEType: "audio/pcm;rate=bad", Data: make([]byte, 48000)}, want: 1000.0},
		{name: "MissingRateUsesDefault24000", blob: &genai.Blob{MIMEType: "audio/pcm", Data: make([]byte, 48000)}, want: 1000.0},
		{name: "TrimmedRate16000", blob: &genai.Blob{MIMEType: "audio/pcm; rate= 16000 ", Data: make([]byte, 32000)}, want: 1000.0},
		{name: "Rate1", blob: &genai.Blob{MIMEType: "audio/pcm;rate=1", Data: make([]byte, 12)}, want: 6000.0},
		{name: "Rate1e9", blob: &genai.Blob{MIMEType: "audio/pcm;rate=1000000000", Data: make([]byte, 6)}, want: 3e-6},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := pcmDurationMs(tc.blob)
			if math.IsNaN(got) || math.IsInf(got, 0) || math.Abs(got-tc.want) > 1e-9 {
				t.Errorf("pcmDurationMs(%+v) = %v, want %v", tc.blob, got, tc.want)
			}
		})
	}
}

func TestCascadeLiveConnection_BargeInConcurrentRaceFree(t *testing.T) {
	t.Run("InputTranscription transitions phase to thinking before reaching Recv", func(t *testing.T) {
		for iterIdx := range 20 {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			llm := &bargeFuncLLM{
				name: "gemini-2.5-flash",
				fn: func(llmCtx context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
					return func(_ func(*model.LLMResponse, error) bool) {
						<-llmCtx.Done()
					}
				},
			}
			conn := newTestConnection(t, ctx, llm, nil, nil, nil)
			if err := conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: []byte("hi")}); err != nil {
				cancel()
				_ = conn.Close()
				t.Fatalf("iter %d SendRealtime(audio) error = %v", iterIdx, err)
			}
			first, err := conn.Recv(ctx)
			if err != nil {
				cancel()
				_ = conn.Close()
				t.Fatalf("iter %d Recv(InputTranscription) error = %v", iterIdx, err)
			}
			if first.InputTranscription == nil || first.InputTranscription.Text != "hi" {
				cancel()
				_ = conn.Close()
				t.Fatalf("iter %d first = %+v, want InputTranscription(hi)", iterIdx, first)
			}
			if err := conn.SendRealtime(ctx, &genai.ActivityStart{}); err != nil {
				cancel()
				_ = conn.Close()
				t.Fatalf("iter %d SendRealtime(ActivityStart) error = %v", iterIdx, err)
			}
			second, err := conn.Recv(ctx)
			if err != nil {
				cancel()
				_ = conn.Close()
				t.Fatalf("iter %d Recv(Interrupted) error = %v", iterIdx, err)
			}
			if !second.Interrupted {
				cancel()
				_ = conn.Close()
				t.Fatalf("iter %d second = %+v, want {Interrupted:true}", iterIdx, second)
			}
			_ = conn.Close()
			cancel()
		}
	})

	t.Run("zero stale turn frames follow Interrupted and turns stay strictly serialized", func(t *testing.T) {
		for iterIdx := range 20 {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)

			var (
				activeLLM        atomic.Int32
				maxConcurrentLLM atomic.Int32
			)
			llm := &bargeFuncLLM{
				name: "gemini-2.5-flash",
				fn: func(llmCtx context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
					cur := activeLLM.Add(1)
					for {
						prev := maxConcurrentLLM.Load()
						if cur <= prev || maxConcurrentLLM.CompareAndSwap(prev, cur) {
							break
						}
					}
					tag := "T1"
					if len(req.Contents) > 0 {
						last := req.Contents[len(req.Contents)-1]
						if last != nil && len(last.Parts) > 0 && last.Parts[0] != nil && last.Parts[0].Text == "turn-2" {
							tag = "T2"
						}
					}
					return func(yield func(*model.LLMResponse, error) bool) {
						defer activeLLM.Add(-1)
						for j := range 20 {
							if llmCtx.Err() != nil {
								return
							}
							if !yield(&model.LLMResponse{
								Content: genai.NewContentFromText(fmt.Sprintf("%s-C%d ", tag, j), genai.RoleModel),
								Partial: true,
							}, nil) {
								return
							}
						}
					}
				},
			}
			egress := bargeFuncEgress(func(egCtx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
				return func(yield func(EgressEvent, error) bool) {
					if egCtx.Err() != nil {
						return
					}
					for chunk, err := range text {
						if err != nil || egCtx.Err() != nil {
							return
						}
						if !yield(AudioChunk{Blob: &genai.Blob{MIMEType: "audio/pcm;rate=1000000000", Data: []byte(chunk)}}, nil) {
							return
						}
						if !yield(AgentSpokenOutput{Text: chunk}, nil) {
							return
						}
					}
				}
			})

			conn := newTestConnection(t, ctx, llm, nil, egress, nil)
			if err := conn.SendContent(ctx, genai.NewContentFromText("turn-1", genai.RoleUser), false); err != nil {
				cancel()
				_ = conn.Close()
				t.Fatalf("iter %d SendContent error = %v", iterIdx, err)
			}

			// Fire ActivityStart concurrently while Turn 1 is rapidly emitting chunks.
			var bargeWG sync.WaitGroup
			bargeWG.Go(func() {
				_ = conn.SendRealtime(ctx, &genai.ActivityStart{})
			})

			// Collect responses until either Interrupted or TurnComplete, then verify
			// zero Turn 1 chunks arrive after Interrupted.
			sawInterrupted := false
			for {
				r, err := conn.Recv(ctx)
				if err != nil {
					cancel()
					_ = conn.Close()
					t.Fatalf("iter %d Recv error = %v", iterIdx, err)
				}
				if r.Interrupted {
					sawInterrupted = true
					break
				}
				if r.TurnComplete {
					break
				}
			}
			bargeWG.Wait()

			if sawInterrupted {
				if err := conn.SendContent(ctx, genai.NewContentFromText("turn-2", genai.RoleUser), false); err != nil {
					cancel()
					_ = conn.Close()
					t.Fatalf("iter %d SendContent(turn-2) error = %v", iterIdx, err)
				}
				for {
					r, err := conn.Recv(ctx)
					if err != nil {
						cancel()
						_ = conn.Close()
						t.Fatalf("iter %d Recv(after interrupt) error = %v", iterIdx, err)
					}
					if r.Content != nil && len(r.Content.Parts) == 1 && r.Content.Parts[0].InlineData != nil {
						if strings.HasPrefix(string(r.Content.Parts[0].InlineData.Data), "T1-") {
							cancel()
							_ = conn.Close()
							t.Fatalf("iter %d stale Turn 1 AudioChunk emitted after Interrupted: %q", iterIdx, string(r.Content.Parts[0].InlineData.Data))
						}
					}
					if r.OutputTranscription != nil && strings.HasPrefix(r.OutputTranscription.Text, "T1-") {
						cancel()
						_ = conn.Close()
						t.Fatalf("iter %d stale Turn 1 OutputTranscription emitted after Interrupted: %q", iterIdx, r.OutputTranscription.Text)
					}
					if r.TurnComplete {
						break
					}
				}
			}

			if err := conn.Close(); err != nil {
				cancel()
				t.Fatalf("iter %d Close() error = %v", iterIdx, err)
			}
			if got := maxConcurrentLLM.Load(); got > 1 {
				cancel()
				t.Fatalf("iter %d maxConcurrentLLM = %d, want <= 1", iterIdx, got)
			}
			cancel()
		}
	})

	t.Run("concurrent SendRealtime, UserSpeechStarted, SendContent, SendHistory, Recv, and Close are race-free", func(t *testing.T) {
		for range 5 {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)

			ingress := bargeFuncIngress(func(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[IngressEvent, error] {
				return func(yield func(IngressEvent, error) bool) {
					for blob := range audio {
						txt := string(blob.Data)
						if strings.HasPrefix(txt, "<barge>") {
							if !yield(UserSpeechStarted{}, nil) {
								return
							}
							if rest := strings.TrimPrefix(txt, "<barge>"); rest != "" {
								if !yield(UserTurnFinished{Text: rest}, nil) {
									return
								}
							}
							continue
						}
						if !yield(UserTurnFinished{Text: txt}, nil) {
							return
						}
					}
				}
			})
			var activeLLM, maxConcurrentLLM atomic.Int32
			llm := &bargeFuncLLM{
				name: "gemini-2.5-flash",
				fn: func(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
					cur := activeLLM.Add(1)
					for {
						prev := maxConcurrentLLM.Load()
						if cur <= prev || maxConcurrentLLM.CompareAndSwap(prev, cur) {
							break
						}
					}
					return func(yield func(*model.LLMResponse, error) bool) {
						defer activeLLM.Add(-1)
						yield(&model.LLMResponse{Content: genai.NewContentFromText("hello world", genai.RoleModel)}, nil)
					}
				},
			}

			conn := newTestConnection(t, ctx, llm, ingress, nil, nil)

			var readerWG sync.WaitGroup
			readerWG.Go(func() {
				for {
					if _, err := conn.Recv(ctx); err != nil {
						return
					}
				}
			})

			start := make(chan struct{})
			var workers sync.WaitGroup
			for i := range 24 {
				workers.Add(1)
				go func(id int) {
					defer workers.Done()
					<-start
					switch id % 6 {
					case 0:
						_ = conn.SendRealtime(ctx, &genai.ActivityStart{})
					case 1:
						_ = conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: fmt.Appendf(nil, "<barge>u-%d", id)})
					case 2:
						_ = conn.SendContent(ctx, genai.NewContentFromText(fmt.Sprintf("c-%d", id), genai.RoleUser), false)
					case 3:
						_ = conn.SendHistory(ctx, []*genai.Content{genai.NewContentFromText(fmt.Sprintf("h-%d", id), genai.RoleUser)})
					case 4:
						_ = conn.SendRealtime(ctx, &genai.Blob{MIMEType: "audio/pcm", Data: fmt.Appendf(nil, "a-%d", id)})
					case 5:
						_ = conn.SendAudioStreamEnd(ctx)
					}
				}(i)
			}
			close(start)
			workers.Wait()

			if err := conn.Close(); err != nil {
				cancel()
				t.Fatalf("Close() error = %v", err)
			}
			readerWG.Wait()
			if got := maxConcurrentLLM.Load(); got > 1 {
				cancel()
				t.Fatalf("maxConcurrentLLM = %d, want <= 1", got)
			}
			cancel()
		}
	})
}
