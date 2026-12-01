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
	"encoding/base64"
	"errors"
	"iter"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

func TestRunLive_GoAwayReconnectAndVoiceActivityEvents(t *testing.T) {
	var dials atomic.Int32
	client := startLiveServerWithSetupComplete(t, func(connNum int) string {
		return `{"setupComplete":{"sessionId":"live-s` + string(rune('0'+connNum)) + `"}}`
	}, func(connNum int, conn *websocket.Conn) {
		dials.Add(1)
		if connNum == 1 {
			if !writeFrames(t, conn,
				`{"sessionResumptionUpdate":{"newHandle":"h-goaway","resumable":true}}`,
				`{"voiceActivity":{"voiceActivityType":"ACTIVITY_START"}}`,
				`{"goAway":{"timeLeft":"3s"}}`,
			) {
				return
			}
			blockUntilClientCloses(conn)
			return
		}
		if writeFrames(t, conn, serverContentThanks) {
			blockUntilClientCloses(conn)
		}
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: liveOnlyProcessors,
		reconnect:         testLiveReconnectPolicy(3, 10),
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

	events := pullLiveUntil(t, next, func(ev *session.Event) bool {
		return ev.TurnComplete
	})
	cancelAndDrainLive(cancel, next)

	if got := dials.Load(); got != 2 {
		t.Fatalf("dial count = %d, want 2 after GoAway reconnect", got)
	}
	sawVoiceActivity := false
	for _, ev := range events {
		if ev.GoAway != nil {
			t.Errorf("GoAway leaked as session event: %+v", ev)
		}
		if ev.VoiceActivity != nil {
			sawVoiceActivity = true
			if ev.LiveSessionID != "" {
				t.Errorf("standalone VoiceActivity event LiveSessionID = %q, want empty", ev.LiveSessionID)
			}
		}
	}
	if !sawVoiceActivity {
		t.Errorf("expected VoiceActivity event in stream")
	}
}

func TestRunLive_BargeInFlushAndVisualFrameZipArchive(t *testing.T) {
	audioB64 := base64.StdEncoding.EncodeToString([]byte{1, 2, 3, 4})
	userFrameReceived := make(chan struct{})
	client := startLiveServerWithSetupComplete(t, func(int) string {
		return `{"setupComplete":{"sessionId":"s-blob"}}`
	}, func(_ int, conn *websocket.Conn) {
		for range 2 {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
		close(userFrameReceived)
		if !writeFrames(t, conn,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"`+audioB64+`"}}]}}}`,
			`{"serverContent":{"interrupted":true}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"done"}]},"turnComplete":true}}`,
		) {
			return
		}
		blockUntilClientCloses(conn)
	})

	artSvc := artifact.InMemoryService()
	sessSvc := session.InMemoryService()
	created, err := sessSvc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u1", SessionID: "s1"})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	liveCfg := &agent.LiveRunConfig{SaveLiveBlob: true}
	baseCtx, cancel := context.WithCancel(runconfig.ToContext(t.Context(), &runconfig.RunConfig{
		StreamingMode: runconfig.StreamingModeBidi,
		Live:          liveCfg,
	}))
	defer cancel()
	ctx := icontext.NewInvocationContext(baseCtx, icontext.InvocationContextParams{
		Session: created.Session,
		Agent:   &mockAgent{name: "live_agent"},
		Artifacts: &artifactinternal.Artifacts{
			Service:   artSvc,
			AppName:   "app",
			UserID:    "u1",
			SessionID: "s1",
		},
	})

	f := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: liveOnlyProcessors,
	}
	liveSess, seq, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = liveSess.Close() }()

	if err := liveSess.Send(agent.LiveRequest{RealtimeInput: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{9, 8}}}); err != nil {
		t.Fatalf("Send audio: %v", err)
	}
	if err := liveSess.Send(agent.LiveRequest{RealtimeInput: &genai.Blob{MIMEType: "image/jpeg", Data: []byte{0xff, 0xd8, 0xff}}}); err != nil {
		t.Fatalf("Send image: %v", err)
	}
	<-userFrameReceived

	next, stop := iter.Pull2(seq)
	defer stop()
	events := pullLiveUntil(t, next, func(ev *session.Event) bool {
		return ev.TurnComplete
	})
	cancelAndDrainLive(cancel, next)

	var kinds []string
	for _, ev := range events {
		switch {
		case ev.Interrupted:
			kinds = append(kinds, "interrupted")
		case ev.Content != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0].FileData != nil:
			uri := ev.Content.Parts[0].FileData.FileURI
			switch {
			case strings.Contains(uri, "output_audio"):
				kinds = append(kinds, "flush_model_audio")
			case strings.Contains(uri, "input_audio"):
				kinds = append(kinds, "flush_user_audio")
			case strings.Contains(uri, "input_visual"):
				kinds = append(kinds, "flush_user_visual")
			}
		case ev.TurnComplete:
			kinds = append(kinds, "turn_complete")
		}
	}
	wantOrder := []string{"interrupted", "flush_model_audio", "flush_user_audio", "flush_user_visual", "turn_complete"}
	if diff := cmp.Diff(wantOrder, kinds); diff != "" {
		t.Errorf("barge-in and turn-complete flush event order mismatch (-want +got):\n%s", diff)
	}
}

func TestStopStreaming_NonStringErrorAndTimeoutStatus(t *testing.T) {
	sess := newLiveSessionImpl()
	if _, err := stopStreaming(t.Context(), sess, 123); err == nil || !strings.Contains(err.Error(), "stop_streaming requires a string function_name") {
		t.Errorf("stopStreaming(non-string) err = %v, want non-string function_name error", err)
	}

	// Register a task whose done channel stays open across a short deadline.
	stuckDone := make(chan struct{})
	var canceled atomic.Bool
	sess.RegisterStreamingTool("slow_stream", "c1", func() { canceled.Store(true) }, stuckDone)
	res, err := stopStreaming(t.Context(), sess, "slow_stream")
	if err != nil {
		t.Fatalf("stopStreaming(slow_stream) err = %v", err)
	}
	if !canceled.Load() {
		t.Errorf("expected cancel to be called on slow_stream")
	}
	if got := res["status"]; got != "The task is not cancelled yet for slow_stream." {
		t.Errorf("status = %v, want timeout status", got)
	}
	close(stuckDone)
	sess.UnregisterStreamingTool("slow_stream", stuckDone)
}

func TestOutputSchemaProcessor_SkippedInLiveRun(t *testing.T) {
	dummyTool, err := functiontool.New(functiontool.Config{Name: "t1", Description: "d"}, func(agent.Context, struct{}) (map[string]any, error) {
		return map[string]any{"ok": true}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	baseAgent := utils.Must(agent.New(agent.Config{Name: "schema_agent"}))
	ag := &mockLLMAgent{
		Agent: baseAgent,
		s: &State{
			Model:        &mockLLM{name: "gemini-2.5-flash"},
			OutputSchema: &genai.Schema{Type: genai.TypeObject},
			Tools:        []tool.Tool{dummyTool},
		},
	}
	f := &Flow{
		Model:             &mockLLM{name: "gemini-2.5-flash"},
		RequestProcessors: []func(agent.InvocationContext, *model.LLMRequest, *Flow) iter.Seq2[*session.Event, error]{basicRequestProcessor, outputSchemaRequestProcessor},
	}
	baseCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent: ag,
	})
	liveCtx := withLiveSettings(baseCtx, f, &agent.LiveRunConfig{})
	req := &model.LLMRequest{Model: "gemini-2.5-flash"}
	for _, procErr := range f.preprocess(liveCtx, req) {
		if procErr != nil && !errors.Is(procErr, context.Canceled) {
			t.Fatalf("preprocess(liveCtx) error = %v", procErr)
		}
	}
	if req.Config != nil && req.Config.ResponseSchema != nil {
		t.Errorf("live request Config.ResponseSchema = %+v, want nil", req.Config.ResponseSchema)
	}
	if _, packed := req.Tools["set_model_response"]; packed {
		t.Errorf("live request packed set_model_response tool, want skipped")
	}
}
