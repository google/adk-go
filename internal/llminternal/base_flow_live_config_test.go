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
	"iter"
	"maps"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// namedFakeLiveModel is fakeLiveModel with a configurable model name, for
// behavior that depends on the Live model family.
type namedFakeLiveModel struct {
	fakeLiveModel
	name string
}

func (m *namedFakeLiveModel) Name() string { return m.name }

// liveSetupFields runs RunLive for modelName with live, captures the setup
// frame the client sends to a fake Live server, and returns every
// realtimeInputConfig, proactivity and enableAffectiveDialog value in it,
// wherever the backend nests them. If requestModel is set, a request
// processor writes it to the request's Model before the live config is built.
func liveSetupFields(t *testing.T, modelName, requestModel string, live *agent.LiveRunConfig) map[string]any {
	t.Helper()
	setup := make(chan []byte, 1)
	var upgrader websocket.Upgrader
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		_, frame, err := conn.ReadMessage()
		if err != nil {
			return
		}
		select {
		case setup <- frame:
		default:
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		blockUntilClientCloses(conn)
	}))
	t.Cleanup(ts.Close)
	client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("NewClient failed: %v", err)
	}

	testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
	if err != nil {
		t.Fatalf("agent.New failed: %v", err)
	}
	baseCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	ctx := icontext.NewInvocationContext(
		runconfig.ToContext(baseCtx, &runconfig.RunConfig{
			StreamingMode: runconfig.StreamingModeBidi,
			Live:          live,
		}),
		icontext.InvocationContextParams{Agent: testAgent},
	)
	processors := []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor}
	if requestModel != "" {
		processors = append(processors, func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
			req.Model = requestModel
			return func(yield func(*session.Event, error) bool) {}
		})
	}
	f := &Flow{
		Model:             &namedFakeLiveModel{fakeLiveModel: fakeLiveModel{client: client}, name: modelName},
		RequestProcessors: processors,
	}
	sess, _, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	var frame []byte
	select {
	case frame = <-setup:
	case <-time.After(10 * time.Second):
		t.Fatal("no setup frame within 10s")
	}
	var msg any
	if err := json.Unmarshal(frame, &msg); err != nil {
		t.Fatalf("setup frame is not JSON: %v\n%s", err, frame)
	}
	got := map[string]any{}
	collectLiveSetupFields(msg, got)
	return got
}

func collectLiveSetupFields(v any, out map[string]any) {
	switch v := v.(type) {
	case map[string]any:
		for k, child := range v {
			switch k {
			case "realtimeInputConfig", "proactivity", "enableAffectiveDialog":
				out[k] = child
			}
			collectLiveSetupFields(child, out)
		}
	case []any:
		for _, child := range v {
			collectLiveSetupFields(child, out)
		}
	}
}

// TestRunLiveSendsLiveRunConfigFields checks that RealtimeInputConfig,
// EnableAffectiveDialog and Proactivity from LiveRunConfig reach the setup
// message, and that the last two are left out for the models IsGemini3xLive
// matches.
func TestRunLiveSendsLiveRunConfigFields(t *testing.T) {
	live := func() *agent.LiveRunConfig {
		return &agent.LiveRunConfig{
			RealtimeInputConfig: &genai.RealtimeInputConfig{
				AutomaticActivityDetection: &genai.AutomaticActivityDetection{
					Disabled:               true,
					EndOfSpeechSensitivity: genai.EndSensitivityHigh,
					SilenceDurationMs:      new(int32(300)),
				},
			},
			EnableAffectiveDialog: true,
			Proactivity:           &genai.ProactivityConfig{ProactiveAudio: new(true)},
		}
	}
	wantRealtime := map[string]any{
		"automaticActivityDetection": map[string]any{
			"disabled":               true,
			"endOfSpeechSensitivity": "END_SENSITIVITY_HIGH",
			"silenceDurationMs":      float64(300),
		},
	}
	tests := []struct {
		name         string
		model        string
		requestModel string
		live         *agent.LiveRunConfig
		want         map[string]any
	}{
		{
			name:  "gemini 2.5 live",
			model: "gemini-live-2.5-flash-preview",
			live:  live(),
			want: map[string]any{
				"realtimeInputConfig":   wantRealtime,
				"enableAffectiveDialog": true,
				"proactivity":           map[string]any{"proactiveAudio": true},
			},
		},
		{
			name:  "gemini 3.x live",
			model: "gemini-3.1-flash-live-preview",
			live:  live(),
			want:  map[string]any{"realtimeInputConfig": wantRealtime},
		},
		{
			name:  "gemini 3.x live by resource name",
			model: "projects/p/locations/us-central1/publishers/google/models/gemini-3.1-flash-live-preview",
			live:  live(),
			want:  map[string]any{"realtimeInputConfig": wantRealtime},
		},
		{
			// Live Translate is not treated as a 3.x Live model.
			name:  "gemini 3.5 live translate",
			model: "gemini-3.5-live-translate-preview",
			live:  live(),
			want: map[string]any{
				"realtimeInputConfig":   wantRealtime,
				"enableAffectiveDialog": true,
				"proactivity":           map[string]any{"proactiveAudio": true},
			},
		},
		{
			// The connection is opened for the Flow's model, so the guard
			// follows it even when a request processor rewrites req.Model.
			name:         "request model rewritten to gemini 3.x live",
			model:        "gemini-live-2.5-flash-preview",
			requestModel: "gemini-3.1-flash-live-preview",
			live:         live(),
			want: map[string]any{
				"realtimeInputConfig":   wantRealtime,
				"enableAffectiveDialog": true,
				"proactivity":           map[string]any{"proactiveAudio": true},
			},
		},
		{
			name:         "request model rewritten away from gemini 3.x live",
			model:        "gemini-3.1-flash-live-preview",
			requestModel: "gemini-live-2.5-flash-preview",
			live:         live(),
			want:         map[string]any{"realtimeInputConfig": wantRealtime},
		},
		// Each field is set on its own as well, so that dropping one of them
		// cannot hide behind another being set.
		{
			name:  "realtime input config only",
			model: "gemini-live-2.5-flash-preview",
			live:  &agent.LiveRunConfig{RealtimeInputConfig: live().RealtimeInputConfig},
			want:  map[string]any{"realtimeInputConfig": wantRealtime},
		},
		{
			name:  "affective dialog only",
			model: "gemini-live-2.5-flash-preview",
			live:  &agent.LiveRunConfig{EnableAffectiveDialog: true},
			want:  map[string]any{"enableAffectiveDialog": true},
		},
		{
			name:  "proactivity only",
			model: "gemini-live-2.5-flash-preview",
			live: &agent.LiveRunConfig{
				Proactivity: &genai.ProactivityConfig{ProactiveAudio: new(true)},
			},
			want: map[string]any{"proactivity": map[string]any{"proactiveAudio": true}},
		},
		{
			name:  "unset",
			model: "gemini-live-2.5-flash-preview",
			live:  &agent.LiveRunConfig{},
			want:  map[string]any{},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			baseline, _ := runLiveStacks()
			got := liveSetupFields(t, tc.model, tc.requestModel, tc.live)
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
			}
			assertNoRunLiveLeak(t, baseline)
		})
	}
}

func TestCloneLiveRunConfig(t *testing.T) {
	t.Run("nil", func(t *testing.T) {
		checkCopy(t, (*agent.LiveRunConfig)(nil), CloneLiveRunConfig)
	})
	t.Run("zero value", func(t *testing.T) {
		checkCopy(t, &agent.LiveRunConfig{}, CloneLiveRunConfig)
	})
	t.Run("empty non-nil slice", func(t *testing.T) {
		checkCopy(t, &agent.LiveRunConfig{ResponseModalities: []genai.Modality{}}, CloneLiveRunConfig)
	})
	t.Run("every field set", func(t *testing.T) {
		checkCopy(t, fillAll[agent.LiveRunConfig](t, map[string]bool{}), CloneLiveRunConfig)
	})
}

func TestRunLiveClonesLiveRunConfigSynchronously(t *testing.T) {
	baseline, _ := runLiveStacks()

	setupCh := make(chan []byte, 1)
	client, _, _ := startLiveServerWithSetup(t, func(_ int, frame []byte) {
		select {
		case setupCh <- frame:
		default:
		}
	}, func(_ int, conn *websocket.Conn) {
		blockUntilClientCloses(conn)
	})

	gate := make(chan struct{})
	live := &agent.LiveRunConfig{
		ResponseModalities: []genai.Modality{genai.ModalityAudio},
		SpeechConfig: &genai.SpeechConfig{
			LanguageCode: "en-US",
			VoiceConfig: &genai.VoiceConfig{
				PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{VoiceName: "Puck"},
			},
		},
		InputAudioTranscription:  &genai.AudioTranscriptionConfig{LanguageCodes: []string{"en-US"}},
		OutputAudioTranscription: &genai.AudioTranscriptionConfig{LanguageCodes: []string{"en-US"}},
		RealtimeInputConfig: &genai.RealtimeInputConfig{
			AutomaticActivityDetection: &genai.AutomaticActivityDetection{Disabled: true},
		},
		EnableAffectiveDialog: true,
		Proactivity:           &genai.ProactivityConfig{ProactiveAudio: new(true)},
		SessionResumption:     &genai.SessionResumptionConfig{Handle: "caller-handle"},
	}

	testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
	if err != nil {
		t.Fatalf("agent.New failed: %v", err)
	}
	baseCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	ctx := icontext.NewInvocationContext(
		runconfig.ToContext(baseCtx, &runconfig.RunConfig{
			StreamingMode: runconfig.StreamingModeBidi,
			Live:          live,
		}),
		icontext.InvocationContextParams{Agent: testAgent},
	)
	f := &Flow{
		Model: &namedFakeLiveModel{fakeLiveModel: fakeLiveModel{client: client}, name: "gemini-live-2.5-flash-preview"},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
			func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
				<-gate
				req.Config = &genai.GenerateContentConfig{}
				return func(yield func(*session.Event, error) bool) {}
			},
		},
	}
	sess, _, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	// Mutate every setup-frame field on the caller's LiveRunConfig right after
	// RunLive returns, before preprocessing finishes.
	live.ResponseModalities[0] = genai.ModalityText
	live.SpeechConfig.LanguageCode = "mutated"
	live.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName = "Mutated"
	live.InputAudioTranscription.LanguageCodes[0] = "mutated"
	live.OutputAudioTranscription.LanguageCodes[0] = "mutated"
	live.RealtimeInputConfig.AutomaticActivityDetection.Disabled = false
	live.EnableAffectiveDialog = false
	*live.Proactivity.ProactiveAudio = false
	live.SessionResumption.Handle = "mutated-handle"
	close(gate)

	var frame []byte
	select {
	case frame = <-setupCh:
	case <-time.After(10 * time.Second):
		t.Fatal("no setup frame within 10s")
	}
	_ = sess.Close()

	var raw map[string]any
	if err := json.Unmarshal(frame, &raw); err != nil {
		t.Fatalf("setup frame is not JSON: %v\n%s", err, frame)
	}
	setup, _ := raw["setup"].(map[string]any)
	got := make(map[string]any)
	if gc, ok := setup["generationConfig"].(map[string]any); ok {
		maps.Copy(got, gc)
	}
	for k, v := range setup {
		if k == "model" || k == "generationConfig" || k == "systemInstruction" || k == "tools" {
			continue
		}
		got[k] = v
	}

	want := map[string]any{
		"responseModalities": []any{"AUDIO"},
		"speechConfig": map[string]any{
			"languageCode": "en-US",
			"voiceConfig": map[string]any{
				"prebuiltVoiceConfig": map[string]any{"voiceName": "Puck"},
			},
		},
		"inputAudioTranscription":  map[string]any{"languageCodes": []any{"en-US"}},
		"outputAudioTranscription": map[string]any{"languageCodes": []any{"en-US"}},
		"realtimeInputConfig": map[string]any{
			"automaticActivityDetection": map[string]any{"disabled": true},
		},
		"enableAffectiveDialog": true,
		"proactivity":           map[string]any{"proactiveAudio": true},
		"sessionResumption":     map[string]any{"handle": "caller-handle"},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("setup fields saw post-start caller mutation (-want +got):\n%s", diff)
	}
	assertNoRunLiveLeak(t, baseline)
}

type recordingArtifacts struct {
	mu    sync.Mutex
	names []string
}

func (a *recordingArtifacts) Save(_ context.Context, name string, _ *genai.Part) (*artifact.SaveResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.names = append(a.names, name)
	return &artifact.SaveResponse{Version: 1}, nil
}

func (a *recordingArtifacts) List(context.Context) (*artifact.ListResponse, error) { return nil, nil }

func (a *recordingArtifacts) Load(context.Context, string) (*artifact.LoadResponse, error) {
	return nil, nil
}

func (a *recordingArtifacts) LoadVersion(context.Context, string, *int64) (*artifact.LoadResponse, error) {
	return nil, nil
}

func (a *recordingArtifacts) count() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.names)
}

func TestRunLiveSaveLiveBlobSnapshotIsolation(t *testing.T) {
	const audioTurn = `{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"AQID"}}],"role":"model"},"turnComplete":true}}`

	tests := []struct {
		name           string
		initialSave    bool
		mutatedSave    bool
		wantSavedCount int
	}{
		{
			name:           "true at start stays true when mutated to false after RunLive returns",
			initialSave:    true,
			mutatedSave:    false,
			wantSavedCount: 1,
		},
		{
			name:           "false at start stays false when mutated to true after RunLive returns",
			initialSave:    false,
			mutatedSave:    true,
			wantSavedCount: 0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			baseline, _ := runLiveStacks()

			client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(audioTurn))
				// Second turn guarantees the TurnComplete flush check for
				// audioTurn has already run before the reader stops.
				_ = conn.WriteMessage(websocket.TextMessage, []byte(serverContentPong))
				blockUntilClientCloses(conn)
			})
			gate := make(chan struct{})
			artifacts := &recordingArtifacts{}
			live := &agent.LiveRunConfig{SaveLiveBlob: tc.initialSave}

			testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
			if err != nil {
				t.Fatalf("agent.New failed: %v", err)
			}
			baseCtx, cancel := context.WithCancel(t.Context())
			defer cancel()
			ctx := icontext.NewInvocationContext(
				runconfig.ToContext(baseCtx, &runconfig.RunConfig{
					StreamingMode: runconfig.StreamingModeBidi,
					Live:          live,
				}),
				icontext.InvocationContextParams{
					Agent:     testAgent,
					Artifacts: artifacts,
					Session:   &audioMockSession{id: "s1", appName: "app", userID: "u1"},
				},
			)
			f := &Flow{
				Model: &namedFakeLiveModel{fakeLiveModel: fakeLiveModel{client: client}, name: "gemini-live-2.5-flash-preview"},
				RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
					func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
						<-gate
						req.Config = &genai.GenerateContentConfig{}
						return func(yield func(*session.Event, error) bool) {}
					},
				},
			}

			sess, events, err := f.RunLive(ctx)
			if err != nil {
				t.Fatalf("RunLive failed: %v", err)
			}
			defer func() { _ = sess.Close() }()

			// Mutate SaveLiveBlob immediately after RunLive returns, before
			// preprocessing completes or any response arrives.
			live.SaveLiveBlob = tc.mutatedSave
			close(gate)

			var sawFileData int
		loop:
			for ev, evErr := range events {
				if evErr != nil {
					t.Fatalf("unexpected stream error: %v", evErr)
				}
				if ev.LLMResponse.Content != nil {
					for _, p := range ev.LLMResponse.Content.Parts {
						if p == nil {
							continue
						}
						if p.FileData != nil {
							sawFileData++
						}
						if p.Text == "pong" {
							break loop
						}
					}
				}
			}
			_ = sess.Close()

			if got := artifacts.count(); got != tc.wantSavedCount {
				t.Errorf("saved artifacts = %d, want %d", got, tc.wantSavedCount)
			}
			if sawFileData != tc.wantSavedCount {
				t.Errorf("FileData events = %d, want %d", sawFileData, tc.wantSavedCount)
			}
			assertNoRunLiveLeak(t, baseline)
		})
	}
}
