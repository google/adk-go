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
	"sync/atomic"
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

// captureLiveSetupFrame starts a fake Live WebSocket server, runs f.RunLive
// with the specified backend, modelName, optional requestModel rewrite, and
// live config, and returns the raw JSON setup frame sent by the client.
func captureLiveSetupFrame(t *testing.T, backend genai.Backend, modelName, requestModel string, live *agent.LiveRunConfig) []byte {
	t.Helper()
	setupCh := make(chan []byte, 1)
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
		case setupCh <- frame:
		default:
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		blockUntilClientCloses(conn)
	}))
	t.Cleanup(ts.Close)

	wsURL := strings.Replace(ts.URL, "http", "ws", 1)
	var clientCfg *genai.ClientConfig
	if backend == genai.BackendVertexAI {
		clientCfg = &genai.ClientConfig{
			Backend:    genai.BackendVertexAI,
			Project:    "test-project",
			Location:   "us-central1",
			HTTPClient: &http.Client{},
			HTTPOptions: genai.HTTPOptions{
				BaseURL:    wsURL,
				APIVersion: "v1beta1",
			},
		}
	} else {
		clientCfg = &genai.ClientConfig{
			Backend:     genai.BackendGeminiAPI,
			APIKey:      "test-api-key",
			HTTPOptions: genai.HTTPOptions{BaseURL: wsURL},
		}
	}
	client, err := genai.NewClient(t.Context(), clientCfg)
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

	select {
	case frame := <-setupCh:
		return frame
	case <-time.After(10 * time.Second):
		t.Fatal("no setup frame within 10s")
		return nil
	}
}

// liveSetupFields runs RunLive for modelName with live, captures the setup
// frame the client sends to a fake Live server, and returns every
// realtimeInputConfig, proactivity and enableAffectiveDialog value in it,
// wherever the backend nests them. If requestModel is set, a request
// processor writes it to the request's Model before the live config is built.
func liveSetupFields(t *testing.T, modelName, requestModel string, live *agent.LiveRunConfig) map[string]any {
	t.Helper()
	frame := captureLiveSetupFrame(t, genai.BackendGeminiAPI, modelName, requestModel, live)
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
// message, and that the last two are left out for the models
// IsGemini3OrNewerLive matches, except that Gemini 4 and later Live models, and
// those whose names have no version number, keep the proactivity settings other
// than proactive audio.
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
			EnableAffectiveDialog: new(true),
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
			// A name with no version number counts as newer than 3.x.
			name:  "unnumbered live",
			model: "gemini-flash-live-latest",
			live:  live(),
			want:  map[string]any{"realtimeInputConfig": wantRealtime},
		},
		{
			name:  "unnumbered live translate",
			model: "gemini-live-translate-latest",
			live:  live(),
			want: map[string]any{
				"realtimeInputConfig":   wantRealtime,
				"enableAffectiveDialog": true,
				"proactivity":           map[string]any{"proactiveAudio": true},
			},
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
			live:  &agent.LiveRunConfig{EnableAffectiveDialog: new(true)},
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
		{
			name:  "unnumbered live without proactivity",
			model: "gemini-flash-live-latest",
			live:  &agent.LiveRunConfig{EnableAffectiveDialog: new(true)},
			want:  map[string]any{},
		},
		// Gemini 4 Live, and a Live model whose name has no version number, drop
		// only proactive audio, while Gemini 3.x Live drops the whole proactivity config.
		{
			name:  "unnumbered live keeps proactive video",
			model: "gemini-flash-live-latest",
			live: &agent.LiveRunConfig{
				EnableAffectiveDialog: new(true),
				Proactivity:           &genai.ProactivityConfig{ProactiveAudio: new(true), ProactiveVideo: new(true)},
			},
			want: map[string]any{"proactivity": map[string]any{"proactiveVideo": true}},
		},
		{
			name:  "gemini 4 live keeps proactive video",
			model: "gemini-4-live",
			live: &agent.LiveRunConfig{
				EnableAffectiveDialog: new(true),
				Proactivity:           &genai.ProactivityConfig{ProactiveAudio: new(true), ProactiveVideo: new(true)},
			},
			want: map[string]any{"proactivity": map[string]any{"proactiveVideo": true}},
		},
		{
			name:  "gemini 3.x live drops proactive video",
			model: "gemini-3.1-flash-live-preview",
			live: &agent.LiveRunConfig{
				EnableAffectiveDialog: new(true),
				Proactivity:           &genai.ProactivityConfig{ProactiveAudio: new(true), ProactiveVideo: new(true)},
			},
			want: map[string]any{},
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

// runLiveSetupCapture captures the live setup frame for backend, modelName, and
// live, returning the flattened optional fields (merging setup.generationConfig
// into top-level setup keys, excluding model, systemInstruction, and tools).
func runLiveSetupCapture(t *testing.T, backend genai.Backend, modelName string, live *agent.LiveRunConfig) map[string]any {
	t.Helper()
	return flattenSetupFrame(t, captureLiveSetupFrame(t, backend, modelName, "", live))
}

func flattenSetupFrame(t *testing.T, frame []byte) map[string]any {
	t.Helper()
	var raw map[string]any
	if err := json.Unmarshal(frame, &raw); err != nil {
		t.Fatalf("setup frame is not JSON: %v\n%s", err, frame)
	}
	setup, ok := raw["setup"].(map[string]any)
	if !ok {
		t.Fatalf("setup frame missing setup object: %s", frame)
	}
	merged := make(map[string]any)
	if gc, ok := setup["generationConfig"].(map[string]any); ok {
		maps.Copy(merged, gc)
	}
	for k, v := range setup {
		if k == "model" || k == "generationConfig" || k == "systemInstruction" || k == "tools" {
			continue
		}
		merged[k] = v
	}
	return merged
}

func TestRunLiveAffectiveDialogTriStateAndGemini3xFiltering(t *testing.T) {
	states := []struct {
		name    string
		enable  *bool
		wantVal any
		wantSet bool
	}{
		{name: "unset_nil", enable: nil, wantSet: false},
		{name: "explicit_false", enable: new(false), wantVal: false, wantSet: true},
		{name: "explicit_true", enable: new(true), wantVal: true, wantSet: true},
	}
	models := []struct {
		name      string
		modelName string
		filtered  bool
	}{
		{name: "gemini_2_5_live", modelName: "gemini-live-2.5-flash-preview", filtered: false},
		{name: "gemini_3_5_live_translate", modelName: "gemini-3.5-live-translate-preview", filtered: false},
		{name: "gemini_3_1_flash_live", modelName: "gemini-3.1-flash-live-preview", filtered: true},
	}

	for _, mc := range models {
		for _, sc := range states {
			t.Run(mc.name+"/"+sc.name, func(t *testing.T) {
				baseline, _ := runLiveStacks()
				got := runLiveSetupCapture(
					t,
					genai.BackendGeminiAPI,
					mc.modelName,
					&agent.LiveRunConfig{
						EnableAffectiveDialog: sc.enable,
						Proactivity:           &genai.ProactivityConfig{ProactiveAudio: new(true)},
					},
				)
				want := map[string]any{}
				if !mc.filtered {
					want["proactivity"] = map[string]any{"proactiveAudio": true}
					if sc.wantSet {
						want["enableAffectiveDialog"] = sc.wantVal
					}
				}
				if diff := cmp.Diff(want, got); diff != "" {
					t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
				}
				assertNoRunLiveLeak(t, baseline)
			})
		}
	}
}

func TestRunLiveForwardsNewLiveRunConfigFields(t *testing.T) {
	tests := []struct {
		name    string
		backend genai.Backend
		model   string
		live    *agent.LiveRunConfig
		want    map[string]any
	}{
		{
			name:    "zero value leaves all optional fields absent",
			backend: genai.BackendVertexAI,
			live:    &agent.LiveRunConfig{},
			want:    map[string]any{},
		},
		{
			name:    "context window compression with sliding window",
			backend: genai.BackendGeminiAPI,
			live: &agent.LiveRunConfig{
				ContextWindowCompression: &genai.ContextWindowCompressionConfig{
					TriggerTokens: new(int64(1000)),
					SlidingWindow: &genai.SlidingWindow{TargetTokens: new(int64(500))},
				},
			},
			want: map[string]any{
				"contextWindowCompression": map[string]any{
					"triggerTokens": "1000",
					"slidingWindow": map[string]any{"targetTokens": "500"},
				},
			},
		},
		{
			name:    "context window compression with nil sliding window",
			backend: genai.BackendGeminiAPI,
			live: &agent.LiveRunConfig{
				ContextWindowCompression: &genai.ContextWindowCompressionConfig{
					TriggerTokens: new(int64(2048)),
				},
			},
			want: map[string]any{
				"contextWindowCompression": map[string]any{
					"triggerTokens": "2048",
				},
			},
		},
		{
			name:    "avatar config with prebuilt avatar name",
			backend: genai.BackendGeminiAPI,
			live: &agent.LiveRunConfig{
				ResponseModalities: []genai.Modality{genai.ModalityVideo},
				AvatarConfig:       &genai.AvatarConfig{AvatarName: "Kai"},
			},
			want: map[string]any{
				"responseModalities": []any{"VIDEO"},
				"avatarConfig":       map[string]any{"avatarName": "Kai"},
			},
		},
		{
			name:    "avatar config with customized avatar bytes",
			backend: genai.BackendVertexAI,
			live: &agent.LiveRunConfig{
				AvatarConfig: &genai.AvatarConfig{
					CustomizedAvatar: &genai.CustomizedAvatar{
						ImageMIMEType: "image/png",
						ImageData:     []byte{1, 2, 3},
					},
					AudioBitrateBps: new(int32(64000)),
				},
			},
			want: map[string]any{
				"avatarConfig": map[string]any{
					"customizedAvatar": map[string]any{
						"imageMimeType": "image/png",
						"imageData":     "AQID",
					},
					"audioBitrateBps": float64(64000),
				},
			},
		},
		{
			name:    "translation config with echo true",
			backend: genai.BackendGeminiAPI,
			live: &agent.LiveRunConfig{
				TranslationConfig: &genai.TranslationConfig{
					TargetLanguageCode: "pl",
					EchoTargetLanguage: new(true),
				},
			},
			want: map[string]any{
				"translationConfig": map[string]any{
					"targetLanguageCode": "pl",
					"echoTargetLanguage": true,
				},
			},
		},
		{
			name:    "translation config with explicit echo false",
			backend: genai.BackendGeminiAPI,
			live: &agent.LiveRunConfig{
				TranslationConfig: &genai.TranslationConfig{
					TargetLanguageCode: "de",
					EchoTargetLanguage: new(false),
				},
			},
			want: map[string]any{
				"translationConfig": map[string]any{
					"targetLanguageCode": "de",
					"echoTargetLanguage": false,
				},
			},
		},
		{
			name:    "translation config with nil echo omits echoTargetLanguage",
			backend: genai.BackendGeminiAPI,
			live: &agent.LiveRunConfig{
				TranslationConfig: &genai.TranslationConfig{
					TargetLanguageCode: "de",
				},
			},
			want: map[string]any{
				"translationConfig": map[string]any{
					"targetLanguageCode": "de",
				},
			},
		},
		{
			name:    "gemini 3.1 flash live preserves compression, avatar, and translation",
			backend: genai.BackendGeminiAPI,
			model:   "gemini-3.1-flash-live-preview",
			live: &agent.LiveRunConfig{
				EnableAffectiveDialog: new(false),
				ContextWindowCompression: &genai.ContextWindowCompressionConfig{
					TriggerTokens: new(int64(4096)),
				},
				AvatarConfig: &genai.AvatarConfig{AvatarName: "Kai"},
				TranslationConfig: &genai.TranslationConfig{
					TargetLanguageCode: "es",
					EchoTargetLanguage: new(true),
				},
			},
			want: map[string]any{
				"contextWindowCompression": map[string]any{"triggerTokens": "4096"},
				"avatarConfig":             map[string]any{"avatarName": "Kai"},
				"translationConfig": map[string]any{
					"targetLanguageCode": "es",
					"echoTargetLanguage": true,
				},
			},
		},
		{
			name:    "gemini 3.5 live translate preserves translation config",
			backend: genai.BackendGeminiAPI,
			model:   "gemini-3.5-live-translate-preview",
			live: &agent.LiveRunConfig{
				TranslationConfig: &genai.TranslationConfig{
					TargetLanguageCode: "fr",
					EchoTargetLanguage: new(false),
				},
			},
			want: map[string]any{
				"translationConfig": map[string]any{
					"targetLanguageCode": "fr",
					"echoTargetLanguage": false,
				},
			},
		},
		{
			name:    "vertex AI forwards compression, translation, and explicit affective dialog false",
			backend: genai.BackendVertexAI,
			live: &agent.LiveRunConfig{
				EnableAffectiveDialog: new(false),
				ContextWindowCompression: &genai.ContextWindowCompressionConfig{
					TriggerTokens: new(int64(1000)),
					SlidingWindow: &genai.SlidingWindow{TargetTokens: new(int64(500))},
				},
				TranslationConfig: &genai.TranslationConfig{
					TargetLanguageCode: "pl",
					EchoTargetLanguage: new(true),
				},
			},
			want: map[string]any{
				"enableAffectiveDialog": false,
				"contextWindowCompression": map[string]any{
					"triggerTokens": "1000",
					"slidingWindow": map[string]any{"targetTokens": "500"},
				},
				"translationConfig": map[string]any{
					"targetLanguageCode": "pl",
					"echoTargetLanguage": true,
				},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			baseline, _ := runLiveStacks()
			modelName := tc.model
			if modelName == "" {
				modelName = "gemini-live-2.5-flash-preview"
			}
			got := runLiveSetupCapture(t, tc.backend, modelName, tc.live)
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
			}
			assertNoRunLiveLeak(t, baseline)
		})
	}
}

func TestRunLiveSnapshotsEnableAffectiveDialogBeforeReturn(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(enabled *bool, live *agent.LiveRunConfig)
	}{
		{
			name: "caller mutates pointed-to bool after RunLive returns",
			mutate: func(enabled *bool, _ *agent.LiveRunConfig) {
				*enabled = false
			},
		},
		{
			name: "caller clears EnableAffectiveDialog field after RunLive returns",
			mutate: func(_ *bool, live *agent.LiveRunConfig) {
				live.EnableAffectiveDialog = nil
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			baseline, _ := runLiveStacks()

			setupCh := make(chan []byte, 1)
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
				case setupCh <- frame:
				default:
				}
				if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
					return
				}
				blockUntilClientCloses(conn)
			}))
			t.Cleanup(ts.Close)

			wsURL := strings.Replace(ts.URL, "http", "ws", 1)
			client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
				Backend:     genai.BackendGeminiAPI,
				APIKey:      "test-api-key",
				HTTPOptions: genai.HTTPOptions{BaseURL: wsURL},
			})
			if err != nil {
				t.Fatalf("NewClient failed: %v", err)
			}

			testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
			if err != nil {
				t.Fatalf("agent.New failed: %v", err)
			}

			enabled := true
			live := &agent.LiveRunConfig{EnableAffectiveDialog: &enabled}

			releasePreprocess := make(chan struct{})
			f := &Flow{
				Model: &namedFakeLiveModel{fakeLiveModel: fakeLiveModel{client: client}, name: "gemini-live-2.5-flash-preview"},
				RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
					liveConfigProcessor,
					func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
						return func(yield func(*session.Event, error) bool) {
							<-releasePreprocess
						}
					},
				},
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

			sess, _, err := f.RunLive(ctx)
			if err != nil {
				close(releasePreprocess)
				t.Fatalf("RunLive failed: %v", err)
			}
			defer func() { _ = sess.Close() }()

			tc.mutate(&enabled, live)
			close(releasePreprocess)

			var frame []byte
			select {
			case frame = <-setupCh:
			case <-time.After(10 * time.Second):
				t.Fatal("no setup frame within 10s")
			}

			var msg any
			if err := json.Unmarshal(frame, &msg); err != nil {
				t.Fatalf("setup frame is not JSON: %v\n%s", err, frame)
			}
			got := map[string]any{}
			collectLiveSetupFields(msg, got)
			want := map[string]any{"enableAffectiveDialog": true}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("setup fields mismatch after caller mutation (-want +got):\n%s", diff)
			}

			_ = sess.Close()
			assertNoRunLiveLeak(t, baseline)
		})
	}
}

// captureLiveSetup runs f.RunLive against a fake Live server built on
// startLiveServerWithSetup and returns the flattened optional fields from the
// captured setup frame (merging setup.generationConfig into top-level setup
// keys, excluding model, systemInstruction, and tools). When agentGenCfg is
// non-nil, the invocation runs with a mockLLMAgent carrying agentGenCfg so
// basicRequestProcessor can be exercised end-to-end.
func captureLiveSetup(
	t *testing.T,
	backend genai.Backend,
	agentGenCfg *genai.GenerateContentConfig,
	processors []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error],
) map[string]any {
	t.Helper()
	setupCh := make(chan []byte, 1)
	ready := make(chan struct{}, 1)
	client, _, _ := startLiveServerWithSetup(t, func(_ int, frame []byte) {
		select {
		case setupCh <- frame:
		default:
		}
	}, func(_ int, conn *websocket.Conn) {
		select {
		case ready <- struct{}{}:
		default:
		}
		blockUntilClientCloses(conn)
	})
	if backend == genai.BackendVertexAI {
		var err error
		client, err = genai.NewClient(t.Context(), &genai.ClientConfig{
			Backend:    genai.BackendVertexAI,
			Project:    "test-project",
			Location:   "us-central1",
			HTTPClient: &http.Client{},
			HTTPOptions: genai.HTTPOptions{
				BaseURL:    client.ClientConfig().HTTPOptions.BaseURL,
				APIVersion: "v1beta1",
			},
		})
		if err != nil {
			t.Fatalf("NewClient failed: %v", err)
		}
	}

	testAgent, err := agent.New(agent.Config{Name: "test-live-agent"})
	if err != nil {
		t.Fatalf("agent.New failed: %v", err)
	}
	llmModel := &namedFakeLiveModel{fakeLiveModel: fakeLiveModel{client: client}, name: "gemini-live-2.5-flash-preview"}
	runAgent := testAgent
	if agentGenCfg != nil {
		runAgent = &mockLLMAgent{
			Agent: testAgent,
			s: &State{
				Model:                 llmModel,
				GenerateContentConfig: agentGenCfg,
			},
		}
	}
	baseCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	ctx := icontext.NewInvocationContext(
		runconfig.ToContext(baseCtx, &runconfig.RunConfig{
			StreamingMode: runconfig.StreamingModeBidi,
			Live:          &agent.LiveRunConfig{},
		}),
		icontext.InvocationContextParams{Agent: runAgent},
	)
	f := &Flow{
		Model:             llmModel,
		RequestProcessors: processors,
	}
	sess, _, err := f.RunLive(ctx)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	var frame []byte
	select {
	case frame = <-setupCh:
	case <-time.After(10 * time.Second):
		t.Fatal("no setup frame within 10s")
	}
	select {
	case <-ready:
	case <-time.After(10 * time.Second):
		t.Fatal("server did not finish writing setupComplete within 10s")
	}

	return flattenSetupFrame(t, frame)
}

func TestRunLiveForwardsGenerateContentConfig(t *testing.T) {
	withGenCfg := func(cfg *genai.GenerateContentConfig) []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
		return []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
			func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
				req.Config = clone(cfg)
				return func(yield func(*session.Event, error) bool) {}
			},
		}
	}

	tests := []struct {
		name       string
		backend    genai.Backend
		processors []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]
		want       map[string]any
	}{
		{
			name:       "nil req.Config leaves all sampling and safety fields absent",
			processors: nil,
			want:       map[string]any{},
		},
		{
			name:       "empty GenerateContentConfig leaves all absent",
			processors: withGenCfg(&genai.GenerateContentConfig{}),
			want:       map[string]any{},
		},
		{
			name: "all sampling and safety fields forwarded",
			processors: withGenCfg(&genai.GenerateContentConfig{
				Temperature:     new(float32(0.25)),
				TopP:            new(float32(0.9)),
				TopK:            new(float32(5)),
				MaxOutputTokens: 123,
				Seed:            new(int32(42)),
				MediaResolution: genai.MediaResolutionLow,
				SafetySettings: []*genai.SafetySetting{
					{
						Category:  genai.HarmCategoryHateSpeech,
						Threshold: genai.HarmBlockThresholdBlockLowAndAbove,
					},
				},
			}),
			want: map[string]any{
				"temperature":     float64(0.25),
				"topP":            float64(0.9),
				"topK":            float64(5),
				"maxOutputTokens": float64(123),
				"seed":            float64(42),
				"mediaResolution": "MEDIA_RESOLUTION_LOW",
				"safetySettings": []any{
					map[string]any{
						"category":  "HARM_CATEGORY_HATE_SPEECH",
						"threshold": "BLOCK_LOW_AND_ABOVE",
					},
				},
			},
		},
		{
			name: "zero-value pointer fields are forwarded",
			processors: withGenCfg(&genai.GenerateContentConfig{
				Temperature: new(float32(0)),
				TopP:        new(float32(0)),
				TopK:        new(float32(0)),
				Seed:        new(int32(0)),
			}),
			want: map[string]any{
				"temperature": float64(0),
				"topP":        float64(0),
				"topK":        float64(0),
				"seed":        float64(0),
			},
		},
		{
			name:       "temperature only",
			processors: withGenCfg(&genai.GenerateContentConfig{Temperature: new(float32(0.5))}),
			want:       map[string]any{"temperature": float64(0.5)},
		},
		{
			name:       "topP only",
			processors: withGenCfg(&genai.GenerateContentConfig{TopP: new(float32(0.8))}),
			want:       map[string]any{"topP": float64(0.8)},
		},
		{
			name:       "topK only",
			processors: withGenCfg(&genai.GenerateContentConfig{TopK: new(float32(10))}),
			want:       map[string]any{"topK": float64(10)},
		},
		{
			name:       "maxOutputTokens only",
			processors: withGenCfg(&genai.GenerateContentConfig{MaxOutputTokens: 64}),
			want:       map[string]any{"maxOutputTokens": float64(64)},
		},
		{
			name:       "seed only",
			processors: withGenCfg(&genai.GenerateContentConfig{Seed: new(int32(7))}),
			want:       map[string]any{"seed": float64(7)},
		},
		{
			name:       "mediaResolution only",
			processors: withGenCfg(&genai.GenerateContentConfig{MediaResolution: genai.MediaResolutionHigh}),
			want:       map[string]any{"mediaResolution": "MEDIA_RESOLUTION_HIGH"},
		},
		{
			name: "safetySettings only",
			processors: withGenCfg(&genai.GenerateContentConfig{
				SafetySettings: []*genai.SafetySetting{
					{
						Category:  genai.HarmCategoryHarassment,
						Threshold: genai.HarmBlockThresholdBlockMediumAndAbove,
					},
				},
			}),
			want: map[string]any{
				"safetySettings": []any{
					map[string]any{
						"category":  "HARM_CATEGORY_HARASSMENT",
						"threshold": "BLOCK_MEDIUM_AND_ABOVE",
					},
				},
			},
		},
		{
			name:    "safetySettings with method forwarded on Vertex AI",
			backend: genai.BackendVertexAI,
			processors: withGenCfg(&genai.GenerateContentConfig{
				SafetySettings: []*genai.SafetySetting{
					{
						Category:  genai.HarmCategoryHarassment,
						Threshold: genai.HarmBlockThresholdBlockMediumAndAbove,
						Method:    genai.HarmBlockMethodSeverity,
					},
				},
			}),
			want: map[string]any{
				"safetySettings": []any{
					map[string]any{
						"category":  "HARM_CATEGORY_HARASSMENT",
						"threshold": "BLOCK_MEDIUM_AND_ABOVE",
						"method":    "SEVERITY",
					},
				},
			},
		},
		{
			name: "processor clearing safetySettings omits safetySettings on wire",
			processors: append(
				withGenCfg(&genai.GenerateContentConfig{
					SafetySettings: []*genai.SafetySetting{
						{
							Category:  genai.HarmCategoryHateSpeech,
							Threshold: genai.HarmBlockThresholdBlockLowAndAbove,
						},
					},
				}),
				func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
					req.Config.SafetySettings = []*genai.SafetySetting{}
					return func(yield func(*session.Event, error) bool) {}
				},
			),
			want: map[string]any{},
		},
		{
			name: "thinkingConfig is deliberately not forwarded",
			processors: withGenCfg(&genai.GenerateContentConfig{
				ThinkingConfig: &genai.ThinkingConfig{IncludeThoughts: true},
			}),
			want: map[string]any{},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			baseline, _ := runLiveStacks()
			backend := tc.backend
			if backend == genai.BackendUnspecified {
				backend = genai.BackendGeminiAPI
			}
			got := captureLiveSetup(t, backend, nil, tc.processors)
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
			}
			assertNoRunLiveLeak(t, baseline)
		})
	}

	t.Run("safetySettings with method fails Live.Connect on Gemini API", func(t *testing.T) {
		baseline, _ := runLiveStacks()
		var setupFrames atomic.Int32
		var upgrader websocket.Upgrader
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			if _, _, err := conn.ReadMessage(); err == nil {
				setupFrames.Add(1)
			}
		}))
		t.Cleanup(ts.Close)
		t.Cleanup(ts.CloseClientConnections)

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
				Live:          &agent.LiveRunConfig{},
			}),
			icontext.InvocationContextParams{Agent: testAgent},
		)
		f := &Flow{
			Model: &namedFakeLiveModel{fakeLiveModel: fakeLiveModel{client: client}, name: "gemini-live-2.5-flash-preview"},
			RequestProcessors: withGenCfg(&genai.GenerateContentConfig{
				SafetySettings: []*genai.SafetySetting{
					{
						Category:  genai.HarmCategoryHarassment,
						Threshold: genai.HarmBlockThresholdBlockMediumAndAbove,
						Method:    genai.HarmBlockMethodSeverity,
					},
				},
			}),
		}
		sess, events, err := f.RunLive(ctx)
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		var streamErr error
		for _, evErr := range events {
			if evErr != nil {
				streamErr = evErr
				break
			}
		}
		if streamErr == nil || !strings.Contains(streamErr.Error(), "method") {
			t.Errorf("stream error = %v, want error mentioning method", streamErr)
		}
		if got := setupFrames.Load(); got != 0 {
			t.Errorf("server received %d setup frames, want 0", got)
		}
		assertNoRunLiveLeak(t, baseline)
	})

	t.Run("end-to-end through basicRequestProcessor preserves agent config", func(t *testing.T) {
		baseline, _ := runLiveStacks()

		makeAgentGenCfg := func() *genai.GenerateContentConfig {
			return &genai.GenerateContentConfig{
				Temperature:     new(float32(0.25)),
				TopP:            new(float32(0.9)),
				TopK:            new(float32(5)),
				MaxOutputTokens: 123,
				Seed:            new(int32(42)),
				MediaResolution: genai.MediaResolutionLow,
				SafetySettings: []*genai.SafetySetting{
					{
						Category:  genai.HarmCategoryHateSpeech,
						Threshold: genai.HarmBlockThresholdBlockLowAndAbove,
					},
				},
			}
		}
		agentGenCfg := makeAgentGenCfg()

		got := captureLiveSetup(
			t,
			genai.BackendGeminiAPI,
			agentGenCfg,
			[]func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
				basicRequestProcessor,
				// Mutate pointed-to values in place and append to verify
				// basicRequestProcessor deep-cloned agentGenCfg.
				func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
					*req.Config.Temperature = 0.75
					req.Config.SafetySettings[0].Threshold = genai.HarmBlockThresholdBlockOnlyHigh
					req.Config.SafetySettings = append(req.Config.SafetySettings, &genai.SafetySetting{
						Category:  genai.HarmCategoryHarassment,
						Threshold: genai.HarmBlockThresholdBlockMediumAndAbove,
					})
					return func(yield func(*session.Event, error) bool) {}
				},
			},
		)

		want := map[string]any{
			"temperature":     float64(0.75),
			"topP":            float64(0.9),
			"topK":            float64(5),
			"maxOutputTokens": float64(123),
			"seed":            float64(42),
			"mediaResolution": "MEDIA_RESOLUTION_LOW",
			"safetySettings": []any{
				map[string]any{
					"category":  "HARM_CATEGORY_HATE_SPEECH",
					"threshold": "BLOCK_ONLY_HIGH",
				},
				map[string]any{
					"category":  "HARM_CATEGORY_HARASSMENT",
					"threshold": "BLOCK_MEDIUM_AND_ABOVE",
				},
			},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(makeAgentGenCfg(), agentGenCfg); diff != "" {
			t.Errorf("agent GenerateContentConfig mutated (-want +got):\n%s", diff)
		}
		assertNoRunLiveLeak(t, baseline)
	})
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
		EnableAffectiveDialog: new(true),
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
	*live.EnableAffectiveDialog = false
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
