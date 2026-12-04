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

package llmagent_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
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
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// callerInvocationContext is an external, caller-built agent.InvocationContext
// (neither *icontext.InvocationContext nor carrying an internal runconfig).

type callerInvocationContext struct {
	context.Context
	ag          agent.Agent
	sess        session.Session
	invID       string
	branch      string
	scope       string
	userContent *genai.Content
	runCfg      *agent.RunConfig
	ended       *atomic.Bool
}

func newCallerInvocationContext(t *testing.T, ctx context.Context, rc *agent.RunConfig) *callerInvocationContext {
	t.Helper()
	svc := session.InMemoryService()
	created, err := svc.Create(t.Context(), &session.CreateRequest{
		AppName:   "app",
		UserID:    "user-1",
		SessionID: "sess-1",
	})
	if err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	return &callerInvocationContext{
		Context: ctx,
		sess:    created.Session,
		invID:   "inv-direct-1",
		branch:  "main",
		runCfg:  rc,
		ended:   &atomic.Bool{},
	}
}

func (c *callerInvocationContext) Agent() agent.Agent              { return c.ag }
func (c *callerInvocationContext) Artifacts() agent.Artifacts      { return nil }
func (c *callerInvocationContext) Memory() agent.Memory            { return nil }
func (c *callerInvocationContext) Session() session.Session        { return c.sess }
func (c *callerInvocationContext) InvocationID() string            { return c.invID }
func (c *callerInvocationContext) Branch() string                  { return c.branch }
func (c *callerInvocationContext) IsolationScope() string          { return c.scope }
func (c *callerInvocationContext) UserContent() *genai.Content     { return c.userContent }
func (c *callerInvocationContext) RunConfig() *agent.RunConfig     { return c.runCfg }
func (c *callerInvocationContext) EndInvocation()                  { c.ended.Store(true) }
func (c *callerInvocationContext) Ended() bool                     { return c.ended.Load() }
func (c *callerInvocationContext) ResumedInput(string) (any, bool) { return nil, false }

func (c *callerInvocationContext) WithContext(ctx context.Context) agent.InvocationContext {
	cp := *c
	cp.Context = ctx
	return &cp
}

func (c *callerInvocationContext) WithICDelta(d *agent.InvocationContextDelta) agent.InvocationContext {
	if d == nil {
		return c
	}
	cp := *c
	if d.Context != nil {
		cp.Context = *d.Context
	}
	if d.UserContent != nil {
		cp.userContent = *d.UserContent
	}
	if d.Agent != nil {
		cp.ag = *d.Agent
	}
	if d.Branch != nil {
		cp.branch = *d.Branch
	}
	if d.IsolationScope != nil {
		cp.scope = *d.IsolationScope
	}
	return &cp
}

var allOptionalSetupKeys = []string{
	"responseModalities",
	"speechConfig",
	"inputAudioTranscription",
	"outputAudioTranscription",
	"realtimeInputConfig",
	"explicitVadSignal",
	"enableAffectiveDialog",
	"proactivity",
	"sessionResumption",
	"contextWindowCompression",
	"avatarConfig",
	"translationConfig",
	"safetySettings",
	"temperature",
	"topP",
	"topK",
	"maxOutputTokens",
	"seed",
	"mediaResolution",
}

// setupCaptureServer accepts WebSocket connections, records the first JSON
// frame (the setup message) of each connection, sends setupComplete, and keeps
// the socket open until the client closes it.
type setupCaptureServer struct {
	wsURL     string
	dialCount atomic.Int32
	setups    chan map[string]any
}

func startSetupCaptureServer(t *testing.T) *setupCaptureServer {
	t.Helper()
	srv := &setupCaptureServer{
		setups: make(chan map[string]any, 8),
	}
	var upgrader websocket.Upgrader
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		srv.dialCount.Add(1)
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		_, frame, err := conn.ReadMessage()
		if err != nil {
			return
		}
		var raw map[string]any
		if err := json.Unmarshal(frame, &raw); err == nil {
			if setupMap, ok := raw["setup"].(map[string]any); ok {
				srv.setups <- setupMap
			} else {
				srv.setups <- raw
			}
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	}))
	t.Cleanup(ts.Close)
	srv.wsURL = "ws" + strings.TrimPrefix(ts.URL, "http")
	return srv
}

func (s *setupCaptureServer) waitSetup(t *testing.T) map[string]any {
	t.Helper()
	select {
	case setup := <-s.setups:
		return setup
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for WebSocket setup frame")
		return nil
	}
}

func newTestGeminiModel(t *testing.T, modelName, wsURL string, backend genai.Backend) model.LLM {
	t.Helper()
	var cfg *genai.ClientConfig
	switch backend {
	case genai.BackendVertexAI:
		cfg = &genai.ClientConfig{
			Backend:    genai.BackendVertexAI,
			Project:    "test-project",
			Location:   "us-central1",
			HTTPClient: &http.Client{},
			HTTPOptions: genai.HTTPOptions{
				BaseURL:    wsURL,
				APIVersion: "v1beta1",
			},
		}
	default:
		cfg = &genai.ClientConfig{
			Backend: genai.BackendGeminiAPI,
			APIKey:  "test-api-key",
			HTTPOptions: genai.HTTPOptions{
				BaseURL:    wsURL,
				APIVersion: "v1beta",
			},
		}
	}
	m, err := gemini.NewModel(t.Context(), modelName, cfg)
	if err != nil {
		t.Fatalf("gemini.NewModel(%q): %v", modelName, err)
	}
	return m
}

// extractOptionalSetupFields flattens the 19 optional LiveConnectConfig keys
// from both top-level setup and setup.generationConfig.
func extractOptionalSetupFields(setup map[string]any) map[string]any {
	merged := make(map[string]any)
	if gc, ok := setup["generationConfig"].(map[string]any); ok {
		maps.Copy(merged, gc)
	}
	for k, v := range setup {
		if k == "generationConfig" {
			continue
		}
		merged[k] = v
	}
	out := make(map[string]any)
	for _, k := range allOptionalSetupKeys {
		if v, ok := merged[k]; ok {
			out[k] = v
		}
	}
	return out
}

func TestRunLive_DirectLLMAgentNilRunConfigAndDefaultUnsetFields(t *testing.T) {
	t.Run("nil RunConfig fails synchronously without dialing", func(t *testing.T) {
		srv := startSetupCaptureServer(t)
		llmAg := newLiveAgent(t, llmagent.Config{
			Name:  "direct_nil_rc",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv.wsURL, genai.BackendGeminiAPI),
		})
		q := agent.NewLiveRequestQueue()
		q.Close()
		ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q), 10*time.Second)
		defer cancel()
		ic := newCallerInvocationContext(t, ctx, nil)

		sess, seq, err := agent.RunLive(ic, llmAg)
		if sess != nil || seq != nil {
			t.Errorf("agent.RunLive with nil RunConfig = (%v, %v), want (nil, nil)", sess, seq)
		}
		if err == nil || err.Error() != "live run config not found" {
			t.Errorf("agent.RunLive with nil RunConfig error = %v, want %q", err, "live run config not found")
		}
		if got := srv.dialCount.Load(); got != 0 {
			t.Errorf("dialCount = %d, want 0", got)
		}
	})

	t.Run("empty RunConfig uses default LiveRunConfig with all optional setup fields absent", func(t *testing.T) {
		srv := startSetupCaptureServer(t)
		llmAg := newLiveAgent(t, llmagent.Config{
			Name:  "direct_default_rc",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv.wsURL, genai.BackendGeminiAPI),
		})
		q := agent.NewLiveRequestQueue()
		q.Close()
		ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q), 10*time.Second)
		defer cancel()
		ic := newCallerInvocationContext(t, ctx, &agent.RunConfig{})

		sess, events, err := agent.RunLive(ic, llmAg)
		if err != nil {
			t.Fatalf("agent.RunLive with empty RunConfig error = %v", err)
		}
		defer func() { _ = sess.Close() }()

		for _, evErr := range events {
			if evErr != nil {
				t.Fatalf("unexpected stream error: %v", evErr)
			}
		}
		if got := srv.dialCount.Load(); got != 1 {
			t.Fatalf("dialCount = %d, want 1", got)
		}
		setup := srv.waitSetup(t)
		gotFields := extractOptionalSetupFields(setup)
		wantFields := map[string]any{
			"inputAudioTranscription":  map[string]any{},
			"outputAudioTranscription": map[string]any{},
		}
		if diff := cmp.Diff(wantFields, gotFields); diff != "" {
			t.Errorf("optional setup fields mismatch (-want +got):\n%s", diff)
		}
	})
}

func runDirectLiveSetup(t *testing.T, llmAg agent.Agent, rc *agent.RunConfig) map[string]any {
	t.Helper()
	q := agent.NewLiveRequestQueue()
	q.Close()
	ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q), 10*time.Second)
	defer cancel()
	ic := newCallerInvocationContext(t, ctx, rc)

	sess, events, err := agent.RunLive(ic, llmAg)
	if err != nil {
		t.Fatalf("agent.RunLive error = %v", err)
	}
	defer func() { _ = sess.Close() }()

	for _, evErr := range events {
		if evErr != nil {
			t.Fatalf("unexpected stream error: %v", evErr)
		}
	}
	return nil
}

func TestRunLive_ForwardsSpeechModalitiesTranscriptionsAndExplicitVADFalse(t *testing.T) {
	baseLive := func(explicitVAD *bool) *agent.LiveRunConfig {
		return &agent.LiveRunConfig{
			ResponseModalities: []genai.Modality{genai.ModalityText},
			SpeechConfig: &genai.SpeechConfig{
				LanguageCode: "fr-FR",
				VoiceConfig: &genai.VoiceConfig{
					PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{VoiceName: "Puck"},
				},
			},
			InputAudioTranscription:  &genai.AudioTranscriptionConfig{LanguageCodes: []string{"en-US"}},
			OutputAudioTranscription: &genai.AudioTranscriptionConfig{LanguageCodes: []string{"fr-FR"}},
			RealtimeInputConfig: &genai.RealtimeInputConfig{
				AutomaticActivityDetection: &genai.AutomaticActivityDetection{
					StartOfSpeechSensitivity: genai.StartSensitivityLow,
					PrefixPaddingMs:          new(int32(120)),
				},
			},
			ExplicitVADSignal: explicitVAD,
		}
	}

	wantCommon := func() map[string]any {
		return map[string]any{
			"responseModalities": []any{"TEXT"},
			"speechConfig": map[string]any{
				"languageCode": "fr-FR",
				"voiceConfig": map[string]any{
					"prebuiltVoiceConfig": map[string]any{"voiceName": "Puck"},
				},
			},
			"inputAudioTranscription":  map[string]any{"languageCodes": []any{"en-US"}},
			"outputAudioTranscription": map[string]any{"languageCodes": []any{"fr-FR"}},
			"realtimeInputConfig": map[string]any{
				"automaticActivityDetection": map[string]any{
					"startOfSpeechSensitivity": "START_SENSITIVITY_LOW",
					"prefixPaddingMs":          float64(120),
				},
			},
		}
	}

	tests := []struct {
		name        string
		explicitVAD *bool
		wantVAD     any
		wantVADSet  bool
	}{
		{
			name:        "explicit VAD signal false is forwarded",
			explicitVAD: new(false),
			wantVAD:     false,
			wantVADSet:  true,
		},
		{
			name:        "explicit VAD signal true is forwarded",
			explicitVAD: new(true),
			wantVAD:     true,
			wantVADSet:  true,
		},
		{
			name:        "nil explicit VAD signal stays absent",
			explicitVAD: nil,
			wantVADSet:  false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := startSetupCaptureServer(t)
			llmAg := newLiveAgent(t, llmagent.Config{
				Name:  "speech_vad_agent",
				Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv.wsURL, genai.BackendVertexAI),
			})
			_ = runDirectLiveSetup(t, llmAg, &agent.RunConfig{Live: baseLive(tc.explicitVAD)})
			setup := srv.waitSetup(t)
			got := extractOptionalSetupFields(setup)

			want := wantCommon()
			if tc.wantVADSet {
				want["explicitVadSignal"] = tc.wantVAD
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestRunLive_AffectiveDialogTriStateAndGemini3xFiltering(t *testing.T) {
	type stateCase struct {
		name    string
		enable  bool
		setFlag bool
		wantVal any
		wantSet bool
	}
	states := []stateCase{
		{name: "false_unset", enable: false, setFlag: false, wantSet: false},
		{name: "false_explicit", enable: false, setFlag: true, wantVal: false, wantSet: true},
		{name: "true_unset_flag", enable: true, setFlag: false, wantVal: true, wantSet: true},
		{name: "true_explicit_flag", enable: true, setFlag: true, wantVal: true, wantSet: true},
	}

	models := []struct {
		name      string
		modelName string
		inherited bool
		filtered  bool
	}{
		{name: "gemini_2_5_live", modelName: "gemini-live-2.5-flash-preview", filtered: false},
		{name: "gemini_3_5_live_translate", modelName: "gemini-3.5-live-translate-preview", filtered: false},
		{name: "gemini_3_1_live_direct", modelName: "gemini-3.1-flash-live-preview", filtered: true},
	}

	for _, mc := range models {
		for _, sc := range states {
			t.Run(mc.name+"_"+sc.name, func(t *testing.T) {
				srv := startSetupCaptureServer(t)
				m := newTestGeminiModel(t, mc.modelName, srv.wsURL, genai.BackendGeminiAPI)

				var target agent.Agent
				if mc.inherited {
					child := newLiveAgent(t, llmagent.Config{
						Name:  "child_inherit_3x",
						Model: nil,
					})
					_ = newLiveAgent(t, llmagent.Config{
						Name:      "parent_3x",
						Model:     m,
						SubAgents: []agent.Agent{child},
					})
					target = child
				} else {
					target = newLiveAgent(t, llmagent.Config{
						Name:  "direct_model_agent",
						Model: m,
					})
				}

				liveCfg := &agent.LiveRunConfig{
					EnableAffectiveDialog:    sc.enable,
					EnableAffectiveDialogSet: sc.setFlag,
					Proactivity:              &genai.ProactivityConfig{ProactiveAudio: new(true)},
				}
				_ = runDirectLiveSetup(t, target, &agent.RunConfig{Live: liveCfg})
				setup := srv.waitSetup(t)
				got := extractOptionalSetupFields(setup)

				want := map[string]any{
					"inputAudioTranscription":  map[string]any{},
					"outputAudioTranscription": map[string]any{},
				}
				if !mc.filtered {
					want["proactivity"] = map[string]any{"proactiveAudio": true}
					if sc.wantSet {
						want["enableAffectiveDialog"] = sc.wantVal
					}
				}
				if diff := cmp.Diff(want, got); diff != "" {
					t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
				}
			})
		}
	}
}

func TestRunLive_RejectsTransparentSessionResumptionOnGeminiAPI(t *testing.T) {
	t.Run("Transparent true on BackendGeminiAPI fails before dialing", func(t *testing.T) {
		srv := startSetupCaptureServer(t)
		llmAg := newLiveAgent(t, llmagent.Config{
			Name:  "gemini_api_transparent",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv.wsURL, genai.BackendGeminiAPI),
		})
		q := agent.NewLiveRequestQueue()
		q.Close()
		ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q), 10*time.Second)
		defer cancel()
		ic := newCallerInvocationContext(t, ctx, &agent.RunConfig{
			Live: &agent.LiveRunConfig{
				SessionResumption: &genai.SessionResumptionConfig{Transparent: true},
			},
		})

		sess, events, err := agent.RunLive(ic, llmAg)
		if err != nil {
			t.Fatalf("agent.RunLive unexpected setup error = %v", err)
		}
		defer func() { _ = sess.Close() }()

		var streamErr error
		for _, evErr := range events {
			if evErr != nil {
				streamErr = evErr
				break
			}
		}
		if got := srv.dialCount.Load(); got != 0 {
			t.Errorf("dialCount = %d, want 0", got)
		}
		if streamErr == nil || !strings.Contains(strings.ToLower(streamErr.Error()), "transparent session resumption") || !strings.Contains(streamErr.Error(), "Vertex AI") {
			t.Errorf("streamErr = %v, want message containing %q and %q", streamErr, "transparent session resumption", "Vertex AI")
		}
	})

	t.Run("Transparent false with Handle on BackendGeminiAPI connects and sends handle", func(t *testing.T) {
		srv := startSetupCaptureServer(t)
		llmAg := newLiveAgent(t, llmagent.Config{
			Name:  "gemini_api_handle",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv.wsURL, genai.BackendGeminiAPI),
		})
		_ = runDirectLiveSetup(t, llmAg, &agent.RunConfig{
			Live: &agent.LiveRunConfig{
				SessionResumption: &genai.SessionResumptionConfig{
					Transparent: false,
					Handle:      "h-1",
				},
			},
		})
		if got := srv.dialCount.Load(); got != 1 {
			t.Fatalf("dialCount = %d, want 1", got)
		}
		setup := srv.waitSetup(t)
		got := extractOptionalSetupFields(setup)
		want := map[string]any{
			"inputAudioTranscription":  map[string]any{},
			"outputAudioTranscription": map[string]any{},
			"sessionResumption":        map[string]any{"handle": "h-1"},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("Transparent true on BackendVertexAI connects and sends transparent", func(t *testing.T) {
		srv := startSetupCaptureServer(t)
		llmAg := newLiveAgent(t, llmagent.Config{
			Name:  "vertex_ai_transparent",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv.wsURL, genai.BackendVertexAI),
		})
		_ = runDirectLiveSetup(t, llmAg, &agent.RunConfig{
			Live: &agent.LiveRunConfig{
				SessionResumption: &genai.SessionResumptionConfig{Transparent: true},
			},
		})
		if got := srv.dialCount.Load(); got != 1 {
			t.Fatalf("dialCount = %d, want 1", got)
		}
		setup := srv.waitSetup(t)
		got := extractOptionalSetupFields(setup)
		want := map[string]any{
			"inputAudioTranscription":  map[string]any{},
			"outputAudioTranscription": map[string]any{},
			"sessionResumption":        map[string]any{"transparent": true},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("Transparent true on BackendVertexAI client with BackendGeminiAPI model variant connects and sends transparent", func(t *testing.T) {
		srv := startSetupCaptureServer(t)
		baseVertexModel := newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv.wsURL, genai.BackendVertexAI)
		llmAg := newLiveAgent(t, llmagent.Config{
			Name:  "vertex_client_gemini_variant_transparent",
			Model: &vertexClientGeminiVariantLLM{LLM: baseVertexModel},
		})
		_ = runDirectLiveSetup(t, llmAg, &agent.RunConfig{
			Live: &agent.LiveRunConfig{
				SessionResumption: &genai.SessionResumptionConfig{Transparent: true},
			},
		})
		if got := srv.dialCount.Load(); got != 1 {
			t.Fatalf("dialCount = %d, want 1", got)
		}
		setup := srv.waitSetup(t)
		got := extractOptionalSetupFields(setup)
		want := map[string]any{
			"inputAudioTranscription":  map[string]any{},
			"outputAudioTranscription": map[string]any{},
			"sessionResumption":        map[string]any{"transparent": true},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestRunLive_TranslationCompressionAndAvatarEdgeShapes(t *testing.T) {
	tests := []struct {
		name string
		live *agent.LiveRunConfig
		want map[string]any
	}{
		{
			name: "translation config with explicit EchoTargetLanguage false",
			live: &agent.LiveRunConfig{
				TranslationConfig: &genai.TranslationConfig{
					TargetLanguageCode: "de",
					EchoTargetLanguage: new(false),
				},
			},
			want: map[string]any{
				"inputAudioTranscription":  map[string]any{},
				"outputAudioTranscription": map[string]any{},
				"translationConfig": map[string]any{
					"targetLanguageCode": "de",
					"echoTargetLanguage": false,
				},
			},
		},
		{
			name: "translation config with nil EchoTargetLanguage omits echoTargetLanguage",
			live: &agent.LiveRunConfig{
				TranslationConfig: &genai.TranslationConfig{
					TargetLanguageCode: "de",
					EchoTargetLanguage: nil,
				},
			},
			want: map[string]any{
				"inputAudioTranscription":  map[string]any{},
				"outputAudioTranscription": map[string]any{},
				"translationConfig": map[string]any{
					"targetLanguageCode": "de",
				},
			},
		},
		{
			name: "context window compression with nil SlidingWindow",
			live: &agent.LiveRunConfig{
				ContextWindowCompression: &genai.ContextWindowCompressionConfig{
					TriggerTokens: new(int64(2048)),
					SlidingWindow: nil,
				},
			},
			want: map[string]any{
				"inputAudioTranscription":  map[string]any{},
				"outputAudioTranscription": map[string]any{},
				"contextWindowCompression": map[string]any{
					"triggerTokens": "2048",
				},
			},
		},
		{
			name: "avatar config with CustomizedAvatar bytes",
			live: &agent.LiveRunConfig{
				AvatarConfig: &genai.AvatarConfig{
					CustomizedAvatar: &genai.CustomizedAvatar{
						ImageMIMEType: "image/png",
						ImageData:     []byte{1, 2, 3},
					},
				},
			},
			want: map[string]any{
				"inputAudioTranscription":  map[string]any{},
				"outputAudioTranscription": map[string]any{},
				"avatarConfig": map[string]any{
					"customizedAvatar": map[string]any{
						"imageMimeType": "image/png",
						"imageData":     "AQID",
					},
				},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := startSetupCaptureServer(t)
			llmAg := newLiveAgent(t, llmagent.Config{
				Name:  "edge_shapes_agent",
				Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv.wsURL, genai.BackendVertexAI),
			})
			_ = runDirectLiveSetup(t, llmAg, &agent.RunConfig{Live: tc.live})
			setup := srv.waitSetup(t)
			got := extractOptionalSetupFields(setup)
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

type requestMutatingTool struct {
	name   string
	mutate func(agent.Context, *model.LLMRequest) error
}

func (t *requestMutatingTool) Name() string                            { return t.name }
func (t *requestMutatingTool) Description() string                     { return "test request processor tool" }
func (t *requestMutatingTool) IsLongRunning() bool                     { return false }
func (t *requestMutatingTool) Declaration() *genai.FunctionDeclaration { return nil }

func (t *requestMutatingTool) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	return t.mutate(ctx, req)
}

func TestRunLive_ForwardsSafetySettingsAndZeroPointerSampling(t *testing.T) {
	newAgentGenConfig := func() *genai.GenerateContentConfig {
		return &genai.GenerateContentConfig{
			Temperature:     new(float32(0)),
			TopP:            new(float32(0.75)),
			TopK:            new(float32(40)),
			MaxOutputTokens: 256,
			Seed:            new(int32(0)),
			MediaResolution: genai.MediaResolutionMedium,
			SafetySettings: []*genai.SafetySetting{
				{
					Category:  genai.HarmCategoryHateSpeech,
					Threshold: genai.HarmBlockThresholdBlockLowAndAbove,
				},
			},
		}
	}

	t.Run("forwards SafetySettings, zero pointer sampling fields, and non-zero sampling fields", func(t *testing.T) {
		srv := startSetupCaptureServer(t)
		agentCfg := newAgentGenConfig()
		llmAg := newLiveAgent(t, llmagent.Config{
			Name:                  "sampling_safety_agent",
			Model:                 newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv.wsURL, genai.BackendGeminiAPI),
			GenerateContentConfig: agentCfg,
		})
		_ = runDirectLiveSetup(t, llmAg, &agent.RunConfig{})
		setup := srv.waitSetup(t)
		got := extractOptionalSetupFields(setup)

		want := map[string]any{
			"inputAudioTranscription":  map[string]any{},
			"outputAudioTranscription": map[string]any{},
			"temperature":              float64(0),
			"topP":                     float64(0.75),
			"topK":                     float64(40),
			"maxOutputTokens":          float64(256),
			"seed":                     float64(0),
			"mediaResolution":          "MEDIA_RESOLUTION_MEDIUM",
			"safetySettings": []any{
				map[string]any{
					"category":  "HARM_CATEGORY_HATE_SPEECH",
					"threshold": "BLOCK_LOW_AND_ABOVE",
				},
			},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("tool ProcessRequest clearing req.Config.SafetySettings omits safetySettings without mutating agent config", func(t *testing.T) {
		srv := startSetupCaptureServer(t)
		agentCfg := newAgentGenConfig()
		clearSafetyTool := &requestMutatingTool{
			name: "clear_safety",
			mutate: func(_ agent.Context, req *model.LLMRequest) error {
				req.Config.SafetySettings = []*genai.SafetySetting{}
				return nil
			},
		}
		llmAg := newLiveAgent(t, llmagent.Config{
			Name:                  "clear_safety_agent",
			Model:                 newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv.wsURL, genai.BackendGeminiAPI),
			GenerateContentConfig: agentCfg,
			Tools:                 []tool.Tool{clearSafetyTool},
		})
		_ = runDirectLiveSetup(t, llmAg, &agent.RunConfig{})
		setup := srv.waitSetup(t)
		got := extractOptionalSetupFields(setup)

		want := map[string]any{
			"inputAudioTranscription":  map[string]any{},
			"outputAudioTranscription": map[string]any{},
			"temperature":              float64(0),
			"topP":                     float64(0.75),
			"topK":                     float64(40),
			"maxOutputTokens":          float64(256),
			"seed":                     float64(0),
			"mediaResolution":          "MEDIA_RESOLUTION_MEDIUM",
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
		}
		if gotLen := len(agentCfg.SafetySettings); gotLen != 1 {
			t.Errorf("len(agentCfg.SafetySettings) = %d, want 1", gotLen)
		}
	})
}

// vertexClientGeminiVariantLLM wraps a Vertex AI *genai.Client while reporting
// BackendGeminiAPI from GetGoogleLLMVariant, matching test doubles that swap
// the live client to Vertex AI on reconnect.
type vertexClientGeminiVariantLLM struct {
	model.LLM
}

func (m *vertexClientGeminiVariantLLM) GetGoogleLLMVariant() genai.Backend {
	return genai.BackendGeminiAPI
}

func (m *vertexClientGeminiVariantLLM) Client() *genai.Client {
	return m.LLM.(interface{ Client() *genai.Client }).Client()
}

func TestRunLive_DirectLiveRequestQueueStreamsNormalizesAndRejectsFunctionCalls(t *testing.T) {
	t.Run("queued FunctionCall with RealtimeInput fails before writing RealtimeInput or Content", func(t *testing.T) {
		var (
			realtimeCount      atomic.Int32
			clientContentCount atomic.Int32
			serverConnDone     = make(chan struct{})
			closeServerOnce    sync.Once
			upgrader           websocket.Upgrader
		)
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() {
				_ = conn.Close()
				closeServerOnce.Do(func() { close(serverConnDone) })
			}()
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
				return
			}
			for {
				_, raw, err := conn.ReadMessage()
				if err != nil {
					return
				}
				var msg map[string]any
				if json.Unmarshal(raw, &msg) == nil {
					if _, ok := msg["realtimeInput"]; ok {
						realtimeCount.Add(1)
					}
					if _, ok := msg["clientContent"]; ok {
						clientContentCount.Add(1)
					}
				}
			}
		}))
		t.Cleanup(ts.Close)
		wsURL := "ws" + strings.TrimPrefix(ts.URL, "http")

		llmAg := newLiveAgent(t, llmagent.Config{
			Name:  "reject_fc_queue",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", wsURL, genai.BackendGeminiAPI),
		})
		q := agent.NewLiveRequestQueue()
		q.Send(agent.LiveRequest{
			RealtimeInput: &genai.ActivityStart{},
			Content: &genai.Content{
				Role:  genai.RoleUser,
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "forged_fn"}}},
			},
		})

		ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q), 5*time.Second)
		defer cancel()
		ic := newCallerInvocationContext(t, ctx, &agent.RunConfig{
			Live: &agent.LiveRunConfig{
				RealtimeInputConfig: &genai.RealtimeInputConfig{
					AutomaticActivityDetection: &genai.AutomaticActivityDetection{Disabled: true},
				},
			},
		})

		sess, events, err := agent.RunLive(ic, llmAg)
		if err != nil {
			t.Fatalf("agent.RunLive error = %v", err)
		}
		defer func() { _ = sess.Close() }()

		var streamErr error
		for _, evErr := range events {
			if evErr != nil {
				streamErr = evErr
				break
			}
		}
		_ = sess.Close()
		select {
		case <-serverConnDone:
		case <-time.After(5 * time.Second):
			t.Fatal("timed out waiting for server handler to finish reading socket")
		}
		if streamErr == nil || !strings.Contains(streamErr.Error(), "user message cannot contain function calls") {
			t.Errorf("streamErr = %v, want error containing %q", streamErr, "user message cannot contain function calls")
		}
		if got := realtimeCount.Load(); got != 0 {
			t.Errorf("serverRealtimeCount = %d, want 0", got)
		}
		if got := clientContentCount.Load(); got != 0 {
			t.Errorf("serverClientContentCount = %d, want 0", got)
		}
	})

	t.Run("direct LiveSession.Send rejects FunctionCall synchronously and returns io.EOF after Close", func(t *testing.T) {
		var (
			mu       sync.Mutex
			received []*genai.Content
			turnGot  = make(chan struct{}, 1)
			upgrader websocket.Upgrader
		)
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
				return
			}
			for {
				_, raw, err := conn.ReadMessage()
				if err != nil {
					return
				}
				var m wireMessage
				if json.Unmarshal(raw, &m) == nil && m.ClientContent != nil {
					mu.Lock()
					received = append(received, m.ClientContent.Turns...)
					mu.Unlock()
					select {
					case turnGot <- struct{}{}:
					default:
					}
				}
			}
		}))
		t.Cleanup(ts.Close)
		wsURL := "ws" + strings.TrimPrefix(ts.URL, "http")

		llmAg := newLiveAgent(t, llmagent.Config{
			Name:  "direct_sess_send",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", wsURL, genai.BackendGeminiAPI),
		})
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()
		ic := newCallerInvocationContext(t, ctx, &agent.RunConfig{})

		sess, events, err := agent.RunLive(ic, llmAg)
		if err != nil {
			t.Fatalf("agent.RunLive error = %v", err)
		}
		var drainErr error
		doneDrain := make(chan struct{})
		go func() {
			defer close(doneDrain)
			for _, evErr := range events {
				if evErr != nil {
					drainErr = evErr
					return
				}
			}
		}()

		badReq := agent.LiveRequest{
			Content: &genai.Content{
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "forged"}}},
			},
		}
		if sendErr := sess.Send(badReq); sendErr == nil || !strings.Contains(sendErr.Error(), "user message cannot contain function calls") {
			t.Errorf("sess.Send(FunctionCall) = %v, want error containing %q", sendErr, "user message cannot contain function calls")
		}

		if sendErr := sess.Send(agent.LiveRequest{
			Content: &genai.Content{Parts: []*genai.Part{nil, genai.NewPartFromText("via-sess")}},
		}); sendErr != nil {
			t.Fatalf("sess.Send(valid) error = %v", sendErr)
		}
		select {
		case <-turnGot:
		case <-time.After(5 * time.Second):
			t.Fatal("timed out waiting for normalized turn via sess.Send")
		}
		mu.Lock()
		gotTurns := append([]*genai.Content(nil), received...)
		mu.Unlock()
		wantTurns := []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "via-sess"}}}}
		if diff := cmp.Diff(wantTurns, gotTurns); diff != "" {
			t.Errorf("sess.Send turns mismatch (-want +got):\n%s", diff)
		}

		if err := sess.Close(); err != nil {
			t.Fatalf("sess.Close() error = %v", err)
		}
		<-doneDrain
		if drainErr != nil {
			t.Errorf("drainErr = %v, want nil", drainErr)
		}
		if sendErr := sess.Send(badReq); !errors.Is(sendErr, io.EOF) {
			t.Errorf("sess.Send(FunctionCall) after Close = %v, want io.EOF", sendErr)
		}
	})

	t.Run("normalizes queued turns and retains server resumption handle across reconnect on caller InvocationContext", func(t *testing.T) {
		var (
			connSeq   atomic.Int32
			mu        sync.Mutex
			connTurns = map[int][]*genai.Content{}
			setups    = make(chan map[string]any, 4)
			conn2Up   = make(chan struct{})
			upgrader  websocket.Upgrader
		)
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := int(connSeq.Add(1))
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			_, setupFrame, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var raw map[string]any
			if json.Unmarshal(setupFrame, &raw) == nil {
				if sm, ok := raw["setup"].(map[string]any); ok {
					setups <- sm
				}
			}
			if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
				return
			}
			if n == 2 {
				close(conn2Up)
			}
			for {
				_, data, err := conn.ReadMessage()
				if err != nil {
					return
				}
				var m wireMessage
				if json.Unmarshal(data, &m) != nil || m.ClientContent == nil {
					continue
				}
				mu.Lock()
				connTurns[n] = append(connTurns[n], m.ClientContent.Turns...)
				mu.Unlock()
				if n == 1 {
					_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"sessionResumptionUpdate":{"newHandle":"h-direct","resumable":true}}`))
					return
				}
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"second-done"}]},"turnComplete":true}}`))
			}
		}))
		t.Cleanup(ts.Close)
		wsURL := "ws" + strings.TrimPrefix(ts.URL, "http")

		baseVertexModel := newTestGeminiModel(t, "gemini-live-2.5-flash-preview", wsURL, genai.BackendVertexAI)
		wrappedModel := &vertexClientGeminiVariantLLM{LLM: baseVertexModel}
		llmAg := newLiveAgent(t, llmagent.Config{
			Name:  "direct_reconnect_agent",
			Model: wrappedModel,
		})

		q := agent.NewLiveRequestQueue()
		// Leading nil part + empty Role: must normalize to Role "user" and 1 part without panicking.
		q.SendContent(&genai.Content{
			Parts: []*genai.Part{nil, genai.NewPartFromText("first")},
		})

		ctx, cancel := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q), 15*time.Second)
		defer cancel()
		ic := newCallerInvocationContext(t, ctx, &agent.RunConfig{
			Live: &agent.LiveRunConfig{
				SessionResumption: &genai.SessionResumptionConfig{
					Handle:      "h-initial",
					Transparent: false,
				},
			},
		})

		sess, events, err := agent.RunLive(ic, llmAg)
		if err != nil {
			t.Fatalf("agent.RunLive error = %v", err)
		}
		defer func() { _ = sess.Close() }()

		go func() {
			select {
			case <-conn2Up:
				q.SendContent(&genai.Content{
					Parts: []*genai.Part{nil, genai.NewPartFromText("second")},
				})
			case <-ctx.Done():
			}
		}()

		var streamErr error
		for ev, evErr := range events {
			if evErr != nil {
				streamErr = evErr
				break
			}
			if ev != nil && ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p != nil && p.Text == "second-done" {
						q.Close()
					}
				}
			}
		}
		if streamErr != nil {
			t.Fatalf("streamErr = %v, want nil", streamErr)
		}

		var setup1, setup2 map[string]any
		select {
		case setup1 = <-setups:
		case <-time.After(5 * time.Second):
			t.Fatal("missing setup1")
		}
		select {
		case setup2 = <-setups:
		case <-time.After(5 * time.Second):
			t.Fatal("missing setup2")
		}

		// Connection 1 seeds the caller handle and defaults Transparent: true on Vertex AI.
		wantSR1 := map[string]any{"handle": "h-initial", "transparent": true}
		if diff := cmp.Diff(wantSR1, extractOptionalSetupFields(setup1)["sessionResumption"]); diff != "" {
			t.Errorf("connection 1 sessionResumption mismatch (-want +got):\n%s", diff)
		}
		// AM2.1 & AM2.2: Connection 2 on !isIContext must use "h-direct" and set Transparent: true via client.ClientConfig().Backend.
		wantSR2 := map[string]any{"handle": "h-direct", "transparent": true}
		if diff := cmp.Diff(wantSR2, extractOptionalSetupFields(setup2)["sessionResumption"]); diff != "" {
			t.Errorf("connection 2 sessionResumption mismatch (-want +got):\n%s", diff)
		}

		mu.Lock()
		gotConn1 := append([]*genai.Content(nil), connTurns[1]...)
		gotConn2 := append([]*genai.Content(nil), connTurns[2]...)
		mu.Unlock()

		wantConn1 := []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "first"}}}}
		wantConn2 := []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "second"}}}}
		if diff := cmp.Diff(wantConn1, gotConn1); diff != "" {
			t.Errorf("connection 1 turns mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(wantConn2, gotConn2); diff != "" {
			t.Errorf("connection 2 turns mismatch (-want +got):\n%s", diff)
		}
	})
}

func runRunnerLiveCaptureSetup(t *testing.T, r *runner.Runner, userID, sessionID string, liveCfg agent.LiveRunConfig, srv *setupCaptureServer) map[string]any {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()

	sess, events, err := r.RunLive(ctx, userID, sessionID, liveCfg)
	if err != nil {
		t.Fatalf("r.RunLive error = %v", err)
	}
	var drainErr error
	doneDrain := make(chan struct{})
	go func() {
		defer close(doneDrain)
		for _, evErr := range events {
			if evErr != nil {
				drainErr = evErr
				return
			}
		}
	}()

	setup := srv.waitSetup(t)
	if closeErr := sess.Close(); closeErr != nil {
		t.Fatalf("sess.Close error = %v", closeErr)
	}
	<-doneDrain
	if drainErr != nil {
		t.Fatalf("stream drain error = %v", drainErr)
	}
	return setup
}

func TestRunLive_AudioTranscriptionFourStateMatrixAndCallerNonMutation(t *testing.T) {
	type matrixCase struct {
		name         string
		inCfg        *genai.AudioTranscriptionConfig
		disableIn    bool
		outCfg       *genai.AudioTranscriptionConfig
		disableOut   bool
		wantSetup    map[string]any
		wantInLangs  []string
		wantOutLangs []string
	}
	tests := []matrixCase{
		{
			name: "both_nil_and_not_disabled",
			wantSetup: map[string]any{
				"inputAudioTranscription":  map[string]any{},
				"outputAudioTranscription": map[string]any{},
			},
		},
		{
			name:      "disable_input_only_with_nil_pointers",
			disableIn: true,
			wantSetup: map[string]any{
				"outputAudioTranscription": map[string]any{},
			},
		},
		{
			name:       "disable_output_only_with_nil_pointers",
			disableOut: true,
			wantSetup: map[string]any{
				"inputAudioTranscription": map[string]any{},
			},
		},
		{
			name:       "disable_both_with_nil_pointers",
			disableIn:  true,
			disableOut: true,
			wantSetup:  map[string]any{},
		},
		{
			name:      "disable_input_wins_over_non_nil_input_while_non_nil_output_forwards",
			inCfg:     &genai.AudioTranscriptionConfig{LanguageCodes: []string{"en-US"}},
			disableIn: true,
			outCfg:    &genai.AudioTranscriptionConfig{LanguageCodes: []string{"fr-FR"}},
			wantSetup: map[string]any{
				"outputAudioTranscription": map[string]any{"languageCodes": []any{"fr-FR"}},
			},
			wantInLangs:  []string{"en-US"},
			wantOutLangs: []string{"fr-FR"},
		},
		{
			name:       "disable_output_wins_over_non_nil_output_while_non_nil_input_forwards",
			inCfg:      &genai.AudioTranscriptionConfig{LanguageCodes: []string{"de-DE"}},
			outCfg:     &genai.AudioTranscriptionConfig{LanguageCodes: []string{"es-ES"}},
			disableOut: true,
			wantSetup: map[string]any{
				"inputAudioTranscription": map[string]any{"languageCodes": []any{"de-DE"}},
			},
			wantInLangs:  []string{"de-DE"},
			wantOutLangs: []string{"es-ES"},
		},
		{
			name:         "disable_both_wins_over_both_non_nil_pointers",
			inCfg:        &genai.AudioTranscriptionConfig{LanguageCodes: []string{"en-US"}},
			disableIn:    true,
			outCfg:       &genai.AudioTranscriptionConfig{LanguageCodes: []string{"ja-JP"}},
			disableOut:   true,
			wantSetup:    map[string]any{},
			wantInLangs:  []string{"en-US"},
			wantOutLangs: []string{"ja-JP"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := startSetupCaptureServer(t)
			llmAg := newLiveAgent(t, llmagent.Config{
				Name:  "four_state_matrix_agent",
				Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv.wsURL, genai.BackendGeminiAPI),
			})
			liveCfg := &agent.LiveRunConfig{
				InputAudioTranscription:         tc.inCfg,
				DisableInputAudioTranscription:  tc.disableIn,
				OutputAudioTranscription:        tc.outCfg,
				DisableOutputAudioTranscription: tc.disableOut,
			}

			_ = runDirectLiveSetup(t, llmAg, &agent.RunConfig{Live: liveCfg})
			setup := srv.waitSetup(t)
			got := extractOptionalSetupFields(setup)
			if diff := cmp.Diff(tc.wantSetup, got); diff != "" {
				t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
			}

			if liveCfg.InputAudioTranscription != tc.inCfg {
				t.Errorf("caller InputAudioTranscription pointer mutated: got %p, want %p", liveCfg.InputAudioTranscription, tc.inCfg)
			}
			if liveCfg.OutputAudioTranscription != tc.outCfg {
				t.Errorf("caller OutputAudioTranscription pointer mutated: got %p, want %p", liveCfg.OutputAudioTranscription, tc.outCfg)
			}
			if liveCfg.DisableInputAudioTranscription != tc.disableIn {
				t.Errorf("caller DisableInputAudioTranscription = %v, want %v", liveCfg.DisableInputAudioTranscription, tc.disableIn)
			}
			if liveCfg.DisableOutputAudioTranscription != tc.disableOut {
				t.Errorf("caller DisableOutputAudioTranscription = %v, want %v", liveCfg.DisableOutputAudioTranscription, tc.disableOut)
			}
			if tc.inCfg != nil {
				if diff := cmp.Diff(tc.wantInLangs, liveCfg.InputAudioTranscription.LanguageCodes); diff != "" {
					t.Errorf("caller InputAudioTranscription.LanguageCodes mutated (-want +got):\n%s", diff)
				}
			}
			if tc.outCfg != nil {
				if diff := cmp.Diff(tc.wantOutLangs, liveCfg.OutputAudioTranscription.LanguageCodes); diff != "" {
					t.Errorf("caller OutputAudioTranscription.LanguageCodes mutated (-want +got):\n%s", diff)
				}
			}
		})
	}
}

func TestRunnerRunLive_MultiAgentAndSequentialRootRespectTranscriptionDefaultsAndOptOut(t *testing.T) {
	newMultiAgentRunner := func(t *testing.T) (*runner.Runner, session.Service, *setupCaptureServer, *setupCaptureServer) {
		t.Helper()
		parentSrv := startSetupCaptureServer(t)
		childSrv := startSetupCaptureServer(t)
		child := newLiveAgent(t, llmagent.Config{
			Name:  "child",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", childSrv.wsURL, genai.BackendGeminiAPI),
		})
		parent := newLiveAgent(t, llmagent.Config{
			Name:      "parent",
			Model:     newTestGeminiModel(t, "gemini-live-2.5-flash-preview", parentSrv.wsURL, genai.BackendGeminiAPI),
			SubAgents: []agent.Agent{child},
		})
		svc := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:        "app",
			Agent:          parent,
			SessionService: svc,
		})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}
		return r, svc, parentSrv, childSrv
	}

	t.Run("multi_agent_root_zero_config_defaults_both", func(t *testing.T) {
		r, svc, parentSrv, childSrv := newMultiAgentRunner(t)
		if _, err := svc.Create(t.Context(), &session.CreateRequest{
			AppName:   "app",
			UserID:    "user-1",
			SessionID: "sess-zero",
		}); err != nil {
			t.Fatalf("session.Create: %v", err)
		}

		setup := runRunnerLiveCaptureSetup(t, r, "user-1", "sess-zero", agent.LiveRunConfig{}, parentSrv)
		if got := childSrv.dialCount.Load(); got != 0 {
			t.Errorf("childSrv.dialCount = %d, want 0", got)
		}
		got := extractOptionalSetupFields(setup)
		want := map[string]any{
			"responseModalities":       []any{"AUDIO"},
			"inputAudioTranscription":  map[string]any{},
			"outputAudioTranscription": map[string]any{},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
		}

		createdZeroChildSess, err := svc.Create(t.Context(), &session.CreateRequest{
			AppName:   "app",
			UserID:    "user-1",
			SessionID: "sess-zero-child",
		})
		if err != nil {
			t.Fatalf("session.Create(sess-zero-child): %v", err)
		}
		if err := svc.AppendEvent(t.Context(), createdZeroChildSess.Session, seedHistoryEvent(t, "child", genai.NewContentFromText("prior child turn", genai.RoleModel))); err != nil {
			t.Fatalf("AppendEvent(child): %v", err)
		}

		childSetup := runRunnerLiveCaptureSetup(t, r, "user-1", "sess-zero-child", agent.LiveRunConfig{}, childSrv)
		if got := parentSrv.dialCount.Load(); got != 1 {
			t.Errorf("parentSrv.dialCount after child-routed zero-config session = %d, want 1", got)
		}
		if got := childSrv.dialCount.Load(); got != 1 {
			t.Errorf("childSrv.dialCount after child-routed zero-config session = %d, want 1", got)
		}
		if diff := cmp.Diff(want, extractOptionalSetupFields(childSetup)); diff != "" {
			t.Errorf("routed child zero-config setup fields mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("multi_agent_root_disable_input_only_keeps_output_default", func(t *testing.T) {
		r, svc, parentSrv, childSrv := newMultiAgentRunner(t)
		if _, err := svc.Create(t.Context(), &session.CreateRequest{
			AppName:   "app",
			UserID:    "user-1",
			SessionID: "sess-disable-in",
		}); err != nil {
			t.Fatalf("session.Create: %v", err)
		}

		setup := runRunnerLiveCaptureSetup(t, r, "user-1", "sess-disable-in", agent.LiveRunConfig{
			DisableInputAudioTranscription: true,
		}, parentSrv)
		if got := childSrv.dialCount.Load(); got != 0 {
			t.Errorf("childSrv.dialCount = %d, want 0", got)
		}
		got := extractOptionalSetupFields(setup)
		want := map[string]any{
			"responseModalities":       []any{"AUDIO"},
			"outputAudioTranscription": map[string]any{},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("setup fields mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("multi_agent_root_disable_both_with_audio_modality_and_routed_child", func(t *testing.T) {
		r, svc, parentSrv, childSrv := newMultiAgentRunner(t)
		liveCfg := agent.LiveRunConfig{
			ResponseModalities:              []genai.Modality{genai.ModalityAudio},
			DisableInputAudioTranscription:  true,
			DisableOutputAudioTranscription: true,
		}
		want := map[string]any{
			"responseModalities": []any{"AUDIO"},
		}

		if _, err := svc.Create(t.Context(), &session.CreateRequest{
			AppName:   "app",
			UserID:    "user-1",
			SessionID: "sess-parent",
		}); err != nil {
			t.Fatalf("session.Create(sess-parent): %v", err)
		}
		parentSetup := runRunnerLiveCaptureSetup(t, r, "user-1", "sess-parent", liveCfg, parentSrv)
		if got := parentSrv.dialCount.Load(); got != 1 {
			t.Errorf("parentSrv.dialCount after fresh session = %d, want 1", got)
		}
		if got := childSrv.dialCount.Load(); got != 0 {
			t.Errorf("childSrv.dialCount after fresh session = %d, want 0", got)
		}
		if diff := cmp.Diff(want, extractOptionalSetupFields(parentSetup)); diff != "" {
			t.Errorf("parent setup fields mismatch (-want +got):\n%s", diff)
		}

		createdChildSess, err := svc.Create(t.Context(), &session.CreateRequest{
			AppName:   "app",
			UserID:    "user-1",
			SessionID: "sess-child",
		})
		if err != nil {
			t.Fatalf("session.Create(sess-child): %v", err)
		}
		if err := svc.AppendEvent(t.Context(), createdChildSess.Session, seedHistoryEvent(t, "child", genai.NewContentFromText("prior child turn", genai.RoleModel))); err != nil {
			t.Fatalf("AppendEvent(child): %v", err)
		}

		childSetup := runRunnerLiveCaptureSetup(t, r, "user-1", "sess-child", liveCfg, childSrv)
		if got := parentSrv.dialCount.Load(); got != 1 {
			t.Errorf("parentSrv.dialCount after child-routed session = %d, want 1 (no new dial on parentSrv)", got)
		}
		if got := childSrv.dialCount.Load(); got != 1 {
			t.Errorf("childSrv.dialCount after child-routed session = %d, want 1", got)
		}
		if diff := cmp.Diff(want, extractOptionalSetupFields(childSetup)); diff != "" {
			t.Errorf("routed child setup fields mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("sequential_agent_root_propagates_partial_opt_out", func(t *testing.T) {
		subSrv := startSetupCaptureServer(t)
		sub1 := newLiveAgent(t, llmagent.Config{
			Name:  "sub1",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", subSrv.wsURL, genai.BackendGeminiAPI),
		})
		seqRoot, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{
				Name:      "seq_root",
				SubAgents: []agent.Agent{sub1},
			},
		})
		if err != nil {
			t.Fatalf("sequentialagent.New: %v", err)
		}
		svc := session.InMemoryService()
		if _, err := svc.Create(t.Context(), &session.CreateRequest{
			AppName:   "app",
			UserID:    "user-1",
			SessionID: "sess-seq",
		}); err != nil {
			t.Fatalf("session.Create: %v", err)
		}
		r, err := runner.New(runner.Config{
			AppName:        "app",
			Agent:          seqRoot,
			SessionService: svc,
		})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		setup := runRunnerLiveCaptureSetup(t, r, "user-1", "sess-seq", agent.LiveRunConfig{
			DisableOutputAudioTranscription: true,
		}, subSrv)
		got := extractOptionalSetupFields(setup)
		want := map[string]any{
			"responseModalities":      []any{"AUDIO"},
			"inputAudioTranscription": map[string]any{},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("SequentialAgent sub1 setup fields mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestRunLive_SnapshotsDisableAudioTranscriptionFlagsBeforeReturnAndAcrossReconnect(t *testing.T) {
	t.Run("post_return_mutation_during_preprocess_and_across_reconnect", func(t *testing.T) {
		var (
			connSeq  atomic.Int32
			setups   = make(chan map[string]any, 4)
			upgrader websocket.Upgrader
		)
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := int(connSeq.Add(1))
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			_, setupFrame, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var raw map[string]any
			if json.Unmarshal(setupFrame, &raw) == nil {
				if sm, ok := raw["setup"].(map[string]any); ok {
					setups <- sm
				}
			}
			if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
				return
			}
			if n == 1 {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"sessionResumptionUpdate":{"newHandle":"h-optout","resumable":true}}`))
				return
			}
			if n == 2 {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"run1-done"}]},"turnComplete":true}}`))
			}
			for {
				if _, _, err := conn.ReadMessage(); err != nil {
					return
				}
			}
		}))
		t.Cleanup(ts.Close)
		wsURL := "ws" + strings.TrimPrefix(ts.URL, "http")

		var (
			providerCalls     atomic.Int32
			enteredPreprocess = make(chan struct{})
			releasePreprocess = make(chan struct{})
		)
		llmAg := newLiveAgent(t, llmagent.Config{
			Name:  "snapshot_disable_flags_agent",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", wsURL, genai.BackendVertexAI),
			InstructionProvider: func(_ agent.ReadonlyContext) (string, error) {
				if providerCalls.Add(1) == 1 {
					close(enteredPreprocess)
					<-releasePreprocess
				}
				return "snapshot disable instruction", nil
			},
		})

		liveCfg := &agent.LiveRunConfig{
			DisableInputAudioTranscription:  true,
			DisableOutputAudioTranscription: false,
			SessionResumption:               &genai.SessionResumptionConfig{Transparent: true},
		}

		q1 := agent.NewLiveRequestQueue()
		ctx1, cancel1 := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q1), 15*time.Second)
		defer cancel1()
		ic1 := newCallerInvocationContext(t, ctx1, &agent.RunConfig{Live: liveCfg})

		sess1, events1, err := agent.RunLive(ic1, llmAg)
		if err != nil {
			t.Fatalf("Run 1 agent.RunLive error = %v", err)
		}
		defer func() { _ = sess1.Close() }()

		select {
		case <-enteredPreprocess:
		case <-time.After(5 * time.Second):
			t.Fatal("timed out waiting for InstructionProvider in Run 1")
		}

		// Mutate Disable* flags and SessionResumption immediately after RunLive
		// returns while Run 1's goroutine is paused in preprocessRecording.
		liveCfg.DisableInputAudioTranscription = false
		liveCfg.DisableOutputAudioTranscription = true
		liveCfg.SessionResumption = nil

		close(releasePreprocess)

		for ev, evErr := range events1 {
			if evErr != nil {
				t.Fatalf("Run 1 stream error = %v", evErr)
			}
			if ev != nil && ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p != nil && p.Text == "run1-done" {
						q1.Close()
					}
				}
			}
		}

		run1Conn1Setup := <-setups
		run1Conn2Setup := <-setups

		wantRun1Conn1 := map[string]any{
			"outputAudioTranscription": map[string]any{},
			"sessionResumption":        map[string]any{"transparent": true},
		}
		if diff := cmp.Diff(wantRun1Conn1, extractOptionalSetupFields(run1Conn1Setup)); diff != "" {
			t.Errorf("Run 1 Connection 1 setup mismatch (-want +got):\n%s", diff)
		}

		wantRun1Conn2 := map[string]any{
			"outputAudioTranscription": map[string]any{},
			"sessionResumption":        map[string]any{"handle": "h-optout", "transparent": true},
		}
		if diff := cmp.Diff(wantRun1Conn2, extractOptionalSetupFields(run1Conn2Setup)); diff != "" {
			t.Errorf("Run 1 Connection 2 setup mismatch (-want +got):\n%s", diff)
		}

		// Run 2 reusing mutated liveCfg must reflect the flipped Disable* flags.
		_ = runDirectLiveSetup(t, llmAg, &agent.RunConfig{Live: liveCfg})
		run2Setup := <-setups
		wantRun2 := map[string]any{
			"inputAudioTranscription": map[string]any{},
		}
		if diff := cmp.Diff(wantRun2, extractOptionalSetupFields(run2Setup)); diff != "" {
			t.Errorf("Run 2 setup mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("concurrent_invocations_on_shared_zero_live_config_and_context_cancel", func(t *testing.T) {
		srv1 := startSetupCaptureServer(t)
		srv2 := startSetupCaptureServer(t)
		ag1 := newLiveAgent(t, llmagent.Config{
			Name:  "shared_zero_1",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv1.wsURL, genai.BackendGeminiAPI),
		})
		ag2 := newLiveAgent(t, llmagent.Config{
			Name:  "shared_zero_2",
			Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", srv2.wsURL, genai.BackendGeminiAPI),
		})

		sharedZero := &agent.LiveRunConfig{}
		sharedRC := &agent.RunConfig{Live: sharedZero}

		ic1Base := newCallerInvocationContext(t, t.Context(), sharedRC)
		ic2Base := newCallerInvocationContext(t, t.Context(), sharedRC)

		var (
			setup1, setup2 map[string]any
			err1, err2     error
			wg             sync.WaitGroup
		)
		wg.Add(2)

		go func() {
			defer wg.Done()
			q1 := agent.NewLiveRequestQueue()
			ctx1, cancel1 := context.WithTimeout(agent.WithLiveRequestQueue(t.Context(), q1), 10*time.Second)
			defer cancel1()
			ic1 := ic1Base.WithContext(ctx1)

			sess1, events1, startErr := agent.RunLive(ic1, ag1)
			if startErr != nil {
				err1 = startErr
				return
			}
			defer func() { _ = sess1.Close() }()

			done := make(chan struct{})
			go func() {
				defer close(done)
				for _, evErr := range events1 {
					if evErr != nil {
						err1 = evErr
						return
					}
				}
			}()

			select {
			case setup1 = <-srv1.setups:
			case <-time.After(10 * time.Second):
				err1 = errors.New("timed out waiting for setup1")
				q1.Close()
				<-done
				return
			}
			q1.Close()
			<-done
		}()

		go func() {
			defer wg.Done()
			q2 := agent.NewLiveRequestQueue()
			ctx2, cancel2 := context.WithCancel(agent.WithLiveRequestQueue(t.Context(), q2))
			defer cancel2()
			ic2 := ic2Base.WithContext(ctx2)

			sess2, events2, startErr := agent.RunLive(ic2, ag2)
			if startErr != nil {
				err2 = startErr
				return
			}
			defer func() { _ = sess2.Close() }()

			done := make(chan struct{})
			go func() {
				defer close(done)
				for _, evErr := range events2 {
					if evErr != nil {
						err2 = evErr
						return
					}
				}
			}()

			select {
			case setup2 = <-srv2.setups:
			case <-time.After(10 * time.Second):
				cancel2()
				<-done
				err2 = errors.New("timed out waiting for setup2")
				return
			}
			cancel2()
			<-done
		}()

		wg.Wait()

		if err1 != nil {
			t.Errorf("goroutine 1 stream error = %v, want nil", err1)
		}
		if !errors.Is(err2, context.Canceled) {
			t.Errorf("goroutine 2 stream error = %v, want context.Canceled", err2)
		}

		wantSetup := map[string]any{
			"inputAudioTranscription":  map[string]any{},
			"outputAudioTranscription": map[string]any{},
		}
		if diff := cmp.Diff(wantSetup, extractOptionalSetupFields(setup1)); diff != "" {
			t.Errorf("goroutine 1 setup mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(wantSetup, extractOptionalSetupFields(setup2)); diff != "" {
			t.Errorf("goroutine 2 setup mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(agent.LiveRunConfig{}, *sharedZero); diff != "" {
			t.Errorf("sharedZero mutated (-want +got):\n%s", diff)
		}
	})
}

type customNonMutableState struct {
	mu      sync.Mutex
	values  map[string]any
	failKey string
	failErr error
}

func (s *customNonMutableState) Get(k string) (any, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	v, ok := s.values[k]
	if !ok {
		return nil, session.ErrStateKeyNotExist
	}
	return v, nil
}

func (s *customNonMutableState) Set(k string, v any) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.failKey != "" && k == s.failKey {
		return s.failErr
	}
	s.values[k] = v
	return nil
}

func (s *customNonMutableState) All() iter.Seq2[string, any] {
	return func(yield func(string, any) bool) {
		s.mu.Lock()
		snap := maps.Clone(s.values)
		s.mu.Unlock()
		for k, v := range snap {
			if !yield(k, v) {
				return
			}
		}
	}
}

type customNonMutableEvents struct{}

func (customNonMutableEvents) All() iter.Seq[*session.Event] {
	return func(func(*session.Event) bool) {}
}
func (customNonMutableEvents) Len() int              { return 0 }
func (customNonMutableEvents) At(int) *session.Event { return nil }

type customNonMutableSession struct {
	st *customNonMutableState
}

func (s *customNonMutableSession) ID() string                { return "custom-sess" }
func (s *customNonMutableSession) AppName() string           { return "app" }
func (s *customNonMutableSession) UserID() string            { return "user-1" }
func (s *customNonMutableSession) State() session.State      { return s.st }
func (s *customNonMutableSession) Events() session.Events    { return customNonMutableEvents{} }
func (s *customNonMutableSession) LastUpdateTime() time.Time { return time.Time{} }

func startDirectStateTestWSServer(t *testing.T, onConn func(conn *websocket.Conn)) (wsURL string, connClosed <-chan struct{}) {
	t.Helper()
	closed := make(chan struct{})
	var closeOnce sync.Once
	var upgrader websocket.Upgrader
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer closeOnce.Do(func() { close(closed) })
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		onConn(conn)
	}))
	t.Cleanup(ts.Close)
	return "ws" + strings.TrimPrefix(ts.URL, "http"), closed
}

func TestRunLive_DirectAgentAppliesStateDeltaAndPartialInMemory(t *testing.T) {
	for _, useQueue := range []bool{true, false} {
		modeName := "direct_sess_send"
		if useQueue {
			modeName = "with_context_queue"
		}
		t.Run("mutable_session_"+modeName, func(t *testing.T) {
			type emptyArgs struct{}
			sftSawChunk := make(chan struct{})
			var sftOnce sync.Once

			sft, err := functiontool.NewStreaming(functiontool.Config{
				Name:        "direct_stream_fn",
				Description: "streams one chunk",
			}, func(ctx agent.Context, _ emptyArgs) iter.Seq2[string, error] {
				return func(yield func(string, error) bool) {
					yield("bg-chunk", nil)
				}
			})
			if err != nil {
				t.Fatalf("NewStreaming: %v", err)
			}

			var (
				wireMu     sync.Mutex
				wireFrames []string
			)
			wsURL, connClosed := startDirectStateTestWSServer(t, func(conn *websocket.Conn) {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"toolCall":{"functionCalls":[{"id":"fc-1","name":"direct_stream_fn","args":{}}]}}`))
				for {
					_, raw, err := conn.ReadMessage()
					if err != nil {
						return
					}
					s := string(raw)
					if strings.Contains(s, "Function direct_stream_fn returned: bg-chunk") {
						sftOnce.Do(func() { close(sftSawChunk) })
						continue
					}
					if strings.Contains(s, `"toolResponse"`) {
						continue
					}
					wireMu.Lock()
					wireFrames = append(wireFrames, s)
					wireMu.Unlock()
				}
			})

			llmAg := newLiveAgent(t, llmagent.Config{
				Name:  "direct_state_agent",
				Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", wsURL, genai.BackendGeminiAPI),
				Tools: []tool.Tool{sft},
			})

			baseCtx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()

			var q *agent.LiveRequestQueue
			if useQueue {
				q = agent.NewLiveRequestQueue()
				baseCtx = agent.WithLiveRequestQueue(baseCtx, q)
			}
			ic := newCallerInvocationContext(t, baseCtx, &agent.RunConfig{
				Live: &agent.LiveRunConfig{},
			})

			sess, events, err := agent.RunLive(ic, llmAg)
			if err != nil {
				t.Fatalf("agent.RunLive error = %v", err)
			}
			defer func() { _ = sess.Close() }()

			sendReq := func(req agent.LiveRequest) {
				if useQueue {
					q.Send(req)
				} else if sendErr := sess.Send(req); sendErr != nil {
					t.Errorf("sess.Send(%+v) = %v", req, sendErr)
				}
			}

			go func() {
				select {
				case <-sftSawChunk:
				case <-baseCtx.Done():
					return
				}
				sendReq(agent.LiveRequest{
					Content:    genai.NewContentFromText("p", genai.RoleUser),
					Partial:    true,
					StateDelta: map[string]any{"k1": "v1", "temp:tk": "tv"},
				})
				sendReq(agent.LiveRequest{
					Content:    genai.NewContentFromText("full", genai.RoleUser),
					Partial:    false,
					StateDelta: map[string]any{"k2": "v2"},
				})
				sendReq(agent.LiveRequest{
					Close:      true,
					StateDelta: map[string]any{"k3": "v3"},
				})
			}()

			for _, evErr := range events {
				if evErr != nil && !errors.Is(evErr, io.EOF) && !strings.Contains(evErr.Error(), "closed") {
					t.Fatalf("stream error = %v", evErr)
				}
			}
			<-connClosed

			gotState := maps.Collect(ic.Session().State().All())
			wantState := map[string]any{
				"k1":      "v1",
				"temp:tk": "tv",
				"k2":      "v2",
				"k3":      "v3",
			}
			if diff := cmp.Diff(wantState, gotState); diff != "" {
				t.Errorf("ic.Session().State() mismatch (-want +got):\n%s", diff)
			}

			evs := ic.Session().Events()
			if evs.Len() != 3 {
				t.Fatalf("ic.Session().Events().Len() = %d, want 3 (StreamingFunctionTool chunk must not append user event)", evs.Len())
			}
			ev0 := evs.At(0)
			ev1 := evs.At(1)
			ev2 := evs.At(2)
			if ev0.Content != nil || !cmp.Equal(map[string]any{"k1": "v1"}, ev0.Actions.StateDelta) {
				t.Errorf("ev0 = (Content=%+v, StateDelta=%v), want nil Content and {k1:v1} (temp:tk stripped)", ev0.Content, ev0.Actions.StateDelta)
			}
			if ev1.Content == nil || ev1.Content.Parts[0].Text != "full" || !cmp.Equal(map[string]any{"k2": "v2"}, ev1.Actions.StateDelta) {
				t.Errorf("ev1 = (Content=%+v, StateDelta=%v), want full and {k2:v2}", ev1.Content, ev1.Actions.StateDelta)
			}
			if ev2.Content != nil || !cmp.Equal(map[string]any{"k3": "v3"}, ev2.Actions.StateDelta) {
				t.Errorf("ev2 = (Content=%+v, StateDelta=%v), want nil Content and {k3:v3}", ev2.Content, ev2.Actions.StateDelta)
			}

			wireMu.Lock()
			gotWire := append([]string(nil), wireFrames...)
			wireMu.Unlock()
			if len(gotWire) != 2 {
				t.Fatalf("user wireFrames len = %d (%v), want 2", len(gotWire), gotWire)
			}
			if strings.Contains(gotWire[0], `"turnComplete"`) {
				t.Errorf("gotWire[0] = %s, want turnComplete omitted for partial=true", gotWire[0])
			}
			if !strings.Contains(gotWire[1], `"turnComplete":true`) {
				t.Errorf("gotWire[1] = %s, want turnComplete:true for partial=false", gotWire[1])
			}
		})
	}

	t.Run("custom_non_mutable_session_state_set_and_error_propagation", func(t *testing.T) {
		errBoom := errors.New("custom state storage boom")
		for _, useQueue := range []bool{true, false} {
			subName := "direct_send"
			if useQueue {
				subName = "queue"
			}
			t.Run(subName, func(t *testing.T) {
				var clientContentFrames atomic.Int32
				wsURL, _ := startDirectStateTestWSServer(t, func(conn *websocket.Conn) {
					for {
						_, raw, err := conn.ReadMessage()
						if err != nil {
							return
						}
						if strings.Contains(string(raw), `"clientContent"`) {
							clientContentFrames.Add(1)
						}
					}
				})

				llmAg := newLiveAgent(t, llmagent.Config{
					Name:  "custom_sess_agent",
					Model: newTestGeminiModel(t, "gemini-live-2.5-flash-preview", wsURL, genai.BackendGeminiAPI),
				})

				st := &customNonMutableState{
					values:  make(map[string]any),
					failKey: "bad",
					failErr: errBoom,
				}
				baseCtx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
				defer cancel()

				var q *agent.LiveRequestQueue
				if useQueue {
					q = agent.NewLiveRequestQueue()
					q.Send(agent.LiveRequest{StateDelta: map[string]any{"good": "ok"}})
					q.Send(agent.LiveRequest{
						Content:    genai.NewContentFromText("x", genai.RoleUser),
						StateDelta: map[string]any{"bad": 1},
					})
					baseCtx = agent.WithLiveRequestQueue(baseCtx, q)
				}

				ic := &callerInvocationContext{
					Context: baseCtx,
					sess:    &customNonMutableSession{st: st},
					invID:   "inv-custom-" + subName,
					branch:  "parent.leaf",
					runCfg:  &agent.RunConfig{Live: &agent.LiveRunConfig{}},
					ended:   &atomic.Bool{},
				}

				sess, events, err := agent.RunLive(ic, llmAg)
				if err != nil {
					t.Fatalf("agent.RunLive error = %v", err)
				}
				defer func() { _ = sess.Close() }()

				if !useQueue {
					errCh := make(chan error, 1)
					go func() {
						if err1 := sess.Send(agent.LiveRequest{StateDelta: map[string]any{"good": "ok"}}); err1 != nil {
							errCh <- fmt.Errorf("Send(good) = %v, want nil", err1)
							return
						}
						err2 := sess.Send(agent.LiveRequest{
							Content:    genai.NewContentFromText("x", genai.RoleUser),
							StateDelta: map[string]any{"bad": 1},
						})
						if !errors.Is(err2, errBoom) {
							errCh <- fmt.Errorf("Send(bad) = %v, want wrapping errBoom", err2)
							return
						}
						_ = sess.Close()
						errCh <- nil
					}()
					for _, evErr := range events {
						if evErr != nil && !errors.Is(evErr, io.EOF) {
							t.Fatalf("unexpected stream error on direct Send failure: %v", evErr)
						}
					}
					if checkErr := <-errCh; checkErr != nil {
						t.Fatal(checkErr)
					}
				} else {
					var streamErr error
					for _, evErr := range events {
						if evErr != nil {
							streamErr = evErr
						}
					}
					if !errors.Is(streamErr, errBoom) {
						t.Errorf("queue stream error = %v, want wrapping errBoom", streamErr)
					}
				}

				if got, err := st.Get("good"); err != nil || got != "ok" {
					t.Errorf("st.Get(good) = (%v, %v), want (\"ok\", nil)", got, err)
				}
				if got := clientContentFrames.Load(); got != 0 {
					t.Errorf("clientContentFrames = %d, want 0 (failed State().Set must abort before sending to model)", got)
				}
			})
		}
	})

	for _, useQueue := range []bool{true, false} {
		modeName := "direct_sess_send"
		if useQueue {
			modeName = "with_context_queue"
		}
		t.Run("root_with_sub_agent_records_user_content_"+modeName, func(t *testing.T) {
			wsURL, connClosed := startDirectStateTestWSServer(t, func(conn *websocket.Conn) {
				for {
					if _, _, err := conn.ReadMessage(); err != nil {
						return
					}
				}
			})
			model := newTestGeminiModel(t, "gemini-live-2.5-flash-preview", wsURL, genai.BackendGeminiAPI)
			child := newLiveAgent(t, llmagent.Config{Name: "child_agent", Model: model})
			root := newLiveAgent(t, llmagent.Config{
				Name:      "root_with_child",
				Model:     model,
				SubAgents: []agent.Agent{child},
			})

			baseCtx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()

			reqs := []agent.LiveRequest{
				{
					Content:    genai.NewContentFromText("hello", genai.RoleUser),
					StateDelta: map[string]any{"k": "v"},
				},
				{Close: true},
			}
			if useQueue {
				q := agent.NewLiveRequestQueue()
				for _, req := range reqs {
					q.Send(req)
				}
				baseCtx = agent.WithLiveRequestQueue(baseCtx, q)
			}
			ic := newCallerInvocationContext(t, baseCtx, &agent.RunConfig{Live: &agent.LiveRunConfig{}})

			sess, events, err := agent.RunLive(ic, root)
			if err != nil {
				t.Fatalf("agent.RunLive error = %v", err)
			}
			defer func() { _ = sess.Close() }()
			if !useQueue {
				go func() {
					for _, req := range reqs {
						if sendErr := sess.Send(req); sendErr != nil {
							t.Errorf("sess.Send(%+v) = %v", req, sendErr)
						}
					}
				}()
			}

			for _, evErr := range events {
				if evErr != nil && !errors.Is(evErr, io.EOF) && !strings.Contains(evErr.Error(), "closed") {
					t.Fatalf("stream error = %v", evErr)
				}
			}
			<-connClosed

			evs := ic.Session().Events()
			if evs.Len() != 1 {
				t.Fatalf("ic.Session().Events().Len() = %d, want 1", evs.Len())
			}
			ev := evs.At(0)
			if ev.Author != genai.RoleUser || ev.Content == nil || len(ev.Content.Parts) != 1 || ev.Content.Parts[0].Text != "hello" {
				t.Errorf("event 0 = (Author=%q, Content=%+v), want user content \"hello\"", ev.Author, ev.Content)
			}
			if diff := cmp.Diff(map[string]any{"k": "v"}, ev.Actions.StateDelta); diff != "" {
				t.Errorf("event 0 StateDelta mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
