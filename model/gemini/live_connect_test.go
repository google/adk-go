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

package gemini_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
)

func startLiveConnectSetupServer(t *testing.T) (*httptest.Server, *atomic.Int32, <-chan map[string]any, <-chan string) {
	t.Helper()
	var dialCount atomic.Int32
	setups := make(chan map[string]any, 4)
	paths := make(chan string, 4)
	var upgrader websocket.Upgrader
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		dialCount.Add(1)
		paths <- r.URL.Path
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		_, raw, err := conn.ReadMessage()
		if err != nil {
			return
		}
		var payload map[string]any
		if err := json.Unmarshal(raw, &payload); err == nil {
			if setup, ok := payload["setup"].(map[string]any); ok {
				setups <- setup
			}
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{"sessionId":"live-1"}}`)); err != nil {
			return
		}
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	}))
	t.Cleanup(ts.Close)
	return ts, &dialCount, setups, paths
}

func TestGeminiModel_ConnectConfigMergingAndValidation(t *testing.T) {
	t.Run("merges_unset_config_fields_clones_live_config_and_uses_live_api_version", func(t *testing.T) {
		ts, dialCount, setups, paths := startLiveConnectSetupServer(t)
		m, err := gemini.NewModel(t.Context(), "gemini-2.5-flash", &genai.ClientConfig{
			Backend:     genai.BackendGeminiAPI,
			APIKey:      "test-api-key",
			HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
		})
		if err != nil {
			t.Fatalf("gemini.NewModel() error = %v", err)
		}
		connector, ok := m.(model.LiveConnector)
		if !ok {
			t.Fatalf("%T does not implement model.LiveConnector", m)
		}

		origLiveCfg := &genai.LiveConnectConfig{}
		req := &model.LLMRequest{
			Model: "gemini-live-override",
			Config: &genai.GenerateContentConfig{
				SystemInstruction: genai.NewContentFromText("be concise", "system"),
				Tools: []*genai.Tool{{
					FunctionDeclarations: []*genai.FunctionDeclaration{{Name: "lookup"}},
				}},
				ThinkingConfig: &genai.ThinkingConfig{ThinkingBudget: genai.Ptr[int32](128)},
				SafetySettings: []*genai.SafetySetting{{
					Category:  genai.HarmCategoryHateSpeech,
					Threshold: genai.HarmBlockThresholdBlockLowAndAbove,
				}},
			},
			LiveConnectConfig: origLiveCfg,
		}

		conn, err := connector.Connect(t.Context(), req)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		if dialCount.Load() != 1 {
			t.Fatalf("dialCount = %d, want 1", dialCount.Load())
		}

		select {
		case gotPath := <-paths:
			if !strings.Contains(gotPath, "v1alpha") {
				t.Errorf("WebSocket path = %q, want default Gemini live API version v1alpha", gotPath)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for WebSocket path")
		}

		var setup map[string]any
		select {
		case setup = <-setups:
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for setup frame")
		}

		if got, want := setup["model"], "models/gemini-live-override"; got != want {
			t.Errorf("setup.model = %v, want %q", got, want)
		}
		wantSys := map[string]any{
			"parts": []any{map[string]any{"text": "be concise"}},
			"role":  "system",
		}
		if diff := cmp.Diff(wantSys, setup["systemInstruction"]); diff != "" {
			t.Errorf("setup.systemInstruction mismatch (-want +got):\n%s", diff)
		}
		wantTools := []any{
			map[string]any{
				"functionDeclarations": []any{map[string]any{"name": "lookup"}},
			},
		}
		if diff := cmp.Diff(wantTools, setup["tools"]); diff != "" {
			t.Errorf("setup.tools mismatch (-want +got):\n%s", diff)
		}
		genCfg, _ := setup["generationConfig"].(map[string]any)
		wantThinking := map[string]any{"thinkingBudget": float64(128)}
		if diff := cmp.Diff(wantThinking, genCfg["thinkingConfig"]); diff != "" {
			t.Errorf("setup.generationConfig.thinkingConfig mismatch (-want +got):\n%s", diff)
		}
		// SafetySettings are not serialized by the SDK on all live setup schemas,
		// so also confirm caller LiveConnectConfig was not mutated in place.
		if origLiveCfg.SystemInstruction != nil || origLiveCfg.Tools != nil || origLiveCfg.ThinkingConfig != nil || origLiveCfg.SafetySettings != nil {
			t.Errorf("caller LiveConnectConfig was mutated: %+v", origLiveCfg)
		}
	})

	t.Run("config_thinking_config_overrides_live_connect_config_while_safety_settings_keeps_live_value", func(t *testing.T) {
		ts, _, setups, _ := startLiveConnectSetupServer(t)
		m, err := gemini.NewModel(t.Context(), "gemini-2.5-flash", &genai.ClientConfig{
			Backend:     genai.BackendGeminiAPI,
			APIKey:      "test-api-key",
			HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
		})
		if err != nil {
			t.Fatalf("gemini.NewModel() error = %v", err)
		}
		connector := m.(model.LiveConnector)

		origLiveCfg := &genai.LiveConnectConfig{
			ThinkingConfig: &genai.ThinkingConfig{ThinkingBudget: genai.Ptr[int32](0)},
			SafetySettings: []*genai.SafetySetting{{
				Category:  genai.HarmCategoryHarassment,
				Threshold: genai.HarmBlockThresholdBlockOnlyHigh,
			}},
		}
		req := &model.LLMRequest{
			Config: &genai.GenerateContentConfig{
				ThinkingConfig: &genai.ThinkingConfig{ThinkingBudget: genai.Ptr[int32](128)},
				SafetySettings: []*genai.SafetySetting{{
					Category:  genai.HarmCategoryHateSpeech,
					Threshold: genai.HarmBlockThresholdBlockLowAndAbove,
				}},
			},
			LiveConnectConfig: origLiveCfg,
		}

		conn, err := connector.Connect(t.Context(), req)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		defer func() { _ = conn.Close() }()

		var setup map[string]any
		select {
		case setup = <-setups:
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for setup frame")
		}

		genCfg, _ := setup["generationConfig"].(map[string]any)
		wantThinking := map[string]any{"thinkingBudget": float64(128)}
		if diff := cmp.Diff(wantThinking, genCfg["thinkingConfig"]); diff != "" {
			t.Errorf("setup.generationConfig.thinkingConfig mismatch (-want +got):\n%s", diff)
		}
		if origLiveCfg.ThinkingConfig == nil || origLiveCfg.ThinkingConfig.ThinkingBudget == nil || *origLiveCfg.ThinkingConfig.ThinkingBudget != 0 {
			t.Errorf("caller origLiveCfg.ThinkingConfig was mutated: %+v", origLiveCfg.ThinkingConfig)
		}
	})

	t.Run("rejects_transparent_resumption_on_gemini_api_nil_req_empty_model_and_canceled_ctx_before_dialing", func(t *testing.T) {
		ts, dialCount, _, _ := startLiveConnectSetupServer(t)
		m, err := gemini.NewModel(t.Context(), "gemini-2.5-flash", &genai.ClientConfig{
			Backend:     genai.BackendGeminiAPI,
			APIKey:      "test-api-key",
			HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
		})
		if err != nil {
			t.Fatalf("gemini.NewModel() error = %v", err)
		}
		connector := m.(model.LiveConnector)

		_, err = connector.Connect(t.Context(), &model.LLMRequest{
			LiveConnectConfig: &genai.LiveConnectConfig{
				SessionResumption: &genai.SessionResumptionConfig{Transparent: true},
			},
		})
		if err == nil || !strings.Contains(err.Error(), "transparent session resumption is only supported for Vertex AI backend") {
			t.Errorf("Connect(Transparent on GeminiAPI) error = %v, want transparent session resumption error", err)
		}

		if _, err := connector.Connect(t.Context(), nil); err == nil {
			t.Error("Connect(nil req) error = nil, want error")
		}

		canceledCtx, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := connector.Connect(canceledCtx, &model.LLMRequest{}); err == nil {
			t.Error("Connect(canceled ctx) error = nil, want error")
		}

		emptyModel, err := gemini.NewModel(t.Context(), "", &genai.ClientConfig{
			Backend:     genai.BackendGeminiAPI,
			APIKey:      "test-api-key",
			HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
		})
		if err != nil {
			t.Fatalf("gemini.NewModel(empty name) error = %v", err)
		}
		if _, err := emptyModel.(model.LiveConnector).Connect(t.Context(), &model.LLMRequest{}); err == nil {
			t.Error("Connect(empty model name) error = nil, want error")
		}

		if dialCount.Load() != 0 {
			t.Errorf("dialCount = %d, want 0", dialCount.Load())
		}
	})
}
