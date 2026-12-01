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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/version"
)

func TestGeminiSTT_ConfigValidationDefaultsAndCloning(t *testing.T) {
	t.Run("defaults", func(t *testing.T) {
		stt, err := NewGeminiSTT(GeminiSTTConfig{})
		if err != nil {
			t.Fatalf("NewGeminiSTT(default) failed: %v", err)
		}
		if stt.modelName != "gemini-3.5-transcribe-live" {
			t.Errorf("modelName = %q, want %q", stt.modelName, "gemini-3.5-transcribe-live")
		}
		if stt.maxReplayMs != 10_000 {
			t.Errorf("maxReplayMs = %d, want 10000", stt.maxReplayMs)
		}
		if stt.clientVAD {
			t.Errorf("clientVAD = true, want false")
		}
		if stt.silenceDurationMs != 500 {
			t.Errorf("silenceDurationMs = %d, want 500", stt.silenceDurationMs)
		}
		if !slices.Equal(stt.liveConfig.ResponseModalities, []genai.Modality{genai.ModalityText}) {
			t.Errorf("ResponseModalities = %v, want [TEXT]", stt.liveConfig.ResponseModalities)
		}
		vad := stt.liveConfig.RealtimeInputConfig.AutomaticActivityDetection
		if vad == nil || vad.SilenceDurationMs == nil || *vad.SilenceDurationMs != 500 {
			t.Fatalf("AutomaticActivityDetection.SilenceDurationMs = %v, want 500", vad)
		}
		if stt.liveConfig.InputAudioTranscription == nil {
			t.Fatalf("InputAudioTranscription = nil, want non-nil")
		}
	})

	t.Run("zero max replay allowed", func(t *testing.T) {
		zero := 0
		stt, err := NewGeminiSTT(GeminiSTTConfig{MaxReplayMs: &zero})
		if err != nil {
			t.Fatalf("NewGeminiSTT(MaxReplayMs=0) failed: %v", err)
		}
		if stt.maxReplayMs != 0 {
			t.Errorf("maxReplayMs = %d, want 0", stt.maxReplayMs)
		}
	})

	t.Run("negative max replay rejected", func(t *testing.T) {
		neg := -1
		_, err := NewGeminiSTT(GeminiSTTConfig{MaxReplayMs: &neg})
		if !errors.Is(err, ErrInvalidConfig) {
			t.Fatalf("err = %v, want wrapping ErrInvalidConfig", err)
		}
	})

	t.Run("client and client config mutually exclusive", func(t *testing.T) {
		c, err := genai.NewClient(context.Background(), &genai.ClientConfig{
			APIKey:  "test-key",
			Backend: genai.BackendGeminiAPI,
		})
		if err != nil {
			t.Fatalf("genai.NewClient failed: %v", err)
		}
		_, err = NewGeminiSTT(GeminiSTTConfig{
			Client:       c,
			ClientConfig: &genai.ClientConfig{APIKey: "other"},
		})
		if !errors.Is(err, ErrInvalidConfig) {
			t.Fatalf("err = %v, want wrapping ErrInvalidConfig", err)
		}
	})

	t.Run("client VAD does not inject SilenceDurationMs", func(t *testing.T) {
		stt, err := NewGeminiSTT(GeminiSTTConfig{
			ActivityDetection: &genai.AutomaticActivityDetection{Disabled: true},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT(client VAD) failed: %v", err)
		}
		if !stt.clientVAD {
			t.Errorf("clientVAD = false, want true")
		}
		vad := stt.liveConfig.RealtimeInputConfig.AutomaticActivityDetection
		if vad.SilenceDurationMs != nil {
			t.Errorf("SilenceDurationMs = %d, want nil when Disabled=true", *vad.SilenceDurationMs)
		}
	})

	t.Run("zero value and nil return ErrInvalidConfig", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			stt  *GeminiSTT
		}{
			{name: "nil", stt: nil},
			{name: "zero", stt: &GeminiSTT{}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var gotErr error
				for _, err := range tc.stt.Transcribe(context.Background(), slices.Values([]*genai.Blob{})) {
					gotErr = err
				}
				if !errors.Is(gotErr, ErrInvalidConfig) {
					t.Fatalf("err = %v, want wrapping ErrInvalidConfig", gotErr)
				}
			})
		}
	})

	t.Run("defensive cloning prevents caller mutation", func(t *testing.T) {
		langs := []string{"en-US"}
		vocab := []string{"ADK"}
		silence := int32(750)
		prefix := int32(120)
		headers := http.Header{"X-Test": []string{"v1"}}
		cfg := GeminiSTTConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "k1",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{Headers: headers},
			},
			AudioTranscriptionConfig: &genai.AudioTranscriptionConfig{
				LanguageCodes:    langs,
				CustomVocabulary: vocab,
			},
			ActivityDetection: &genai.AutomaticActivityDetection{
				SilenceDurationMs: &silence,
				PrefixPaddingMs:   &prefix,
			},
		}
		stt, err := NewGeminiSTT(cfg)
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		langs[0] = "fr-FR"
		vocab[0] = "MUTATED"
		silence = 9999
		prefix = 8888
		headers.Set("X-Test", "v2")
		cfg.ClientConfig.APIKey = "mutated"

		if got := stt.liveConfig.InputAudioTranscription.LanguageCodes; !slices.Equal(got, []string{"en-US"}) {
			t.Errorf("LanguageCodes = %v, want [en-US]", got)
		}
		if got := stt.liveConfig.InputAudioTranscription.CustomVocabulary; !slices.Equal(got, []string{"ADK"}) {
			t.Errorf("CustomVocabulary = %v, want [ADK]", got)
		}
		vad := stt.liveConfig.RealtimeInputConfig.AutomaticActivityDetection
		if *vad.SilenceDurationMs != 750 || *vad.PrefixPaddingMs != 120 {
			t.Errorf("VAD mutated: silence=%d prefix=%d, want 750/120", *vad.SilenceDurationMs, *vad.PrefixPaddingMs)
		}
		if stt.client.cfg.APIKey != "k1" || stt.client.cfg.HTTPOptions.Headers.Get("X-Test") != "v1" {
			t.Errorf("ClientConfig mutated: key=%q header=%q", stt.client.cfg.APIKey, stt.client.cfg.HTTPOptions.Headers.Get("X-Test"))
		}
	})

	t.Run("projects model infers VertexAI backend on lazy client", func(t *testing.T) {
		stt, err := NewGeminiSTT(GeminiSTTConfig{
			Model: "projects/my-proj/locations/us/publishers/google/models/gemini-3.5-transcribe-live",
			ClientConfig: &genai.ClientConfig{
				APIKey: "express-key",
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		client, err := stt.client.get(context.Background())
		if err != nil {
			t.Fatalf("client.get failed: %v", err)
		}
		if got := client.ClientConfig().Backend; got != genai.BackendVertexAI {
			t.Errorf("Backend = %v, want BackendVertexAI", got)
		}
	})
}

func TestGeminiSTT_LiveDialerHandshakeStatusAndVertexWire(t *testing.T) {
	t.Run("403 handshake refusal is non-transient and not retried", func(t *testing.T) {
		var attempts atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			attempts.Add(1)
			w.WriteHeader(http.StatusForbidden)
		}))
		defer srv.Close()

		wsBase := "ws" + strings.TrimPrefix(srv.URL, "http") + "/"
		stt, err := NewGeminiSTT(GeminiSTTConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:  "test-key",
				Backend: genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{
					BaseURL:    wsBase,
					APIVersion: "v1beta",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}

		audio := slices.Values([]*genai.Blob{{Data: []byte("abcd"), MIMEType: "audio/pcm;rate=16000"}})
		var gotErr error
		for _, err := range stt.Transcribe(context.Background(), audio) {
			if err != nil {
				gotErr = err
			}
		}
		if gotErr == nil {
			t.Fatal("expected error on 403 handshake, got nil")
		}
		var hsErr *liveHandshakeError
		if !errors.As(gotErr, &hsErr) || hsErr.statusCode != http.StatusForbidden {
			t.Fatalf("err = %v, want *liveHandshakeError with status 403", gotErr)
		}
		if attempts.Load() != 1 {
			t.Fatalf("attempts = %d, want 1", attempts.Load())
		}
	})

	t.Run("503 handshake refusal is retried and carries tracking headers", func(t *testing.T) {
		upgrader := websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
		var attempts atomic.Int32
		var gotUA, gotXGoog atomic.Value

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := attempts.Add(1)
			if n == 1 {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			gotUA.Store(r.Header.Get("User-Agent"))
			gotXGoog.Store(r.Header.Get("X-Goog-Api-Client"))
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`))
			for {
				_, raw, err := conn.ReadMessage()
				if err != nil {
					return
				}
				var msg map[string]any
				_ = json.Unmarshal(raw, &msg)
				ri, _ := msg["realtimeInput"].(map[string]any)
				if ri["audioStreamEnd"] == true {
					_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"serverContent":{"inputTranscription":{"text":"Hi."}}}`))
				}
			}
		}))
		defer srv.Close()

		wsBase := "ws" + strings.TrimPrefix(srv.URL, "http") + "/"
		stt, err := NewGeminiSTT(GeminiSTTConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:  "test-key",
				Backend: genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{
					BaseURL:    wsBase,
					APIVersion: "v1beta",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.flushQuiet = 20 * time.Millisecond

		audio := slices.Values([]*genai.Blob{{Data: []byte("abcd"), MIMEType: "audio/pcm;rate=16000"}})
		var events []IngressEvent
		for ev, err := range stt.Transcribe(context.Background(), audio) {
			if err != nil {
				t.Fatalf("Transcribe failed: %v", err)
			}
			events = append(events, ev)
		}
		if attempts.Load() != 2 {
			t.Fatalf("attempts = %d, want 2", attempts.Load())
		}
		if !slices.Equal(events, []IngressEvent{UserTurnFinished{Text: "Hi."}}) {
			t.Fatalf("events = %#v, want [UserTurnFinished{Text: \"Hi.\"}]", events)
		}
		wantTrack := version.TrackingHeader(nil)
		if ua, _ := gotUA.Load().(string); !strings.Contains(ua, wantTrack) {
			t.Errorf("User-Agent = %q, want containing %q", ua, wantTrack)
		}
		if xgoog, _ := gotXGoog.Load().(string); !strings.Contains(xgoog, wantTrack) {
			t.Errorf("X-Goog-Api-Client = %q, want containing %q", xgoog, wantTrack)
		}
	})

	t.Run("canceled context during slow handshake unblocks promptly", func(t *testing.T) {
		release := make(chan struct{})
		defer close(release)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-release:
			case <-r.Context().Done():
			}
		}))
		defer srv.Close()

		wsBase := "ws" + strings.TrimPrefix(srv.URL, "http") + "/"
		client, err := genai.NewClient(context.Background(), &genai.ClientConfig{
			APIKey:  "test-key",
			Backend: genai.BackendGeminiAPI,
			HTTPOptions: genai.HTTPOptions{
				BaseURL:    wsBase,
				APIVersion: "v1beta",
			},
		})
		if err != nil {
			t.Fatalf("genai.NewClient failed: %v", err)
		}

		ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
		defer cancel()
		start := time.Now()
		_, err = dialLiveTranscriptionSession(ctx, client, defaultSTTModel, nil)
		elapsed := time.Since(start)
		if !errors.Is(err, context.DeadlineExceeded) && !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context cancellation/deadline", err)
		}
		if elapsed > 500*time.Millisecond {
			t.Fatalf("dial took %v, expected prompt cancellation", elapsed)
		}
	})

	t.Run("Vertex AI setup model formatting and voiceActivity.type decoding", func(t *testing.T) {
		upgrader := websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
		var gotSetupModel atomic.Value
		var gotAPIKey atomic.Value

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAPIKey.Store(r.Header.Get("x-goog-api-key"))
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			_, setupBytes, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var setupEnv struct {
				Setup struct {
					Model string `json:"model"`
				} `json:"setup"`
			}
			_ = json.Unmarshal(setupBytes, &setupEnv)
			gotSetupModel.Store(setupEnv.Setup.Model)
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`))
			audioCount := 0
			for {
				_, raw, err := conn.ReadMessage()
				if err != nil {
					return
				}
				var msg map[string]any
				_ = json.Unmarshal(raw, &msg)
				ri, _ := msg["realtimeInput"].(map[string]any)
				if ri["audio"] != nil && ri["audioStreamEnd"] == nil {
					audioCount++
					if audioCount == 1 {
						_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"voiceActivity":{"type":"ACTIVITY_START"}}`))
					}
				}
				if ri["audioStreamEnd"] == true {
					_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"serverContent":{"inputTranscription":{"text":"Vertex ok."}}}`))
				}
			}
		}))
		defer srv.Close()

		wsBase := "ws" + strings.TrimPrefix(srv.URL, "http") + "/"
		stt, err := NewGeminiSTT(GeminiSTTConfig{
			ClientConfig: &genai.ClientConfig{
				Backend:  genai.BackendVertexAI,
				Project:  "p",
				Location: "us",
				APIKey:   "vertex-express-key",
				HTTPOptions: genai.HTTPOptions{
					BaseURL:    wsBase,
					APIVersion: "v1beta1",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.flushQuiet = 20 * time.Millisecond

		audio := slices.Values([]*genai.Blob{{Data: []byte("abcd"), MIMEType: "audio/pcm;rate=16000"}})
		var events []IngressEvent
		for ev, err := range stt.Transcribe(context.Background(), audio) {
			if err != nil {
				t.Fatalf("Transcribe failed: %v", err)
			}
			events = append(events, ev)
		}
		wantModel := "projects/p/locations/us/publishers/google/models/gemini-3.5-transcribe-live"
		if got, _ := gotSetupModel.Load().(string); got != wantModel {
			t.Errorf("setup.model = %q, want %q", got, wantModel)
		}
		if len(events) < 2 || events[0] != (UserSpeechStarted{}) || events[1] != (UserTurnFinished{Text: "Vertex ok."}) {
			t.Fatalf("events = %#v, want [UserSpeechStarted{}, UserTurnFinished{Text: \"Vertex ok.\"}]", events)
		}
	})

	t.Run("1008 close frame is not retried and surfaces genai.APIError without websocket.CloseError", func(t *testing.T) {
		upgrader := websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
		var attempts atomic.Int32

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			attempts.Add(1)
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`))
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			_ = conn.WriteMessage(
				websocket.CloseMessage,
				websocket.FormatCloseMessage(websocket.ClosePolicyViolation, "policy violation"),
			)
		}))
		defer srv.Close()

		wsBase := "ws" + strings.TrimPrefix(srv.URL, "http") + "/"
		stt, err := NewGeminiSTT(GeminiSTTConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:  "test-key",
				Backend: genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{
					BaseURL:    wsBase,
					APIVersion: "v1beta",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}

		audio := slices.Values([]*genai.Blob{{Data: []byte("abcd"), MIMEType: "audio/pcm;rate=16000"}})
		var gotErr error
		for _, err := range stt.Transcribe(context.Background(), audio) {
			if err != nil {
				gotErr = err
			}
		}
		if gotErr == nil {
			t.Fatal("expected error on 1008 close frame, got nil")
		}
		if attempts.Load() != 1 {
			t.Fatalf("attempts = %d, want 1", attempts.Load())
		}
		if closeErr, ok := errors.AsType[*websocket.CloseError](gotErr); ok {
			t.Fatalf("errors.AsType[*websocket.CloseError](err) = true (%v), want false", closeErr)
		}
		if apiErr, ok := errors.AsType[genai.APIError](gotErr); !ok || apiErr.Code != websocket.ClosePolicyViolation || apiErr.Message != "policy violation" {
			t.Fatalf("err = %v, want genai.APIError{Code: 1008, Message: \"policy violation\"}", gotErr)
		}
	})

	t.Run("repeated 1011 close frames retry until limit and surface genai.APIError without websocket.CloseError", func(t *testing.T) {
		upgrader := websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
		var attempts atomic.Int32

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			attempts.Add(1)
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`))
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			_ = conn.WriteMessage(
				websocket.CloseMessage,
				websocket.FormatCloseMessage(websocket.CloseInternalServerErr, "internal error"),
			)
		}))
		defer srv.Close()

		wsBase := "ws" + strings.TrimPrefix(srv.URL, "http") + "/"
		stt, err := NewGeminiSTT(GeminiSTTConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:  "test-key",
				Backend: genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{
					BaseURL:    wsBase,
					APIVersion: "v1beta",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}

		audio := slices.Values([]*genai.Blob{{Data: []byte("abcd"), MIMEType: "audio/pcm;rate=16000"}})
		var gotErr error
		for _, err := range stt.Transcribe(context.Background(), audio) {
			if err != nil {
				gotErr = err
			}
		}
		if gotErr == nil {
			t.Fatal("expected error after repeated 1011 close frames, got nil")
		}
		if attempts.Load() != 3 {
			t.Fatalf("attempts = %d, want 3", attempts.Load())
		}
		if closeErr, ok := errors.AsType[*websocket.CloseError](gotErr); ok {
			t.Fatalf("errors.AsType[*websocket.CloseError](err) = true (%v), want false", closeErr)
		}
		if apiErr, ok := errors.AsType[genai.APIError](gotErr); !ok || apiErr.Code != websocket.CloseInternalServerErr || apiErr.Message != "internal error" {
			t.Fatalf("err = %v, want genai.APIError{Code: 1011, Message: \"internal error\"}", gotErr)
		}
	})

	t.Run("Vertex Express sends x-goog-api-key and proxy model formatting", func(t *testing.T) {
		reqURL, headers, err := buildLiveWSRequest(context.Background(), genai.ClientConfig{
			Backend: genai.BackendVertexAI,
			APIKey:  "express-key",
			HTTPOptions: genai.HTTPOptions{
				BaseURL:    "ws://127.0.0.1:9999/custom",
				APIVersion: "v1beta1",
			},
		})
		if err != nil {
			t.Fatalf("buildLiveWSRequest failed: %v", err)
		}
		if reqURL != "ws://127.0.0.1:9999/custom" {
			t.Errorf("wsURL = %q, want ws://127.0.0.1:9999/custom", reqURL)
		}
		if headers.Get("x-goog-api-key") != "express-key" {
			t.Errorf("x-goog-api-key = %q, want express-key", headers.Get("x-goog-api-key"))
		}
		if !strings.Contains(headers.Get("User-Agent"), version.TrackingHeader(nil)) {
			t.Errorf("User-Agent = %q, missing tracking header", headers.Get("User-Agent"))
		}
	})

	t.Run("formatLiveModelFullName normalization table", func(t *testing.T) {
		tests := []struct {
			name  string
			cc    genai.ClientConfig
			model string
			want  string
		}{
			{
				name:  "gemini bare",
				cc:    genai.ClientConfig{Backend: genai.BackendGeminiAPI},
				model: "gemini-3.5-transcribe-live",
				want:  "models/gemini-3.5-transcribe-live",
			},
			{
				name:  "gemini already models prefixed",
				cc:    genai.ClientConfig{Backend: genai.BackendGeminiAPI},
				model: "models/gemini-3.5-transcribe-live",
				want:  "models/gemini-3.5-transcribe-live",
			},
			{
				name:  "gemini tunedModels",
				cc:    genai.ClientConfig{Backend: genai.BackendGeminiAPI},
				model: "tunedModels/custom",
				want:  "tunedModels/custom",
			},
			{
				name:  "vertex bare with project and location",
				cc:    genai.ClientConfig{Backend: genai.BackendVertexAI, Project: "p", Location: "us"},
				model: "gemini-3.5-transcribe-live",
				want:  "projects/p/locations/us/publishers/google/models/gemini-3.5-transcribe-live",
			},
			{
				name:  "vertex models prefix with project and location",
				cc:    genai.ClientConfig{Backend: genai.BackendVertexAI, Project: "p", Location: "us"},
				model: "models/gemini-3.5-transcribe-live",
				want:  "projects/p/locations/us/publishers/google/models/gemini-3.5-transcribe-live",
			},
			{
				name:  "vertex publishers prefix with project and location",
				cc:    genai.ClientConfig{Backend: genai.BackendVertexAI, Project: "p", Location: "us"},
				model: "publishers/google/models/gemini-3.5-transcribe-live",
				want:  "projects/p/locations/us/publishers/google/models/gemini-3.5-transcribe-live",
			},
			{
				name:  "vertex full projects path unchanged",
				cc:    genai.ClientConfig{Backend: genai.BackendVertexAI, Project: "p", Location: "us"},
				model: "projects/other/locations/eu/publishers/google/models/m",
				want:  "projects/other/locations/eu/publishers/google/models/m",
			},
			{
				name:  "vertex bare without project or location",
				cc:    genai.ClientConfig{Backend: genai.BackendVertexAI},
				model: "gemini-3.5-transcribe-live",
				want:  "publishers/google/models/gemini-3.5-transcribe-live",
			},
			{
				name:  "vertex partner publisher without project or location",
				cc:    genai.ClientConfig{Backend: genai.BackendVertexAI},
				model: "acme/my-model",
				want:  "publishers/acme/models/my-model",
			},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				got, err := formatLiveModelFullName(tc.cc, tc.model)
				if err != nil {
					t.Fatalf("formatLiveModelFullName(%q) failed: %v", tc.model, err)
				}
				if got != tc.want {
					t.Errorf("got %q, want %q", got, tc.want)
				}
			})
		}
	})
}

type fakeSTTSession struct {
	mu      sync.Mutex
	sent    []genai.LiveRealtimeInput
	recvCh  chan fakeSTTRecv
	closed  bool
	closeCh chan struct{}
	onSend  func(input genai.LiveRealtimeInput, sess *fakeSTTSession) error
}

type fakeSTTRecv struct {
	msg *genai.LiveServerMessage
	err error
}

func newFakeSTTSession(onSend func(input genai.LiveRealtimeInput, sess *fakeSTTSession) error) *fakeSTTSession {
	return &fakeSTTSession{
		recvCh:  make(chan fakeSTTRecv, 64),
		closeCh: make(chan struct{}),
		onSend:  onSend,
	}
}

func (f *fakeSTTSession) pushMsg(msg *genai.LiveServerMessage) {
	f.recvCh <- fakeSTTRecv{msg: msg}
}

func (f *fakeSTTSession) pushErr(err error) {
	f.recvCh <- fakeSTTRecv{err: err}
}

func (f *fakeSTTSession) SendRealtimeInput(input genai.LiveRealtimeInput) error {
	f.mu.Lock()
	f.sent = append(f.sent, input)
	f.mu.Unlock()
	if f.onSend != nil {
		return f.onSend(input, f)
	}
	return nil
}

func (f *fakeSTTSession) Receive() (*genai.LiveServerMessage, error) {
	select {
	case item := <-f.recvCh:
		return item.msg, item.err
	case <-f.closeCh:
		return nil, net.ErrClosed
	}
}

func (f *fakeSTTSession) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.closed {
		f.closed = true
		close(f.closeCh)
	}
	return nil
}

func (f *fakeSTTSession) sentSnapshot() []genai.LiveRealtimeInput {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.sent)
}

func newDummyGenAIClient(t *testing.T) *genai.Client {
	t.Helper()
	c, err := genai.NewClient(context.Background(), &genai.ClientConfig{
		APIKey:  "dummy-key",
		Backend: genai.BackendGeminiAPI,
	})
	if err != nil {
		t.Fatalf("genai.NewClient failed: %v", err)
	}
	return c
}

func TestGeminiSTT_StreamingTranslationFlushAndClientVAD(t *testing.T) {
	t.Run("empty blobs skipped, partials deduplicated, final trimmed, silence bytes exact", func(t *testing.T) {
		for _, tc := range []struct {
			name            string
			mimeType        string
			wantSilenceSize int
		}{
			{name: "16kHz default", mimeType: "audio/pcm;rate=16000", wantSilenceSize: 22400},
			{name: "24kHz", mimeType: "audio/pcm;rate=24000", wantSilenceSize: 33600},
			{name: "no rate parameter", mimeType: "audio/pcm", wantSilenceSize: 22400},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var sess *fakeSTTSession
				audioCount := 0
				sess = newFakeSTTSession(func(input genai.LiveRealtimeInput, s *fakeSTTSession) error {
					if input.Audio != nil && !input.AudioStreamEnd {
						audioCount++
						switch audioCount {
						case 1:
							s.pushMsg(&genai.LiveServerMessage{
								ServerContent: &genai.LiveServerContent{
									InterimInputTranscription: &genai.Transcription{Text: "  what is  "},
								},
							})
							s.pushMsg(&genai.LiveServerMessage{
								ServerContent: &genai.LiveServerContent{
									InterimInputTranscription: &genai.Transcription{Text: "what is"},
								},
							})
						case 2:
							s.pushMsg(&genai.LiveServerMessage{
								ServerContent: &genai.LiveServerContent{
									InterimInputTranscription: &genai.Transcription{Text: "what is the weather"},
								},
							})
						}
					}
					if input.AudioStreamEnd {
						s.pushMsg(&genai.LiveServerMessage{
							ServerContent: &genai.LiveServerContent{
								InputTranscription: &genai.Transcription{Text: " What is the weather? "},
								GenerationComplete: true,
							},
						})
					}
					return nil
				})

				stt, err := NewGeminiSTT(GeminiSTTConfig{Client: newDummyGenAIClient(t)})
				if err != nil {
					t.Fatalf("NewGeminiSTT failed: %v", err)
				}
				stt.flushQuiet = 20 * time.Millisecond
				stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
					return sess, nil
				}

				blobs := []*genai.Blob{
					nil,
					{Data: nil, MIMEType: tc.mimeType},
					{Data: []byte{}, MIMEType: tc.mimeType},
					{Data: []byte("f1"), MIMEType: tc.mimeType},
					{Data: []byte("f2"), MIMEType: tc.mimeType},
				}
				var events []IngressEvent
				for ev, err := range stt.Transcribe(context.Background(), slices.Values(blobs)) {
					if err != nil {
						t.Fatalf("Transcribe failed: %v", err)
					}
					events = append(events, ev)
				}

				wantEvents := []IngressEvent{
					UserSpeechStarted{},
					PartialTranscript{Text: "what is"},
					PartialTranscript{Text: "what is the weather"},
					UserTurnFinished{Text: "What is the weather?"},
				}
				if !slices.Equal(events, wantEvents) {
					t.Fatalf("events = %#v, want %#v", events, wantEvents)
				}

				sent := sess.sentSnapshot()
				if len(sent) != 4 {
					t.Fatalf("sent count = %d, want 4 (f1, f2, audioStreamEnd, silence)", len(sent))
				}
				if !bytes.Equal(sent[0].Audio.Data, []byte("f1")) || !bytes.Equal(sent[1].Audio.Data, []byte("f2")) {
					t.Errorf("audio frames out of order: %q, %q", sent[0].Audio.Data, sent[1].Audio.Data)
				}
				if !sent[2].AudioStreamEnd {
					t.Errorf("sent[2].AudioStreamEnd = false, want true")
				}
				if sent[3].Audio == nil || len(sent[3].Audio.Data) != tc.wantSilenceSize {
					t.Fatalf("trailing silence size = %d, want %d", len(sent[3].Audio.Data), tc.wantSilenceSize)
				}
			})
		}
	})

	t.Run("server VAD flush timeout logs warning and returns cleanly", func(t *testing.T) {
		var logBuf bytes.Buffer
		sess := newFakeSTTSession(func(input genai.LiveRealtimeInput, s *fakeSTTSession) error {
			if input.Audio != nil && bytes.Equal(input.Audio.Data, []byte("f1")) {
				s.pushMsg(&genai.LiveServerMessage{
					VoiceActivity: &genai.VoiceActivity{VoiceActivityType: genai.VoiceActivityTypeActivityStart},
				})
			}
			return nil
		})

		stt, err := NewGeminiSTT(GeminiSTTConfig{Client: newDummyGenAIClient(t)})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.logger = slog.New(slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelDebug}))
		stt.flushTimeout = 60 * time.Millisecond
		stt.flushQuiet = 15 * time.Millisecond
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			return sess, nil
		}

		var events []IngressEvent
		for ev, err := range stt.Transcribe(context.Background(), slices.Values([]*genai.Blob{{Data: []byte("f1")}})) {
			if err != nil {
				t.Fatalf("Transcribe returned unexpected error on flush timeout: %v", err)
			}
			events = append(events, ev)
		}
		if !slices.Equal(events, []IngressEvent{UserSpeechStarted{}}) {
			t.Errorf("events = %#v, want [UserSpeechStarted{}]", events)
		}
		if !strings.Contains(logBuf.String(), "level=WARN") {
			t.Errorf("expected WARN log on flush timeout, got %q", logBuf.String())
		}
	})

	t.Run("client VAD brackets segment and reconnects immediately on mid-flush drop", func(t *testing.T) {
		var sessCount atomic.Int32
		var sessions []*fakeSTTSession
		var sessMu sync.Mutex

		stt, err := NewGeminiSTT(GeminiSTTConfig{
			Client:            newDummyGenAIClient(t),
			ActivityDetection: &genai.AutomaticActivityDetection{Disabled: true},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.flushTimeout = 2 * time.Second
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			idx := sessCount.Add(1)
			s := newFakeSTTSession(func(input genai.LiveRealtimeInput, cur *fakeSTTSession) error {
				if input.ActivityEnd != nil {
					if idx == 1 {
						cur.pushErr(&websocket.CloseError{Code: 1006, Text: "dropped"})
					} else {
						cur.pushMsg(&genai.LiveServerMessage{
							ServerContent: &genai.LiveServerContent{
								InputTranscription: &genai.Transcription{Text: "Client VAD ok."},
							},
						})
						cur.pushMsg(&genai.LiveServerMessage{
							VoiceActivity: &genai.VoiceActivity{VoiceActivityType: genai.VoiceActivityTypeActivityEnd},
						})
					}
				}
				return nil
			})
			sessMu.Lock()
			sessions = append(sessions, s)
			sessMu.Unlock()
			return s, nil
		}

		start := time.Now()
		var events []IngressEvent
		for ev, err := range stt.Transcribe(context.Background(), slices.Values([]*genai.Blob{{Data: []byte("f1"), MIMEType: "audio/pcm;rate=16000"}})) {
			if err != nil {
				t.Fatalf("Transcribe failed: %v", err)
			}
			events = append(events, ev)
		}
		if time.Since(start) > time.Second {
			t.Fatalf("client VAD drop waited for flush timeout instead of reconnecting immediately")
		}
		if sessCount.Load() != 2 {
			t.Fatalf("session count = %d, want 2", sessCount.Load())
		}
		if !slices.Equal(events, []IngressEvent{UserTurnFinished{Text: "Client VAD ok."}}) {
			t.Fatalf("events = %#v, want [UserTurnFinished{Text: \"Client VAD ok.\"}]", events)
		}
		// Session 2 must send ActivityStart before replayed f1, then ActivityEnd, never AudioStreamEnd.
		sent2 := sessions[1].sentSnapshot()
		if len(sent2) != 3 {
			t.Fatalf("session 2 sent len = %d, want 3", len(sent2))
		}
		if sent2[0].ActivityStart == nil {
			t.Errorf("session 2 sent[0] did not start with ActivityStart")
		}
		if sent2[1].Audio == nil || !bytes.Equal(sent2[1].Audio.Data, []byte("f1")) {
			t.Errorf("session 2 sent[1] = %+v, want replayed f1", sent2[1])
		}
		if sent2[2].ActivityEnd == nil {
			t.Errorf("session 2 sent[2] did not end with ActivityEnd")
		}
		for i, inp := range sent2 {
			if inp.AudioStreamEnd {
				t.Errorf("session 2 sent[%d] unexpectedly set AudioStreamEnd under client VAD", i)
			}
		}
	})

	t.Run("client VAD flush timeout logs warning and returns cleanly", func(t *testing.T) {
		var logBuf bytes.Buffer
		sess := newFakeSTTSession(nil)
		stt, err := NewGeminiSTT(GeminiSTTConfig{
			Client:            newDummyGenAIClient(t),
			ActivityDetection: &genai.AutomaticActivityDetection{Disabled: true},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.logger = slog.New(slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelDebug}))
		stt.flushTimeout = 50 * time.Millisecond
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			return sess, nil
		}

		for _, err := range stt.Transcribe(context.Background(), slices.Values([]*genai.Blob{{Data: []byte("f1")}})) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		}
		if !strings.Contains(logBuf.String(), "level=WARN") {
			t.Errorf("expected WARN log on client VAD timeout, got %q", logBuf.String())
		}
	})
}

func TestGeminiSTT_RotationGoAwayReconnectsAndReplayWindow(t *testing.T) {
	t.Run("GoAway mid-utterance replays unfinalized frames and suppresses duplicate speech start", func(t *testing.T) {
		var sessCount atomic.Int32
		var sessions []*fakeSTTSession
		var mu sync.Mutex
		goAwayDelivered := make(chan struct{})

		stt, err := NewGeminiSTT(GeminiSTTConfig{Client: newDummyGenAIClient(t)})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.flushQuiet = 20 * time.Millisecond
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			idx := sessCount.Add(1)
			s := newFakeSTTSession(func(input genai.LiveRealtimeInput, cur *fakeSTTSession) error {
				if idx == 1 && input.Audio != nil && bytes.Equal(input.Audio.Data, []byte("f1")) {
					cur.pushMsg(&genai.LiveServerMessage{
						VoiceActivity: &genai.VoiceActivity{VoiceActivityType: genai.VoiceActivityTypeActivityStart},
						GoAway:        &genai.LiveServerGoAway{},
					})
					close(goAwayDelivered)
				}
				if idx == 2 && input.Audio != nil && bytes.Equal(input.Audio.Data, []byte("f1")) {
					// Duplicate speech start on replacement session must be suppressed.
					cur.pushMsg(&genai.LiveServerMessage{
						VoiceActivity: &genai.VoiceActivity{VoiceActivityType: genai.VoiceActivityTypeActivityStart},
					})
				}
				if idx == 2 && input.AudioStreamEnd {
					cur.pushMsg(&genai.LiveServerMessage{
						ServerContent: &genai.LiveServerContent{
							InputTranscription: &genai.Transcription{Text: "Done."},
						},
					})
				}
				return nil
			})
			mu.Lock()
			sessions = append(sessions, s)
			mu.Unlock()
			return s, nil
		}

		audio := func(yield func(*genai.Blob) bool) {
			if !yield(&genai.Blob{Data: []byte("f1"), MIMEType: "audio/pcm;rate=16000"}) {
				return
			}
			<-goAwayDelivered
			// Allow recvLoop to process GoAway before sending f2 so session 1 rotates on f2.
			time.Sleep(15 * time.Millisecond)
			if !yield(&genai.Blob{Data: []byte("f2"), MIMEType: "audio/pcm;rate=16000"}) {
				return
			}
			yield(&genai.Blob{Data: []byte("f3"), MIMEType: "audio/pcm;rate=16000"})
		}

		var events []IngressEvent
		for ev, err := range stt.Transcribe(context.Background(), audio) {
			if err != nil {
				t.Fatalf("Transcribe failed: %v", err)
			}
			events = append(events, ev)
		}
		if sessCount.Load() != 2 {
			t.Fatalf("sessions = %d, want 2", sessCount.Load())
		}
		speechStarts := 0
		for _, ev := range events {
			if _, ok := ev.(UserSpeechStarted); ok {
				speechStarts++
			}
		}
		if speechStarts != 1 {
			t.Fatalf("UserSpeechStarted count = %d, want 1 (events=%#v)", speechStarts, events)
		}
		// Session 2 must receive replayed f1, f2, then live f3.
		sent2 := sessions[1].sentSnapshot()
		var frames []string
		for _, inp := range sent2 {
			if inp.Audio != nil && !inp.AudioStreamEnd && len(inp.Audio.Data) == 2 {
				frames = append(frames, string(inp.Audio.Data))
			}
		}
		if !slices.Equal(frames, []string{"f1", "f2", "f3"}) {
			t.Fatalf("session 2 frames = %v, want [f1 f2 f3]", frames)
		}
	})

	t.Run("age rotation rotates only when idle under server VAD", func(t *testing.T) {
		var clockMu sync.Mutex
		now := time.Unix(1000, 0)
		getNow := func() time.Time {
			clockMu.Lock()
			defer clockMu.Unlock()
			return now
		}
		advance := func(d time.Duration) {
			clockMu.Lock()
			now = now.Add(d)
			clockMu.Unlock()
		}

		var sessCount atomic.Int32
		stt, err := NewGeminiSTT(GeminiSTTConfig{Client: newDummyGenAIClient(t)})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.now = getNow
		stt.sessionRotation = 10 * time.Second
		stt.flushQuiet = 20 * time.Millisecond
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			sessCount.Add(1)
			return newFakeSTTSession(func(input genai.LiveRealtimeInput, s *fakeSTTSession) error {
				if input.Audio != nil && bytes.Equal(input.Audio.Data, []byte("speak")) {
					s.pushMsg(&genai.LiveServerMessage{
						VoiceActivity: &genai.VoiceActivity{VoiceActivityType: genai.VoiceActivityTypeActivityStart},
					})
				}
				if input.Audio != nil && bytes.Equal(input.Audio.Data, []byte("fin")) {
					s.pushMsg(&genai.LiveServerMessage{
						ServerContent: &genai.LiveServerContent{GenerationComplete: true},
					})
				}
				return nil
			}), nil
		}

		audio := func(yield func(*genai.Blob) bool) {
			if !yield(&genai.Blob{Data: []byte("speak")}) {
				return
			}
			time.Sleep(15 * time.Millisecond)
			// Advance past rotation while speaking: must NOT rotate yet.
			advance(15 * time.Second)
			if !yield(&genai.Blob{Data: []byte("still")}) {
				return
			}
			time.Sleep(15 * time.Millisecond)
			if sessCount.Load() != 1 {
				t.Errorf("rotated while speaking: sessions = %d, want 1", sessCount.Load())
			}
			// Finalize utterance, then send idle frame -> must rotate now.
			if !yield(&genai.Blob{Data: []byte("fin")}) {
				return
			}
			time.Sleep(15 * time.Millisecond)
			yield(&genai.Blob{Data: []byte("after")})
		}

		for _, err := range stt.Transcribe(context.Background(), audio) {
			if err != nil {
				t.Fatalf("Transcribe failed: %v", err)
			}
		}
		if sessCount.Load() != 2 {
			t.Fatalf("sessions = %d, want 2", sessCount.Load())
		}
	})

	t.Run("replay window trims to max_replay_ms and finalized tail", func(t *testing.T) {
		// 10ms at 16 kHz = 320 bytes.
		frame10ms := func(id byte) *genai.Blob {
			return &genai.Blob{Data: bytes.Repeat([]byte{id}, 320), MIMEType: "audio/pcm;rate=16000"}
		}

		// Default 10000 ms cap: 1100 x 10ms frames -> replays last 1000.
		s1 := newSTTAudioStream(func(yield func(*genai.Blob) bool) {
			for i := range 1100 {
				if !yield(frame10ms(byte(i % 251))) {
					return
				}
			}
		}, 500, 10_000)
		defer s1.close(context.Background())
		for range 1100 {
			b, err := s1.next(context.Background())
			if err != nil || b == nil {
				t.Fatalf("next failed: blob=%v err=%v", b, err)
			}
		}
		if got := len(s1.replay()); got != 1000 {
			t.Fatalf("default 10s replay len = %d, want 1000", got)
		}

		// Finalize trims to 500ms = 50 frames.
		s1.markFinalized()
		if got := len(s1.replay()); got != 50 {
			t.Fatalf("finalized tail replay len = %d, want 50", got)
		}

		// Explicit maxReplayMs = 200: 50 x 10ms frames -> replays last 20.
		s2 := newSTTAudioStream(func(yield func(*genai.Blob) bool) {
			for i := range 50 {
				if !yield(frame10ms(byte(i))) {
					return
				}
			}
		}, 200, 200)
		defer s2.close(context.Background())
		for range 50 {
			_, _ = s2.next(context.Background())
		}
		rep := s2.replay()
		if len(rep) != 20 || rep[0].Data[0] != 30 || rep[19].Data[0] != 49 {
			t.Fatalf("200ms replay len=%d first=%d last=%d, want len=20 first=30 last=49", len(rep), rep[0].Data[0], rep[19].Data[0])
		}
	})

	t.Run("stable session resets failure count so 4 spaced drops succeed on session 5", func(t *testing.T) {
		var clockMu sync.Mutex
		now := time.Unix(2000, 0)
		var attempts atomic.Int32

		stt, err := NewGeminiSTT(GeminiSTTConfig{Client: newDummyGenAIClient(t)})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.now = func() time.Time {
			clockMu.Lock()
			defer clockMu.Unlock()
			return now
		}
		stt.stableSession = 30 * time.Second
		stt.flushQuiet = 20 * time.Millisecond
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			n := attempts.Add(1)
			return newFakeSTTSession(func(input genai.LiveRealtimeInput, s *fakeSTTSession) error {
				if n <= 4 {
					clockMu.Lock()
					now = now.Add(35 * time.Second)
					clockMu.Unlock()
					return &websocket.CloseError{Code: 1011, Text: "internal"}
				}
				if input.AudioStreamEnd {
					s.pushMsg(&genai.LiveServerMessage{
						ServerContent: &genai.LiveServerContent{
							InputTranscription: &genai.Transcription{Text: "Session 5 ok."},
						},
					})
				}
				return nil
			}), nil
		}

		var events []IngressEvent
		for ev, err := range stt.Transcribe(context.Background(), slices.Values([]*genai.Blob{{Data: []byte("f1")}})) {
			if err != nil {
				t.Fatalf("Transcribe failed: %v", err)
			}
			events = append(events, ev)
		}
		if attempts.Load() != 5 {
			t.Fatalf("attempts = %d, want 5", attempts.Load())
		}
		if !slices.Equal(events, []IngressEvent{UserTurnFinished{Text: "Session 5 ok."}}) {
			t.Fatalf("events = %#v, want [UserTurnFinished{Text: \"Session 5 ok.\"}]", events)
		}
	})

	t.Run("drop while waiting for next frame carries pending read without losing frame", func(t *testing.T) {
		var attempts atomic.Int32
		dropNow := make(chan struct{})
		releaseF2 := make(chan struct{})

		stt, err := NewGeminiSTT(GeminiSTTConfig{Client: newDummyGenAIClient(t)})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.flushQuiet = 20 * time.Millisecond
		var sess2 *fakeSTTSession
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			n := attempts.Add(1)
			s := newFakeSTTSession(func(input genai.LiveRealtimeInput, cur *fakeSTTSession) error {
				if n == 1 && input.Audio != nil && bytes.Equal(input.Audio.Data, []byte("f1")) {
					go func() {
						<-dropNow
						cur.pushErr(&websocket.CloseError{Code: 1006, Text: "cut"})
					}()
				}
				if n == 2 && input.AudioStreamEnd {
					cur.pushMsg(&genai.LiveServerMessage{
						ServerContent: &genai.LiveServerContent{
							InputTranscription: &genai.Transcription{Text: "Kept f2."},
						},
					})
				}
				return nil
			})
			if n == 2 {
				sess2 = s
				close(releaseF2)
			}
			return s, nil
		}

		audio := func(yield func(*genai.Blob) bool) {
			if !yield(&genai.Blob{Data: []byte("f1")}) {
				return
			}
			close(dropNow)
			<-releaseF2
			yield(&genai.Blob{Data: []byte("f2")})
		}

		for _, err := range stt.Transcribe(context.Background(), audio) {
			if err != nil {
				t.Fatalf("Transcribe failed: %v", err)
			}
		}
		var frames []string
		for _, inp := range sess2.sentSnapshot() {
			if inp.Audio != nil && len(inp.Audio.Data) == 2 {
				frames = append(frames, string(inp.Audio.Data))
			}
		}
		if !slices.Equal(frames, []string{"f1", "f2"}) {
			t.Fatalf("session 2 frames = %v, want [f1 f2]", frames)
		}
	})

	t.Run("clean early receiver exit is non-transient and not retried", func(t *testing.T) {
		var attempts atomic.Int32
		blockAudio := make(chan struct{})
		defer close(blockAudio)

		stt, err := NewGeminiSTT(GeminiSTTConfig{Client: newDummyGenAIClient(t)})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			attempts.Add(1)
			s := newFakeSTTSession(nil)
			s.pushMsg(nil) // clean EOF from Receive before sender completes
			return s, nil
		}

		audio := func(yield func(*genai.Blob) bool) {
			<-blockAudio
		}
		var gotErr error
		for _, err := range stt.Transcribe(context.Background(), audio) {
			gotErr = err
		}
		if !errors.Is(gotErr, errSTTSessionEndedEarly) {
			t.Fatalf("err = %v, want errSTTSessionEndedEarly", gotErr)
		}
		if attempts.Load() != 1 {
			t.Fatalf("attempts = %d, want 1", attempts.Load())
		}
	})

	t.Run("endless audio iterator does not deadlock on non-transient 1008 when ctx is active", func(t *testing.T) {
		unblock := make(chan struct{})
		defer close(unblock)

		stt, err := NewGeminiSTT(GeminiSTTConfig{Client: newDummyGenAIClient(t)})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		var attempts atomic.Int32
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			attempts.Add(1)
			return newFakeSTTSession(func(input genai.LiveRealtimeInput, s *fakeSTTSession) error {
				s.pushErr(&websocket.CloseError{Code: 1008, Text: "policy violation"})
				return nil
			}), nil
		}

		audio := func(yield func(*genai.Blob) bool) {
			if !yield(&genai.Blob{Data: []byte("f1")}) {
				return
			}
			<-unblock
		}

		done := make(chan error, 1)
		go func() {
			var gotErr error
			for _, err := range stt.Transcribe(context.Background(), audio) {
				gotErr = err
			}
			done <- gotErr
		}()

		select {
		case gotErr := <-done:
			if closeErr, ok := errors.AsType[*websocket.CloseError](gotErr); ok {
				t.Fatalf("errors.AsType[*websocket.CloseError](err) = true (%v), want false", closeErr)
			}
			if apiErr, ok := errors.AsType[genai.APIError](gotErr); !ok || apiErr.Code != 1008 {
				t.Fatalf("err = %v, want genai.APIError 1008", gotErr)
			}
			if attempts.Load() != 1 {
				t.Fatalf("attempts = %d, want 1", attempts.Load())
			}
		case <-time.After(1 * time.Second):
			t.Fatal("Transcribe deadlocked waiting on blocked upstream audio iterator")
		}
	})

	t.Run("concurrent write EPIPE waits briefly so buffered 1008 close frame takes precedence", func(t *testing.T) {
		var attempts atomic.Int32
		stt, err := NewGeminiSTT(GeminiSTTConfig{Client: newDummyGenAIClient(t)})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.closeDrainWait = 150 * time.Millisecond
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			attempts.Add(1)
			return newFakeSTTSession(func(input genai.LiveRealtimeInput, s *fakeSTTSession) error {
				go func() {
					time.Sleep(15 * time.Millisecond)
					s.pushErr(&websocket.CloseError{Code: 1008, Text: "policy violation"})
				}()
				return syscall.EPIPE
			}), nil
		}

		var gotErr error
		for _, err := range stt.Transcribe(context.Background(), slices.Values([]*genai.Blob{{Data: []byte("f1")}})) {
			gotErr = err
		}
		if closeErr, ok := errors.AsType[*websocket.CloseError](gotErr); ok {
			t.Fatalf("errors.AsType[*websocket.CloseError](err) = true (%v), want false", closeErr)
		}
		if apiErr, ok := errors.AsType[genai.APIError](gotErr); !ok || apiErr.Code != 1008 {
			t.Fatalf("err = %v, want genai.APIError 1008 taking precedence over EPIPE", gotErr)
		}
		if attempts.Load() != 1 {
			t.Fatalf("attempts = %d, want 1 (must not retry 1008)", attempts.Load())
		}
	})

	t.Run("reopened session hearing no speech ends promptly without flush timeout warning", func(t *testing.T) {
		var logBuf bytes.Buffer
		var attempts atomic.Int32
		stt, err := NewGeminiSTT(GeminiSTTConfig{Client: newDummyGenAIClient(t)})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.logger = slog.New(slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelDebug}))
		stt.flushTimeout = 3 * time.Second
		stt.flushQuiet = 25 * time.Millisecond
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			n := attempts.Add(1)
			return newFakeSTTSession(func(input genai.LiveRealtimeInput, s *fakeSTTSession) error {
				if n == 1 && input.AudioStreamEnd {
					s.pushErr(&websocket.CloseError{Code: 1006, Text: "dropped"})
				}
				return nil
			}), nil
		}

		start := time.Now()
		for _, err := range stt.Transcribe(context.Background(), slices.Values([]*genai.Blob{{Data: []byte("f1")}})) {
			if err != nil {
				t.Fatalf("Transcribe failed: %v", err)
			}
		}
		if time.Since(start) > 1*time.Second {
			t.Fatalf("reopened silent flush waited too long: %v", time.Since(start))
		}
		if attempts.Load() != 2 {
			t.Fatalf("attempts = %d, want 2", attempts.Load())
		}
		if strings.Contains(logBuf.String(), "returned no transcript") {
			t.Errorf("unexpected flush timeout warning: %q", logBuf.String())
		}
	})

	t.Run("repeated transient drops fail after reconnect limit", func(t *testing.T) {
		var attempts atomic.Int32
		stt, err := NewGeminiSTT(GeminiSTTConfig{Client: newDummyGenAIClient(t)})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			attempts.Add(1)
			return newFakeSTTSession(func(input genai.LiveRealtimeInput, s *fakeSTTSession) error {
				s.pushErr(&websocket.CloseError{Code: 1011, Text: "internal"})
				return nil
			}), nil
		}

		var gotErr error
		for _, err := range stt.Transcribe(context.Background(), slices.Values([]*genai.Blob{{Data: []byte("f1")}})) {
			gotErr = err
		}
		if closeErr, ok := errors.AsType[*websocket.CloseError](gotErr); ok {
			t.Fatalf("errors.AsType[*websocket.CloseError](err) = true (%v), want false", closeErr)
		}
		if apiErr, ok := errors.AsType[genai.APIError](gotErr); !ok || apiErr.Code != 1011 {
			t.Fatalf("err = %v, want genai.APIError 1011", gotErr)
		}
		if attempts.Load() != 3 {
			t.Fatalf("attempts = %d, want 3 (initial + 2 reconnects)", attempts.Load())
		}
	})

	t.Run("transient error classifier matrix", func(t *testing.T) {
		tests := []struct {
			name string
			err  error
			want bool
		}{
			{"nil", nil, false},
			{"canceled", context.Canceled, false},
			{"deadline", context.DeadlineExceeded, true},
			{"close 1000", &websocket.CloseError{Code: 1000}, true},
			{"close 1001", &websocket.CloseError{Code: 1001}, true},
			{"close 1006", &websocket.CloseError{Code: 1006}, true},
			{"close 1011", &websocket.CloseError{Code: 1011}, true},
			{"close 1012", &websocket.CloseError{Code: 1012}, true},
			{"close 1013", &websocket.CloseError{Code: 1013}, true},
			{"close 1014", &websocket.CloseError{Code: 1014}, true},
			{"close 1008", &websocket.CloseError{Code: 1008}, false},
			{"handshake 408", &liveHandshakeError{statusCode: 408, err: websocket.ErrBadHandshake}, true},
			{"handshake 429", &liveHandshakeError{statusCode: 429, err: websocket.ErrBadHandshake}, true},
			{"handshake 500", &liveHandshakeError{statusCode: 500, err: websocket.ErrBadHandshake}, true},
			{"handshake 502", &liveHandshakeError{statusCode: 502, err: websocket.ErrBadHandshake}, true},
			{"handshake 503", &liveHandshakeError{statusCode: 503, err: websocket.ErrBadHandshake}, true},
			{"handshake 504", &liveHandshakeError{statusCode: 504, err: websocket.ErrBadHandshake}, true},
			{"handshake 401", &liveHandshakeError{statusCode: 401, err: websocket.ErrBadHandshake}, false},
			{"handshake 403", &liveHandshakeError{statusCode: 403, err: websocket.ErrBadHandshake}, false},
			{"api error 503", genai.APIError{Code: 503}, true},
			{"api error 1006", genai.APIError{Code: 1006}, true},
			{"api error ptr 1011", &genai.APIError{Code: 1011}, true},
			{"api error 1008", genai.APIError{Code: 1008}, false},
			{"api error 403", genai.APIError{Code: 403}, false},
			{"unexpected EOF", io.ErrUnexpectedEOF, true},
			{"net OpError", &net.OpError{Op: "read", Net: "tcp", Err: syscall.ECONNRESET}, true},
			{"ended early", errSTTSessionEndedEarly, false},
			{"plain error", errors.New("boom"), false},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				if got := isTransientSTTError(tc.err); got != tc.want {
					t.Errorf("isTransientSTTError(%v) = %v, want %v", tc.err, got, tc.want)
				}
			})
		}
	})

	t.Run("finalized utterance trims replay buffer before subsequent session drop", func(t *testing.T) {
		var attempts atomic.Int32
		var sess2 *fakeSTTSession
		var sessMu sync.Mutex
		finalizedObserved := make(chan struct{})
		var finalizedOnce sync.Once

		silence := int32(200)
		stt, err := NewGeminiSTT(GeminiSTTConfig{
			Client:            newDummyGenAIClient(t),
			ActivityDetection: &genai.AutomaticActivityDetection{SilenceDurationMs: &silence},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.flushQuiet = 20 * time.Millisecond
		stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
			n := attempts.Add(1)
			s := newFakeSTTSession(func(input genai.LiveRealtimeInput, cur *fakeSTTSession) error {
				if n == 1 && input.Audio != nil && len(input.Audio.Data) == 3200 {
					switch input.Audio.Data[0] {
					case 6:
						cur.pushMsg(&genai.LiveServerMessage{
							ServerContent: &genai.LiveServerContent{
								InputTranscription: &genai.Transcription{Text: "First."},
							},
						})
					case 7:
						cur.pushErr(&websocket.CloseError{Code: 1006, Text: "dropped"})
					}
				}
				if n == 2 && input.AudioStreamEnd {
					cur.pushMsg(&genai.LiveServerMessage{
						ServerContent: &genai.LiveServerContent{
							InputTranscription: &genai.Transcription{Text: "Second."},
						},
					})
				}
				return nil
			})
			if n == 2 {
				sessMu.Lock()
				sess2 = s
				sessMu.Unlock()
			}
			return s, nil
		}

		audio := func(yield func(*genai.Blob) bool) {
			for i := range 7 {
				if !yield(&genai.Blob{Data: bytes.Repeat([]byte{byte(i)}, 3200), MIMEType: "audio/pcm;rate=16000"}) {
					return
				}
			}
			<-finalizedObserved
			yield(&genai.Blob{Data: bytes.Repeat([]byte{7}, 3200), MIMEType: "audio/pcm;rate=16000"})
		}

		var turns []string
		for ev, err := range stt.Transcribe(context.Background(), audio) {
			if err != nil {
				t.Fatalf("Transcribe failed: %v", err)
			}
			if fin, ok := ev.(UserTurnFinished); ok {
				turns = append(turns, fin.Text)
				if fin.Text == "First." {
					finalizedOnce.Do(func() { close(finalizedObserved) })
				}
			}
		}
		if !slices.Equal(turns, []string{"First.", "Second."}) {
			t.Fatalf("turns = %v, want [First. Second.]", turns)
		}
		if attempts.Load() != 2 {
			t.Fatalf("attempts = %d, want 2", attempts.Load())
		}
		sessMu.Lock()
		sent2 := sess2.sentSnapshot()
		sessMu.Unlock()
		var replayedTags []byte
		for _, inp := range sent2 {
			if inp.Audio != nil && len(inp.Audio.Data) == 3200 {
				replayedTags = append(replayedTags, inp.Audio.Data[0])
			}
		}
		// 200ms tail keeps frames 5 and 6 (2 x 100ms) plus unfinalized frame 7.
		if !slices.Equal(replayedTags, []byte{5, 6, 7}) {
			t.Fatalf("session 2 replayed frame tags = %v, want [5 6 7]", replayedTags)
		}
	})
}

func TestGeminiSTT_SilenceDurationAndSampleRateValidation(t *testing.T) {
	cases := []struct {
		name              string
		silenceDurationMs *int32
		mimeType          string
	}{
		{name: "silence 0", silenceDurationMs: new(int32(0)), mimeType: "audio/pcm;rate=16000"},
		{name: "silence negative", silenceDurationMs: new(int32(-100)), mimeType: "audio/pcm;rate=16000"},
		{name: "rate 0", silenceDurationMs: nil, mimeType: "audio/pcm;rate=0"},
		{name: "rate negative", silenceDurationMs: nil, mimeType: "audio/pcm;rate=-8000"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sess := newFakeSTTSession(nil)
			var ad *genai.AutomaticActivityDetection
			if tc.silenceDurationMs != nil {
				ad = &genai.AutomaticActivityDetection{SilenceDurationMs: tc.silenceDurationMs}
			}
			stt, err := NewGeminiSTT(GeminiSTTConfig{
				Client:            newDummyGenAIClient(t),
				ActivityDetection: ad,
			})
			if err != nil {
				t.Fatalf("NewGeminiSTT failed: %v", err)
			}
			stt.flushQuiet = 15 * time.Millisecond
			stt.dialSession = func(context.Context, *genai.Client, string, *genai.LiveConnectConfig) (sttSession, error) {
				return sess, nil
			}

			blobs := []*genai.Blob{{Data: bytes.Repeat([]byte("a"), 320), MIMEType: tc.mimeType}}
			for _, err := range stt.Transcribe(context.Background(), slices.Values(blobs)) {
				if err != nil {
					t.Fatalf("Transcribe failed: %v", err)
				}
			}
			sent := sess.sentSnapshot()
			if len(sent) != 3 {
				t.Fatalf("sent count = %d, want 3", len(sent))
			}
			if sent[2].Audio == nil || len(sent[2].Audio.Data) != 22400 {
				t.Fatalf("trailing silence bytes = %d, want 22400 (500ms+200ms at 16kHz)", len(sent[2].Audio.Data))
			}
		})
	}

	// Verify sampleRateOf rejects non-positive rates directly.
	if got := sampleRateOf(&genai.Blob{MIMEType: "audio/pcm;rate=0"}); got != 16000 {
		t.Errorf("sampleRateOf(rate=0) = %d, want 16000", got)
	}
	if got := sampleRateOf(&genai.Blob{MIMEType: "audio/pcm;rate=-8000"}); got != 16000 {
		t.Errorf("sampleRateOf(rate=-8000) = %d, want 16000", got)
	}
	if got := sampleRateOf(&genai.Blob{MIMEType: "audio/pcm; RATE = 24000 "}); got != 24000 {
		t.Errorf("sampleRateOf(RATE=24000) = %d, want 24000", got)
	}
}

func TestGeminiSTT_EnvAPIVersionAndGoogleBaseURLNormalization(t *testing.T) {
	startPathRecordingWSServer := func(t *testing.T) (*httptest.Server, chan string) {
		t.Helper()
		paths := make(chan string, 4)
		var upgrader websocket.Upgrader
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			paths <- r.URL.Path
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`))
			for {
				if _, _, err := conn.ReadMessage(); err != nil {
					return
				}
			}
		}))
		t.Cleanup(srv.Close)
		return srv, paths
	}

	t.Run("env GOOGLE_GENAI_API_VERSION used in WS path with custom non-google prefix", func(t *testing.T) {
		t.Setenv("GOOGLE_GENAI_API_VERSION", "v1alpha")
		srv, paths := startPathRecordingWSServer(t)
		wsBase := "ws" + strings.TrimPrefix(srv.URL, "http") + "/custom/prefix"

		stt, err := NewGeminiSTT(GeminiSTTConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:  "test-key",
				Backend: genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{
					BaseURL: wsBase,
				},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.flushQuiet = 15 * time.Millisecond

		blobs := []*genai.Blob{{Data: bytes.Repeat([]byte{1}, 320), MIMEType: "audio/pcm;rate=16000"}}
		for _, err := range stt.Transcribe(t.Context(), slices.Values(blobs)) {
			if err != nil {
				t.Fatalf("Transcribe failed: %v", err)
			}
		}

		select {
		case gotPath := <-paths:
			const wantPath = "/custom/prefix/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent"
			if gotPath != wantPath {
				t.Fatalf("WS path = %q, want %q", gotPath, wantPath)
			}
		default:
			t.Fatal("WS server received no connection")
		}
	})

	t.Run("env GOOGLE_GENAI_API_VERSION beta treated as unset", func(t *testing.T) {
		t.Setenv("GOOGLE_GENAI_API_VERSION", "  BETA ")
		srv, paths := startPathRecordingWSServer(t)
		wsBase := "ws" + strings.TrimPrefix(srv.URL, "http")

		stt, err := NewGeminiSTT(GeminiSTTConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:  "test-key",
				Backend: genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{
					BaseURL: wsBase,
				},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		stt.flushQuiet = 15 * time.Millisecond

		blobs := []*genai.Blob{{Data: bytes.Repeat([]byte{1}, 320), MIMEType: "audio/pcm;rate=16000"}}
		for _, err := range stt.Transcribe(t.Context(), slices.Values(blobs)) {
			if err != nil {
				t.Fatalf("Transcribe failed: %v", err)
			}
		}

		select {
		case gotPath := <-paths:
			const wantPath = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
			if gotPath != wantPath {
				t.Fatalf("WS path = %q, want %q", gotPath, wantPath)
			}
		default:
			t.Fatal("WS server received no connection")
		}
	})

	t.Run("googleapis base URL extracts version and avoids duplicated path", func(t *testing.T) {
		t.Setenv("GOOGLE_GENAI_API_VERSION", "v1")

		stt, err := NewGeminiSTT(GeminiSTTConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:  "test-key",
				Backend: genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://generativelanguage.googleapis.com/v1alpha",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}

		client, err := stt.client.get(t.Context())
		if err != nil {
			t.Fatalf("client.get failed: %v", err)
		}
		cc := client.ClientConfig()
		if cc.HTTPOptions.BaseURL != "https://generativelanguage.googleapis.com/" {
			t.Errorf("BaseURL = %q, want %q", cc.HTTPOptions.BaseURL, "https://generativelanguage.googleapis.com/")
		}
		if cc.HTTPOptions.APIVersion != "v1alpha" {
			t.Errorf("APIVersion = %q, want %q", cc.HTTPOptions.APIVersion, "v1alpha")
		}

		wsURL, _, err := buildLiveWSRequest(t.Context(), cc)
		if err != nil {
			t.Fatalf("buildLiveWSRequest failed: %v", err)
		}
		const wantURL = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent"
		if wsURL != wantURL {
			t.Fatalf("wsURL = %q, want %q", wsURL, wantURL)
		}
	})

	t.Run("buildLiveWSRequest normalizes googleapis base URL directly", func(t *testing.T) {
		cases := []struct {
			name    string
			cc      genai.ClientConfig
			wantURL string
		}{
			{
				name: "gemini_empty_api_version_extracts_from_base_url",
				cc: genai.ClientConfig{
					APIKey:  "test-key",
					Backend: genai.BackendGeminiAPI,
					HTTPOptions: genai.HTTPOptions{
						BaseURL: "https://generativelanguage.googleapis.com/v1alpha",
					},
				},
				wantURL: "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
			},
			{
				name: "gemini_explicit_api_version_still_strips_google_version_suffix",
				cc: genai.ClientConfig{
					APIKey:  "test-key",
					Backend: genai.BackendGeminiAPI,
					HTTPOptions: genai.HTTPOptions{
						BaseURL:    "https://generativelanguage.googleapis.com/v1alpha",
						APIVersion: "v1beta",
					},
				},
				wantURL: "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
			},
			{
				name: "vertex_empty_api_version_extracts_from_base_url",
				cc: genai.ClientConfig{
					Backend:  genai.BackendVertexAI,
					Project:  "proj",
					Location: "us-central1",
					HTTPOptions: genai.HTTPOptions{
						BaseURL: "https://us-central1-aiplatform.googleapis.com/v1",
					},
				},
				wantURL: "wss://us-central1-aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
			},
			{
				name: "non_google_custom_prefix_preserved",
				cc: genai.ClientConfig{
					APIKey:  "test-key",
					Backend: genai.BackendGeminiAPI,
					HTTPOptions: genai.HTTPOptions{
						BaseURL:    "ws://127.0.0.1:9999/v1alpha",
						APIVersion: "v1beta",
					},
				},
				wantURL: "ws://127.0.0.1:9999/v1alpha/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				gotURL, _, err := buildLiveWSRequest(t.Context(), tc.cc)
				if err != nil {
					t.Fatalf("buildLiveWSRequest failed: %v", err)
				}
				if gotURL != tc.wantURL {
					t.Fatalf("wsURL = %q, want %q", gotURL, tc.wantURL)
				}
			})
		}
	})

	t.Run("underlyingHTTPTransport unwraps shared tracking transport", func(t *testing.T) {
		customTr := &http.Transport{}
		stt, err := NewGeminiSTT(GeminiSTTConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:     "test-key",
				Backend:    genai.BackendGeminiAPI,
				HTTPClient: &http.Client{Transport: customTr},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiSTT failed: %v", err)
		}
		client, err := stt.client.get(t.Context())
		if err != nil {
			t.Fatalf("client.get failed: %v", err)
		}
		if got := underlyingHTTPTransport(client.ClientConfig().HTTPClient); got != customTr {
			t.Fatalf("underlyingHTTPTransport() = %p, want %p", got, customTr)
		}
	})
}
