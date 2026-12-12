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

package gemini

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/version"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

type capturedLiveHandshake struct {
	path    string
	headers http.Header
}

func startLiveHandshakeServer(t *testing.T) (wsURL string, handshakes <-chan capturedLiveHandshake) {
	t.Helper()
	ch := make(chan capturedLiveHandshake, 4)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ch <- capturedLiveHandshake{path: r.URL.Path, headers: r.Header.Clone()}
		http.Error(w, "no upgrade", http.StatusBadRequest)
	}))
	t.Cleanup(srv.Close)
	return "ws://" + strings.TrimPrefix(srv.URL, "http://"), ch
}

func readLiveHandshake(t *testing.T, handshakes <-chan capturedLiveHandshake) capturedLiveHandshake {
	t.Helper()
	select {
	case h := <-handshakes:
		return h
	case <-time.After(10 * time.Second):
		t.Fatal("Live.Connect() never reached the test server")
		return capturedLiveHandshake{}
	}
}

func TestLiveClient_DefaultAPIVersionByBackend(t *testing.T) {
	const (
		geminiV1AlphaPath = "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent"
		vertexV1Beta1Path = "/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent"
	)
	geminiCfg := genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fakekey"}

	tests := []struct {
		name            string
		env             map[string]string
		cfg             *genai.ClientConfig
		wantBackend     genai.Backend
		wantAPIVersion  string
		wantPath        string
		wantReuseClient bool
	}{
		{
			name: "gemini_api_unset_api_version", cfg: &geminiCfg,
			wantBackend: genai.BackendGeminiAPI, wantAPIVersion: "v1alpha", wantPath: geminiV1AlphaPath,
		},
		{
			name: "gemini_api_nil_config", env: map[string]string{"GOOGLE_API_KEY": "fakekey"},
			wantBackend: genai.BackendGeminiAPI, wantAPIVersion: "v1alpha", wantPath: geminiV1AlphaPath,
		},
		{
			name: "gemini_api_ambient_gcp_project", env: map[string]string{"GOOGLE_CLOUD_PROJECT": "ambient-project"}, cfg: &geminiCfg,
			wantBackend: genai.BackendGeminiAPI, wantAPIVersion: "v1alpha", wantPath: geminiV1AlphaPath,
		},
		{
			name: "gemini_api_ambient_gcp_region", env: map[string]string{"GOOGLE_CLOUD_REGION": "europe-west4"}, cfg: &geminiCfg,
			wantBackend: genai.BackendGeminiAPI, wantAPIVersion: "v1alpha", wantPath: geminiV1AlphaPath,
		},
		{
			name:        "gemini_api_caller_credentials_and_env_api_key",
			env:         map[string]string{"GOOGLE_API_KEY": "fakekey"},
			cfg:         &genai.ClientConfig{Backend: genai.BackendGeminiAPI, Credentials: testCredentials(), HTTPClient: &http.Client{}},
			wantBackend: genai.BackendGeminiAPI, wantAPIVersion: "v1alpha", wantPath: geminiV1AlphaPath,
		},
		{
			name:        "vertex_ai_unset_api_version",
			cfg:         &genai.ClientConfig{Backend: genai.BackendVertexAI, Project: "test-project", Location: "us-central1", HTTPClient: &http.Client{}},
			wantBackend: genai.BackendVertexAI, wantAPIVersion: "v1beta1", wantPath: vertexV1Beta1Path, wantReuseClient: true,
		},
		{
			name:        "vertex_ai_from_env",
			env:         map[string]string{"GOOGLE_GENAI_USE_VERTEXAI": "true", "GOOGLE_CLOUD_PROJECT": "p", "GOOGLE_CLOUD_LOCATION": "us-central1"},
			cfg:         &genai.ClientConfig{HTTPClient: &http.Client{}},
			wantBackend: genai.BackendVertexAI, wantAPIVersion: "v1beta1", wantReuseClient: true,
		},
		{
			name:        "vertex_ai_express_mode_unset_api_version",
			cfg:         &genai.ClientConfig{Backend: genai.BackendVertexAI, APIKey: "fakekey", HTTPClient: &http.Client{}},
			wantBackend: genai.BackendVertexAI, wantAPIVersion: "v1beta1", wantReuseClient: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearGenaiEnv(t)
			wsURL, handshakes := startLiveHandshakeServer(t)
			for k, v := range tt.env {
				t.Setenv(k, v)
			}
			var clientCfg *genai.ClientConfig
			if tt.cfg != nil {
				cp := *tt.cfg
				cp.HTTPOptions.BaseURL = wsURL
				clientCfg = &cp
			} else {
				t.Setenv("GOOGLE_GEMINI_BASE_URL", wsURL)
			}

			llm, err := NewModel(t.Context(), "gemini-2.5-flash", clientCfg)
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			m := llm.(*geminiModel)
			liveClient := m.Client()
			if liveClient == nil {
				t.Fatal("Client() = nil, want non-nil live client")
			}
			if (liveClient == m.client) != tt.wantReuseClient {
				t.Errorf("Client() reused base client = %v, want %v", liveClient == m.client, tt.wantReuseClient)
			}
			gotCfg := liveClient.ClientConfig()
			if gotCfg.Backend != tt.wantBackend || gotCfg.HTTPOptions.APIVersion != tt.wantAPIVersion {
				t.Errorf("(Backend, APIVersion) = (%v, %q), want (%v, %q)",
					gotCfg.Backend, gotCfg.HTTPOptions.APIVersion, tt.wantBackend, tt.wantAPIVersion)
			}
			if tt.wantPath != "" {
				if _, err := liveClient.Live.Connect(t.Context(), "gemini-2.5-flash", &genai.LiveConnectConfig{}); err == nil {
					t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
				}
				if got := readLiveHandshake(t, handshakes).path; got != tt.wantPath {
					t.Errorf("live handshake path = %q, want %q", got, tt.wantPath)
				}
			}
		})
	}
}

func TestLiveClient_CallerAPIVersionTakesPrecedence(t *testing.T) {
	tests := []struct {
		name           string
		cfg            genai.ClientConfig
		wantAPIVersion string
		wantBaseURL    string
		wantPath       string
	}{
		{
			name:           "gemini_api_explicit_v1beta",
			cfg:            genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fakekey", HTTPOptions: genai.HTTPOptions{APIVersion: "v1beta"}},
			wantAPIVersion: "v1beta",
			wantPath:       "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
		},
		{
			name: "vertex_ai_explicit_v1",
			cfg: genai.ClientConfig{
				Backend: genai.BackendVertexAI, Project: "test-project", Location: "us-central1",
				HTTPClient: &http.Client{}, HTTPOptions: genai.HTTPOptions{APIVersion: "v1"},
			},
			wantAPIVersion: "v1",
			wantPath:       "/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
		},
		{
			name: "explicit_api_version_beats_google_base_url_suffix",
			cfg: genai.ClientConfig{
				Backend: genai.BackendGeminiAPI, APIKey: "fakekey",
				HTTPOptions: genai.HTTPOptions{BaseURL: "https://generativelanguage.googleapis.com/v1alpha", APIVersion: "v1beta"},
			},
			wantAPIVersion: "v1beta",
			wantBaseURL:    "https://generativelanguage.googleapis.com/v1alpha",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearGenaiEnv(t)
			wsURL, handshakes := startLiveHandshakeServer(t)
			cfg := tt.cfg
			if cfg.HTTPOptions.BaseURL == "" {
				cfg.HTTPOptions.BaseURL = wsURL
			}

			llm, err := NewModel(t.Context(), "gemini-2.5-flash", &cfg)
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			m := llm.(*geminiModel)
			liveClient := m.Client()
			if liveClient != m.client {
				t.Error("Client() did not reuse base client when caller set APIVersion")
			}
			gotCfg := liveClient.ClientConfig()
			if gotCfg.HTTPOptions.APIVersion != tt.wantAPIVersion {
				t.Errorf("APIVersion = %q, want %q", gotCfg.HTTPOptions.APIVersion, tt.wantAPIVersion)
			}
			if tt.wantBaseURL != "" && gotCfg.HTTPOptions.BaseURL != tt.wantBaseURL {
				t.Errorf("BaseURL = %q, want %q", gotCfg.HTTPOptions.BaseURL, tt.wantBaseURL)
			}
			if tt.wantPath != "" {
				if _, err := liveClient.Live.Connect(t.Context(), "gemini-2.5-flash", &genai.LiveConnectConfig{}); err == nil {
					t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
				}
				if got := readLiveHandshake(t, handshakes).path; got != tt.wantPath {
					t.Errorf("live handshake path = %q, want %q", got, tt.wantPath)
				}
			}
		})
	}
}

func TestLiveClient_UnaryUntouchedAndLazyInit(t *testing.T) {
	clearGenaiEnv(t)
	wsURL, handshakes := startLiveHandshakeServer(t)

	var unaryPaths []string
	transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		unaryPaths = append(unaryPaths, req.URL.Path)
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]}}]}`)),
		}, nil
	})

	llm, err := NewModel(t.Context(), "gemini-2.5-flash", &genai.ClientConfig{
		Backend: genai.BackendGeminiAPI, APIKey: "fakekey",
		HTTPClient: &http.Client{Transport: transport}, HTTPOptions: genai.HTTPOptions{BaseURL: wsURL},
	})
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	m := llm.(*geminiModel)
	if m.liveClient != nil {
		t.Fatal("NewModel() eagerly constructed liveClient before Client() was called")
	}

	callUnary := func() {
		t.Helper()
		req := &model.LLMRequest{Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)}}
		for resp, err := range llm.GenerateContent(t.Context(), req, false) {
			if err != nil || resp == nil {
				t.Fatalf("GenerateContent() = (%v, %v), want non-nil response", resp, err)
			}
		}
	}

	callUnary()
	if m.liveClient != nil {
		t.Fatal("unary GenerateContent() constructed liveClient")
	}
	if _, err := m.Client().Live.Connect(t.Context(), "gemini-2.5-flash", &genai.LiveConnectConfig{}); err == nil {
		t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
	}
	h := readLiveHandshake(t, handshakes)
	callUnary()

	if got := m.client.ClientConfig().HTTPOptions.APIVersion; got != "v1beta" {
		t.Errorf("unary client APIVersion = %q, want %q", got, "v1beta")
	}
	const wantUnaryPath = "/v1beta/models/gemini-2.5-flash:generateContent"
	if diff := cmp.Diff([]string{wantUnaryPath, wantUnaryPath}, unaryPaths); diff != "" {
		t.Errorf("unary GenerateContent paths mismatch (-want +got):\n%s", diff)
	}
	const wantLivePath = "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent"
	if h.path != wantLivePath {
		t.Errorf("live handshake path = %q, want %q", h.path, wantLivePath)
	}
}

func TestLiveClient_RunnerRunLiveUsesLiveAPIVersion(t *testing.T) {
	clearGenaiEnv(t)
	wsURL, handshakes := startLiveHandshakeServer(t)

	llm, err := NewModel(t.Context(), "gemini-2.5-flash", &genai.ClientConfig{
		Backend: genai.BackendGeminiAPI, APIKey: "fakekey", HTTPOptions: genai.HTTPOptions{BaseURL: wsURL},
	})
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	a, err := llmagent.New(llmagent.Config{Name: "live_agent", Model: llm})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName: "app", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	liveSess, events, err := r.RunLive(t.Context(), "user", "s1", agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive() error = %v", err)
	}
	defer func() { _ = liveSess.Close() }()

	var runErr error
	for _, err := range events {
		if err != nil {
			runErr = err
			break
		}
	}
	if runErr == nil {
		t.Fatal("RunLive() ended without error against a server that rejects the upgrade")
	}
	const wantPath = "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent"
	if got := readLiveHandshake(t, handshakes).path; got != wantPath {
		t.Errorf("RunLive handshake path = %q, want %q", got, wantPath)
	}
}

func TestNormalizeGoogleBaseURLAndAPIVersion(t *testing.T) {
	tests := []struct{ raw, wantURL, wantVer string }{
		{"https://generativelanguage.googleapis.com/v1alpha", "https://generativelanguage.googleapis.com/", "v1alpha"},
		{"https://generativelanguage.mtls.googleapis.com/v1alpha", "https://generativelanguage.mtls.googleapis.com/", "v1alpha"},
		{"https://generativelanguage.googleapis.com/v1beta/", "https://generativelanguage.googleapis.com/", "v1beta"},
		{"https://generativelanguage.googleapis.com:443/v1beta", "https://generativelanguage.googleapis.com:443/", "v1beta"},
		{"https://GENERATIVELANGUAGE.GOOGLEAPIS.COM/v1beta", "https://GENERATIVELANGUAGE.GOOGLEAPIS.COM/", "v1beta"},
		{"https://us-central1-aiplatform.googleapis.com/v1", "https://us-central1-aiplatform.googleapis.com/", "v1"},
		{"https://generativelanguage.googleapis.com/v1%61lpha", "https://generativelanguage.googleapis.com/", "v1alpha"},
		{"https://gateway.example.com/v1beta", "https://gateway.example.com/v1beta", ""},
		{"https://googleapis.com/v1beta", "https://googleapis.com/v1beta", ""},
		{"https://.googleapis.com/v1beta", "https://.googleapis.com/v1beta", ""},
		{"https://.a.googleapis.com/v1beta", "https://.a.googleapis.com/v1beta", ""},
		{"https://..googleapis.com/v1beta", "https://..googleapis.com/v1beta", ""},
		{"https://a..googleapis.com/v1beta", "https://a..googleapis.com/v1beta", ""},
		{"https://evil-googleapis.com/v1beta", "https://evil-googleapis.com/v1beta", ""},
		{"https://[::1%25.googleapis.com]/v1beta", "https://[::1%25.googleapis.com]/v1beta", ""},
		{"https://user@generativelanguage.googleapis.com/v1beta", "https://user@generativelanguage.googleapis.com/v1beta", ""},
		{"https://generativelanguage.googleapis.com/v1beta?alt=json", "https://generativelanguage.googleapis.com/v1beta?alt=json", ""},
		{"https://generativelanguage.googleapis.com/v1beta?", "https://generativelanguage.googleapis.com/v1beta?", ""},
		{"https://generativelanguage.googleapis.com/v1beta#frag", "https://generativelanguage.googleapis.com/v1beta#frag", ""},
		{"https://generativelanguage.googleapis.com/v1beta/extra", "https://generativelanguage.googleapis.com/v1beta/extra", ""},
		{"https://generativelanguage.googleapis.com/", "https://generativelanguage.googleapis.com/", ""},
		{"", "", ""},
		{"://bad", "://bad", ""},
	}
	for _, tt := range tests {
		gotURL, gotVer := normalizeGoogleBaseURLAndAPIVersion(tt.raw)
		if gotURL != tt.wantURL || gotVer != tt.wantVer {
			t.Errorf("normalizeGoogleBaseURLAndAPIVersion(%q) = (%q, %q), want (%q, %q)",
				tt.raw, gotURL, gotVer, tt.wantURL, tt.wantVer)
		}
	}
}

func TestLiveClient_GoogleBaseURLIntegration(t *testing.T) {
	creds := testCredentials()
	tests := []struct {
		name                          string
		env                           map[string]string
		cfg                           *genai.ClientConfig
		wantBaseURL, wantAPIVersion   string
		wantUnaryURL, wantUnaryAPIVer string
		wantProject, wantLocation     string
		wantCreds                     bool
	}{
		{
			name:        "gemini_googleapis_v1alpha",
			cfg:         &genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fakekey", HTTPOptions: genai.HTTPOptions{BaseURL: "https://generativelanguage.googleapis.com/v1alpha"}},
			wantBaseURL: "https://generativelanguage.googleapis.com/", wantAPIVersion: "v1alpha",
			wantUnaryURL: "https://generativelanguage.googleapis.com/v1alpha", wantUnaryAPIVer: "v1beta",
		},
		{
			name:        "gemini_googleapis_v1beta_trailing_slash",
			cfg:         &genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fakekey", HTTPOptions: genai.HTTPOptions{BaseURL: "https://generativelanguage.googleapis.com/v1beta/"}},
			wantBaseURL: "https://generativelanguage.googleapis.com/", wantAPIVersion: "v1beta",
			wantUnaryURL: "https://generativelanguage.googleapis.com/v1beta/", wantUnaryAPIVer: "v1beta",
		},
		{
			name: "vertex_googleapis_v1_preserves_auth",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendVertexAI, Project: "test-project", Location: "us-central1",
				Credentials: creds, HTTPClient: &http.Client{},
				HTTPOptions: genai.HTTPOptions{BaseURL: "https://us-central1-aiplatform.googleapis.com/v1"},
			},
			wantBaseURL: "https://us-central1-aiplatform.googleapis.com/", wantAPIVersion: "v1",
			wantUnaryURL: "https://us-central1-aiplatform.googleapis.com/v1", wantUnaryAPIVer: "v1beta1",
			wantProject: "test-project", wantLocation: "us-central1", wantCreds: true,
		},
		{
			name:        "googleapis_env_base_url_with_nil_config",
			env:         map[string]string{"GOOGLE_API_KEY": "fakekey", "GOOGLE_GEMINI_BASE_URL": "https://generativelanguage.googleapis.com/v1beta"},
			wantBaseURL: "https://generativelanguage.googleapis.com/", wantAPIVersion: "v1beta",
			wantUnaryURL: "https://generativelanguage.googleapis.com/v1beta", wantUnaryAPIVer: "v1beta",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearGenaiEnv(t)
			for k, v := range tt.env {
				t.Setenv(k, v)
			}
			llm, err := NewModel(t.Context(), "gemini-2.5-flash", tt.cfg)
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			m := llm.(*geminiModel)
			liveCfg := m.Client().ClientConfig()
			if liveCfg.HTTPOptions.BaseURL != tt.wantBaseURL || liveCfg.HTTPOptions.APIVersion != tt.wantAPIVersion {
				t.Errorf("live (BaseURL, APIVersion) = (%q, %q), want (%q, %q)",
					liveCfg.HTTPOptions.BaseURL, liveCfg.HTTPOptions.APIVersion, tt.wantBaseURL, tt.wantAPIVersion)
			}
			if tt.wantProject != "" && (liveCfg.Project != tt.wantProject || liveCfg.Location != tt.wantLocation) {
				t.Errorf("live (Project, Location) = (%q, %q), want (%q, %q)",
					liveCfg.Project, liveCfg.Location, tt.wantProject, tt.wantLocation)
			}
			if tt.wantCreds && liveCfg.Credentials != creds {
				t.Error("live Credentials was not preserved")
			}
			unaryOpts := m.client.ClientConfig().HTTPOptions
			if unaryOpts.BaseURL != tt.wantUnaryURL || unaryOpts.APIVersion != tt.wantUnaryAPIVer {
				t.Errorf("unary (BaseURL, APIVersion) = (%q, %q), want (%q, %q)",
					unaryOpts.BaseURL, unaryOpts.APIVersion, tt.wantUnaryURL, tt.wantUnaryAPIVer)
			}
		})
	}
}

func TestLiveClient_PreservesHTTPOptionsAndDoesNotMutateCallerConfig(t *testing.T) {
	clearGenaiEnv(t)
	wsURL, handshakes := startLiveHandshakeServer(t)

	origHeaders := http.Header{"X-Key": {"k"}, "X-Goog-Api-Client": {"my-app/1.0"}}
	timeout := 15 * time.Second
	retry := &genai.HTTPRetryOptions{Attempts: new(int32(3)), HTTPStatusCodes: []int32{429, 503}}
	callerCfg := &genai.ClientConfig{
		Backend: genai.BackendGeminiAPI, APIKey: "fakekey",
		HTTPOptions: genai.HTTPOptions{BaseURL: wsURL, Headers: origHeaders.Clone(), Timeout: new(timeout), RetryOptions: retry},
	}

	llm, err := NewModel(t.Context(), "gemini-2.5-flash", callerCfg)
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	m := llm.(*geminiModel)
	liveClient := m.Client()

	if _, err := liveClient.Live.Connect(t.Context(), "gemini-2.5-flash", &genai.LiveConnectConfig{}); err == nil {
		t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
	}
	h := readLiveHandshake(t, handshakes)

	if want := "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent"; h.path != want {
		t.Errorf("live handshake path = %q, want %q", h.path, want)
	}
	adk := version.TrackingHeader(nil)
	if got := h.headers.Values("User-Agent"); len(got) != 1 || got[0] != adk {
		t.Errorf("handshake User-Agent = %q, want [%q]", got, adk)
	}
	// genai adds its own label as a second value since 1.79.
	if got := h.headers.Values("X-Goog-Api-Client"); len(got) != 2 || got[0] != adk+" my-app/1.0" || !strings.HasPrefix(got[1], "google-genai-sdk/") {
		t.Errorf("handshake X-Goog-Api-Client = %q, want [%q] followed by the genai SDK label", got, adk+" my-app/1.0")
	}
	if got := h.headers.Values("X-Key"); len(got) != 1 || got[0] != "k" {
		t.Errorf("handshake X-Key = %q, want [\"k\"]", got)
	}

	liveOpts := liveClient.ClientConfig().HTTPOptions
	if liveOpts.Timeout == nil || *liveOpts.Timeout != timeout {
		t.Errorf("live Timeout = %v, want %v", liveOpts.Timeout, timeout)
	}
	if diff := cmp.Diff(retry, liveOpts.RetryOptions); diff != "" {
		t.Errorf("live RetryOptions mismatch (-want +got):\n%s", diff)
	}

	liveOpts.Headers.Set("X-Mutated", "yes")
	if got := m.client.ClientConfig().HTTPOptions.Headers.Get("X-Mutated"); got != "" {
		t.Errorf("unary client headers saw live client mutation: X-Mutated = %q", got)
	}
	if callerCfg.HTTPOptions.APIVersion != "" || callerCfg.HTTPOptions.BaseURL != wsURL {
		t.Errorf("callerCfg modified: APIVersion=%q BaseURL=%q", callerCfg.HTTPOptions.APIVersion, callerCfg.HTTPOptions.BaseURL)
	}
	if diff := cmp.Diff(origHeaders, callerCfg.HTTPOptions.Headers); diff != "" {
		t.Errorf("callerCfg.HTTPOptions.Headers modified (-want +got):\n%s", diff)
	}
}

func TestLiveClient_NilFallbackErrorAndConcurrentInit(t *testing.T) {
	clearGenaiEnv(t)
	t.Setenv("GOOGLE_API_KEY", "fakekey")

	if got := (*geminiModel)(nil).Client(); got != nil {
		t.Errorf("(*geminiModel)(nil).Client() = %v, want nil", got)
	}
	baseClient, err := genai.NewClient(t.Context(), &genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fakekey"})
	if err != nil {
		t.Fatalf("genai.NewClient() error = %v", err)
	}
	if got := (&geminiModel{client: baseClient}).Client(); got != baseClient {
		t.Errorf("struct-literal fallback Client() = %p, want %p", got, baseClient)
	}
	failingModel := &geminiModel{
		client:    baseClient,
		buildLive: func() (*genai.Client, error) { return nil, errors.New("boom") },
	}
	if got := failingModel.Client(); got != baseClient {
		t.Errorf("failing buildLive Client() = %p, want fallback %p", got, baseClient)
	}

	llm, err := NewModel(t.Context(), "gemini-2.5-flash", nil)
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	m := llm.(*geminiModel)
	var buildCalls atomic.Int32
	origBuild := m.buildLive
	m.buildLive = func() (*genai.Client, error) {
		buildCalls.Add(1)
		return origBuild()
	}

	const callers = 8
	clients := make([]*genai.Client, callers)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := range callers {
		wg.Go(func() {
			<-start
			clients[i] = m.Client()
			_ = m.GetGoogleLLMVariant()
			_ = m.Capabilities()
		})
	}
	close(start)
	wg.Wait()

	if got := buildCalls.Load(); got != 1 {
		t.Errorf("buildLive called %d times under concurrent Client(), want 1", got)
	}
	for i, c := range clients {
		if c == nil || c != clients[0] {
			t.Errorf("caller %d Client() = %p, want non-nil %p", i, c, clients[0])
		}
	}
	if got := clients[0].ClientConfig().HTTPOptions.APIVersion; got != "v1alpha" {
		t.Errorf("live APIVersion = %q, want %q", got, "v1alpha")
	}
	if got := m.client.ClientConfig().HTTPOptions.APIVersion; got != "v1beta" {
		t.Errorf("unary APIVersion = %q, want %q", got, "v1beta")
	}
}
