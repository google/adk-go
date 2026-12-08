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
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/version"
	"google.golang.org/adk/v2/model"
)

type capturedLiveHandshake struct {
	path    string
	headers http.Header
}

func clearLiveTestEnv(t *testing.T) {
	t.Helper()
	for _, name := range []string{
		"GOOGLE_API_KEY",
		"GEMINI_API_KEY",
		"GOOGLE_GENAI_USE_VERTEXAI",
		"GOOGLE_GENAI_USE_ENTERPRISE",
		"GOOGLE_CLOUD_PROJECT",
		"GOOGLE_CLOUD_LOCATION",
		"GOOGLE_CLOUD_REGION",
		"GOOGLE_GEMINI_BASE_URL",
		"GOOGLE_VERTEX_BASE_URL",
		"GOOGLE_GENAI_API_VERSION",
	} {
		t.Setenv(name, "")
	}
}

func startLiveHandshakeServer(t *testing.T) (wsURL string, handshakes <-chan capturedLiveHandshake) {
	t.Helper()
	ch := make(chan capturedLiveHandshake, 4)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ch <- capturedLiveHandshake{
			path:    r.URL.Path,
			headers: r.Header.Clone(),
		}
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
	const projectsModel = "projects/test-project/locations/us-central1/publishers/google/models/gemini-2.5-flash"

	tests := []struct {
		name           string
		modelName      string
		env            map[string]string
		cfg            func(wsURL string) *genai.ClientConfig
		wantBackend    genai.Backend
		wantAPIVersion string
		wantPath       string
	}{
		{
			name:      "gemini_api_unset_api_version",
			modelName: "gemini-2.5-flash",
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendGeminiAPI,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL: wsURL,
					},
				}
			},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1alpha",
			wantPath:       "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
		},
		{
			name:      "gemini_api_new_unset_api_version",
			modelName: "gemini-2.5-flash",
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendGeminiAPI,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL: wsURL,
					},
				}
			},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1alpha",
			wantPath:       "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
		},
		{
			name:      "gemini_api_nil_config",
			modelName: "gemini-2.5-flash",
			env: map[string]string{
				"GOOGLE_GENAI_USE_VERTEXAI": "false",
				"GOOGLE_API_KEY":            "fakekey",
			},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1alpha",
			wantPath:       "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
		},
		{
			name:      "gemini_api_with_ambient_gcp_project_and_location",
			modelName: "gemini-2.5-flash",
			env: map[string]string{
				"GOOGLE_CLOUD_PROJECT":  "ambient-project",
				"GOOGLE_CLOUD_LOCATION": "us-central1",
			},
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendGeminiAPI,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL: wsURL,
					},
				}
			},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1alpha",
			wantPath:       "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
		},
		{
			name:      "gemini_api_with_ambient_gcp_project_only",
			modelName: "gemini-2.5-flash",
			env: map[string]string{
				"GOOGLE_CLOUD_PROJECT": "ambient-project",
			},
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendGeminiAPI,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL: wsURL,
					},
				}
			},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1alpha",
			wantPath:       "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
		},
		{
			name:      "gemini_api_with_ambient_gcp_region_only",
			modelName: "gemini-2.5-flash",
			env: map[string]string{
				"GOOGLE_CLOUD_REGION": "europe-west4",
			},
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendGeminiAPI,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL: wsURL,
					},
				}
			},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1alpha",
			wantPath:       "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
		},
		{
			name:      "vertex_ai_unset_api_version",
			modelName: "gemini-2.5-flash",
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend:    genai.BackendVertexAI,
					Project:    "test-project",
					Location:   "us-central1",
					HTTPClient: &http.Client{},
					HTTPOptions: genai.HTTPOptions{
						BaseURL: wsURL,
					},
				}
			},
			wantBackend:    genai.BackendVertexAI,
			wantAPIVersion: "v1beta1",
			wantPath:       "/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent",
		},
		{
			name:      "projects_prefix_unspecified_backend",
			modelName: projectsModel,
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendUnspecified,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL: wsURL,
					},
				}
			},
			wantBackend:    genai.BackendVertexAI,
			wantAPIVersion: "v1beta1",
		},
		{
			name:      "projects_prefix_explicit_gemini_backend",
			modelName: projectsModel,
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendGeminiAPI,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL: wsURL,
					},
				}
			},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1alpha",
			wantPath:       "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearLiveTestEnv(t)
			wsURL, handshakes := startLiveHandshakeServer(t)

			for k, v := range tt.env {
				t.Setenv(k, v)
			}
			var clientCfg *genai.ClientConfig
			if tt.cfg != nil {
				clientCfg = tt.cfg(wsURL)
			} else {
				t.Setenv("GOOGLE_GEMINI_BASE_URL", wsURL)
			}

			var (
				llm model.LLM
				err error
			)
			llm, err = NewModel(t.Context(), tt.modelName, clientCfg)
			if err != nil {
				t.Fatalf("model construction error = %v", err)
			}

			liveClient := llm.(*geminiModel).Client()
			if liveClient == nil {
				t.Fatal("Client() = nil, want non-nil live client")
			}
			gotCfg := liveClient.ClientConfig()
			if gotCfg.Backend != tt.wantBackend {
				t.Errorf("Client().ClientConfig().Backend = %v, want %v", gotCfg.Backend, tt.wantBackend)
			}
			if gotCfg.HTTPOptions.APIVersion != tt.wantAPIVersion {
				t.Errorf("Client().ClientConfig().HTTPOptions.APIVersion = %q, want %q", gotCfg.HTTPOptions.APIVersion, tt.wantAPIVersion)
			}

			if tt.wantPath != "" {
				if _, err := liveClient.Live.Connect(t.Context(), tt.modelName, &genai.LiveConnectConfig{}); err == nil {
					t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
				}
				h := readLiveHandshake(t, handshakes)
				if h.path != tt.wantPath {
					t.Errorf("live handshake path = %q, want %q", h.path, tt.wantPath)
				}
			}
		})
	}
}

func TestLiveClient_CallerAPIVersionTakesPrecedence(t *testing.T) {
	tests := []struct {
		name           string
		cfg            func(wsURL string) *genai.ClientConfig
		wantAPIVersion string
		wantBaseURL    string
		wantPath       string
	}{
		{
			name: "gemini_api_explicit_v1beta",
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendGeminiAPI,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL:    wsURL,
						APIVersion: "v1beta",
					},
				}
			},
			wantAPIVersion: "v1beta",
			wantPath:       "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
		},
		{
			name: "gemini_api_explicit_v1",
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendGeminiAPI,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL:    wsURL,
						APIVersion: "v1",
					},
				}
			},
			wantAPIVersion: "v1",
			wantPath:       "/ws/google.ai.generativelanguage.v1.GenerativeService.BidiGenerateContent",
		},
		{
			name: "vertex_ai_explicit_v1",
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend:    genai.BackendVertexAI,
					Project:    "test-project",
					Location:   "us-central1",
					HTTPClient: &http.Client{},
					HTTPOptions: genai.HTTPOptions{
						BaseURL:    wsURL,
						APIVersion: "v1",
					},
				}
			},
			wantAPIVersion: "v1",
			wantPath:       "/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
		},
		{
			name: "explicit_api_version_beats_google_base_url_suffix",
			cfg: func(string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendGeminiAPI,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL:    "https://generativelanguage.googleapis.com/v1alpha",
						APIVersion: "v1beta",
					},
				}
			},
			wantAPIVersion: "v1beta",
			wantBaseURL:    "https://generativelanguage.googleapis.com/v1alpha",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearLiveTestEnv(t)
			wsURL, handshakes := startLiveHandshakeServer(t)

			llm, err := NewModel(t.Context(), "gemini-2.5-flash", tt.cfg(wsURL))
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			liveClient := llm.(*geminiModel).Client()
			if liveClient == nil {
				t.Fatal("Client() = nil, want non-nil live client")
			}
			gotCfg := liveClient.ClientConfig()
			if gotCfg.HTTPOptions.APIVersion != tt.wantAPIVersion {
				t.Errorf("Client().ClientConfig().HTTPOptions.APIVersion = %q, want %q", gotCfg.HTTPOptions.APIVersion, tt.wantAPIVersion)
			}
			if tt.wantBaseURL != "" && gotCfg.HTTPOptions.BaseURL != tt.wantBaseURL {
				t.Errorf("Client().ClientConfig().HTTPOptions.BaseURL = %q, want %q", gotCfg.HTTPOptions.BaseURL, tt.wantBaseURL)
			}
			if tt.wantPath != "" {
				if _, err := liveClient.Live.Connect(t.Context(), "gemini-2.5-flash", &genai.LiveConnectConfig{}); err == nil {
					t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
				}
				h := readLiveHandshake(t, handshakes)
				if h.path != tt.wantPath {
					t.Errorf("live handshake path = %q, want %q", h.path, tt.wantPath)
				}
			}
		})
	}
}

func TestLiveClient_UnaryGenerateContentKeepsUnaryAPIVersion(t *testing.T) {
	clearLiveTestEnv(t)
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
		Backend:    genai.BackendGeminiAPI,
		APIKey:     "fakekey",
		HTTPClient: &http.Client{Transport: transport},
		HTTPOptions: genai.HTTPOptions{
			BaseURL: wsURL,
		},
	})
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}

	callUnary := func() {
		t.Helper()
		req := &model.LLMRequest{
			Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
		}
		for resp, err := range llm.GenerateContent(t.Context(), req, false) {
			if err != nil {
				t.Fatalf("GenerateContent() error = %v", err)
			}
			if resp == nil {
				t.Fatal("GenerateContent() yielded nil response")
			}
		}
	}

	callUnary()
	if _, err := llm.(*geminiModel).Client().Live.Connect(t.Context(), "gemini-2.5-flash", &genai.LiveConnectConfig{}); err == nil {
		t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
	}
	h := readLiveHandshake(t, handshakes)
	callUnary()

	const wantUnaryPath = "/v1beta/models/gemini-2.5-flash:generateContent"
	const wantLivePath = "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent"
	if diff := cmp.Diff([]string{wantUnaryPath, wantUnaryPath}, unaryPaths); diff != "" {
		t.Errorf("unary GenerateContent paths mismatch (-want +got):\n%s", diff)
	}
	if h.path != wantLivePath {
		t.Errorf("live handshake path = %q, want %q", h.path, wantLivePath)
	}
}

func TestLiveClient_GoogleBaseURLVersionNormalization(t *testing.T) {
	tests := []struct {
		name            string
		env             map[string]string
		cfg             *genai.ClientConfig
		wantBaseURL     string
		wantAPIVersion  string
		wantUnaryURL    string
		wantUnaryAPIVer string
	}{
		{
			name: "gemini_googleapis_v1alpha",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://generativelanguage.googleapis.com/v1alpha",
				},
			},
			wantBaseURL:     "https://generativelanguage.googleapis.com/",
			wantAPIVersion:  "v1alpha",
			wantUnaryURL:    "https://generativelanguage.googleapis.com/v1alpha",
			wantUnaryAPIVer: "v1beta",
		},
		{
			name: "gemini_mtls_googleapis_v1alpha",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://generativelanguage.mtls.googleapis.com/v1alpha",
				},
			},
			wantBaseURL:     "https://generativelanguage.mtls.googleapis.com/",
			wantAPIVersion:  "v1alpha",
			wantUnaryURL:    "https://generativelanguage.mtls.googleapis.com/v1alpha",
			wantUnaryAPIVer: "v1beta",
		},
		{
			name: "gemini_googleapis_v1beta_trailing_slash",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://generativelanguage.googleapis.com/v1beta/",
				},
			},
			wantBaseURL:     "https://generativelanguage.googleapis.com/",
			wantAPIVersion:  "v1beta",
			wantUnaryURL:    "https://generativelanguage.googleapis.com/v1beta/",
			wantUnaryAPIVer: "v1beta",
		},
		{
			name: "vertex_googleapis_v1",
			cfg: &genai.ClientConfig{
				Backend:    genai.BackendVertexAI,
				Project:    "test-project",
				Location:   "us-central1",
				HTTPClient: &http.Client{},
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://us-central1-aiplatform.googleapis.com/v1",
				},
			},
			wantBaseURL:     "https://us-central1-aiplatform.googleapis.com/",
			wantAPIVersion:  "v1",
			wantUnaryURL:    "https://us-central1-aiplatform.googleapis.com/v1",
			wantUnaryAPIVer: "v1beta1",
		},
		{
			name: "non_google_host_unchanged",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://gateway.example.com/v1beta",
				},
			},
			wantBaseURL:     "https://gateway.example.com/v1beta",
			wantAPIVersion:  "v1alpha",
			wantUnaryURL:    "https://gateway.example.com/v1beta",
			wantUnaryAPIVer: "v1beta",
		},
		{
			name: "apex_googleapis_host_unchanged",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://googleapis.com/v1beta",
				},
			},
			wantBaseURL:     "https://googleapis.com/v1beta",
			wantAPIVersion:  "v1alpha",
			wantUnaryURL:    "https://googleapis.com/v1beta",
			wantUnaryAPIVer: "v1beta",
		},
		{
			name: "lookalike_host_unchanged",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://evil-googleapis.com/v1beta",
				},
			},
			wantBaseURL:     "https://evil-googleapis.com/v1beta",
			wantAPIVersion:  "v1alpha",
			wantUnaryURL:    "https://evil-googleapis.com/v1beta",
			wantUnaryAPIVer: "v1beta",
		},
		{
			name: "googleapis_with_query_unchanged",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://generativelanguage.googleapis.com/v1beta?alt=json",
				},
			},
			wantBaseURL:     "https://generativelanguage.googleapis.com/v1beta?alt=json",
			wantAPIVersion:  "v1alpha",
			wantUnaryURL:    "https://generativelanguage.googleapis.com/v1beta?alt=json",
			wantUnaryAPIVer: "v1beta",
		},
		{
			name: "googleapis_with_empty_query_unchanged",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://generativelanguage.googleapis.com/v1beta?",
				},
			},
			wantBaseURL:     "https://generativelanguage.googleapis.com/v1beta?",
			wantAPIVersion:  "v1alpha",
			wantUnaryURL:    "https://generativelanguage.googleapis.com/v1beta?",
			wantUnaryAPIVer: "v1beta",
		},
		{
			name: "googleapis_with_fragment_unchanged",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://generativelanguage.googleapis.com/v1beta#frag",
				},
			},
			wantBaseURL:     "https://generativelanguage.googleapis.com/v1beta#frag",
			wantAPIVersion:  "v1alpha",
			wantUnaryURL:    "https://generativelanguage.googleapis.com/v1beta#frag",
			wantUnaryAPIVer: "v1beta",
		},
		{
			name: "googleapis_multi_segment_path_unchanged",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://generativelanguage.googleapis.com/v1beta/extra",
				},
			},
			wantBaseURL:     "https://generativelanguage.googleapis.com/v1beta/extra",
			wantAPIVersion:  "v1alpha",
			wantUnaryURL:    "https://generativelanguage.googleapis.com/v1beta/extra",
			wantUnaryAPIVer: "v1beta",
		},
		{
			name: "googleapis_escaped_version_segment",
			cfg: &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://generativelanguage.googleapis.com/v1%61lpha",
				},
			},
			wantBaseURL:     "https://generativelanguage.googleapis.com/",
			wantAPIVersion:  "v1alpha",
			wantUnaryURL:    "https://generativelanguage.googleapis.com/v1%61lpha",
			wantUnaryAPIVer: "v1beta",
		},
		{
			name: "googleapis_env_base_url_with_nil_config",
			env: map[string]string{
				"GOOGLE_GENAI_USE_VERTEXAI": "false",
				"GOOGLE_API_KEY":            "fakekey",
				"GOOGLE_GEMINI_BASE_URL":    "https://generativelanguage.googleapis.com/v1beta",
			},
			wantBaseURL:     "https://generativelanguage.googleapis.com/",
			wantAPIVersion:  "v1beta",
			wantUnaryURL:    "https://generativelanguage.googleapis.com/v1beta",
			wantUnaryAPIVer: "v1beta",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearLiveTestEnv(t)
			for k, v := range tt.env {
				t.Setenv(k, v)
			}

			llm, err := NewModel(t.Context(), "gemini-2.5-flash", tt.cfg)
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			m := llm.(*geminiModel)
			liveClient := m.Client()
			if liveClient == nil {
				t.Fatal("Client() = nil, want non-nil live client")
			}

			liveOpts := liveClient.ClientConfig().HTTPOptions
			if liveOpts.BaseURL != tt.wantBaseURL {
				t.Errorf("live BaseURL = %q, want %q", liveOpts.BaseURL, tt.wantBaseURL)
			}
			if liveOpts.APIVersion != tt.wantAPIVersion {
				t.Errorf("live APIVersion = %q, want %q", liveOpts.APIVersion, tt.wantAPIVersion)
			}

			unaryClient, err := m.genaiClient()
			if err != nil {
				t.Fatalf("genaiClient() error = %v", err)
			}
			unaryOpts := unaryClient.ClientConfig().HTTPOptions
			if unaryOpts.BaseURL != tt.wantUnaryURL {
				t.Errorf("unary BaseURL = %q, want %q", unaryOpts.BaseURL, tt.wantUnaryURL)
			}
			if unaryOpts.APIVersion != tt.wantUnaryAPIVer {
				t.Errorf("unary APIVersion = %q, want %q", unaryOpts.APIVersion, tt.wantUnaryAPIVer)
			}
		})
	}
}

func TestLiveClient_PreservesHeadersBaseURLAndDoesNotMutateCallerConfig(t *testing.T) {
	clearLiveTestEnv(t)
	wsURL, handshakes := startLiveHandshakeServer(t)

	origHeaders := http.Header{
		"X-Key":             {"k"},
		"X-Goog-Api-Client": {"my-app/1.0"},
	}
	callerCfg := &genai.ClientConfig{
		Backend: genai.BackendGeminiAPI,
		APIKey:  "fakekey",
		HTTPOptions: genai.HTTPOptions{
			BaseURL: wsURL,
			Headers: origHeaders.Clone(),
		},
	}

	llm, err := NewModel(t.Context(), "gemini-2.5-flash", callerCfg)
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	m := llm.(*geminiModel)
	liveClient := m.Client()
	if liveClient == nil {
		t.Fatal("Client() = nil, want non-nil live client")
	}

	if _, err := liveClient.Live.Connect(t.Context(), "gemini-2.5-flash", &genai.LiveConnectConfig{}); err == nil {
		t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
	}
	h := readLiveHandshake(t, handshakes)

	wantPath := "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent"
	if h.path != wantPath {
		t.Errorf("live handshake path = %q, want %q", h.path, wantPath)
	}
	adk := version.TrackingHeader(nil)
	if got := h.headers.Values("User-Agent"); len(got) != 1 || got[0] != adk {
		t.Errorf("handshake User-Agent = %q, want [%q]", got, adk)
	}
	wantAPIClient := adk + " my-app/1.0"
	if got := h.headers.Values("X-Goog-Api-Client"); len(got) != 1 || got[0] != wantAPIClient {
		t.Errorf("handshake X-Goog-Api-Client = %q, want [%q]", got, wantAPIClient)
	}
	if got := h.headers.Values("X-Key"); len(got) != 1 || got[0] != "k" {
		t.Errorf("handshake X-Key = %q, want [\"k\"]", got)
	}

	if callerCfg.HTTPOptions.APIVersion != "" {
		t.Errorf("callerCfg.HTTPOptions.APIVersion = %q, want empty", callerCfg.HTTPOptions.APIVersion)
	}
	if callerCfg.HTTPOptions.BaseURL != wsURL {
		t.Errorf("callerCfg.HTTPOptions.BaseURL = %q, want %q", callerCfg.HTTPOptions.BaseURL, wsURL)
	}
	if diff := cmp.Diff(origHeaders, callerCfg.HTTPOptions.Headers); diff != "" {
		t.Errorf("callerCfg.HTTPOptions.Headers modified (-want +got):\n%s", diff)
	}

	liveClient.ClientConfig().HTTPOptions.Headers.Set("X-Mutated", "yes")
	unaryClient, err := m.genaiClient()
	if err != nil {
		t.Fatalf("genaiClient() error = %v", err)
	}
	if got := unaryClient.ClientConfig().HTTPOptions.Headers.Get("X-Mutated"); got != "" {
		t.Errorf("unary client headers saw live client mutation: X-Mutated = %q, want empty", got)
	}
}

func TestLiveClient_NilReceiverAndConcurrentInit(t *testing.T) {
	clearLiveTestEnv(t)
	t.Setenv("GOOGLE_API_KEY", "fakekey")

	if got := (*geminiModel)(nil).Client(); got != nil {
		t.Errorf("(*geminiModel)(nil).Client() = %v, want nil", got)
	}

	llm, err := NewModel(t.Context(), "gemini-2.5-flash", nil)
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	m := llm.(*geminiModel)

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

	if clients[0] == nil {
		t.Fatal("Client() = nil, want non-nil")
	}
	for i, c := range clients {
		if c != clients[0] {
			t.Errorf("caller %d Client() = %p, want %p", i, c, clients[0])
		}
	}
	if got := clients[0].ClientConfig().HTTPOptions.APIVersion; got != "v1alpha" {
		t.Errorf("live APIVersion = %q, want %q", got, "v1alpha")
	}

	unaryClient, err := m.genaiClient()
	if err != nil {
		t.Fatalf("genaiClient() error = %v", err)
	}
	if got := unaryClient.ClientConfig().HTTPOptions.APIVersion; got != "v1beta" {
		t.Errorf("unary APIVersion = %q, want %q", got, "v1beta")
	}
}

// TestLiveClient_IgnoresEnvAPIVersion verifies that GOOGLE_GENAI_API_VERSION
// never overrides a live WebSocket client's backend default API version.
func TestLiveClient_IgnoresEnvAPIVersion(t *testing.T) {
	tests := []struct {
		name          string
		envAPIVersion string
		cfg           func(wsURL string) *genai.ClientConfig
		wantLiveVer   string
		wantLivePath  string
	}{
		{
			name:          "gemini_api_env_v1_keeps_live_v1alpha",
			envAPIVersion: "v1",
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendGeminiAPI,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL: wsURL,
					},
				}
			},
			wantLiveVer:  "v1alpha",
			wantLivePath: "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
		},
		{
			name:          "gemini_api_env_v1alpha_keeps_live_v1alpha",
			envAPIVersion: "v1alpha",
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend: genai.BackendGeminiAPI,
					APIKey:  "fakekey",
					HTTPOptions: genai.HTTPOptions{
						BaseURL: wsURL,
					},
				}
			},
			wantLiveVer:  "v1alpha",
			wantLivePath: "/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
		},
		{
			name:          "vertex_ai_env_v1_keeps_live_v1beta1",
			envAPIVersion: "v1",
			cfg: func(wsURL string) *genai.ClientConfig {
				return &genai.ClientConfig{
					Backend:    genai.BackendVertexAI,
					Project:    "test-project",
					Location:   "us-central1",
					HTTPClient: &http.Client{},
					HTTPOptions: genai.HTTPOptions{
						BaseURL: wsURL,
					},
				}
			},
			wantLiveVer:  "v1beta1",
			wantLivePath: "/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearLiveTestEnv(t)
			t.Setenv("GOOGLE_GENAI_API_VERSION", tt.envAPIVersion)
			wsURL, handshakes := startLiveHandshakeServer(t)

			llm, err := NewModel(t.Context(), "gemini-2.5-flash", tt.cfg(wsURL))
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			m := llm.(*geminiModel)

			liveClient := m.Client()
			if liveClient == nil {
				t.Fatal("Client() = nil, want non-nil live client")
			}
			if got := liveClient.ClientConfig().HTTPOptions.APIVersion; got != tt.wantLiveVer {
				t.Errorf("live client APIVersion = %q, want %q", got, tt.wantLiveVer)
			}
			if _, err := liveClient.Live.Connect(t.Context(), "gemini-2.5-flash", &genai.LiveConnectConfig{}); err == nil {
				t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
			}
			h := readLiveHandshake(t, handshakes)
			if h.path != tt.wantLivePath {
				t.Errorf("live handshake path = %q, want %q", h.path, tt.wantLivePath)
			}
		})
	}
}
