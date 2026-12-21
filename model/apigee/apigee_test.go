// Copyright 2025 Google LLC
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

package apigee

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
)

const proxyURL = "https://test.apigee.net"

// roundTripFunc is an adapter to allow the use of ordinary functions as http.RoundTrippers.
type roundTripFunc func(req *http.Request) (*http.Response, error)

// RoundTrip executes the round trip.
func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

// newTestClient returns an *http.Client with the Transport replaced by the provided roundTripFunc.
func newTestClient(fn roundTripFunc) *http.Client {
	return &http.Client{
		Transport: fn,
	}
}

func TestNewModelWithValidModelStrings(t *testing.T) {
	validModelStrings := []string{
		"apigee/gemini-1.5-flash",
		"apigee/v1/gemini-1.5-flash",
		"apigee/vertex_ai/gemini-1.5-flash",
		"apigee/gemini/v1/gemini-1.5-flash",
		"apigee/vertex_ai/v1beta/gemini-1.5-flash",
	}
	ctx := t.Context()
	t.Setenv("GOOGLE_API_KEY", "test-key")
	for _, modelName := range validModelStrings {
		t.Run(modelName, func(t *testing.T) {
			if strings.Contains(modelName, "vertex_ai") {
				t.Setenv("GOOGLE_CLOUD_PROJECT", "test-project")
				t.Setenv("GOOGLE_CLOUD_LOCATION", "test-location")
			} else {
				if err := os.Unsetenv("GOOGLE_CLOUD_PROJECT"); err != nil {
					t.Errorf("failed to unset GOOGLE_CLOUD_PROJECT: %v", err)
				}
				if err := os.Unsetenv("GOOGLE_CLOUD_LOCATION"); err != nil {
					t.Errorf("failed to unset GOOGLE_CLOUD_LOCATION: %v", err)
				}
			}
			client := newTestClient(func(req *http.Request) (*http.Response, error) {
				// Check if the request URL is what we expect
				if req.URL.String() != "https://www.google.com" {
					t.Errorf("Unexpected URL: got %s, want https://www.google.com", req.URL.String())
					return nil, fmt.Errorf("unexpected URL: %s", req.URL.String())
				}

				// Return a mock response
				return &http.Response{
					StatusCode: http.StatusOK,
					Body:       io.NopCloser(strings.NewReader("<html><body>Mock Google</body></html>")),
					Header:     http.Header{"Content-Type": []string{"text/html"}},
				}, nil
			})

			_, err := NewModel(ctx, modelName, WithProxyURL(proxyURL), WithHTTPClient(client))
			if err != nil {
				t.Errorf("NewModel(%q) returned an unexpected error: %v", modelName, err)
			}
		})
	}
}

func TestNewModelWithInvalidModelStrings(t *testing.T) {
	invalidModelStrings := []string{
		"apigee/openai/v1/gpt",
		"apigee/",
		"apigee",
		"gemini-pro",
		"apigee/vertex_ai/v1/model/extra",
		"apigee/unknown/model",
	}
	ctx := t.Context()
	t.Setenv("GOOGLE_API_KEY", "test-key")
	for _, modelName := range invalidModelStrings {
		t.Run(modelName, func(t *testing.T) {
			_, err := NewModel(ctx, modelName, WithProxyURL(proxyURL))
			if err == nil {
				t.Errorf("NewModel(%q) did not return an error for invalid model string", modelName)
			}
		})
	}
}

func TestParseModelName(t *testing.T) {
	testCases := []struct {
		name      string
		modelName string
		vertexEnv string
		want      *modelInfo
		wantErr   bool
	}{
		{
			name:      "simple",
			modelName: "apigee/gemini-1.5-flash",
			vertexEnv: "",
			want:      &modelInfo{modelID: "gemini-1.5-flash", apiVersion: "", isVertexAI: false},
		},
		{
			name:      "simple vertex env",
			modelName: "apigee/gemini-1.5-flash",
			vertexEnv: "true",
			want:      &modelInfo{modelID: "gemini-1.5-flash", apiVersion: "", isVertexAI: true},
		},
		{
			name:      "v1",
			modelName: "apigee/v1/gemini-1.5-flash",
			vertexEnv: "",
			want:      &modelInfo{modelID: "gemini-1.5-flash", apiVersion: "v1", isVertexAI: false},
		},
		{
			name:      "vertex",
			modelName: "apigee/vertex_ai/gemini-1.5-flash",
			vertexEnv: "",
			want:      &modelInfo{modelID: "gemini-1.5-flash", apiVersion: "", isVertexAI: true},
		},
		{
			name:      "gemini v1",
			modelName: "apigee/gemini/v1/gemini-1.5-flash",
			vertexEnv: "",
			want:      &modelInfo{modelID: "gemini-1.5-flash", apiVersion: "v1", isVertexAI: false},
		},
		{
			name:      "vertex v1beta",
			modelName: "apigee/vertex_ai/v1beta/gemini-1.5-flash",
			vertexEnv: "",
			want:      &modelInfo{modelID: "gemini-1.5-flash", apiVersion: "v1beta", isVertexAI: true},
		},
		{
			name:      "invalid openai",
			modelName: "apigee/openai/v1/gpt",
			wantErr:   true,
		},
		{
			name:      "invalid trailing slash",
			modelName: "apigee/",
			wantErr:   true,
		},
		{
			name:      "invalid extra parts",
			modelName: "apigee/vertex_ai/v1/model/extra",
			wantErr:   true,
		},
		{
			name:      "invalid unknown",
			modelName: "apigee/unknown/model",
			wantErr:   true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.vertexEnv != "" {
				t.Setenv(googleGenaiUseVertexAIEnvVar, tc.vertexEnv)
			} else {
				if err := os.Unsetenv(googleGenaiUseVertexAIEnvVar); err != nil {
					t.Errorf("failed to unset %s: %v", googleGenaiUseVertexAIEnvVar, err)
				}
			}
			got, err := parseModelName(tc.modelName)
			if (err != nil) != tc.wantErr {
				t.Errorf("parseModelName(%q) error = %v, wantErr %v", tc.modelName, err, tc.wantErr)
				return
			}
			if !tc.wantErr {
				if !cmp.Equal(got, tc.want, cmp.AllowUnexported(modelInfo{})) {
					t.Errorf("parseModelName(%q) = %+v, want %+v", tc.modelName, got, tc.want)
				}
			}
		})
	}
}

func TestNewModelWithCustomHeaders(t *testing.T) {
	ctx := t.Context()
	t.Setenv("GOOGLE_API_KEY", "test-key")
	headers := http.Header{}
	headers.Set("X-Custom-Header", "custom-value")
	_, err := NewModel(ctx, "apigee/gemini-1.5-flash", WithProxyURL(proxyURL), WithCustomHeaders(headers))
	if err != nil {
		t.Fatalf("NewModel() returned an unexpected error: %v", err)
	}
}

func TestNewModelWithoutProxyURL(t *testing.T) {
	ctx := t.Context()
	t.Setenv("GOOGLE_API_KEY", "test-key")
	if err := os.Unsetenv(apigeeProxyURLEnvVar); err != nil {
		t.Errorf("failed to unset %s: %v", apigeeProxyURLEnvVar, err)
	}
	_, err := NewModel(ctx, "apigee/gemini-1.5-flash")
	if err == nil {
		t.Errorf("NewModel() did not return an error when proxy URL is not set")
	}

	t.Setenv(apigeeProxyURLEnvVar, "https://env.proxy.url")
	_, err = NewModel(ctx, "apigee/gemini-1.5-flash")
	if err != nil {
		t.Fatalf("NewModel() returned an unexpected error: %v", err)
	}
}

func TestNewModelBlankConfigTreatedAsUnset(t *testing.T) {
	tests := []struct {
		name    string
		vertex  bool
		env     map[string]string
		opts    []Option
		wantErr string
	}{
		{
			name:    "blank proxy URL env",
			env:     map[string]string{apigeeProxyURLEnvVar: "   "},
			wantErr: apigeeProxyURLEnvVar,
		},
		{
			name:    "blank proxy URL option and no env",
			env:     map[string]string{apigeeProxyURLEnvVar: ""},
			opts:    []Option{WithProxyURL("   ")},
			wantErr: apigeeProxyURLEnvVar,
		},
		{
			name:    "blank project",
			vertex:  true,
			env:     map[string]string{projectEnvVar: "  ", locationEnvVar: "us-central1"},
			opts:    []Option{WithProxyURL(proxyURL)},
			wantErr: projectEnvVar,
		},
		{
			name:    "blank location",
			vertex:  true,
			env:     map[string]string{projectEnvVar: "p", locationEnvVar: "  "},
			opts:    []Option{WithProxyURL(proxyURL)},
			wantErr: locationEnvVar,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("GOOGLE_API_KEY", "test-key")
			if tt.vertex {
				t.Setenv(googleGenaiUseVertexAIEnvVar, "true")
			}
			for k, v := range tt.env {
				t.Setenv(k, v)
			}
			_, err := NewModel(t.Context(), "apigee/gemini-1.5-flash", tt.opts...)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("NewModel() error = %v, want error mentioning %s", err, tt.wantErr)
			}
		})
	}
}

func TestNewModelBlankProxyURLOptionFallsBackToEnv(t *testing.T) {
	t.Setenv("GOOGLE_API_KEY", "test-key")
	t.Setenv(googleGenaiUseVertexAIEnvVar, "")
	t.Setenv(apigeeProxyURLEnvVar, "https://env.proxy.url")
	if _, err := NewModel(t.Context(), "apigee/gemini-1.5-flash", WithProxyURL("   ")); err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	if got := resolveProxyURL("   "); got != "https://env.proxy.url" {
		t.Errorf("resolveProxyURL(blank) = %q, want env value", got)
	}
}

func TestGenerateContentProxyURLResolution(t *testing.T) {
	const envURL = "https://env.apigee.net"
	tests := []struct {
		name    string
		opts    []Option
		wantURL string
	}{
		{
			name:    "blank option uses env URL",
			opts:    []Option{WithProxyURL("   ")},
			wantURL: envURL + "/v1/models/gemini-1.5-flash:generateContent",
		},
		{
			name:    "padded option URL is trimmed",
			opts:    []Option{WithProxyURL("  https://opt.apigee.net  ")},
			wantURL: "https://opt.apigee.net/v1/models/gemini-1.5-flash:generateContent",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("GOOGLE_API_KEY", "test-key")
			t.Setenv(googleGenaiUseVertexAIEnvVar, "")
			t.Setenv(apigeeProxyURLEnvVar, envURL)
			var gotURLs []string
			client := newTestClient(func(req *http.Request) (*http.Response, error) {
				gotURLs = append(gotURLs, req.URL.String())
				return &http.Response{
					StatusCode: http.StatusOK,
					Body:       io.NopCloser(strings.NewReader(`{"candidates":[{"content":{"role":"model","parts":[{"text":"Paris"}]},"finishReason":"STOP"}]}`)),
					Header:     http.Header{"Content-Type": []string{"application/json"}},
				}, nil
			})
			m, err := NewModel(t.Context(), "apigee/gemini/v1/gemini-1.5-flash", append(tt.opts, WithHTTPClient(client))...)
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			req := &model.LLMRequest{
				Model:    m.Name(),
				Contents: genai.Text("hi"),
			}
			for _, err := range m.GenerateContent(t.Context(), req, false) {
				if err != nil {
					t.Fatalf("GenerateContent() error = %v", err)
				}
			}
			if diff := cmp.Diff([]string{tt.wantURL}, gotURLs); diff != "" {
				t.Errorf("request URLs mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestNewModelVertexMissingProjectOrLocation(t *testing.T) {
	ctx := t.Context()
	t.Setenv("GOOGLE_API_KEY", "test-key")
	t.Setenv(googleGenaiUseVertexAIEnvVar, "true")
	if err := os.Unsetenv(projectEnvVar); err != nil {
		t.Errorf("failed to unset %s: %v", projectEnvVar, err)
	}
	if err := os.Unsetenv(locationEnvVar); err != nil {
		t.Errorf("failed to unset %s: %v", locationEnvVar, err)
	}
	_, err := NewModel(ctx, "apigee/gemini-1.5-flash", WithProxyURL(proxyURL))
	if err == nil || !strings.Contains(err.Error(), projectEnvVar) {
		t.Errorf("NewModel() with vertex enabled but no project env var should fail")
	}

	t.Setenv(projectEnvVar, "test-project")
	_, err = NewModel(ctx, "apigee/gemini-1.5-flash", WithProxyURL(proxyURL))
	if err == nil || !strings.Contains(err.Error(), locationEnvVar) {
		t.Errorf("NewModel() with vertex enabled but no location env var should fail")
	}
}

// test GenerateContent
func TestGenerateContent(t *testing.T) {
	ctx := t.Context()
	t.Setenv("GOOGLE_API_KEY", "test-key")
	t.Setenv(googleGenaiUseVertexAIEnvVar, "true")
	t.Setenv(projectEnvVar, "test-project")
	t.Setenv(locationEnvVar, "test-location")
	client := newTestClient(func(req *http.Request) (*http.Response, error) {
		// Check if the request URL is what we expect
		if req.URL.String() != "https://test.apigee.net/v1/models/gemini-1.5-flash:generateContent" && req.URL.String() != "https://test.apigee.net/v1/models/gemini-1.5-flash:streamGenerateContent?alt=sse" {
			t.Errorf("Unexpected URL: got %s, want https://test.apigee.net/v1/models/gemini-1.5-flash:generateContent or https://test.apigee.net/v1/models/gemini-1.5-flash:streamGenerateContent?alt=sse", req.URL.String())
			return nil, fmt.Errorf("unexpected URL: %s", req.URL.String())
		}

		// Return a mock response
		return &http.Response{
			StatusCode: http.StatusOK,
			Body:       io.NopCloser(strings.NewReader("{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Paris\"}]}}]}")),
			Header:     http.Header{"Content-Type": []string{"application/json"}},
		}, nil
	})
	apigeeModel, err := NewModel(ctx, "apigee/gemini/v1/gemini-1.5-flash", WithProxyURL(proxyURL), WithHTTPClient(client))
	if err != nil {
		t.Fatalf("NewModel() returned an unexpected error: %v", err)
	}
	req := &model.LLMRequest{
		Contents: genai.Text("What is the capital of France? One word."),
		Config: &genai.GenerateContentConfig{
			Temperature: new(float32),
		},
	}

	responses := apigeeModel.GenerateContent(ctx, req, false)
	for resp, err := range responses {
		if err != nil || resp.Content == nil || len(resp.Content.Parts) == 0 {
			t.Errorf("GenerateContent() returned an unexpected error or empty response: %v", err)
		}
	}
}

// TestGenerateContentWithRequestModel checks the URL a request is sent to when
// LLMRequest.Model holds the model's Name(), which is what the LLM flow sets,
// or another model, which a BeforeModelCallback may set.
func TestGenerateContentWithRequestModel(t *testing.T) {
	tests := []struct {
		name      string
		modelName string
		// requestModel is the LLMRequest.Model to send. Empty means Name().
		requestModel string
		vertexAI     bool
		wantURL      string
	}{
		{
			name:      "model_id_only",
			modelName: "apigee/gemini-2.5-flash",
			wantURL:   proxyURL + "/v1beta/models/gemini-2.5-flash:generateContent",
		},
		{
			name:      "version_and_model_id",
			modelName: "apigee/v1/gemini-2.5-flash",
			wantURL:   proxyURL + "/v1/models/gemini-2.5-flash:generateContent",
		},
		{
			name:      "gemini_provider_version_and_model_id",
			modelName: "apigee/gemini/v1/gemini-2.5-flash",
			wantURL:   proxyURL + "/v1/models/gemini-2.5-flash:generateContent",
		},
		{
			name:      "vertex_ai_provider_version_and_model_id",
			modelName: "apigee/vertex_ai/v1beta1/gemini-2.5-flash",
			vertexAI:  true,
			wantURL:   proxyURL + "/v1beta1/projects/test-project/locations/test-location/publishers/google/models/gemini-2.5-flash:generateContent",
		},
		{
			name:         "request_model_differs_from_wrapper_model",
			modelName:    "apigee/v1/gemini-2.5-flash",
			requestModel: "gemini-2.5-pro",
			wantURL:      proxyURL + "/v1/models/gemini-2.5-pro:generateContent",
		},
		{
			name:         "request_model_with_apigee_path_differs_from_wrapper_model",
			modelName:    "apigee/v1/gemini-2.5-flash",
			requestModel: "apigee/v1/gemini-2.5-pro",
			wantURL:      proxyURL + "/v1/models/gemini-2.5-pro:generateContent",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("GOOGLE_API_KEY", "test-key")
			t.Setenv(googleGenaiUseVertexAIEnvVar, "")
			if tt.vertexAI {
				t.Setenv(projectEnvVar, "test-project")
				t.Setenv(locationEnvVar, "test-location")
			}
			var gotURLs []string
			client := newTestClient(func(req *http.Request) (*http.Response, error) {
				gotURLs = append(gotURLs, req.URL.String())
				return &http.Response{
					StatusCode: http.StatusOK,
					Body:       io.NopCloser(strings.NewReader(`{"candidates":[{"content":{"role":"model","parts":[{"text":"Paris"}]},"finishReason":"STOP"}]}`)),
					Header:     http.Header{"Content-Type": []string{"application/json"}},
				}, nil
			})
			m, err := NewModel(t.Context(), tt.modelName, WithProxyURL(proxyURL), WithHTTPClient(client))
			if err != nil {
				t.Fatalf("NewModel(%q) error = %v", tt.modelName, err)
			}
			requestModel := tt.requestModel
			if requestModel == "" {
				requestModel = m.Name()
			}
			req := &model.LLMRequest{
				Model:    requestModel,
				Contents: genai.Text("What is the capital of France? One word."),
			}
			for _, err := range m.GenerateContent(t.Context(), req, false) {
				if err != nil {
					t.Fatalf("GenerateContent() error = %v", err)
				}
			}
			if diff := cmp.Diff([]string{tt.wantURL}, gotURLs); diff != "" {
				t.Errorf("request URLs mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// A proxy outside googleapis.com is not a Google API endpoint, so requests to
// it do not name the hosting runtime. adk-python's ApigeeLlm leaves the
// runtime out for every proxy. Here a proxy at an https host under
// googleapis.com would get it, because the base URL decides, as for Gemini.
func TestGenerateContentSendsNoRuntimeSuffixToProxy(t *testing.T) {
	t.Setenv("GOOGLE_API_KEY", "test-key")
	t.Setenv("K_SERVICE", "svc")
	var got []string
	client := newTestClient(func(req *http.Request) (*http.Response, error) {
		got = append(got, req.Header.Get("User-Agent"), req.Header.Get("X-Goog-Api-Client"))
		return &http.Response{
			StatusCode: http.StatusOK,
			Body:       io.NopCloser(strings.NewReader(`{"candidates":[{"content":{"parts":[{"text":"Paris"}]}}]}`)),
			Header:     http.Header{"Content-Type": []string{"application/json"}},
		}, nil
	})
	apigeeModel, err := NewModel(t.Context(), "apigee/gemini/v1/gemini-1.5-flash", WithProxyURL(proxyURL), WithHTTPClient(client))
	if err != nil {
		t.Fatalf("NewModel() returned an unexpected error: %v", err)
	}
	for _, err := range apigeeModel.GenerateContent(t.Context(), &model.LLMRequest{Contents: genai.Text("ping")}, false) {
		if err != nil {
			t.Fatalf("GenerateContent() error = %v", err)
		}
	}
	if len(got) != 2 {
		t.Fatalf("got %d header values, want those of one request", len(got))
	}
	for _, value := range got {
		adk, _, _ := strings.Cut(value, " ")
		if !strings.HasPrefix(adk, "google-adk/") || strings.Contains(adk, "+") {
			t.Errorf("tracking header = %q, want it to start with a google-adk label without a suffix", value)
		}
	}
}

func TestApigeeModel_Capabilities(t *testing.T) {
	tests := []struct {
		modelName string
		want      bool
	}{
		{modelName: "apigee/vertex_ai/gemini-2.5-flash", want: false},
		{modelName: "apigee/gemini/gemini-2.5-flash", want: false},
		{modelName: "apigee/vertex_ai/gemma-3-27b-it", want: true},
		{modelName: "apigee/gemma-3-27b-it", want: true},
	}
	for _, tt := range tests {
		t.Run(tt.modelName, func(t *testing.T) {
			t.Setenv("GOOGLE_API_KEY", "test-key")
			t.Setenv(googleGenaiUseVertexAIEnvVar, "")
			t.Setenv(projectEnvVar, "test-project")
			t.Setenv(locationEnvVar, "test-location")
			m, err := NewModel(t.Context(), tt.modelName, WithProxyURL(proxyURL), WithHTTPClient(&http.Client{}))
			if err != nil {
				t.Fatalf("NewModel(%q) error = %v", tt.modelName, err)
			}
			if got := m.Capabilities().AcceptsOutputSchemaAndTools; got != tt.want {
				t.Errorf("Capabilities().AcceptsOutputSchemaAndTools = %t, want %t", got, tt.want)
			}
		})
	}
	t.Run("nil_receiver", func(t *testing.T) {
		var nilModel *apigeeModel
		if got := nilModel.Capabilities(); got != (model.Capabilities{}) {
			t.Errorf("(*apigeeModel)(nil).Capabilities() = %+v, want zero value", got)
		}
	})
}

func TestApigeeModel_GetGoogleLLMVariant(t *testing.T) {
	tests := []struct {
		modelName   string
		useVertexAI string
		want        genai.Backend
	}{
		{modelName: "apigee/gemini/gemini-2.5-flash", want: genai.BackendGeminiAPI},
		{modelName: "apigee/vertex_ai/gemini-2.5-flash", want: genai.BackendVertexAI},
		{modelName: "apigee/gemini-2.5-flash", want: genai.BackendGeminiAPI},
		{modelName: "apigee/gemini-2.5-flash", useVertexAI: "true", want: genai.BackendVertexAI},
	}
	for _, tt := range tests {
		t.Run(tt.modelName+"_"+tt.useVertexAI, func(t *testing.T) {
			t.Setenv("GOOGLE_API_KEY", "test-key")
			t.Setenv(googleGenaiUseVertexAIEnvVar, tt.useVertexAI)
			t.Setenv(projectEnvVar, "test-project")
			t.Setenv(locationEnvVar, "test-location")
			m, err := NewModel(t.Context(), tt.modelName, WithProxyURL(proxyURL), WithHTTPClient(&http.Client{}))
			if err != nil {
				t.Fatalf("NewModel(%q) error = %v", tt.modelName, err)
			}
			if got := googlellm.GetGoogleLLMVariant(m); got != tt.want {
				t.Errorf("GetGoogleLLMVariant() = %v, want %v", got, tt.want)
			}
		})
	}
	t.Run("nil_receiver", func(t *testing.T) {
		var nilModel *apigeeModel
		if got := googlellm.GetGoogleLLMVariant(nilModel); got != genai.BackendUnspecified {
			t.Errorf("GetGoogleLLMVariant((*apigeeModel)(nil)) = %v, want %v", got, genai.BackendUnspecified)
		}
	})
}

// TestAgentRequestDisplayNames runs an agent whose user message carries an
// image with a display name. The flow removes display names for a model on
// the Gemini API, which refuses them, and keeps them for Vertex AI.
func TestAgentRequestDisplayNames(t *testing.T) {
	tests := []struct {
		modelName string
		want      bool
	}{
		{modelName: "apigee/gemini/gemini-2.5-flash", want: false},
		{modelName: "apigee/vertex_ai/gemini-2.5-flash", want: true},
	}
	for _, tt := range tests {
		t.Run(tt.modelName, func(t *testing.T) {
			t.Setenv("GOOGLE_API_KEY", "test-key")
			t.Setenv(googleGenaiUseVertexAIEnvVar, "")
			t.Setenv(projectEnvVar, "test-project")
			t.Setenv(locationEnvVar, "test-location")
			var bodies []string
			client := newTestClient(func(req *http.Request) (*http.Response, error) {
				body, err := io.ReadAll(req.Body)
				if err != nil {
					return nil, err
				}
				bodies = append(bodies, string(body))
				return &http.Response{
					StatusCode: http.StatusOK,
					Body:       io.NopCloser(strings.NewReader(`{"candidates":[{"content":{"role":"model","parts":[{"text":"a cat"}]}}]}`)),
					Header:     http.Header{"Content-Type": []string{"application/json"}},
				}, nil
			})
			m, err := NewModel(t.Context(), tt.modelName, WithProxyURL(proxyURL), WithHTTPClient(client))
			if err != nil {
				t.Fatalf("NewModel(%q) error = %v", tt.modelName, err)
			}
			a, err := llmagent.New(llmagent.Config{Name: "image_agent", Model: m})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}
			r := testutil.NewTestAgentRunner(t, a)
			msg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
				{Text: "What is in this image?"},
				{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1, 2, 3}, DisplayName: "cat.png"}},
			}}

			if _, err := testutil.CollectEvents(r.RunContentWithConfig(t, "session", msg, agent.RunConfig{})); err != nil {
				t.Fatalf("Run() error = %v", err)
			}

			if len(bodies) != 1 {
				t.Fatalf("got %d requests, want 1", len(bodies))
			}
			if got := strings.Contains(bodies[0], `"displayName":"cat.png"`); got != tt.want {
				t.Errorf("request carries the display name = %t, want %t; body: %s", got, tt.want, bodies[0])
			}
		})
	}
}

func TestGenerateContent_NilRequest(t *testing.T) {
	t.Setenv("GOOGLE_API_KEY", "test-key")
	m, err := NewModel(t.Context(), "apigee/gemini-2.5-flash", WithProxyURL(proxyURL))
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	var gotErr error
	for _, err := range m.GenerateContent(t.Context(), nil, false) {
		gotErr = err
	}
	if gotErr == nil {
		t.Fatal("GenerateContent(nil) error = nil, want non-nil")
	}
}

func TestGenerateContent_DoesNotMutateRequestModel(t *testing.T) {
	t.Setenv("GOOGLE_API_KEY", "test-key")
	var gotReqPath string
	client := newTestClient(func(req *http.Request) (*http.Response, error) {
		gotReqPath = req.URL.Path
		return &http.Response{
			StatusCode: http.StatusOK,
			Body:       io.NopCloser(strings.NewReader(`{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]}}]}`)),
			Header:     http.Header{"Content-Type": []string{"application/json"}},
		}, nil
	})
	m, err := NewModel(t.Context(), "apigee/gemini-2.5-flash", WithProxyURL(proxyURL), WithHTTPClient(client))
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}

	const origModel = "apigee/gemini-2.5-flash"
	req := &model.LLMRequest{
		Model: origModel,
		Contents: []*genai.Content{
			genai.NewContentFromText("hello", genai.RoleUser),
		},
	}
	for _, err := range m.GenerateContent(t.Context(), req, false) {
		if err != nil {
			t.Fatalf("GenerateContent() error = %v", err)
		}
	}
	if req.Model != origModel {
		t.Errorf("req.Model mutated to %q, want %q", req.Model, origModel)
	}
	if !strings.Contains(gotReqPath, "gemini-2.5-flash") || strings.Contains(gotReqPath, "apigee/") {
		t.Errorf("delegate request path = %q, want stripped model ID without apigee/", gotReqPath)
	}
}
