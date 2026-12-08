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

package googlellm_test

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/version"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestEnvAPIVersion(t *testing.T) {
	tests := []struct {
		name string
		val  string
		want string
	}{
		{name: "empty", val: "", want: ""},
		{name: "whitespace", val: "   ", want: ""},
		{name: "beta_lower", val: "beta", want: ""},
		{name: "beta_mixed_padded", val: "  BeTa\t", want: ""},
		{name: "v1alpha_trimmed", val: " v1alpha ", want: "v1alpha"},
		{name: "v1", val: "v1", want: "v1"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("GOOGLE_GENAI_API_VERSION", tc.val)
			if got := googlellm.EnvAPIVersion(); got != tc.want {
				t.Errorf("EnvAPIVersion() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestNormalizeGoogleBaseURLAndAPIVersion(t *testing.T) {
	tests := []struct {
		name    string
		rawURL  string
		wantURL string
		wantVer string
	}{
		{
			name:    "empty",
			rawURL:  "",
			wantURL: "",
			wantVer: "",
		},
		{
			name:    "invalid_url",
			rawURL:  "://bad-url",
			wantURL: "://bad-url",
			wantVer: "",
		},
		{
			name:    "gemini_v1alpha",
			rawURL:  "https://generativelanguage.googleapis.com/v1alpha",
			wantURL: "https://generativelanguage.googleapis.com/",
			wantVer: "v1alpha",
		},
		{
			name:    "gemini_v1beta_trailing_slash",
			rawURL:  "https://generativelanguage.googleapis.com/v1beta/",
			wantURL: "https://generativelanguage.googleapis.com/",
			wantVer: "v1beta",
		},
		{
			name:    "vertex_v1_uppercase_host",
			rawURL:  "https://US-CENTRAL1-AIPLATFORM.GOOGLEAPIS.COM/v1",
			wantURL: "https://US-CENTRAL1-AIPLATFORM.GOOGLEAPIS.COM/",
			wantVer: "v1",
		},
		{
			name:    "apex_googleapis_unchanged",
			rawURL:  "https://googleapis.com/v1beta",
			wantURL: "https://googleapis.com/v1beta",
			wantVer: "",
		},
		{
			name:    "non_google_host_unchanged",
			rawURL:  "https://proxy.example.test/v1alpha",
			wantURL: "https://proxy.example.test/v1alpha",
			wantVer: "",
		},
		{
			name:    "query_unchanged",
			rawURL:  "https://generativelanguage.googleapis.com/v1alpha?alt=json",
			wantURL: "https://generativelanguage.googleapis.com/v1alpha?alt=json",
			wantVer: "",
		},
		{
			name:    "empty_query_unchanged",
			rawURL:  "https://generativelanguage.googleapis.com/v1alpha?",
			wantURL: "https://generativelanguage.googleapis.com/v1alpha?",
			wantVer: "",
		},
		{
			name:    "fragment_unchanged",
			rawURL:  "https://generativelanguage.googleapis.com/v1alpha#frag",
			wantURL: "https://generativelanguage.googleapis.com/v1alpha#frag",
			wantVer: "",
		},
		{
			name:    "extra_path_segment_unchanged",
			rawURL:  "https://generativelanguage.googleapis.com/v1alpha/extra",
			wantURL: "https://generativelanguage.googleapis.com/v1alpha/extra",
			wantVer: "",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotURL, gotVer := googlellm.NormalizeGoogleBaseURLAndAPIVersion(tc.rawURL)
			if gotURL != tc.wantURL || gotVer != tc.wantVer {
				t.Errorf("NormalizeGoogleBaseURLAndAPIVersion(%q) = (%q, %q), want (%q, %q)", tc.rawURL, gotURL, gotVer, tc.wantURL, tc.wantVer)
			}
		})
	}
}

func TestCloneClientConfig(t *testing.T) {
	if got := googlellm.CloneClientConfig(nil); got != nil {
		t.Fatalf("CloneClientConfig(nil) = %v, want nil", got)
	}

	timeout := 5 * time.Second
	orig := &genai.ClientConfig{
		APIKey:     "k",
		HTTPClient: &http.Client{Timeout: time.Second},
		HTTPOptions: genai.HTTPOptions{
			Headers:   http.Header{"X-Test": {"a"}},
			Timeout:   &timeout,
			ExtraBody: map[string]any{"flag": true},
		},
	}

	cp := googlellm.CloneClientConfig(orig)
	cp.HTTPClient.Timeout = 9 * time.Second
	cp.HTTPOptions.Headers.Set("X-Test", "b")
	*cp.HTTPOptions.Timeout = 10 * time.Second
	cp.HTTPOptions.ExtraBody["flag"] = false

	if orig.HTTPClient.Timeout != time.Second {
		t.Errorf("orig.HTTPClient.Timeout mutated to %v, want 1s", orig.HTTPClient.Timeout)
	}
	if orig.HTTPOptions.Headers.Get("X-Test") != "a" {
		t.Errorf("orig.HTTPOptions.Headers mutated to %v, want a", orig.HTTPOptions.Headers)
	}
	if *orig.HTTPOptions.Timeout != 5*time.Second {
		t.Errorf("orig.HTTPOptions.Timeout mutated to %v, want 5s", *orig.HTTPOptions.Timeout)
	}
	if orig.HTTPOptions.ExtraBody["flag"] != true {
		t.Errorf("orig.HTTPOptions.ExtraBody mutated to %v, want true", orig.HTTPOptions.ExtraBody)
	}
}

func TestMergeHeadersTransport(t *testing.T) {
	t.Run("merges_tracking_headers_without_mutating_caller_request", func(t *testing.T) {
		var gotHeaders http.Header
		tr := &googlellm.MergeHeadersTransport{
			Base: roundTripFunc(func(req *http.Request) (*http.Response, error) {
				gotHeaders = req.Header.Clone()
				return &http.Response{
					StatusCode: http.StatusOK,
					Body:       io.NopCloser(strings.NewReader("")),
				}, nil
			}),
		}

		req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, "https://example.test", nil)
		if err != nil {
			t.Fatalf("NewRequestWithContext: %v", err)
		}
		req.Header.Add("X-Goog-Api-Client", "adk/1")
		req.Header.Add("X-Goog-Api-Client", "sdk/2")
		req.Header.Add("User-Agent", "ua/1")
		req.Header.Add("User-Agent", "ua/2")

		resp, err := tr.RoundTrip(req)
		if err != nil {
			t.Fatalf("RoundTrip: %v", err)
		}
		_ = resp.Body.Close()

		if diff := cmp.Diff([]string{"adk/1 sdk/2"}, gotHeaders.Values("X-Goog-Api-Client")); diff != "" {
			t.Errorf("X-Goog-Api-Client mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"ua/1 ua/2"}, gotHeaders.Values("User-Agent")); diff != "" {
			t.Errorf("User-Agent mismatch (-want +got):\n%s", diff)
		}
		if len(req.Header.Values("X-Goog-Api-Client")) != 2 {
			t.Errorf("caller request X-Goog-Api-Client mutated to %v, want 2 entries", req.Header.Values("X-Goog-Api-Client"))
		}
	})

	t.Run("nil_base_uses_default_transport", func(t *testing.T) {
		var gotUA []string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotUA = r.Header.Values("User-Agent")
			w.WriteHeader(http.StatusOK)
		}))
		defer srv.Close()

		req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, srv.URL, nil)
		if err != nil {
			t.Fatalf("NewRequestWithContext: %v", err)
		}
		req.Header.Add("User-Agent", "a/1")
		req.Header.Add("User-Agent", "b/2")

		tr := &googlellm.MergeHeadersTransport{}
		resp, err := tr.RoundTrip(req)
		if err != nil {
			t.Fatalf("RoundTrip: %v", err)
		}
		_ = resp.Body.Close()

		if diff := cmp.Diff([]string{"a/1 b/2"}, gotUA); diff != "" {
			t.Errorf("server User-Agent mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestNewGenAIClient(t *testing.T) {
	t.Run("projects_model_defaults_to_vertex_and_attaches_tracking_and_transport", func(t *testing.T) {
		t.Setenv("GOOGLE_GENAI_API_VERSION", "v1")

		origHTTP := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(""))}, nil
		})}
		origCfg := &genai.ClientConfig{
			Project:    "p",
			Location:   "us-central1",
			HTTPClient: origHTTP,
		}

		client, err := googlellm.NewGenAIClient(t.Context(), "projects/p/locations/us-central1/endpoints/e", origCfg)
		if err != nil {
			t.Fatalf("NewGenAIClient: %v", err)
		}
		cc := client.ClientConfig()
		if cc.Backend != genai.BackendVertexAI {
			t.Errorf("Backend = %v, want BackendVertexAI", cc.Backend)
		}
		if cc.HTTPOptions.APIVersion != "v1" {
			t.Errorf("APIVersion = %q, want %q", cc.HTTPOptions.APIVersion, "v1")
		}
		if !strings.Contains(cc.HTTPOptions.Headers.Get("User-Agent"), version.TrackingHeader(nil)) {
			t.Errorf("User-Agent = %q, missing tracking header", cc.HTTPOptions.Headers.Get("User-Agent"))
		}
		if _, ok := cc.HTTPClient.Transport.(*googlellm.MergeHeadersTransport); !ok {
			t.Errorf("HTTPClient.Transport = %T, want *googlellm.MergeHeadersTransport", cc.HTTPClient.Transport)
		}
		if _, ok := origHTTP.Transport.(*googlellm.MergeHeadersTransport); ok {
			t.Errorf("caller HTTPClient.Transport was mutated")
		}
	})

	t.Run("googleapis_base_url_suffix_skips_env_api_version", func(t *testing.T) {
		t.Setenv("GOOGLE_GENAI_API_VERSION", "v1")
		client, err := googlellm.NewGenAIClient(t.Context(), "gemini-2.5-flash", &genai.ClientConfig{
			APIKey:  "k",
			Backend: genai.BackendGeminiAPI,
			HTTPOptions: genai.HTTPOptions{
				BaseURL: "https://generativelanguage.googleapis.com/v1alpha",
			},
		})
		if err != nil {
			t.Fatalf("NewGenAIClient: %v", err)
		}
		if got := client.ClientConfig().HTTPOptions.APIVersion; got != "v1beta" {
			t.Errorf("APIVersion = %q, want %q", got, "v1beta")
		}
	})
}
