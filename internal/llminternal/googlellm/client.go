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

package googlellm

import (
	"context"
	"maps"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/version"
)

const apiVersionEnvVar = "GOOGLE_GENAI_API_VERSION"

var googleAPIVersionSuffixPattern = regexp.MustCompile(`^/?(v[0-9][a-z0-9.-]*)/?$`)

// EnvAPIVersion returns the trimmed GOOGLE_GENAI_API_VERSION environment
// variable, treating empty, whitespace-only, and case-insensitive "beta" values
// as unset so each backend uses its own default beta version.
func EnvAPIVersion() string {
	v := strings.TrimSpace(os.Getenv(apiVersionEnvVar))
	if v == "" || strings.EqualFold(v, "beta") {
		return ""
	}
	return v
}

// NormalizeGoogleBaseURLAndAPIVersion extracts an API version path suffix from
// a *.googleapis.com base URL when present and has no query or fragment,
// returning the normalized base URL with path "/" and the extracted version.
// Non-Google URLs, URLs with queries or fragments, and URLs without a version
// path suffix are returned unchanged with an empty version.
func NormalizeGoogleBaseURLAndAPIVersion(rawURL string) (string, string) {
	if rawURL == "" {
		return "", ""
	}
	u, err := url.Parse(rawURL)
	if err != nil {
		return rawURL, ""
	}
	if !strings.HasSuffix(strings.ToLower(u.Host), ".googleapis.com") {
		return rawURL, ""
	}
	if u.RawQuery != "" || u.ForceQuery || u.Fragment != "" {
		return rawURL, ""
	}
	matches := googleAPIVersionSuffixPattern.FindStringSubmatch(u.Path)
	if len(matches) != 2 {
		return rawURL, ""
	}
	norm := *u
	norm.Path = "/"
	norm.RawPath = ""
	return norm.String(), matches[1]
}

// CloneClientConfig returns a shallow copy of cfg with defensive copies of its
// HTTPClient struct and mutable HTTPOptions fields so callers' configs are not
// mutated during client initialization.
func CloneClientConfig(cfg *genai.ClientConfig) *genai.ClientConfig {
	if cfg == nil {
		return nil
	}
	cp := *cfg
	if cfg.HTTPClient != nil {
		hc := *cfg.HTTPClient
		cp.HTTPClient = &hc
	}
	if cfg.HTTPOptions.Headers != nil {
		cp.HTTPOptions.Headers = cfg.HTTPOptions.Headers.Clone()
	}
	if cfg.HTTPOptions.Timeout != nil {
		d := *cfg.HTTPOptions.Timeout
		cp.HTTPOptions.Timeout = &d
	}
	if cfg.HTTPOptions.ExtraBody != nil {
		cp.HTTPOptions.ExtraBody = maps.Clone(cfg.HTTPOptions.ExtraBody)
	}
	return &cp
}

// MergeHeadersTransport is an http.RoundTripper that merges multi-value
// tracking headers (x-goog-api-client and user-agent) into single
// space-delimited values on a cloned request before delegating to Base (or
// http.DefaultTransport when Base is nil).
type MergeHeadersTransport struct {
	Base http.RoundTripper
}

// RoundTrip merges multi-value tracking headers and forwards the cloned request.
func (h *MergeHeadersTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	cloned := req.Clone(req.Context())
	for _, headerName := range []string{"x-goog-api-client", "user-agent"} {
		if values := cloned.Header.Values(headerName); len(values) > 0 {
			cloned.Header.Set(headerName, strings.Join(values, " "))
		}
	}
	if h.Base == nil {
		return http.DefaultTransport.RoundTrip(cloned)
	}
	return h.Base.RoundTrip(cloned)
}

// NewGenAIClient constructs a *genai.Client for modelName and cfg (nil reads
// from the environment) without mutating cfg. It defaults Backend to
// BackendVertexAI for "projects/" model names when Backend is unspecified,
// applies GOOGLE_GENAI_API_VERSION when HTTPOptions.APIVersion is empty and
// HTTPOptions.BaseURL carries no *.googleapis.com/<version> suffix, attaches
// ADK tracking headers, and wraps the client's HTTP transport with
// [MergeHeadersTransport].
func NewGenAIClient(ctx context.Context, modelName string, cfg *genai.ClientConfig) (*genai.Client, error) {
	var cfgCopy genai.ClientConfig
	if cfg != nil {
		cfgCopy = *CloneClientConfig(cfg)
	}
	if cfgCopy.Backend == genai.BackendUnspecified && strings.HasPrefix(modelName, "projects/") {
		cfgCopy.Backend = genai.BackendVertexAI
	}
	if cfgCopy.HTTPOptions.APIVersion == "" {
		if _, baseURLVer := NormalizeGoogleBaseURLAndAPIVersion(cfgCopy.HTTPOptions.BaseURL); baseURLVer == "" {
			if envVer := EnvAPIVersion(); envVer != "" {
				cfgCopy.HTTPOptions.APIVersion = envVer
			}
		}
	}
	callerHeaders := cfgCopy.HTTPOptions.Headers
	cfgCopy.HTTPOptions.Headers = version.WithTrackingHeaders(callerHeaders, nil)

	client, err := genai.NewClient(ctx, &cfgCopy)
	if err != nil {
		return nil, err
	}
	baseURL, _ := url.Parse(client.ClientConfig().HTTPOptions.BaseURL)
	maps.Copy(cfgCopy.HTTPOptions.Headers, version.WithTrackingHeaders(callerHeaders, baseURL))
	if httpClient := client.ClientConfig().HTTPClient; httpClient != nil {
		httpClient.Transport = &MergeHeadersTransport{
			Base: httpClient.Transport,
		}
	}
	return client, nil
}
