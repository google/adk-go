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

package geminidecisions

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"cloud.google.com/go/auth"
	"cloud.google.com/go/auth/credentials"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/internal/googlemtls"
	"google.golang.org/adk/v2/internal/googlemtls/googlemtlstest"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

type errReader struct{ err error }

func (e errReader) Read([]byte) (int, error) { return 0, e.err }
func (errReader) Close() error               { return nil }

type staticTokenProvider struct {
	tok *auth.Token
	err error
}

func (s staticTokenProvider) Token(context.Context) (*auth.Token, error) {
	return s.tok, s.err
}

func unsetEnv(t *testing.T, key string) {
	t.Helper()
	t.Setenv(key, "")
	if err := os.Unsetenv(key); err != nil {
		t.Fatal(err)
	}
}

func resetSharedClient(t *testing.T) {
	t.Helper()
	reset := func() {
		sharedClientMu.Lock()
		sharedDefaultTransport = nil
		sharedDefaultClient = nil
		sharedClientMu.Unlock()
	}
	reset()
	t.Cleanup(reset)
}

func jsonResponse(status int, body string) *http.Response {
	return &http.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func sampleQuestions() map[string]classifier.Question {
	return map[string]classifier.Question{
		"dept": classifier.Choice{
			Instructions: "Pick team",
			Criteria:     map[string]any{"billing": nil, "tech": "Bugs"},
		},
		"urgent": classifier.Binary{
			Instructions: "Is it urgent?",
		},
	}
}

func TestNewValidationAndRedaction(t *testing.T) {
	t.Parallel()

	creds := auth.NewCredentials(&auth.CredentialsOptions{
		TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "tok"}},
	})

	bad := []struct {
		name string
		cfg  Config
	}{
		{name: "whitespace_model", cfg: Config{Model: "   "}},
		{name: "bad_location_slash", cfg: Config{Location: "us/east"}},
		{name: "bad_location_dot", cfg: Config{Location: "us.east"}},
		{name: "bad_api_version", cfg: Config{APIVersion: "v1/beta"}},
		{name: "bad_project_dot", cfg: Config{Project: "."}},
		{name: "bad_project_dotdot", cfg: Config{Project: ".."}},
		{name: "bad_project_slash", cfg: Config{Project: "a/b"}},
		{name: "whitespace_base_url", cfg: Config{BaseURL: "   "}},
		{name: "bad_scheme", cfg: Config{BaseURL: "ftp://example.com"}},
		{name: "empty_hostname_with_port", cfg: Config{BaseURL: "https://:443"}},
		{name: "userinfo_in_base_url", cfg: Config{BaseURL: "https://user:pass@example.com"}},
		{name: "query_in_base_url", cfg: Config{BaseURL: "https://example.com?a=1"}},
		{name: "bare_query_in_base_url", cfg: Config{BaseURL: "https://example.com?"}},
		{name: "fragment_in_base_url", cfg: Config{BaseURL: "https://example.com#frag"}},
		{name: "bare_fragment_in_base_url", cfg: Config{BaseURL: "https://example.com#"}},
		{name: "negative_timeout", cfg: Config{Timeout: -time.Second}},
		{name: "vertex_with_api_key", cfg: Config{VertexAI: new(true), APIKey: "secret"}},
		{name: "gemini_with_project", cfg: Config{VertexAI: new(false), Project: "p"}},
		{name: "gemini_with_location", cfg: Config{VertexAI: new(false), Location: "global"}},
		{name: "gemini_with_credentials", cfg: Config{VertexAI: new(false), Credentials: creds}},
	}
	for _, tc := range bad {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if _, err := New(tc.cfg); !errors.Is(err, ErrInvalidConfig) {
				t.Fatalf("New() error = %v, want ErrInvalidConfig", err)
			}
		})
	}

	// Domain-scoped project ID is accepted.
	clf, err := New(Config{
		VertexAI:    new(true),
		Project:     "example.com:my-proj_1",
		Credentials: creds,
		BaseURL:     "  https://proxy.example/base///  ",
	})
	if err != nil {
		t.Fatalf("New(valid domain project) error: %v", err)
	}
	if clf.Name() != DefaultModel {
		t.Errorf("Name() = %q, want %q", clf.Name(), DefaultModel)
	}
	if clf.baseURL != "https://proxy.example/base" {
		t.Errorf("baseURL = %q, want trimmed URL", clf.baseURL)
	}

	// Nil and zero-value Name() return "" and Classify fails.
	if got := (*Classifier)(nil).Name(); got != "" {
		t.Errorf("(*Classifier)(nil).Name() = %q, want empty", got)
	}
	if got := (&Classifier{}).Name(); got != "" {
		t.Errorf("(&Classifier{}).Name() = %q, want empty", got)
	}
	if _, err := (*Classifier)(nil).Classify(t.Context(), "hi", sampleQuestions()); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("nil Classify error = %v, want ErrInvalidConfig", err)
	}
	if _, err := (&Classifier{}).Classify(t.Context(), "hi", sampleQuestions()); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("zero Classify error = %v, want ErrInvalidConfig", err)
	}

	// Redaction in String/GoString and %+v.
	cfg := Config{APIKey: "super-secret-key", Credentials: creds, Model: "custom"}
	for _, s := range []string{cfg.String(), cfg.GoString(), fmt.Sprintf("%+v", cfg)} {
		if strings.Contains(s, "super-secret-key") || !strings.Contains(s, "[REDACTED]") || !strings.Contains(s, "[SET]") {
			t.Errorf("Config formatting leaked or missed redaction: %s", s)
		}
	}
	c2, err := New(Config{APIKey: "super-secret-key", Model: "custom"})
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{c2.String(), c2.GoString(), fmt.Sprintf("%+v", *c2), fmt.Sprintf("%#v", Classifier{})} {
		if strings.Contains(s, "super-secret-key") {
			t.Errorf("Classifier formatting leaked secret: %s", s)
		}
	}

	// VertexAI pointer is copied in New.
	vFlag := false
	c3, err := New(Config{VertexAI: &vFlag, APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	vFlag = true
	if c3.vertexAI == nil || *c3.vertexAI {
		t.Errorf("mutating caller VertexAI pointer mutated Classifier")
	}
}

func TestRequestWireEncodingAndMultimodal(t *testing.T) {
	t.Parallel()

	var gotBody []byte
	var gotReq *http.Request
	hc := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			gotReq = r.Clone(r.Context())
			var err error
			gotBody, err = io.ReadAll(r.Body)
			if err != nil {
				return nil, err
			}
			return jsonResponse(200, `{
				"answers": {
					"dept": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.9, "tech": 0.1}, "confidence": 0.8},
					"urgent": {"type": "noul", "noul": 0.004, "confidence": 0.997},
					"score": {"type": "score", "score": 1.0, "probabilities": {"0": 0.5, "1": 0.0, "2": 0.5}, "confidence": 0.0}
				},
				"usage": {"input_tokens": 10},
				"legend": "ignored",
				"extra_field": true,
				"model_version": "ignored-version"
			}`), nil
		}),
	}

	clf, err := New(Config{
		APIKey:     "  my-key  ",
		HTTPClient: hc,
	})
	if err != nil {
		t.Fatal(err)
	}

	imgBytes := []byte{1, 2, 3}
	content := &genai.Content{
		Parts: []*genai.Part{
			{Thought: true, Text: "internal reasoning", FunctionCall: &genai.FunctionCall{Name: "ignored"}},
			{Text: "hello"},
			{ThoughtSignature: []byte("sig")},
			{InlineData: &genai.Blob{Data: imgBytes, MIMEType: "IMAGE/PNG"}},
			{InlineData: &genai.Blob{Data: []byte{4}, MIMEType: "AUDIO/WAV"}},
			{InlineData: &genai.Blob{Data: []byte{5}, MIMEType: "Video/MP4"}},
			{FileData: &genai.FileData{FileURI: "gs://bucket/doc.pdf", MIMEType: "Application/PDF"}},
		},
	}

	resp, err := clf.Classify(t.Context(), content, map[string]classifier.Question{
		"dept": classifier.Choice{
			Instructions: map[string]any{"b": "<tag>", "a": 1},
			Criteria:     map[string]any{"billing": nil, "tech": "Bugs"},
		},
		"urgent": classifier.Binary{
			Instructions: "Urgent?",
			Criteria:     "",
		},
		"score": classifier.Score{
			Instructions: "Rate",
			Criteria:     []any{"low", "mid", "high"},
		},
	})
	if err != nil {
		t.Fatalf("Classify() error: %v", err)
	}
	if gotReq.URL.String() != "https://generativelanguage.googleapis.com/v1beta/decisions" {
		t.Errorf("URL = %q", gotReq.URL.String())
	}
	if gotReq.Header.Get("X-Goog-Api-Key") != "my-key" {
		t.Errorf("X-Goog-Api-Key = %q, want my-key", gotReq.Header.Get("X-Goog-Api-Key"))
	}
	if gotReq.Header.Get("Accept") != "application/json" || gotReq.Header.Get("Content-Type") != "application/json" {
		t.Errorf("headers = %v", gotReq.Header)
	}
	if !strings.Contains(gotReq.Header.Get("X-Goog-Api-Client"), "google-adk/") {
		t.Errorf("missing tracking header: %q", gotReq.Header.Get("X-Goog-Api-Client"))
	}

	var wire map[string]any
	if err := json.Unmarshal(gotBody, &wire); err != nil {
		t.Fatal(err)
	}
	if wire["model"] != "gemini-decision-2" {
		t.Errorf("model = %v", wire["model"])
	}
	qs := wire["questions"].(map[string]any)
	dept := qs["dept"].(map[string]any)
	if dept["instructions"] != `{"a":1,"b":"<tag>"}` {
		t.Errorf("dept.instructions = %q", dept["instructions"])
	}
	if diff := cmp.Diff(map[string]any{"billing": "", "tech": "Bugs"}, dept["criteria"]); diff != "" {
		t.Errorf("dept.criteria mismatch (-want +got):\n%s", diff)
	}
	urgent := qs["urgent"].(map[string]any)
	if urgent["type"] != "noul" {
		t.Errorf("urgent.type = %v", urgent["type"])
	}
	if diff := cmp.Diff(map[string]any{"true_description": ""}, urgent["criteria"]); diff != "" {
		t.Errorf("urgent.criteria mismatch (-want +got):\n%s", diff)
	}

	wantBlocks := []any{
		map[string]any{"type": "text", "text": "hello"},
		map[string]any{"type": "text", "text": ""},
		map[string]any{"type": "image", "mime_type": "image/png", "data": base64.StdEncoding.EncodeToString(imgBytes)},
		map[string]any{"type": "audio", "mime_type": "audio/wav", "data": base64.StdEncoding.EncodeToString([]byte{4})},
		map[string]any{"type": "video", "mime_type": "video/mp4", "data": base64.StdEncoding.EncodeToString([]byte{5})},
		map[string]any{"type": "document", "mime_type": "application/pdf", "uri": "gs://bucket/doc.pdf"},
	}
	if diff := cmp.Diff(wantBlocks, wire["input"]); diff != "" {
		t.Errorf("input blocks mismatch (-want +got):\n%s", diff)
	}

	if resp.ModelVersion != "" {
		t.Errorf("ModelVersion = %q, want empty", resp.ModelVersion)
	}
	sc := resp.Answers["score"].(classifier.ScoreAnswer)
	if sc.Confidence == nil || *sc.Confidence != 0.0 {
		t.Errorf("bimodal score confidence = %v, want 0.0", sc.Confidence)
	}

	// Binary with nil criteria omits criteria, and model override + unquoted string JSON.
	clf2, err := New(Config{Model: "gemini-decision-1", APIKey: "k", APIVersion: "v1alpha", HTTPClient: hc})
	if err != nil {
		t.Fatal(err)
	}
	type myStr string
	if _, err := clf2.Classify(t.Context(), myStr("plain"), map[string]classifier.Question{
		"dept":   classifier.Choice{Instructions: "i", Criteria: map[string]any{"billing": nil, "tech": nil}},
		"urgent": classifier.Binary{Instructions: "i"},
		"score":  classifier.Score{Instructions: "i", Criteria: []any{"0", "1", "2"}},
	}); err != nil {
		t.Fatal(err)
	}
	if gotReq.URL.Path != "/v1alpha/decisions" {
		t.Errorf("path = %q, want /v1alpha/decisions", gotReq.URL.Path)
	}
	var wire2 map[string]any
	_ = json.Unmarshal(gotBody, &wire2)
	if wire2["model"] != "gemini-decision-1" || wire2["input"] != "plain" {
		t.Errorf("wire2 model/input = %v / %v", wire2["model"], wire2["input"])
	}
	if _, hasCriteria := wire2["questions"].(map[string]any)["urgent"].(map[string]any)["criteria"]; hasCriteria {
		t.Errorf("Binary with nil criteria must omit criteria")
	}
}

func TestInputAndQuestionValidation(t *testing.T) {
	t.Parallel()
	clf, err := New(Config{APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := clf.Classify(t.Context(), "hi", map[string]classifier.Question{}); !errors.Is(err, classifier.ErrInvalidQuestion) {
		t.Errorf("empty questions error = %v", err)
	}
	if _, err := clf.Classify(t.Context(), "hi", map[string]classifier.Question{"q": classifier.Binary{}}); !errors.Is(err, classifier.ErrInvalidQuestion) {
		t.Errorf("missing instructions error = %v", err)
	}
	badInputs := []struct {
		name string
		in   any
	}{
		{name: "nil", in: nil},
		{name: "empty_content", in: &genai.Content{}},
		{name: "all_thought", in: &genai.Content{Parts: []*genai.Part{{Thought: true, Text: "x"}}}},
		{name: "nil_part", in: &genai.Content{Parts: []*genai.Part{nil}}},
		{name: "unsupported_part", in: &genai.Content{Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "f"}}}}},
		{name: "combined_text_and_inline", in: &genai.Content{Parts: []*genai.Part{{Text: "a", InlineData: &genai.Blob{Data: []byte{1}, MIMEType: "image/png"}}}}},
		{name: "empty_inline_data", in: &genai.Content{Parts: []*genai.Part{{InlineData: &genai.Blob{Data: []byte{}, MIMEType: "image/png"}}}}},
		{name: "inline_missing_mime", in: &genai.Content{Parts: []*genai.Part{{InlineData: &genai.Blob{Data: []byte{1}}}}}},
		{name: "empty_file_uri", in: &genai.Content{Parts: []*genai.Part{{FileData: &genai.FileData{FileURI: "", MIMEType: "application/pdf"}}}}},
		{name: "file_missing_mime", in: &genai.Content{Parts: []*genai.Part{{FileData: &genai.FileData{FileURI: "gs://b/o"}}}}},
		{name: "nested_genai_part", in: map[string]any{"p": genai.Part{Text: "x"}}},
	}
	for _, tc := range badInputs {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if _, err := clf.Classify(t.Context(), tc.in, sampleQuestions()); !errors.Is(err, classifier.ErrInvalidInput) {
				t.Errorf("Classify(%s) error = %v, want ErrInvalidInput", tc.name, err)
			}
		})
	}
}

func TestEnvPrecedenceAndVertexRouting(t *testing.T) {
	creds := auth.NewCredentials(&auth.CredentialsOptions{
		TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "vtok"}},
		ProjectIDProvider: auth.CredentialsPropertyFunc(func(context.Context) (string, error) {
			return "cred-proj", nil
		}),
		QuotaProjectIDProvider: auth.CredentialsPropertyFunc(func(context.Context) (string, error) {
			return "quota-proj", nil
		}),
	})
	okBody := `{"answers":{"urgent":{"type":"noul","noul":0.5,"confidence":0.9}}}`
	qs := map[string]classifier.Question{"urgent": classifier.Binary{Instructions: "u"}}

	t.Run("api_key_wins_over_enterprise_and_extra_envs_ignored", func(t *testing.T) {
		t.Setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
		t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
		t.Setenv("GOOGLE_API_KEY", "  env-google-key  ")
		t.Setenv("GEMINI_API_KEY", "env-gemini-key")
		t.Setenv("GOOGLE_CLOUD_PROJECT", "proj")
		t.Setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
		t.Setenv("GOOGLE_CLOUD_REGION", "europe-west1")
		t.Setenv("GOOGLE_GENAI_API_VERSION", "v99")
		t.Setenv("GOOGLE_GEMINI_BASE_URL", "https://evil.example")
		t.Setenv("GOOGLE_VERTEX_BASE_URL", "https://evil.example")

		var gotReq *http.Request
		clf, err := New(Config{HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			gotReq = r
			return jsonResponse(200, okBody), nil
		})}})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := clf.Classify(t.Context(), "hi", qs); err != nil {
			t.Fatalf("Classify() error: %v", err)
		}
		if gotReq.URL.String() != "https://generativelanguage.googleapis.com/v1beta/decisions" {
			t.Errorf("URL = %q", gotReq.URL.String())
		}
		if gotReq.Header.Get("X-Goog-Api-Key") != "env-google-key" {
			t.Errorf("key = %q", gotReq.Header.Get("X-Goog-Api-Key"))
		}
	})

	t.Run("enterprise_empty_or_false_does_not_fall_through_to_vertexai", func(t *testing.T) {
		for _, val := range []string{"", "false", " true "} {
			t.Setenv("GOOGLE_API_KEY", "")
			t.Setenv("GEMINI_API_KEY", "")
			t.Setenv("GOOGLE_GENAI_USE_ENTERPRISE", val)
			t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
			clf, err := New(Config{})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := clf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrMissingAPIKey) {
				t.Errorf("GOOGLE_GENAI_USE_ENTERPRISE=%q: got %v, want ErrMissingAPIKey", val, err)
			}
		}

		// When GOOGLE_GENAI_USE_ENTERPRISE is unset, GOOGLE_GENAI_USE_VERTEXAI=TRUE selects Vertex AI.
		unsetEnv(t, "GOOGLE_GENAI_USE_ENTERPRISE")
		t.Setenv("GOOGLE_API_KEY", "")
		t.Setenv("GEMINI_API_KEY", "")
		t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
		t.Setenv("GOOGLE_CLOUD_PROJECT", "env-proj")
		var gotURL string
		vclf, err := New(Config{
			Credentials: creds,
			HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				gotURL = r.URL.String()
				return jsonResponse(200, okBody), nil
			})},
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := vclf.Classify(t.Context(), "hi", qs); err != nil {
			t.Fatalf("legacy vertexai env error: %v", err)
		}
		if gotURL != "https://aiplatform.googleapis.com/v1beta1/projects/env-proj/locations/global/decisions" {
			t.Errorf("legacy vertexai URL = %q", gotURL)
		}

		// GEMINI_API_KEY fallback + API-key-wins rejects Vertex-only fields when VertexAI is nil.
		t.Setenv("GEMINI_API_KEY", "  gem-key  ")
		var gotKey string
		gclf, _ := New(Config{HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			gotKey = r.Header.Get("X-Goog-Api-Key")
			return jsonResponse(200, okBody), nil
		})}})
		if _, err := gclf.Classify(t.Context(), "hi", qs); err != nil || gotKey != "gem-key" {
			t.Errorf("GEMINI_API_KEY fallback got key=%q err=%v", gotKey, err)
		}
		conflictClf, _ := New(Config{Project: "p"})
		if _, err := conflictClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("deferred exclusivity conflict got %v, want ErrInvalidConfig", err)
		}
	})

	t.Run("vertex_locations_and_ignored_location_env_and_explicit_creds_skip_project_id", func(t *testing.T) {
		t.Setenv("GOOGLE_API_KEY", "")
		t.Setenv("GEMINI_API_KEY", "")
		t.Setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
		t.Setenv("GOOGLE_CLOUD_REGION", "us-west1")
		t.Setenv("GOOGLE_CLOUD_PROJECT", "")
		t.Setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "")

		// Explicit credentials do NOT call creds.ProjectID.
		var projCalled bool
		expCreds := auth.NewCredentials(&auth.CredentialsOptions{
			TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "vtok"}},
			ProjectIDProvider: auth.CredentialsPropertyFunc(func(context.Context) (string, error) {
				projCalled = true
				return "should-not-use", nil
			}),
		})
		clfNoProj, err := New(Config{VertexAI: new(true), Credentials: expCreds})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := clfNoProj.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrInvalidConfig) {
			t.Fatalf("missing project error = %v, want ErrInvalidConfig", err)
		}
		if projCalled {
			t.Errorf("ProjectID was called for explicit Config.Credentials")
		}

		// ADC (Credentials == nil) falls back to creds.ProjectID when Project and GOOGLE_CLOUD_PROJECT are empty.
		var adcURL string
		adcClf, err := New(Config{
			VertexAI: new(true),
			HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				adcURL = r.URL.String()
				return jsonResponse(200, okBody), nil
			})},
		})
		if err != nil {
			t.Fatal(err)
		}
		adcClf.detectDefault = func(*credentials.DetectOptions) (*auth.Credentials, error) {
			return creds, nil
		}
		if _, err := adcClf.Classify(t.Context(), "hi", qs); err != nil {
			t.Fatalf("ADC ProjectID fallback error: %v", err)
		}
		if adcURL != "https://aiplatform.googleapis.com/v1beta1/projects/cred-proj/locations/global/decisions" {
			t.Errorf("ADC URL = %q", adcURL)
		}

		for _, tc := range []struct {
			loc  string
			want string
		}{
			{loc: "", want: "https://aiplatform.googleapis.com/v1beta1/projects/my-p/locations/global/decisions"},
			{loc: "global", want: "https://aiplatform.googleapis.com/v1beta1/projects/my-p/locations/global/decisions"},
			{loc: "us", want: "https://aiplatform.us.rep.googleapis.com/v1beta1/projects/my-p/locations/us/decisions"},
			{loc: "eu", want: "https://aiplatform.eu.rep.googleapis.com/v1beta1/projects/my-p/locations/eu/decisions"},
		} {
			var gotReq *http.Request
			clf, err := New(Config{
				VertexAI:    new(true),
				Project:     "my-p",
				Location:    tc.loc,
				Credentials: creds,
				HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
					gotReq = r
					return jsonResponse(200, okBody), nil
				})},
			})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := clf.Classify(t.Context(), "hi", qs); err != nil {
				t.Fatalf("loc=%q error: %v", tc.loc, err)
			}
			if gotReq.URL.String() != tc.want {
				t.Errorf("loc=%q URL = %q, want %q", tc.loc, gotReq.URL.String(), tc.want)
			}
			if gotReq.Header.Get("Authorization") != "Bearer vtok" {
				t.Errorf("Authorization = %q", gotReq.Header.Get("Authorization"))
			}
			if gotReq.Header.Get("X-Goog-User-Project") != "quota-proj" {
				t.Errorf("X-Goog-User-Project = %q", gotReq.Header.Get("X-Goog-User-Project"))
			}
		}
	})
}

func TestRefusalsErrorsAndResponseValidation(t *testing.T) {
	t.Parallel()
	qs := sampleQuestions()

	// All 7 blocked HTTP 400 codes return RefusalAnswer for every question.
	for code := range blockedCodes {
		clf, _ := New(Config{
			APIKey: "k",
			HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				return jsonResponse(400, fmt.Sprintf(`{"error":{"code":%q,"message":"blocked"}}`, code)), nil
			})},
		})
		resp, err := clf.Classify(t.Context(), "hi", qs)
		if err != nil {
			t.Fatalf("code=%q unexpected error: %v", code, err)
		}
		want := map[string]classifier.Answer{"dept": classifier.RefusalAnswer{}, "urgent": classifier.RefusalAnswer{}}
		if diff := cmp.Diff(want, resp.Answers); diff != "" {
			t.Errorf("code=%q mismatch (-want +got):\n%s", code, diff)
		}
	}

	// Non-blocked HTTP 400 (string code, numeric Vertex code, bad body) and read error.
	t.Run("http_400_non_blocked_and_read_error", func(t *testing.T) {
		t.Parallel()
		clf, _ := New(Config{
			APIKey: "k",
			HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				r := jsonResponse(400, `{"error":{"code":"invalid_argument","message":"secret-body"}}`)
				r.Header.Set("X-Goog-Request-Id", "req-123")
				return r, nil
			})},
		})
		_, err := clf.Classify(t.Context(), "hi", qs)
		apiErr, ok := errors.AsType[*APIError](err)
		if !ok || !errors.Is(err, ErrBadRequest) || apiErr.ErrorCode != "invalid_argument" || apiErr.RequestID != "req-123" {
			t.Fatalf("err = %v, apiErr = %+v", err, apiErr)
		}
		if strings.Contains(err.Error(), "secret-body") {
			t.Errorf("leaked body: %v", err)
		}

		// Numeric Vertex 400 code leaves ErrorCode empty.
		clfNum, _ := New(Config{
			APIKey: "k",
			HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				return jsonResponse(400, `{"error":{"code":400}}`), nil
			})},
		})
		_, err = clfNum.Classify(t.Context(), "hi", qs)
		apiErr, _ = errors.AsType[*APIError](err)
		if apiErr == nil || apiErr.ErrorCode != "" {
			t.Errorf("numeric code apiErr = %+v", apiErr)
		}

		// 400 body read error returns sanitized transport error.
		clfRead, _ := New(Config{
			APIKey: "k",
			HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				return &http.Response{StatusCode: 400, Header: http.Header{}, Body: errReader{err: io.ErrUnexpectedEOF}}, nil
			})},
		})
		if _, err := clfRead.Classify(t.Context(), "hi", qs); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Errorf("400 read error = %v, want io.ErrUnexpectedEOF", err)
		}
	})

	// 401/403/429/500 status mapping and X-Request-Id precedence over X-Goog-Request-Id.
	for _, tc := range []struct {
		status int
		want   error
	}{
		{401, ErrAuthentication},
		{403, ErrAuthentication},
		{429, ErrRateLimited},
		{500, ErrAPIStatus},
	} {
		clf, _ := New(Config{
			APIKey: "k",
			HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				r := jsonResponse(tc.status, "secret")
				r.Header.Set("X-Request-Id", "primary-id")
				r.Header.Set("X-Goog-Request-Id", "fallback-id")
				return r, nil
			})},
		})
		_, err := clf.Classify(t.Context(), "hi", qs)
		apiErr, _ := errors.AsType[*APIError](err)
		if !errors.Is(err, tc.want) || apiErr == nil || apiErr.RequestID != "primary-id" || apiErr.ErrorCode != "" {
			t.Errorf("status=%d err=%v apiErr=%+v", tc.status, err, apiErr)
		}
	}

	// prompt_feedback / promptFeedback variants (checked before answers).
	t.Run("prompt_feedback_variants", func(t *testing.T) {
		t.Parallel()
		for _, body := range []string{
			`{"prompt_feedback":{"block_reason":"SAFETY"}}`,
			`{"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"}}`,
			`{"prompt_feedback":null,"promptFeedback":{"blockReason":"SAFETY"}}`,
			`{"prompt_feedback":{"block_reason":"","blockReason":"BLOCKLIST"}}`,
		} {
			resp, err := parseResponse([]byte(body), []string{"urgent"}, map[string]classifier.Question{"urgent": classifier.Binary{Instructions: "u"}})
			if err != nil {
				t.Fatalf("body=%s error: %v", body, err)
			}
			if _, ok := resp.Answers["urgent"].(classifier.RefusalAnswer); !ok {
				t.Errorf("body=%s got %T, want RefusalAnswer", body, resp.Answers["urgent"])
			}
		}
		// BLOCK_REASON_UNSPECIFIED is non-blocked.
		body := `{"prompt_feedback":{"block_reason":"block_reason_unspecified"},"answers":{"urgent":{"type":"noul","noul":0.0,"confidence":1.0}}}`
		resp, err := parseResponse([]byte(body), []string{"urgent"}, map[string]classifier.Question{"urgent": classifier.Binary{Instructions: "u"}})
		if err != nil {
			t.Fatalf("unspecified error: %v", err)
		}
		if ba := resp.Answers["urgent"].(classifier.BinaryAnswer); ba.Probability != 0.0 || *ba.Confidence != 1.0 {
			t.Errorf("got %+v", ba)
		}
		// Non-object prompt_feedback or non-string block_reason -> ErrMalformedResponse.
		for _, bad := range []string{
			`{"prompt_feedback":"bad"}`,
			`{"prompt_feedback":{"block_reason":123}}`,
			`{"prompt_feedback":{"block_reason":null,"blockReason":true}}`,
		} {
			if _, err := parseResponse([]byte(bad), []string{"urgent"}, map[string]classifier.Question{"urgent": classifier.Binary{Instructions: "u"}}); !errors.Is(err, ErrMalformedResponse) {
				t.Errorf("bad=%s error=%v, want ErrMalformedResponse", bad, err)
			}
		}
	})

	// Numeric bounds, clamp, 1e-400 underflow, "01" score key, missing confidence, >16 MiB.
	t.Run("malformed_and_edge_numbers", func(t *testing.T) {
		t.Parallel()
		for _, val := range []float64{0.0, 0.004, 0.997, 1.0} {
			b := fmt.Sprintf(`{"answers":{"u":{"type":"noul","noul":%v,"confidence":0.5}}}`, val)
			resp, err := parseResponse([]byte(b), []string{"u"}, map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}})
			if err != nil || resp.Answers["u"].(classifier.BinaryAnswer).Probability != val {
				t.Errorf("noul=%v got %v, %v", val, resp, err)
			}
		}
		// Clamp within 1e-6.
		resp, err := parseResponse([]byte(`{"answers":{"u":{"type":"noul","noul":-0.0000005,"confidence":1.0000005}}}`), []string{"u"}, map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}})
		if err != nil {
			t.Fatal(err)
		}
		ba := resp.Answers["u"].(classifier.BinaryAnswer)
		if ba.Probability != 0.0 || *ba.Confidence != 1.0 {
			t.Errorf("clamp got %v, %v", ba.Probability, *ba.Confidence)
		}
		// Exact zero literals with exponents remain accepted.
		for _, lit := range []string{"0", "0.0", "-0.0", "0e-400"} {
			b := fmt.Sprintf(`{"answers":{"u":{"type":"noul","noul":%s,"confidence":0.5}}}`, lit)
			r, err := parseResponse([]byte(b), []string{"u"}, map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}})
			if err != nil || r.Answers["u"].(classifier.BinaryAnswer).Probability != 0.0 {
				t.Errorf("zero literal %s got %v, %v", lit, r, err)
			}
		}

		for _, bad := range []string{
			`{"answers":{"u":{"type":"noul","noul":1e-400,"confidence":0.5}}}`,
			`{"answers":{"u":{"type":"noul","noul":1e400,"confidence":0.5}}}`,
			`{"answers":{"u":{"type":"noul","noul":0.5}}}`,
			`{"answers":{"u":{"type":"noul","noul":"0.5","confidence":0.5}}}`,
			`{"answers":{"u":{"type":"noul","noul":1.01,"confidence":0.5}}}`,
			`{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}{}`,
			`[]`,
		} {
			_, err := parseResponse([]byte(bad), []string{"u"}, map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}})
			if !errors.Is(err, ErrMalformedResponse) {
				t.Errorf("bad=%s err=%v, want ErrMalformedResponse", bad, err)
			}
			if _, ok := errors.AsType[*json.SyntaxError](err); ok {
				t.Errorf("must not wrap json.SyntaxError")
			}
		}

		// Non-canonical "01" score key rejected.
		scoreQ := map[string]classifier.Question{"s": classifier.Score{Instructions: "r", Criteria: []any{"a", "b"}}}
		if _, err := parseResponse([]byte(`{"answers":{"s":{"type":"score","score":0,"probabilities":{"0":0.5,"01":0.5},"confidence":0.5}}}`), []string{"s"}, scoreQ); !errors.Is(err, ErrMalformedResponse) {
			t.Errorf("non-canonical score key err = %v", err)
		}

		// >16 MiB response rejected.
		clfBig, _ := New(Config{
			APIKey: "k",
			HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode: 200,
					Header:     http.Header{},
					Body:       io.NopCloser(bytes.NewReader(make([]byte, maxResponseBytes+1))),
				}, nil
			})},
		})
		if _, err := clfBig.Classify(t.Context(), "hi", map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}); !errors.Is(err, ErrMalformedResponse) {
			t.Errorf(">16MiB err = %v, want ErrMalformedResponse", err)
		}
	})
}

func TestRedirectsAndTimeouts(t *testing.T) {
	t.Parallel()
	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}

	// 307 redirect is refused even when caller supplies an HTTPClient with a permissive CheckRedirect.
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if hits.Add(1) == 1 {
			http.Redirect(w, r, "/other", http.StatusTemporaryRedirect)
			return
		}
		w.WriteHeader(200)
	}))
	t.Cleanup(srv.Close)

	callerClient := &http.Client{
		CheckRedirect: func(*http.Request, []*http.Request) error { return nil },
	}
	clf, _ := New(Config{APIKey: "k", BaseURL: srv.URL, HTTPClient: callerClient})
	_, err := clf.Classify(t.Context(), "hi", qs)
	apiErr, _ := errors.AsType[*APIError](err)
	if !errors.Is(err, ErrAPIStatus) || apiErr == nil || apiErr.StatusCode != 307 || hits.Load() != 1 {
		t.Fatalf("redirect err=%v apiErr=%+v hits=%d", err, apiErr, hits.Load())
	}

	// Lifted HTTPClient.Timeout vs no extra timeout when both Timeout and HTTPClient.Timeout are 0.
	var sawDeadline bool
	cNoTimeout := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		_, sawDeadline = r.Context().Deadline()
		return jsonResponse(200, `{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}`), nil
	})}
	clfNone, _ := New(Config{APIKey: "k", HTTPClient: cNoTimeout})
	if _, err := clfNone.Classify(context.Background(), "hi", qs); err != nil {
		t.Fatal(err)
	}
	if sawDeadline {
		t.Errorf("expected no deadline when both Config.Timeout and HTTPClient.Timeout are 0")
	}

	cWithTimeout := &http.Client{
		Timeout: 250 * time.Millisecond,
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			_, sawDeadline = r.Context().Deadline()
			return jsonResponse(200, `{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}`), nil
		}),
	}
	clfLift, _ := New(Config{APIKey: "k", HTTPClient: cWithTimeout})
	if _, err := clfLift.Classify(context.Background(), "hi", qs); err != nil {
		t.Fatal(err)
	}
	if !sawDeadline || cWithTimeout.Timeout != 250*time.Millisecond {
		t.Errorf("sawDeadline=%v client.Timeout=%v", sawDeadline, cWithTimeout.Timeout)
	}

	// Config.Timeout overrides HTTPClient.Timeout without mutating caller client.
	var overrideDeadline time.Time
	cShort := &http.Client{
		Timeout: 10 * time.Millisecond,
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			overrideDeadline, _ = r.Context().Deadline()
			return jsonResponse(200, `{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}`), nil
		}),
	}
	clfOverride, _ := New(Config{APIKey: "k", Timeout: 5 * time.Second, HTTPClient: cShort})
	if _, err := clfOverride.Classify(context.Background(), "hi", qs); err != nil {
		t.Fatal(err)
	}
	if time.Until(overrideDeadline) < 2*time.Second || cShort.Timeout != 10*time.Millisecond {
		t.Errorf("override remaining=%v cShort.Timeout=%v", time.Until(overrideDeadline), cShort.Timeout)
	}
}

func TestLazyADCAndSanitizeAuthError(t *testing.T) {
	t.Parallel()
	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}

	// Non-googleapis.com blocks ADC before DetectDefault runs.
	var detectCalls atomic.Int32
	clfNonGoogle, _ := New(Config{VertexAI: new(true), Project: "p", BaseURL: "https://proxy.example"})
	clfNonGoogle.detectDefault = func(*credentials.DetectOptions) (*auth.Credentials, error) {
		detectCalls.Add(1)
		return nil, errors.New("should not run")
	}
	if _, err := clfNonGoogle.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrInvalidConfig) || detectCalls.Load() != 0 {
		t.Fatalf("non-google ADC err=%v calls=%d", err, detectCalls.Load())
	}
	// Leading-dot .googleapis.com is also rejected as non-Google.
	if isGoogleAPIBaseURL("https://.googleapis.com") || isGoogleAPIBaseURL("https://a..googleapis.com") {
		t.Errorf("isGoogleAPIBaseURL accepted malformed leading/double dot host")
	}

	// Cancel during lookup, then error, then panic (static message), then success cached + DiscardHandler + refuseRedirect.
	started := make(chan struct{})
	release := make(chan struct{})
	var attempt atomic.Int32
	clf, _ := New(Config{
		VertexAI: new(true),
		Project:  "p",
		HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return jsonResponse(200, `{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}`), nil
		})},
	})
	clf.detectDefault = func(opts *credentials.DetectOptions) (*auth.Credentials, error) {
		if opts.Logger == nil || opts.Logger.Enabled(context.Background(), -100) {
			return nil, errors.New("expected DiscardHandler logger")
		}
		if opts.Client == nil || opts.Client.CheckRedirect == nil {
			return nil, errors.New("expected adcHTTPClient with CheckRedirect")
		}
		if err := opts.Client.CheckRedirect(nil, nil); !errors.Is(err, http.ErrUseLastResponse) {
			return nil, errors.New("expected adcHTTPClient to refuse redirects")
		}
		switch attempt.Add(1) {
		case 1:
			close(started)
			<-release
			return nil, errors.New("transient secret-adc-error")
		case 2:
			panic("secret-panic-value")
		default:
			return auth.NewCredentials(&auth.CredentialsOptions{
				TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "cached-tok"}},
			}), nil
		}
	}

	cctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		_, err := clf.Classify(cctx, "hi", qs)
		done <- err
	}()
	<-started
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel err = %v, want context.Canceled", err)
	}
	close(release)
	// Wait briefly until in-flight lookup clears.
	for range 50 {
		clf.adc.mu.Lock()
		busy := clf.adc.call != nil
		clf.adc.mu.Unlock()
		if !busy {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}

	// Attempt 2: panic returns static message without secret.
	_, err := clf.Classify(t.Context(), "hi", qs)
	if !errors.Is(err, ErrCredentials) || strings.Contains(err.Error(), "secret-panic-value") {
		t.Fatalf("panic err = %v", err)
	}

	// Attempt 3+: succeeds and caches across concurrent calls while formatting %+v.
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for range 8 {
		wg.Go(func() {
			_ = fmt.Sprintf("%+v", *clf)
			if _, err := clf.Classify(t.Context(), "hi", qs); err != nil {
				errs <- err
			}
		})
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Errorf("concurrent Classify error: %v", e)
	}
	if attempt.Load() != 3 {
		t.Errorf("detectDefault calls = %d, want 3", attempt.Load())
	}

	// sanitizeAuthError drops *auth.Error raw body, handles oversized/non-JSON body, nil *auth.Error, and *url.Error.
	ae := &auth.Error{
		Response: &http.Response{StatusCode: 400},
		Body:     []byte(`{"error":"invalid_grant","error_description":"raw-secret-token"}`),
	}
	serr := sanitizeAuthError(context.Background(), ae)
	if !errors.Is(serr, ErrCredentials) || !strings.Contains(serr.Error(), "invalid_grant") || strings.Contains(serr.Error(), "raw-secret-token") {
		t.Errorf("sanitizeAuthError(*auth.Error) = %v", serr)
	}
	aeBig := &auth.Error{
		Response: &http.Response{StatusCode: 500},
		Body:     append([]byte(`{"error":"invalid_grant","pad":"`), append(bytes.Repeat([]byte("a"), maxErrorBytes), []byte(`"}`)...)...),
	}
	if s := sanitizeAuthError(context.Background(), aeBig); strings.Contains(s.Error(), "invalid_grant") || strings.Contains(s.Error(), "aaaa") {
		t.Errorf("oversized body decoded or leaked: %v", s)
	}
	aeNonJSON := &auth.Error{Body: []byte("<html>raw-secret-html</html>")}
	if s := sanitizeAuthError(context.Background(), aeNonJSON); !errors.Is(s, ErrCredentials) || strings.Contains(s.Error(), "raw-secret-html") {
		t.Errorf("non-JSON body leaked: %v", s)
	}
	uErr := &url.Error{Op: "Post", URL: "https://oauth2.googleapis.com/token?secret=1", Err: errors.New("dial failed")}
	if s := sanitizeAuthError(context.Background(), uErr); !errors.Is(s, ErrCredentials) || strings.Contains(s.Error(), "secret=1") {
		t.Errorf("url.Error leaked query: %v", s)
	}
	if s := sanitizeAuthError(context.Background(), errors.New("raw-subpkg-body")); !errors.Is(s, ErrCredentials) || strings.Contains(s.Error(), "raw-subpkg-body") {
		t.Errorf("plain subpackage error leaked: %v", s)
	}
	if s := sanitizeAuthError(context.Background(), fmt.Errorf("wrap: %w", (*auth.Error)(nil))); !errors.Is(s, ErrCredentials) {
		t.Errorf("typed-nil *auth.Error = %v, want ErrCredentials", s)
	}

	// Empty access token returns ErrCredentials.
	emptyTokClf, _ := New(Config{
		VertexAI: new(true),
		Project:  "p",
		Credentials: auth.NewCredentials(&auth.CredentialsOptions{
			TokenProvider: staticTokenProvider{tok: &auth.Token{Value: ""}},
		}),
	})
	if _, err := emptyTokClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrCredentials) {
		t.Errorf("empty token err = %v, want ErrCredentials", err)
	}

	// ADC with Config.HTTPClient == nil wires default transport into adcHTTPClient.
	var sawADCHTTPTransport bool
	adcDefaultClf, _ := New(Config{VertexAI: new(true)})
	adcDefaultClf.detectDefault = func(opts *credentials.DetectOptions) (*auth.Credentials, error) {
		sawADCHTTPTransport = opts.Client != nil && opts.Client.Transport != nil
		return nil, errors.New("stop after inspect")
	}
	if _, err := adcDefaultClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrCredentials) || !sawADCHTTPTransport {
		t.Errorf("adcDefaultClf err=%v sawTransport=%v", err, sawADCHTTPTransport)
	}
}

func TestMTLSAndTrackingRuntimeTag(t *testing.T) {
	resetSharedClient(t)
	t.Setenv("K_SERVICE", "my-svc")
	t.Setenv("GOOGLE_API_USE_MTLS_ENDPOINT", "")

	srv := googlemtlstest.NewServer(t)
	t.Cleanup(googlemtls.SetTestHooks(func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
		return srv.Provider, nil
	}, srv.Configure))
	srv.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		srv.Requests <- googlemtlstest.Request{
			Host:       r.Host,
			ServerName: r.TLS.ServerName,
			PeerCerts:  len(r.TLS.PeerCertificates),
		}
		if !strings.Contains(r.Header.Get("X-Goog-Api-Client"), "+cloud_run") {
			w.WriteHeader(500)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}`))
	})

	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}
	clf, err := New(Config{APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := clf.Classify(t.Context(), "hi", qs); err != nil {
		t.Fatalf("mTLS Gemini Classify error: %v", err)
	}
	got := <-srv.Requests
	if got.Host != "generativelanguage.mtls.googleapis.com" || got.PeerCerts != 1 {
		t.Errorf("mTLS request = %+v, want generativelanguage.mtls.googleapis.com with 1 peer cert", got)
	}

	// us/eu stay on rep hosts (no .mtls. rewrite).
	for _, loc := range []string{"us", "eu"} {
		resetSharedClient(t)
		t.Cleanup(googlemtls.SetTestHooks(func() (func(*tls.CertificateRequestInfo) (*tls.Certificate, error), error) {
			return srv.Provider, nil
		}, func(tr *http.Transport) {
			srv.Configure(tr)
			tr.TLSClientConfig.ServerName = "aiplatform.googleapis.com"
		}))
		creds := auth.NewCredentials(&auth.CredentialsOptions{
			TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "vtok"}},
		})
		vclf, _ := New(Config{VertexAI: new(true), Project: "p", Location: loc, Credentials: creds})
		if _, err := vclf.Classify(t.Context(), "hi", qs); err != nil {
			t.Fatalf("loc=%s error: %v", loc, err)
		}
		vgot := <-srv.Requests
		wantHost := "aiplatform." + loc + ".rep.googleapis.com"
		if vgot.Host != wantHost {
			t.Errorf("loc=%s host = %q, want %q", loc, vgot.Host, wantHost)
		}
	}

	// Runtime tag omitted on non-Google proxy and on malformed https://.googleapis.com.
	for _, base := range []string{"https://proxy.example", "https://.googleapis.com"} {
		var hdr string
		pclf, _ := New(Config{
			APIKey:  "k",
			BaseURL: base,
			HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				hdr = r.Header.Get("X-Goog-Api-Client")
				return jsonResponse(200, `{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}`), nil
			})},
		})
		if _, err := pclf.Classify(t.Context(), "hi", qs); err != nil {
			t.Fatalf("base=%s error: %v", base, err)
		}
		if strings.Contains(hdr, "+cloud_run") {
			t.Errorf("base=%s unexpectedly included runtime tag in %q", base, hdr)
		}
	}

	// GOOGLE_API_USE_MTLS_ENDPOINT=never keeps the plain host even with a client cert.
	resetSharedClient(t)
	t.Setenv("GOOGLE_API_USE_MTLS_ENDPOINT", "never")
	srv.Install(t)
	neverClf, err := New(Config{APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := neverClf.Classify(t.Context(), "hi", qs); err != nil {
		t.Fatalf("mTLS never Classify error: %v", err)
	}
	neverGot := <-srv.Requests
	if neverGot.Host != "generativelanguage.googleapis.com" {
		t.Errorf("GOOGLE_API_USE_MTLS_ENDPOINT=never host = %q, want generativelanguage.googleapis.com", neverGot.Host)
	}
}

func TestPointerQuestionsContentValueAndValidationEdges(t *testing.T) {
	t.Parallel()

	var gotBody []byte
	clf, err := New(Config{
		APIKey: "k",
		HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			var readErr error
			gotBody, readErr = io.ReadAll(r.Body)
			if readErr != nil {
				return nil, readErr
			}
			return jsonResponse(200, `{
				"answers": {
					"c": {"type": "choice", "choice": "a", "probabilities": {"a": 0.7, "b": 0.3}, "confidence": 0.7},
					"b": {"type": "noul", "noul": 0.6, "confidence": 0.8},
					"s": {"type": "score", "score": 0.5, "probabilities": {"0": 0.5, "1": 0.5}, "confidence": 0.5}
				}
			}`), nil
		})},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Pointer questions and genai.Content passed by value.
	resp, err := clf.Classify(t.Context(), genai.Content{
		Parts: []*genai.Part{{Text: "value-content"}},
	}, map[string]classifier.Question{
		"c": &classifier.Choice{Instructions: "pick", Criteria: map[string]any{"a": "A", "b": "B"}},
		"b": &classifier.Binary{Instructions: "flag"},
		"s": &classifier.Score{Instructions: "rate", Criteria: []any{"low", "high"}},
	})
	if err != nil {
		t.Fatalf("Classify(pointer questions) error: %v", err)
	}
	if got := resp.Answers["c"].(classifier.ChoiceAnswer).Choice; got != "a" {
		t.Errorf("choice = %q, want a", got)
	}
	if !strings.Contains(string(gotBody), `"value-content"`) {
		t.Errorf("request body missing value content: %s", gotBody)
	}

	// Invalid questions: typed-nil, missing instructions on Choice/Score.
	badQuestions := []struct {
		name string
		q    classifier.Question
	}{
		{name: "typed_nil_choice", q: (*classifier.Choice)(nil)},
		{name: "choice_missing_instructions", q: classifier.Choice{Criteria: map[string]any{"a": "A", "b": "B"}}},
		{name: "score_missing_instructions", q: classifier.Score{Criteria: []any{"low", "high"}}},
	}
	for _, tc := range badQuestions {
		if _, err := clf.Classify(t.Context(), "hi", map[string]classifier.Question{"q": tc.q}); !errors.Is(err, classifier.ErrInvalidQuestion) {
			t.Errorf("%s error = %v, want ErrInvalidQuestion", tc.name, err)
		}
	}

	// Part combining Text and FileData is rejected.
	combined := &genai.Content{Parts: []*genai.Part{{
		Text:     "caption",
		FileData: &genai.FileData{FileURI: "gs://bucket/doc.pdf", MIMEType: "application/pdf"},
	}}}
	if _, err := clf.Classify(t.Context(), combined, sampleQuestions()); !errors.Is(err, classifier.ErrInvalidInput) {
		t.Errorf("combined text+fileData error = %v, want ErrInvalidInput", err)
	}

	// renderJSONContent rejects unserializable values directly.
	if _, err := renderJSONContent(make(chan int)); err == nil {
		t.Errorf("renderJSONContent(chan) = nil, want error")
	}
}

func TestParseResponseErrorBranches(t *testing.T) {
	t.Parallel()

	binQ := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}
	choiceQ := map[string]classifier.Question{"c": classifier.Choice{Instructions: "c", Criteria: map[string]any{"a": "A", "b": "B"}}}
	scoreQ := map[string]classifier.Question{"s": classifier.Score{Instructions: "s", Criteria: []any{"low", "mid", "high"}}}

	// Empty block_reason / blockReason are non-blocked.
	resp, err := parseResponse(
		[]byte(`{"prompt_feedback":{"block_reason":"","blockReason":""},"answers":{"u":{"type":"noul","noul":0.25,"confidence":0.75}}}`),
		[]string{"u"},
		binQ,
	)
	if err != nil {
		t.Fatalf("empty prompt_feedback error: %v", err)
	}
	if got := resp.Answers["u"].(classifier.BinaryAnswer).Probability; got != 0.25 {
		t.Errorf("probability = %v, want 0.25", got)
	}

	cases := []struct {
		name string
		body string
		qs   map[string]classifier.Question
		keys []string
	}{
		{name: "invalid_json", body: `{`, qs: binQ, keys: []string{"u"}},
		{name: "missing_answers", body: `{}`, qs: binQ, keys: []string{"u"}},
		{name: "non_object_answers", body: `{"answers":[]}`, qs: binQ, keys: []string{"u"}},
		{name: "missing_answer_object", body: `{"answers":{}}`, qs: binQ, keys: []string{"u"}},
		{name: "wrong_type_for_binary", body: `{"answers":{"u":{"type":"choice","confidence":0.5}}}`, qs: binQ, keys: []string{"u"}},
		{name: "wrong_type_for_choice", body: `{"answers":{"c":{"type":"noul","confidence":0.5}}}`, qs: choiceQ, keys: []string{"c"}},
		{name: "wrong_type_for_score", body: `{"answers":{"s":{"type":"choice","confidence":0.5}}}`, qs: scoreQ, keys: []string{"s"}},
		{name: "non_string_choice", body: `{"answers":{"c":{"type":"choice","choice":123,"probabilities":{"a":0.5,"b":0.5},"confidence":0.5}}}`, qs: choiceQ, keys: []string{"c"}},
		{name: "undeclared_choice", body: `{"answers":{"c":{"type":"choice","choice":"secret-label","probabilities":{"a":0.5,"b":0.5},"confidence":0.5}}}`, qs: choiceQ, keys: []string{"c"}},
		{name: "choice_probs_not_object", body: `{"answers":{"c":{"type":"choice","choice":"a","probabilities":[],"confidence":0.5}}}`, qs: choiceQ, keys: []string{"c"}},
		{name: "choice_probs_wrong_count", body: `{"answers":{"c":{"type":"choice","choice":"a","probabilities":{"a":1.0},"confidence":0.5}}}`, qs: choiceQ, keys: []string{"c"}},
		{name: "score_below_zero", body: `{"answers":{"s":{"type":"score","score":-0.1,"probabilities":{"0":0.5,"1":0.3,"2":0.2},"confidence":0.5}}}`, qs: scoreQ, keys: []string{"s"}},
		{name: "score_above_max", body: `{"answers":{"s":{"type":"score","score":2.1,"probabilities":{"0":0.5,"1":0.3,"2":0.2},"confidence":0.5}}}`, qs: scoreQ, keys: []string{"s"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := parseResponse([]byte(tc.body), tc.keys, tc.qs)
			if !errors.Is(err, ErrMalformedResponse) {
				t.Fatalf("error = %v, want ErrMalformedResponse", err)
			}
			if tc.name == "undeclared_choice" && strings.Contains(err.Error(), "secret-label") {
				t.Errorf("undeclared choice leaked in error: %v", err)
			}
		})
	}
}

func TestClassifyContextTransportAndCredentialErrors(t *testing.T) {
	t.Parallel()

	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}

	// Pre-canceled context returns context.Canceled without invoking transport.
	var called atomic.Bool
	clf, _ := New(Config{
		APIKey: "k",
		HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			called.Store(true)
			return nil, errors.New("should not run")
		})},
	})
	canceledCtx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := clf.Classify(canceledCtx, "hi", qs); !errors.Is(err, context.Canceled) || called.Load() {
		t.Fatalf("pre-canceled err=%v called=%v", err, called.Load())
	}

	// client.Do error: canceled parent returns context.Canceled; active parent sanitizes URL.
	doErrClf, _ := New(Config{
		APIKey: "k",
		HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return nil, &url.Error{Op: "Post", URL: "https://example.com?key=secret-do", Err: errors.New("dial boom")}
		})},
	})
	_, err := doErrClf.Classify(t.Context(), "hi", qs)
	if err == nil || strings.Contains(err.Error(), "secret-do") || !strings.Contains(err.Error(), "dial boom") {
		t.Errorf("client.Do sanitized err = %v", err)
	}
	doCancelCtx, doCancel := context.WithCancel(t.Context())
	doCancelClf, _ := New(Config{
		APIKey: "k",
		HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			doCancel()
			return nil, errors.New("aborted")
		})},
	})
	if _, err := doCancelClf.Classify(doCancelCtx, "hi", qs); !errors.Is(err, context.Canceled) {
		t.Errorf("client.Do canceled err = %v, want context.Canceled", err)
	}

	// HTTP 400 and HTTP 200 read errors with canceled vs active parent context.
	for _, status := range []int{400, 200} {
		rCtx, rCancel := context.WithCancel(t.Context())
		rClf, _ := New(Config{
			APIKey: "k",
			HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				rCancel()
				return &http.Response{StatusCode: status, Header: http.Header{}, Body: errReader{err: io.ErrUnexpectedEOF}}, nil
			})},
		})
		if _, err := rClf.Classify(rCtx, "hi", qs); !errors.Is(err, context.Canceled) {
			t.Errorf("status=%d canceled read err = %v, want context.Canceled", status, err)
		}
	}
	okReadClf, _ := New(Config{
		APIKey: "k",
		HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: 200, Header: http.Header{}, Body: errReader{err: io.ErrUnexpectedEOF}}, nil
		})},
	})
	if _, err := okReadClf.Classify(t.Context(), "hi", qs); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Errorf("200 read err = %v, want io.ErrUnexpectedEOF", err)
	}

	// Explicit regional Vertex location uses regional host.
	validCreds := auth.NewCredentials(&auth.CredentialsOptions{
		TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "vtok"}},
	})
	var gotRegionalURL string
	regClf, err := New(Config{
		VertexAI:    new(true),
		Project:     "my-p",
		Location:    "us-central1",
		Credentials: validCreds,
		HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			gotRegionalURL = r.URL.String()
			return jsonResponse(200, `{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}`), nil
		})},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := regClf.Classify(t.Context(), "hi", qs); err != nil {
		t.Fatalf("regional Classify error: %v", err)
	}
	wantRegional := "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/my-p/locations/us-central1/decisions"
	if gotRegionalURL != wantRegional {
		t.Errorf("regional URL = %q, want %q", gotRegionalURL, wantRegional)
	}

	// creds.Token and creds.QuotaProjectID errors.
	tokErrClf, _ := New(Config{
		VertexAI: new(true),
		Project:  "p",
		Credentials: auth.NewCredentials(&auth.CredentialsOptions{
			TokenProvider: staticTokenProvider{err: errors.New("raw-token-secret")},
		}),
	})
	if _, err := tokErrClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrCredentials) || strings.Contains(err.Error(), "raw-token-secret") {
		t.Errorf("Token error = %v, want sanitized ErrCredentials", err)
	}

	qpErrClf, _ := New(Config{
		VertexAI: new(true),
		Project:  "p",
		Credentials: auth.NewCredentials(&auth.CredentialsOptions{
			TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "vtok"}},
			QuotaProjectIDProvider: auth.CredentialsPropertyFunc(func(context.Context) (string, error) {
				return "", errors.New("raw-qp-secret")
			}),
		}),
	})
	if _, err := qpErrClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrCredentials) || strings.Contains(err.Error(), "raw-qp-secret") {
		t.Errorf("QuotaProjectID error = %v, want sanitized ErrCredentials", err)
	}

	// detectDefault returning (nil, nil) returns ErrCredentials.
	nilADCClf, _ := New(Config{VertexAI: new(true), Project: "p"})
	nilADCClf.detectDefault = func(*credentials.DetectOptions) (*auth.Credentials, error) {
		return nil, nil
	}
	if _, err := nilADCClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrCredentials) {
		t.Errorf("nil ADC error = %v, want ErrCredentials", err)
	}

	// Config.Timeout expiring while detectDefault blocks returns ErrCredentials wrapping DeadlineExceeded.
	release := make(chan struct{})
	defer close(release)
	timeoutADCClf, _ := New(Config{
		VertexAI:   new(true),
		Project:    "p",
		Timeout:    25 * time.Millisecond,
		HTTPClient: &http.Client{},
	})
	timeoutADCClf.detectDefault = func(*credentials.DetectOptions) (*auth.Credentials, error) {
		<-release
		return nil, errors.New("late")
	}
	_, err = timeoutADCClf.Classify(t.Context(), "hi", qs)
	if !errors.Is(err, ErrCredentials) || !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("ADC timeout error = %v, want ErrCredentials wrapping DeadlineExceeded", err)
	}
}

func TestVertexProjectAndQuotaProjectErrors(t *testing.T) {
	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}
	creds := auth.NewCredentials(&auth.CredentialsOptions{
		TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "vtok"}},
	})

	// ADC ProjectID error and invalid ADC ProjectID when GOOGLE_CLOUD_PROJECT is unset.
	t.Setenv("GOOGLE_CLOUD_PROJECT", "")
	projErrClf, _ := New(Config{VertexAI: new(true)})
	projErrClf.detectDefault = func(*credentials.DetectOptions) (*auth.Credentials, error) {
		return auth.NewCredentials(&auth.CredentialsOptions{
			TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "vtok"}},
			ProjectIDProvider: auth.CredentialsPropertyFunc(func(context.Context) (string, error) {
				return "", errors.New("raw-proj-secret")
			}),
		}), nil
	}
	if _, err := projErrClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrCredentials) || strings.Contains(err.Error(), "raw-proj-secret") {
		t.Errorf("ProjectID error = %v, want sanitized ErrCredentials", err)
	}

	badADCProjClf, _ := New(Config{VertexAI: new(true)})
	badADCProjClf.detectDefault = func(*credentials.DetectOptions) (*auth.Credentials, error) {
		return auth.NewCredentials(&auth.CredentialsOptions{
			TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "vtok"}},
			ProjectIDProvider: auth.CredentialsPropertyFunc(func(context.Context) (string, error) {
				return "../bad", nil
			}),
		}), nil
	}
	if _, err := badADCProjClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("invalid ADC ProjectID error = %v, want ErrInvalidConfig", err)
	}

	t.Setenv("GOOGLE_CLOUD_PROJECT", "bad/project")
	badEnvClf, _ := New(Config{VertexAI: new(true), Credentials: creds})
	if _, err := badEnvClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("invalid env project error = %v, want ErrInvalidConfig", err)
	}

	t.Setenv("GOOGLE_CLOUD_PROJECT", "good-proj")
	t.Setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "env-quota-proj")
	var gotQuota string
	okClf, _ := New(Config{
		VertexAI:    new(true),
		Credentials: creds,
		HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			gotQuota = r.Header.Get("X-Goog-User-Project")
			return jsonResponse(200, `{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}`), nil
		})},
	})
	if _, err := okClf.Classify(t.Context(), "hi", qs); err != nil {
		t.Fatalf("Classify error: %v", err)
	}
	if gotQuota != "env-quota-proj" {
		t.Errorf("X-Goog-User-Project = %q, want env-quota-proj", gotQuota)
	}
}

func TestErrorHelpersAndFormatting(t *testing.T) {
	t.Parallel()

	if (*APIError)(nil).Unwrap() != nil {
		t.Errorf("(*APIError)(nil).Unwrap() != nil")
	}
	apiErr := &APIError{StatusCode: 400, RequestID: "rid", ErrorCode: "bad_req", Err: ErrBadRequest}
	if got := apiErr.Error(); got != "geminidecisions: request failed with status 400 [request_id=rid] [code=bad_req]: bad request" {
		t.Errorf("APIError.Error() = %q", got)
	}

	if got := (Config{VertexAI: new(true)}).String(); !strings.Contains(got, "VertexAI:true") {
		t.Errorf("Config.String(true) = %q", got)
	}
	if got := (Config{VertexAI: new(false)}).String(); !strings.Contains(got, "VertexAI:false") {
		t.Errorf("Config.String(false) = %q", got)
	}

	if sanitizeHeaderID("bad id") != "" {
		t.Errorf("sanitizeHeaderID accepted space")
	}
	if sanitizeErrorCode(strings.Repeat("a", maxErrorCodeLen+1)) != "" {
		t.Errorf("sanitizeErrorCode accepted oversized code")
	}
	if sanitizeErrorCode("bad code") != "" {
		t.Errorf("sanitizeErrorCode accepted space")
	}
	if extractStringErrorCode([]byte("not-json")) != "" || extractStringErrorCode([]byte(`{}`)) != "" || extractStringErrorCode([]byte(`{"error":"str"}`)) != "" {
		t.Errorf("extractStringErrorCode accepted malformed error payload")
	}

	nilInner := sanitizeTransportError(&url.Error{Op: "Post", URL: "https://example.com?k=secret", Err: nil})
	if strings.Contains(nilInner.Error(), "secret") || !strings.Contains(nilInner.Error(), "unknown transport error") {
		t.Errorf("sanitizeTransportError(nil inner) = %v", nilInner)
	}
	noOp := sanitizeTransportError(&url.Error{Op: "", Err: errors.New("boom")})
	if noOp.Error() != "geminidecisions: transport error: boom" {
		t.Errorf("sanitizeTransportError(empty op) = %v", noOp)
	}
	if nilURL := sanitizeTransportError((*url.Error)(nil)); errors.Is(nilURL, ErrBadRequest) || !strings.Contains(nilURL.Error(), "unknown transport error") {
		t.Errorf("sanitizeTransportError(nil url.Error) = %v", nilURL)
	}
	if nilWrapped := sanitizeTransportError(fmt.Errorf("wrap: %w", (*auth.Error)(nil))); errors.Is(nilWrapped, ErrBadRequest) || !strings.Contains(nilWrapped.Error(), "unknown transport error") {
		t.Errorf("sanitizeTransportError(wrapped nil auth.Error) = %v", nilWrapped)
	}
	if joined := sanitizeAuthError(context.Background(), errors.Join(errors.New("raw-secret"), (*os.PathError)(nil))); !errors.Is(joined, ErrCredentials) || strings.Contains(joined.Error(), "raw-secret") {
		t.Errorf("sanitizeAuthError(joined nil PathError) = %v", joined)
	}

	cctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := sanitizeAuthError(cctx, errors.New("ignored")); !errors.Is(err, context.Canceled) {
		t.Errorf("sanitizeAuthError(canceled ctx) = %v", err)
	}
	codeOnly := sanitizeAuthError(context.Background(), &auth.Error{Body: []byte(`{"error":"invalid_client"}`)})
	if !errors.Is(codeOnly, ErrCredentials) || !strings.Contains(codeOnly.Error(), "[code=invalid_client]") {
		t.Errorf("sanitizeAuthError(code only) = %v", codeOnly)
	}
	if err := sanitizeAuthError(context.Background(), (*url.Error)(nil)); !errors.Is(err, ErrCredentials) {
		t.Errorf("sanitizeAuthError(nil url.Error) = %v", err)
	}
	if err := sanitizeAuthError(context.Background(), context.DeadlineExceeded); !errors.Is(err, ErrCredentials) || !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("sanitizeAuthError(DeadlineExceeded) = %v", err)
	}
	if err := sanitizeAuthError(context.Background(), context.Canceled); !errors.Is(err, ErrCredentials) || !errors.Is(err, context.Canceled) {
		t.Errorf("sanitizeAuthError(Canceled) = %v", err)
	}

	if isGoogleAPIBaseURL("https://aiplatform.googleap\u0130s.com") || isGoogleAPIBaseURL("https://[::1]") {
		t.Errorf("isGoogleAPIBaseURL accepted non-ASCII or bracketed IPv6 host")
	}
}
