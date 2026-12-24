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
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"math"
	"net/http"
	"net/url"
	"os"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"cloud.google.com/go/auth"
	"cloud.google.com/go/auth/credentials"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/internal/googlemtls"
	"google.golang.org/adk/v2/internal/version"
)

const (
	// DefaultModel is the Gemini Decisions model used when [Config.Model] is empty.
	DefaultModel = "gemini-decision-2"
	// DefaultGeminiAPIVersion is the Gemini Developer API version used when
	// [Config.APIVersion] is empty.
	DefaultGeminiAPIVersion = "v1beta"
	// DefaultVertexAPIVersion is the Vertex AI API version used when
	// [Config.APIVersion] is empty.
	DefaultVertexAPIVersion = "v1beta1"
	// DefaultVertexLocation is the Vertex AI location used when [Config.Location]
	// is empty. GOOGLE_CLOUD_LOCATION and GOOGLE_CLOUD_REGION are not read.
	DefaultVertexLocation = "global"
	// DefaultTimeout is the per-request timeout used only when both
	// [Config.Timeout] and [Config.HTTPClient] are unset.
	DefaultTimeout = 30 * time.Second

	defaultGeminiBaseURL = "https://generativelanguage.googleapis.com"
	cloudPlatformScope   = "https://www.googleapis.com/auth/cloud-platform"
	adcHTTPTimeout       = 30 * time.Second
	clampTolerance       = 1e-6
	// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:213-220,
	// 700-705), response reads are bounded so a misbehaving endpoint cannot exhaust memory.
	maxErrorBytes    = 64 << 10
	maxDrainBytes    = 4 << 10
	maxResponseBytes = 16 << 20
)

var (
	urlSegmentRE = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)
	projectIDRE  = regexp.MustCompile(`^[A-Za-z0-9._:-]+$`)

	blockedCodes = map[string]struct{}{
		"safety":             {},
		"prohibited_content": {},
		"blocklist":          {},
		"image_safety":       {},
		"jailbreak":          {},
		"model_armor":        {},
		"content_blocked":    {},
	}

	sharedClientMu         sync.Mutex
	sharedDefaultTransport http.RoundTripper
)

func refuseRedirect(*http.Request, []*http.Request) error {
	return http.ErrUseLastResponse
}

func getSharedDefaultTransport() http.RoundTripper {
	sharedClientMu.Lock()
	defer sharedClientMu.Unlock()
	if sharedDefaultTransport == nil {
		sharedDefaultTransport = googlemtls.NewTransport(nil)
	}
	return sharedDefaultTransport
}

// Config configures a [Classifier] constructed by [New].
type Config struct {
	// Model is the Gemini Decisions model name. Empty defaults to [DefaultModel].
	Model string
	// VertexAI selects Vertex AI when true and the Gemini Developer API when
	// false. When nil, Vertex AI is chosen only when no API key is configured
	// (Config.APIKey, GOOGLE_API_KEY, or GEMINI_API_KEY) and
	// GOOGLE_GENAI_USE_ENTERPRISE (or, if unset, GOOGLE_GENAI_USE_VERTEXAI) is
	// "1" or "true".
	VertexAI *bool
	// APIKey is the Gemini Developer API key. If BaseURL is set and APIKey is
	// empty, an environment API key (GOOGLE_API_KEY or GEMINI_API_KEY) is still
	// sent.
	APIKey string
	// Project is the Google Cloud project ID for Vertex AI. When empty, Classify
	// checks GOOGLE_CLOUD_PROJECT and then Application Default Credentials
	// (when Credentials is nil).
	Project string
	// Location is the Vertex AI location (such as "global", "us", or "eu").
	// Empty defaults to [DefaultVertexLocation] ("global").
	Location string
	// Credentials supplies explicit Vertex AI credentials. When nil, Classify
	// loads Application Default Credentials lazily and sends them only to
	// https://*.googleapis.com hosts. When a caller-supplied Credentials has no
	// quota project provider, cloud.google.com/go/auth may still fall back to
	// GOOGLE_CLOUD_QUOTA_PROJECT.
	Credentials *auth.Credentials
	// APIVersion overrides the REST path version. Empty defaults to
	// [DefaultGeminiAPIVersion] on the Gemini Developer API and
	// [DefaultVertexAPIVersion] on Vertex AI.
	APIVersion string
	// BaseURL overrides the API origin (http or https, without userinfo, query,
	// or fragment).
	BaseURL string
	// Timeout bounds each Classify call (including Vertex AI credential lookup
	// and HTTP exchange). When 0, HTTPClient.Timeout is used if HTTPClient is
	// non-nil (no timeout if both are 0), and [DefaultTimeout] (30s) is used
	// when HTTPClient is nil.
	Timeout time.Duration
	// HTTPClient is a caller-owned client supplying Transport and Timeout for
	// Classify requests. Only Transport (defaulting to http.DefaultTransport)
	// and Timeout (lifted into the request context when Config.Timeout is 0)
	// are used; CheckRedirect and Jar are ignored so redirects are never
	// followed or parsed (including malformed Location headers). The caller's
	// client is not mutated or closed.
	HTTPClient *http.Client
}

// String formats Config with APIKey redacted and Credentials summarized.
func (c Config) String() string {
	key := ""
	if c.APIKey != "" {
		key = "[REDACTED]"
	}
	creds := ""
	if c.Credentials != nil {
		creds = "[SET]"
	}
	vertex := "<nil>"
	if c.VertexAI != nil {
		vertex = strconv.FormatBool(*c.VertexAI)
	}
	return fmt.Sprintf(
		"geminidecisions.Config{Model:%q, VertexAI:%s, APIKey:%q, Project:%q, Location:%q, Credentials:%q, APIVersion:%q, BaseURL:%q, Timeout:%s}",
		c.Model, vertex, key, c.Project, c.Location, creds, c.APIVersion, c.BaseURL, c.Timeout,
	)
}

// GoString formats Config for %#v with secrets redacted.
func (c Config) GoString() string {
	return c.String()
}

type adcLookup struct {
	done  chan struct{}
	creds *auth.Credentials
	err   error
}

type adcState struct {
	mu    sync.Mutex
	creds *auth.Credentials
	call  *adcLookup
}

// Classifier answers typed questions using the Gemini Decisions API.
//
// The zero value is not usable; construct one with [New]. A Classifier is safe
// for concurrent use, and holding lazy ADC state behind a pointer keeps value
// copies copylocks-safe.
type Classifier struct {
	model         string
	vertexAI      *bool
	apiKey        string
	project       string
	location      string
	credentials   *auth.Credentials
	apiVersion    string
	baseURL       string
	timeout       time.Duration
	httpClient    *http.Client
	adc           *adcState
	initialized   bool
	detectDefault func(*credentials.DetectOptions) (*auth.Credentials, error)
}

var _ classifier.Classifier = (*Classifier)(nil)

// New validates cfg without performing I/O or reading environment variables and
// returns a [Classifier].
//
// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:431-447,
// 525-531), Go's *http.Client has no BaseURL field, empty string fields mean
// unset per Go zero-value convention, and BaseURL is validated eagerly here to
// fail fast on malformed origins.
func New(cfg Config) (*Classifier, error) {
	model := DefaultModel
	if cfg.Model != "" {
		if strings.TrimSpace(cfg.Model) == "" {
			return nil, fmt.Errorf("%w: Model must not be whitespace-only", ErrInvalidConfig)
		}
		model = cfg.Model
	}
	if cfg.Location != "" && !urlSegmentRE.MatchString(cfg.Location) {
		return nil, fmt.Errorf("%w: Location contains invalid characters", ErrInvalidConfig)
	}
	if cfg.APIVersion != "" && !urlSegmentRE.MatchString(cfg.APIVersion) {
		return nil, fmt.Errorf("%w: APIVersion contains invalid characters", ErrInvalidConfig)
	}
	if cfg.Project != "" {
		if err := checkProjectID(cfg.Project); err != nil {
			return nil, err
		}
	}
	baseURL := ""
	if cfg.BaseURL != "" {
		normalized, err := validateBaseURL(cfg.BaseURL)
		if err != nil {
			return nil, err
		}
		baseURL = normalized
	}
	// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:624-626),
	// Timeout is validated non-negative and bounds the entire Classify call (including
	// Vertex AI auth) so a stalled token fetch cannot exceed the caller's budget.
	if cfg.Timeout < 0 {
		return nil, fmt.Errorf("%w: Timeout must be non-negative", ErrInvalidConfig)
	}
	// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:454-475),
	// API keys are trimmed to match exp/classifier/typesafe and tolerate trailing newlines.
	apiKey := strings.TrimSpace(cfg.APIKey)
	var vertexAI *bool
	if cfg.VertexAI != nil {
		if err := checkBackendOptions(*cfg.VertexAI, apiKey, cfg.Project, cfg.Location, cfg.Credentials); err != nil {
			return nil, err
		}
		vertexAI = new(*cfg.VertexAI)
	}
	return &Classifier{
		model:         model,
		vertexAI:      vertexAI,
		apiKey:        apiKey,
		project:       cfg.Project,
		location:      cfg.Location,
		credentials:   cfg.Credentials,
		apiVersion:    cfg.APIVersion,
		baseURL:       baseURL,
		timeout:       cfg.Timeout,
		httpClient:    cfg.HTTPClient,
		adc:           &adcState{},
		initialized:   true,
		detectDefault: credentials.DetectDefault,
	}, nil
}

// Name returns the configured model name, or "" if c is nil or uninitialized.
func (c *Classifier) Name() string {
	if c == nil || !c.initialized {
		return ""
	}
	return c.model
}

// String formats Classifier without exposing secrets or reading lazy ADC state.
func (c Classifier) String() string {
	return fmt.Sprintf("geminidecisions.Classifier{Model:%q}", c.model)
}

// GoString formats Classifier for %#v without exposing secrets.
func (c Classifier) GoString() string {
	return c.String()
}

// Classify evaluates all questions against input in a single HTTP POST request
// and returns one validated [classifier.Answer] per question.
func (c *Classifier) Classify(
	ctx context.Context,
	input any,
	questions map[string]classifier.Question,
) (*classifier.Response, error) {
	if c == nil || !c.initialized {
		return nil, fmt.Errorf("%w: Classifier must be constructed with New", ErrInvalidConfig)
	}
	if len(questions) == 0 {
		return nil, fmt.Errorf("%w: classify requires at least one question", classifier.ErrInvalidQuestion)
	}
	wireInput, err := inputToWire(input)
	if err != nil {
		return nil, err
	}

	vertexAI, apiKey, err := c.resolveBackend()
	if err != nil {
		return nil, err
	}
	names, normalized, wireQuestions, err := prepareQuestions(questions)
	if err != nil {
		return nil, err
	}
	if !vertexAI && apiKey == "" {
		return nil, fmt.Errorf("%w: set GOOGLE_API_KEY or GEMINI_API_KEY, or pass Config.APIKey", ErrMissingAPIKey)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	respBytes, blocked, err := c.sendRequest(ctx, vertexAI, apiKey, wireRequest{
		Model:     c.model,
		Input:     wireInput,
		Questions: wireQuestions,
	})
	if err != nil {
		return nil, err
	}
	if blocked {
		return refusalResponse(names), nil
	}
	return parseResponse(respBytes, names, normalized)
}

func (c *Classifier) resolveBackend() (bool, string, error) {
	if c.vertexAI != nil {
		var apiKey string
		if !*c.vertexAI {
			apiKey = c.resolveAPIKey()
		}
		return *c.vertexAI, apiKey, nil
	}
	apiKey := c.resolveAPIKey()
	vertexAI := apiKey == "" && isEnterpriseModeEnabled()
	if err := checkBackendOptions(vertexAI, c.apiKey, c.project, c.location, c.credentials); err != nil {
		return false, "", err
	}
	return vertexAI, apiKey, nil
}

func prepareQuestions(questions map[string]classifier.Question) (
	[]string,
	map[string]classifier.Question,
	map[string]wireQuestion,
	error,
) {
	names := slices.Sorted(maps.Keys(questions))
	normalized := make(map[string]classifier.Question, len(questions))
	wireQuestions := make(map[string]wireQuestion, len(questions))
	for _, name := range names {
		q := questions[name]
		if err := classifier.ValidateQuestion(q); err != nil {
			return nil, nil, nil, fmt.Errorf("question %q: %w", name, err)
		}
		norm := cloneQuestion(derefQuestion(q))
		normalized[name] = norm
		wq, err := questionToWire(name, norm)
		if err != nil {
			return nil, nil, nil, err
		}
		wireQuestions[name] = wq
	}
	return names, normalized, wireQuestions, nil
}

func (c *Classifier) sendRequest(
	ctx context.Context,
	vertexAI bool,
	apiKey string,
	payload wireRequest,
) ([]byte, bool, error) {
	location := c.location
	if location == "" {
		location = DefaultVertexLocation
	}
	baseURL := c.baseURL
	if baseURL == "" {
		if vertexAI {
			baseURL = vertexBaseURL(location)
		} else {
			baseURL = defaultGeminiBaseURL
		}
	}
	toGoogle := isGoogleAPIBaseURL(baseURL)
	if vertexAI && c.credentials == nil && !toGoogle {
		return nil, false, fmt.Errorf("%w: Application Default Credentials are only sent to https://*.googleapis.com hosts; pass Config.Credentials for another BaseURL", ErrInvalidConfig)
	}

	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return nil, false, fmt.Errorf("%w: encoding request payload", classifier.ErrInvalidInput)
	}

	transport, perRequestTimeout := c.transportForRequest()
	attemptCtx := ctx
	if perRequestTimeout > 0 {
		var cancel context.CancelFunc
		attemptCtx, cancel = context.WithTimeout(ctx, perRequestTimeout)
		defer cancel()
	}

	var (
		endpoint     string
		authHeader   string
		quotaProject string
	)
	if vertexAI {
		endpoint, authHeader, quotaProject, err = c.vertexEndpointAndAuth(ctx, attemptCtx, baseURL, location)
		if err != nil {
			return nil, false, err
		}
	} else {
		apiVer := c.apiVersion
		if apiVer == "" {
			apiVer = DefaultGeminiAPIVersion
		}
		endpoint = baseURL + "/" + apiVer + "/decisions"
	}

	req, err := http.NewRequestWithContext(attemptCtx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return nil, false, fmt.Errorf("%w: invalid request URL", ErrInvalidConfig)
	}
	if vertexAI {
		req.Header.Set("Authorization", authHeader)
		if quotaProject != "" {
			req.Header.Set("X-Goog-User-Project", quotaProject)
		}
	} else {
		req.Header.Set("X-Goog-Api-Key", apiKey)
	}
	req.Header.Set("Content-Type", "application/json")
	// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:595-601),
	// Accept is set explicitly so responses and errors negotiate JSON unambiguously.
	req.Header.Set("Accept", "application/json")
	var trackingDest *url.URL
	if toGoogle {
		trackingDest = req.URL
	}
	// Gate req.URL on isGoogleAPIBaseURL because version.WithTrackingHeaders accepts
	// leading-dot and ".." hosts. Unlike adk-python (_gemini_decisions_classifier.py:368,
	// 597, 690), google-adk-classifier/<version>+gemini is omitted until internal/version
	// adds client-label context support (matching exp/classifier/llm.go and typesafe).
	req.Header = version.WithTrackingHeaders(req.Header, trackingDest)

	return roundTripAndRead(ctx, transport, req)
}

func (c *Classifier) vertexEndpointAndAuth(
	ctx, attemptCtx context.Context,
	baseURL, location string,
) (endpoint, authHeader, quotaProject string, err error) {
	creds, err := c.vertexCredentials(ctx, attemptCtx)
	if err != nil {
		return "", "", "", err
	}
	tok, err := creds.Token(attemptCtx)
	if err != nil {
		return "", "", "", sanitizeAuthError(ctx, err)
	}
	if tok == nil || tok.Value == "" {
		return "", "", "", fmt.Errorf("%w: credentials returned an empty access token", ErrCredentials)
	}
	project := c.project
	if project == "" {
		project = os.Getenv("GOOGLE_CLOUD_PROJECT")
	}
	if project == "" && c.credentials == nil {
		p, projErr := creds.ProjectID(attemptCtx)
		if projErr != nil {
			return "", "", "", sanitizeAuthError(ctx, projErr)
		}
		project = p
	}
	// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:560-574),
	// Go does not directly probe the GCE metadata server for explicit credentials or file ADC
	// without project_id, avoiding a direct compute/metadata dependency (tracked as follow-up).
	if project == "" {
		return "", "", "", fmt.Errorf("%w: Vertex AI requires a Google Cloud project; set GOOGLE_CLOUD_PROJECT or pass Config.Project", ErrInvalidConfig)
	}
	if projErr := checkProjectID(project); projErr != nil {
		return "", "", "", projErr
	}
	// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:599-601),
	// creds.QuotaProjectID preserves cloud.google.com/go/auth's GOOGLE_CLOUD_QUOTA_PROJECT
	// fallback on explicit credentials when no quota project provider is configured.
	quotaProject, err = creds.QuotaProjectID(attemptCtx)
	if err != nil {
		return "", "", "", sanitizeAuthError(ctx, err)
	}
	apiVer := c.apiVersion
	if apiVer == "" {
		apiVer = DefaultVertexAPIVersion
	}
	endpoint = baseURL + "/" + apiVer + "/projects/" + project + "/locations/" + location + "/decisions"
	return endpoint, "Bearer " + tok.Value, quotaProject, nil
}

// roundTripAndRead executes req on transport and returns either the bounded 2xx
// response body or blocked=true when an HTTP 400 payload carries a safety block code.
func roundTripAndRead(
	ctx context.Context,
	transport http.RoundTripper,
	req *http.Request,
) ([]byte, bool, error) {
	if transport == nil {
		return nil, false, errors.New("geminidecisions: transport error: no HTTP transport configured")
	}
	resp, err := transport.RoundTrip(req)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, false, ctxErr
		}
		return nil, false, sanitizeTransportError(err)
	}
	if resp == nil {
		return nil, false, errors.New("geminidecisions: transport returned nil response")
	}
	if resp.Body == nil {
		if resp.ContentLength > 0 {
			return nil, false, errors.New("geminidecisions: transport returned nil response body with positive content length")
		}
		resp.Body = http.NoBody
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode == http.StatusBadRequest {
		errBody, readErr := io.ReadAll(io.LimitReader(resp.Body, maxErrorBytes))
		if readErr != nil {
			if ctxErr := ctx.Err(); ctxErr != nil {
				return nil, false, ctxErr
			}
			return nil, false, sanitizeTransportError(readErr)
		}
		code := extractStringErrorCode(errBody)
		if _, blocked := blockedCodes[code]; blocked {
			return nil, true, nil
		}
		return nil, false, &APIError{
			StatusCode: http.StatusBadRequest,
			RequestID:  extractRequestID(resp.Header),
			ErrorCode:  sanitizeErrorCode(code),
			Err:        ErrBadRequest,
		}
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxDrainBytes))
		return nil, false, newStatusAPIError(resp.StatusCode, resp.Header)
	}

	respBytes, readErr := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes+1))
	if readErr != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, false, ctxErr
		}
		return nil, false, sanitizeTransportError(readErr)
	}
	if len(respBytes) > maxResponseBytes {
		return nil, false, fmt.Errorf("%w: response body exceeds %d bytes", ErrMalformedResponse, maxResponseBytes)
	}
	return respBytes, false, nil
}

func (c *Classifier) resolveAPIKey() string {
	if c.apiKey != "" {
		return c.apiKey
	}
	if k := strings.TrimSpace(os.Getenv("GOOGLE_API_KEY")); k != "" {
		return k
	}
	return strings.TrimSpace(os.Getenv("GEMINI_API_KEY"))
}

// Unlike adk-python (src/google/adk/utils/env_utils.py:82-99), no deprecation
// warning is logged for GOOGLE_GENAI_USE_VERTEXAI because ADK Go library code
// does not write to process-wide log sinks.
func isEnterpriseModeEnabled() bool {
	val, ok := os.LookupEnv("GOOGLE_GENAI_USE_ENTERPRISE")
	if !ok {
		val = os.Getenv("GOOGLE_GENAI_USE_VERTEXAI")
	}
	return val == "1" || strings.EqualFold(val, "true")
}

func checkBackendOptions(vertexAI bool, apiKey, project, location string, creds *auth.Credentials) error {
	if vertexAI && apiKey != "" {
		return fmt.Errorf("%w: APIKey cannot be used with Vertex AI", ErrInvalidConfig)
	}
	if !vertexAI && (project != "" || location != "" || creds != nil) {
		return fmt.Errorf("%w: Project, Location, and Credentials apply only to Vertex AI", ErrInvalidConfig)
	}
	return nil
}

func checkProjectID(project string) error {
	if !projectIDRE.MatchString(project) || project == "." || project == ".." {
		return fmt.Errorf("%w: Project is not a valid Google Cloud project ID", ErrInvalidConfig)
	}
	return nil
}

func validateBaseURL(raw string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", fmt.Errorf("%w: BaseURL must not be whitespace-only", ErrInvalidConfig)
	}
	parsed, err := url.Parse(trimmed)
	if err != nil || parsed.Host == "" || parsed.Hostname() == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") {
		return "", fmt.Errorf("%w: BaseURL must be a valid http or https URL with a host", ErrInvalidConfig)
	}
	if parsed.User != nil || parsed.RawQuery != "" || parsed.ForceQuery || parsed.Fragment != "" || strings.ContainsAny(trimmed, "?#") {
		return "", fmt.Errorf("%w: BaseURL must not contain userinfo, query parameters, or fragments", ErrInvalidConfig)
	}
	return strings.TrimRight(trimmed, "/"), nil
}

func vertexBaseURL(location string) string {
	switch location {
	case "global":
		return "https://aiplatform.googleapis.com"
	case "us", "eu":
		return "https://aiplatform." + location + ".rep.googleapis.com"
	default:
		return "https://" + location + "-aiplatform.googleapis.com"
	}
}

// Unlike adk-python (src/google/adk/utils/_mtls_utils.py:147-163), hosts are
// restricted to ASCII DNS labels without leading ".", "..", or bare
// ".googleapis.com" to prevent credential or runtime-tag leaks to ambiguous hosts.
func isGoogleAPIBaseURL(baseURL string) bool {
	u, err := url.Parse(baseURL)
	if err != nil || !strings.EqualFold(u.Scheme, "https") || u.User != nil {
		return false
	}
	host := u.Hostname()
	if strings.HasPrefix(host, ".") || strings.Contains(host, "..") {
		return false
	}
	for i := range len(host) {
		c := host[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '-') {
			return false
		}
	}
	const suffix = ".googleapis.com"
	return len(host) > len(suffix) && strings.EqualFold(host[len(host)-len(suffix):], suffix)
}

func (c *Classifier) transportForRequest() (http.RoundTripper, time.Duration) {
	if c.httpClient == nil {
		timeout := c.timeout
		if timeout == 0 {
			timeout = DefaultTimeout
		}
		return getSharedDefaultTransport(), timeout
	}
	tr := c.httpClient.Transport
	if tr == nil {
		tr = http.DefaultTransport
	}
	var timeout time.Duration
	if c.timeout > 0 {
		timeout = c.timeout
	} else if c.httpClient.Timeout > 0 {
		timeout = c.httpClient.Timeout
	}
	return tr, timeout
}

func (c *Classifier) vertexCredentials(ctx, attemptCtx context.Context) (*auth.Credentials, error) {
	if c.credentials != nil {
		return c.credentials, nil
	}
	c.adc.mu.Lock()
	if c.adc.creds != nil {
		creds := c.adc.creds
		c.adc.mu.Unlock()
		return creds, nil
	}
	call := c.adc.call
	if call == nil {
		call = &adcLookup{done: make(chan struct{})}
		c.adc.call = call
		// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:292-306),
		// ADC lookups reuse the shared mTLS transport when Config.HTTPClient is nil and always
		// refuse redirects so token fetches match the package's transport defaults.
		adcHTTPClient := &http.Client{
			Timeout:       adcHTTPTimeout,
			CheckRedirect: refuseRedirect,
		}
		if c.httpClient == nil {
			adcHTTPClient.Transport = getSharedDefaultTransport()
		}
		go c.runADCLookup(call, adcHTTPClient)
	}
	c.adc.mu.Unlock()

	select {
	case <-call.done:
		if call.err != nil {
			return nil, sanitizeAuthError(ctx, call.err)
		}
		if call.creds == nil {
			return nil, fmt.Errorf("%w: default credentials loader returned nil", ErrCredentials)
		}
		return call.creds, nil
	case <-attemptCtx.Done():
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return nil, fmt.Errorf("%w: %w", ErrCredentials, attemptCtx.Err())
	}
}

func (c *Classifier) runADCLookup(call *adcLookup, httpClient *http.Client) {
	defer func() {
		if recover() != nil {
			call.creds = nil
			call.err = errADCLookupPanicked
		}
		c.adc.mu.Lock()
		if call.err == nil && call.creds != nil {
			c.adc.creds = call.creds
		}
		c.adc.call = nil
		c.adc.mu.Unlock()
		close(call.done)
	}()
	call.creds, call.err = c.detectDefault(&credentials.DetectOptions{
		Scopes: []string{cloudPlatformScope},
		Logger: slog.New(slog.DiscardHandler),
		Client: httpClient,
	})
}

type wireRequest struct {
	Model     string                  `json:"model"`
	Input     any                     `json:"input"`
	Questions map[string]wireQuestion `json:"questions"`
}

type wireQuestion struct {
	Type         string `json:"type"`
	Instructions string `json:"instructions"`
	Criteria     any    `json:"criteria,omitempty"`
}

func derefQuestion(q classifier.Question) classifier.Question {
	switch v := q.(type) {
	case *classifier.Choice:
		return *v
	case *classifier.Binary:
		return *v
	case *classifier.Score:
		return *v
	default:
		return q
	}
}

func cloneQuestion(q classifier.Question) classifier.Question {
	switch v := q.(type) {
	case classifier.Choice:
		return classifier.Choice{
			Instructions: v.Instructions,
			Criteria:     maps.Clone(v.Criteria),
		}
	case classifier.Score:
		return classifier.Score{
			Instructions: v.Instructions,
			Criteria:     slices.Clone(v.Criteria),
		}
	default:
		return q
	}
}

// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:147-150),
// non-string values are encoded as compact JSON with sorted map keys (and
// string-marshaled values are unquoted) to match exp/classifier/llm.go.
func renderJSONContent(content any) (string, error) {
	if s, ok := content.(string); ok {
		return s, nil
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(content); err != nil {
		return "", errors.New("value is not JSON-serializable")
	}
	encoded := strings.TrimSuffix(buf.String(), "\n")
	if strings.HasPrefix(encoded, "\"") {
		var s string
		if err := json.Unmarshal([]byte(encoded), &s); err == nil {
			return s, nil
		}
	}
	return encoded, nil
}

func inputToWire(input any) (any, error) {
	if err := classifier.ValidateInput(input); err != nil {
		return nil, err
	}
	switch v := input.(type) {
	case *genai.Content:
		return contentToWire(v.Parts)
	case genai.Content:
		return contentToWire(v.Parts)
	default:
		rendered, err := renderJSONContent(input)
		if err != nil {
			return nil, fmt.Errorf("%w: %w", classifier.ErrInvalidInput, err)
		}
		return rendered, nil
	}
}

func contentToWire(parts []*genai.Part) ([]map[string]string, error) {
	blocks := make([]map[string]string, 0, len(parts))
	for _, part := range parts {
		if part == nil {
			return nil, fmt.Errorf("%w: content contains a nil part", classifier.ErrInvalidInput)
		}
		if part.Thought {
			continue
		}
		block, err := partToWire(part)
		if err != nil {
			return nil, err
		}
		blocks = append(blocks, block)
	}
	// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:185-188),
	// empty or all-thought Parts slices are rejected locally instead of sending "input": [].
	if len(blocks) == 0 {
		return nil, fmt.Errorf("%w: content has no non-thought parts", classifier.ErrInvalidInput)
	}
	return blocks, nil
}

// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:167-182),
// only PartMetadata and ThoughtSignature are cleared (matching exp/classifier/node.go
// and exp/classifier/typesafe) so auxiliary fields like VideoMetadata are not
// silently dropped when unsupported by the Decisions wire format; empty Data/FileURI
// are rejected locally, and an all-zero genai.Part{} encodes as empty text because
// genai.Part.Text is a string rather than *string.
func partToWire(part *genai.Part) (map[string]string, error) {
	rest := *part
	rest.PartMetadata = nil
	rest.ThoughtSignature = nil
	switch {
	case part.InlineData != nil:
		rest.InlineData = nil
		if !reflect.ValueOf(rest).IsZero() {
			return nil, fmt.Errorf("%w: content part combines inline data with another field", classifier.ErrInvalidInput)
		}
		if len(part.InlineData.Data) == 0 || part.InlineData.MIMEType == "" {
			return nil, fmt.Errorf("%w: inline data part requires non-empty data and MIME type", classifier.ErrInvalidInput)
		}
		blockType, mimeType := mediaBlockType(part.InlineData.MIMEType)
		return map[string]string{
			"type":      blockType,
			"mime_type": mimeType,
			"data":      base64.StdEncoding.EncodeToString(part.InlineData.Data),
		}, nil

	case part.FileData != nil:
		rest.FileData = nil
		if !reflect.ValueOf(rest).IsZero() {
			return nil, fmt.Errorf("%w: content part combines file data with another field", classifier.ErrInvalidInput)
		}
		if part.FileData.FileURI == "" || part.FileData.MIMEType == "" {
			return nil, fmt.Errorf("%w: file data part requires non-empty URI and MIME type", classifier.ErrInvalidInput)
		}
		blockType, mimeType := mediaBlockType(part.FileData.MIMEType)
		return map[string]string{
			"type":      blockType,
			"mime_type": mimeType,
			"uri":       part.FileData.FileURI,
		}, nil

	default:
		rest.Text = ""
		if !reflect.ValueOf(rest).IsZero() {
			return nil, fmt.Errorf("%w: content contains an unsupported part", classifier.ErrInvalidInput)
		}
		return map[string]string{
			"type": "text",
			"text": part.Text,
		}, nil
	}
}

func mediaBlockType(mimeType string) (string, string) {
	lower := strings.ToLower(mimeType)
	prefix, _, _ := strings.Cut(lower, "/")
	switch prefix {
	case "image", "audio", "video":
		return prefix, lower
	default:
		return "document", lower
	}
}

func renderInstructions(name string, raw any) (string, error) {
	if raw == nil {
		return "", fmt.Errorf("%w: geminidecisions requires instructions for question %q", classifier.ErrInvalidQuestion, name)
	}
	instr, err := renderJSONContent(raw)
	if err != nil {
		return "", fmt.Errorf("%w: question %q instructions: %w", classifier.ErrInvalidQuestion, name, err)
	}
	return instr, nil
}

func questionToWire(name string, q classifier.Question) (wireQuestion, error) {
	switch v := q.(type) {
	case classifier.Choice:
		instr, err := renderInstructions(name, v.Instructions)
		if err != nil {
			return wireQuestion{}, err
		}
		criteria := make(map[string]string, len(v.Criteria))
		for _, label := range slices.Sorted(maps.Keys(v.Criteria)) {
			desc := v.Criteria[label]
			if desc == nil {
				criteria[label] = ""
				continue
			}
			rendered, err := renderJSONContent(desc)
			if err != nil {
				return wireQuestion{}, fmt.Errorf("%w: question %q criteria[%q]: %w", classifier.ErrInvalidQuestion, name, label, err)
			}
			criteria[label] = rendered
		}
		return wireQuestion{
			Type:         "choice",
			Instructions: instr,
			Criteria:     criteria,
		}, nil

	case classifier.Binary:
		instr, err := renderInstructions(name, v.Instructions)
		if err != nil {
			return wireQuestion{}, err
		}
		wq := wireQuestion{
			Type:         "noul",
			Instructions: instr,
		}
		if v.Criteria != nil {
			rendered, err := renderJSONContent(v.Criteria)
			if err != nil {
				return wireQuestion{}, fmt.Errorf("%w: question %q criteria: %w", classifier.ErrInvalidQuestion, name, err)
			}
			wq.Criteria = map[string]string{"true_description": rendered}
		}
		return wq, nil

	default:
		sc := q.(classifier.Score)
		instr, err := renderInstructions(name, sc.Instructions)
		if err != nil {
			return wireQuestion{}, err
		}
		criteria := make([]string, len(sc.Criteria))
		for i, level := range sc.Criteria {
			rendered, err := renderJSONContent(level)
			if err != nil {
				return wireQuestion{}, fmt.Errorf("%w: question %q criteria[%d]: %w", classifier.ErrInvalidQuestion, name, i, err)
			}
			criteria[i] = rendered
		}
		return wireQuestion{
			Type:         "score",
			Instructions: instr,
			Criteria:     criteria,
		}, nil
	}
}

func refusalResponse(names []string) *classifier.Response {
	answers := make(map[string]classifier.Answer, len(names))
	for _, name := range names {
		answers[name] = classifier.RefusalAnswer{}
	}
	return &classifier.Response{Answers: answers}
}

func parseResponse(
	data []byte,
	names []string,
	questions map[string]classifier.Question,
) (*classifier.Response, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var doc any
	if err := dec.Decode(&doc); err != nil {
		return nil, fmt.Errorf("%w: invalid JSON response", ErrMalformedResponse)
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("%w: trailing JSON tokens in response", ErrMalformedResponse)
	}
	top, ok := doc.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("%w: response is not a JSON object", ErrMalformedResponse)
	}

	// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:135-145,
	// 705-716), both prompt_feedback and promptFeedback are checked before validating
	// answers, BLOCK_REASON_UNSPECIFIED is treated as unblocked, non-string reasons
	// fail closed, and unrequested extra answer keys are ignored.
	for _, key := range []string{"prompt_feedback", "promptFeedback"} {
		rawFeedback, exists := top[key]
		if !exists || rawFeedback == nil {
			continue
		}
		fb, isObj := rawFeedback.(map[string]any)
		if !isObj {
			return nil, fmt.Errorf("%w: prompt_feedback is not a JSON object", ErrMalformedResponse)
		}
		blocked, err := isPromptFeedbackBlocked(fb)
		if err != nil {
			return nil, err
		}
		if blocked {
			return refusalResponse(names), nil
		}
	}

	rawAnswers, ok := top["answers"].(map[string]any)
	if !ok {
		return nil, fmt.Errorf("%w: missing or non-object answers field", ErrMalformedResponse)
	}
	answers := make(map[string]classifier.Answer, len(names))
	for _, name := range names {
		ans, err := parseAnswer(name, questions[name], rawAnswers[name])
		if err != nil {
			return nil, err
		}
		answers[name] = ans
	}
	return &classifier.Response{Answers: answers}, nil
}

func isPromptFeedbackBlocked(fb map[string]any) (bool, error) {
	for _, key := range []string{"block_reason", "blockReason"} {
		raw, exists := fb[key]
		if !exists || raw == nil {
			continue
		}
		reason, ok := raw.(string)
		if !ok {
			return false, fmt.Errorf("%w: %s is not a string", ErrMalformedResponse, key)
		}
		if reason != "" && !strings.EqualFold(reason, "BLOCK_REASON_UNSPECIFIED") {
			return true, nil
		}
	}
	return false, nil
}

func parseAnswer(name string, q classifier.Question, rawAny any) (classifier.Answer, error) {
	raw, ok := rawAny.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("%w: missing answer object for question %q", ErrMalformedResponse, name)
	}
	expectedType := expectedWireType(q)
	gotType, ok := raw["type"].(string)
	if !ok || gotType != expectedType {
		return nil, fmt.Errorf("%w: unexpected answer type for question %q (expected %q)", ErrMalformedResponse, name, expectedType)
	}
	conf, err := readNumber(name, "confidence", raw["confidence"], 1.0)
	if err != nil {
		return nil, err
	}
	confidence := &conf

	switch v := q.(type) {
	case classifier.Binary:
		prob, err := readNumber(name, "noul", raw["noul"], 1.0)
		if err != nil {
			return nil, err
		}
		return classifier.BinaryAnswer{
			Probability: prob,
			Confidence:  confidence,
		}, nil

	case classifier.Choice:
		choice, ok := raw["choice"].(string)
		if !ok {
			return nil, fmt.Errorf("%w: non-string choice for question %q", ErrMalformedResponse, name)
		}
		if _, validLabel := v.Criteria[choice]; !validLabel {
			return nil, fmt.Errorf("%w: choice for question %q is not one of its declared labels", ErrMalformedResponse, name)
		}
		keys := slices.Sorted(maps.Keys(v.Criteria))
		probs, err := readProbabilities(name, expectedType, raw["probabilities"], keys)
		if err != nil {
			return nil, err
		}
		return classifier.ChoiceAnswer{
			Choice:        choice,
			Probabilities: probs,
			Confidence:    confidence,
		}, nil

	default:
		sc := q.(classifier.Score)
		top := len(sc.Criteria) - 1
		keys := make([]string, top+1)
		for level := range top + 1 {
			keys[level] = strconv.Itoa(level)
		}
		strProbs, err := readProbabilities(name, expectedType, raw["probabilities"], keys)
		if err != nil {
			return nil, err
		}
		scoreVal, err := readNumber(name, "score", raw["score"], float64(top))
		if err != nil {
			return nil, err
		}
		levelProbs := make(map[int]float64, top+1)
		for level := range top + 1 {
			levelProbs[level] = strProbs[keys[level]]
		}
		return classifier.ScoreAnswer{
			Score:         scoreVal,
			Probabilities: levelProbs,
			Confidence:    confidence,
		}, nil
	}
}

func expectedWireType(q classifier.Question) string {
	switch q.(type) {
	case classifier.Binary:
		return "noul"
	case classifier.Choice:
		return "choice"
	default:
		return "score"
	}
}

func readProbabilities(name, answerType string, rawProbs any, expectedKeys []string) (map[string]float64, error) {
	probMap, ok := rawProbs.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("%w: malformed %q answer for question %q: probabilities is not an object", ErrMalformedResponse, answerType, name)
	}
	if len(probMap) != len(expectedKeys) {
		return nil, fmt.Errorf(
			"%w: probabilities count (%d) for question %q does not match expected options (%d)",
			ErrMalformedResponse, len(probMap), name, len(expectedKeys),
		)
	}
	out := make(map[string]float64, len(expectedKeys))
	for _, key := range expectedKeys {
		num, err := readNumber(name, key, probMap[key], 1.0)
		if err != nil {
			return nil, err
		}
		out[key] = num
	}
	return out, nil
}

// Unlike adk-python (src/google/adk/labs/classifiers/_gemini_decisions_classifier.py:116-120,
// 223-228), Go rejects string/bool numeric coercions, float64 underflow literals,
// and non-canonical integer score keys (enforced via strconv.Itoa above) to avoid
// silent precision or key-matching corruption.
func readNumber(name, key string, value any, high float64) (float64, error) {
	num, ok := value.(json.Number)
	if !ok {
		return 0, fmt.Errorf("%w: field %q in question %q is not a number", ErrMalformedResponse, key, name)
	}
	f, err := num.Float64()
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, fmt.Errorf("%w: field %q in question %q is not a finite number", ErrMalformedResponse, key, name)
	}
	// Reject non-zero JSON literals that underflow IEEE-754 float64 to 0.
	if f == 0 && hasNonZeroMantissa(string(num)) {
		return 0, fmt.Errorf("%w: field %q in question %q underflows float64", ErrMalformedResponse, key, name)
	}
	if f < -clampTolerance || f > high+clampTolerance {
		return 0, fmt.Errorf("%w: field %q in question %q is outside [0, %g]", ErrMalformedResponse, key, name, high)
	}
	return min(max(f, 0.0), high), nil
}

func hasNonZeroMantissa(s string) bool {
	for i := range len(s) {
		switch s[i] {
		case 'e', 'E':
			return false
		case '1', '2', '3', '4', '5', '6', '7', '8', '9':
			return true
		}
	}
	return false
}
