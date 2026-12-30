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

// Package gemini implements the [model.LLM] interface for Gemini models.
//
// # Context caching
//
// A request whose CacheConfig is set, which the runner arranges when
// runner.Config.ContextCache is, is sent through an explicit Gemini context
// cache when one applies. See [model.ContextCacheConfig] for turning it on.
//
// A cache holds the system instruction, the tools and their config, and the
// leading contents: everything before the trailing run of user contents,
// which is the turn being answered. It is created only once two consecutive
// requests of an agent agree on that prefix, since a prefix seen once may not
// be seen again, and only when the earlier request's prompt reached MinTokens
// and the prefix is estimated to reach the model's own minimum: 2048 tokens
// for Gemini 2.5 and 4096 for Gemini 3. Every later request with the same
// prefix names the cache instead of sending what it holds, until the cache
// expires, has served CacheIntervals invocations, or the prefix changes. Then
// it is replaced.
//
// Under a runner, a cache is deleted only once the invocation that stopped
// using it has ended, and only if no agent's latest stored record still names
// it. A cache created for a reply that was never stored is deleted then too.
// A request naming a cache that the provider no longer holds is sent again
// once without it, and the next request creates a new cache.
//
// A request that already names a cache in its own config is sent as it is.
// When the provider reports that a model does not support explicit context
// caching, that refusal is remembered for the model and backend for the life
// of the process (shared across model instances and never cleared), so later
// requests are sent without trying to create a cache again until the process
// restarts.
//
// Each request with a CacheConfig gets one handle_context_caching span, a
// child of the generate_content span when an agent makes the call. Its
// cache_action attribute is active_cache, with the cache in cache_name, when
// the request is sent through a cache, its own included, and fingerprint_only
// when it is sent without one. A create_cache child span covers each call that
// creates a cache, and a delete_cache span each call that deletes one. A create
// or delete that fails, whether the provider refuses it, it times out or it is
// canceled, leaves its span failed with the error. Deleting a cache the
// provider no longer holds is not a failure. A request resent without a missing
// cache adds a context_cache_missing event, with the cache's name and the
// provider's error, to the span the call was made under. The span names and
// attributes are adk-python's, apart from delete_cache and
// context_cache_missing, which adk-python does not have.
package gemini

import (
	"context"
	"fmt"
	"iter"
	"maps"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"cloud.google.com/go/auth/credentials"
	"cloud.google.com/go/auth/httptransport"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/clientcert"
	"google.golang.org/adk/v2/internal/googlemtls"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/llminternal/converters"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/schemacache"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/version"
	"google.golang.org/adk/v2/model"
)

const (
	defaultGeminiLiveAPIVersion = "v1alpha"
	defaultVertexLiveAPIVersion = "v1beta1"
)

var googleAPIVersionSuffixPattern = regexp.MustCompile(`^/?(v[0-9][a-z0-9.-]*)/?$`)

// TODO: test coverage
type geminiModel struct {
	client *genai.Client
	name   string
	// baseURL is the client's base URL, or nil if it does not parse. Whether
	// a request goes to a Google API endpoint, and so may name the hosting
	// runtime in its tracking headers, is decided by it.
	baseURL *url.URL

	// buildLive derives the live-connection client from client on first
	// Client() call. Nil on struct-literal models, which fall back to client.
	buildLive      func() (*genai.Client, error)
	liveClientOnce sync.Once
	liveClient     *genai.Client
}

// NewModel returns [model.LLM], backed by the Gemini API.
//
// It uses the provided context and configuration to initialize the underlying
// [genai.Client]. The modelName specifies which Gemini model to target
// (e.g., "gemini-2.5-flash"). When modelName has the "projects/" prefix and
// cfg is nil or leaves Backend as [genai.BackendUnspecified], NewModel selects
// [genai.BackendVertexAI] instead of deferring backend selection to the
// environment; an explicit cfg.Backend takes precedence.
//
// When cfg is nil or cfg.HTTPOptions.APIVersion is empty and the
// GOOGLE_GENAI_API_VERSION environment variable is unset, unary calls and
// context caching use "v1beta" on the Gemini API, not the genai SDK's default
// "v1", which does not serve context caching, the "-latest" aliases or some
// preview models. On Vertex AI they use the SDK's default. For Live API
// connections, when cfg is nil or cfg.HTTPOptions.APIVersion is empty, the
// live client (derived lazily on first live use) uses "v1alpha" on the Gemini
// API and "v1beta1" on Vertex AI (or the version suffix carried by a
// *.googleapis.com BaseURL). Setting cfg.HTTPOptions.APIVersion explicitly
// pins both live and unary calls to that version.
//
// On Vertex AI with credentials, from cfg or Application Default Credentials,
// the client presents the environment's client certificate under the rule
// [google.golang.org/adk/v2/auth/gcp.NewClient] documents. While the
// certificate is on, requests for a *.googleapis.com host go to its
// .mtls.googleapis.com name, which asks for the certificate, unless
// GOOGLE_API_USE_MTLS_ENDPOINT=never. The multi-region hosts of the us and eu
// locations have no such name and keep theirs. Any other https host that asks
// for the certificate gets it too. Application Default Credentials also
// exchange their tokens through this transport, so user credentials use
// oauth2.mtls.googleapis.com unless GOOGLE_API_USE_MTLS_ENDPOINT=never. The
// Live API is not covered: the genai SDK dials it without the client's
// transport. With cfg.HTTPClient set, that client decides alone.
//
// An error is returned if the [genai.Client] fails to initialize.
func NewModel(ctx context.Context, modelName string, cfg *genai.ClientConfig) (model.LLM, error) {
	// Create a copy of the config to avoid mutating the caller's config
	// or the underlying http.Client.
	var cfgCopy genai.ClientConfig
	if cfg != nil {
		cfgCopy = *cfg
		if cfg.HTTPClient != nil {
			cfgCopy.HTTPClient = new(*cfg.HTTPClient)
		}
	}
	if cfgCopy.Backend == genai.BackendUnspecified && strings.HasPrefix(modelName, "projects/") {
		cfgCopy.Backend = genai.BackendVertexAI
	}
	// The genai SDK builds the live WebSocket handshake from the client's
	// headers alone, so the tracking headers GenerateContent sets per request
	// never reach it.
	callerHeaders := cfgCopy.HTTPOptions.Headers
	cfgCopy.HTTPOptions.Headers = version.WithTrackingHeaders(callerHeaders, nil)
	if usesSDKDefaultGeminiAPIVersion(ctx, &cfgCopy) {
		cfgCopy.HTTPOptions.APIVersion = defaultGeminiAPIVersion
	}

	client, err := newClient(ctx, &cfgCopy)
	if err != nil {
		return nil, err
	}
	// genai resolves the base URL from the config, its defaults and the
	// environment, so it is known only now. Live.Connect reads the headers
	// from this map when it dials, so writing into it reaches the handshake.
	// The client's Interactions service copied the headers while the client
	// was built, so its calls, which ADK does not make, name no runtime.
	baseURL, _ := url.Parse(client.ClientConfig().HTTPOptions.BaseURL)
	maps.Copy(cfgCopy.HTTPOptions.Headers, version.WithTrackingHeaders(callerHeaders, baseURL))

	if client.ClientConfig().HTTPClient != nil {
		client.ClientConfig().HTTPClient.Transport = &mergeHeadersInterceptor{
			base: client.ClientConfig().HTTPClient.Transport,
		}
	}

	m := &geminiModel{
		name:    modelName,
		client:  client,
		baseURL: baseURL,
	}
	if cfg == nil || cfg.HTTPOptions.APIVersion == "" {
		liveCtx := context.WithoutCancel(ctx)
		m.buildLive = func() (*genai.Client, error) {
			return buildLiveClient(liveCtx, client)
		}
	}
	return m, nil
}

// defaultGeminiAPIVersion is the version unary calls use on the Gemini API
// when neither the config nor GOOGLE_GENAI_API_VERSION names one. adk-python
// keeps the same default (models/google_llm.py, utils/_genai_api_version.py).
const defaultGeminiAPIVersion = "v1beta"

// usesSDKDefaultGeminiAPIVersion reports whether genai would give cfg its own
// default API version on the Gemini API backend.
func usesSDKDefaultGeminiAPIVersion(ctx context.Context, cfg *genai.ClientConfig) bool {
	if cfg.HTTPOptions.APIVersion != "" || os.Getenv("GOOGLE_GENAI_API_VERSION") != "" {
		return false
	}
	switch cfg.Backend {
	case genai.BackendGeminiAPI:
		return true
	case genai.BackendUnspecified:
		// The SDK picks the backend from the environment. Given an HTTP client
		// it neither detects credentials nor builds a transport, so resolving
		// the backend this way is cheap, though the SDK prints its warnings
		// about the environment a second time. A config it rejects is rejected
		// again, and reported, when the model's own client is built.
		resolving := *cfg
		resolving.HTTPClient = &http.Client{}
		client, err := genai.NewClient(ctx, &resolving)
		return err == nil && client.ClientConfig().Backend == genai.BackendGeminiAPI
	default:
		return false
	}
}

const cloudPlatformScope = "https://www.googleapis.com/auth/cloud-platform"

// tokenExchangeTimeout matches cloud.google.com/go/auth's
// internal.DefaultClient timeout so a hanging token endpoint cannot stall a
// background token refresh. Variable for tests.
var tokenExchangeTimeout = 30 * time.Second

// newClient creates the genai client for cfg. Where the SDK would build an
// authenticated transport of its own, it builds the same one with a base that
// presents the client certificate.
func newClient(ctx context.Context, cfg *genai.ClientConfig) (*genai.Client, error) {
	if cfg.HTTPClient != nil {
		return genai.NewClient(ctx, cfg)
	}
	// Given an HTTP client, the SDK resolves the backend, API key, project and
	// location from cfg and the environment, and neither detects credentials
	// nor builds a transport.
	resolving := *cfg
	resolving.HTTPClient = &http.Client{}
	client, err := genai.NewClient(ctx, &resolving)
	if err != nil {
		return nil, err
	}
	rc := client.ClientConfig()
	// The SDK's own test for its authenticated transport (genai v1.77.0
	// client.go:365-384), given that the Gemini API always has a key and that
	// without one the SDK leaves project and location both set or both empty.
	// Elsewhere it builds a plain http.Client, as the resolving client has.
	if rc.APIKey != "" || (rc.Credentials == nil && rc.Project == "") {
		return client, nil
	}
	// A config the rule cannot use fails here, as it failed in the auth
	// library before, rather than on every request.
	certSource, err := clientcert.Source()
	if err != nil {
		return nil, fmt.Errorf("gemini: %w", err)
	}
	base, _ := clientcert.PlainTransport(http.DefaultTransport)
	mtlsTransport := googlemtls.NewTransportAllHosts(base)
	creds := rc.Credentials
	if creds == nil {
		detect := &credentials.DetectOptions{Scopes: []string{cloudPlatformScope}}
		if certSource != nil {
			// mtlsTransport presents the certificate on token exchanges and
			// rewrites *.googleapis.com (including oauth2.googleapis.com) to
			// .mtls.googleapis.com while respecting GOOGLE_API_USE_MTLS_ENDPOINT=never.
			detect.Client = &http.Client{
				Transport: mtlsTransport,
				Timeout:   tokenExchangeTimeout,
			}
		}
		creds, err = credentials.DetectDefault(detect)
		if err != nil {
			return nil, fmt.Errorf("failed to find default credentials: %w", err)
		}
	}
	quotaProjectID, err := creds.QuotaProjectID(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to get quota project ID: %w", err)
	}
	hc, err := httptransport.NewClient(&httptransport.Options{
		Credentials: creds,
		// As the SDK sets it. Given no Headers, the library (v0.24.4) drops
		// the quota project header it would add itself.
		Headers: http.Header{"X-Goog-User-Project": []string{quotaProjectID}},
		// The certificate is presented below, by the rule's source. Any source
		// here stops the library's own search, which would run a certificate
		// helper even with the rule off. BaseRoundTripper replaces the
		// transport it would be installed in, so it is never asked.
		ClientCertProvider: clientcert.NoCertificate,
		BaseRoundTripper:   mtlsTransport,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create HTTP client: %w", err)
	}
	authed := *cfg
	authed.HTTPClient = hc
	// The Live API takes its bearer token from Credentials.
	authed.Credentials = creds
	return genai.NewClient(ctx, &authed)
}

func (m *geminiModel) Name() string {
	return m.name
}

// GenerateContent calls the underlying model.
func (m *geminiModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	m.maybeAppendUserContent(req)
	if req.Config == nil {
		req.Config = &genai.GenerateContentConfig{}
	}
	if req.Config.HTTPOptions == nil {
		req.Config.HTTPOptions = &genai.HTTPOptions{}
	}
	if req.Config.HTTPOptions.Headers == nil {
		req.Config.HTTPOptions.Headers = make(http.Header)
	}
	m.addHeaders(req.Config.HTTPOptions)
	// Cached requests store tools and their config with the cached prefix.
	req = m.withMixedToolConfig(req)

	if req.CacheConfig != nil {
		return m.generateWithContextCache(ctx, req, stream)
	}
	if stream {
		return m.generateStream(ctx, req)
	}

	return func(yield func(*model.LLMResponse, error) bool) {
		resp, err := m.generate(ctx, req)
		yield(resp, err)
	}
}

// withMixedToolConfig asks the Gemini Developer API to return server-side
// tool calls and results when the model can use them alongside local functions.
func (m *geminiModel) withMixedToolConfig(req *model.LLMRequest) *model.LLMRequest {
	cfg := req.Config
	if len(cfg.Tools) == 0 || m.GetGoogleLLMVariant() != genai.BackendGeminiAPI ||
		(cfg.ToolConfig != nil && cfg.ToolConfig.IncludeServerSideToolInvocations != nil) {
		return req
	}

	var hasFunctions, hasBuiltIn bool
	for _, tool := range cfg.Tools {
		if tool == nil {
			continue
		}
		hasFunctions = hasFunctions || len(tool.FunctionDeclarations) > 0
		hasBuiltIn = hasBuiltIn || tool.GoogleSearch != nil || tool.GoogleMaps != nil ||
			tool.URLContext != nil || tool.FileSearch != nil || tool.CodeExecution != nil
	}
	if !hasFunctions || !hasBuiltIn || !googlellm.SupportsMixedTools(m.modelName(req)) {
		return req
	}

	var toolConfig genai.ToolConfig
	if cfg.ToolConfig != nil {
		toolConfig = *cfg.ToolConfig
	}
	toolConfig.IncludeServerSideToolInvocations = new(true)
	config := *cfg
	config.ToolConfig = &toolConfig
	out := *req
	out.Config = &config
	return &out
}

// generateWithContextCache calls the model through a context cache, creating
// the cache first when one is due, and records the cache's state on every
// complete response. Partial streaming chunks are not stored as events, so
// they carry nothing.
//
// Under a runner, the caches this call created or stopped using go into the
// invocation's ledger, and the runner deletes those that no agent's latest
// stored record names once the invocation ends. Only the runner can tell,
// because callbacks, plugins and the session write all sit between this
// response and the stored event. Called without a runner, the model deletes on
// its own: a cache it replaced once a complete response has reached the
// caller, and a cache it created when none has.
//
// A request naming a cache that the provider no longer holds, for example one
// deleted elsewhere or expired early, is sent again once without the cache, so
// that one missing cache costs a cache creation rather than every turn until
// the recorded expiry.
func (m *geminiModel) generateWithContextCache(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		cache := &contextCache{client: m.client, model: m.modelName(req), trackingHeader: m.trackingHeader}
		spanCtx, span := telemetry.StartHandleContextCachingSpan(ctx)
		plan := cache.prepare(spanCtx, req)
		telemetry.TraceContextCacheAction(span, plan.req.Config.CachedContent)
		span.End()

		ledger := llminternal.ContextCacheLedgerFromContext(ctx)
		responded := false
		if ledger != nil {
			cache.track(ledger, plan.created)
			cache.track(ledger, plan.stale)
		} else {
			defer func() { cache.finish(ctx, plan, responded) }()
		}

		yielded := false
		// attempt sends r and yields what comes back. It reports whether r
		// named a cache the provider no longer holds and nothing has been
		// yielded yet, so the request can be sent again without it.
		var missingErr error
		attempt := func(r *model.LLMRequest) (retry bool) {
			for resp, err := range m.callModel(ctx, r, stream) {
				if err != nil && !yielded && r != req && isMissingCacheError(err) {
					missingErr = err
					return true
				}
				if err == nil && resp != nil && !resp.Partial && plan.metadata != nil {
					recorded := *plan.metadata
					resp.CacheMetadata = &recorded
					responded = true
				}
				yielded = true
				if !yield(resp, err) {
					return false
				}
			}
			return false
		}

		if !attempt(plan.req) {
			return
		}
		missing := plan.req.Config.CachedContent
		if ledger != nil {
			cache.track(ledger, missing)
		} else {
			cache.deleteCache(ctx, missing)
		}
		// The prefix is unchanged, so the next request can create a cache for
		// it straight away.
		plan = cachePlan{req: req, metadata: fingerprintOnly(plan.metadata), stale: plan.stale}
		telemetry.TraceContextCacheMissing(ctx, missing, missingErr)
		attempt(plan.req)
	}
}

// callModel sends req and yields its responses, streamed or not.
func (m *geminiModel) callModel(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	if stream {
		return m.generateStream(ctx, req)
	}
	return func(yield func(*model.LLMResponse, error) bool) {
		resp, err := m.generate(ctx, req)
		yield(resp, err)
	}
}

// addHeaders sets the x-goog-api-client and user-agent headers
func (m *geminiModel) addHeaders(opts *genai.HTTPOptions) {
	value := m.trackingHeader(opts)
	opts.Headers.Set("x-goog-api-client", value)
	opts.Headers.Set("user-agent", value)
}

// trackingHeader returns the tracking labels for a request sent with opts,
// whose BaseURL, when set, replaces the client's.
func (m *geminiModel) trackingHeader(opts *genai.HTTPOptions) string {
	if opts != nil && opts.BaseURL != "" {
		baseURL, _ := url.Parse(opts.BaseURL)
		return version.TrackingHeader(baseURL)
	}
	return version.TrackingHeader(m.baseURL)
}

// modelName returns the model name to use for the API call.
// It prefers req.Model (which can be set by BeforeModelCallback),
// falling back to the construction-time name if unset.
func (m *geminiModel) modelName(req *model.LLMRequest) string {
	if req.Model != "" {
		return req.Model
	}
	return m.name
}

// generate calls the model synchronously returning result from the first
// candidate. The genai SDK resumes a generation the model paused with
// CONTINUATION and returns the responses of every request merged into one.
func (m *geminiModel) generate(ctx context.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
	config := m.requestConfig(req)
	resp, err := m.client.Models.GenerateContent(ctx, m.modelName(req), contentsForBackend(req.Contents, m.client.ClientConfig().Backend), config)
	if err != nil {
		return nil, fmt.Errorf("failed to call model: %w", err)
	}
	// A response without candidates is not an error: a blocked prompt reports
	// why in PromptFeedback, which Genai2LLMResponse turns into ErrorCode and
	// ErrorMessage, as the streaming path already does.
	return converters.Genai2LLMResponse(resp), nil
}

// generateStream returns a stream of responses from the model. The genai SDK
// resumes a generation the model paused with CONTINUATION, continuing the
// stream with the chunks of each request.
func (m *geminiModel) generateStream(ctx context.Context, req *model.LLMRequest) iter.Seq2[*model.LLMResponse, error] {
	aggregator := llminternal.NewStreamingResponseAggregator()

	return func(yield func(*model.LLMResponse, error) bool) {
		config := m.requestConfig(req)
		for resp, err := range m.client.Models.GenerateContentStream(ctx, m.modelName(req), contentsForBackend(req.Contents, m.client.ClientConfig().Backend), config) {
			if err != nil {
				yield(nil, err)
				return
			}
			for llmResponse, err := range aggregator.ProcessResponse(ctx, resp) {
				if !yield(llmResponse, err) {
					return // Consumer stopped
				}
			}
		}
		if closeResult := aggregator.Close(); closeResult != nil {
			yield(closeResult, nil)
		}
	}
}

// requestConfig returns the copy of req.Config sent to the backend. The copy
// sent to the Gemini Developer API has no labels, because that API's v1
// refuses the field, while req.Config keeps them for callbacks and plugins
// that read the request.
func (m *geminiModel) requestConfig(req *model.LLMRequest) *genai.GenerateContentConfig {
	clientConfig := m.client.ClientConfig()
	config := configPreservingEmptyTextThoughtSignatures(req.Config, clientConfig.HTTPOptions.ExtrasRequestProvider)
	config.Tools = encodeToolSchemas(config.Tools)
	if clientConfig.Backend == genai.BackendGeminiAPI {
		config.Labels = nil
	}
	return config
}

// contentsForBackend returns the contents to hand to the genai SDK. The SDK
// rejects any part carrying PartMetadata on the Vertex AI backend: partToVertex
// fails before the request is sent. Parts pick PartMetadata up outside this
// model — anthropicmodel tags its empty-text thinking parts with it, and a
// session reloaded from VertexAiSessionService restores it from raw_event — so
// drop it there, on shallow copies, and the caller's contents keep theirs.
// Every other backend passes the contents through unchanged, as does a Vertex
// request whose parts carry no PartMetadata.
func contentsForBackend(contents []*genai.Content, backend genai.Backend) []*genai.Content {
	if backend != genai.BackendVertexAI {
		return contents
	}
	needsStrip := false
	for _, content := range contents {
		if content == nil {
			continue
		}
		for _, part := range content.Parts {
			if part != nil && part.PartMetadata != nil {
				needsStrip = true
				break
			}
		}
		if needsStrip {
			break
		}
	}
	if !needsStrip {
		return contents
	}
	out := make([]*genai.Content, len(contents))
	for i, content := range contents {
		out[i] = content
		if content == nil {
			continue
		}
		affected := false
		for _, part := range content.Parts {
			if part != nil && part.PartMetadata != nil {
				affected = true
				break
			}
		}
		if !affected {
			continue
		}
		copied := *content
		copied.Parts = make([]*genai.Part, len(content.Parts))
		for j, part := range content.Parts {
			if part == nil || part.PartMetadata == nil {
				copied.Parts[j] = part
				continue
			}
			partCopy := *part
			partCopy.PartMetadata = nil
			copied.Parts[j] = &partCopy
		}
		out[i] = &copied
	}
	return out
}

// configPreservingEmptyTextThoughtSignatures works around googleapis/go-genai#931.
// The SDK omits an empty Part.Text when it converts a request to JSON, turning a
// trailing text part from Gemini 3 into a part with a thought signature but no
// data field. Restore the empty text in the request body without changing the
// response part or its position in session history.
//
// Part.Text is a string, so Go cannot distinguish an explicitly empty text
// from a genuinely content-free signature part, such as one returned by a
// server-side media tool. Normalizing both shapes is deliberate: it keeps the
// signature in its original part while ensuring the wire part has a data field.
func configPreservingEmptyTextThoughtSignatures(config *genai.GenerateContentConfig, fallbackProvider genai.ExtrasRequestProvider) *genai.GenerateContentConfig {
	if config == nil {
		config = &genai.GenerateContentConfig{}
	}
	configCopy := *config
	httpOptions := &genai.HTTPOptions{}
	if config.HTTPOptions != nil {
		*httpOptions = *config.HTTPOptions
	}
	httpOptions.ExtrasRequestProvider = providerPreservingEmptyTextThoughtSignatures(httpOptions.ExtrasRequestProvider, fallbackProvider)
	configCopy.HTTPOptions = httpOptions
	return &configCopy
}

// encodeToolSchemas returns tools with each function declaration schema that
// schemacache remembers replaced by its encoding, which genai sends as is
// instead of encoding the schema again: genai marshals the whole request on
// every call, and jsonschema.Schema's MarshalJSON dominates that for small
// tools. The request's own tools are left alone, so callbacks and history
// keep the schemas they set. Unchanged tools and declarations are shared, not
// copied.
func encodeToolSchemas(tools []*genai.Tool) []*genai.Tool {
	var out []*genai.Tool
	for i, t := range tools {
		if t == nil {
			continue
		}
		var decls []*genai.FunctionDeclaration
		for j, d := range t.FunctionDeclarations {
			if d == nil {
				continue
			}
			params, paramsOK := schemacache.Encoded(d.ParametersJsonSchema)
			response, responseOK := schemacache.Encoded(d.ResponseJsonSchema)
			if !paramsOK && !responseOK {
				continue
			}
			if decls == nil {
				decls = slices.Clone(t.FunctionDeclarations)
			}
			encoded := *d
			if paramsOK {
				encoded.ParametersJsonSchema = params
			}
			if responseOK {
				encoded.ResponseJsonSchema = response
			}
			decls[j] = &encoded
		}
		if decls == nil {
			continue
		}
		if out == nil {
			out = slices.Clone(tools)
		}
		withDecls := *t
		withDecls.FunctionDeclarations = decls
		out[i] = &withDecls
	}
	if out == nil {
		return tools
	}
	return out
}

// providerPreservingEmptyTextThoughtSignatures returns an extras provider that
// runs provider, or fallbackProvider when provider is nil, and then restores
// the empty text of thought-signature parts in the body's contents.
//
// The fallback is the client's own provider, which genai drops when it merges
// per-call options. Every request whose body carries contents needs both: a
// cache creation sends the same contents a generation does.
func providerPreservingEmptyTextThoughtSignatures(provider, fallbackProvider genai.ExtrasRequestProvider) genai.ExtrasRequestProvider {
	if provider == nil {
		provider = fallbackProvider
	}
	return func(body map[string]any) map[string]any {
		if provider != nil {
			body = provider(body)
		}
		preserveEmptyTextThoughtSignatureParts(body)
		return body
	}
}

func preserveEmptyTextThoughtSignatureParts(body map[string]any) {
	for _, content := range mapsFromSlice(body["contents"]) {
		for _, part := range mapsFromSlice(content["parts"]) {
			if _, hasSignature := part["thoughtSignature"]; !hasSignature || partHasData(part) {
				continue
			}
			part["text"] = ""
		}
	}
}

func mapsFromSlice(value any) []map[string]any {
	switch values := value.(type) {
	case []map[string]any:
		return values
	case []any:
		maps := make([]map[string]any, 0, len(values))
		for _, value := range values {
			if valueMap, ok := value.(map[string]any); ok {
				maps = append(maps, valueMap)
			}
		}
		return maps
	default:
		return nil
	}
}

func partHasData(part map[string]any) bool {
	for field := range part {
		switch field {
		case "audioMetadata", "audioTranscription", "documentMetadata", "imageMetadata", "mediaProcessing", "mediaResolution", "partMetadata", "speechMetadata", "spreadsheetMetadata", "thought", "thoughtSignature", "videoMetadata":
			continue
		default:
			return true
		}
	}
	return false
}

// maybeAppendUserContent appends a user content, so that model can continue to output.
func (m *geminiModel) maybeAppendUserContent(req *model.LLMRequest) {
	// Ensure turn alternation if the request history ends on a non-user turn.
	// Note: We omit placeholder user prompts when req.Contents is empty to match Python ADK behavior.
	if len(req.Contents) > 0 {
		if last := req.Contents[len(req.Contents)-1]; last != nil && last.Role != "user" {
			req.Contents = append(req.Contents, genai.NewContentFromText(converters.ContinuationPrompt, "user"))
		}
	}
}

// mergeHeadersInterceptor is a http.RoundTripper that merges headers from the request
// with the model's headers before delegating to the base transport.
type mergeHeadersInterceptor struct {
	base http.RoundTripper
}

func (h *mergeHeadersInterceptor) RoundTrip(req *http.Request) (*http.Response, error) {
	for _, headerName := range []string{"x-goog-api-client", "user-agent"} {
		if values := req.Header.Values(headerName); len(values) > 0 {
			req.Header.Set(headerName, strings.Join(values, " "))
		}
	}

	if h.base == nil {
		return http.DefaultTransport.RoundTrip(req)
	}
	return h.base.RoundTrip(req)
}

func (m *geminiModel) GetGoogleLLMVariant() genai.Backend {
	if m == nil || m.client == nil {
		return genai.BackendUnspecified
	}
	return m.client.ClientConfig().Backend
}

// buildLiveClient derives the genai.Client used for Live API connections from
// base, applying ADK's live API version ("v1alpha" on the Gemini API, "v1beta1"
// on Vertex AI, or the version suffix carried by a *.googleapis.com BaseURL)
// while leaving base untouched for unary GenerateContent calls.
func buildLiveClient(ctx context.Context, base *genai.Client) (*genai.Client, error) {
	baseCfg := base.ClientConfig()
	liveBaseURL, liveAPIVersion := normalizeGoogleBaseURLAndAPIVersion(baseCfg.HTTPOptions.BaseURL)
	if liveAPIVersion == "" {
		if baseCfg.Backend == genai.BackendVertexAI {
			liveAPIVersion = defaultVertexLiveAPIVersion
		} else {
			liveAPIVersion = defaultGeminiLiveAPIVersion
		}
	}
	if liveAPIVersion == baseCfg.HTTPOptions.APIVersion && liveBaseURL == baseCfg.HTTPOptions.BaseURL {
		return base, nil
	}
	liveCfg := baseCfg
	liveCfg.HTTPOptions.BaseURL = liveBaseURL
	liveCfg.HTTPOptions.APIVersion = liveAPIVersion
	if baseCfg.HTTPOptions.Headers != nil {
		liveCfg.HTTPOptions.Headers = baseCfg.HTTPOptions.Headers.Clone()
	}
	// genai.NewClient fills Project and Location from GOOGLE_CLOUD_* env vars
	// even on the Gemini API backend, and leaves caller Credentials intact when
	// filling APIKey from the environment, then rejects those combinations when
	// the resolved config is passed back in.
	if liveCfg.Backend != genai.BackendVertexAI {
		liveCfg.Project = ""
		liveCfg.Location = ""
		liveCfg.Credentials = nil
	}
	return genai.NewClient(ctx, &liveCfg)
}

// normalizeGoogleBaseURLAndAPIVersion extracts an API version path suffix from
// a *.googleapis.com base URL when present and has no query or fragment,
// returning the normalized base URL with path "/" and the extracted version.
// Non-Google URLs, URLs with userinfo, queries, or fragments, and URLs without
// a version path suffix are returned unchanged with an empty version.
func normalizeGoogleBaseURLAndAPIVersion(rawURL string) (string, string) {
	u, err := url.Parse(rawURL)
	if err != nil || !isGoogleAPIHost(u) {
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

func isGoogleAPIHost(u *url.URL) bool {
	if u.User != nil {
		return false
	}
	const suffix = ".googleapis.com"
	host := u.Hostname()
	if len(host) < len(suffix) || host[0] == '.' || strings.Contains(host, "..") || !strings.EqualFold(host[len(host)-len(suffix):], suffix) {
		return false
	}
	for i := range len(host) {
		if c := host[i]; !('a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || '0' <= c && c <= '9' || c == '-' || c == '.') {
			return false
		}
	}
	return true
}

// Client returns the model's [genai.Client] for Live API connections, deriving
// it lazily on first call and falling back to the base client if derivation
// fails.
func (m *geminiModel) Client() *genai.Client {
	if m == nil {
		return nil
	}
	m.liveClientOnce.Do(func() {
		if m.buildLive != nil {
			if c, err := m.buildLive(); err == nil {
				m.liveClient = c
				return
			}
		}
		m.liveClient = m.client
	})
	return m.liveClient
}

func (m *geminiModel) Capabilities() model.Capabilities {
	if m == nil {
		return model.Capabilities{}
	}
	return model.Capabilities{
		AcceptsOutputSchemaAndTools: !googlellm.IsGeminiModel(m.name) ||
			(m.GetGoogleLLMVariant() == genai.BackendVertexAI && googlellm.IsGemini2OrAbove(m.name)),
	}
}

var (
	_ googlellm.GoogleLLM = &geminiModel{}
	_ model.LLM           = &geminiModel{}
)
