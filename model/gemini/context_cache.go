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
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
)

// The defaults model.ContextCacheConfig documents for its zero fields.
const (
	defaultCacheIntervals = 10
	defaultCacheTTL       = 30 * time.Minute
)

// The smallest explicit cache each named Gemini model family accepts. For a
// tuned model or endpoint whose name does not say its family, the server is
// left to decide.
const (
	gemini25MinCacheTokens = 2048
	gemini3MinCacheTokens  = 4096
)

// cacheCleanupTimeout bounds deleting a cache once the request that decided
// to delete it has ended, possibly by cancellation.
const cacheCleanupTimeout = 30 * time.Second

// mediaPartChars matches Gemini's minimum image/media token allowance (258
// tokens at ~4 characters per token) so binary parts contribute to the
// character share in estimatePrefixTokens.
const mediaPartChars = 258 * 4

// contextCache manages the explicit context caches of one model request,
// following adk-python's GeminiContextCacheManager
// (models/gemini_context_cache_manager.py).
//
// A cache holds the system instruction, the tools and their config, and a
// prefix of the contents: everything before the trailing run of user
// contents, which is the turn being answered. It is created only once two
// consecutive requests of an agent agree on that prefix, sized by what the
// earlier request cost, and only when the prefix reaches the model's minimum
// cache size: 2048 tokens for Gemini 2.5 and 4096 for Gemini 3. It is reused
// until it expires, has served CacheIntervals invocations, or the prefix
// changes. The state that carries it from one request to the next is the
// model.CacheMetadata on each response.
//
// It differs from adk-python in these ways, each deliberate:
//
//   - The cached fields are left on the caller's request. A copy without them
//     is sent, because the flow and its telemetry read the request after the
//     model call.
//   - Under a runner nothing is deleted during the call. The caches it created
//     or stopped using are settled once the invocation has ended, against the
//     session as its store holds it, keeping those an agent's latest stored
//     record names. adk-python deletes a cache it
//     stops using before the call, so a call whose response is never stored
//     leaves the session naming a cache that no longer exists, and a cache it
//     creates for a response that is never stored stays until its TTL runs
//     out.
//   - A request naming a cache the provider no longer holds is sent again
//     without it. adk-python returns the error, so the turn fails, and every
//     later turn until the recorded expiry does the same.
//   - A request that already names a cache in its config is sent as it is.
//     adk-python replaces that cache with its own.
//   - The caller of an agent tool keeps caching to itself: the agent tool's
//     own runner has no ContextCache config, so its agent runs uncached.
//     adk-python passes the caller's config on, with the TTL capped at five
//     minutes (tools/agent_tool.py).
//   - A cache that cannot be created or deleted is reported on the
//     create_cache or delete_cache span, which records the error, rather than
//     in a warning log, since ADK Go library code has no logger. adk-python
//     has no delete_cache span. The request goes ahead uncached, as in
//     adk-python.
type contextCache struct {
	client *genai.Client
	// model is the name the request is sent to, which explicit caches are
	// specific to.
	model string
	// trackingHeader returns the labels that identify ADK on a cache call
	// sent with the given options, as on the model calls.
	trackingHeader func(*genai.HTTPOptions) string
}

// cachePlan is what prepare decided for one request.
type cachePlan struct {
	// req is the request to send.
	req *model.LLMRequest
	// metadata is what to record on the response, nil when caching does not
	// apply to the request.
	metadata *model.CacheMetadata
	// created names a cache made for this request, which only a stored
	// response can record.
	created string
	// stale names a cache this request stopped using, which the session goes
	// on naming until a stored response replaces that record.
	stale string
}

// fingerprintOnly returns m without the fields of an active cache, recording
// only the prefix it fingerprints.
func fingerprintOnly(m *model.CacheMetadata) *model.CacheMetadata {
	return &model.CacheMetadata{Fingerprint: m.Fingerprint, ContentsCount: m.ContentsCount}
}

// isMissingCacheError reports whether err is the provider rejecting a request
// because the cache it names does not exist. The Gemini API answers 404 or,
// for a name it cannot resolve, 403 with a message naming the cached content.
func isMissingCacheError(err error) bool {
	var apiErr genai.APIError
	if !errors.As(err, &apiErr) {
		return false
	}
	switch apiErr.Code {
	case http.StatusNotFound:
		return true
	case http.StatusForbidden:
		return strings.Contains(strings.ToLower(apiErr.Message), "cachedcontent")
	default:
		return false
	}
}

// explicitCachingUnsupportedPhrases are lowercased substrings from provider
// API errors stating that a model does not support explicit context caching,
// matching adk-python's _EXPLICIT_CACHING_UNSUPPORTED_SUBSTRINGS.
var explicitCachingUnsupportedPhrases = []string{
	"does not support explicit context caching",
	"explicit caching is not supported for ",
	"is not supported for context caching",
}

type explicitCachingRefusalKey struct {
	scope cacheScope
	model string
}

// modelsWithoutExplicitCaching remembers (scope, model) pairs whose provider
// reported no support for explicit context caching, so later requests and model
// instances skip create calls rather than failing on every turn.
var modelsWithoutExplicitCaching sync.Map // map[explicitCachingRefusalKey]struct{}

// isExplicitCachingUnsupported reports whether err is a provider API error
// stating that the model does not support explicit context caching.
//
// Unlike adk-python's _is_explicit_caching_unsupported
// (models/gemini_context_cache_manager.py), which matches str(error).lower()
// on any exception, this inspects only genai.APIError.Message so non-API or
// transport errors cannot permanently disable caching for a model.
func isExplicitCachingUnsupported(err error) bool {
	var apiErr genai.APIError
	if !errors.As(err, &apiErr) {
		return false
	}
	msg := strings.ToLower(apiErr.Message)
	for _, phrase := range explicitCachingUnsupportedPhrases {
		if strings.Contains(msg, phrase) {
			return true
		}
	}
	return false
}

// prepare decides which cache req uses, creating a cache on the provider when
// one is due.
func (c *contextCache) prepare(ctx context.Context, req *model.LLMRequest) cachePlan {
	if req.Config.CachedContent != "" {
		return cachePlan{req: req}
	}
	scope := scopeFor(c.client.ClientConfig())
	fp := newFingerprinter(req, c.model, scope)
	old := req.CacheMetadata
	if old == nil {
		// No earlier prefix to compare against, so nothing is created yet.
		return cachePlan{req: req, metadata: fp.metadataFor(countContentsToCache(req.Contents))}
	}

	oldPrefix := fp.of(old.ContentsCount)
	if c.isValid(ctx, req, oldPrefix) {
		m := *old
		return cachePlan{req: applyCache(req, old.CacheName, old.ContentsCount), metadata: &m}
	}

	plan := cachePlan{req: req}
	if old.Active() {
		plan.stale = old.CacheName
	}
	if oldPrefix == "" || oldPrefix != old.Fingerprint {
		// The prefix changed. Start over from this request's prefix, which
		// leaves out its trailing user contents, such as a dynamic
		// instruction, so that they cannot break the next comparison.
		plan.metadata = fp.metadataFor(countContentsToCache(req.Contents))
		return plan
	}

	count := max(old.ContentsCount, countContentsToCache(req.Contents))
	created := c.createCache(ctx, req, scope, count, fp.of(count))
	if created == nil {
		// No cache, for example because the prefix is still below the
		// model's minimum. Keep the longest stable prefix for the next
		// attempt.
		plan.metadata = fp.metadataFor(count)
		return plan
	}
	plan.req = applyCache(req, created.CacheName, count)
	plan.metadata = created
	plan.created = created.CacheName
	return plan
}

// isValid reports whether req can use the active cache its metadata names:
// the cache has not expired, has not served more than CacheIntervals
// invocations, and holds the prefix req still has, whose fingerprint is
// prefix.
func (c *contextCache) isValid(ctx context.Context, req *model.LLMRequest, prefix string) bool {
	m := req.CacheMetadata
	if !m.Active() {
		return false
	}
	if !platform.Now(ctx).Before(m.ExpireTime) {
		return false
	}
	if m.InvocationsUsed > cacheIntervals(req.CacheConfig) {
		return false
	}
	return prefix != "" && prefix == m.Fingerprint
}

// track hands the named cache to the invocation's ledger, which deletes it
// once the invocation ends unless an agent's latest stored record names it.
func (c *contextCache) track(ledger *llminternal.ContextCacheLedger, name string) {
	if name == "" {
		return
	}
	ledger.Track(name, func(ctx context.Context) { c.deleteCache(ctx, name) })
}

// finish deletes the cache plan leaves behind when no runner settles it:
// the cache it stopped using once a complete response reached the caller, and
// the cache it created when none did.
func (c *contextCache) finish(ctx context.Context, plan cachePlan, responded bool) {
	if responded {
		c.deleteCache(ctx, plan.stale)
	} else {
		c.deleteCache(ctx, plan.created)
	}
}

// deleteCache deletes the named cache. It runs once the request that decided
// to delete it has ended, possibly by cancellation, so it uses a context that
// outlives one. A failure is recorded on its delete_cache span and otherwise
// ignored: the cache expires on its own when its TTL runs out. A cache the
// provider no longer holds is not a failure, since the delete wanted it gone.
func (c *contextCache) deleteCache(ctx context.Context, name string) {
	if name == "" {
		return
	}
	ctx, span := telemetry.StartDeleteCacheSpan(context.WithoutCancel(ctx), name)
	defer span.End()
	ctx, cancel := context.WithTimeout(ctx, cacheCleanupTimeout)
	defer cancel()
	_, err := c.client.Caches.Delete(ctx, name, &genai.DeleteCachedContentConfig{HTTPOptions: c.httpOptions(nil)})
	if isMissingCacheError(err) {
		// Expired, deleted elsewhere, or the cache a request just found
		// missing.
		return
	}
	telemetry.RecordError(span, err)
}

// httpOptions returns a copy of base, or new options when base is nil, with
// ADK's tracking headers added. A copy, because genai writes into the options
// it is given and base is shared by every request of the runner.
func (c *contextCache) httpOptions(base *genai.HTTPOptions) *genai.HTTPOptions {
	out := &genai.HTTPOptions{}
	if base != nil {
		*out = *base
	}
	out.Headers = out.Headers.Clone()
	if out.Headers == nil {
		out.Headers = http.Header{}
	}
	value := c.trackingHeader(out)
	out.Headers.Set("x-goog-api-client", value)
	out.Headers.Set("user-agent", value)
	return out
}

// countContentsToCache returns how many leading contents a cache holds:
// everything before the trailing run of user contents.
func countContentsToCache(contents []*genai.Content) int {
	n := len(contents)
	for n > 0 && contents[n-1] != nil && contents[n-1].Role == genai.RoleUser {
		n--
	}
	return n
}

// cacheScope names the backend that owns explicit caches, since a cache made
// under one project or endpoint cannot serve a request sent to another.
type cacheScope struct {
	Backend  string `json:"backend"`
	Project  string `json:"project,omitempty"`
	Location string `json:"location,omitempty"`
	BaseURL  string `json:"baseUrl,omitempty"`
}

func scopeFor(cfg genai.ClientConfig) cacheScope {
	s := cacheScope{Backend: "gemini", BaseURL: cfg.HTTPOptions.BaseURL}
	if cfg.Backend == genai.BackendVertexAI {
		s.Backend = "vertex"
		s.Project = cfg.Project
		s.Location = cfg.Location
	}
	return s
}

// fingerprintData is what a fingerprint hashes. Its field order fixes the
// encoding, and encoding/json sorts map keys, so equal prefixes encode alike.
type fingerprintData struct {
	Model             string            `json:"model"`
	Scope             cacheScope        `json:"cacheScope"`
	SystemInstruction *genai.Content    `json:"systemInstruction,omitempty"`
	Tools             []json.RawMessage `json:"tools,omitempty"`
	ToolConfig        *genai.ToolConfig `json:"toolConfig,omitempty"`
	Contents          []*genai.Content  `json:"cachedContents,omitempty"`
}

// fingerprinter fingerprints prefixes of one request. The tools are encoded
// once, since a request is fingerprinted at up to two lengths and a large
// toolset is most of the cost.
type fingerprinter struct {
	req  *model.LLMRequest
	data fingerprintData
	// ok is false when the request cannot be encoded.
	ok bool
}

func newFingerprinter(req *model.LLMRequest, modelName string, scope cacheScope) *fingerprinter {
	tools, err := canonicalTools(req.Config.Tools)
	return &fingerprinter{
		req: req,
		data: fingerprintData{
			Model:             modelName,
			Scope:             scope,
			SystemInstruction: req.Config.SystemInstruction,
			Tools:             tools,
			ToolConfig:        req.Config.ToolConfig,
		},
		ok: err == nil,
	}
}

// of returns a short hash of the model, the backend, the system instruction,
// the tools and their config, and the first count contents. A reordered tool
// list, or reordered function declarations within a tool, fingerprints the
// same. It returns "" when the request cannot be encoded, which matches no
// fingerprint and so keeps the request uncached.
func (f *fingerprinter) of(count int) string {
	if !f.ok {
		return ""
	}
	data := f.data
	if count > 0 {
		data.Contents = f.req.Contents[:min(count, len(f.req.Contents))]
	}
	encoded, err := json.Marshal(data)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(encoded)
	return hex.EncodeToString(sum[:])[:16]
}

// metadataFor returns fingerprint-only metadata for the first count contents.
func (f *fingerprinter) metadataFor(count int) *model.CacheMetadata {
	return &model.CacheMetadata{Fingerprint: f.of(count), ContentsCount: count}
}

// canonicalTools encodes tools with each tool's function declarations sorted
// by name and the tools sorted by their encoding.
func canonicalTools(tools []*genai.Tool) ([]json.RawMessage, error) {
	out := make([]json.RawMessage, 0, len(tools))
	for _, t := range tools {
		if t == nil {
			continue
		}
		sorted := *t
		sorted.FunctionDeclarations = slices.SortedStableFunc(slices.Values(t.FunctionDeclarations), func(a, b *genai.FunctionDeclaration) int {
			return cmp.Compare(declarationName(a), declarationName(b))
		})
		encoded, err := json.Marshal(&sorted)
		if err != nil {
			return nil, err
		}
		out = append(out, encoded)
	}
	slices.SortFunc(out, func(a, b json.RawMessage) int { return strings.Compare(string(a), string(b)) })
	return out, nil
}

func declarationName(d *genai.FunctionDeclaration) string {
	if d == nil {
		return ""
	}
	return d.Name
}

// createCache creates a cache holding the first count contents of req, along
// with its system instruction, tools and tool config, and returns its metadata
// with fingerprint as the prefix's. It returns nil, creating nothing, when the
// provider has already refused explicit context caching for this backend and
// model, when no earlier prompt size is known, when that prompt was below
// MinTokens, when the prefix is estimated to fall below the model's minimum
// cache size, or when the call fails, which its create_cache span records.
func (c *contextCache) createCache(ctx context.Context, req *model.LLMRequest, scope cacheScope, count int, fingerprint string) *model.CacheMetadata {
	refusalKey := explicitCachingRefusalKey{scope: scope, model: c.model}
	if _, unsupported := modelsWithoutExplicitCaching.Load(refusalKey); unsupported {
		return nil
	}
	if req.PreviousPromptTokenCount <= 0 || fingerprint == "" {
		return nil
	}
	cfg := req.CacheConfig
	if req.PreviousPromptTokenCount < cfg.MinTokens {
		return nil
	}
	// The earlier prompt's count covers every content, but only the prefix
	// is cached. On a long conversation that count clears the model's
	// minimum while the prefix does not, and the provider then rejects the
	// cache.
	if floor := minCacheTokens(c.model); floor > 0 && estimatePrefixTokens(req, count) < floor {
		return nil
	}

	ttl := cacheTTL(cfg)
	createOpts := c.httpOptions(cfg.CreateHTTPOptions)
	// The cache holds the same contents a generation sends, so its body needs
	// the same request-body handling: the caller's or client's extras provider,
	// and the go-genai#931 workaround for parts that carry only a signature.
	createOpts.ExtrasRequestProvider = providerPreservingEmptyTextThoughtSignatures(createOpts.ExtrasRequestProvider, c.client.ClientConfig().HTTPOptions.ExtrasRequestProvider)
	createCfg := &genai.CreateCachedContentConfig{
		HTTPOptions:       createOpts,
		TTL:               ttl,
		DisplayName:       fmt.Sprintf("adk-cache-%d-%dcontents", platform.Now(ctx).Unix(), count),
		SystemInstruction: req.Config.SystemInstruction,
		Tools:             req.Config.Tools,
		ToolConfig:        req.Config.ToolConfig,
	}
	if count > 0 {
		createCfg.Contents = contentsForBackend(req.Contents[:count], c.client.ClientConfig().Backend)
	}
	ctx, span := telemetry.StartCreateCacheSpan(ctx, telemetry.StartCreateCacheSpanParams{Model: c.model, ContentsCount: count, TTL: ttl})
	defer span.End()
	cached, err := c.client.Caches.Create(ctx, c.model, createCfg)
	if err == nil && (cached == nil || cached.Name == "") {
		err = errors.New("the cache service returned no cache name")
	}
	if err != nil {
		telemetry.TraceCreateCacheResult(span, "", err)
		if isExplicitCachingUnsupported(err) {
			modelsWithoutExplicitCaching.Store(refusalKey, struct{}{})
		}
		return nil
	}
	telemetry.TraceCreateCacheResult(span, cached.Name, nil)

	createdAt := platform.Now(ctx)
	expireTime := cached.ExpireTime
	if expireTime.IsZero() {
		expireTime = createdAt.Add(ttl)
	}
	return &model.CacheMetadata{
		CacheName:       cached.Name,
		ExpireTime:      expireTime,
		InvocationsUsed: 1,
		CreatedAt:       createdAt,
		Fingerprint:     fingerprint,
		ContentsCount:   count,
	}
}

// applyCache returns a copy of req that uses the named cache, which holds the
// first count contents. The copy leaves out the system instruction, tools and
// tool config, which the provider rejects alongside a cache, and the cached
// contents. It always keeps the last content, because a request with no
// contents is rejected.
func applyCache(req *model.LLMRequest, name string, count int) *model.LLMRequest {
	out := *req
	cfg := *req.Config
	cfg.SystemInstruction = nil
	cfg.Tools = nil
	cfg.ToolConfig = nil
	cfg.CachedContent = name
	out.Config = &cfg
	out.Contents = req.Contents[min(count, max(len(req.Contents)-1, 0)):]
	return &out
}

// minCacheTokens returns the smallest explicit cache the named model accepts,
// or 0 when its name does not say.
func minCacheTokens(modelName string) int32 {
	name := modelName[strings.LastIndex(modelName, "/")+1:]
	switch {
	case strings.HasPrefix(name, "gemini-2.5-"):
		return gemini25MinCacheTokens
	case strings.HasPrefix(name, "gemini-3"):
		return gemini3MinCacheTokens
	default:
		return 0
	}
}

// estimatePrefixTokens estimates the size of what a cache of the first count
// contents would hold. The only real count is PreviousPromptTokenCount, which
// covers the whole earlier prompt, so it is scaled by the prefix's share of
// the request's characters.
//
// adk-python scales by the same share but counts tools by their encoding with
// null fields included, which weighs them more. The two can disagree about a
// prefix within a few percent of the minimum, and the provider has the final
// word either way.
func estimatePrefixTokens(req *model.LLMRequest, count int) int32 {
	full := req.PreviousPromptTokenCount
	fixed := contentChars(req.Config.SystemInstruction)
	for _, t := range req.Config.Tools {
		if encoded, err := json.Marshal(t); err == nil {
			fixed += len(encoded)
		}
	}
	prefix, total := fixed, fixed
	for i, content := range req.Contents {
		chars := contentChars(content)
		total += chars
		if i < count {
			prefix += chars
		}
	}
	if total == 0 {
		// Nothing to measure the share by, for example an empty part.
		// The real count is a better guess than skipping the cache.
		return full
	}
	return int32(float64(full) * float64(prefix) / float64(total))
}

func contentChars(content *genai.Content) int {
	if content == nil {
		return 0
	}
	chars := 0
	for _, part := range content.Parts {
		chars += partChars(part)
	}
	return chars
}

func partChars(part *genai.Part) int {
	if part == nil {
		return 0
	}
	chars := len(part.Text)
	if fc := part.FunctionCall; fc != nil {
		chars += len(fc.Name) + jsonMapChars(fc.Args)
	}
	if fr := part.FunctionResponse; fr != nil {
		chars += len(fr.Name) + jsonMapChars(fr.Response)
		for _, p := range fr.Parts {
			if p != nil && (p.InlineData != nil || p.FileData != nil) {
				chars += mediaPartChars
			}
		}
	}
	if part.InlineData != nil || part.FileData != nil {
		chars += mediaPartChars
	}
	if part.ExecutableCode != nil {
		chars += len(part.ExecutableCode.Code)
	}
	if part.CodeExecutionResult != nil {
		chars += len(part.CodeExecutionResult.Output)
	}
	return chars
}

func jsonMapChars(m map[string]any) int {
	if len(m) == 0 {
		return 0
	}
	encoded, err := json.Marshal(m)
	if err != nil {
		// Unlike Python's str(), fmt.Sprint has no cycle detection and calls
		// String methods, so a map json.Marshal rejects is not sized.
		return 0
	}
	return len(encoded)
}

func cacheIntervals(cfg *model.ContextCacheConfig) int {
	if cfg.CacheIntervals == 0 {
		return defaultCacheIntervals
	}
	return cfg.CacheIntervals
}

func cacheTTL(cfg *model.ContextCacheConfig) time.Duration {
	if cfg.TTL == 0 {
		return defaultCacheTTL
	}
	return cfg.TTL
}
