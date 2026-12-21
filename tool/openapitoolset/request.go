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

package openapitoolset

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"mime/multipart"
	"net"
	"net/http"
	"net/url"
	"os"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/urlvalidator"
	"google.golang.org/adk/v2/internal/version"
	"google.golang.org/adk/v2/tool/toolauth"
)

// Run executes the HTTP operation with args (expected map[string]any or nil).
//
// Preconditions: t must be constructed by New or NewTool (else returns ErrInvalidToolConfig);
// args is nil or map[string]any. If the tool's AuthScheme requires reading or requesting
// user credentials in session state, ctx must be non-nil. A serviceAccount credential
// requires ServiceAccount != nil, Audience when UseIDToken is true, and either
// UseDefaultCredential or ServiceAccountCredential != nil with non-empty Scopes when
// requesting an access token.
//
// Postconditions:
//   - For any non-nil AuthScheme with ctx != nil, checks session state under the derived
//     credential key before consulting AuthCredential or authflow.GetAuthResponse, and
//     persists answers from authflow.GetAuthResponse (without ClientSecret when OAuth2 != nil)
//     under that key.
//   - When nothing is stored, the client has not answered, and either no credential is
//     configured under an apiKey or http scheme or the configured credential under an
//     oauth2/openIdConnect scheme is an OAuth2 client with a ClientID and no access token,
//     asks the client for one via authflow.RequestCredential and returns {"pending": true,
//     "message": "Needs your authorization to access your data."} without sending an HTTP
//     request. Under an oauth2/openIdConnect scheme, a configured credential that is nil,
//     has no OAuth2, or has an empty ClientID returns an error wrapping
//     ErrMissingAuthCredential instead.
//   - Proactively refreshes expired OAuth2/OIDC credentials that hold a RefreshToken and a
//     ClientID when the scheme names a token endpoint and the client authentication method
//     is supported (see the package documentation), persisting updates for stored
//     credentials and leaving state untouched for configured credentials. Without those,
//     and on token-endpoint failures (unless ctx is canceled or its deadline passes), the
//     existing access token is sent without modifying state.
//   - Exchanges serviceAccount credentials for bearer tokens (cached per toolset or
//     standalone tool until 300 s before expiry; the token request ends when ctx does and
//     after 120 s at the latest, and the call then fails) and applies configured
//     HTTP.AdditionalHeaders with any exchanged AdditionalHeaders (such as
//     x-goog-user-project) overlaid.
//   - Any HTTP response with status != 401 resets spent recovery budgets to 0.
//   - On a 401 with empty or "invalid_token" WWW-Authenticate challenge when a credential
//     was attached and ctx != nil, one caller per (session, credential) claims recovery:
//     for a stored credential holding a RefreshToken, attempts one forced refresh (budget 1;
//     when spent, the 401 is reported) and retries the call once if a new access token
//     arrives; otherwise, for an OAuth2/OIDC scheme whose configured client has a ClientID
//     (budget 1), requests re-authorization via authflow.RequestCredential, evicts the
//     stored credential, and returns {"pending": true, "message": "Needs your authorization
//     to access your data."}; when the re-authorization budget is spent, returns the
//     non-retryable error map; any other tool reports the 401.
//   - When AllowPrivateNetworkAccess is false (the default), validates the target URL
//     (refusing non-HTTP(S) schemes, malformed authorities, blocked hostnames, zoned
//     IPv6 literals, and non-global IPs with a model-facing {"error": ...} map), pins
//     direct requests to vetted resolved IPs with Host and TLS SNI preserved, and
//     disables automatic redirect following even when HTTPClient enables redirects.
//     When HTTPClient and TLSConfig are nil and a default Google client certificate is
//     active, https://*.googleapis.com requests present the client certificate and route
//     to *.mtls.googleapis.com before URL screening and IP pinning.
//   - All other 401s, path errors, blocked targets, refused cookie values, HTTP timeouts,
//     and non-2xx statuses return the model-facing {"error": ...} map; that of a non-2xx response
//     ends with "Status Code: <n>, <text>". A 2xx response returns its decoded JSON when
//     its bytes are JSON text in UTF-8, UTF-16 or UTF-32, told apart by its first bytes
//     whatever its Content-Type says, and {"text": <text>} otherwise. The text is the body
//     decoded with the charset its Content-Type declares, UTF-8 when it declares none or
//     one the tool does not know; bytes the charset cannot decode become U+FFFD.
//   - Cookie parameters are sent in one Cookie header as name=value pairs joined with
//     "; ", in declaration order, followed by an apiKey credential sent in a cookie, which
//     also takes the place of a cookie parameter with its name. Values are not quoted. A
//     cookie parameter whose value holds ';', a space, a control character (tab included)
//     or a non-ASCII character returns the error map and sends no request. A Cookie header from
//     another source (DefaultHeaders, HeaderProvider, a credential's AdditionalHeaders, or
//     a header parameter named Cookie) is sent alone, and the cookie parameters are then
//     neither sent nor checked. A header parameter named Cookie, in any case, is not sent
//     when the call sends an apiKey credential in a cookie.
//
// Failures: returns (nil, err) on invalid tool/args type, missing context for interactive
// auth, an OAuth2/OIDC scheme without a configured client to ask with or a missing or
// failing serviceAccount exchange (wrapping ErrMissingAuthCredential),
// invalid credential configuration or corrupt stored credential value (wrapping
// ErrInvalidAuthConfig), session state get/set errors, HeaderProvider error,
// invalid request body or query parameter value that cannot be encoded, unreadable or empty
// CABundlePath on the default client, context cancellation, or non-timeout transport failure
// (URL credentials/query stripped).
// Safe for concurrent use.
func (t *RESTAPITool) Run(ctx agent.Context, args any) (map[string]any, error) {
	v, err := t.run(ctx, args)
	if err != nil {
		return nil, err
	}
	if m, ok := v.(map[string]any); ok {
		return m, nil
	}
	return map[string]any{"result": v}, nil
}

// RunRaw executes the HTTP operation like [RESTAPITool.Run] but returns the raw decoded
// 2xx JSON value (such as []any, scalar, or nil) without wrapping non-maps in {"result": v}.
// A 2xx body that is not JSON text returns {"text": <text>}, decoded as Run decodes it.
// Preconditions, postconditions, failures, and concurrency safety match [RESTAPITool.Run].
func (t *RESTAPITool) RunRaw(ctx agent.Context, args any) (any, error) {
	return t.run(ctx, args)
}

func (t *RESTAPITool) run(ctx agent.Context, args any) (any, error) {
	if !t.valid() {
		return nil, fmt.Errorf("%w: the tool was not built by New or NewTool", ErrInvalidToolConfig)
	}
	argMap, ok := args.(map[string]any)
	if !ok && args != nil {
		return nil, fmt.Errorf("openapitoolset: expected map[string]any arguments, got %T", args)
	}
	h := t.authHandler()
	prep, err := h.prepare(ctx)
	if err != nil {
		return nil, err
	}
	if prep.pending {
		return map[string]any{"pending": true, "message": pendingMessage}, nil
	}
	params := t.params
	callArgs := applyDefaultArgs(t.params, argMap)
	authParam, authValue, err := credentialToParam(prep.scheme, prep.credential)
	if err != nil {
		return nil, err
	}
	if authParam != nil {
		// The credential comes last so that it replaces a declared parameter
		// with the same name and location.
		params = append(slices.Clone(t.params), *authParam)
		callArgs[authParam.pyName] = authValue
	}

	reqCtx := context.Background()
	var providerCtx agent.ReadonlyContext
	if ctx != nil {
		reqCtx = ctx
		providerCtx = ctx
	}
	prepared, err := t.buildHTTPRequest(reqCtx, params, callArgs, prep.credential, providerCtx)
	if invalid, ok := errors.AsType[*inputValidationError](err); ok {
		return formatErrorResponse(t.name, invalid.msg), nil
	}
	if err != nil {
		return nil, err
	}
	var (
		resp    *httpResponse
		failure any
	)
	if t.httpClient != nil {
		if !t.allowPrivateNetworkAccess {
			validated, err := t.validateTarget(reqCtx, prepared.target)
			if invalid, ok := errors.AsType[*inputValidationError](err); ok {
				return formatErrorResponse(t.name, invalid.msg), nil
			}
			if err != nil {
				return nil, err
			}
			resp, failure, err = t.sendProtected(t.httpClient, prepared.req, prepared.body, validated, nil)
			if err != nil || failure != nil {
				return failure, err
			}
		} else {
			resp, failure, err = executeHTTP(t.httpClient, prepared.req, t.name)
			if err != nil || failure != nil {
				return failure, err
			}
		}
	} else {
		effectiveTLS, mtlsActive, err := t.resolveDefaultTLS(prepared.rawBase)
		if err != nil {
			return nil, err
		}
		if !t.allowPrivateNetworkAccess {
			if mtlsActive {
				if err := rewritePreparedToMTLS(&prepared); err != nil {
					if invalid, ok := errors.AsType[*inputValidationError](err); ok {
						return formatErrorResponse(t.name, invalid.msg), nil
					}
					return nil, err
				}
			}
			validated, err := t.validateTarget(reqCtx, prepared.target)
			if invalid, ok := errors.AsType[*inputValidationError](err); ok {
				return formatErrorResponse(t.name, invalid.msg), nil
			}
			if err != nil {
				return nil, err
			}
			client, cleanup := t.defaultClient(effectiveTLS, mtlsActive, false)
			defer cleanup()
			resp, failure, err = t.sendProtected(client, prepared.req, prepared.body, validated, effectiveTLS)
			if err != nil || failure != nil {
				return failure, err
			}
		} else {
			client, cleanup := t.defaultClient(effectiveTLS, mtlsActive, mtlsActive)
			defer cleanup()
			req := withRequestInfo(prepared.req, RequestInfo{
				CheckRedirect: refuseRedirect,
				TLSConfig:     cloneTLSConfig(effectiveTLS),
			})
			resp, failure, err = executeHTTP(client, req, t.name)
			if err != nil || failure != nil {
				return failure, err
			}
		}
	}

	// Recovery bookkeeping needs the session state, so a call without a
	// context or a scheme keeps none.
	tracked := ctx != nil && h.scheme != nil
	var storeKey string
	if tracked {
		if storeKey, err = derivedStoreKey(h.scheme, h.rawCred); err != nil {
			return nil, err
		}
	}
	if resp.status != http.StatusUnauthorized {
		// Any status but 401 shows the credential got past authentication.
		if tracked {
			if err := h.noteSuccessfulCall(ctx, storeKey); err != nil {
				return nil, err
			}
		}
		return resp.result(t.name), nil
	}
	if !tracked || prep.credential == nil || !tokenRejected(resp.header) {
		return resp.statusError(t.name), nil
	}
	return t.recoverFromUnauthorized(ctx, args, &h, storeKey, resp)
}

// tokenRejected reports whether the WWW-Authenticate challenge of a 401
// blames the token: it names invalid_token in any case, or there is none.
// Other challenges, such as insufficient_scope, would ask the user again for
// the scopes that just failed.
func tokenRejected(header http.Header) bool {
	challenge := strings.ToLower(strings.Join(header.Values("WWW-Authenticate"), ", "))
	return challenge == "" || strings.Contains(challenge, "invalid_token")
}

// recoverFromUnauthorized runs the recovery from a 401 to a call that sent a
// credential, under the claim of h.claimRecovery so that one call per session
// and credential recovers. The claim covers the retry too: a retry that gets
// a 401 again finds the claim taken and reports it instead of recursing. A
// call refused the claim reports the 401 at once.
func (t *RESTAPITool) recoverFromUnauthorized(ctx agent.Context, args any, h *toolAuthHandler, storeKey string, resp *httpResponse) (result any, err error) {
	claimed, release, err := h.claimRecovery(ctx, storeKey)
	if err != nil {
		return nil, err
	}
	if !claimed {
		return resp.statusError(t.name), nil
	}
	defer func() {
		if rerr := release(); rerr != nil && err == nil {
			result, err = nil, rerr
		}
	}()
	outcome, err := h.handleUnauthorizedError(ctx, storeKey)
	if err != nil {
		return nil, err
	}
	switch outcome {
	case recoveryRefreshed:
		return t.run(ctx, args)
	case recoveryReauthRequested:
		return map[string]any{"pending": true, "message": pendingMessage}, nil
	case recoveryReauthLimitReached:
		return map[string]any{"error": fmt.Sprintf("Tool %s execution failed. The user already re-authorized this connection and the API still rejected the credential, so retrying will not help. Report this to the user and suggest checking the application's access or permission settings. Status Code: %d, %s", t.name, resp.status, resp.text())}, nil
	default:
		return resp.statusError(t.name), nil
	}
}

// inputValidationError is an argument the model can correct; Run reports it
// in the error map rather than as a Go error.
type inputValidationError struct{ msg string }

func (e *inputValidationError) Error() string { return e.msg }

// formatErrorResponse returns the error map the model reads for a failed call.
func formatErrorResponse(toolName, msg string) map[string]any {
	return map[string]any{"error": fmt.Sprintf("Tool %s execution failed. Analyze this execution error and your inputs. Retry with adjustments if applicable. But make sure don't retry more than 3 times. Execution Error: %s", toolName, msg)}
}

// applyDefaultArgs returns a copy of args with the default of every required
// parameter the call leaves out. args itself is not changed.
func applyDefaultArgs(params []apiParam, args map[string]any) map[string]any {
	out := maps.Clone(args)
	if out == nil {
		out = map[string]any{}
	}
	for _, p := range params {
		if _, ok := out[p.pyName]; ok || !p.required || !p.hasDefault {
			continue
		}
		out[p.pyName] = toPlainValue(p.defaultVal)
	}
	return out
}

// bodyField is one property of an object request body, in parameter order.
type bodyField struct {
	name  string
	value any
}

// preparedRequest holds the built HTTP request, its unencoded target URL
// when SSRF protection is active, and the encoded body bytes for retry rewind.
type preparedRequest struct {
	req     *http.Request
	target  urlvalidator.RequestTarget
	rawBase string
	body    []byte
}

// buildHTTPRequest builds the request for one call. The configured
// credential's additional headers are sent with those of cred, the credential
// the call sends, laid over them, so a header from a service-account exchange
// such as x-goog-user-project reaches the API without dropping configured
// ones. A path argument or target URL the model must correct is returned as an
// *inputValidationError.
func (t *RESTAPITool) buildHTTPRequest(ctx context.Context, params []apiParam, args map[string]any, cred *toolauth.Credential, providerCtx agent.ReadonlyContext) (preparedRequest, error) {
	header := http.Header{}
	header.Set("User-Agent", "google-adk/"+version.Version+" (tool: "+t.name+")")
	for _, c := range []*toolauth.Credential{t.authCredential, cred} {
		if c == nil || c.HTTP == nil {
			continue
		}
		for k, v := range c.HTTP.AdditionalHeaders {
			header.Set(k, v)
		}
	}

	pathParams := map[string]string{}
	query := orderedQuery{}
	spreadKeys := map[string]bool{}
	// cookies keeps one value per name, at the position the name was first set.
	var cookies []cookiePair
	cookieIndex := map[string]int{}
	// A Cookie header parameter would replace the credential cookie, so it is
	// not sent when the call sends one.
	credCookie := slices.ContainsFunc(params, isCredentialCookie)
	for i, p := range params {
		v, ok := args[p.pyName]
		if !ok || v == nil {
			continue
		}
		switch p.location {
		case "path":
			enc, err := encodePathParam(p.originalName, toParamString(v))
			if err != nil {
				return preparedRequest{}, err
			}
			pathParams[p.originalName] = enc
		case "query":
			entries, err := serializeQueryParam(p, v)
			if err != nil {
				return preparedRequest{}, fmt.Errorf("openapitoolset: query parameter %q: %w", p.originalName, err)
			}
			otherQueryNames := map[string]bool{}
			for j, other := range params {
				if j != i && other.location == "query" {
					otherQueryNames[other.originalName] = true
				}
			}
			for _, entry := range entries {
				if !entry.spread {
					query.set(entry.key, entry.values)
					delete(spreadKeys, entry.key)
					continue
				}
				if !otherQueryNames[entry.key] {
					query.set(entry.key, entry.values)
					spreadKeys[entry.key] = true
				}
			}
		case "header":
			if credCookie && strings.EqualFold(p.originalName, "Cookie") {
				continue
			}
			header.Set(p.originalName, toParamString(v))
		case "cookie":
			c := cookiePair{name: p.originalName, value: toParamString(v), fromCredential: isCredentialCookie(p)}
			if i, ok := cookieIndex[p.originalName]; ok {
				cookies[i] = c
				continue
			}
			cookieIndex[p.originalName] = len(cookies)
			cookies = append(cookies, c)
		}
	}

	path, err := substitutePath(t.endpoint.Path, pathParams, params)
	if err != nil {
		return preparedRequest{}, err
	}
	rawBase := strings.TrimSuffix(t.endpoint.BaseURL, "/") + path
	var (
		u      *url.URL
		target urlvalidator.RequestTarget
	)
	if !t.allowPrivateNetworkAccess {
		target, err = urlvalidator.ParseRequestTarget(rawBase)
		if err != nil {
			return preparedRequest{}, &inputValidationError{msg: err.Error()}
		}
		u = cloneURL(target.ParsedURL)
	} else {
		u, err = url.Parse(rawBase)
		if err != nil {
			return preparedRequest{}, fmt.Errorf("openapitoolset: build request URL: %w", err)
		}
	}
	for _, part := range []string{u.RawQuery, u.EscapedFragment()} {
		values, keys := parseTemplateQuery(part)
		for _, k := range keys {
			if !query.has(k) || spreadKeys[k] {
				query.set(k, values[k])
				delete(spreadKeys, k)
			}
		}
	}
	u.RawQuery = query.encode()
	u.Fragment, u.RawFragment = "", ""

	body, contentType, err := encodeBody(t.mediaType, t.bodyValue(args))
	if err != nil {
		return preparedRequest{}, err
	}
	switch {
	case t.mediaType == "multipart/form-data":
		if body != nil {
			header.Set("Content-Type", contentType)
		}
	case t.mediaType != "":
		header.Set("Content-Type", t.mediaType)
	}

	for k, v := range t.defaultHeaders {
		if _, ok := header[http.CanonicalHeaderKey(k)]; !ok {
			header.Set(k, v)
		}
	}
	if t.headerProvider != nil && providerCtx != nil {
		extra, err := t.headerProvider(providerCtx)
		if err != nil {
			return preparedRequest{}, fmt.Errorf("openapitoolset: header provider: %w", err)
		}
		for k, v := range extra {
			header.Set(k, v)
		}
	}
	// A Cookie header from any other source, even an empty one, is sent alone:
	// the cookie parameters are neither added to it nor checked.
	if _, ok := header["Cookie"]; !ok && len(cookies) > 0 {
		v, err := cookieHeader(cookies)
		if err != nil {
			return preparedRequest{}, err
		}
		header["Cookie"] = []string{v}
	}

	var bodyReader io.Reader
	if body != nil {
		bodyReader = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, strings.ToUpper(t.endpoint.Method), u.String(), bodyReader)
	if err != nil {
		return preparedRequest{}, fmt.Errorf("openapitoolset: build request: %w", err)
	}
	req.Header = header
	return preparedRequest{req: req, target: target, rawBase: rawBase, body: body}, nil
}

// bodyValue returns what the request body carries: the body properties the
// call sets, for an object schema, or else the argument of the one body
// parameter (nil when absent). A media type without a schema is not an object.
func (t *RESTAPITool) bodyValue(args map[string]any) any {
	if t.bodyType == "object" {
		fields := []bodyField{}
		for _, p := range t.params {
			if p.location != "body" {
				continue
			}
			if v, ok := args[p.pyName]; ok {
				fields = append(fields, bodyField{name: p.originalName, value: v})
			}
		}
		return fields
	}
	for _, p := range t.params {
		if p.location == "body" {
			return args[p.pyName]
		}
	}
	return nil
}

// substitutePath replaces every {name} of tmpl with pathParams[name]. A
// placeholder without a value is an *inputValidationError naming the
// parameter's argument, or the placeholder when no parameter declares it.
func substitutePath(tmpl string, pathParams map[string]string, params []apiParam) (string, error) {
	var b strings.Builder
	rest := tmpl
	for {
		open := strings.IndexByte(rest, '{')
		if open < 0 {
			break
		}
		end := strings.IndexByte(rest[open:], '}')
		if end < 0 {
			break
		}
		name := rest[open+1 : open+end]
		v, ok := pathParams[name]
		if !ok {
			return "", &inputValidationError{msg: fmt.Sprintf("Missing required path parameter '%s'.", missingPathName(name, params))}
		}
		b.WriteString(rest[:open])
		b.WriteString(v)
		rest = rest[open+end+1:]
	}
	b.WriteString(rest)
	return b.String(), nil
}

func missingPathName(placeholder string, params []apiParam) string {
	for _, p := range params {
		if p.location == "path" && p.originalName == placeholder && p.pyName != "" {
			return p.pyName
		}
	}
	return placeholder
}

// encodePathParam percent-encodes value for one path segment, keeping only
// RFC 3986 unreserved bytes. A "." or ".." segment, after "\" is read as "/",
// is an *inputValidationError: a server that decodes %2F could otherwise route
// the request to a path the specification does not declare.
func encodePathParam(name, value string) (string, error) {
	for seg := range strings.SplitSeq(strings.ReplaceAll(value, `\`, "/"), "/") {
		if seg == "." || seg == ".." {
			return "", &inputValidationError{msg: fmt.Sprintf("Path parameter '%s' must not contain current-directory or parent-directory segments.", name)}
		}
	}
	const hex = "0123456789ABCDEF"
	var b strings.Builder
	for i := range len(value) {
		c := value[i]
		if isUnreserved(c) {
			b.WriteByte(c)
			continue
		}
		b.WriteByte('%')
		b.WriteByte(hex[c>>4])
		b.WriteByte(hex[c&0xf])
	}
	return b.String(), nil
}

func isUnreserved(c byte) bool {
	return 'A' <= c && c <= 'Z' || 'a' <= c && c <= 'z' || '0' <= c && c <= '9' || c == '-' || c == '.' || c == '_' || c == '~'
}

// formatScalar writes a bool, number or string the model sent as text: an
// integral number below 1e21 has no exponent or fraction.
func formatScalar(v any) string {
	switch x := v.(type) {
	case string:
		return x
	case bool:
		return strconv.FormatBool(x)
	case float64:
		return formatFloat(x)
	case float32:
		return formatFloat(float64(x))
	case json.Number:
		return x.String()
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return strconv.FormatInt(rv.Int(), 10)
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return strconv.FormatUint(rv.Uint(), 10)
	}
	return fmt.Sprint(v)
}

func formatFloat(f float64) string {
	if !math.IsInf(f, 0) && !math.IsNaN(f) && math.Trunc(f) == f && math.Abs(f) < 1e21 {
		return strconv.FormatFloat(f, 'f', 0, 64)
	}
	return strconv.FormatFloat(f, 'g', -1, 64)
}

// toParamString writes a path, header or cookie value in OpenAPI's simple
// style: list elements, and the keys and values of a map in ascending key
// order, joined by commas, nulls left out.
func toParamString(v any) string {
	switch x := plainCollection(v).(type) {
	case []any:
		parts := []string{}
		for _, e := range x {
			if e != nil {
				parts = append(parts, toParamString(e))
			}
		}
		return strings.Join(parts, ",")
	case map[string]any:
		parts := []string{}
		for _, k := range slices.Sorted(maps.Keys(x)) {
			if x[k] != nil {
				parts = append(parts, k+","+toParamString(x[k]))
			}
		}
		return strings.Join(parts, ",")
	}
	return formatScalar(v)
}

// queryEntry is one serialized query key and its ordered values.
type queryEntry struct {
	key    string
	values []string
	spread bool
}

// serializeQueryParam formats a non-nil query parameter value according to
// OpenAPI style and explode directives.
func serializeQueryParam(p apiParam, v any) ([]queryEntry, error) {
	style := p.style
	if style == "" {
		style = "form"
	}
	explode := style == "form"
	if p.explode != nil {
		explode = *p.explode
	}

	switch x := plainCollection(v).(type) {
	case map[string]any:
		keys := make([]string, 0, len(x))
		for k, val := range x {
			if val != nil {
				keys = append(keys, k)
			}
		}
		if len(keys) == 0 {
			return nil, nil
		}
		slices.Sort(keys)
		if style == "deepObject" {
			entries := make([]queryEntry, 0, len(keys))
			for _, k := range keys {
				vs, err := formatQueryParamValues(x[k])
				if err != nil {
					return nil, err
				}
				entries = append(entries, queryEntry{
					key:    fmt.Sprintf("%s[%s]", p.originalName, k),
					values: vs,
					spread: true,
				})
			}
			return entries, nil
		}
		if explode {
			props, hasProps := p.schema.getMap("properties")
			addl, _ := p.schema.get("additionalProperties")
			additionalTruthy := false
			if b, ok := addl.(bool); ok && b {
				additionalTruthy = true
			} else if _, ok := addl.(*orderedMap); ok {
				additionalTruthy = true
			}
			var entries []queryEntry
			for _, k := range keys {
				if hasProps && !additionalTruthy {
					if _, declared := props.get(k); !declared {
						continue
					}
				}
				vs, err := formatQueryParamValues(x[k])
				if err != nil {
					return nil, err
				}
				entries = append(entries, queryEntry{
					key:    k,
					values: vs,
					spread: k != p.originalName,
				})
			}
			return entries, nil
		}
		parts := make([]string, 0, len(keys)*2)
		for _, k := range keys {
			parts = append(parts, k, toParamString(x[k]))
		}
		return []queryEntry{{
			key:    p.originalName,
			values: []string{strings.Join(parts, ",")},
			spread: false,
		}}, nil

	case []any:
		items := make([]any, 0, len(x))
		for _, item := range x {
			if item != nil {
				items = append(items, item)
			}
		}
		if len(items) == 0 {
			return nil, nil
		}
		if !explode {
			sep := ","
			switch style {
			case "spaceDelimited":
				sep = " "
			case "pipeDelimited":
				sep = "|"
			}
			parts := make([]string, 0, len(items))
			for _, item := range items {
				parts = append(parts, toParamString(item))
			}
			return []queryEntry{{
				key:    p.originalName,
				values: []string{strings.Join(parts, sep)},
				spread: false,
			}}, nil
		}
		vals := make([]string, 0, len(items))
		for _, item := range items {
			s, err := formValueText(item)
			if err != nil {
				return nil, err
			}
			vals = append(vals, s)
		}
		return []queryEntry{{
			key:    p.originalName,
			values: vals,
			spread: false,
		}}, nil
	}

	s, err := formValueText(v)
	if err != nil {
		return nil, err
	}
	return []queryEntry{{
		key:    p.originalName,
		values: []string{s},
		spread: false,
	}}, nil
}

// formatQueryParamValues returns the values of one query parameter: one per
// list element (repeating the key), or one value, each written by
// [formValueText].
func formatQueryParamValues(v any) ([]string, error) {
	list, ok := plainCollection(v).([]any)
	if !ok {
		list = []any{v}
	}
	out := make([]string, 0, len(list))
	for _, e := range list {
		s, err := formValueText(e)
		if err != nil {
			return nil, err
		}
		out = append(out, s)
	}
	return out, nil
}

// formValueText writes one query or form value: null as "", a map or list as
// compact JSON with ascending keys, and a scalar as [formatScalar] writes it.
func formValueText(v any) (string, error) {
	switch x := plainCollection(v).(type) {
	case nil:
		return "", nil
	case []any, map[string]any:
		b, err := compactJSON(x)
		return string(b), err
	}
	return formatScalar(v), nil
}

// plainCollection returns v as []any or map[string]any when it is a typed Go
// slice or string-keyed map, and v otherwise.
func plainCollection(v any) any {
	switch v.(type) {
	case nil, []any, map[string]any, string, []byte:
		return v
	}
	rv := reflect.ValueOf(v)
	switch {
	case rv.Kind() == reflect.Slice || rv.Kind() == reflect.Array:
		out := make([]any, rv.Len())
		for i := range rv.Len() {
			out[i] = rv.Index(i).Interface()
		}
		return out
	case rv.Kind() == reflect.Map && rv.Type().Key().Kind() == reflect.String:
		out := make(map[string]any, rv.Len())
		for it := rv.MapRange(); it.Next(); {
			out[it.Key().String()] = it.Value().Interface()
		}
		return out
	}
	return v
}

// orderedQuery is a query string that keeps the order keys were first set.
type orderedQuery struct {
	keys   []string
	values map[string][]string
}

func (q *orderedQuery) set(k string, vs []string) {
	if q.values == nil {
		q.values = map[string][]string{}
	}
	if _, ok := q.values[k]; !ok {
		q.keys = append(q.keys, k)
	}
	q.values[k] = vs
}

func (q *orderedQuery) has(k string) bool {
	_, ok := q.values[k]
	return ok
}

func (q *orderedQuery) encode() string {
	var parts []string
	for _, k := range q.keys {
		for _, v := range q.values[k] {
			parts = append(parts, url.QueryEscape(k)+"="+url.QueryEscape(v))
		}
	}
	return strings.Join(parts, "&")
}

// parseTemplateQuery reads the query or fragment written into a path
// template: pairs split on "&" only, pairs with a blank value dropped, and a
// key or value that does not unescape kept as written. It returns the values
// and the order in which keys first appear.
func parseTemplateQuery(raw string) (map[string][]string, []string) {
	values := map[string][]string{}
	var keys []string
	for seg := range strings.SplitSeq(raw, "&") {
		if seg == "" {
			continue
		}
		k, v, _ := strings.Cut(seg, "=")
		k, v = unescapeQueryPart(k), unescapeQueryPart(v)
		if v == "" {
			continue
		}
		if _, ok := values[k]; !ok {
			keys = append(keys, k)
		}
		values[k] = append(values[k], v)
	}
	return values, keys
}

// unescapeQueryPart decodes "+" and each valid %XX sequence and keeps each
// other "%" as written.
func unescapeQueryPart(s string) string {
	s = strings.ReplaceAll(s, "+", " ")
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] == '%' && i+2 < len(s) {
			if c, err := strconv.ParseUint(s[i+1:i+3], 16, 8); err == nil {
				b.WriteByte(byte(c))
				i += 2
				continue
			}
		}
		b.WriteByte(s[i])
	}
	return b.String()
}

// encodeBody encodes the request body for mediaType. A nil data means no
// body. contentType is set only for a multipart body. Media types match
// exactly. Errors name the JSON type of the value and the media type, never
// the value.
func encodeBody(mediaType string, value any) (data []byte, contentType string, err error) {
	if value == nil {
		return nil, "", nil
	}
	fields, isFields := value.([]bodyField)
	switch {
	case mediaType == "application/json" || strings.HasSuffix(mediaType, "+json"):
		if isFields {
			data, err = encodeJSONFields(fields)
		} else {
			data, err = compactJSON(value)
		}
		if err != nil {
			return nil, "", fmt.Errorf("openapitoolset: request body: %w", err)
		}
		return data, "", nil
	case mediaType == "application/x-www-form-urlencoded", mediaType == "application/octet-stream", mediaType == "text/plain":
		if s, ok := value.(string); ok {
			return []byte(s), "", nil
		}
		if m, ok := plainCollection(value).(map[string]any); ok {
			fields, isFields = sortedFields(m), true
		}
		if !isFields {
			return nil, "", bodyTypeError(value, mediaType)
		}
		data, err = encodeFormFields(fields)
		if err != nil {
			return nil, "", fmt.Errorf("openapitoolset: request body: %w", err)
		}
		return data, "", nil
	case mediaType == "multipart/form-data":
		if !isFields {
			return nil, "", bodyTypeError(value, mediaType)
		}
		return encodeMultipart(fields)
	}
	return nil, "", nil
}

func bodyTypeError(v any, mediaType string) error {
	return fmt.Errorf("openapitoolset: request body: %s is not valid for %s", bodyJSONType(v), mediaType)
}

// bodyJSONType returns the JSON type v encodes as.
func bodyJSONType(v any) string {
	switch x := plainCollection(v).(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case string:
		return "string"
	case []any:
		return "array"
	case map[string]any, []bodyField:
		return "object"
	case json.Number:
		return "number"
	default:
		switch reflect.ValueOf(x).Kind() {
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
			reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64,
			reflect.Float32, reflect.Float64:
			return "number"
		}
		return "object"
	}
}

func sortedFields(m map[string]any) []bodyField {
	fields := make([]bodyField, 0, len(m))
	for _, k := range slices.Sorted(maps.Keys(m)) {
		fields = append(fields, bodyField{name: k, value: m[k]})
	}
	return fields
}

// compactJSON writes v as JSON: compact, UTF-8, not HTML-escaped.
func compactJSON(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, fmt.Errorf("encode JSON: %w", err)
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

// encodeJSONFields writes an object with the fields in order.
func encodeJSONFields(fields []bodyField) ([]byte, error) {
	var buf bytes.Buffer
	buf.WriteByte('{')
	for i, f := range fields {
		if i > 0 {
			buf.WriteByte(',')
		}
		k, err := compactJSON(f.name)
		if err != nil {
			return nil, err
		}
		v, err := compactJSON(f.value)
		if err != nil {
			return nil, err
		}
		buf.Write(k)
		buf.WriteByte(':')
		buf.Write(v)
	}
	buf.WriteByte('}')
	return buf.Bytes(), nil
}

// encodeFormFields writes form pairs in field order: a list gives one pair
// per element, and each value is written by [formValueText].
func encodeFormFields(fields []bodyField) ([]byte, error) {
	var parts []string
	add := func(k string, v any) error {
		s, err := formValueText(v)
		if err != nil {
			return err
		}
		parts = append(parts, url.QueryEscape(k)+"="+url.QueryEscape(s))
		return nil
	}
	for _, f := range fields {
		list, ok := plainCollection(f.value).([]any)
		if !ok {
			if err := add(f.name, f.value); err != nil {
				return nil, err
			}
			continue
		}
		for _, e := range list {
			if err := add(f.name, e); err != nil {
				return nil, err
			}
		}
	}
	return []byte(strings.Join(parts, "&")), nil
}

// encodeMultipart writes one file part named "upload" per field. Every value
// must be a string. No fields means no body.
func encodeMultipart(fields []bodyField) ([]byte, string, error) {
	if len(fields) == 0 {
		return nil, "", nil
	}
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	for _, f := range fields {
		s, ok := f.value.(string)
		if !ok {
			return nil, "", bodyTypeError(f.value, "multipart/form-data")
		}
		part, err := w.CreateFormFile(f.name, "upload")
		if err != nil {
			return nil, "", fmt.Errorf("openapitoolset: request body: %w", err)
		}
		if _, err := io.WriteString(part, s); err != nil {
			return nil, "", fmt.Errorf("openapitoolset: request body: %w", err)
		}
	}
	if err := w.Close(); err != nil {
		return nil, "", fmt.Errorf("openapitoolset: request body: %w", err)
	}
	return buf.Bytes(), w.FormDataContentType(), nil
}

// Timeouts of the default client: connectTimeout limits a dial and a TLS
// handshake, and ioTimeout limits the wait for response headers and each read
// or write on a connection. The client has no connection limit, so a request
// never waits for a pooled connection.
const (
	connectTimeout = 10 * time.Second
	ioTimeout      = 600 * time.Second
)

// defaultHTTPClient returns a client with no total timeout, which does not
// follow redirects, and whose connections time out on a dial or TLS handshake
// after 10 s and on any read or write that stalls for 600 s.
func defaultHTTPClient() *http.Client {
	tr := baseTransport()
	dialer := &net.Dialer{Timeout: connectTimeout, KeepAlive: 30 * time.Second}
	tr.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		c, err := dialer.DialContext(ctx, network, addr)
		if err != nil {
			return nil, err
		}
		return &deadlineConn{Conn: c}, nil
	}
	tr.TLSHandshakeTimeout = connectTimeout
	tr.ResponseHeaderTimeout = ioTimeout
	tr.MaxConnsPerHost = 0
	return &http.Client{
		Transport: tr,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

// baseTransport returns a clone of http.DefaultTransport, or a transport with
// its settings when an application has replaced it with another RoundTripper.
func baseTransport() *http.Transport {
	if dt, ok := http.DefaultTransport.(*http.Transport); ok && dt != nil {
		return dt.Clone()
	}
	return &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          100,
		IdleConnTimeout:       90 * time.Second,
		ExpectContinueTimeout: time.Second,
	}
}

// deadlineConn gives every Read and Write its own deadline, so a call fails
// when the server stalls rather than when it is slow overall.
type deadlineConn struct {
	net.Conn
}

func (c *deadlineConn) Read(b []byte) (int, error) {
	if err := c.SetReadDeadline(time.Now().Add(ioTimeout)); err != nil {
		return 0, err
	}
	n, err := c.Conn.Read(b)
	return n, wrapDeadline("read", err)
}

func (c *deadlineConn) Write(b []byte) (int, error) {
	if err := c.SetWriteDeadline(time.Now().Add(ioTimeout)); err != nil {
		return 0, err
	}
	n, err := c.Conn.Write(b)
	return n, wrapDeadline("write", err)
}

// deadlineError is a deadlineConn deadline that passed.
type deadlineError struct {
	op  string
	err error
}

func (e *deadlineError) Error() string { return e.op + " deadline: " + e.err.Error() }
func (e *deadlineError) Unwrap() error { return e.err }
func (e *deadlineError) Timeout() bool { return true }

func wrapDeadline(op string, err error) error {
	if errors.Is(err, os.ErrDeadlineExceeded) {
		return &deadlineError{op: op, err: err}
	}
	return err
}

// httpResponse is a response whose body has been read.
type httpResponse struct {
	status int
	header http.Header
	body   []byte
}

// executeHTTP sends req and reads the response. A timeout returns the error
// map the model reads in place of a response; the caller's cancellation and
// other transport failures are Go errors.
func executeHTTP(client *http.Client, req *http.Request, toolName string) (*httpResponse, any, error) {
	resp, err := client.Do(req)
	if err != nil {
		failure, err := classifyTransportError(req, err, toolName)
		return nil, failure, err
	}
	body, err := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if err != nil {
		failure, err := classifyTransportError(req, err, toolName)
		return nil, failure, err
	}
	return &httpResponse{status: resp.StatusCode, header: resp.Header, body: body}, nil, nil
}

// text returns r's body as response text: decoded with the charset its
// Content-Type declares, UTF-8 when none or an unknown one.
func (r *httpResponse) text() string {
	return decodeText(r.header.Get("Content-Type"), r.body)
}

// statusError is the error map of a response the model reads as failed.
func (r *httpResponse) statusError(toolName string) map[string]any {
	return formatErrorResponse(toolName, fmt.Sprintf("Status Code: %d, %s", r.status, r.text()))
}

// result is what a call returns for r: the decoded JSON of a 2xx response,
// {"text": <response text>} when it is not JSON, and the error map otherwise.
func (r *httpResponse) result(toolName string) any {
	if r.status < 200 || r.status >= 300 {
		return r.statusError(toolName)
	}
	v, ok := decodeJSON(r.body)
	if !ok {
		return map[string]any{"text": r.text()}
	}
	return v
}

func classifyTransportError(req *http.Request, err error, toolName string) (any, error) {
	if req.Context().Err() != nil {
		return nil, sanitizeTransportError(err)
	}
	if class, ok := timeoutClass(err); ok {
		return formatErrorResponse(toolName, "Request timed out ("+class+")."), nil
	}
	return nil, sanitizeTransportError(err)
}

// tlsHandshakeTimeoutText is the text of net/http's TLS handshake timeout,
// whose type net/http/transport.go does not export.
const tlsHandshakeTimeoutText = "net/http: TLS handshake timeout"

// timeoutClass returns the name the error result gives a timeout:
// ConnectTimeout for a dial or TLS handshake timeout, WriteTimeout for a
// stalled write, and ReadTimeout for every other timeout, including a
// response-header timeout, a stalled read, and an [http.Client.Timeout] that
// fires before or after the headers.
func timeoutClass(err error) (string, bool) {
	if !isTimeout(err) {
		return "", false
	}
	if de, ok := errors.AsType[*deadlineError](err); ok {
		if de.op == "write" {
			return "WriteTimeout", true
		}
		return "ReadTimeout", true
	}
	if oe, ok := errors.AsType[*net.OpError](err); ok {
		switch oe.Op {
		case "dial":
			return "ConnectTimeout", true
		case "write":
			return "WriteTimeout", true
		}
	}
	if strings.Contains(err.Error(), tlsHandshakeTimeoutText) {
		return "ConnectTimeout", true
	}
	return "ReadTimeout", true
}

func isTimeout(err error) bool {
	var te interface{ Timeout() bool }
	if errors.As(err, &te) && te.Timeout() {
		return true
	}
	return errors.Is(err, context.DeadlineExceeded) || errors.Is(err, os.ErrDeadlineExceeded)
}

// sanitizeTransportError removes the query, fragment and user info from the
// URL of a *url.Error, so an API key or password sent in the URL does not
// reach logs.
func sanitizeTransportError(err error) error {
	ue, ok := err.(*url.Error)
	if !ok {
		return fmt.Errorf("openapitoolset: request failed: %w", err)
	}
	clean := *ue
	if u, perr := url.Parse(ue.URL); perr == nil {
		u.RawQuery, u.ForceQuery, u.Fragment, u.RawFragment, u.User = "", false, "", "", nil
		clean.URL = u.String()
	} else {
		clean.URL = ""
	}
	return fmt.Errorf("openapitoolset: request failed: %w", &clean)
}
