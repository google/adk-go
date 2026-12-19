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
	"context"
	"crypto/tls"
	"net/http"
	"net/netip"
	"net/url"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolauth"
)

// SpecType identifies the text format of Config.SpecText.
type SpecType string

const (
	// SpecTypeJSON parses SpecText as JSON. It is the default when SpecType is empty.
	SpecTypeJSON SpecType = "json"
	// SpecTypeYAML parses SpecText as YAML.
	SpecTypeYAML SpecType = "yaml"
)

// HeaderProvider computes dynamic HTTP headers for a REST API call from a
// read-only view of the invocation context. Returning a non-nil error aborts
// the tool call before any HTTP request is sent. Implementations shared across
// concurrent tool calls must be safe for concurrent use.
type HeaderProvider func(ctx agent.ReadonlyContext) (map[string]string, error)

// Endpoint identifies the HTTP target of a [RESTAPITool].
// The zero value has empty fields and is invalid for [NewTool] (Method is required).
// Endpoint is an immutable value type and safe for concurrent use.
type Endpoint struct {
	// BaseURL is the URL the path is appended to, such as the first server URL
	// of the specification. It may be empty.
	BaseURL string
	// Path is the path template, such as "/items/{id}". It may be empty.
	Path string
	// Method is the HTTP method. Tools built by [New] hold it in lower case
	// ("get"); [NewTool] keeps the case the caller gave. Requests send it in
	// upper case.
	Method string
}

// Config configures an OpenAPI [Toolset] constructed by [New].
// The zero value is invalid because either a non-empty Spec or SpecText is required.
type Config struct {
	// Spec is a parsed OpenAPI 3 specification object as a JSON-serializable map.
	// When non-empty, it is normalized via JSON round trip (supporting typed Go
	// collections such as []string, []map[string]any, and integer literals) and used
	// instead of SpecText, ignoring SpecType; caller data is never mutated. Because
	// Go maps have no iteration order, path order, request-body property order, first
	// media type, first security scheme key, and $ref cycle-cutting traversal order
	// (components before paths) use sorted key order.
	Spec map[string]any
	// SpecText is the OpenAPI 3 specification as JSON or YAML text, used when Spec
	// is empty. Document key order is preserved for tool listing, property order,
	// first media type, first security scheme key, and $ref cycle cutting.
	// A YAML mapping key that is not a string is kept as its text, except where
	// the OpenAPI Operation object requires string keys (for example responses),
	// where New fails.
	SpecText string
	// SpecType selects the parser for SpecText ("json" or "yaml"; empty defaults to "json").
	// Ignored when Spec is non-empty.
	SpecType SpecType
	// AuthScheme optionally overrides the spec-selected auth scheme for every tool.
	AuthScheme *toolauth.Scheme
	// AuthCredential optionally supplies the raw or static auth credential for every tool.
	// A tool with a scheme and no credential it can send asks the client for one when
	// it is called, except under an oauth2 or openIdConnect scheme, where the request
	// needs the OAuth2 client: there AuthCredential must hold it with its ClientID, or
	// the call returns an error wrapping ErrMissingAuthCredential. See the package
	// documentation.
	AuthCredential *toolauth.Credential
	// CredentialKey optionally sets AuthConfig.CredentialKey for interactive auth
	// requests across all tools.
	CredentialKey string
	// ToolFilter optionally filters tools by their unprefixed names on each Tools call.
	ToolFilter tool.Predicate
	// ToolNamePrefix optionally prefixes exposed tool names as "<prefix>_<name>".
	ToolNamePrefix string
	// HTTPClient optionally sends every tool's API requests: the operation's request,
	// and its retry after a 401 the tool recovered from. Token requests do not go
	// through it. Redeeming an OAuth2 authorization code, refreshing an OAuth2 or
	// OpenID Connect token, and exchanging a service-account credential use the
	// *http.Client under oauth2.HTTPClient in the call's context, or http.DefaultClient
	// when there is none. A code or refresh request ends after 10 seconds at the
	// latest, an exchange after 120 seconds. Two exchanges are exceptions: an ID token
	// for a service-account key of the googleapis.com universe, and a token from the
	// Compute Engine metadata server for Application Default Credentials, are requested
	// by the Google auth library with its own HTTP client, which does not read that
	// context value.
	//
	// When nil, a default client with no overall request timeout (Timeout: 0), redirect following
	// disabled (CheckRedirect returning http.ErrUseLastResponse), 10s connect and TLS
	// handshake timeouts, 600s response-header timeout, and 600s per-operation socket
	// read/write deadlines (via a net.Conn wrapper) is used: limits per operation, without
	// a total streaming limit. A non-nil client is used as given: none of these defaults
	// is added to it.
	//
	// One client is shared by every call of every tool, so a caller that wants a new
	// connection or client per request supplies a Transport that does that. Its Timeout
	// bounds the whole request, reading the response body included; a call that runs past
	// it returns the error map with "Request timed out (ReadTimeout).".
	HTTPClient *http.Client
	// HeaderProvider optionally supplies per-call HTTP headers when the call has a context.
	HeaderProvider HeaderProvider
	// PreservePropertyNames keeps original spec parameter/property names instead of
	// converting them to snake_case. A name that is one of the reserved words False,
	// None, True, and, as, assert, async, await, break, class, continue, def, del, elif,
	// else, except, finally, for, from, global, if, import, in, is, lambda, nonlocal,
	// not, or, pass, raise, return, try, while, with or yield still gets the prefix
	// "param_".
	PreservePropertyNames bool
	// AllowPrivateNetworkAccess permits generated tools to send HTTP requests to
	// loopback, private, link-local, cloud-metadata, and internal hostnames or
	// IP addresses, and to non-DNS hostnames, without URL/SSRF validation, DNS
	// screening, IP pinning, Host header replacement, or forced redirect blocking.
	//
	// When false (the zero value, default), every generated tool refuses disallowed
	// schemes (anything other than http and https), malformed authorities (including
	// backslashes), lexically blocked hostnames (localhost, metadata, metadata.goog,
	// *.localhost, *.local, *.internal, *.metadata.goog), zoned IPv6 literals, and
	// non-globally-routable IP addresses, pins direct requests to vetted resolved IPs
	// with TLS SNI and Host header preserved, and disables automatic redirect
	// following even when HTTPClient enables redirects.
	AllowPrivateNetworkAccess bool
	// LookupHost resolves an ASCII (IDNA 2008) hostname to its IP addresses in
	// preference order when AllowPrivateNetworkAccess is false. The tool calls it at
	// most once per Run/RunRaw call (and once per retry after 401 recovery), and
	// never for IP literals, inet_aton numeric IPv4 forms, lexically blocked
	// hostnames, malformed URLs, non-ASCII hostnames that fail IDNA conversion, or
	// when AllowPrivateNetworkAccess is true. Every returned address is screened; on
	// the direct route an error, zero valid addresses, or any non-global address
	// refuses the request with a model-facing error map; on the proxied route any
	// non-global address refuses the request while a lookup failure is ignored.
	//
	// Must be safe for concurrent use. Nil (the zero value) uses
	// net.DefaultResolver.LookupNetIP(ctx, "ip", host) with IPv4-in-IPv6 answers
	// unmapped.
	LookupHost func(ctx context.Context, host string) ([]netip.Addr, error)
	// Proxy selects the outbound proxy for a request when AllowPrivateNetworkAccess
	// is false, or returns (nil, nil) for a direct pinned request. The request
	// passed to Proxy carries the target URL with userinfo stripped and its host in
	// ASCII (IDNA 2008) form; Proxy must not modify the request. Returning a non-nil
	// error refuses the request with a model-facing error map.
	//
	// When nil (the zero value): if HTTPClient is non-nil and HTTPClient.Transport is
	// a non-nil *http.Transport whose Proxy field is nil, environment proxies are
	// disabled and requests take the direct pinned route; if that transport's Proxy
	// is a custom function other than http.ProxyFromEnvironment, that function is
	// used; otherwise (HTTPClient == nil, Transport == nil, non-*http.Transport
	// RoundTripper, or Proxy == http.ProxyFromEnvironment), HTTP_PROXY, HTTPS_PROXY,
	// ALL_PROXY, and NO_PROXY (and their lowercase forms) are read from the process
	// environment on each call.
	//
	// Ignored when AllowPrivateNetworkAccess is true. Must be safe for concurrent use.
	Proxy func(req *http.Request) (*url.URL, error)
	// InsecureSkipVerify disables TLS server certificate verification on the
	// default HTTP client while keeping automatic Google API mTLS client
	// certificate presentation and *.mtls.googleapis.com host routing active for
	// https://*.googleapis.com requests.
	//
	// Mutually exclusive with CABundlePath and TLSConfig (New returns
	// ErrInvalidToolConfig if more than one is set, even when HTTPClient is
	// non-nil). Otherwise ignored when HTTPClient is non-nil. The zero value
	// (false) verifies server certificates using system roots (or CABundlePath /
	// TLSConfig if set).
	InsecureSkipVerify bool
	// CABundlePath names a PEM-encoded CA certificate bundle file or a directory
	// of PEM certificate files used to verify server TLS certificates on the
	// default HTTP client, while keeping automatic Google API mTLS client
	// certificate presentation and *.mtls.googleapis.com host routing active for
	// https://*.googleapis.com requests. The path is read when a request
	// configures TLS; an unreadable path or one containing no valid PEM
	// certificates causes Run/RunRaw to return a non-nil error.
	//
	// Mutually exclusive with InsecureSkipVerify and TLSConfig (New returns
	// ErrInvalidToolConfig if more than one is set, even when HTTPClient is
	// non-nil). Otherwise ignored when HTTPClient is non-nil. Empty (the zero
	// value) uses system root certificates.
	CABundlePath string
	// TLSConfig supplies a custom TLS configuration for the default HTTP client
	// and opts out of automatic Google API mTLS client certificate loading and
	// *.mtls.googleapis.com host rewriting. New clones TLSConfig so later caller
	// mutations do not affect constructed tools.
	//
	// Mutually exclusive with InsecureSkipVerify and CABundlePath (New returns
	// ErrInvalidToolConfig if more than one is set, even when HTTPClient is
	// non-nil). Otherwise ignored when HTTPClient is non-nil. Nil (the zero
	// value) uses system roots and enables automatic Google API mTLS when a
	// default client certificate is configured.
	TLSConfig *tls.Config
}

// ToolConfig configures a standalone [RESTAPITool] constructed by [NewTool].
// The zero value is invalid because Name, Endpoint.Method, and Operation are required.
type ToolConfig struct {
	// Name is the tool name offered to the model (truncated to 60 runes). Required.
	Name string
	// Description describes the tool to the model.
	Description string
	// Endpoint specifies the target base URL, path template, and HTTP method. Endpoint.Method is required.
	Endpoint Endpoint
	// Operation is the OpenAPI 3 Operation object as a JSON-serializable map. Required (an empty
	// non-nil map[string]any{} is valid); normalized and deep-copied via JSON round trip at construction.
	// Note: because Go maps are unordered, request-body properties and first media type use sorted key order.
	Operation map[string]any
	// AuthScheme optionally configures the tool's OpenAPI security scheme.
	AuthScheme *toolauth.Scheme
	// AuthCredential optionally supplies the tool's raw or static auth credential.
	AuthCredential *toolauth.Credential
	// CredentialKey optionally sets AuthConfig.CredentialKey for interactive auth requests.
	CredentialKey string
	// DefaultHeaders optionally supplies fallback headers added only when not already set on the request.
	DefaultHeaders map[string]string
	// HTTPClient optionally sends the tool's API requests; token requests do not go
	// through it. See [Config.HTTPClient] for the client token requests use and for
	// the default when nil. One client is shared by every call of the tool, and its
	// Timeout bounds the whole request, as described there.
	HTTPClient *http.Client
	// HeaderProvider optionally supplies per-call HTTP headers when the call has a context.
	HeaderProvider HeaderProvider
	// PreservePropertyNames keeps original operation parameter/property names instead of
	// converting them to snake_case. A name that is one of the reserved words listed at
	// [Config.PreservePropertyNames] still gets the prefix "param_".
	PreservePropertyNames bool
	// AllowPrivateNetworkAccess has the same meaning as [Config.AllowPrivateNetworkAccess].
	AllowPrivateNetworkAccess bool
	// LookupHost has the same meaning as [Config.LookupHost].
	LookupHost func(ctx context.Context, host string) ([]netip.Addr, error)
	// Proxy has the same meaning as [Config.Proxy].
	Proxy func(req *http.Request) (*url.URL, error)
	// InsecureSkipVerify has the same meaning as [Config.InsecureSkipVerify].
	InsecureSkipVerify bool
	// CABundlePath has the same meaning as [Config.CABundlePath].
	CABundlePath string
	// TLSConfig has the same meaning as [Config.TLSConfig].
	TLSConfig *tls.Config
}
