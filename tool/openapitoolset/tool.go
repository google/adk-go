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
	"fmt"
	"maps"
	"net/http"
	"net/netip"
	"net/url"
	"slices"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/tool/toolutils"
)

// RESTAPITool is an immutable [tool.Tool] that executes one OpenAPI HTTP operation.
// A zero-value *RESTAPITool is invalid: Run, RunRaw, and ProcessRequest return
// ErrInvalidToolConfig, Declaration and Operation return nil, and Endpoint returns Endpoint{}.
// Safe for concurrent use after construction.
type RESTAPITool struct {
	initialized bool
	name        string
	description string
	endpoint    Endpoint
	operation   *orderedMap
	params      []apiParam
	mediaType   string
	bodyType    string
	declSchema  map[string]any

	authScheme     *toolauth.Scheme
	authCredential *toolauth.Credential
	credKey        string
	// saCache is shared by every tool of one Toolset, prefixed copies
	// included, and owned alone by a tool built with NewTool.
	saCache *serviceAccountCache

	defaultHeaders            map[string]string
	httpClient                *http.Client
	headerProvider            HeaderProvider
	allowPrivateNetworkAccess bool
	lookupHost                func(ctx context.Context, host string) ([]netip.Addr, error)
	proxy                     func(req *http.Request) (*url.URL, error)
	insecureSkipVerify        bool
	caBundlePath              string
	tlsConfig                 *tls.Config
}

// NewTool constructs a standalone [RESTAPITool] directly from a single OpenAPI Operation object.
//
// Preconditions: cfg.Name and cfg.Endpoint.Method must be non-empty, and cfg.Operation must be
// a non-nil JSON-serializable map (an empty map[string]any{} is valid).
// cfg.Operation, cfg.DefaultHeaders, cfg.AuthScheme, and cfg.AuthCredential are normalized/cloned
// so caller mutations after NewTool returns do not affect the tool.
//
// Postconditions: returns an immutable *RESTAPITool with parsed parameters, declaration schema,
// Endpoint.Method preserved as supplied, and Name truncated to 60 runes without snake-casing.
// The operation is validated as [New] validates the operations of a specification, except that
// its operationId may be absent and its schema types are not sanitized: a type such as "Any"
// is an error.
// Failures: returns (nil, err) wrapping ErrInvalidToolConfig or ErrInvalidOperation.
func NewTool(cfg ToolConfig) (*RESTAPITool, error) {
	switch {
	case cfg.Name == "":
		return nil, fmt.Errorf("%w: Name is required", ErrInvalidToolConfig)
	case cfg.Endpoint.Method == "":
		return nil, fmt.Errorf("%w: Endpoint.Method is required", ErrInvalidToolConfig)
	case cfg.Operation == nil:
		return nil, fmt.Errorf("%w: Operation is required", ErrInvalidToolConfig)
	}
	if err := validateTLSConfig(cfg.InsecureSkipVerify, cfg.CABundlePath, cfg.TLSConfig); err != nil {
		return nil, err
	}
	if cfg.HTTPClient != nil {
		if tr, ok := cfg.HTTPClient.Transport.(*http.Transport); ok && tr == nil {
			return nil, fmt.Errorf("%w: HTTPClient.Transport is a nil *http.Transport", ErrInvalidToolConfig)
		}
	}
	op, err := normalizeFromGoMap(cfg.Operation, ErrInvalidOperation)
	if err != nil {
		return nil, err
	}
	details, err := parseOperation(op, cfg.PreservePropertyNames, false)
	if err != nil {
		return nil, err
	}
	t := newRESTAPITool(truncateRunes(cfg.Name, maxToolNameLen), cfg.Description, cfg.Endpoint, op, details)
	t.authScheme = cloneAuthScheme(cfg.AuthScheme)
	t.authCredential = cloneAuthCredential(cfg.AuthCredential)
	t.credKey = cfg.CredentialKey
	t.saCache = newServiceAccountCache()
	t.defaultHeaders = maps.Clone(cfg.DefaultHeaders)
	t.httpClient = cfg.HTTPClient
	t.headerProvider = cfg.HeaderProvider
	t.allowPrivateNetworkAccess = cfg.AllowPrivateNetworkAccess
	t.lookupHost = cfg.LookupHost
	t.proxy = cfg.Proxy
	t.insecureSkipVerify = cfg.InsecureSkipVerify
	t.caBundlePath = cfg.CABundlePath
	t.tlsConfig = cloneTLSConfig(cfg.TLSConfig)
	return t, nil
}

func newRESTAPITool(name, description string, endpoint Endpoint, op *orderedMap, details *parsedOpDetails) *RESTAPITool {
	return &RESTAPITool{
		initialized: true,
		name:        name,
		description: description,
		endpoint:    endpoint,
		operation:   op,
		params:      details.params,
		mediaType:   details.mediaType,
		bodyType:    details.bodyType,
		declSchema:  details.schema,
	}
}

func (t *RESTAPITool) valid() bool {
	return t != nil && t.initialized
}

// Name returns the tool's name (at most 60 runes unless prefixed by [Toolset.Tools]).
// Safe for concurrent use.
func (t *RESTAPITool) Name() string {
	if t == nil {
		return ""
	}
	return t.name
}

// Description returns the tool's description. Safe for concurrent use.
func (t *RESTAPITool) Description() string {
	if t == nil {
		return ""
	}
	return t.description
}

// IsLongRunning reports false. Safe for concurrent use.
func (t *RESTAPITool) IsLongRunning() bool {
	return false
}

// Endpoint returns the tool's HTTP endpoint (BaseURL, Path, Method; lowercase for spec-parsed
// tools, caller-supplied case for NewTool). Safe for concurrent use.
func (t *RESTAPITool) Endpoint() Endpoint {
	if t == nil {
		return Endpoint{}
	}
	return t.endpoint
}

// Operation returns a deep copy of the tool's resolved OpenAPI Operation object with
// null-valued keys removed: null elements of arrays, and the contents of example,
// examples, default, const, enum, value and x- fields, are kept. It returns nil on a
// zero-value *RESTAPITool. Safe for concurrent use.
func (t *RESTAPITool) Operation() map[string]any {
	if !t.valid() {
		return nil
	}
	return dropNulls(toPlainValue(t.operation)).(map[string]any)
}

// AuthScheme returns a clone of the tool's OpenAPI security scheme, or nil when unauthenticated.
// Safe for concurrent use.
func (t *RESTAPITool) AuthScheme() *toolauth.Scheme {
	if t == nil {
		return nil
	}
	return cloneAuthScheme(t.authScheme)
}

// AuthCredential returns a clone of the tool's configured auth credential, or nil when unset.
// Safe for concurrent use.
func (t *RESTAPITool) AuthCredential() *toolauth.Credential {
	if t == nil {
		return nil
	}
	return cloneAuthCredential(t.authCredential)
}

// CredentialKey returns the configured credential key for interactive auth, or "".
// Safe for concurrent use.
func (t *RESTAPITool) CredentialKey() string {
	if t == nil {
		return ""
	}
	return t.credKey
}

// Declaration returns a fresh copy of the tool's Gemini function declaration with
// ParametersJsonSchema set to {properties, required, title, type: "object"}, or nil on a
// zero-value *RESTAPITool. Safe for concurrent use.
func (t *RESTAPITool) Declaration() *genai.FunctionDeclaration {
	if !t.valid() {
		return nil
	}
	return &genai.FunctionDeclaration{
		Name:                 t.name,
		Description:          t.description,
		ParametersJsonSchema: toPlainValue(t.declSchema),
	}
}

// ProcessRequest implements the LLM request packing hook, registering t and its
// declaration into req via toolutils.PackTool (returning ErrInvalidToolConfig on a
// zero-value *RESTAPITool). The context is not read and may be nil. Safe for concurrent use.
func (t *RESTAPITool) ProcessRequest(_ agent.Context, req *model.LLMRequest) error {
	if !t.valid() {
		return fmt.Errorf("%w: the tool was not built by New or NewTool", ErrInvalidToolConfig)
	}
	return toolutils.PackTool(req, t)
}

// cloneAuthScheme returns a deep copy of s, or nil when s is nil.
func cloneAuthScheme(s *toolauth.Scheme) *toolauth.Scheme {
	if s == nil {
		return nil
	}
	out := *s
	if s.Flows != nil {
		flows := *s.Flows
		flows.Implicit = cloneOAuthFlow(s.Flows.Implicit)
		flows.Password = cloneOAuthFlow(s.Flows.Password)
		flows.ClientCredentials = cloneOAuthFlow(s.Flows.ClientCredentials)
		flows.AuthorizationCode = cloneOAuthFlow(s.Flows.AuthorizationCode)
		flows.Extra = cloneExtra(s.Flows.Extra)
		out.Flows = &flows
	}
	out.TokenEndpointAuthMethodsSupported = slices.Clone(s.TokenEndpointAuthMethodsSupported)
	out.GrantTypesSupported = slices.Clone(s.GrantTypesSupported)
	out.Scopes = slices.Clone(s.Scopes)
	out.Extra = cloneExtra(s.Extra)
	return &out
}

func cloneOAuthFlow(f *toolauth.OAuthFlow) *toolauth.OAuthFlow {
	if f == nil {
		return nil
	}
	out := *f
	out.Scopes = maps.Clone(f.Scopes)
	out.Extra = cloneExtra(f.Extra)
	return &out
}

// cloneExtra deep-copies an Extra map of JSON values.
func cloneExtra(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	return toPlainValue(m).(map[string]any)
}

// cloneAuthCredential returns a deep copy of c, or nil when c is nil.
func cloneAuthCredential(c *toolauth.Credential) *toolauth.Credential {
	if c == nil {
		return nil
	}
	out := *c
	if c.HTTP != nil {
		h := *c.HTTP
		h.Credentials.Extra = cloneExtra(c.HTTP.Credentials.Extra)
		h.AdditionalHeaders = maps.Clone(c.HTTP.AdditionalHeaders)
		h.Extra = cloneExtra(c.HTTP.Extra)
		out.HTTP = &h
	}
	if c.OAuth2 != nil {
		o := *c.OAuth2
		o.Extra = cloneExtra(c.OAuth2.Extra)
		out.OAuth2 = &o
	}
	if c.ServiceAccount != nil {
		sa := *c.ServiceAccount
		if c.ServiceAccount.ServiceAccountCredential != nil {
			sac := *c.ServiceAccount.ServiceAccountCredential
			sac.Extra = cloneExtra(c.ServiceAccount.ServiceAccountCredential.Extra)
			sa.ServiceAccountCredential = &sac
		}
		sa.Scopes = slices.Clone(c.ServiceAccount.Scopes)
		sa.Extra = cloneExtra(c.ServiceAccount.Extra)
		out.ServiceAccount = &sa
	}
	out.Extra = cloneExtra(c.Extra)
	return &out
}
