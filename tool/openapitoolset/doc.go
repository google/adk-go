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

// Package openapitoolset turns an OpenAPI 3 specification into ADK tools.
//
// [New] parses a specification, given as a Go map or as JSON or YAML text,
// and returns a [Toolset] holding one [RESTAPITool] per operation, in the
// order the specification lists its paths and, within a path, in the method
// order get, post, put, delete, patch, head, options, trace. Each tool is
// named after the operation's operationId in snake_case (at most 60
// characters), or after its path and method when the operation has no
// operationId; colliding unprefixed names are disambiguated in spec order
// with numeric suffixes (_2, _3, ...) within 60 runes before ToolFilter and
// ToolNamePrefix are applied. Each tool offers the model a function
// declaration whose parameters are the operation's path, query, header and
// cookie parameters followed by the properties of its request body.
//
// [NewTool] builds a single [RESTAPITool] from one OpenAPI Operation object.
//
// An agent offers the model every tool a [Toolset] lists when the toolset is
// in llmagent.Config.Toolsets, and a single [RESTAPITool] when it is in
// llmagent.Config.Tools. Config.ToolNamePrefix renames the listed tools to
// <prefix>_<name>, and Config.ToolFilter selects them by their unprefixed
// names; [Toolset.Tool] finds any tool of the specification by its unprefixed
// name.
//
// Calling a tool sends one HTTP request to the operation's endpoint and
// returns the decoded response. Query parameters honor OpenAPI style and
// explode rules (exploded objects spread declared properties when properties
// are listed unless additionalProperties allows extras, style deepObject uses
// name[key]=value, and arrays follow form, spaceDelimited or pipeDelimited).
// The response text the model reads, in an error or as {"text": ...} for a
// 2xx body that is not JSON, is the body decoded with the charset its
// Content-Type declares, and UTF-8 when there is none. Cookie parameters go
// in one Cookie header, in declaration order, followed by an API key
// credential sent in a cookie; none is sent when another source sets the
// Cookie header, and a header parameter named Cookie is not sent beside a
// credential cookie. A tool whose operation requires a security scheme
// attaches a credential, asks the client for one through ADK's credential
// request flow, or returns an error when it can do neither; section
// Credentials says which.
//
// # Outbound URL safety and TLS
//
// By default (Config.AllowPrivateNetworkAccess false), every tool validates
// its outbound URL before sending a request: it refuses schemes other than
// http and https, malformed authorities, blocked hostnames (localhost,
// metadata, metadata.goog, *.localhost, *.local, *.internal, *.metadata.goog),
// zoned IPv6 literals, and non-globally-routable IP addresses, returning a
// model-facing {"error": ...} map without sending a request. On a direct
// route, the tool resolves the ASCII (IDNA 2008) host through LookupHost (or
// net.DefaultResolver), screens every address, pins each dial attempt to the
// vetted IPs while preserving the Host header and TLS SNI, and disables
// automatic redirect following even when HTTPClient enables redirects. Use
// Config.Proxy to supply a custom proxy selector; custom http.RoundTripper
// implementations can inspect the per-request security constraints via
// [RequestInfoFromContext]. Set AllowPrivateNetworkAccess to true only when
// the tool is intended to reach loopback or private endpoints.
//
// For the default HTTP client (when HTTPClient is nil), Config.CABundlePath,
// Config.InsecureSkipVerify, and Config.TLSConfig control server TLS
// verification and are mutually exclusive (setting more than one causes New
// or NewTool to fail with ErrInvalidToolConfig, even when HTTPClient is set).
// When HTTPClient and TLSConfig are nil and a default Google client
// certificate is enabled in the environment, requests to
// https://*.googleapis.com automatically present the client certificate and
// route to *.mtls.googleapis.com (honoring GOOGLE_API_USE_MTLS_ENDPOINT)
// while keeping CABundlePath and InsecureSkipVerify active.
//
// # Credentials
//
// A tool's security scheme is Config.AuthScheme when set, and otherwise the
// entry of the specification's components.securitySchemes that the
// operation's security requirement names. The tool sends a credential the way
// its scheme says: an API key in the scheme's header, query parameter or
// cookie, an HTTP credential as a Basic or Bearer Authorization header, and an
// OAuth2 or OpenID Connect access token under an oauth2 or openIdConnect
// scheme as a Bearer Authorization header. A serviceAccount credential is
// first exchanged for a token, which is sent as a Bearer Authorization header.
// A credential that does not fit the scheme, such as an OAuth2 credential
// under an apiKey scheme or an API key credential without a key, makes the
// call return an error wrapping ErrInvalidAuthConfig without sending a
// request.
//
// A tool asks the client for a credential when nothing is stored for it in
// the session (see Credential lifecycle), the client has not answered an
// earlier request, and either no credential is configured and the scheme is
// apiKey or http, or the scheme is oauth2 or openIdConnect and the configured
// credential is an OAuth2 client with a ClientID and no access token. Its
// call then returns
// {"pending": true, "message": "Needs your authorization to access your data."}
// to the model and sends no request, and ADK yields an adk_request_credential
// function call (see package exp/authflow) after the event holding that
// function response, then ends the invocation. When the client answers the
// request, ADK runs the tool call again and the tool sends the answer.
//
// Under an oauth2 or openIdConnect scheme the request needs the OAuth2 client,
// so a tool cannot ask without one: when nothing is stored and the configured
// credential is nil, has no OAuth2 field, or has an empty ClientID, the call
// returns an error wrapping ErrMissingAuthCredential and sends no request. A
// call with a nil context that would have to ask returns that error too.
//
// # Credential lifecycle
//
// A tool with a security scheme keeps the credential it obtains in session
// state, under a key derived from the scheme and the configured credential:
//
//	<schemeType>_<digest>_<credentialType>_<digest>_existing_exchanged_credential
//
// or <schemeType>_<digest>__existing_exchanged_credential when no credential
// is configured. Neither CredentialKey nor transient OAuth2 fields such as the
// access token or redirect URI change the key. When the client answers a
// credential request, the answer is stored there as a toolauth.Credential
// value without the OAuth2 client secret, which the tool takes from its
// configuration whenever it needs it. Later calls in the session, including
// calls in later invocations, read this stored credential before the
// configured one or the client's answer, so the user is not asked again.
//
// An OAuth2 or OpenID Connect access token that expires within 60 seconds is
// refreshed before the call when the credential holds a refresh token and a
// ClientID, the scheme names a token endpoint (an OpenID Connect
// TokenEndpoint, or the TokenURL of an OAuth2 authorization-code or
// client-credentials flow), and the client authenticates with a method the
// tool supports: TokenEndpointAuthMethod empty, client_secret_basic or
// client_secret_post, or, for a client without a secret, any method but
// private_key_jwt. A refreshed stored credential is written back; a refreshed
// configured credential is not stored, so it is refreshed on every call while
// it stays expired. When one of these conditions does not hold, or the token
// endpoint fails, the call goes out with the old access token.
//
// A serviceAccount credential is exchanged for an access token or an ID
// token, kept by the toolset, or by a tool built with [NewTool], until 300
// seconds before it expires; an access token from Application Default
// Credentials carries the quota project in an x-goog-user-project header. The
// token request ends when the call's context does, and after 120 seconds at
// the latest; the call then fails, and the next call exchanges again.
//
// Config.HTTPClient and ToolConfig.HTTPClient send only the API requests.
// Token requests, which redeem an authorization code, refresh a token or
// exchange a service-account credential, use the *http.Client stored under
// oauth2.HTTPClient in the call's context, or http.DefaultClient when there is
// none. To send them through a proxy, put such a client in the context the
// agent runs with, for example the one given to runner.Runner.Run. Two
// exchanges do not read it: an ID token for a service-account key of the
// googleapis.com universe, and a token from the Compute Engine metadata server
// for Application Default Credentials. The Google auth library requests those
// with its own HTTP client.
//
// A 401 response to a call that has a context and sent a credential, whose
// WWW-Authenticate challenge is missing or names invalid_token, starts a
// recovery, once per session and credential at a time: the key
// temp:_adk_reauth_attempted_<key> marks it, and a concurrent call that finds
// it taken reports the 401 at once. When a stored credential holds a refresh
// token, the recovery refreshes it as if it had expired and retries the call
// once with the new access token; when that refresh was already spent, the
// recovery reports the 401. When there is no such stored credential, or the
// refresh gives no new access token, a tool with an oauth2 or openIdConnect
// scheme whose configured OAuth2 client has a ClientID asks the user to
// authorize again, evicts the stored credential, and returns
// {"pending": true, "message": ...}; any other tool reports the 401 to the
// model. Each of the two steps happens at most once per credential, counted under
// _adk_recovery_refreshes:<key> and _adk_reauth_requests:<key>, until a call
// gets a response other than 401, which sets both counts back to 0. After a
// re-authorization that did not help, the tool returns an error telling the
// model not to retry.
package openapitoolset
