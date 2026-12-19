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

package agentregistry

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/url"
	"strings"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/agent"
	remoteagent "google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/mcptoolset"
)

// egressConfig holds the resolved options shared by the factory helpers.
type egressConfig struct {
	httpClient *http.Client
	headers    map[string]string
	// toolNamePrefix is set by [WithMCPToolNamePrefix]. It is not egress, but
	// MCPToolsetOption shares this struct with the egress options.
	toolNamePrefix bool
}

func applyRemoteAgentOptions(opts []RemoteAgentOption) egressConfig {
	var ec egressConfig
	for _, opt := range opts {
		opt(&ec)
	}
	return ec
}

func applyMCPToolsetOptions(opts []MCPToolsetOption) egressConfig {
	var ec egressConfig
	for _, opt := range opts {
		opt(&ec)
	}
	return ec
}

// addHeaders merges h into e.headers: it adds new keys and overwrites existing
// ones, and never removes a key.
func addHeaders(e *egressConfig, h map[string]string) {
	if len(h) == 0 {
		return
	}
	if e.headers == nil {
		e.headers = make(map[string]string, len(h))
	}
	maps.Copy(e.headers, h)
}

// RemoteAgentOption customizes [Client.RemoteAgent].
type RemoteAgentOption func(*egressConfig)

// MCPToolsetOption customizes [Client.MCPToolset].
type MCPToolsetOption func(*egressConfig)

// WithA2AHTTPClient sets the HTTP client used to reach the remote A2A agent.
// A2A egress is not auto-authenticated, so set this to authenticate requests to
// the remote agent. The default ([http.DefaultClient]) has no timeout; bound
// egress on the client's Transport rather than via http.Client.Timeout, which
// is a deadline over the whole request and would truncate streaming responses.
func WithA2AHTTPClient(c *http.Client) RemoteAgentOption {
	return func(e *egressConfig) { e.httpClient = c }
}

// WithA2AHeaders adds or overwrites static headers on every request sent to the
// remote A2A agent. Repeated calls accumulate; a later value wins on a key conflict.
func WithA2AHeaders(h map[string]string) RemoteAgentOption {
	return func(e *egressConfig) { addHeaders(e, h) }
}

// WithMCPHTTPClient sets the HTTP client used to reach the MCP server. It
// overrides the default (an Application Default Credentials client for
// https://*.googleapis.com endpoints, else [http.DefaultClient]). The default
// has no timeout; bound egress on the client's Transport rather than via
// http.Client.Timeout, which is a deadline over the whole request and would
// truncate streaming responses.
func WithMCPHTTPClient(c *http.Client) MCPToolsetOption {
	return func(e *egressConfig) { e.httpClient = c }
}

// WithMCPHeaders adds or overwrites static headers on every request sent to the
// MCP server. Repeated calls accumulate; a later value wins on a key conflict.
func WithMCPHeaders(h map[string]string) MCPToolsetOption {
	return func(e *egressConfig) { addHeaders(e, h) }
}

// WithMCPToolNamePrefix chooses whether [Client.MCPToolset] exposes each tool
// as "<prefix>_<tool>". The prefix is the server's display name, or its
// resource name when the display name is empty, cleaned as follows: each
// character outside ASCII [a-zA-Z0-9_] becomes an underscore, runs of
// underscores collapse to one, leading and trailing underscores are trimmed,
// and an underscore goes before a leading digit. A server with display name
// "Data MCP" exposes its "search" tool as "Data_MCP_search". MCP calls still
// use the server-side name. The last call wins; without the option, tools keep
// their server-side names.
//
// A future major version (v3) is planned to prefix by default. Pass false to
// keep server-side names across that change.
//
// Prefixed names are what tool callbacks, confirmation providers and
// [tool.FilterToolset] predicates see, and what a model's function calls and
// a saved session contain, so turning the option on for an existing agent
// renames every tool its prompts and callbacks refer to.
//
// Two tools with the same exposed name make every model request fail with a
// duplicate tool error. Different prefixes can still meet: server "a" with
// tool "b_c" and server "a_b" with tool "c" both expose "a_b_c". Names are not
// length-checked, and models cap function names (OpenAI, for example, at 64
// characters). A resource name used as the prefix is long.
//
// adk-python always prefixes. Where this option differs from it:
//   - It is off by default in v2, because turning it on renames existing
//     tools.
//   - An empty display name falls back to the resource name. adk-python falls
//     back only when the record has no displayName, and an empty one gives no
//     prefix.
//   - A name that cleans to nothing, such as one of only symbols, CJK
//     characters or spaces, makes [Client.MCPToolset] return an error naming
//     the resource. adk-python adds no prefix.
//   - [tool.FilterToolset] predicates see prefixed names. adk-python's
//     tool_filter sees the server-side ones.
//   - adk-python skips a tool whose prefixed name is a reserved ADK tool name.
//     Go keeps it, so a prefixed name equal to "transfer_to_agent" or
//     "set_model_response" fails as a duplicate tool when the agent also adds
//     that tool: transfer_to_agent when it has transfer targets,
//     set_model_response when its output schema needs that tool to be
//     combined with tools.
func WithMCPToolNamePrefix(on bool) MCPToolsetOption {
	return func(e *egressConfig) { e.toolNamePrefix = on }
}

// egressClient selects the HTTP client used to reach an MCP endpoint at rawURL.
// Precedence: an explicit override, then (for a Google API endpoint) the
// registry's authenticated client, then a default client. Static headers, if
// any, are layered on via a cloned client so shared clients are never mutated.
func (c *Client) egressClient(rawURL string, ec egressConfig) *http.Client {
	base := ec.httpClient
	if base == nil {
		if isGoogleAPI(rawURL) {
			// Reusing the registry's client differs in two ways from
			// adk-python, whose MCP egress adds Authorization and
			// Content-Type but never x-goog-user-project (_get_auth_headers).
			// The client's transport also sends X-Goog-User-Project when
			// GOOGLE_CLOUD_QUOTA_PROJECT or the credentials name a quota
			// project, as every client built on the Google API transport does.
			// And the headers that transport sets, Authorization among them,
			// win over WithMCPHeaders, which clientWithHeaders sets before the
			// transport runs. adk-python lets a registry-level header provider
			// replace the bearer; Go has no such provider, and a caller
			// replaces the credentials with WithMCPHTTPClient instead.
			base = c.httpClient
		} else {
			base = http.DefaultClient
		}
	}
	return clientWithHeaders(base, ec.headers)
}

// isGoogleAPI reports whether a request to rawURL goes, over TLS, to a DNS name
// under googleapis.com. It follows adk-python's is_googleapis_url and is
// stricter in one way: the host may hold only the characters of a DNS name.
// That leaves out an IP address, whose IPv6 zone can end in the suffix while
// the address is anyone's. A URL with userinfo is rejected, because HTTP
// clients disagree on which host it names.
func isGoogleAPI(rawURL string) bool {
	u, err := url.Parse(rawURL)
	if err != nil || u.Scheme != "https" || u.User != nil {
		return false
	}
	const suffix = ".googleapis.com"
	host := u.Hostname()
	for i := range len(host) {
		if c := host[i]; !('a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || '0' <= c && c <= '9' || c == '-' || c == '.') {
			return false
		}
	}
	i := len(host) - len(suffix)
	return i >= 0 && strings.EqualFold(host[i:], suffix)
}

// clientWithHeaders returns a client that adds or overwrites the given static
// headers on every request. If there are no headers, base is returned unchanged.
// Otherwise base is shallow-copied so the caller's client is not mutated.
func clientWithHeaders(base *http.Client, headers map[string]string) *http.Client {
	if len(headers) == 0 {
		return base
	}
	clone := *base
	clone.Transport = &headerRoundTripper{base: base.Transport, headers: headers}
	return &clone
}

// headerRoundTripper adds a fixed set of headers to each request.
type headerRoundTripper struct {
	base    http.RoundTripper
	headers map[string]string
}

var _ http.RoundTripper = (*headerRoundTripper)(nil)

func (h *headerRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	rt := h.base
	if rt == nil {
		rt = http.DefaultTransport
	}
	req = req.Clone(req.Context())
	for k, v := range h.headers {
		req.Header.Set(k, v)
	}
	return rt.RoundTrip(req)
}

// cardTypeA2AAgentCard is the Card.Type value for an embedded A2A agent card.
const cardTypeA2AAgentCard = "A2A_AGENT_CARD"

// defaultA2AProtocolVersion is used when the registry does not report one.
const defaultA2AProtocolVersion = "0.3.0"

// RemoteAgent resolves a registered A2A agent into an [agent.Agent] usable as a
// sub-agent. name is the full agent resource name.
//
// The agent card is taken from the registry's embedded card when present, and
// otherwise synthesized from the agent's discrete fields. An embedded card may
// use either the A2A 1.0 shape or the 0.3 shape: a 0.3 card
// names its endpoint in a top-level url, with preferredTransport and
// additionalInterfaces, instead of supportedInterfaces. Egress auth is left to
// the caller: pass [WithA2AHTTPClient] (and/or [WithA2AHeaders]) to authenticate
// requests to the remote agent.
func (c *Client) RemoteAgent(ctx context.Context, name string, opts ...RemoteAgentOption) (agent.Agent, error) {
	info, err := c.GetAgent(ctx, name)
	if err != nil {
		return nil, err
	}

	card, agentName, err := agentCard(info, name)
	if err != nil {
		return nil, err
	}

	ec := applyRemoteAgentOptions(opts)
	// A2A egress is not auto-authenticated (parity with adk-python): use the
	// caller's client or the default, never the registry's ADC client.
	egress := clientWithHeaders(cmp.Or(ec.httpClient, http.DefaultClient), ec.headers)

	return remoteagent.NewA2A(remoteagent.A2AConfig{
		Name:           agentName,
		Description:    card.Description,
		AgentCard:      card,
		ClientProvider: remoteagent.NewA2AClientProvider(a2aClientFactory(egress)),
	})
}

// a2aClientFactory builds an A2A client factory over httpClient that speaks
// A2A 1.0 and 0.3. A registry record can carry a 0.3.x protocolVersion, and a
// record without one is assumed to be 0.3.0. The 0.3 wire format differs from
// 1.0 (the HTTP+JSON binding routes under "/v1", JSON-RPC uses different method
// names, and both carry different payloads), so those interfaces need the a2av0
// transports rather than the current ones. The a2a-go factory picks a transport
// by exact version and otherwise by semver major, which maps 0.3.0 onto
// a2av0.Version.
func a2aClientFactory(httpClient *http.Client) *a2aclient.Factory {
	return a2aclient.NewFactory(
		a2aclient.WithJSONRPCTransport(httpClient),
		a2aclient.WithRESTTransport(httpClient),
		a2av0.WithJSONRPCTransport(a2av0.JSONRPCTransportConfig{Client: httpClient}),
		a2av0.WithRESTTransport(a2av0.RESTTransportConfig{Client: httpClient}),
	)
}

// agentCard resolves an [a2a.AgentCard] plus the cleaned agent name for a
// registered agent, using the embedded card when available and otherwise
// synthesizing one. resourceName is used as a fallback name.
func agentCard(info *Agent, resourceName string) (card *a2a.AgentCard, name string, err error) {
	if info.Card != nil && info.Card.Type == cardTypeA2AAgentCard && len(info.Card.Content) > 0 {
		embedded, err := parseEmbeddedCard(info.Card.Content, resourceName)
		if err != nil {
			return nil, "", err
		}
		agentName := cleanName(embedded.Name)
		if agentName == "" {
			return nil, "", fmt.Errorf("agentregistry: embedded agent card for %q has an empty name", resourceName)
		}
		return embedded, agentName, nil
	}

	url, version, transport, ok := connectionURI(info.Protocols, nil, protocolTypeA2AAgent, "")
	if !ok {
		return nil, "", fmt.Errorf("agentregistry: A2A connection URI not found for agent %q", resourceName)
	}

	displayName := info.DisplayName
	if displayName == "" {
		displayName = resourceName
	}
	agentName := cleanName(displayName)
	if agentName == "" {
		return nil, "", fmt.Errorf("agentregistry: cannot derive a non-empty agent name for %q", resourceName)
	}

	// Default to HTTP+JSON for an unrecognized binding (as adk-python does).
	if transport == "" {
		transport = a2a.TransportProtocolHTTPJSON
	}
	protocolVersion := version
	if protocolVersion == "" {
		protocolVersion = defaultA2AProtocolVersion
	}

	card = &a2a.AgentCard{
		Name:        agentName,
		Description: info.Description,
		Version:     info.Version,
		SupportedInterfaces: []*a2a.AgentInterface{{
			URL:             url,
			ProtocolBinding: transport,
			ProtocolVersion: a2a.ProtocolVersion(protocolVersion),
		}},
		Skills:             toA2ASkills(info.Skills),
		DefaultInputModes:  []string{"text"},
		DefaultOutputModes: []string{"text"},
	}
	return card, agentName, nil
}

// parseEmbeddedCard decodes the agent card a registry record embeds. Content
// that decodes as an A2A 1.0 card with at least one supportedInterfaces entry
// is used as decoded. Anything else is read through the A2A 0.3 compatibility
// parser, as adk-python does (_compat.parse_agent_card): a 0.3 card carries its
// endpoint in a top-level url, so it decodes as a 1.0 card with no interface,
// and a card with 0.3-form securitySchemes does not decode as 1.0 at all. The
// compatibility parser also accepts 1.0 fields, so such a card keeps its
// supportedInterfaces. Unlike adk-python, a clean 1.0 card skips that parser,
// which would map 0.3-only fields such as supportsAuthenticatedExtendedCard
// onto it.
//
// When neither reading yields an interface, the error is the 1.0 decode error
// if there was one, and a no-interfaces error otherwise. Errors from the 0.3
// parser are dropped: some echo the offending card JSON, which can carry
// customer content.
func parseEmbeddedCard(content []byte, resourceName string) (*a2a.AgentCard, error) {
	var card a2a.AgentCard
	decodeErr := json.Unmarshal(content, &card)
	if decodeErr == nil && len(card.SupportedInterfaces) > 0 {
		return &card, nil
	}
	if legacy := parseLegacyCard(content); legacy != nil {
		return legacy, nil
	}
	if decodeErr != nil {
		return nil, fmt.Errorf("agentregistry: decoding embedded agent card for %q: %w", resourceName, decodeErr)
	}
	// Fail fast: an interface-less card would otherwise only error at the
	// first invocation, deep in the a2a client, without the resource name.
	return nil, fmt.Errorf("agentregistry: embedded agent card for %q has no supported interfaces", resourceName)
}

// parseLegacyCard reads content with the a2av0 compatibility parser, which
// takes 0.3 fields and 1.0 fields alike, preferring the 1.0 field when a card
// has both, and returns the card in the 1.0 shape.
// It returns nil when the parser fails or the card has no interface.
func parseLegacyCard(content []byte) *a2a.AgentCard {
	// The 0.3 card schema makes preferredTransport default to JSONRPC, but the
	// a2av0 parser builds the interface for the top-level url only when the
	// field is set, so a url-only card would convert to no interface.
	var probe struct {
		URL                string `json:"url"`
		PreferredTransport string `json:"preferredTransport"`
	}
	if json.Unmarshal(content, &probe) == nil && probe.URL != "" && probe.PreferredTransport == "" {
		var raw map[string]json.RawMessage
		if err := json.Unmarshal(content, &raw); err != nil {
			return nil
		}
		raw["preferredTransport"] = json.RawMessage(`"` + a2a.TransportProtocolJSONRPC + `"`)
		patched, err := json.Marshal(raw)
		if err != nil {
			return nil
		}
		content = patched
	}
	card, err := a2av0.NewAgentCardParser()(content)
	if err != nil || len(card.SupportedInterfaces) == 0 {
		return nil
	}
	return card
}

func toA2ASkills(skills []Skill) []a2a.AgentSkill {
	if len(skills) == 0 {
		return nil
	}
	out := make([]a2a.AgentSkill, 0, len(skills))
	for _, s := range skills {
		out = append(out, a2a.AgentSkill{
			ID:          s.ID,
			Name:        s.Name,
			Description: s.Description,
			Tags:        s.Tags,
			Examples:    s.Examples,
		})
	}
	return out
}

// MCPToolset resolves a registered MCP server into a [tool.Toolset] backed by a
// streamable-HTTP MCP connection. name is the full MCP server resource name.
//
// The endpoint is resolved preferring the JSONRPC binding, then HTTP_JSON. By
// default, requests to https://*.googleapis.com endpoints are authenticated
// with the registry's Application Default Credentials; use [WithMCPHTTPClient]
// and/or [WithMCPHeaders] to override or augment egress.
//
// Tools keep their server-side names unless [WithMCPToolNamePrefix] is on.
//
// Callers must close the returned toolset as described in [mcptoolset.New].
func (c *Client) MCPToolset(ctx context.Context, name string, opts ...MCPToolsetOption) (tool.Toolset, error) {
	server, err := c.GetMCPServer(ctx, name)
	if err != nil {
		return nil, err
	}

	uri, ok := mcpEndpointURI(server)
	if !ok {
		return nil, fmt.Errorf("agentregistry: MCP server endpoint URI not found for %q", name)
	}

	ec := applyMCPToolsetOptions(opts)
	egress := c.egressClient(uri, ec)

	cfg := mcptoolset.Config{
		Transport: &mcp.StreamableClientTransport{
			Endpoint:   uri,
			HTTPClient: egress,
		},
	}
	if ec.toolNamePrefix {
		// adk-python keeps an explicit empty displayName. MCPServer.DisplayName
		// is a string, so an empty value and an absent one look the same, and
		// both fall back.
		prefix := cleanName(cmp.Or(server.DisplayName, name))
		if prefix == "" {
			// adk-python adds no prefix here (base_toolset.py:162). A caller
			// who opted in gets an error instead of unprefixed names. The
			// message leaves out the display name, which is registry data.
			return nil, fmt.Errorf("agentregistry: MCP server %q has no name usable as a tool name prefix", name)
		}
		cfg.ToolNamePrefix = prefix
	}
	return mcptoolset.New(cfg)
}

// mcpEndpointURI returns the MCP server's connection URI, preferring the JSONRPC
// binding and falling back to HTTP_JSON (parity with adk-python).
func mcpEndpointURI(server *MCPServer) (string, bool) {
	if uri, _, _, ok := connectionURI(server.Protocols, server.Interfaces, "", a2a.TransportProtocolJSONRPC); ok {
		return uri, true
	}
	if uri, _, _, ok := connectionURI(server.Protocols, server.Interfaces, "", a2a.TransportProtocolHTTPJSON); ok {
		return uri, true
	}
	return "", false
}
