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

package remoteagent

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"iter"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/a2aproject/a2a-go/v2/a2aclient/agentcard"
	"github.com/a2aproject/a2a-go/v2/log"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/auth"
	agentinternal "google.golang.org/adk/v2/internal/agent"
	iremoteagent "google.golang.org/adk/v2/internal/agent/remoteagent"
	"google.golang.org/adk/v2/internal/googlemtls"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// BeforeA2ARequestCallback is called before sending a request to the remote agent.
//
// If it returns non-nil result or error, the actual call is skipped and the returned value is used
// as the agent invocation result.
type BeforeA2ARequestCallback func(ctx agent.Context, req *a2a.SendMessageRequest) (*session.Event, error)

// A2AEventConverter can be used to provide a custom implementation of A2A event transformation logic.
type A2AEventConverter func(ctx agent.InvocationContext, req *a2a.SendMessageRequest, event a2a.Event, err error) (*session.Event, error)

// AfterA2ARequestCallback is called after receiving a response from the remote agent and converting it to a session.Event.
// In streaming responses the callback is invoked for every request. The default converter passes a nil session event
// with err on a transport or conversion failure, so a callback must check the event before use. An event returned
// together with an error by a BeforeRequestCallbacks entry or a custom Converter is passed on as is.
//
// If it returns non-nil result or error, it gets emitted instead of the original result.
type AfterA2ARequestCallback func(ctx agent.Context, req *a2a.SendMessageRequest, resp *session.Event, err error) (*session.Event, error)

// A2ARemoteTaskCleanupCallback is called if Run exited before a terminal event was received from the remote A2A server.
type A2ARemoteTaskCleanupCallback func(ctx context.Context, card *a2a.AgentCard, client A2AClient, taskInfo a2a.TaskInfo, cause error)

// AgentCardProvider resolves an agent card on each agent invocation.
// Use [NewAgentCardProvider] to create a provider from a URL or file path.
// Callers that want lazy/cached resolution should implement caching within the provider function.
//
// The built-in providers, from [NewAgentCardProvider] and
// [NewAgentCardProviderWithFetcher], keep the first card that passed their
// checks and names a usable RPC URL, and return it to later calls. They may
// return a card without a usable RPC URL, which they do not keep; the agent
// built by [NewA2A] refuses such a card before it sends anything. A provider of
// your own does its own caching, and its card is used as given unless it
// returns a card a built-in provider resolved with the context it received.
type AgentCardProvider func(ctx context.Context) (*a2a.AgentCard, error)

// ErrUnsupportedCardSource is returned by the [AgentCardProvider] that
// [NewAgentCardProvider] builds, for a source carrying a URL scheme the
// provider cannot serve. It is permanent: the same source will not resolve on
// a retry, unlike a file that is missing or a fetch that did not land.
var ErrUnsupportedCardSource = errors.New("unsupported agent card source")

// classifyCardSource reports whether a source names a local file rather than
// an http(s) URL to fetch, and rejects a source carrying some other scheme.
// Without the rejection a source such as "file:///opt/card.json" reaches
// os.ReadFile whole and fails as a missing path, naming something the caller
// never wrote.
//
// A scheme here means the "scheme://" of a hierarchical URL, not every colon.
// A colon is an ordinary character in a POSIX filename, so "cards:v2/card.json"
// is a path and stays one; a source is a URL only once it also carries the two
// slashes. What may sit in front of them is left to net/url to say, so that the
// rule is RFC 3986's and not a second opinion about it.
func classifyCardSource(source string) (isFile bool, err error) {
	prefix, _, hasSlashes := strings.Cut(source, "://")
	if !hasSlashes {
		return true, nil
	}
	// url.Parse lowercases a scheme and stops at the first character a scheme
	// may not hold, so the prefix is a scheme exactly when it survives the trip
	// unchanged. "notes:/a://b" and "dir/sub://x" do not, and are paths.
	u, parseErr := url.Parse(prefix + ":")
	if parseErr != nil || u.Scheme != strings.ToLower(prefix) {
		return true, nil
	}
	if u.Scheme == "http" || u.Scheme == "https" {
		return false, nil
	}
	return false, fmt.Errorf("%w %s: scheme %q is not supported, use http(s):// or a file path", ErrUnsupportedCardSource, describeURL(source), u.Scheme)
}

// ErrUntrustedCardInterface is returned, wrapped, when a card is refused for
// where it points: a card source URL that is neither https nor http on a
// loopback host, and a fetched agent card that declares an interface URL that
// is not https or loopback http, does not parse, or does not share the origin
// it was fetched from. A card that is refused for that and also names no
// usable RPC URL wraps both ErrUntrustedCardInterface and
// [ErrInvalidAgentCard].
var ErrUntrustedCardInterface = errors.New("untrusted agent card interface")

// validateCardInterfaceOrigins constrains where a card fetched over the
// network may aim RPC traffic.
//
// A card served from a trusted, configured source URL is not itself trusted
// content: the response is JSON from whatever answered that request, which
// could be a compromised or misconfigured server, a MITM on the fetch, or a
// domain that has since changed hands. agentcard.DefaultResolver.Resolve
// performs no check that a resolved card's declared interfaces have anything
// to do with where the card was fetched from -- confirmed directly against
// the resolver's own source (v2.4.0, the version this package depends on):
// it fetches, parses, and returns the card with no validation of its
// contents at all. Without this check, every one of the card's declared
// interface URLs is followed with no verification, meaning every subsequent
// A2A request for this agent -- including whatever credential material the
// request path carries -- would go to wherever the card says, not wherever
// it was actually fetched from.
//
// Every interface the card declares is checked, not only whichever one a
// given transport negotiation would select, since any of them could end up
// being used. Each must be https, or http on a loopback host (the shape
// local-development tooling emits, and a host an attacker who does not
// already control this machine cannot redirect a fetch to), and must share
// the origin of the configured agent card source -- not necessarily the
// origin the fetch actually landed on, if the resolver followed a redirect.
// Pinning to the configured source rather than the final URL is
// intentional: pinning to wherever a fetch actually lands would let an open
// redirect move the trust anchor.
//
// Only called for a card fetched over http(s); a card read from a local
// file did not come off the network here, and its target is left to the
// caller.
func validateCardInterfaceOrigins(card *a2a.AgentCard, source string) error {
	sourceURL, err := url.Parse(source)
	if err != nil {
		return fmt.Errorf("%w: Invalid agent card source URL: %s, error: %w", ErrUntrustedCardInterface, describeURL(source), redactCause(err, source))
	}
	sourceScheme, sourceHost, sourcePort := urlOrigin(sourceURL)

	for _, iface := range card.SupportedInterfaces {
		if iface == nil {
			continue
		}
		ifaceURL, err := url.Parse(iface.URL)
		if err != nil {
			return fmt.Errorf("%w: Invalid RPC URL in agent card: %s, error: %w", ErrUntrustedCardInterface, describeURL(iface.URL), redactCause(err, iface.URL))
		}
		if ifaceURL.Scheme != "https" && !isLoopbackHost(ifaceURL.Hostname()) {
			return fmt.Errorf("%w: Agent card RPC URL must use https, or http on a loopback host: %s", ErrUntrustedCardInterface, describeURL(iface.URL))
		}
		ifaceScheme, ifaceHost, ifacePort := urlOrigin(ifaceURL)
		// A Google API's mTLS host counts as its plain host, as in
		// adk-python's _card_target_origin: with a client certificate
		// requests go to the mTLS host, so a card fetched from one may name
		// the other. adk-python takes every *.mtls.googleapis.com name for
		// one. This takes the mTLS names of hosts that have one.
		sameHost := ifaceHost == sourceHost || googlemtls.Twins(ifaceURL.Hostname(), sourceURL.Hostname())
		if ifaceScheme != sourceScheme || !sameHost || ifacePort != sourcePort {
			return fmt.Errorf("%w: Agent card RPC URL must have the same origin as the location the card was fetched from (%s): %s",
				ErrUntrustedCardInterface, describeURL(source), describeURL(iface.URL))
		}
	}
	return nil
}

// defaultPorts maps a scheme to the port a URL omitting one implies.
var defaultPorts = map[string]string{"http": "80", "https": "443"}

// urlOrigin returns the (scheme, host, port) triple identifying u's origin.
// The hostname is case-folded and the port is normalized to the scheme's
// default when u omits one, mirroring the comparison adk-python's
// _url_origin performs (with its _DEFAULT_PORTS table). Comparing
// url.URL.Host directly, as an earlier version of this check did, treats
// "https://Agent.Example.com" as a different origin from
// "https://agent.example.com", and "https://agent.example.com:443" as
// different from "https://agent.example.com" -- rejecting same-origin
// cards that spell the port explicitly or the host in a different case,
// even though DNS hostnames are case-insensitive and both name the same
// origin.
func urlOrigin(u *url.URL) (scheme, host, port string) {
	scheme = u.Scheme
	host = strings.ToLower(u.Hostname())
	port = u.Port()
	if port == "" {
		port = defaultPorts[scheme]
	}
	return scheme, host, port
}

// isLoopbackHost reports whether hostname names this machine itself
// (loopback), not a remote host.
//
// A hostname is loopback only if it parses as a loopback IP address, or is
// "localhost" or a subdomain of it (RFC 6761 reserves the whole
// *.localhost space to loopback resolution, and "app.localhost" is a
// common local-development shape). A plain prefix or substring test on the
// hostname string is not equivalent to either check: "127.evil.com" is an
// ordinary registrable DNS name an attacker controls, not the loopback
// address its text merely starts with, and net.ParseIP correctly rejects
// it as not an IP at all.
func isLoopbackHost(hostname string) bool {
	h := strings.ToLower(hostname)
	if h == "localhost" || strings.HasSuffix(h, ".localhost") {
		return true
	}
	if ip := net.ParseIP(hostname); ip != nil {
		return ip.IsLoopback()
	}
	return false
}

// NewAgentCardProvider creates an [AgentCardProvider] that resolves an agent card from the given source.
// The source can be an http(s) URL or a local file path; surrounding whitespace
// is ignored. A source carrying any other scheme, such as "file://", is
// rejected rather than read as a path.
//
// A URL source is fetched with the a2a-go resolver and opts. A URL with no
// path or the root path is fetched at /.well-known/agent-card.json; any other
// path is fetched as given. When the agent calling the provider has
// [A2AConfig.Auth] set, the fetch carries its credential.
//
// The provider behaves as [NewAgentCardProviderWithFetcher] describes, in this
// order: a URL source that is neither https nor http on a loopback host is
// refused before any request, with or without Auth; then the card is fetched
// or read; then a fetched card whose interface URLs are not https or loopback
// http, or not on the source's origin, is refused, with the RPC URL check's
// verdict first when the card fails both. A file card is not checked for
// where it points.
//
// The provider keeps the first card that passed those checks and names a
// usable RPC URL, so a public card is fetched once, and returns it to every
// later call. A call from an agent with Auth set is per invocation for a URL
// source: it fetches with the credential and neither reads nor fills the kept
// card. The provider does not refuse a card for lacking a usable RPC URL when
// nothing else is wrong with it: it returns that card without keeping it, and
// the agent built by [NewA2A] fails its run with [ErrInvalidAgentCard] before
// any request.
//
// A blank source, a URL without a host and a card file that is not valid JSON
// return errors wrapping [ErrInvalidAgentCard]. No error shows the userinfo,
// query or fragment of a URL.
func NewAgentCardProvider(source string, opts ...agentcard.ResolveOption) AgentCardProvider {
	return NewAgentCardProviderWithFetcher(source, func(ctx context.Context, cardURL string) (*a2a.AgentCard, error) {
		resolver := agentcard.DefaultResolver
		if client := iremoteagent.CardFetchClientFrom(ctx); client != nil {
			resolver = agentcard.NewResolver(client)
		}
		return resolver.Resolve(ctx, cardURL, opts...)
	})
}

// requireSecureCardSource refuses a card source URL that is neither https nor
// http on a loopback host, before any request goes out, the same rule
// validateCardInterfaceOrigins applies to the interfaces the card names.
// It applies to every URL source, because the fetch may carry the
// invocation's credential.
func requireSecureCardSource(source string) error {
	u, err := url.Parse(source)
	if err != nil {
		return fmt.Errorf("%w: Invalid agent card source URL: %s, error: %w", ErrUntrustedCardInterface, describeURL(source), redactCause(err, source))
	}
	if u.Scheme != "https" && !isLoopbackHost(u.Hostname()) {
		return fmt.Errorf("%w: Agent card URL must use https, or http on a loopback host: %s", ErrUntrustedCardInterface, describeURL(source))
	}
	return nil
}

// A2AConfig is used to describe and configure a remote agent.
type A2AConfig struct {
	Name string
	// Description of the agent's capability. When empty, the agent's
	// description is the description of AgentCard (from construction) or of
	// the card a source resolves to (from its first resolution; file sources
	// only). A configured description always wins.
	Description string

	// AgentCard is a static agent card. Either AgentCard or AgentCardProvider must be set.
	// It is used as given: nothing is fetched and the card is not checked.
	// Its description becomes the agent's when Description is empty.
	AgentCard *a2a.AgentCard
	// AgentCardProvider resolves an agent card on each agent invocation.
	// Use [NewAgentCardProvider] to create a provider from a URL or file path.
	// Either AgentCard or AgentCardProvider must be set.
	//
	// When a built-in provider supplies the card, the run fails with an error
	// wrapping [ErrInvalidAgentCard] before any request if the card names no
	// usable RPC URL: the first JSONRPC interface, else the first interface,
	// whose URL has a scheme and a host.
	AgentCardProvider AgentCardProvider

	// BeforeAgentCallbacks are called sequentially before the agent starts its
	// run. See [agent.BeforeAgentCallback] for how return values affect execution.
	BeforeAgentCallbacks []agent.BeforeAgentCallback
	// BeforeRequestCallbacks will be called in the order they are provided until
	// there's a callback that returns a non-nil result or error. Then the
	// actual request is skipped, and the returned response/error is used.
	//
	// This provides an opportunity to inspect, log, or modify the request object.
	// It can also be used to implement caching by returning a cached
	// response, which would skip the actual remote agent call.
	BeforeRequestCallbacks []BeforeA2ARequestCallback
	// Converter is used to convert a2a.Event to session.Event. If not provided, adka2a.ToSessionEvent
	// is used as the default implementation and transport and conversion errors are returned from Run.
	Converter A2AEventConverter
	// AfterRequestCallbacks will be called in the order they are provided until
	// there's a callback that returns a non-nil result or error. Then
	// the actual remote agent event is replaced with the returned result/error.
	//
	// This is the ideal place to log agent responses, collect metrics on token or perform
	// pre-processing of events before a mapper is invoked.
	AfterRequestCallbacks []AfterA2ARequestCallback
	// AfterAgentCallbacks are called sequentially after the agent completes its
	// run. See [agent.AfterAgentCallback] for when they are skipped and how return
	// values affect execution.
	AfterAgentCallbacks []agent.AfterAgentCallback

	// AllowTransferToAgent controls whether a transfer_to_agent value set by
	// the remote A2A peer in its response metadata is honored by the local
	// orchestrator.
	//
	// TransferToAgent drives which agent runs next within the caller's own
	// configured multi-agent tree, so accepting it from a remote peer lets
	// that peer redirect the local orchestrator's control flow. This
	// defaults to false (the peer-supplied value is redacted) so that
	// connecting to an agent you do not fully trust is safe by default. Set
	// this to true only for closed, trusted deployments that rely on the
	// remote peer being able to select the next local agent.
	//
	// This is applied uniformly after conversion, whether the default
	// converter or a custom Converter is used.
	AllowTransferToAgent bool

	// A2APartConverter is a custom converter for converting A2A parts to GenAI parts.
	// Implementations should generally remember to leverage adka2a.ToGenAiPart for default conversions
	// nil returns are considered intentionally dropped parts.
	A2APartConverter adka2a.A2APartConverter

	// GenAIPartConverter is a custom converter for converting GenAI parts to A2A parts.
	// Implementations should generally remember to leverage adka2a.ToA2APart for default conversions
	// nil returns are considered intentionally dropped parts.
	GenAIPartConverter adka2a.GenAIPartConverter

	// ClientProvider can be used to provide a custom implementation of A2A message sending.
	//
	// It cannot be combined with Auth, so nothing this package attaches for
	// auth reaches it: neither the context it receives nor the one its client
	// receives per call carries a credential scope. A provider doing its own
	// auth works out the identity itself, and CredentialScope builds the key
	// this package would have used.
	//
	// The provider is called from two places, and only one of them has an
	// invocation. When this agent runs, the provider receives the ADK
	// invocation context, so it can compute CredentialScope(ctx.Session(),
	// name) there and have its client attach the scope to every call, the
	// cleanup CancelTask included — that call's own context is a plain
	// detached one, so the scope has to be captured when the client is built.
	// When an adka2a server hosting this agent cancels an abandoned child task,
	// it calls the provider with its own request context, which is not an
	// agent.InvocationContext and carries no scope. Check the type assertion
	// rather than making it unconditionally. CredentialScope cannot be rebuilt
	// there: nothing on that context carries the session id. What a provider
	// can rely on is the authenticated caller, through
	// a2asrv.CallContextFrom(ctx), and only when the server runs an
	// authenticator. Without one, nothing on that call identifies the caller.
	ClientProvider A2AClientProvider

	// Auth, when set, resolves an end-user credential and applies it to every
	// A2A call this agent makes: the message send, the CancelTask the run loop
	// issues when it exits before a terminal event, and the agent card fetch
	// when the card comes from NewAgentCardProvider with a URL. Such a fetch
	// is made on every invocation and its card is not kept, because it was
	// fetched with the invocation's credential. A card fetched by a provider
	// of your own is not covered. It cannot be combined with a custom
	// ClientProvider; set one or the other.
	//
	// The credential decides where it goes, through its own Apply, as it does
	// for the field of the same name on mcptoolset.Config — a bare
	// auth.OAuth2Credential excepted, which is minted here, see below. The agent
	// card's security section is not consulted, so every auth.Credential works
	// and a card that declares no security still gets the credential. This
	// matches adk-python's RemoteA2aAgent, whose configured auth scheme decides
	// the header. A bare auth.OAuth2Credential's token is sent as a bearer
	// token, and one of any other type is rejected rather than sent
	// mislabeled. Wrapped in another credential, such as auth.WithHeaders, it
	// writes itself, token type included.
	//
	// A credential that cannot be resolved or applied fails the call instead of
	// letting it go out unauthenticated. adk-python fails closed as well, by
	// pausing the invocation to ask the user for consent. That round-trip is
	// not supported here yet: an *auth.ConsentRequiredError fails the call like
	// any other error, so use static tokens, API keys, or 2-legged and
	// service-account sources. A failure during cleanup means the CancelTask is
	// not sent, which leaves the remote task running.
	//
	// Enable Auth only for remote agents whose card comes from a trusted
	// source, since the card decides where the request goes. An
	// attacker-influenced card could point the credential at an endpoint it
	// controls, and a card naming an http:// interface sends it in cleartext,
	// which is logged once per interface. A redirect that leaves the card's
	// host, or downgrades its scheme, is refused, because the credential would
	// follow it, and a card source URL must use https or a loopback host, with
	// or without Auth. A *.googleapis.com host and its .mtls.googleapis.com
	// name count as one host there, between https URLs.
	//
	// The provider is called once per invocation and its credential reused for
	// every call that invocation makes, as adk-python caches it. It is called
	// concurrently across concurrent invocations of the same agent. Its scope
	// identifies both the caller and the callee, so a provider that caches per
	// scope neither crosses users nor sends one remote agent's token to
	// another: a2aclient.SessionIDFrom(ctx) yields the app name, user id,
	// session id and this agent's Name, each percent-encoded and joined with
	// "/". The acting user is also available the way the auth.CredentialProvider
	// contract describes, through agent.IdentityFromContext, and ctx is the
	// agent.InvocationContext, which a provider may type-assert. Both hold on
	// every call made for an invocation. Neither holds on the cancel an adka2a
	// server issues for an abandoned child task, where only the scope is
	// present.
	//
	// The scope is only as trustworthy as the identity behind it. Behind an
	// adka2a server the identity comes from the A2A call context, and with no
	// authenticator configured the server synthesizes it from the context id
	// the calling peer chose — so the scope is peer-chosen too, and a provider
	// caching per scope would hand one peer the credential resolved for
	// another. Set Auth on a remote agent reached that way only when the server
	// authenticates its callers.
	//
	// The credential a provider returns should depend on nothing finer than
	// that scope. Concurrent OAuth2 mints and Apply calls for one scope are
	// collapsed into one, so a credential built per invocation could find its
	// result answered by the one a sibling invocation resolved.
	Auth auth.CredentialProvider

	// MessageSendConfig is attached to a2a.SendMessageRequest sent on every agent invocation.
	MessageSendConfig *a2a.SendMessageConfig

	// RemoteTaskCleanupCallback is called if Run exited before a terminal event was received from the remote A2A server.
	// If Run exited due to an error including context cancellation it will be passed as cause.
	// The context passed to this callback is the original context, but with Err() removed by context.WithoutCancel.
	// With Auth set it is additionally wrapped so it is still an
	// agent.InvocationContext and still carries the credential scope, which is
	// what lets a cancel this callback issues be authenticated.
	// If no callback is provided the default behavior is to make a cancel RPC request with 5 second timeout.
	RemoteTaskCleanupCallback A2ARemoteTaskCleanupCallback
}

// NewA2A creates a remote A2A agent. A2A (Agent-To-Agent) protocol is used for communication with an
// agent which can run in a different process or on a different host.
//
// Unless ClientProvider is set, an https request to a *.googleapis.com host
// presents the client certificate the environment provides, if any, and goes
// to the host's .mtls.googleapis.com name. Whether there is a certificate
// follows the rule [google.golang.org/adk/v2/auth/gcp.NewClient] documents.
// GOOGLE_API_USE_MTLS_ENDPOINT=never keeps the host as given, and so do the
// multi-region *.us.rep and *.eu.rep hosts, which have no such name. The
// agent card fetch does the same only with Auth: without it the fetch
// presents no certificate.
//
// When cfg.Description is empty, the agent's description is the description of
// cfg.AgentCard, and otherwise the description of the first card a built-in
// file-source provider resolves to and keeps, from that run on. Description()
// may be read concurrently with runs.
func NewA2A(cfg A2AConfig) (agent.Agent, error) {
	if cfg.AgentCard == nil && cfg.AgentCardProvider == nil {
		return nil, fmt.Errorf("either AgentCard or AgentCardProvider must be provided")
	}
	if isTypedNil(cfg.Auth) {
		return nil, fmt.Errorf("A2AConfig.Auth holds a nil %T; leave the field unset instead", cfg.Auth)
	}
	if cfg.Auth != nil && cfg.ClientProvider != nil {
		return nil, fmt.Errorf("A2AConfig.Auth cannot be combined with a custom ClientProvider; wire the credential into your ClientProvider instead. When this agent runs, the context the provider receives is the ADK invocation context: compute remoteagent.CredentialScope(ctx.Session(), name) there and have the client it returns attach it with a2aclient.AttachSessionID on every call, the cleanup CancelTask included. An adka2a server cancelling an abandoned child task calls the provider with its own request context instead, which is not an agent.InvocationContext, so check the assertion. See A2AConfig.ClientProvider")
	}
	var authClient, cardClient *http.Client
	if cfg.ClientProvider == nil {
		// Without Auth a bound token can still be sent, from a header the
		// caller attaches, so both clients present the client certificate.
		rpcClient := &http.Client{Timeout: a2aRequestTimeout, Transport: googlemtls.NewTransport(nil)}
		if cfg.Auth != nil {
			authClient = authHTTPClient(cfg.Auth)
			cardClient = cardFetchHTTPClient(authClient)
			rpcClient = authClient
		}
		cfg.ClientProvider = NewA2AClientProvider(a2aclient.NewFactory(
			a2aclient.WithJSONRPCTransport(rpcClient),
			a2aclient.WithRESTTransport(rpcClient),
		))
	}

	remoteAgent := &a2aAgent{
		cardClient: cardClient,
		serverConfig: &iremoteagent.A2AServerConfig{
			AgentCard:         cfg.AgentCard,
			AgentCardProvider: cfg.AgentCardProvider,
			ClientProvider:    cfg.ClientProvider,
			OwnsAuthScope:     cfg.Auth != nil,
			CardFetchClient:   cardClient,
		},
	}
	agent, err := agent.New(agent.Config{
		Name:                 cfg.Name,
		Description:          cmp.Or(cfg.Description, cardDescription(cfg.AgentCard)),
		BeforeAgentCallbacks: cfg.BeforeAgentCallbacks,
		AfterAgentCallbacks:  cfg.AfterAgentCallbacks,
		Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return remoteAgent.run(ic, cfg)
		},
	})
	if err != nil {
		return nil, err
	}

	internalAgent, ok := agent.(agentinternal.Agent)
	if !ok {
		return nil, fmt.Errorf("internal error: failed to convert to internal agent")
	}
	state := agentinternal.Reveal(internalAgent)
	state.AgentType = agentinternal.TypeRemoteAgent
	state.Config = iremoteagent.RemoteAgentState{A2A: remoteAgent.serverConfig}
	state.DescriptionFallback = remoteAgent.currentAdoptedDescription

	return agent, nil
}

type a2aAgent struct {
	serverConfig *iremoteagent.A2AServerConfig
	// cardClient applies A2AConfig.Auth to a card fetch. Nil when Auth is unset.
	cardClient *http.Client
	// warnedCleartext holds the http:// interfaces already reported, so each
	// is reported once per agent rather than once per invocation, and a card
	// that later names a different one is reported again.
	warnedCleartext sync.Map
	// adopted holds the description taken from a source's card, nil until
	// one is adopted. It is set at most once, by compare-and-swap, because
	// concurrent invocations adopt while parents read Description().
	adopted atomic.Pointer[string]
}

// cardDescription returns the description of card, or "" for a nil card.
func cardDescription(card *a2a.AgentCard) string {
	if card == nil {
		return ""
	}
	return card.Description
}

// adoptDescription stores the description card lends the agent, as reported by
// r, unless one is stored already. The first adoption wins: a description is
// adopted only while the agent has none.
func (a *a2aAgent) adoptDescription(card *a2a.AgentCard, r iremoteagent.CardResolution) {
	if text, ok := adoptable(card, r); ok {
		a.adopted.CompareAndSwap(nil, &text)
	}
}

// currentAdoptedDescription returns the adopted description, or "" when none
// is adopted. It is safe for concurrent use with adoptDescription.
func (a *a2aAgent) currentAdoptedDescription() string {
	if text := a.adopted.Load(); text != nil {
		return *text
	}
	return ""
}

// adoptable returns the description card lends the agent: its non-empty
// description when a built-in provider keeps the card (so it passed every
// check) and read it from a file. A URL card's description is text the peer
// controls, which must not reach the model unfenced, so it is not adopted.
func adoptable(card *a2a.AgentCard, r iremoteagent.CardResolution) (string, bool) {
	if !r.Shared || r.FromNetwork {
		return "", false
	}
	text := cardDescription(card)
	return text, text != ""
}

func (a *a2aAgent) run(ctx agent.InvocationContext, cfg A2AConfig) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		// Scope every outgoing call of this invocation to the ADK session so
		// the auth transport can resolve a credential for it: the card fetch,
		// the message send below, and the cleanup CancelTask the deferred
		// cleanup issues. It is built before the card is resolved because the
		// card fetch is authenticated too.
		sendCtx := authSendContext(ctx, cfg, a.cardClient)
		// The provider reports through res whether a source supplied the
		// card. Its context stays an agent.InvocationContext, which the Auth
		// doc lets a custom provider type-assert.
		var res iremoteagent.CardResolution
		resolveCtx := reattachInvocation(sendCtx, iremoteagent.WithCardResolution(sendCtx, &res))
		card, err := iremoteagent.ResolveAgentCard(resolveCtx, a.serverConfig)
		if err != nil {
			yield(nil, fmt.Errorf("agent card resolution failed: %w", err))
			return
		}
		// A static card, or one from a custom provider that delegated to no
		// built-in provider, is used as given.
		if res.FromSource {
			if err := validateCardRPCURL(card); err != nil {
				yield(nil, fmt.Errorf("agent card resolution failed: %w", err))
				return
			}
		}
		a.adoptDescription(card, res)
		if cfg.Auth != nil {
			// Only a fetched card is checked at resolution time, so a static,
			// file-sourced or caller-provided one reaches here unvalidated.
			// Once per interface — the card is usually static, and the operator
			// needs the fact, not a copy of it per request.
			for _, iface := range cardSendsInClear(card) {
				if _, seen := a.warnedCleartext.LoadOrStore(iface, struct{}{}); !seen {
					log.Warn(ctx, "a2a auth: the agent card names a non-loopback http interface, so the credential will be sent in cleartext",
						"agent", cfg.Name, "interface", iface)
				}
			}
		}

		sender, err := cfg.ClientProvider(sendCtx, card)
		if err != nil {
			yield(nil, fmt.Errorf("sender creation failed: %w", err))
			return
		}
		defer destroy(ctx, sender)

		msg, err := newMessage(ctx, cfg)
		if err != nil {
			yield(nil, fmt.Errorf("message creation failed: %w", err))
			return
		}

		req := &a2a.SendMessageRequest{Message: msg, Config: cfg.MessageSendConfig}
		processor := newRunProcessor(cfg, req)

		if bcbResp, bcbErr := processor.runBeforeA2ARequestCallbacks(ctx); bcbResp != nil || bcbErr != nil {
			if acbResp, acbErr := processor.runAfterA2ARequestCallbacks(ctx, bcbResp, bcbErr); acbResp != nil || acbErr != nil {
				yield(acbResp, acbErr)
			} else {
				yield(bcbResp, bcbErr)
			}
			return
		}

		if len(msg.Parts) == 0 {
			resp := adka2a.NewRemoteAgentEvent(ctx)
			if cbResp, cbErr := processor.runAfterA2ARequestCallbacks(ctx, resp, err); cbResp != nil || cbErr != nil {
				yield(cbResp, cbErr)
			} else {
				yield(resp, nil)
			}
			return
		}

		var lastErr error
		yieldErr := func(err error) bool {
			lastErr = err
			return yield(nil, err)
		}

		var lastEvent a2a.Event
		defer func() {
			err := lastErr
			if err == nil && ctx.Err() != nil {
				err = context.Cause(ctx)
			}
			cleanupRemoteTask(sendCtx, cfg, card, sender, lastEvent, err)
		}()

		processEvent := func(a2aEvent a2a.Event, a2aErr error) bool {
			if a2aEvent != nil {
				lastEvent = a2aEvent
			}

			var err error
			var event *session.Event
			if cfg.Converter != nil {
				event, err = cfg.Converter(ctx, req, a2aEvent, a2aErr)
			} else {
				event, err = processor.convertToSessionEvent(ctx, a2aEvent, a2aErr)
			}

			// See toEventActions: TransferToAgent is restored here, after
			// conversion, only when the caller has opted in via
			// AllowTransferToAgent.
			if err == nil && event != nil && a2aEvent != nil && cfg.AllowTransferToAgent {
				if transferToAgent, ok := adka2a.TransferToAgentFromMeta(a2aEvent.Meta()); ok {
					event.Actions.TransferToAgent = transferToAgent
				}
			}

			if cbResp, cbErr := processor.runAfterA2ARequestCallbacks(ctx, event, err); cbResp != nil || cbErr != nil {
				if cbErr != nil {
					return yieldErr(cbErr)
				}
				event = cbResp
				err = nil
			}

			if err != nil {
				return yieldErr(err)
			}

			if event != nil { // an event might be skipped
				for _, toEmit := range processor.aggregatePartial(ctx, a2aEvent, event) {
					// aggregatePartial may synthesize a brand-new non-partial
					// event from buffered partial chunks (the reassembled
					// artifact). That event has not passed through the
					// after-callbacks, so run them here. The pass-through `event`
					// already ran callbacks above; skip it (same pointer) to
					// avoid invoking callbacks on it twice.
					if toEmit != event {
						if cbResp, cbErr := processor.runAfterA2ARequestCallbacks(ctx, toEmit, nil); cbResp != nil || cbErr != nil {
							if cbErr != nil {
								return yieldErr(cbErr)
							}
							toEmit = cbResp
						}
					}
					if !yield(toEmit, nil) {
						return false
					}
				}
			}
			return true
		}

		if ctx.RunConfig().StreamingMode == agent.StreamingModeNone {
			a2aEvent, a2aErr := sender.SendMessage(sendCtx, req)
			processEvent(a2aEvent, a2aErr)
			return
		}

		for a2aEvent, a2aErr := range sender.SendStreamingMessage(sendCtx, req) {
			if !processEvent(a2aEvent, a2aErr) {
				return
			}
		}
	}
}

// cleanupTimeout bounds the cleanup CancelTask, credential resolution included.
const cleanupTimeout = 5 * time.Second

func cleanupRemoteTask(ctx context.Context, cfg A2AConfig, card *a2a.AgentCard, client A2AClient, lastEvent a2a.Event, cause error) {
	if lastEvent == nil {
		return
	}
	taskID := lastEvent.TaskInfo().TaskID
	if taskID == "" {
		return
	}
	if _, ok := lastEvent.(*a2a.Message); ok {
		return
	}
	var state a2a.TaskState
	if tu, ok := lastEvent.(*a2a.TaskStatusUpdateEvent); ok {
		state = tu.Status.State
	}
	if t, ok := lastEvent.(*a2a.Task); ok {
		state = t.Status.State
	}
	if state.Terminal() {
		return
	}

	// WithoutCancel returns its own type, which is no longer an
	// agent.InvocationContext. With Auth set, re-wrap it for
	// RemoteTaskCleanupCallback, whose doc promises that callback the ADK
	// context and the scope. The CancelTask below needs no such help: the auth
	// transport recovers the invocation from the context's values whatever
	// type the context has. A caller who never opted in keeps the plain
	// context.WithoutCancel, custom ClientProvider included, which is why
	// NewA2A's error tells that provider to capture its scope when it builds
	// the client.
	detached := context.WithoutCancel(ctx)
	if cfg.Auth != nil {
		detached = reattachInvocation(ctx, detached)
	}
	ctx = detached

	if cfg.RemoteTaskCleanupCallback != nil {
		cfg.RemoteTaskCleanupCallback(ctx, card, client, lastEvent.TaskInfo(), cause)
		return
	}

	if state == a2a.TaskStateInputRequired && cause == nil {
		return
	}
	cancelCtx, cancelTimeout := context.WithTimeout(ctx, cleanupTimeout)
	defer cancelTimeout()
	_, err := client.CancelTask(cancelCtx, &a2a.CancelTaskRequest{ID: taskID})
	if err != nil {
		log.Warn(ctx, "failed to cancel task", "task_id", taskID, "error", err)
	}
}

func newMessage(ctx agent.InvocationContext, cfg A2AConfig) (*a2a.Message, error) {
	events := ctx.Session().Events()
	// Resume path: do not rewrite function responses to text. A single user
	// event can mix peer and local tool answers (parallel tool merge); Python's
	// preserve_as_resume forbids flattening any FR when any other stays as data.
	// IsolationScope prevents sibling-scope function calls from leaking TaskID/contextID.
	if userFnCall := getUserFunctionCallAt(events, events.Len()-1, ctx.Agent().Name(), ctx.IsolationScope()); userFnCall != nil {
		event := userFnCall.response
		parts, err := convertParts(ctx, cfg, event, nil)
		if err != nil {
			return nil, fmt.Errorf("event part conversion failed: %w", err)
		}
		msg := a2a.NewMessage(a2a.MessageRoleUser, parts...)
		msg.TaskID = userFnCall.taskID
		msg.ContextID = userFnCall.contextID
		return msg, nil
	}

	parts, contextID := toMissingRemoteSessionParts(ctx, events, cfg)
	// A scoped node dispatch receives its input through UserContent, which is
	// not an event in the shared session. Seed from it when the scope has no
	// history of its own yet.
	if ctx.IsolationScope() != "" && !hasIsolationScopeHistory(events, ctx.IsolationScope()) {
		if uc := ctx.UserContent(); uc != nil && len(uc.Parts) > 0 {
			event := session.NewEvent(ctx, ctx.InvocationID())
			event.Author = "user"
			event.Content = uc
			seeded, err := convertParts(ctx, cfg, event, nil)
			if err != nil {
				return nil, fmt.Errorf("event part conversion failed: %w", err)
			}
			parts = seeded
		}
	}
	msg := a2a.NewMessage(a2a.MessageRoleUser, parts...)
	msg.ContextID = contextID
	return msg, nil
}

func destroy(ctx context.Context, client A2AClient) {
	if err := client.Destroy(); err != nil {
		log.Warn(ctx, "failed to destroy client", "error", err)
	}
}
