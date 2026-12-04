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
	"slices"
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

// ContextBuilder builds the outgoing A2A message parts and optional remote
// context ID when an invocation is not answering a pending FunctionCall of this
// remote agent, replacing default session-history construction.
//
// ctx is non-nil; partConverter is non-nil and safe to call with either a
// stored *session.Event (whose local credential parts are scrubbed before
// conversion) or a nil *session.Event for synthetic parts. It returns the A2A
// parts that replace the part it is given, in order, and never a nil element;
// a nil or empty result means the part is dropped. When
// A2AConfig.GenAIPartConverter returns a nil element, partConverter returns
// the error "part converter returned a nil part at index <j>".
//
// A nil ContextBuilder leaves session-history construction in place. When err
// is nil and len(parts) == 0, Run sends no network request and emits a single
// empty session event. When err is nil and len(parts) > 0, Run sends a user-role
// a2a.Message carrying parts, contextID (falling back to
// SessionContextIDForwarding when contextID is ""), and any resumable task ID
// found in session history for contextID. When err is non-nil, Run yields
// (nil, wrappedErr) without invoking request callbacks or the A2A client.
//
// Implementations must be safe for concurrent use across parallel invocations
// of the same agent.
//
// EXPERIMENTAL: ContextBuilder is experimental; its API and behavior may change or be removed in a later version.
type ContextBuilder func(ctx agent.InvocationContext, agentName string, partConverter adka2a.GenAIPartConverter) (parts []*a2a.Part, contextID string, err error)

// SessionContextIDForwarding controls how a remote agent derives an outgoing
// A2A message's context_id from the local ADK session on the history or
// ContextBuilder path when no prior remote context_id is present.
//
// The zero value is [SessionContextIDOff]. Any value other than
// [SessionContextIDOff], [SessionContextIDRaw], or [SessionContextIDNamespaced]
// is rejected by [NewA2A]. SessionContextIDForwarding values are immutable
// strings and safe for concurrent use. An existing non-empty context_id from
// session history or ContextBuilder always takes precedence.
type SessionContextIDForwarding string

const (
	// SessionContextIDOff (the zero value) derives no fallback context_id from
	// the local session.
	SessionContextIDOff SessionContextIDForwarding = ""

	// SessionContextIDRaw forwards ctx.Session().ID() verbatim as context_id
	// when no remote context_id is known and the session ID is non-empty.
	SessionContextIDRaw SessionContextIDForwarding = "raw"

	// SessionContextIDNamespaced derives context_id as the lowercase hex SHA-256
	// digest of "<runeLen>:<appName>\x1f<runeLen>:<userID>\x1f<runeLen>:<sessionID>"
	// when no remote context_id is known and ctx.Session().ID() is non-empty,
	// isolating remote contexts across distinct local apps and users.
	SessionContextIDNamespaced SessionContextIDForwarding = "namespaced"
)

// A2ATaskConverter converts an incoming *a2a.Task response item from a peer
// that advertises adka2a.ADKExtensionURI into a *session.Event. A nil
// A2ATaskConverter uses adka2a.ToSessionEventWithParts. ctx, task, and
// partConverter (defaulting to adka2a.ToGenAIPart when
// A2AConfig.A2APartConverter is nil) are non-nil, and task is the incoming
// *a2a.Task payload rather than a merged cross-item artifact aggregate.
// Returning (nil, nil) drops the response without emitting an event; a non-nil
// event receives a2a:task_id and a2a:context_id metadata before AfterRequest
// interceptors run. Returning a non-nil error fails conversion. Implementations
// must be safe for concurrent use.
type A2ATaskConverter func(ctx agent.InvocationContext, task *a2a.Task, partConverter adka2a.A2APartConverter) (*session.Event, error)

// A2AStatusUpdateConverter converts a streamed *a2a.TaskStatusUpdateEvent from
// a peer that advertises adka2a.ADKExtensionURI into a *session.Event. A nil
// A2AStatusUpdateConverter uses adka2a.ToSessionEventWithParts. ctx, update,
// and partConverter are non-nil. Returning (nil, nil) drops the status update;
// a non-nil event receives a2a:task_id and a2a:context_id metadata before
// AfterRequest interceptors run. Returning a non-nil error fails conversion.
// Implementations must be safe for concurrent use.
type A2AStatusUpdateConverter func(ctx agent.InvocationContext, update *a2a.TaskStatusUpdateEvent, partConverter adka2a.A2APartConverter) (*session.Event, error)

// A2AArtifactUpdateConverter converts a streamed *a2a.TaskArtifactUpdateEvent
// from a peer that advertises adka2a.ADKExtensionURI into a *session.Event. A
// nil A2AArtifactUpdateConverter uses adka2a.ToSessionEventWithParts. ctx,
// update, and partConverter are non-nil. Returning (nil, nil) drops the
// artifact update; a non-nil event receives a2a:task_id and a2a:context_id
// metadata before AfterRequest interceptors run. Returning a non-nil error
// fails conversion. Implementations must be safe for concurrent use.
type A2AArtifactUpdateConverter func(ctx agent.InvocationContext, update *a2a.TaskArtifactUpdateEvent, partConverter adka2a.A2APartConverter) (*session.Event, error)

// A2AMessageConverter converts a standalone *a2a.Message response from a peer
// that advertises adka2a.ADKExtensionURI into a *session.Event. A nil
// A2AMessageConverter uses adka2a.ToSessionEventWithParts. ctx, msg, and
// partConverter are non-nil. Returning (nil, nil) drops the message; a non-nil
// event receives a2a:context_id metadata (when msg.ContextID is non-empty)
// before AfterRequest interceptors run. Returning a non-nil error fails
// conversion. Implementations must be safe for concurrent use.
type A2AMessageConverter func(ctx agent.InvocationContext, msg *a2a.Message, partConverter adka2a.A2APartConverter) (*session.Event, error)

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

// AfterA2ARequestInterceptor is called after an A2A response event is
// converted into a session event and partial artifact chunks are aggregated.
//
// Returning (nil, nil) drops the emitted event so it is neither yielded nor
// persisted and stops calling earlier interceptors for that event. Returning a
// non-nil event replaces the event passed to earlier interceptors and callers;
// a2a:response is populated or re-populated on the returned event when
// a2aResp != nil, and a2a:request is populated or re-populated when the
// returned event has TurnComplete set, without overwriting caller-set keys
// such as a2a:task_id or a2a:context_id. Returning a non-nil error aborts the
// run.
//
// a2aResp is the source A2A event when converting a single streamed or unary
// response, and nil for a synthesized reassembled artifact event.
type AfterA2ARequestInterceptor func(ctx agent.Context, req *a2a.SendMessageRequest, a2aResp a2a.Event, resp *session.Event) (*session.Event, error)

// RequestInterceptor intercepts outgoing A2A requests and incoming converted
// session events.
//
// BeforeRequest hooks run in slice order; the first non-nil event or error
// skips the remote call. A non-nil error yields (nil, err) and aborts the run.
// A short-circuit event returned by BeforeRequest with Author equal to the
// remote agent's name (and without BeforeRunReplyKey) acts as a local history
// boundary on subsequent turns, clearing the prior context_id and paused
// task_id unless the event carries a2a:context_id (unlike a BeforeRun plugin
// reply).
//
// AfterRequest hooks run in reverse slice order on each emitted session event
// (after partial artifact aggregation), chaining non-nil events and dropping
// the event when any hook returns (nil, nil).
type RequestInterceptor struct {
	BeforeRequest BeforeA2ARequestCallback
	AfterRequest  AfterA2ARequestInterceptor
}

// A2ARemoteTaskCleanupCallback is called if Run exited before a terminal event was received from the remote A2A server.
type A2ARemoteTaskCleanupCallback func(ctx context.Context, card *a2a.AgentCard, client A2AClient, taskInfo a2a.TaskInfo, cause error)

// AgentCardProvider resolves an agent card on each agent invocation.
// Use [NewAgentCardProvider] to create a provider from a URL or file path.
//
// The built-in providers, from [NewAgentCardProvider] and
// [NewAgentCardProviderWithFetcher], keep the first card that passed their
// checks and names a usable RPC URL, and return an independent copy of it to
// later calls. They may return a card without a usable RPC URL, which they do
// not keep; the agent built by [NewA2A] refuses such a card before it sends
// anything. A provider of your own does its own caching, and its card is used
// as given unless it returns a card a built-in provider resolved with the
// context it received.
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
// is not https or loopback http, does not parse, or does not share the target
// origin of the source URL it was fetched from (treating a *.googleapis.com
// host and its matching *.mtls.googleapis.com host as the same target origin).
// A card that is refused for that and also names no usable RPC URL wraps both
// ErrUntrustedCardInterface and [ErrInvalidAgentCard].
var ErrUntrustedCardInterface = errors.New("untrusted agent card interface")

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
// A URL source is fetched with [DefaultAgentCardFetcher] and opts. A URL with
// no path or the root path is fetched at /.well-known/agent-card.json; any
// other path is fetched as given. The fetch carries the headers of the calling
// agent's [A2AConfig.CardRequestInterceptors] and is bounded by its
// [A2AConfig.CardFetchTimeout]. When the agent has [A2AConfig.Auth] set, the
// fetch carries its credential.
//
// The provider behaves as [NewAgentCardProviderWithFetcher] describes, in this
// order: a URL source that is neither https nor http on a loopback host is
// refused before any request, with or without Auth; then the card is fetched
// or read; then a fetched card whose interface URLs are not https or loopback
// http, or not on the source's target origin (treating a *.googleapis.com host
// and its matching *.mtls.googleapis.com host as the same target origin), is
// refused, with the RPC URL check's verdict first when the card fails both. A
// file card is not checked for where it points.
//
// The provider keeps the first card that passed those checks and names a
// usable RPC URL, so a public card is fetched once, and returns it to every
// later call. A call from an agent with Auth or card request interceptors set
// is per invocation for a URL source: it fetches with what the invocation
// supplied, neither reads nor fills the kept card, and keeps the card for the
// rest of the invocation, for that agent only. The provider does not refuse a card for lacking a usable RPC URL when
// nothing else is wrong with it: it returns that card without keeping it, and
// the agent built by [NewA2A] fails its run with [ErrInvalidAgentCard] before
// any request.
//
// A blank source, a URL without a host and a card file that is not valid JSON
// return errors wrapping [ErrInvalidAgentCard]. The error texts are those
// [NewAgentCardProviderWithFetcher] describes, and no error shows the
// userinfo, query or fragment of a URL.
func NewAgentCardProvider(source string, opts ...agentcard.ResolveOption) AgentCardProvider {
	return NewAgentCardProviderWithFetcher(source, DefaultAgentCardFetcher(opts...))
}

// requireSecureCardSource refuses a card source URL that is neither https nor
// http on a loopback host, before any request goes out, the same rule
// validateCardInterfaceOrigins applies to the interfaces the card names. It
// applies to every URL source, because the fetch may carry the invocation's
// credential.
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
	// the first card a built-in provider resolves to and keeps (from the
	// agent's first run that resolves it). A file card's description is used
	// as it is. A URL card's description is text the network peer controls,
	// so it is cut to its first 1024 code points, with "... [truncated]"
	// appended when it was longer, and wrapped in the markers of a quoted
	// block. A per-invocation card (see CardRequestInterceptors and Auth)
	// lends no description. A configured description always wins.
	//
	// When a parent agent lists this agent in its transfer instruction and the
	// agent has no description yet, the parent resolves the card with its own
	// invocation and lists the card's description, capped and fenced for a
	// URL card, without making it the agent's description. A resolution that
	// succeeds is kept for the rest of the parent's invocation, so its later
	// model calls list the same description without resolving the card again.
	// A resolution that fails or takes more than 5 seconds lists the empty
	// description, and the next model call of the parent tries again.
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
	//
	// A built-in provider fetches a URL card with this agent's
	// CardRequestInterceptors and CardFetchTimeout and, with Auth set, its
	// credential. A provider of your own receives a context that carries all
	// three, and they apply when it calls a built-in provider with that
	// context.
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
	// Converter is used to convert a2a.Event to session.Event. If not provided, a response
	// carrying adka2a.ADKExtensionURI is converted with adka2a.ToSessionEventWithParts (or the
	// per-type converter fields below), any other response with adka2a.LegacyResponseToSessionEvent,
	// and transport and conversion errors are returned from Run.
	Converter A2AEventConverter
	// AfterRequestCallbacks will be called in the order they are provided until
	// there's a callback that returns a non-nil result or error. Then
	// the actual remote agent event is replaced with the returned result/error.
	//
	// This is the ideal place to log agent responses, collect metrics on token or perform
	// pre-processing of events before a mapper is invoked.
	AfterRequestCallbacks []AfterA2ARequestCallback
	// RequestInterceptors intercept outgoing A2A requests and incoming converted
	// events.
	//
	// BeforeRequest hooks run in slice order after BeforeRequestCallbacks; the
	// first non-nil event or error skips the remote call (a non-nil error yields
	// (nil, err)). A short-circuit event authored by the remote agent acts as a
	// local history boundary unless it carries a2a:context_id. AfterRequest hooks
	// run in reverse slice order on each emitted session event (after partial
	// artifact aggregation) before AfterRequestCallbacks, chaining non-nil events
	// and dropping the event when any hook returns (nil, nil).
	//
	// Configuring any RequestInterceptor with a non-nil AfterRequest hook
	// disables automatic history-path task continuation.
	RequestInterceptors []RequestInterceptor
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
	// It returns the GenAI parts that replace the A2A part it is given, in
	// order: a nil or empty result drops the part, a nil element or an error
	// fails the conversion. To keep the default conversion for a part, return
	// adka2a.ToGenAIParts of a slice holding it, which drops a part that
	// carries nothing.
	A2APartConverter adka2a.A2APartConverter

	// GenAIPartConverter is a custom converter for converting GenAI parts to A2A parts.
	// It returns the A2A parts that replace the GenAI part it is given, in
	// order: a nil or empty result drops the part, a nil element or an error
	// fails the conversion. To keep the default conversion for a part, return
	// adka2a.ToA2AParts of a slice holding it, which drops a part that carries
	// nothing.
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
	// when the card comes from NewAgentCardProvider with a URL.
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

	// CardRequestInterceptors add headers to the card GET, in order; a later one
	// replaces every value of a header name an earlier one set.
	//
	// They apply to a URL source of a built-in provider ([NewAgentCardProvider],
	// [NewAgentCardProviderWithFetcher]); a static card, a file source and a
	// provider of your own that calls no built-in provider never call them.
	// Header names compare in canonical form (http.CanonicalHeaderKey), so
	// "x-api-key" and "X-Api-Key" are one name, and a name carries exactly the
	// values of the last interceptor that returned it. One interceptor that
	// returns a name in two spellings gives it the values of the spelling that
	// sorts last. When no interceptor returns a header, the fetch gets none.
	//
	// On the wire, a name carries one set of values: the credential of Auth
	// when it sets the name, else the interceptors' value, else the value of a
	// static agentcard.WithRequestHeader option. The interceptors' headers go
	// on the first request of the card GET, and on a redirected request only
	// when the redirect stays on the card URL's host and port and keeps its
	// scheme, where the credential of Auth may go too.
	//
	// With at least one entry, a nil one included, a URL card is per
	// invocation: fetched once in each invocation, kept for that invocation
	// and for this agent and provider only, and never adopted as the agent's
	// description, because it was fetched with what the invocation supplied.
	// NewA2A copies the slice.
	//
	// An adka2a executor that cancels this agent's child task, left waiting
	// for input or a credential when the executor's own task was canceled,
	// fetches the card outside any invocation and without these interceptors,
	// because each takes an invocation's context. Two things do reach that
	// fetch: the credential of Auth, and a static header on the card source,
	// such as an agentcard.WithRequestHeader option of NewAgentCardProvider.
	// A card endpoint that requires a header only an interceptor adds refuses
	// that fetch, and the child task is not canceled.
	CardRequestInterceptors []CardRequestInterceptor

	// CardFetchTimeout bounds one agent card GET made on behalf of this agent.
	//
	// Zero means [DefaultCardFetchTimeout]. A negative
	// value adds no bound, which leaves the caller's context in charge. The
	// bound is a deadline on the context the fetcher receives, so it covers a
	// fetcher of your own as well as the built-in one; it starts after the
	// card request interceptors ran. When a parent fetches the card for its
	// transfer instruction, the fetch ends at the earlier of this bound and 5
	// seconds.
	//
	// It bounds card fetches only, not message sends, which the A2A client
	// bounds. With Auth set, the card HTTP client also keeps a 30 second
	// timeout of its own, so a value above 30 seconds has no effect there.
	//
	// EXPERIMENTAL: CardFetchTimeout is experimental; its API and behavior may change or be removed in a later version.
	CardFetchTimeout time.Duration

	// FullHistoryWhenStateless controls whether session history replay continues
	// past prior stateless responses from this agent (responses without
	// a2a:context_id). False (the zero value) stops at the latest response.
	//
	// EXPERIMENTAL: FullHistoryWhenStateless is experimental; its API and behavior may change or be removed in a later version.
	FullHistoryWhenStateless bool

	// ContextBuilder, when non-nil, replaces default session-history part
	// construction on turns that do not answer a pending FunctionCall of this
	// agent. Nil uses session-history construction.
	//
	// EXPERIMENTAL: ContextBuilder is experimental; its API and behavior may change or be removed in a later version.
	ContextBuilder ContextBuilder

	// SessionContextIDForwarding controls whether and how the local session ID
	// is used as a fallback outgoing context_id when history or ContextBuilder
	// yields an empty context_id. Zero ([SessionContextIDOff]) sends none.
	SessionContextIDForwarding SessionContextIDForwarding

	// TaskConverter, StatusUpdateConverter, ArtifactUpdateConverter, and
	// MessageConverter override inbound conversion for their respective A2A
	// response types when the peer response carries adka2a.ADKExtensionURI
	// (one converter per response type). Nil slots use
	// adka2a.ToSessionEventWithParts. A response without
	// adka2a.ADKExtensionURI bypasses the slots and is converted with
	// adka2a.LegacyResponseToSessionEvent. A task, status update or artifact
	// update carries the key when the task aggregated from the stream so far
	// does (a status update's metadata is merged into it, an artifact update's
	// is not); a message carries it when its own metadata does. An adk-go
	// server writes the key only on its new stream, which it runs when the
	// request lists adka2a.ADKExtensionURI among its requested extensions or
	// when it sets adka2a.ExecutorConfig.Stream to adka2a.StreamNew; the agent
	// does not request the extension itself. Setting
	// Converter alongside any of these four fields makes [NewA2A] return an
	// error. Configuring any non-nil slot
	// converter disables automatic history-path task continuation while
	// preserving explicit FunctionResponse task routing.
	TaskConverter           A2ATaskConverter
	StatusUpdateConverter   A2AStatusUpdateConverter
	ArtifactUpdateConverter A2AArtifactUpdateConverter
	MessageConverter        A2AMessageConverter
}

// NewA2A creates a remote A2A agent. A2A (Agent-To-Agent) protocol is used for communication with an
// agent which can run in a different process or on a different host.
func NewA2A(cfg A2AConfig) (agent.Agent, error) {
	if cfg.AgentCard == nil && cfg.AgentCardProvider == nil {
		return nil, fmt.Errorf("either AgentCard or AgentCardProvider must be provided")
	}
	switch cfg.SessionContextIDForwarding {
	case SessionContextIDOff, SessionContextIDRaw, SessionContextIDNamespaced:
	default:
		return nil, fmt.Errorf("A2AConfig.SessionContextIDForwarding %q is unsupported; must be SessionContextIDOff, SessionContextIDRaw, or SessionContextIDNamespaced", cfg.SessionContextIDForwarding)
	}
	if cfg.Converter != nil && (cfg.TaskConverter != nil || cfg.StatusUpdateConverter != nil || cfg.ArtifactUpdateConverter != nil || cfg.MessageConverter != nil) {
		return nil, fmt.Errorf("A2AConfig.Converter cannot be combined with TaskConverter, StatusUpdateConverter, ArtifactUpdateConverter, or MessageConverter")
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

	cfg.CardRequestInterceptors = slices.Clone(cfg.CardRequestInterceptors)
	cfg.RequestInterceptors = slices.Clone(cfg.RequestInterceptors)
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
	state.Config = iremoteagent.RemoteAgentState{
		A2A: remoteAgent.serverConfig,
	}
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
// r, unless one is stored already. The first adoption wins.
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

// adoptable returns the description card lends the agent when a built-in
// provider keeps a local file card. Network card descriptions are not adopted.
func adoptable(card *a2a.AgentCard, r iremoteagent.CardResolution) (string, bool) {
	if !r.FromSource || !r.Shared || r.FromNetwork {
		return "", false
	}
	text := cardDescription(card)
	return text, text != ""
}

// resolveCard resolves the card for one call the agent makes with ctx.
// It returns the card, how a built-in provider obtained it, and the context
// for every outgoing call of that run, which carries the credential scope
// when Auth is set. A card a source supplied is checked for a usable RPC URL.
func (a *a2aAgent) resolveCard(ctx agent.InvocationContext, cfg A2AConfig) (*a2a.AgentCard, iremoteagent.CardResolution, context.Context, error) {
	// The send context is built before the card is resolved because the card
	// fetch is authenticated too.
	sendCtx := a.sendContext(ctx, cfg)
	req := &iremoteagent.CardRequest{AgentName: cfg.Name, Timeout: cfg.CardFetchTimeout}
	if len(cfg.CardRequestInterceptors) > 0 {
		hookCtx := a.hookContext(ctx, ctx.Agent())
		req.Headers = func() (http.Header, error) { return mergeCardHeaders(hookCtx, cfg.CardRequestInterceptors) }
	}
	// The provider reports through the collector whether a source supplied the
	// card. Its context stays an agent.InvocationContext, which the Auth doc
	// lets a custom provider type-assert.
	resolveCtx, takeResolution := iremoteagent.WithCardResolution(sendCtx)
	resolveCtx = reattachInvocation(sendCtx, iremoteagent.WithCardRequest(resolveCtx, req))
	card, err := iremoteagent.ResolveAgentCard(resolveCtx, a.serverConfig)
	res := takeResolution()
	if err != nil {
		return nil, res, sendCtx, fmt.Errorf("agent card resolution failed: %w", err)
	}
	// A static card, or one from a custom provider that delegated to no
	// built-in provider, is used as given, without the RPC URL check.
	if res.FromSource {
		if err := validateCardRPCURL(card); err != nil {
			return nil, res, sendCtx, fmt.Errorf("agent card resolution failed: %w", err)
		}
	}
	return card, res, sendCtx, nil
}

// hookContext returns the context a card request interceptor receives: the
// agent context of ctx's invocation with self as its agent.
func (a *a2aAgent) hookContext(ctx agent.InvocationContext, self agent.Agent) agent.Context {
	return agent.NewContext(ctx.WithICDelta(&agent.InvocationContextDelta{Agent: &self}))
}

func (a *a2aAgent) run(ctx agent.InvocationContext, cfg A2AConfig) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		card, res, sendCtx, err := a.resolveCard(ctx, cfg)
		if err != nil {
			yield(nil, err)
			return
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
		processor := newRunProcessor(cfg, req, a.serverConfig)

		// Nothing to send: the before-request callbacks do not see the request.
		if len(msg.Parts) == 0 {
			resp := adka2a.NewRemoteAgentEvent(ctx)
			if cbResp, cbErr := processor.runAfterA2ARequestCallbacks(ctx, resp, err); cbResp != nil || cbErr != nil {
				yield(cbResp, cbErr)
				return
			}
			yield(resp, nil)
			return
		}

		// The call context goes to the before-request callbacks and the send
		// only, never to sendCtx, which the cleanup CancelTask reuses.
		var callCtx *ClientCallContext
		if ctx.Session() != nil && ctx.Session().State() != nil {
			callCtx = newClientCallContext(ctx)
		} else {
			callCtx = &ClientCallContext{State: map[string]any{}}
		}
		beforeCtx := ctx.WithContext(withClientCallContext(ctx, callCtx))
		if bcbResp, bcbErr := processor.runBeforeA2ARequestCallbacks(beforeCtx); bcbResp != nil || bcbErr != nil {
			outResp, outErr := bcbResp, bcbErr
			if acbResp, acbErr := processor.runAfterA2ARequestCallbacks(ctx, bcbResp, bcbErr); acbResp != nil || acbErr != nil {
				outResp, outErr = acbResp, acbErr
			}
			yield(outResp, outErr)
			return
		}
		if riResp, riErr := processor.runBeforeRequestInterceptors(beforeCtx); riResp != nil || riErr != nil {
			if riErr != nil {
				yield(nil, riErr)
				return
			}
			yield(riResp, nil)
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
			cleanupEvent := lastEvent
			if lastTask := processor.lastTask(); lastTask != nil {
				cleanupEvent = lastTask
			}
			cleanupRemoteTask(sendCtx, cfg, card, sender, cleanupEvent, err)
		}()

		processEvent := func(a2aEvent a2a.Event, a2aErr error) bool {
			if a2aEvent != nil && !isTypedNil(a2aEvent) {
				lastEvent = a2aEvent
			}
			var responseTask *a2a.Task
			if a2aErr == nil && a2aEvent != nil && !isTypedNil(a2aEvent) {
				responseTask = processor.observeEvent(a2aEvent)
			}

			var err error
			var event *session.Event
			if cfg.Converter != nil {
				event, err = cfg.Converter(ctx, req, a2aEvent, a2aErr)
			} else {
				event, err = processor.convertToSessionEvent(ctx, a2aEvent, responseTask, a2aErr)
			}

			// See toEventActions: TransferToAgent is restored here, after
			// conversion, only when the caller has opted in via
			// AllowTransferToAgent.
			if err == nil && event != nil && a2aEvent != nil && cfg.AllowTransferToAgent {
				if transferToAgent, ok := adka2a.TransferToAgentFromMeta(a2aEvent.Meta()); ok {
					event.Actions.TransferToAgent = transferToAgent
				}
			}

			if event == nil && err == nil {
				if _, ok := a2aEvent.(*a2a.Task); ok {
					processor.resetAggregations()
				}
				return true
			}
			if err == nil && event != nil {
				// Aggregate partial chunks before RequestInterceptors.AfterRequest so
				// each emitted event runs AfterRequest once and dropped chunks do not
				// break reassembly or leak stale buffers.
				for _, toEmit := range processor.aggregatePartial(ctx, a2aEvent, event) {
					var itemA2AEvent a2a.Event
					var itemResponseTask *a2a.Task
					if toEmit == event {
						itemA2AEvent = a2aEvent
						itemResponseTask = responseTask
					}
					var ranAfter, keep bool
					var riErr error
					toEmit, ranAfter, keep, riErr = processor.runAfterRequestInterceptors(ctx, itemA2AEvent, toEmit)
					if riErr != nil {
						return yieldErr(riErr)
					}
					if !keep {
						continue
					}
					if ranAfter {
						processor.updateCustomMetadata(toEmit, itemA2AEvent, itemResponseTask)
					}
					if cbResp, cbErr := processor.runAfterA2ARequestCallbacks(ctx, toEmit, nil); cbResp != nil || cbErr != nil {
						if cbErr != nil {
							return yieldErr(cbErr)
						}
						toEmit = cbResp
					}
					if !yield(toEmit, nil) {
						return false
					}
				}
				return true
			}

			// Error path (or custom Converter nil-event path): preserve existing
			// AfterRequestCallbacks behavior (no RequestInterceptors.AfterRequest
			// runs when err != nil or event == nil).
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
			if event == nil {
				return true
			}
			for _, toEmit := range processor.aggregatePartial(ctx, a2aEvent, event) {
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
			return true
		}

		messageCtx := reattachInvocation(sendCtx, withClientCallContext(sendCtx, callCtx))
		if ctx.RunConfig().StreamingMode == agent.StreamingModeNone {
			a2aEvent, a2aErr := sender.SendMessage(messageCtx, req)
			processEvent(a2aEvent, a2aErr)
		} else {
			for a2aEvent, a2aErr := range sender.SendStreamingMessage(messageCtx, req) {
				if !processEvent(a2aEvent, a2aErr) {
					break
				}
			}
		}
	}
}

// cleanupTimeout bounds the cleanup CancelTask, credential resolution included.
const cleanupTimeout = 5 * time.Second

func cleanupRemoteTask(ctx context.Context, cfg A2AConfig, card *a2a.AgentCard, client A2AClient, lastEvent a2a.Event, cause error) {
	if lastEvent == nil || isTypedNil(lastEvent) {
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

	// A task waiting for input or for credentials is paused, not abandoned, so
	// it is not canceled.
	if (state == a2a.TaskStateInputRequired || state == a2a.TaskStateAuthRequired) && cause == nil {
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
	sess := ctx.Session()
	var events session.Events
	if sess != nil {
		events = sess.Events()
	}
	// Resume path: the user's answer to a pause resumes the paused task. The
	// answer is sent without its credential parts, with each human-input
	// answer flattened to text unless another answer must stay data, and
	// without the text beside such data when the pause was relayed from the
	// peer. IsolationScope keeps a sibling scope's call from lending its task
	// and context IDs.
	if events != nil {
		if userFnCall := getUserFunctionCallAt(events, events.Len()-1, ctx.Agent().Name(), ctx.IsolationScope()); userFnCall != nil {
			event := sanitizeResumeAnswer(userFnCall.response, userFnCall.call, ctx.Agent().Name())
			parts, err := convertParts(ctx, cfg, event, nil)
			if err != nil {
				return nil, fmt.Errorf("event part conversion failed: %w", err)
			}
			// With nothing left to send, such as when a custom converter drops
			// every part, the message is built from history instead and resumes no task.
			if len(parts) > 0 {
				msg := a2a.NewMessage(a2a.MessageRoleUser, parts...)
				msg.TaskID = userFnCall.taskID
				msg.ContextID = userFnCall.contextID
				return msg, nil
			}
		}
	}

	var (
		parts     []*a2a.Part
		contextID string
		err       error
	)
	if cfg.ContextBuilder != nil {
		eventsLen := 0
		if events != nil {
			eventsLen = events.Len()
		}
		callNames := agentFunctionCallNamesByID(events, eventsLen, ctx.Agent().Name(), ctx.IsolationScope())
		parts, contextID, err = cfg.ContextBuilder(ctx, cmp.Or(cfg.Name, ctx.Agent().Name()), contextBuilderPartConverter(cfg, callNames))
		if err != nil {
			return nil, err
		}
	} else {
		parts, contextID, err = toMissingRemoteSessionPartsChecked(ctx, events, cfg)
		if err != nil {
			return nil, err
		}
	}
	// A scoped node dispatch receives its input through UserContent,
	// which is not an event in the shared session. Seed from it when
	// ContextBuilder is nil and the scope has no history yet.
	if cfg.ContextBuilder == nil && ctx.IsolationScope() != "" && !hasIsolationScopeHistory(events, ctx.IsolationScope()) {
		if uc := ctx.UserContent(); uc != nil && len(uc.Parts) > 0 {
			event := session.NewEvent(ctx, ctx.InvocationID())
			event.Author = "user"
			event.Content = uc
			seeded, err := convertParts(ctx, cfg, withoutCredentialParts(event, nil), nil)
			if err != nil {
				return nil, fmt.Errorf("event part conversion failed: %w", err)
			}
			markUserInput(seeded)
			parts = seeded
		}
	}
	msg := a2a.NewMessage(a2a.MessageRoleUser, parts...)
	msg.TaskID = resumableTaskID(ctx, cfg, contextID)
	msg.ContextID = cmp.Or(contextID, derivedSessionContextID(sess, cfg.SessionContextIDForwarding))
	return msg, nil
}

func destroy(ctx context.Context, client A2AClient) {
	if err := client.Destroy(); err != nil {
		log.Warn(ctx, "failed to destroy client", "error", err)
	}
}
