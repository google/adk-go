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

// Package remoteagent allows using a remote ADK agents.
//
// Deprecated: Use google.golang.org/adk/v2/agent/remoteagent/v2 instead.
package remoteagent

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"net/http"

	"github.com/a2aproject/a2a-go/a2a"
	"github.com/a2aproject/a2a-go/a2aclient"
	"github.com/a2aproject/a2a-go/a2aclient/agentcard"
	"github.com/a2aproject/a2a-go/log"
	a2av2 "github.com/a2aproject/a2a-go/v2/a2a"
	a2aclientv2 "github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	v2 "google.golang.org/adk/v2/agent/remoteagent/v2"
	agentinternal "google.golang.org/adk/v2/internal/agent"
	iremoteagent "google.golang.org/adk/v2/internal/agent/remoteagent"
	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/server/adka2a"
	adka2av2 "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// BeforeA2ARequestCallback is called before sending a request to the remote agent.
//
// If it returns non-nil result or error, the actual call is skipped and the returned value is used
// as the agent invocation result.
type BeforeA2ARequestCallback func(ctx agent.Context, req *a2a.MessageSendParams) (*session.Event, error)

// A2AEventConverter can be used to provide a custom implementation of A2A event transformation logic.
type A2AEventConverter func(ctx agent.InvocationContext, req *a2a.MessageSendParams, event a2a.Event, err error) (*session.Event, error)

// AfterA2ARequestCallback is called after receiving a response from the remote agent and converting it to a session.Event.
// In streaming responses the callback is invoked for every request. The default converter passes a nil session event
// with err on a transport or conversion failure, so a callback must check the event before use. An event returned
// together with an error by a BeforeRequestCallbacks entry or a custom Converter is passed on as is.
//
// If it returns non-nil result or error, it gets emitted instead of the original result.
type AfterA2ARequestCallback func(ctx agent.Context, req *a2a.MessageSendParams, resp *session.Event, err error) (*session.Event, error)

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
type AfterA2ARequestInterceptor func(ctx agent.Context, req *a2a.MessageSendParams, a2aResp a2a.Event, resp *session.Event) (*session.Event, error)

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
type A2ARemoteTaskCleanupCallback func(ctx context.Context, card *a2a.AgentCard, client *a2aclient.Client, taskInfo a2a.TaskInfo, cause error)

// ContextBuilder builds the outgoing A2A 0.3 message parts and optional remote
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
type ContextBuilder func(ctx agent.InvocationContext, agentName string, partConverter adka2a.GenAIPartConverter) (parts a2a.ContentParts, contextID string, err error)

// SessionContextIDForwarding controls how a remote agent derives an outgoing
// A2A message's context_id from the local ADK session on the history or
// ContextBuilder path when no prior remote context_id is present.
//
// The zero value is [SessionContextIDOff]. Any value other than
// [SessionContextIDOff], [SessionContextIDRaw], or [SessionContextIDNamespaced]
// is rejected by [NewA2A]. An existing non-empty context_id from session
// history or ContextBuilder always takes precedence.
type SessionContextIDForwarding = v2.SessionContextIDForwarding

const (
	// SessionContextIDOff (the zero value) derives no fallback context_id from
	// the local session.
	SessionContextIDOff SessionContextIDForwarding = v2.SessionContextIDOff

	// SessionContextIDRaw forwards ctx.Session().ID() verbatim as context_id
	// when no remote context_id is known and the session ID is non-empty.
	SessionContextIDRaw SessionContextIDForwarding = v2.SessionContextIDRaw

	// SessionContextIDNamespaced derives context_id as the lowercase hex SHA-256
	// digest of "<runeLen>:<appName>\x1f<runeLen>:<userID>\x1f<runeLen>:<sessionID>"
	// when no remote context_id is known and ctx.Session().ID() is non-empty,
	// isolating remote contexts across distinct local apps and users.
	SessionContextIDNamespaced SessionContextIDForwarding = v2.SessionContextIDNamespaced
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

// A2AConfig is used to describe and configure a remote agent.
type A2AConfig struct {
	Name string
	// Description of the agent's capability. When empty, the agent's
	// description is the description of AgentCard (from construction) or of
	// a local file card AgentCardSource resolves to (from the agent's first run
	// that resolves it). A configured description always wins.
	Description string

	// AgentCard is a static agent card. Either AgentCard or AgentCardSource
	// must be set; when both are, AgentCard is used. It is used as given:
	// nothing is fetched and the card is not checked. Its description becomes
	// the agent's when Description is empty.
	AgentCard *a2a.AgentCard
	// AgentCardSource is an http(s) URL or a local file path. When AgentCard
	// is nil, the card is resolved from it at the first agent invocation,
	// with the checks of [v2.NewAgentCardProviderWithFetcher]:
	//
	//   - A URL source that is neither https nor http on a loopback host is
	//     refused before any request, with an error wrapping
	//     [v2.ErrUntrustedCardInterface].
	//   - A URL source is fetched with the a2a-go v0.3 resolver and
	//     CardResolveOptions, under that resolver's own 30 second bound (the
	//     v2 agent's CardFetchTimeout does not apply), and the card is read
	//     in the A2A 0.3 format. A fetched card is refused, with
	//     [v2.ErrUntrustedCardInterface], when any of its interface URLs is
	//     not https or loopback http, or not on the source's target origin
	//     (treating a *.googleapis.com host and its matching
	//     *.mtls.googleapis.com host as the same target origin).
	//   - A file source is read as an A2A 1.0 agent card, whose addresses are
	//     in supportedInterfaces; a file in the A2A 0.3 format whose only
	//     address is the top-level url names no interface and is refused as
	//     the next item says. A file card is not checked for where it points.
	//   - A run fails before any request, with an error wrapping
	//     [v2.ErrInvalidAgentCard], when the card names no usable RPC URL:
	//     the first JSONRPC interface, else the first interface, whose URL
	//     has a scheme and a host.
	//
	// The agent keeps the first card that passed those checks and uses it for
	// every later run, so a card is fetched or read once; a failed resolution
	// keeps nothing and the next run resolves again. The texts of resolution
	// errors are those of [v2.NewAgentCardProviderWithFetcher], and they show
	// URLs without userinfo, query and fragment. A run returns a resolution
	// failure as an error that starts with "agent card resolution failed: ".
	//
	// This package has no field for a card provider of your own. To talk to a
	// peer that publishes its card over plain http on a host that is not
	// loopback, resolve the card yourself and pass it as AgentCard, or move to
	// google.golang.org/adk/v2/agent/remoteagent/v2 and set an
	// AgentCardProvider of your own.
	AgentCardSource string
	// CardResolveOptions configure the a2a-go v0.3 resolver that fetches a URL
	// AgentCardSource, such as its path and request headers.
	CardResolveOptions []agentcard.ResolveOption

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
	// per-type converter fields below), any other response with LegacyResponseToSessionEvent of
	// package google.golang.org/adk/v2/server/adka2a/v2, and transport and conversion errors are
	// returned from Run.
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

	// ClientFactory can be used to provide a set of a2aclient.Client configurations.
	ClientFactory *a2aclient.Factory
	// MessageSendConfig is attached to a2a.MessageSendParams sent on every agent invocation.
	MessageSendConfig *a2a.MessageSendConfig

	// RemoteTaskCleanupCallback is called if Run exited before a terminal event was received from the remote A2A server.
	// If Run exited due to an error including context cancellation it will be passed as cause.
	// The context passed to this callback is the original context, but with Err() removed by context.WithoutCancel.
	// If no callback is provided the default behavior is to make a cancel RPC request with 5 second timeout.
	RemoteTaskCleanupCallback A2ARemoteTaskCleanupCallback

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
	// LegacyResponseToSessionEvent of package
	// google.golang.org/adk/v2/server/adka2a/v2. A task, status update or
	// artifact update carries the key when the task aggregated from the stream
	// so far does (a status update's metadata is merged into it, an artifact
	// update's is not); a message carries it when its own metadata does.
	// Setting Converter alongside any of these four fields makes [NewA2A]
	// return an error. Configuring any non-nil slot
	// converter disables automatic history-path task continuation while
	// preserving explicit FunctionResponse task routing.
	TaskConverter           A2ATaskConverter
	StatusUpdateConverter   A2AStatusUpdateConverter
	ArtifactUpdateConverter A2AArtifactUpdateConverter
	MessageConverter        A2AMessageConverter
}

// NewA2A creates a remote A2A agent. A2A (Agent-To-Agent) protocol is used for communication with an
// agent which can run in a different process or on a different host.
//
// The agent is built by the remoteagent/v2 package's NewA2A. When
// cfg.Description is empty, the agent's description is the description of
// cfg.AgentCard, and otherwise the description of the first local file card
// cfg.AgentCardSource resolves to, from that run on. A card source is resolved
// and checked as [A2AConfig.AgentCardSource] describes.
func NewA2A(cfg A2AConfig) (agent.Agent, error) {
	if cfg.AgentCard == nil && cfg.AgentCardSource == "" {
		return nil, fmt.Errorf("either AgentCard or AgentCardSource must be provided")
	}

	v1Cfg := v2.A2AConfig{
		Name:                       cfg.Name,
		Description:                cfg.Description,
		BeforeAgentCallbacks:       cfg.BeforeAgentCallbacks,
		AfterAgentCallbacks:        cfg.AfterAgentCallbacks,
		FullHistoryWhenStateless:   cfg.FullHistoryWhenStateless,
		SessionContextIDForwarding: cfg.SessionContextIDForwarding,
		// The deprecated package predates AllowTransferToAgent's introduction
		// (v2 defaults it to false, secure by default, for new callers). This
		// wrapper sets it to true to preserve this package's pre-existing
		// behavior for callers who have not migrated to v2 -- changing it out
		// from under them here would be a silent, breaking behavior change,
		// not a new default for new code.
		AllowTransferToAgent: true,
		ClientProvider: func(ctx context.Context, card *a2av2.AgentCard) (v2.A2AClient, error) {
			if cfg.ClientFactory == nil {
				factory := a2aclientv2.NewFactory(
					a2aclientv2.WithCompatTransport(
						a2av0.Version, a2av2.TransportProtocolJSONRPC, a2av0.NewJSONRPCTransportFactory(a2av0.JSONRPCTransportConfig{}),
					),
					a2aclientv2.WithCompatTransport(
						a2av0.Version, a2av2.TransportProtocolHTTPJSON, a2av0.NewRESTTransportFactory(a2av0.RESTTransportConfig{}),
					),
				)
				c, err := factory.CreateFromCard(ctx, card)
				if err != nil {
					return nil, err
				}
				return &v2EmptyPartsTrackingClient{inner: c}, nil
			}

			legacyCard := a2av0.FromV1AgentCard(card)
			client, err := cfg.ClientFactory.CreateFromCard(ctx, legacyCard)
			if err != nil {
				return nil, err
			}
			return &compatClient{client: client}, nil
		},
	}

	if cfg.AgentCard != nil {
		v1Cfg.AgentCard = a2av0.ToV1AgentCard(cfg.AgentCard)
	} else if cfg.AgentCardSource != "" {
		resolveOpts := cfg.CardResolveOptions
		v1Cfg.AgentCardProvider = v2.NewAgentCardProviderWithFetcher(cfg.AgentCardSource, func(ctx context.Context, cardURL string, _ http.Header) (*a2av2.AgentCard, error) {
			v0Card, err := agentcard.DefaultResolver.Resolve(ctx, cardURL, resolveOpts...)
			if err != nil {
				return nil, err
			}
			return a2av0.ToV1AgentCard(v0Card), nil
		})
	}

	if cfg.MessageSendConfig != nil {
		req, err := a2av0.ToV1SendMessageRequest(&a2a.MessageSendParams{Config: cfg.MessageSendConfig})
		if err != nil {
			return nil, fmt.Errorf("MessageSendConfig conversion failed: %w", err)
		}
		v1Cfg.MessageSendConfig = req.Config
	}

	if cfg.Converter != nil {
		v1Cfg.Converter = func(ctx agent.InvocationContext, req *a2av2.SendMessageRequest, event a2av2.Event, err error) (*session.Event, error) {
			legacyReq := fromV1RequestPreservingEmptyParts(req)
			var legacyEvent a2a.Event
			if event != nil {
				var convErr error
				legacyEvent, convErr = fromV1EventPreservingEmptyParts(event)
				if convErr != nil {
					return nil, errors.Join(fmt.Errorf("a2a event conversion failed: %w", convErr), err)
				}
			}
			return cfg.Converter(ctx, legacyReq, legacyEvent, err)
		}
	}

	if cfg.BeforeRequestCallbacks != nil {
		v1Cfg.BeforeRequestCallbacks = make([]v2.BeforeA2ARequestCallback, 0, len(cfg.BeforeRequestCallbacks))
		for _, cb := range cfg.BeforeRequestCallbacks {
			v1Cfg.BeforeRequestCallbacks = append(v1Cfg.BeforeRequestCallbacks, func(ctx agent.Context, req *a2av2.SendMessageRequest) (*session.Event, error) {
				legacyReq := fromV1RequestPreservingEmptyParts(req)
				resp, err := cb(ctx, legacyReq)
				if resp != nil || err != nil { // short-circuit, no need to convert the request back
					return resp, err
				}
				// callback pass-through request modifications
				v1Req, convErr := a2av0.ToV1SendMessageRequest(legacyReq)
				if convErr != nil {
					return nil, convErr
				}
				*req = *v1Req
				return nil, nil
			})
		}
	}

	if cfg.AfterRequestCallbacks != nil {
		v1Cfg.AfterRequestCallbacks = make([]v2.AfterA2ARequestCallback, 0, len(cfg.AfterRequestCallbacks))
		for _, cb := range cfg.AfterRequestCallbacks {
			v1Cfg.AfterRequestCallbacks = append(v1Cfg.AfterRequestCallbacks, func(ctx agent.Context, req *a2av2.SendMessageRequest, resp *session.Event, err error) (*session.Event, error) {
				legacyReq := fromV1RequestPreservingEmptyParts(req)
				newResp, newErr := cb(ctx, legacyReq, resp, err)
				if newResp != nil || newErr != nil { // short-circuit, no need to convert the request back
					return newResp, newErr
				}
				// callback pass-through request modifications
				v1Req, convErr := a2av0.ToV1SendMessageRequest(legacyReq)
				if convErr != nil {
					return nil, convErr
				}
				*req = *v1Req
				return nil, nil
			})
		}
	}

	if len(cfg.RequestInterceptors) > 0 {
		v1Cfg.RequestInterceptors = make([]v2.RequestInterceptor, 0, len(cfg.RequestInterceptors))
		for _, ri := range cfg.RequestInterceptors {
			var v1RI v2.RequestInterceptor
			if ri.BeforeRequest != nil {
				v1RI.BeforeRequest = func(ctx agent.Context, req *a2av2.SendMessageRequest) (*session.Event, error) {
					legacyReq := fromV1RequestPreservingEmptyParts(req)
					resp, err := ri.BeforeRequest(ctx, legacyReq)
					if resp != nil || err != nil {
						return resp, err
					}
					v1Req, convErr := a2av0.ToV1SendMessageRequest(legacyReq)
					if convErr != nil {
						return nil, convErr
					}
					*req = *v1Req
					return nil, nil
				}
			}
			if ri.AfterRequest != nil {
				v1RI.AfterRequest = func(ctx agent.Context, req *a2av2.SendMessageRequest, a2aResp a2av2.Event, resp *session.Event) (*session.Event, error) {
					legacyReq := fromV1RequestPreservingEmptyParts(req)
					var legacyEvent a2a.Event
					if a2aResp != nil {
						var convErr error
						legacyEvent, convErr = fromV1EventPreservingEmptyParts(a2aResp)
						if convErr != nil {
							return nil, fmt.Errorf("a2a event conversion failed: %w", convErr)
						}
					}
					return ri.AfterRequest(ctx, legacyReq, legacyEvent, resp)
				}
			}
			v1Cfg.RequestInterceptors = append(v1Cfg.RequestInterceptors, v1RI)
		}
	}

	if cfg.A2APartConverter != nil {
		v1Cfg.A2APartConverter = func(ctx context.Context, a2aEvent a2av2.Event, part *a2av2.Part) ([]*genai.Part, error) {
			legacyEvent, convErr := fromV1EventPreservingEmptyParts(a2aEvent)
			if convErr != nil {
				return nil, convErr
			}
			return cfg.A2APartConverter(ctx, legacyEvent, a2av0.FromV1Part(part))
		}
	}

	if cfg.GenAIPartConverter != nil {
		v1Cfg.GenAIPartConverter = func(ctx context.Context, adkEvent *session.Event, part *genai.Part) ([]*a2av2.Part, error) {
			legacyParts, err := cfg.GenAIPartConverter(ctx, adkEvent, part)
			if err != nil {
				return nil, err
			}
			// A nil legacy element maps to a nil v2 element, which the v2
			// consumer rejects.
			return a2av0.ToV1Parts(legacyParts)
		}
	}

	if cfg.ContextBuilder != nil {
		v1Cfg.ContextBuilder = func(ctx agent.InvocationContext, agentName string, partConverter adka2av2.GenAIPartConverter) ([]*a2av2.Part, string, error) {
			var legacyPartConverter adka2a.GenAIPartConverter
			if partConverter != nil {
				legacyPartConverter = func(cctx context.Context, adkEvent *session.Event, part *genai.Part) ([]a2a.Part, error) {
					// partConverter never returns a nil element, which
					// a2av0.FromV1Parts cannot map.
					v1Parts, err := partConverter(cctx, adkEvent, part)
					if err != nil {
						return nil, err
					}
					return a2av0.FromV1Parts(v1Parts), nil
				}
			}
			legacyParts, contextID, err := cfg.ContextBuilder(ctx, agentName, legacyPartConverter)
			if err != nil {
				return nil, "", err
			}
			v1Parts, convErr := a2av0.ToV1Parts(legacyParts)
			if convErr != nil {
				return nil, "", convErr
			}
			return []*a2av2.Part(v1Parts), contextID, nil
		}
	}

	wrapA2APartConverter := func(pc adka2av2.A2APartConverter) adka2a.A2APartConverter {
		if pc == nil {
			return func(_ context.Context, _ a2a.Event, part a2a.Part) ([]*genai.Part, error) {
				return converters.Single(adka2a.ToGenAIPart(part))
			}
		}
		return func(cctx context.Context, legacyEv a2a.Event, legacyPart a2a.Part) ([]*genai.Part, error) {
			var v1Ev a2av2.Event
			if legacyEv != nil {
				var convErr error
				v1Ev, convErr = a2av0.ToV1Event(legacyEv)
				if convErr != nil {
					return nil, convErr
				}
				markV1EventEmptyParts(v1Ev, legacyEv)
			}
			return pc(cctx, v1Ev, a2av0.ToV1Part(legacyPart))
		}
	}

	if cfg.TaskConverter != nil {
		v1Cfg.TaskConverter = func(ctx agent.InvocationContext, task *a2av2.Task, pc adka2av2.A2APartConverter) (*session.Event, error) {
			return cfg.TaskConverter(ctx, fromV1TaskPreservingEmptyParts(task), wrapA2APartConverter(pc))
		}
	}

	if cfg.StatusUpdateConverter != nil {
		v1Cfg.StatusUpdateConverter = func(ctx agent.InvocationContext, update *a2av2.TaskStatusUpdateEvent, pc adka2av2.A2APartConverter) (*session.Event, error) {
			return cfg.StatusUpdateConverter(ctx, fromV1StatusUpdatePreservingEmptyParts(update), wrapA2APartConverter(pc))
		}
	}

	if cfg.ArtifactUpdateConverter != nil {
		v1Cfg.ArtifactUpdateConverter = func(ctx agent.InvocationContext, update *a2av2.TaskArtifactUpdateEvent, pc adka2av2.A2APartConverter) (*session.Event, error) {
			return cfg.ArtifactUpdateConverter(ctx, fromV1ArtifactUpdatePreservingEmptyParts(update), wrapA2APartConverter(pc))
		}
	}

	if cfg.MessageConverter != nil {
		v1Cfg.MessageConverter = func(ctx agent.InvocationContext, msg *a2av2.Message, pc adka2av2.A2APartConverter) (*session.Event, error) {
			return cfg.MessageConverter(ctx, fromV1MessagePreservingEmptyParts(msg), wrapA2APartConverter(pc))
		}
	}

	if cfg.RemoteTaskCleanupCallback != nil {
		v1Cfg.RemoteTaskCleanupCallback = func(ctx context.Context, card *a2av2.AgentCard, client v2.A2AClient, taskInfo a2av2.TaskInfo, cause error) {
			legacyCard := a2av0.FromV1AgentCard(card)
			legacyTaskInfo := a2a.TaskInfo{TaskID: a2a.TaskID(taskInfo.TaskID), ContextID: taskInfo.ContextID}

			if cc, ok := client.(*compatClient); ok {
				cfg.RemoteTaskCleanupCallback(ctx, legacyCard, cc.client, legacyTaskInfo, cause)
				return
			}
			if _, ok := client.(*v2EmptyPartsTrackingClient); !ok {
				log.Warn(ctx, "client is not an instance of compatClient, fallback to creating a new client", "type", fmt.Sprintf("%T", client))
			}

			factory := cfg.ClientFactory
			if factory == nil {
				factory = a2aclient.NewFactory()
			}
			legacyClient, err := factory.CreateFromCard(ctx, legacyCard)
			if err != nil {
				log.Warn(ctx, "RemoteTaskCleanupCallback: failed to create legacy client", "error", err)
				return
			}
			defer func() {
				if err := legacyClient.Destroy(); err != nil {
					log.Warn(ctx, "RemoteTaskCleanupCallback: failed to destroy a legacy client", "error", err)
				}
			}()
			cfg.RemoteTaskCleanupCallback(ctx, legacyCard, legacyClient, legacyTaskInfo, cause)
		}
	}

	built, err := v2.NewA2A(v1Cfg)
	if err != nil {
		return nil, err
	}
	if internalAgent, ok := built.(agentinternal.Agent); ok {
		state := agentinternal.Reveal(internalAgent)
		if rState, ok := state.Config.(iremoteagent.RemoteAgentState); ok && rState.A2A != nil {
			rState.A2A.SerializeRequest = serializeLegacyRequest
			rState.A2A.SerializeResponse = serializeLegacyResponse
		}
	}
	return built, nil
}

func serializeLegacyRequest(req *a2av2.SendMessageRequest) any {
	return fromV1RequestPreservingEmptyParts(req)
}

func serializeLegacyResponse(rawResponse a2av2.Event, responseTask *a2av2.Task) (any, error) {
	if responseTask != nil {
		return fromV1TaskPreservingEmptyParts(responseTask), nil
	}
	if rawResponse == nil {
		return nil, nil
	}
	return fromV1EventPreservingEmptyParts(rawResponse)
}

func markV1EventEmptyParts(v1Event a2av2.Event, legacyEvent a2a.Event) {
	if v1Event == nil {
		return
	}
	switch v := v1Event.(type) {
	case *a2av2.Message:
		var hadNonNil bool
		if lm, ok := legacyEvent.(*a2a.Message); ok && lm != nil {
			hadNonNil = lm.Parts != nil
		} else {
			hadNonNil = true
		}
		if v != nil && len(v.Parts) == 0 && hadNonNil {
			v.Parts = a2av2.ContentParts{}
		}
	case *a2av2.TaskStatusUpdateEvent:
		if v != nil && v.Status.Message != nil && len(v.Status.Message.Parts) == 0 {
			hadNonNil := true
			if lu, ok := legacyEvent.(*a2a.TaskStatusUpdateEvent); ok && lu != nil && lu.Status.Message != nil {
				hadNonNil = lu.Status.Message.Parts != nil
			}
			if hadNonNil {
				v.Status.Message.Parts = a2av2.ContentParts{}
			}
		}
	case *a2av2.TaskArtifactUpdateEvent:
		if v != nil && v.Artifact != nil && len(v.Artifact.Parts) == 0 {
			hadNonNil := true
			if la, ok := legacyEvent.(*a2a.TaskArtifactUpdateEvent); ok && la != nil && la.Artifact != nil {
				hadNonNil = la.Artifact.Parts != nil
			}
			if hadNonNil {
				v.Artifact.Parts = a2av2.ContentParts{}
			}
		}
	case *a2av2.Task:
		if v == nil {
			return
		}
		var lt *a2a.Task
		if t, ok := legacyEvent.(*a2a.Task); ok {
			lt = t
		}
		if v.Status.Message != nil && len(v.Status.Message.Parts) == 0 {
			if lt == nil || (lt.Status.Message != nil && lt.Status.Message.Parts != nil) {
				v.Status.Message.Parts = a2av2.ContentParts{}
			}
		}
		for i, a := range v.Artifacts {
			if a != nil && len(a.Parts) == 0 {
				if lt == nil || (i < len(lt.Artifacts) && lt.Artifacts[i] != nil && lt.Artifacts[i].Parts != nil) {
					a.Parts = a2av2.ContentParts{}
				}
			}
		}
		for i, m := range v.History {
			if m != nil && len(m.Parts) == 0 {
				if lt == nil || (i < len(lt.History) && lt.History[i] != nil && lt.History[i].Parts != nil) {
					m.Parts = a2av2.ContentParts{}
				}
			}
		}
	}
}

func fromV1MessagePreservingEmptyParts(m *a2av2.Message) *a2a.Message {
	if m == nil {
		return nil
	}
	res := a2av0.FromV1Message(m)
	if len(m.Parts) == 0 && m.Parts != nil {
		res.Parts = a2a.ContentParts{}
	}
	return res
}

func fromV1ArtifactPreservingEmptyParts(a *a2av2.Artifact) *a2a.Artifact {
	if a == nil {
		return nil
	}
	res := a2av0.FromV1Artifact(a)
	if len(a.Parts) == 0 && a.Parts != nil {
		res.Parts = a2a.ContentParts{}
	}
	return res
}

func fromV1TaskPreservingEmptyParts(t *a2av2.Task) *a2a.Task {
	if t == nil {
		return nil
	}
	res := a2av0.FromV1Task(t)
	if t.Status.Message != nil && len(t.Status.Message.Parts) == 0 && t.Status.Message.Parts != nil && res.Status.Message != nil {
		res.Status.Message.Parts = a2a.ContentParts{}
	}
	for i, a := range t.Artifacts {
		if a != nil && len(a.Parts) == 0 && a.Parts != nil && i < len(res.Artifacts) && res.Artifacts[i] != nil {
			res.Artifacts[i].Parts = a2a.ContentParts{}
		}
	}
	for i, m := range t.History {
		if m != nil && len(m.Parts) == 0 && m.Parts != nil && i < len(res.History) && res.History[i] != nil {
			res.History[i].Parts = a2a.ContentParts{}
		}
	}
	return res
}

func fromV1StatusUpdatePreservingEmptyParts(u *a2av2.TaskStatusUpdateEvent) *a2a.TaskStatusUpdateEvent {
	if u == nil {
		return nil
	}
	res := a2av0.FromV1TaskStatusUpdateEvent(u)
	if u.Status.Message != nil && len(u.Status.Message.Parts) == 0 && u.Status.Message.Parts != nil && res.Status.Message != nil {
		res.Status.Message.Parts = a2a.ContentParts{}
	}
	return res
}

func fromV1ArtifactUpdatePreservingEmptyParts(u *a2av2.TaskArtifactUpdateEvent) *a2a.TaskArtifactUpdateEvent {
	if u == nil {
		return nil
	}
	res := a2av0.FromV1TaskArtifactUpdateEvent(u)
	if u.Artifact != nil && len(u.Artifact.Parts) == 0 && u.Artifact.Parts != nil && res.Artifact != nil {
		res.Artifact = fromV1ArtifactPreservingEmptyParts(u.Artifact)
	}
	return res
}

func fromV1EventPreservingEmptyParts(e a2av2.Event) (a2a.Event, error) {
	if e == nil {
		return nil, nil
	}
	switch v := e.(type) {
	case *a2av2.Message:
		return fromV1MessagePreservingEmptyParts(v), nil
	case *a2av2.Task:
		return fromV1TaskPreservingEmptyParts(v), nil
	case *a2av2.TaskStatusUpdateEvent:
		return fromV1StatusUpdatePreservingEmptyParts(v), nil
	case *a2av2.TaskArtifactUpdateEvent:
		return fromV1ArtifactUpdatePreservingEmptyParts(v), nil
	default:
		return a2av0.FromV1Event(e)
	}
}

func fromV1RequestPreservingEmptyParts(req *a2av2.SendMessageRequest) *a2a.MessageSendParams {
	if req == nil {
		return nil
	}
	res := a2av0.FromV1SendMessageRequest(req)
	if req.Message != nil && len(req.Message.Parts) == 0 && res.Message != nil {
		res.Message.Parts = a2a.ContentParts{}
	}
	return res
}

type v2EmptyPartsTrackingClient struct {
	inner v2.A2AClient
}

func (c *v2EmptyPartsTrackingClient) SendMessage(ctx context.Context, req *a2av2.SendMessageRequest) (a2av2.SendMessageResult, error) {
	res, err := c.inner.SendMessage(ctx, req)
	if err != nil {
		return nil, err
	}
	markV1EventEmptyParts(res, nil)
	return res, nil
}

func (c *v2EmptyPartsTrackingClient) SendStreamingMessage(ctx context.Context, req *a2av2.SendMessageRequest) iter.Seq2[a2av2.Event, error] {
	return func(yield func(a2av2.Event, error) bool) {
		for ev, err := range c.inner.SendStreamingMessage(ctx, req) {
			if err != nil {
				yield(nil, err)
				return
			}
			markV1EventEmptyParts(ev, nil)
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func (c *v2EmptyPartsTrackingClient) CancelTask(ctx context.Context, req *a2av2.CancelTaskRequest) (*a2av2.Task, error) {
	return c.inner.CancelTask(ctx, req)
}

func (c *v2EmptyPartsTrackingClient) Destroy() error {
	return c.inner.Destroy()
}

type compatClient struct {
	client *a2aclient.Client
}

func (s *compatClient) SendMessage(ctx context.Context, req *a2av2.SendMessageRequest) (a2av2.SendMessageResult, error) {
	legacyResp, err := s.client.SendMessage(ctx, fromV1RequestPreservingEmptyParts(req))
	if err != nil {
		return nil, err
	}
	v1Event, err := a2av0.ToV1Event(legacyResp)
	if err != nil {
		return nil, err
	}
	markV1EventEmptyParts(v1Event, legacyResp)
	res, ok := v1Event.(a2av2.SendMessageResult)
	if !ok {
		return nil, fmt.Errorf("converted event does not implement SendMessageResult: %T", v1Event)
	}
	return res, nil
}

func (s *compatClient) SendStreamingMessage(ctx context.Context, req *a2av2.SendMessageRequest) iter.Seq2[a2av2.Event, error] {
	return func(yield func(a2av2.Event, error) bool) {
		for legacyEvent, err := range s.client.SendStreamingMessage(ctx, fromV1RequestPreservingEmptyParts(req)) {
			if err != nil {
				yield(nil, err)
				return
			}
			v1Event, convErr := a2av0.ToV1Event(legacyEvent)
			if convErr != nil {
				yield(nil, convErr)
				return
			}
			markV1EventEmptyParts(v1Event, legacyEvent)
			if !yield(v1Event, nil) {
				return
			}
		}
	}
}

func (s *compatClient) CancelTask(ctx context.Context, req *a2av2.CancelTaskRequest) (*a2av2.Task, error) {
	legacyResp, err := s.client.CancelTask(ctx, a2av0.FromV1CancelTaskRequest(req))
	if err != nil {
		return nil, err
	}
	return a2av0.ToV1Task(legacyResp)
}

func (s *compatClient) Destroy() error {
	return s.client.Destroy()
}
