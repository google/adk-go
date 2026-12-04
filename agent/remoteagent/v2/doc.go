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
// [NewA2A] builds an agent that talks to a peer over the A2A protocol. The
// peer is described by its agent card, which the agent takes either as a
// static [A2AConfig.AgentCard] or from an [AgentCardProvider].
//
// # Agent card sources
//
// [NewAgentCardProvider] resolves a card from an http(s) URL or a local file
// path, and [NewAgentCardProviderWithFetcher] does the same with a fetch
// function of the caller's. Both apply these checks, in this order:
//
//   - A URL source must use https, or http on a loopback host. Anything else
//     is refused before a request is made, with [ErrUntrustedCardInterface].
//   - Every interface URL of a fetched card must use https or loopback http
//     and share the target origin of the source URL (treating a
//     *.googleapis.com host and its matching *.mtls.googleapis.com host as the
//     same target origin), or the card is refused with
//     [ErrUntrustedCardInterface]. A card read from a file is not checked for
//     where it points.
//   - The card must name a usable RPC URL: the first JSONRPC interface, else
//     the first interface, with a scheme and a host. The agent checks this
//     before it sends anything and fails the run with [ErrInvalidAgentCard].
//
// A built-in provider keeps the first card that passed every check, so a
// public card is fetched once, and shares it with every later call. A URL
// card fetched with the credential of [A2AConfig.Auth], or with card request
// interceptors, is fetched once in each invocation and kept for that
// invocation only. A failed resolution keeps nothing.
//
// # Card request interceptors
//
// [A2AConfig.CardRequestInterceptors] compute HTTP headers for the card GET
// from the invocation, for example a token read from session state. They run
// in order before each GET from a URL source, after the source passed its
// check; a later interceptor replaces a header name an earlier one set, and
// names compare in canonical form. An interceptor error aborts the fetch
// before any request. The credential of [A2AConfig.Auth] wins over an
// interceptor header of the same name. [A2AConfig.CardFetchTimeout] bounds
// each GET, [DefaultCardFetchTimeout] when it is zero.
//
// Before each send, the before-request callbacks find a [ClientCallContext]
// on their context with [ClientCallContextFrom]. Its State starts as a copy of
// the session state, the callbacks may edit it, and a client from
// [A2AConfig.ClientProvider] reads what the last one left.
//
// # Request interceptors
//
// [A2AConfig.RequestInterceptors] pairs a [RequestInterceptor.BeforeRequest]
// hook with a [RequestInterceptor.AfterRequest] hook. BeforeRequest hooks run
// in slice order after [A2AConfig.BeforeRequestCallbacks]; the first non-nil
// event or error skips the remote call (a non-nil error yields (nil, err)). A
// short-circuit event returned by BeforeRequest with Author equal to the
// remote agent's name (and without BeforeRunReplyKey) acts as a local history
// boundary on subsequent turns, clearing the prior context_id and paused
// task_id unless the event carries a2a:context_id. AfterRequest hooks run in
// reverse slice order on each emitted session event (after partial artifact
// aggregation) before [A2AConfig.AfterRequestCallbacks], chaining non-nil
// events and dropping the emitted event when any hook returns (nil, nil).
//
// Error messages, such as "Failed to resolve AgentCard from URL <url>:
// <cause>", show URLs without their userinfo, query and fragment.
//
// # Description
//
// When [A2AConfig.Description] is empty, the agent's description is the
// description of the static card, or of the first card a built-in provider
// resolves to and keeps. A URL card's description is text a network peer
// controls, so it is cut to 1024 code points and wrapped in the markers of a
// quoted block. A per-invocation card lends no description.
//
// A parent agent that lists a remote agent without a description in its
// transfer instruction resolves the agent's card with its own invocation and
// lists the card's description, capped and fenced the same way, without
// making it the agent's description. A resolution that fails or takes more
// than 5 seconds lists the empty description.
//
// # Authentication with an auth scheme
//
// [A2AConfig.AuthConfig] names how the peer expects to be authenticated, a
// toolauth.Scheme, and optionally the credential to use. It is experimental.
// It cannot be combined with [A2AConfig.Auth] or [A2AConfig.ClientProvider].
//
// Before each run resolves the card or sends anything, the agent looks for
// the credential under its credential key, in this order: the config's raw
// credential when it is of API key or HTTP type, the runner's credential
// service, session state under "temp:"+key and then key, and the
// client-credentials grant of an OAuth2 or OpenID Connect scheme. A credential
// found is kept for the rest of the run and goes on the card fetch of a
// built-in provider's URL source, on the message send and on the cancel of an
// abandoned task. A parent's transfer instruction resolves it the same way
// for a card from a provider, into the same run, so the agent's own run does
// not resolve it again. Without a runner.Runner, when Run is called on a
// context no runner built, the credential is kept for that one call only.
//
// The credential becomes headers: an OAuth2 or OpenID Connect access token
// as "Authorization: Bearer <token>"; an HTTP bearer token as "Bearer
// <token>", a basic username and password as "Basic <base64>", any other HTTP
// scheme's token as "<scheme> <token>", plus the credential's additional
// headers; an API key under the header the scheme names. A credential that
// yields no header counts as missing.
//
// When no credential is found, the run yields one event authored by the
// agent with one long-running adk_request_credential call, whose
// functionCallId argument is "_adk_toolset_auth_" plus the agent's name and
// whose authConfig is the config without its secrets, under its key. The
// invocation then ends: after-agent callbacks do not run and nothing is sent.
// A parent's transfer instruction that finds no credential lists the agent's
// own description and goes on.
//
// Answering that request does not make the agent send. The runner routes the
// user's answer to the agent that asked, this one, and the agent does not
// store it, so the next run asks again. A client completes the round trip by
// putting the credential where the lookup finds it, under the credentialKey
// of the request's authConfig: in the runner's credential service
// (credentialservice.Service.SaveCredential), or in session state
// with runner.WithStateDelta on the run that answers. The credential parts of
// the answer are never sent to the peer.
//
// The credential key is the config's own key (toolauth.Config.Key) followed
// by "_" and the first 16 hex digits of the SHA-256 of the peer's identity, so
// two agents that share a scheme never share a credential. The identity is the
// static card's RPC URL, else its name. A key the config names itself, in
// CredentialKey or under "credential_key" or "credentialKey" in the extra
// fields of its scheme or raw credential, is used as it is. With an
// [AgentCardProvider] the identity is the agent's name, because a provider
// cannot report its source: two agents sharing a scheme still get separate
// credential keys, because their names differ; when one agent's provider
// returns a URL on another host, the credential goes to that host, and the
// redirect policy (internal/credredirect) does not apply, because it covers
// redirects and not a new URL; setting a CredentialKey per remote agent binds
// the credential to that agent's host.
//
// An adka2a server that cancels an abandoned child task of this agent does so
// outside any run. That cancel sends the headers of a raw credential of API
// key or HTTP type; with any other config it fails before anything is sent,
// and the remote task keeps running.
//
// [NewA2A] returns an error for AuthConfig together with Auth or with a
// ClientProvider, for a scheme without a type, for a config whose key cannot
// be computed, and for a raw API-key credential the scheme cannot place in a
// header (a scheme that is not apiKey, or an apiKey scheme not located in
// "header"). A run returns an error, prefixed "authentication failed: ", when
// the credential service or an exchange fails, when the resolved credential is
// such an API key, and when the request cannot be built. A config the
// credential manager reports as invalid asks for the credential instead.
//
// # Resuming a paused task
//
// When the user's last event answers a function call this agent made, the
// message resumes the task and context of that call's event, the pause. A
// pause is relayed when this agent copied it from its peer: its custom
// metadata holds a truthy a2a:response, which the default conversion of a
// peer response records. Any other pause is local.
//
// Credential answers are dropped first. An answer to a human-input call is
// then sent as text: for a relayed pause, only the synthetic call
// mock_function_call_for_required_user_input counts as human input; for a
// local pause, adk_request_confirmation and adk_request_input count too. The
// call is looked up by ID in the pause alone. A lone string "result" is sent
// as it is, any other payload as JSON text with ", " between items and ": "
// after keys and non-ASCII characters escaped as \uXXXX, and an empty
// response or a null "result" sends nothing. The user's other parts are kept
// beside the text.
//
// When any answer is not human input, every answer is sent as a function
// response, so that the peer resumes its paused calls. For a relayed pause,
// every text part beside the answers is then dropped; for a local pause it is
// kept. Nothing is logged when text is dropped.
//
// When the user replies with ordinary text or attachments instead of a
// function response, the message built from session history automatically
// continues the latest in-scope remote response in the same context_id when
// that response ended in a pause state ("input-required", "auth-required",
// "TASK_STATE_INPUT_REQUIRED", or "TASK_STATE_AUTH_REQUIRED"); any non-pause
// state clears the task_id on later turns while retaining context_id. An
// in-scope failed-request error event (authored by this agent with a
// non-empty ErrorMessage and truthy a2a:request metadata) stops continuation
// lookup, and when it carries no a2a:response metadata its unsent user turn
// and earlier context_id are replayed on the next turn. Configuring a custom
// inbound converter ([A2AConfig.Converter], [A2AConfig.TaskConverter],
// [A2AConfig.StatusUpdateConverter], [A2AConfig.ArtifactUpdateConverter],
// [A2AConfig.MessageConverter], or [A2AConfig.A2APartConverter]) or an
// after-request hook ([A2AConfig.AfterRequestCallbacks] or a
// [RequestInterceptor] with a non-nil AfterRequest) disables automatic
// history-path task continuation so filtered or transformed completion events
// cannot fall back to an older pause, while preserving explicit
// FunctionResponse resume routing.
//
// # Context building and session context ID forwarding
//
// [A2AConfig.ContextBuilder] replaces default session-history message-part
// construction on turns that do not answer a pending FunctionCall of this
// agent. The [adka2a.GenAIPartConverter] passed to ContextBuilder scrubs local
// credential calls and AuthConfig-shaped responses before delegating to
// [A2AConfig.GenAIPartConverter] or [adka2a.ToA2APart].
//
// [A2AConfig.SessionContextIDForwarding] supplies a fallback outgoing
// context_id on non-resume messages when session history or ContextBuilder
// yields an empty context_id: [SessionContextIDOff] sends none,
// [SessionContextIDRaw] forwards the local session ID verbatim, and
// [SessionContextIDNamespaced] derives a SHA-256 digest namespaced by app
// name, user ID, and session ID.
//
// # Per-type inbound converters and stream normalization
//
// Each response is converted by whether it carries [adka2a.ADKExtensionURI]:
// a task, status update or artifact update carries it when the task
// aggregated from the stream so far does (a status update's metadata is merged
// into that task, an artifact update's is not), and a message when its own
// metadata does. For a response with the key, [A2AConfig.TaskConverter],
// [A2AConfig.StatusUpdateConverter], [A2AConfig.ArtifactUpdateConverter], and
// [A2AConfig.MessageConverter] override conversion for their respective A2A
// event types while leaving nil slots on [adka2a.ToSessionEventWithParts]. Each
// non-nil event returned by a per-type converter receives a2a:task_id and
// a2a:context_id metadata before [RequestInterceptor.AfterRequest] hooks run.
//
// A response without the key bypasses the slots and is converted with
// [adka2a.LegacyResponseToSessionEvent]: every task snapshot gives an event,
// one with no content when the task has nothing to show; a task shows the
// parts of every artifact in order; a failed task or status update is marked
// with error code A2A_TASK_FAILED and an error message; and the response's
// metadata (actions, custom, grounding, usage and citation metadata, error
// code) is not read. The event of a task, status update or artifact update
// carries the aggregated task's id under a2a:task_id, even when it is empty,
// and its context id under a2a:context_id when it is set.
//
// An adk-go server ([adka2a.Executor]) writes the key only on its new stream,
// which it runs when the request lists [adka2a.ADKExtensionURI] in its
// A2A-Extensions service parameter, or for every request when the server sets
// [adka2a.ExecutorConfig.Stream] to [adka2a.StreamNew]. The agent does not
// request the extension itself, so against an adk-go server in its default
// configuration every response is converted with
// [adka2a.LegacyResponseToSessionEvent] and the four slots are not called.
//
// Streamed status and artifact updates accumulate into a per-invocation Task
// snapshot written to a2a:response without overwriting caller-set metadata
// keys.
//
// # Task delegation mode
//
// Setting [A2AConfig.Mode] to [ModeTask] (experimental) configures the remote
// agent as a task sub-agent invoked via a parent LlmAgent's tool call under an
// isolated task scope, scoping history replay to ctx.IsolationScope() plus the
// parent's triggering FunctionCall, unwrapping terminal finish_task arguments
// onto Event.Output using [A2AConfig.OutputSchema], and releasing control back
// to the parent coordinator on completion or remote failure.
package remoteagent
