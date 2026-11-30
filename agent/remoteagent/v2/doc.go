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
//     and share the origin of the source URL, or the card is refused with
//     [ErrUntrustedCardInterface]. A card read from a file is not checked for
//     where it points.
//   - The card must name a usable RPC URL: the first JSONRPC interface, else
//     the first interface, with a scheme and a host. The agent checks this
//     before it sends anything and fails the run with [ErrInvalidAgentCard].
//
// A built-in provider keeps the first card that passed every check, so a
// public card is fetched once, and returns an independent copy of it to every
// later call. A URL card fetched with the credential of [A2AConfig.Auth] is
// fetched on each invocation and not kept. A failed resolution keeps nothing.
//
// Error messages show URLs without their userinfo, query and fragment.
//
// # Description
//
// When [A2AConfig.Description] is empty, the agent's description is the
// description of the static card, or of the first card a file source resolves
// to and keeps. The description of a card fetched from a URL is not adopted.
package remoteagent
