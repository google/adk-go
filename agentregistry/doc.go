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

// Package agentregistry is a client for the Google Cloud Agent Registry
// (agentregistry.googleapis.com), a governed catalog of A2A agents, MCP
// servers, and model endpoints. It reads the catalog and turns an entry into
// something an ADK agent can use: a [google.golang.org/adk/v2/agent.Agent] for
// an A2A agent and a [google.golang.org/adk/v2/tool.Toolset] for an MCP server.
//
// # Connecting
//
// [New] takes a [Config] with a project ID and a location such as "global" or
// "us-central1". By default the client authenticates with Application Default
// Credentials. Set Config.HTTPClient to supply your own client instead: it
// presents its own client certificate, if any, and its registry calls go to
// the mTLS endpoint only when GOOGLE_API_USE_MTLS_ENDPOINT is "always".
//
// # Discovering resources
//
// Agents, MCP servers, and model endpoints each have three methods: List
// returns one page, Get returns one resource by its full resource name, and
// All returns an iterator that fetches pages on demand. See [Client.AllAgents],
// [Client.AllMCPServers], and [Client.AllEndpoints]; the page and single
// resource methods are [Client.ListAgents], [Client.GetAgent],
// [Client.ListMCPServers], [Client.GetMCPServer], [Client.ListEndpoints], and
// [Client.GetEndpoint]. [WithFilter] narrows a request, [WithPageSize] sets
// the page size, and [WithPageToken] resumes a listing. If a page fetch fails,
// the iterator yields one (nil, error) and stops.
//
// # Using a registered agent or tool
//
// [Client.RemoteAgent] resolves a registered A2A agent into a sub-agent.
// [Client.MCPToolset] resolves a registered MCP server into a toolset; close it
// as [google.golang.org/adk/v2/tool/mcptoolset.New] describes. Its tools keep
// their server-side names unless [WithMCPToolNamePrefix] is on, which exposes
// them as "<server name>_<tool>", as adk-python does by default.
//
// # Authentication to resolved endpoints
//
// A toolset whose endpoint is an https URL under googleapis.com reuses the
// registry client, credentials included. A toolset for any other endpoint uses
// [net/http.DefaultClient], which carries no credentials. [WithMCPHTTPClient]
// replaces that choice. [WithMCPHeaders] sets headers on each request; a
// header the chosen client's own transport sets, such as the Authorization
// header of the registry client, still wins. A2A traffic is never
// authenticated automatically: pass [WithA2AHTTPClient] or [WithA2AHeaders].
//
// # Errors
//
// A non-2xx response from the registry is returned as an [*APIError] carrying
// the status code and body; test for it with [errors.AsType]. Its message
// holds the status code and text, never the body. The body is raw response
// content: treat it as customer data.
//
// Runnable programs are in examples/agentregistry in the adk-go repository.
package agentregistry
