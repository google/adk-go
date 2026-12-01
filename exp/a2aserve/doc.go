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

// Package a2aserve serves an ADK agent over the A2A protocol from one
// http.Handler.
//
// [NewHandler] builds the agent card with adka2a.AgentCardBuilder (or takes a
// supplied card), wires an adka2a executor over in-memory services into
// a2a-go's request handler, and returns a handler that serves the JSON-RPC
// endpoint and the card. Mount it at the root of an http.Server or a mux:
// it matches the whole request path itself.
//
// # Routes
//
// With prefix the mount prefix of [Config].RPCPath ("" at the root, otherwise
// "/" plus RPCPath without its outer slashes) and rpc the prefix, or "/" when
// the prefix is empty, the handler compares the decoded request path with
// these paths by string equality:
//
//	Path                                           Method     Answer
//	rpc                                            POST       A2A JSON-RPC (1.0 or 0.3, below)
//	rpc                                            other      405, Allow: POST
//	prefix + "/.well-known/agent-card.json"        GET, HEAD  200, the card JSON
//	"/.well-known/agent.json" (only when prefix    GET, HEAD  200, the same card JSON
//	is empty)
//	a card path                                    other      405, Allow: GET, HEAD
//	a slash variant of a served path               any        307 to the served path, query kept
//	anything else                                  any        404
//
// A slash variant is a path other than "/" that ends in "/" and equals the
// RPC path or a card path once every trailing "/" is removed.
// "/.well-known/agent.json" is the card path of A2A before 0.3, which the
// reference SDK's server also serves when the card is at the default path. A
// 405 answer has the body "Method Not Allowed", and a 307 answer an absolute
// Location built from the request's host.
//
// # Protocol versions
//
// The RPC route serves A2A 1.0 to a request that names version 1.0 in the
// A2A-Version header, or, when the header is absent, in the A2A-Version query
// parameter. Every other request, one without a version included, is served
// as A2A 0.3. The card JSON is written in both forms: a 1.0 reader finds the
// endpoints in supportedInterfaces, a 0.3 reader in url. A built card lists
// its URL twice, once for each protocol version.
//
// Both protocols reach the same adka2a executor, so a tool's credential
// request reaches a client as a task in the input-required state on both,
// as it does through the web launcher's A2A endpoints.
//
// # Agent card
//
// A built card advertises "{protocol}://{host}:{port}{prefix}" from
// Config.Protocol, Config.Host and Config.Port as given, "http", "localhost"
// and 8000 when they are nil. Config.SecuritySchemes and
// Config.DefaultSkillSecurity describe the card only: no request is checked
// against them.
//
// Config.AgentCardFile names a JSON card file in the A2A 0.3 form (with a
// top-level "url") or the 1.0 form (with "supportedInterfaces"). Both forms
// need non-null "name", "description", "version", "capabilities",
// "defaultInputModes", "defaultOutputModes" and "skills", spelled as on the
// wire. NewHandler reads the file once. When reading, checking or parsing
// fails, it returns an error that starts "Failed to load agent card from
// <path>: ", followed by the cause, for example "missing required fields:
// name, skills". A supplied card, from a file or Config.AgentCard, is served
// as given: RPCPath moves the routes but not the URLs the card advertises.
//
// # Startup and shutdown
//
// net/http has no startup phase, so NewHandler does its startup work at call
// time: it builds the card and returns any error. Code that runs when the
// server starts or stops runs in main, before ListenAndServe, and after
// Shutdown. The handler owns no goroutine, socket or file and needs no
// closing.
//
// This package is experimental; its API and behavior may change or be removed
// in a later version.
package a2aserve
