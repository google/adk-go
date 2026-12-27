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

// Package exp holds ADK Go features that are not yet stable API, one
// subpackage per feature.
//
// Anything under exp may change, or be removed, in a later version without
// notice. A feature that proves itself moves out of exp into the stable
// packages; one that does not may be removed.
//
// The subpackages are:
//
//   - [google.golang.org/adk/v2/exp/appinfo]: the app-info endpoint, which
//     describes an app's agents, instructions and tools, and the web
//     sublauncher that serves it
//   - [google.golang.org/adk/v2/exp/authflow]: lets a tool ask the end user
//     for a credential, such as an OAuth2 sign-in, and read the answer
//   - [google.golang.org/adk/v2/exp/classifier]: decision models that answer
//     typed questions with probability distributions
//   - [google.golang.org/adk/v2/exp/classifier/geminidecisions]: a classifier
//     backed by the Gemini Decisions API on Gemini Developer API and Vertex AI
//   - [google.golang.org/adk/v2/exp/classifier/typesafe]: a classifier backed
//     by TypeSafe's Jev decision models
//   - [google.golang.org/adk/v2/exp/fallbackmodel]: a model that tries a list
//     of models in order, moving on when one fails with a retriable status
//   - [google.golang.org/adk/v2/exp/traced]: records the model and tool calls
//     of an agent that makes them itself with llmagent's spans, log records
//     and metrics
//   - [google.golang.org/adk/v2/exp/vertexairagtool]: a tool that grounds responses
//     on a Vertex AI RAG corpus
//   - [google.golang.org/adk/v2/exp/openapitoolset]: tools for the operations
//     of an OpenAPI spec
package exp
