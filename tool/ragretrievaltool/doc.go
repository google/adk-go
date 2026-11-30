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

// Package ragretrievaltool provides configuration, store management and a
// Vertex AI RAG Engine REST client for retrieving passages from RAG corpora.
//
// [New] validates a [Config] and returns an immutable [Tool] holding the store
// to search: corpora, resources (a corpus, optionally narrowed to files), a
// similarity top-k and a vector distance threshold, none of them required.
// [Tool.Store] returns a deep copy of the configured store.
//
// [Retriever] and [RetrieveRequest] define the client contract for calling the
// Vertex AI RAG Engine RetrieveContexts method. The default client calls the
// v1beta1 VertexRagService over REST with Application Default Credentials, a
// regional endpoint resolved from the location (defaulting to "global"), and a
// per-call HTTP connection pool closed by [Retriever.Close]. [Config.NewClient]
// and [Config.Getenv] override the client factory and environment lookup.
package ragretrievaltool
