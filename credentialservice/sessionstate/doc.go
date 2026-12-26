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

// Package sessionstate provides a credential service that keeps the
// credentials tools obtain in the session state, for use as the
// CredentialService of a runner ([google.golang.org/adk/v2/runner.Config]).
//
// A credential is stored under the key of its auth config
// ([google.golang.org/adk/v2/tool/toolauth.Config.Key]) in the state of the
// session that saves it, without the OAuth2 client secret of the agent. Keys
// prefixed with "app:" or "user:" are rejected; use a dedicated
// [google.golang.org/adk/v2/credentialservice.Service] to share credentials
// across sessions.
//
// Non-in-memory implementations live in sub-packages beside
// [google.golang.org/adk/v2/credentialservice.InMemoryService].
package sessionstate
