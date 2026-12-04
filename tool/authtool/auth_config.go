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

package authtool

import "google.golang.org/adk/v2/tool/toolauth"

// AuthConfig returns the tool's effective auth config: the config the tool was
// built with ([Config.AuthConfig]), or an immutable copy whose missing OAuth2
// flow URLs have been populated by metadata discovery with CredentialKey pinned
// to the pre-discovery key. It returns nil when the tool has no auth config or
// no auth scheme. A workflow tool node reads it to store the user's answer to
// the tool's credential request and redeem authorization codes under the tool's
// own credential key. The result is shared with the tool: the caller must not
// change it. AuthConfig is safe for concurrent use. The tools [New] and
// [NewBaseTool] return have it; reach it with a type assertion to
// interface{ AuthConfig() *toolauth.Config }.
func (t *authTool) AuthConfig() *toolauth.Config {
	return t.manager.AuthConfig()
}
