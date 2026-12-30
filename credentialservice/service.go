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

package credentialservice

import (
	"context"

	"google.golang.org/adk/v2/tool/toolauth"
)

// Service loads and saves the credentials of tools under the credential key
// of an auth config ([toolauth.Config.Key]). What else scopes a stored
// credential is each implementation's own: [InMemoryService] keys it by app
// name, user ID and key, and the session-state service
// ([google.golang.org/adk/v2/credentialservice/sessionstate.New]) keeps it
// in the state of the session of ctx and ignores appName and userID.
//
// Implementations must be safe for concurrent use: ADK runs the function
// calls of one model turn concurrently, and each may load or save a
// credential.
type Service interface {
	// LoadCredential returns the credential saved under the key of config,
	// in the scope the implementation gives it, which may include appName
	// and userID. It returns a nil credential and a nil error when nothing
	// is saved under that key.
	//
	// The returned credential is the caller's: changing it does not change
	// the stored credential, and a later save does not change it.
	//
	// A nil config is an error. When config.Key fails, LoadCredential returns
	// that error and a nil credential.
	LoadCredential(ctx context.Context, appName, userID string, config *toolauth.Config) (*toolauth.Credential, error)

	// SaveCredential saves config.ExchangedAuthCredential under the key of
	// config, in the scope the implementation gives it, which may include
	// appName and userID, replacing any credential saved under that key.
	// The service keeps its own copy, so the caller may change config
	// afterwards. A nil ExchangedAuthCredential erases the saved credential:
	// a later LoadCredential under that key returns none.
	//
	// A nil config is an error. When config.Key fails, SaveCredential returns
	// that error and stores nothing.
	SaveCredential(ctx context.Context, appName, userID string, config *toolauth.Config) error
}
