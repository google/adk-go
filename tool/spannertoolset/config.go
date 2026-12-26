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

package spannertoolset

import (
	"google.golang.org/api/option"
)

// Config configures the Spanner toolset. The zero value is valid: the tools
// authenticate with Application Default Credentials and the model names the
// project, instance and database in every call.
type Config struct {
	// ClientOptions configure the connection to the Spanner API, for example
	// [option.WithAuthCredentialsFile], [option.WithTokenSource] or
	// [option.WithEndpoint]. Without credentials among them, the tools use
	// Application Default Credentials with the spanner.admin and spanner.data
	// scopes. The tools read a database's dialect through the database admin
	// API, so the credentials need spanner.databases.get as well as permission
	// to query the database.
	//
	// When the client certificate is on under the rule
	// [google.golang.org/adk/v2/auth/gcp.NewClient] documents, the client
	// presents it, and GOOGLE_API_USE_MTLS_ENDPOINT's default, auto, selects
	// Spanner's mTLS endpoint. The client then does not apply the deprecated
	// [option.ImpersonateCredentials]: the calls run as the base credentials,
	// with no error. Pass [option.WithTokenSource] with a token source from
	// [google.golang.org/api/impersonate.CredentialsTokenSource] instead. An
	// [option.WithHTTPClient] is the caller's to configure: the toolset adds
	// neither the certificate nor that endpoint to it. The same holds outside
	// the googleapis.com universe.
	ClientOptions []option.ClientOption

	// ExternalAccessTokenKey, when set, is the session state key holding the
	// OAuth access token each call authenticates with, for an application that
	// obtains the end user's token itself. A call fails, and the model is told
	// so, when the state has no non-empty string under the key. New rejects
	// [option.WithAPIKey], [option.WithTokenSource], [option.WithCredentials],
	// [option.WithAuthCredentials], [option.WithAuthCredentialsFile] and
	// [option.WithAuthCredentialsJSON] alongside it. It cannot see inside an
	// [option.WithHTTPClient]: such a client must not authenticate requests
	// itself, or its credentials replace the end user's.
	ExternalAccessTokenKey string
}
