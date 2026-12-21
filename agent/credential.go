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

package agent

import (
	"errors"

	"google.golang.org/adk/v2/internal/adkcontext"
	icredentialservice "google.golang.org/adk/v2/internal/credentialservice"
	"google.golang.org/adk/v2/tool/toolauth"
)

var (
	errNoCredentialService = errors.New("credential service is not initialized")
	errNilCredentialConfig = errors.New("credential auth config is nil")
)

// LoadCredential loads a credential from the credential service of ctx's
// invocation, the one its runner was configured with (runner.Config's
// CredentialService). It passes the service the invocation's app name and
// user ID and config, so a tool or callback reads only the credentials of its
// own app and user. It returns a nil credential and a nil error when the
// service holds no credential under config's key.
//
// It returns the error "credential service is not initialized", without
// reading config, when the invocation has no credential service; that check
// comes before the check of config. A nil config is an error. Otherwise it
// returns the credential and the error of the service's LoadCredential
// unchanged.
func LoadCredential(ctx Context, config *toolauth.Config) (*toolauth.Credential, error) {
	svc := icredentialservice.FromContext(ctx)
	if svc == nil {
		return nil, errNoCredentialService
	}
	if config == nil {
		return nil, errNilCredentialConfig
	}
	return svc.LoadCredential(credentialContext{ctx}, ctx.AppName(), ctx.UserID(), config)
}

// credentialContext is the context a credential service receives from
// LoadCredential and SaveCredential: the caller's Context, which also answers
// adkcontext.StateKey with the caller's session state, so a service that
// derives a context from it to pass on still reaches that state.
type credentialContext struct{ Context }

func (c credentialContext) Value(key any) any {
	if key == adkcontext.StateKey {
		return c.State()
	}
	return c.Context.Value(key)
}

// SaveCredential saves cred to the credential service of ctx's invocation,
// the one its runner was configured with (runner.Config's CredentialService),
// under the invocation's app name and user ID and config's key. It replaces
// any credential saved under that key; a nil cred erases it, so a later
// [LoadCredential] with the same key returns none. SaveCredential never
// changes config and ignores its ExchangedAuthCredential, so one config can
// serve every call and user at once.
//
// It returns the error "credential service is not initialized", without
// reading config, when the invocation has no credential service; that check
// comes before the check of config. A nil config is an error. Otherwise it
// returns the error of the service's SaveCredential unchanged.
func SaveCredential(ctx Context, config *toolauth.Config, cred *toolauth.Credential) error {
	svc := icredentialservice.FromContext(ctx)
	if svc == nil {
		return errNoCredentialService
	}
	if config == nil {
		return errNilCredentialConfig
	}
	withCred := *config
	withCred.ExchangedAuthCredential = cred
	return svc.SaveCredential(credentialContext{ctx}, ctx.AppName(), ctx.UserID(), &withCred)
}

// ResolvedCredential returns the credential toolset authentication resolved
// under key in ctx's run, or nil when it resolved none. A toolset whose
// AuthConfig method (tool.AuthenticatedToolset) returned a config reads its
// credential here, under that config's key ([toolauth.Config.Key]), when it
// lists or runs its tools. Every context of the run sees the same
// credentials: the one a toolset lists its tools with, a tool's context and a
// callback's context, also those of another agent the run transfers to. A run
// a tool starts, such as an agenttool sub-agent, has its own.
//
// It returns nil when ctx does not belong to a run of a runner.Runner. The
// returned credential is a copy the caller may change. It is safe for
// concurrent use.
func ResolvedCredential(ctx ReadonlyContext, key string) *toolauth.Credential {
	return icredentialservice.ResolvedFrom(ctx).Get(key)
}
