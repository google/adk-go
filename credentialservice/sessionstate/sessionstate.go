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

package sessionstate

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"google.golang.org/adk/v2/credentialservice"
	"google.golang.org/adk/v2/internal/adkcontext"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

// New returns a [credentialservice.Service] that keeps credentials in the
// session state of the invocation that saves and loads them, under the key of
// the auth config ([toolauth.Config.Key]). Nothing outlives the session
// except through the session service that stores the state. A key derived
// from the auth config (the default) belongs to one session, so credentials
// of different sessions never meet, and one session holds one credential per
// key.
//
// An explicit [toolauth.Config.CredentialKey] must stay within the session:
// keys prefixed with "temp:" are discarded after the invocation, while keys
// prefixed with "app:" or "user:" are rejected. App-scoped state can be
// overwritten across users by client-supplied state deltas, and user-scoped
// session state is read from per-invocation snapshots that cannot serialize
// concurrent token refreshes across sessions. Use [credentialservice.InMemoryService]
// or a dedicated user-scoped [credentialservice.Service] to share credentials
// across sessions.
//
// The session state may be readable by anything that can read the session
// (for example the session-read endpoints of a server), so use this service
// only where that is acceptable. The OAuth2 client secret of the agent is
// never written: SaveCredential strips it, and LoadCredential puts back the
// one the auth config carries in RawAuthCredential. The end user's access,
// refresh and ID tokens are written in clear text; that is what the service
// is for.
//
// The service reaches the session state through the context its methods
// receive: the context agent.LoadCredential and agent.SaveCredential pass in
// every run, or a context derived from it, such as one a service wrapping
// this one adds a deadline or a trace span to. So use the service through
// them, from a tool or a callback of a run. Both methods ignore appName and
// userID: the session already belongs to one app and one user.
//
// SaveCredential writes a copy of config.ExchangedAuthCredential without its
// OAuth2 client secret, replacing the value under the key. The caller's
// credential keeps its secret. When config has no exchanged credential it
// writes nil under the key; a later load returns none. The key stays in the
// state with a nil value, because [session.State] cannot delete a key.
//
// LoadCredential reads the value under the key and returns a copy of the
// credential it holds, with the client secret of config.RawAuthCredential
// put back when both have an OAuth2 part; only the secret is put back, so a
// stored client ID that differs from the configured one stays. Nothing, a nil
// value, or a value that is not a credential (a string, a number) gives no
// credential and no error. A JSON object, the form in which a database
// session service returns a stored credential, is read as a credential, and
// an object that is not a valid credential is an error. Changing the
// returned credential changes nothing in the state.
//
// Both methods return an error when config is nil, when config.Key fails, when
// the key uses an "app:" or "user:" prefix, or when ctx carries no session
// state: it is neither the context agent.LoadCredential and
// agent.SaveCredential pass nor derived from it, and has no State method that
// returns a non-nil [session.State]. An error of
// the state read other than [session.ErrStateKeyNotExist], and an error of
// the state write, is returned wrapped, so [errors.Is] finds its cause. A
// state validator that refuses the write (a workflow node whose state schema
// does not allow the key) leaves nothing written. Any other failed write,
// including one through a context that has no session behind its state, may
// leave the stored copy, which has no client secret, in the call's state
// delta, so treat the error as a failed step of the run.
//
// The returned service has no state of its own and is safe for concurrent
// use. The state it writes to belongs to one call at a time, as the State
// method of agent.Context documents, so a context must not be shared between
// goroutines.
func New() credentialservice.Service {
	return sessionStateService{}
}

// stateProvider is the part of agent.Context the service needs. It is
// declared here because package agent imports package credentialservice.
type stateProvider interface {
	State() session.State
}

type sessionStateService struct{}

var errNilConfig = errors.New("credentialservice: auth config is nil")

func (sessionStateService) LoadCredential(ctx context.Context, appName, userID string, config *toolauth.Config) (*toolauth.Credential, error) {
	key, err := credentialKey(config)
	if err != nil {
		return nil, err
	}
	st, err := stateOf(ctx)
	if err != nil {
		return nil, err
	}
	v, err := st.Get(key)
	if errors.Is(err, session.ErrStateKeyNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("credentialservice: read credential from session state: %w", err)
	}
	cred, err := readStored(v)
	if err != nil || cred == nil {
		return nil, err
	}
	withConfiguredClientSecret(cred, config.RawAuthCredential)
	return cred, nil
}

func (sessionStateService) SaveCredential(ctx context.Context, appName, userID string, config *toolauth.Config) error {
	key, err := credentialKey(config)
	if err != nil {
		return err
	}
	st, err := stateOf(ctx)
	if err != nil {
		return err
	}
	if err := st.Set(key, withoutClientSecret(config.ExchangedAuthCredential)); err != nil {
		return fmt.Errorf("credentialservice: save credential to session state: %w", err)
	}
	return nil
}

func credentialKey(config *toolauth.Config) (string, error) {
	if config == nil {
		return "", errNilConfig
	}
	key, err := config.Key()
	if err != nil {
		return "", fmt.Errorf("credentialservice: %w", err)
	}
	if strings.HasPrefix(key, session.KeyPrefixApp) || strings.HasPrefix(key, session.KeyPrefixUser) {
		return "", fmt.Errorf("credentialservice: session state credential key %q must not use %q or %q prefix", key, session.KeyPrefixApp, session.KeyPrefixUser)
	}
	return key, nil
}

// stateOf returns the session state that ctx carries: its State method's, else
// the state under adkcontext.StateKey, which a context derived from the one
// agent.LoadCredential or agent.SaveCredential passed still holds.
func stateOf(ctx context.Context) (session.State, error) {
	if p, ok := ctx.(stateProvider); ok {
		if st := p.State(); st != nil {
			return st, nil
		}
	}
	if st, ok := ctx.Value(adkcontext.StateKey).(session.State); ok && st != nil {
		return st, nil
	}
	return nil, fmt.Errorf("credentialservice: session state service: context %T has no session state; call it through agent.LoadCredential or agent.SaveCredential", ctx)
}

// withoutClientSecret returns the value to store for c: a copy of c whose
// OAuth2 client secret is empty, or an untyped nil when c is nil, so that a
// load reads the key as holding nothing. The copy is a value, not a pointer,
// the form other writers of credentials in session state use.
func withoutClientSecret(c *toolauth.Credential) any {
	if c == nil {
		return nil
	}
	out := c.Clone()
	if out.OAuth2 != nil {
		out.OAuth2.ClientSecret = ""
	}
	return *out
}

// readStored returns a copy of the credential that the state value v holds,
// which the caller may change, or nil when v holds none. A JSON object is
// decoded as a credential, and an object that is not one is an error.
func readStored(v any) (*toolauth.Credential, error) {
	switch v := v.(type) {
	case toolauth.Credential:
		// The value shares its OAuth2 part and other pointers with the state.
		return v.Clone(), nil
	case *toolauth.Credential:
		return v.Clone(), nil
	case map[string]any:
		if v == nil {
			return nil, nil
		}
		data, err := json.Marshal(v)
		if err != nil {
			return nil, fmt.Errorf("credentialservice: the value under the credential key is not a valid credential: %w", err)
		}
		var c toolauth.Credential
		if err := json.Unmarshal(data, &c); err != nil {
			return nil, fmt.Errorf("credentialservice: the value under the credential key is not a valid credential: %w", err)
		}
		return &c, nil
	default:
		return nil, nil
	}
}

// withConfiguredClientSecret puts the OAuth2 client secret of raw into c when
// both have an OAuth2 part. It changes only the secret.
func withConfiguredClientSecret(c, raw *toolauth.Credential) {
	if c.OAuth2 == nil || raw == nil || raw.OAuth2 == nil {
		return
	}
	c.OAuth2.ClientSecret = raw.OAuth2.ClientSecret
}
