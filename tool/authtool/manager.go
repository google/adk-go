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

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/authhandler"
	icredentialservice "google.golang.org/adk/v2/internal/credentialservice"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

// ErrInvalidConfig reports an auth config that is invalid, names an unsupported
// scheme, or failed OAuth2 metadata discovery.
var ErrInvalidConfig = errors.New("authtool: invalid auth config")

// CredentialManager orchestrates the credential lifecycle: it loads the
// credential a [toolauth.Config] describes, exchanges it for tokens,
// refreshes tokens that are about to expire, and saves the result in the
// runner's credential service.
//
// Create one with [NewCredentialManager]; the zero value is not usable. A
// CredentialManager is safe for concurrent use. Calls of
// [CredentialManager.GetAuthCredential] for the same app name, user ID and
// credential key run one at a time, across every CredentialManager of the
// process, so that concurrent callers sharing a live
// [google.golang.org/adk/v2/credentialservice.Service] (or sharing one
// invocation) redeem a code or request a token only once. Services backed by
// per-invocation state snapshots (such as session state) cannot observe
// updates written concurrently by another invocation.
type CredentialManager struct {
	cfg *toolauth.Config

	mu         sync.RWMutex // guards exchangers and resolved
	exchangers map[toolauth.CredentialType]CredentialExchanger
	resolved   *toolauth.Config
}

// NewCredentialManager creates a new manager for the credential cfg
// describes.
//
// It returns an error when cfg is nil or its AuthScheme has no Type, as the
// zero Scheme has none. The manager keeps cfg and never writes to it, so cfg
// can be shared by many tools and users; the caller must not change it
// afterwards. The manager starts with an [OAuth2CredentialExchanger]
// registered for OAuth2 and OpenID Connect credentials. Token expiry uses
// [platform.Now] on the call context.
func NewCredentialManager(cfg *toolauth.Config) (*CredentialManager, error) {
	if cfg == nil {
		return nil, errors.New("authtool: NewCredentialManager needs an auth config")
	}
	if cfg.AuthScheme.Type == "" {
		return nil, errors.New("authtool: NewCredentialManager needs an auth scheme with a type")
	}
	oauth2Exchanger := OAuth2CredentialExchanger{}
	return &CredentialManager{
		cfg: cfg,
		exchangers: map[toolauth.CredentialType]CredentialExchanger{
			toolauth.CredentialTypeOAuth2:        oauth2Exchanger,
			toolauth.CredentialTypeOpenIDConnect: oauth2Exchanger,
		},
	}, nil
}

// AuthConfig returns the manager's effective auth config: the config passed to
// [NewCredentialManager], or an immutable copy whose missing OAuth2 flow URLs
// have been populated by metadata discovery and whose CredentialKey is pinned
// to the pre-discovery key.
//
// It returns nil when m is nil or is a zero-value CredentialManager. The
// returned config is shared with the manager and read-only; the caller must
// not modify it or any value reachable from it. AuthConfig is safe for
// concurrent use.
func (m *CredentialManager) AuthConfig() *toolauth.Config {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	resolved := m.resolved
	m.mu.RUnlock()
	if resolved != nil {
		return resolved
	}
	return m.cfg
}

// RegisterCredentialExchanger registers an exchanger for a credential type on this instance.
//
// exchanger replaces the one registered for credType on m, and no other
// manager sees it. It may be called while other goroutines call
// [CredentialManager.GetAuthCredential]; calls that start after it returns
// use exchanger.
func (m *CredentialManager) RegisterCredentialExchanger(credType toolauth.CredentialType, exchanger CredentialExchanger) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.exchangers[credType] = exchanger
}

// GetAuthCredential loads, exchanges, and refreshes the credential.
//
// Check the credential before the error, as with io.Reader: when an exchange
// or a refresh fails on a credential that still works, GetAuthCredential
// returns that credential together with the error, so a caller that returns
// on any error drops a working credential. A nil credential with a nil error
// means the user has to authorize: call [CredentialManager.RequestCredential].
//
// ctx must be a tool's context. An API-key or HTTP credential is returned as
// a deep copy of the config's raw credential. Any other credential comes from
// the first of: the runner's credential service (ignoring a stored OAuth2 or
// OpenID Connect credential that still holds an unredeemed authorization code),
// the user's answer to an earlier request (which redeems an OAuth2
// authorization code), and, for the client-credentials grant,
// a copy of the raw credential. An exchanger registered for the credential's
// type then exchanges it; a credential that was not exchanged is refreshed when
// its token expires less than 60 seconds from now. On a client-credentials
// flow, an expired token without a refresh token or one whose refresh is
// rejected with invalid_grant re-exchanges a copy of the raw credential.
//
// When a refresh is rejected with invalid_grant and not recovered by a
// client-credentials re-exchange, a credential from the user's answer is
// discarded without saving or evicting, while a stored credential is evicted
// from the credential service (continuing if eviction fails) and replaced once
// by a distinct auth response from session state if one is present and carries
// a different refresh token. Any OAuth2 or OpenID Connect credential that still
// has an empty access token together with an authorization code or redirect URI
// (including after a non-canceled code-exchange or state-check failure when
// reading the auth response) is discarded without saving. A surviving
// credential that came from the user's answer, was exchanged, or was refreshed
// is saved in the credential service, through a copy of the config, so the
// config itself never holds a user's credential. Without a credential service,
// the load and the save are skipped.
//
// GetAuthCredential returns (nil, nil) when no usable credential is ready and
// the user has to authorize; the caller then calls
// [CredentialManager.RequestCredential]. When an OAuth2 scheme sets
// [toolauth.Scheme.IssuerURL] and omits required flow URLs, GetAuthCredential
// checks the credential service first and skips metadata discovery when a
// stored credential is already usable without exchange or refresh. Otherwise
// it discovers the missing endpoints from the issuer's well-known metadata on
// first lookup into an immutable copy whose CredentialKey stays pinned to the
// pre-discovery key, leaving the caller's config unchanged and caching the
// resolved copy on m. It returns (nil, err) when the config is invalid or
// names an unsupported scheme or credential (a custom scheme or a service
// account), when OAuth2 metadata discovery fails to find an accepted document
// or ctx is canceled during discovery, when ctx is canceled during token
// exchange or client-credentials re-exchange, when session state cannot be read
// or decoded, when an exchanger returns no credential, when the credential
// service fails on load or save, or when ctx ends while the call waits for
// another call for the same credential. It returns (cred, err) when a
// non-revoking exchange or refresh fails on a usable credential: cred is then
// the credential as it was before, unexchanged or stale.
func (m *CredentialManager) GetAuthCredential(ctx agent.Context) (*toolauth.Credential, error) {
	if !knownSchemeType(m.cfg.AuthScheme.Type) {
		return nil, fmt.Errorf("%w: custom auth scheme is not supported", ErrInvalidConfig)
	}
	key, err := m.cfg.Key()
	if err != nil {
		return nil, fmt.Errorf("authtool: credential key: %w", err)
	}
	// Held until the credential is saved, so a caller waiting for the same
	// credential loads what this one saved instead of exchanging again.
	unlock, err := lockCredential(ctx, credentialLockKey{ctx.AppName(), ctx.UserID(), key})
	if err != nil {
		return nil, fmt.Errorf("authtool: wait for credential: %w", err)
	}
	defer unlock()

	if err := m.validateConfig(); err != nil {
		return nil, err
	}
	if isReady(m.cfg.RawAuthCredential) {
		return m.cfg.RawAuthCredential.Clone(), nil
	}

	hasService := icredentialservice.FromContext(ctx) != nil
	var cred *toolauth.Credential
	if hasService {
		loaded, err := agent.LoadCredential(ctx, m.AuthConfig())
		if err != nil {
			return nil, fmt.Errorf("authtool: load credential: %w", err)
		}
		if !hasUnredeemedAuthCode(loaded) {
			cred = loaded
		}
		if m.canUseWithoutDiscovery(cred, platform.Now(ctx)) {
			return cred, nil
		}
	}

	cfg, err := m.discoverConfig(ctx, key)
	if err != nil {
		return nil, err
	}
	raw := cfg.RawAuthCredential
	fromAuthResponse := false
	if cred == nil {
		answered, err := m.loadAuthResponse(ctx, cfg, key)
		if err != nil {
			return nil, err
		}
		cred, fromAuthResponse = answered, answered != nil
	}
	if cred == nil {
		if raw == nil || !usesClientCredentials(&cfg.AuthScheme) {
			return nil, nil
		}
		cred = raw.Clone()
	}

	cred, exchanged, exchangeErr := m.exchange(ctx, cfg, cred)
	if cred == nil {
		return nil, exchangeErr
	}
	if exchangeErr != nil && ctx.Err() != nil {
		return nil, exchangeErr
	}
	var softErr error
	refreshed := false
	if !exchanged {
		revoked := cred
		var refreshErr error
		cred, refreshed, refreshErr = m.refreshCredential(ctx, cfg, cred)
		if refreshErr != nil && ctx.Err() != nil {
			return nil, refreshErr
		}
		if errors.Is(refreshErr, errCredentialRevoked) {
			if fromAuthResponse {
				return nil, nil
			}
			var fatalErr error
			cred, softErr, fatalErr = m.recoverFromRevocation(ctx, cfg, key, hasService, revoked)
			if fatalErr != nil || cred == nil {
				return nil, fatalErr
			}
			fromAuthResponse = true
		} else if cred == nil {
			return nil, refreshErr
		} else {
			softErr = errors.Join(exchangeErr, refreshErr)
		}
	} else {
		softErr = exchangeErr
	}
	if hasUnredeemedAuthCode(cred) {
		if ctx.Err() != nil {
			return nil, cmp.Or(softErr, ctx.Err())
		}
		return nil, nil
	}

	// A credential nobody exchanged, refreshed or answered is not worth
	// storing, so it is not saved.
	if hasService && (fromAuthResponse || exchanged || refreshed) {
		if err := m.save(ctx, cfg, cred); err != nil {
			return nil, err
		}
	}
	return cred, softErr
}

// loadAuthResponse loads and redeems the invocation's auth response. When
// reading the auth response fails without caller cancellation and session state
// still holds an unredeemed OAuth2 or OpenID Connect authorization code, it
// discards the code and returns (nil, nil) so the caller asks the user to
// authorize again.
func (m *CredentialManager) loadAuthResponse(ctx agent.Context, cfg *toolauth.Config, key string) (*toolauth.Credential, error) {
	answered, err := authhandler.GetAuthResponse(authhandler.WithClock(ctx, func() time.Time { return platform.Now(ctx) }), ctx.State(), cfg)
	if err == nil {
		return answered, nil
	}
	if ctx.Err() != nil {
		return nil, err
	}
	if stateHasUnredeemedAuthCode(ctx.State(), key) {
		return nil, nil
	}
	return nil, err
}

// refreshCredential refreshes cred when it is an expiring OAuth2 or OpenID
// Connect token. On a client-credentials flow, an expired token without a
// refresh token or one rejected with invalid_grant re-exchanges a copy of
// cfg.RawAuthCredential.
func (m *CredentialManager) refreshCredential(ctx agent.Context, cfg *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
	now := platform.Now(ctx)
	isClientCreds := cfg.RawAuthCredential != nil && usesClientCredentials(&cfg.AuthScheme)
	if isClientCreds &&
		(cred.AuthType == toolauth.CredentialTypeOAuth2 || cred.AuthType == toolauth.CredentialTypeOpenIDConnect) &&
		cred.OAuth2 != nil &&
		cred.OAuth2.RefreshToken == "" &&
		refreshNeeded(cred.OAuth2, now) {
		newCred, didExchange, exchangeErr := m.exchange(ctx, cfg, cfg.RawAuthCredential.Clone())
		if newCred == nil {
			return nil, false, exchangeErr
		}
		if ctx.Err() != nil {
			return nil, false, cmp.Or(exchangeErr, ctx.Err())
		}
		if didExchange {
			return newCred, true, exchangeErr
		}
		return cred, false, exchangeErr
	}

	refreshedCred, refreshed, refreshErr := refresh(ctx, &cfg.AuthScheme, cred, now)
	if !errors.Is(refreshErr, errCredentialRevoked) {
		return refreshedCred, refreshed, refreshErr
	}
	if isClientCreds {
		newCred, didExchange, exchangeErr := m.exchange(ctx, cfg, cfg.RawAuthCredential.Clone())
		if newCred == nil {
			return nil, false, exchangeErr
		}
		if ctx.Err() != nil {
			return nil, false, cmp.Or(exchangeErr, ctx.Err())
		}
		if didExchange {
			return newCred, true, exchangeErr
		}
	}
	return nil, false, errCredentialRevoked
}

// recoverFromRevocation evicts a revoked stored credential and tries once to
// replace it with a distinct auth response from session state.
func (m *CredentialManager) recoverFromRevocation(
	ctx agent.Context,
	cfg *toolauth.Config,
	key string,
	hasService bool,
	revoked *toolauth.Credential,
) (cred *toolauth.Credential, softErr, fatalErr error) {
	if hasService {
		// Ignore eviction errors so fallback or re-authorization proceeds even
		// if the credential service refuses deletion.
		_ = m.save(ctx, cfg, nil)
	}
	fallback, err := m.loadAuthResponse(ctx, cfg, key)
	if err != nil {
		return nil, nil, err
	}
	if fallback == nil || sameRevokedCredential(fallback, revoked) {
		return nil, nil, nil
	}
	cred, exchanged, exchangeErr := m.exchange(ctx, cfg, fallback)
	if cred == nil || (exchangeErr != nil && ctx.Err() != nil) {
		return nil, nil, cmp.Or(exchangeErr, ctx.Err())
	}
	var refreshErr error
	if !exchanged {
		cred, _, refreshErr = m.refreshCredential(ctx, cfg, cred)
		if refreshErr != nil && ctx.Err() != nil {
			return nil, nil, refreshErr
		}
		if errors.Is(refreshErr, errCredentialRevoked) {
			return nil, nil, nil
		}
		if cred == nil {
			return nil, nil, refreshErr
		}
	}
	return cred, errors.Join(exchangeErr, refreshErr), nil
}

// hasUnredeemedAuthCode reports whether cred is an OAuth2 or OpenID Connect
// credential holding an authorization code or redirect URI without an access
// token.
func hasUnredeemedAuthCode(cred *toolauth.Credential) bool {
	if cred == nil || cred.OAuth2 == nil {
		return false
	}
	if cred.AuthType != toolauth.CredentialTypeOAuth2 && cred.AuthType != toolauth.CredentialTypeOpenIDConnect {
		return false
	}
	o := cred.OAuth2
	return o.AccessToken == "" && (o.AuthCode != "" || o.AuthResponseURI != "")
}

// stateHasUnredeemedAuthCode reports whether the first credential stored under
// temp:<key> or <key> in state is an unredeemed OAuth2 or OpenID Connect
// authorization code. Read errors, decode errors, and bare token strings return
// false so callers preserve the underlying error.
func stateHasUnredeemedAuthCode(state session.State, key string) bool {
	if state == nil {
		return false
	}
	for _, k := range []string{session.KeyPrefixTemp + key, key} {
		v, err := state.Get(k)
		if errors.Is(err, session.ErrStateKeyNotExist) {
			continue
		}
		if err != nil {
			return false
		}
		switch v := v.(type) {
		case toolauth.Credential:
			return hasUnredeemedAuthCode(&v)
		case *toolauth.Credential:
			if v == nil {
				continue
			}
			return hasUnredeemedAuthCode(v)
		case map[string]any:
			b, err := json.Marshal(v)
			if err != nil {
				return false
			}
			var cred toolauth.Credential
			if err := json.Unmarshal(b, &cred); err != nil {
				return false
			}
			return hasUnredeemedAuthCode(&cred)
		case string:
			if v == "" {
				continue
			}
			return false
		}
	}
	return false
}

// sameRevokedCredential reports whether candidate carries the same non-empty
// OAuth2 refresh token as the revoked credential. Because refresh only runs
// when RefreshToken is non-empty, any value-equal credential also shares it.
func sameRevokedCredential(candidate, revoked *toolauth.Credential) bool {
	return candidate != nil && revoked != nil &&
		candidate.OAuth2 != nil && revoked.OAuth2 != nil &&
		revoked.OAuth2.RefreshToken != "" &&
		candidate.OAuth2.RefreshToken == revoked.OAuth2.RefreshToken
}

// exchange runs the exchanger registered for cred's type. It returns a nil
// credential, with the error to return, when the exchanger fails the call.
func (m *CredentialManager) exchange(ctx agent.Context, cfg *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
	m.mu.RLock()
	ex := m.exchangers[cred.AuthType]
	m.mu.RUnlock()
	if ex == nil {
		return cred, false, nil
	}
	out, exchanged, err := ex.Exchange(ctx, cfg, cred)
	if out == nil {
		if err == nil {
			err = fmt.Errorf("authtool: exchanger for %s returned no credential", cred.AuthType)
		}
		return nil, false, err
	}
	return out, exchanged, err
}

// save stores cred in the credential service under the key of cfg, the
// effective config.
func (m *CredentialManager) save(ctx agent.Context, cfg *toolauth.Config, cred *toolauth.Credential) error {
	if err := agent.SaveCredential(ctx, cfg, cred); err != nil {
		return fmt.Errorf("authtool: save credential: %w", err)
	}
	return nil
}

// RequestCredential records a request for the user to authenticate.
//
// It records the request on the response of the tool call ctx belongs to using
// [CredentialManager.AuthConfig] (carrying any discovered OAuth2 flow URLs and
// the pinned pre-discovery credential key). When an OAuth2 scheme sets
// toolauth.Scheme.IssuerURL and omits required flow URLs that no earlier call
// discovered, RequestCredential discovers them first, as
// [CredentialManager.GetAuthCredential] does. It returns an error when the
// config's key cannot be derived, when that discovery fails (wrapping
// [ErrInvalidConfig]) or ctx is canceled during it, or when ctx has no
// function call ID.
func (m *CredentialManager) RequestCredential(ctx agent.Context) error {
	key, err := m.cfg.Key()
	if err != nil {
		return fmt.Errorf("authtool: credential key: %w", err)
	}
	cfg, err := m.discoverConfig(ctx, key)
	if err != nil {
		return err
	}
	return authhandler.RecordAuthRequest(ctx.FunctionCallID(), ctx.Actions(), cfg)
}

func knownSchemeType(t toolauth.SchemeType) bool {
	switch t {
	case toolauth.SchemeTypeAPIKey, toolauth.SchemeTypeHTTP, toolauth.SchemeTypeOAuth2, toolauth.SchemeTypeOpenIDConnect:
		return true
	}
	return false
}

// validateConfig checks m.cfg statically before any credential lookup or
// network discovery. Invalid configs wrap [ErrInvalidConfig]; unsupported
// service-account credentials do not.
func (m *CredentialManager) validateConfig() error {
	scheme, raw := &m.cfg.AuthScheme, m.cfg.RawAuthCredential
	if raw == nil && (scheme.Type == toolauth.SchemeTypeOAuth2 || scheme.Type == toolauth.SchemeTypeOpenIDConnect) {
		return fmt.Errorf("%w: raw_auth_credential is required for auth_scheme type %s", ErrInvalidConfig, scheme.Type)
	}
	if raw != nil && raw.OAuth2 == nil &&
		(raw.AuthType == toolauth.CredentialTypeOAuth2 || raw.AuthType == toolauth.CredentialTypeOpenIDConnect) {
		return fmt.Errorf("%w: auth_config.raw_credential.oauth2 required for credential type %s", ErrInvalidConfig, raw.AuthType)
	}
	if missingOAuthInfo(scheme) && scheme.IssuerURL == "" {
		return fmt.Errorf("%w: OAuth scheme info is missing, and auto-discovery has failed to fill them in", ErrInvalidConfig)
	}
	if raw != nil && raw.AuthType == toolauth.CredentialTypeServiceAccount {
		return errors.New("service account is not supported")
	}
	return nil
}

// canUseWithoutDiscovery reports whether a stored credential is ready to
// return as is, needing neither an exchange nor a token refresh and therefore
// no OAuth2 metadata discovery.
func (m *CredentialManager) canUseWithoutDiscovery(cred *toolauth.Credential, now time.Time) bool {
	if cred == nil {
		return false
	}
	m.mu.RLock()
	ex := m.exchangers[cred.AuthType]
	m.mu.RUnlock()
	if ex != nil {
		if _, builtin := ex.(OAuth2CredentialExchanger); !builtin {
			return false
		}
		if cred.OAuth2 == nil || cred.OAuth2.AccessToken == "" {
			return false
		}
	}
	if cred.AuthType == toolauth.CredentialTypeOAuth2 || cred.AuthType == toolauth.CredentialTypeOpenIDConnect {
		if cred.OAuth2 == nil || refreshNeeded(cred.OAuth2, now) {
			return false
		}
	}
	return true
}

// discoverConfig returns the cached resolved config or discovers missing
// OAuth2 flow URLs from Scheme.IssuerURL into an immutable copy cached on m.
// Discovery failures wrap [ErrInvalidConfig]; parent context cancellation does
// not.
func (m *CredentialManager) discoverConfig(ctx agent.Context, key string) (*toolauth.Config, error) {
	m.mu.RLock()
	resolved := m.resolved
	m.mu.RUnlock()
	if resolved != nil {
		return resolved, nil
	}
	scheme := &m.cfg.AuthScheme
	if !missingOAuthInfo(scheme) {
		return m.cfg, nil
	}
	meta, err := authhandler.DiscoverAuthServerMetadata(ctx, scheme.IssuerURL)
	if err != nil {
		if errors.Is(err, authhandler.ErrDiscoveryFailed) {
			return nil, fmt.Errorf("%w: OAuth scheme info is missing, and auto-discovery has failed to fill them in", ErrInvalidConfig)
		}
		return nil, err
	}
	candidate := authhandler.WithDiscoveredEndpoints(m.cfg, key, meta)
	m.mu.Lock()
	if m.resolved == nil {
		m.resolved = candidate
	}
	cfg := m.resolved
	m.mu.Unlock()
	return cfg, nil
}

// missingOAuthInfo reports whether an OAuth2 scheme's flow lacks a URL it
// needs: the authorization URL of an implicit flow, the token URL of a
// password or client-credentials flow, or either URL of an authorization-code
// flow.
func missingOAuthInfo(s *toolauth.Scheme) bool {
	f := s.Flows
	if s.Type != toolauth.SchemeTypeOAuth2 || f == nil {
		return false
	}
	return f.Implicit != nil && f.Implicit.AuthorizationURL == "" ||
		f.Password != nil && f.Password.TokenURL == "" ||
		f.ClientCredentials != nil && f.ClientCredentials.TokenURL == "" ||
		f.AuthorizationCode != nil && (f.AuthorizationCode.AuthorizationURL == "" || f.AuthorizationCode.TokenURL == "")
}

// isReady reports whether raw is used as it is, with no exchange or refresh.
func isReady(raw *toolauth.Credential) bool {
	return raw != nil && (raw.AuthType == toolauth.CredentialTypeAPIKey || raw.AuthType == toolauth.CredentialTypeHTTP)
}

// usesClientCredentials reports whether s is redeemed with the
// client-credentials grant: an OAuth2 scheme with a client-credentials flow,
// or an OpenID Connect scheme whose GrantTypesSupported lists that grant.
func usesClientCredentials(s *toolauth.Scheme) bool {
	switch s.Type {
	case toolauth.SchemeTypeOAuth2:
		return s.Flows != nil && s.Flows.ClientCredentials != nil
	case toolauth.SchemeTypeOpenIDConnect:
		return slices.Contains(s.GrantTypesSupported, string(toolauth.OAuthGrantTypeClientCredentials))
	case toolauth.SchemeTypeAPIKey, toolauth.SchemeTypeHTTP:
		return false
	}
	return false
}
