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

package openapitoolset

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"cloud.google.com/go/auth/credentials"
	"cloud.google.com/go/auth/credentials/idtoken"
	"golang.org/x/oauth2"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/auth"
	"google.golang.org/adk/v2/exp/authflow"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

// authPrefix starts the argument name of the parameter that carries the
// credential, so it cannot collide with a declared parameter.
const authPrefix = "_auth_prefix_vaf_"

// pendingMessage is the text the model reads while the user is asked for a
// credential.
const pendingMessage = "Needs your authorization to access your data."

// toolAuthHandler finds the credential one call of a tool sends: the
// credential stored in session state under the derived key, otherwise the
// configured credential when it is ready to use, otherwise the user's answer
// to an earlier credential request, otherwise a new credential request. It
// also runs the bookkeeping of the recovery from a 401 response.
type toolAuthHandler struct {
	scheme  *toolauth.Scheme
	rawCred *toolauth.Credential
	credKey string
	// saCache keeps exchanged service-account tokens. When nil, every call
	// exchanges the service account again.
	saCache *serviceAccountCache
}

// authHandler returns the handler for one call of t. t must be valid.
func (t *RESTAPITool) authHandler() toolAuthHandler {
	return toolAuthHandler{scheme: t.authScheme, rawCred: t.authCredential, credKey: t.credKey, saCache: t.saCache}
}

// authPrepResult is the outcome of [toolAuthHandler.prepare]. When pending is
// true, the user has been asked for a credential and nothing is sent.
type authPrepResult struct {
	pending    bool
	scheme     *toolauth.Scheme
	credential *toolauth.Credential
}

// prepare returns the credential to send. ctx may be nil when the tool needs
// no scheme or its configured credential needs no answer from the user; then
// no session state is read or written.
//
// With a context, the credential stored under the derived key comes first
// and is refreshed when it has expired. Without one, the configured
// credential is used, the client's answer to a credential request is stored
// under the derived key, and a new request is made when there is no answer.
// Configuration errors wrap ErrMissingAuthCredential and are never turned into
// a result for the model; a corrupt stored value wraps ErrInvalidAuthConfig.
func (h *toolAuthHandler) prepare(ctx agent.Context) (authPrepResult, error) {
	if h.scheme == nil {
		return authPrepResult{}, nil
	}
	var storeKey string
	if ctx != nil {
		var err error
		if storeKey, err = derivedStoreKey(h.scheme, h.rawCred); err != nil {
			return authPrepResult{}, err
		}
		stored, err := h.getStoredCredential(ctx, storeKey)
		if err != nil {
			return authPrepResult{}, err
		}
		if stored != nil {
			// A stored credential is refreshed here only: refreshing it again
			// below would repeat a failed token request.
			if stored, _, err = h.refreshAndStore(ctx, storeKey, stored, false); err != nil {
				return authPrepResult{}, err
			}
			return h.finish(ctx, stored, false)
		}
		answer, err := h.answerAfterReauth(ctx, storeKey)
		if err != nil {
			return authPrepResult{}, err
		}
		if answer != nil {
			return h.finish(ctx, answer, true)
		}
	}
	cred := cloneAuthCredential(h.rawCred)
	if !needsAuthResponse(cred) {
		return h.finish(ctx, cred, true)
	}
	if ctx == nil {
		return authPrepResult{}, fmt.Errorf("%w: a tool context is needed to read or request the credential", ErrMissingAuthCredential)
	}
	resp, err := authflow.GetAuthResponse(ctx, h.authConfig())
	if err != nil {
		return authPrepResult{}, fmt.Errorf("openapitoolset: read auth response: %w", err)
	}
	if resp != nil {
		if err := h.storeCredential(ctx, storeKey, resp); err != nil {
			return authPrepResult{}, err
		}
		return h.finish(ctx, resp, true)
	}
	if err := h.checkRequestable(); err != nil {
		return authPrepResult{}, err
	}
	if err := authflow.RequestCredential(ctx, h.authConfig()); err != nil {
		return authPrepResult{}, fmt.Errorf("openapitoolset: request credential: %w", err)
	}
	return authPrepResult{pending: true}, nil
}

// answerAfterReauth returns the client's answer, stored under storeKey, when
// the user was asked to re-authorize this credential after a 401 and has
// answered. It returns nil otherwise, so that a configured access token is
// sent only while no re-authorization is outstanding.
func (h *toolAuthHandler) answerAfterReauth(ctx agent.Context, storeKey string) (*toolauth.Credential, error) {
	requests, err := budgetCount(ctx, reauthBudgetKey(storeKey))
	if err != nil || requests <= 0 {
		return nil, err
	}
	resp, err := authflow.GetAuthResponse(ctx, h.authConfig())
	if err != nil {
		return nil, fmt.Errorf("openapitoolset: read auth response: %w", err)
	}
	if resp == nil {
		return nil, nil
	}
	if err := h.storeCredential(ctx, storeKey, resp); err != nil {
		return nil, err
	}
	return resp, nil
}

// finish turns cred into the credential the request carries: a service
// account is exchanged for a bearer token, and, when refreshConfigured is
// set, an expired OAuth2 access token is refreshed on every call, without
// being stored.
func (h *toolAuthHandler) finish(ctx agent.Context, cred *toolauth.Credential, refreshConfigured bool) (authPrepResult, error) {
	switch {
	case cred.AuthType == toolauth.CredentialTypeServiceAccount:
		exchanged, err := h.exchangeServiceAccount(ctx, cred)
		if err != nil {
			return authPrepResult{}, err
		}
		cred = exchanged
	case refreshConfigured && h.refreshesOnExchange(cred):
		refreshed, _, err := h.refreshOAuth2(ctx, cred, false)
		if err != nil {
			return authPrepResult{}, err
		}
		cred = refreshed
	}
	return authPrepResult{scheme: h.scheme, credential: cred}, nil
}

// refreshesOnExchange reports whether cred is an OAuth2 or OpenID Connect
// credential with an access token under a scheme of the same kind, the only
// credential finish refreshes.
func (h *toolAuthHandler) refreshesOnExchange(cred *toolauth.Credential) bool {
	if h.scheme.Type != toolauth.SchemeTypeOAuth2 && h.scheme.Type != toolauth.SchemeTypeOpenIDConnect {
		return false
	}
	if cred.AuthType != toolauth.CredentialTypeOAuth2 && cred.AuthType != toolauth.CredentialTypeOpenIDConnect {
		return false
	}
	return cred.HTTP == nil && cred.OAuth2 != nil && cred.OAuth2.AccessToken != ""
}

// authConfig returns the config a credential request and its answer are
// keyed by.
func (h *toolAuthHandler) authConfig() *toolauth.Config {
	return &toolauth.Config{AuthScheme: *cloneAuthScheme(h.scheme), RawAuthCredential: cloneAuthCredential(h.rawCred), CredentialKey: h.credKey}
}

// needsAuthResponse reports whether cred cannot be sent as it is: there is
// none, or it is an OAuth2 or OpenID Connect client without an access token.
func needsAuthResponse(cred *toolauth.Credential) bool {
	if cred == nil {
		return true
	}
	if cred.AuthType != toolauth.CredentialTypeOAuth2 && cred.AuthType != toolauth.CredentialTypeOpenIDConnect {
		return false
	}
	return cred.OAuth2 == nil || cred.OAuth2.AccessToken == ""
}

// The texts of the errors for an OAuth2 or OpenID Connect scheme
// whose configured credential cannot start a sign-in.
const (
	emptyOAuth2CredentialHint = ".Please create AuthCredential using OAuth2Auth."
	missingClientIDText       = "OAuth2 credentials client_id is missing."
)

// checkRequestable reports why the user cannot be asked for an OAuth2 or
// OpenID Connect credential: the configured credential lacks the client.
func (h *toolAuthHandler) checkRequestable() error {
	if h.scheme.Type != toolauth.SchemeTypeOAuth2 && h.scheme.Type != toolauth.SchemeTypeOpenIDConnect {
		return nil
	}
	if h.rawCred == nil || h.rawCred.OAuth2 == nil {
		return fmt.Errorf("%w: auth_credential is empty for scheme %s%s", ErrMissingAuthCredential, h.scheme.Type, emptyOAuth2CredentialHint)
	}
	if h.rawCred.OAuth2.ClientID == "" {
		return fmt.Errorf("%w: %s", ErrMissingAuthCredential, missingClientIDText)
	}
	return nil
}

// credentialToParam returns the parameter that carries cred under scheme and
// its value. It returns a nil parameter when there is nothing to send. Errors
// wrap ErrInvalidAuthConfig and never quote a secret.
//
// An OAuth2 or OpenID Connect credential under a scheme of another type is an
// error.
func credentialToParam(scheme *toolauth.Scheme, cred *toolauth.Credential) (*apiParam, string, error) {
	if scheme == nil || cred == nil {
		return nil, "", nil
	}
	switch {
	case scheme.Type == toolauth.SchemeTypeAPIKey && cred.APIKey != "":
		switch scheme.In {
		case "header", "query", "cookie":
		default:
			return nil, "", fmt.Errorf("%w: invalid API key location %q", ErrInvalidAuthConfig, scheme.In)
		}
		return &apiParam{originalName: scheme.Name, location: scheme.In, pyName: authPrefix + scheme.Name}, cred.APIKey, nil
	case cred.AuthType == toolauth.CredentialTypeHTTP:
		return httpCredentialParam(cred.HTTP)
	case scheme.Type == toolauth.SchemeTypeOAuth2 || scheme.Type == toolauth.SchemeTypeOpenIDConnect:
		token := ""
		if cred.OAuth2 != nil {
			token = cred.OAuth2.AccessToken
		}
		if token == "" && cred.HTTP != nil {
			token = cred.HTTP.Credentials.Token
		}
		if token == "" {
			return nil, "", nil
		}
		return authorizationParam(), "Bearer " + token, nil
	default:
		return nil, "", fmt.Errorf("%w: credential of type %q cannot be used with security scheme of type %q", ErrInvalidAuthConfig, cred.AuthType, scheme.Type)
	}
}

func httpCredentialParam(h *toolauth.HTTPAuth) (*apiParam, string, error) {
	if h == nil {
		return nil, "", fmt.Errorf("%w: invalid HTTP auth credentials", ErrInvalidAuthConfig)
	}
	c := h.Credentials
	if c.Token != "" {
		return authorizationParam(), "Bearer " + c.Token, nil
	}
	if !strings.EqualFold(h.Scheme, "basic") || (c.Username == "" && c.Password == "") {
		return nil, "", fmt.Errorf("%w: invalid HTTP auth credentials", ErrInvalidAuthConfig)
	}
	if strings.Contains(c.Username, ":") {
		return nil, "", fmt.Errorf("%w: invalid HTTP auth credentials: username cannot contain colons", ErrInvalidAuthConfig)
	}
	return authorizationParam(), "Basic " + base64.StdEncoding.EncodeToString([]byte(c.Username+":"+c.Password)), nil
}

func authorizationParam() *apiParam {
	return &apiParam{originalName: "Authorization", location: "header", pyName: authPrefix + "Authorization"}
}

// storeKeySuffix ends the session-state key of a stored credential.
const storeKeySuffix = "_existing_exchanged_credential"

// derivedStoreKey returns the session-state key under which the credential a
// tool obtains for scheme and rawCred is kept across invocations: the derived
// part of [toolauth.Config.Key] without its "adk_" prefix, followed by
// "_existing_exchanged_credential". Neither a CredentialKey nor a
// credential_key in an Extra map changes it.
func derivedStoreKey(scheme *toolauth.Scheme, rawCred *toolauth.Credential) (string, error) {
	s := *scheme
	s.Extra = nil
	var c *toolauth.Credential
	if rawCred != nil {
		cp := *rawCred
		cp.Extra = nil
		c = &cp
	}
	key, err := (&toolauth.Config{AuthScheme: s, RawAuthCredential: c}).Key()
	if err != nil {
		return "", fmt.Errorf("%w: %w", ErrInvalidAuthConfig, err)
	}
	return strings.TrimPrefix(key, "adk_") + storeKeySuffix, nil
}

// getStoredCredential returns a copy of the credential stored under storeKey,
// with the configured client secret put back, or nil when there is none. A
// missing key, nil, a zero credential, an empty map and an empty string all
// read as none. Any other value that is not a credential with a known
// AuthType is an error wrapping ErrInvalidAuthConfig that does not quote the
// value.
func (h *toolAuthHandler) getStoredCredential(ctx agent.Context, storeKey string) (*toolauth.Credential, error) {
	v, err := ctx.State().Get(storeKey)
	if errors.Is(err, session.ErrStateKeyNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("openapitoolset: read stored credential: %w", err)
	}
	cred, err := decodeStoredCredential(v)
	if err != nil || cred == nil {
		return nil, err
	}
	if !knownCredentialType(cred.AuthType) {
		return nil, fmt.Errorf("%w: the credential stored in session state has no valid authType", ErrInvalidAuthConfig)
	}
	if cred.OAuth2 != nil && h.rawCred != nil && h.rawCred.OAuth2 != nil && h.rawCred.OAuth2.ClientSecret != "" {
		cred.OAuth2.ClientSecret = h.rawCred.OAuth2.ClientSecret
	}
	return cred, nil
}

// decodeStoredCredential returns a copy of the credential v holds, or nil
// when v reads as no credential.
func decodeStoredCredential(v any) (*toolauth.Credential, error) {
	switch v := v.(type) {
	case nil:
		return nil, nil
	case toolauth.Credential:
		if isZeroCredential(&v) {
			return nil, nil
		}
		return cloneAuthCredential(&v), nil
	case *toolauth.Credential:
		if isZeroCredential(v) {
			return nil, nil
		}
		return cloneAuthCredential(v), nil
	case map[string]any:
		if len(v) == 0 {
			return nil, nil
		}
		b, err := json.Marshal(v)
		if err != nil {
			return nil, fmt.Errorf("%w: the credential stored in session state cannot be encoded", ErrInvalidAuthConfig)
		}
		var cred toolauth.Credential
		if err := json.Unmarshal(b, &cred); err != nil {
			return nil, fmt.Errorf("%w: the credential stored in session state does not decode", ErrInvalidAuthConfig)
		}
		return &cred, nil
	case string:
		if v == "" {
			return nil, nil
		}
	}
	return nil, fmt.Errorf("%w: session state holds a %T where a credential is stored", ErrInvalidAuthConfig, v)
}

// isZeroCredential reports whether c is nil or has no field set.
func isZeroCredential(c *toolauth.Credential) bool {
	return c == nil || (c.AuthType == "" && c.ResourceRef == "" && c.APIKey == "" && c.HTTP == nil &&
		c.ServiceAccount == nil && c.OAuth2 == nil && len(c.Extra) == 0)
}

func knownCredentialType(t toolauth.CredentialType) bool {
	switch t {
	case toolauth.CredentialTypeAPIKey, toolauth.CredentialTypeHTTP, toolauth.CredentialTypeOAuth2,
		toolauth.CredentialTypeOpenIDConnect, toolauth.CredentialTypeServiceAccount:
		return true
	}
	return false
}

// storeCredential writes cred under storeKey as a toolauth.Credential value
// without the OAuth2 client secret, since session state is readable by more
// than the tool. An error from the state is returned wrapped.
func (h *toolAuthHandler) storeCredential(ctx agent.Context, storeKey string, cred *toolauth.Credential) error {
	v := *cloneAuthCredential(cred)
	if v.OAuth2 != nil {
		v.OAuth2.ClientSecret = ""
	}
	if err := ctx.State().Set(storeKey, v); err != nil {
		return fmt.Errorf("openapitoolset: store credential: %w", err)
	}
	return nil
}

// removeCredential evicts the credential stored under storeKey by setting it
// to nil, which every session store can carry in a state delta. A key that is
// not set is left alone, so eviction never creates an entry.
func (h *toolAuthHandler) removeCredential(ctx agent.Context, storeKey string) error {
	_, err := ctx.State().Get(storeKey)
	if errors.Is(err, session.ErrStateKeyNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("openapitoolset: read stored credential: %w", err)
	}
	if err := ctx.State().Set(storeKey, nil); err != nil {
		return fmt.Errorf("openapitoolset: evict stored credential: %w", err)
	}
	return nil
}

// expiryLeeway is how long before its expiry an access token counts as
// expired.
const expiryLeeway = 60 * time.Second

// isTokenExpired reports whether o's access token expires within
// expiryLeeway of now. ExpiresIn counts from now in whole seconds; with
// neither ExpiresAt nor ExpiresIn the token never expires.
func isTokenExpired(o *toolauth.OAuth2Auth, now time.Time) bool {
	expiresAt := o.ExpiresAt
	if expiresAt == 0 {
		if o.ExpiresIn == 0 {
			return false
		}
		expiresAt = now.Unix() + o.ExpiresIn
	}
	return time.Unix(expiresAt, 0).Add(-expiryLeeway).Before(now)
}

// refreshOutcome says which tokens a refresh changed. Both are false when no
// token request was made or it failed.
type refreshOutcome struct {
	newAccessToken      bool
	rotatedRefreshToken bool
}

// refreshAndStore refreshes cred like [toolAuthHandler.refreshOAuth2] and
// writes the result under storeKey when either token changed. An error from
// writing the state is returned, never treated as a failed refresh.
func (h *toolAuthHandler) refreshAndStore(ctx agent.Context, storeKey string, cred *toolauth.Credential, forceExpiry bool) (*toolauth.Credential, refreshOutcome, error) {
	refreshed, outcome, err := h.refreshOAuth2(ctx, cred, forceExpiry)
	if err != nil {
		return nil, refreshOutcome{}, err
	}
	if outcome.newAccessToken || outcome.rotatedRefreshToken {
		if err := h.storeCredential(ctx, storeKey, refreshed); err != nil {
			return nil, refreshOutcome{}, err
		}
	}
	return refreshed, outcome, nil
}

// refreshOAuth2 makes one refresh-token request for cred when it holds a
// refresh token and its access token has expired, or always when forceExpiry
// is set. It returns a copy holding the new tokens, keeping the submitted
// refresh token when the provider sends none.
//
// Any failure of the request (a refusal, a non-JSON answer, a transport error
// or the 10 s bound) and a scheme or credential that cannot make one return
// cred unchanged with a zero outcome, so the stale token is sent. Only the
// end of ctx is an error. ctx may be nil.
func (h *toolAuthHandler) refreshOAuth2(ctx context.Context, cred *toolauth.Credential, forceExpiry bool) (*toolauth.Credential, refreshOutcome, error) {
	o := cred.OAuth2
	if o == nil || o.RefreshToken == "" {
		return cred, refreshOutcome{}, nil
	}
	if !forceExpiry && !isTokenExpired(o, platform.Now(ctx)) {
		return cred, refreshOutcome{}, nil
	}
	conf, err := oauthTokenConfig(h.scheme, o)
	if err != nil {
		return cred, refreshOutcome{}, nil
	}
	parent := ctx
	if parent == nil {
		parent = context.Background()
	}
	rctx, cancel := context.WithTimeout(parent, oauthTokenRequestTimeout)
	defer cancel()
	tok, err := conf.TokenSource(rctx, &oauth2.Token{RefreshToken: o.RefreshToken}).Token()
	if err != nil {
		if ctx != nil && ctx.Err() != nil {
			return nil, refreshOutcome{}, fmt.Errorf("openapitoolset: refresh token: %w", ctx.Err())
		}
		return cred, refreshOutcome{}, nil
	}
	// x/oauth2 keeps the submitted refresh token when the provider sends none.
	refreshed := credentialWithTokens(cred, tok)
	outcome := refreshOutcome{
		newAccessToken:      refreshed.OAuth2.AccessToken != o.AccessToken,
		rotatedRefreshToken: refreshed.OAuth2.RefreshToken != o.RefreshToken,
	}
	if !outcome.newAccessToken && !outcome.rotatedRefreshToken {
		return cred, refreshOutcome{}, nil
	}
	return refreshed, outcome, nil
}

const oauthTokenRequestTimeout = 10 * time.Second

func oauthTokenConfig(scheme *toolauth.Scheme, o *toolauth.OAuth2Auth) (*oauth2.Config, error) {
	tokenURL, err := oauthTokenEndpoint(scheme)
	if err != nil {
		return nil, err
	}
	if o.ClientID == "" {
		return nil, errors.New("token request needs a client ID")
	}
	style, err := oauthClientAuthStyle(o)
	if err != nil {
		return nil, err
	}
	return &oauth2.Config{
		ClientID:     o.ClientID,
		ClientSecret: o.ClientSecret,
		RedirectURL:  o.RedirectURI,
		Endpoint:     oauth2.Endpoint{TokenURL: tokenURL, AuthStyle: style},
	}, nil
}

func oauthTokenEndpoint(s *toolauth.Scheme) (string, error) {
	if s.Type == toolauth.SchemeTypeOpenIDConnect && s.TokenEndpoint != "" {
		return s.TokenEndpoint, nil
	}
	if f := s.Flows; s.Type == toolauth.SchemeTypeOAuth2 && f != nil {
		if f.AuthorizationCode != nil && f.AuthorizationCode.TokenURL != "" {
			return f.AuthorizationCode.TokenURL, nil
		}
		if f.ClientCredentials != nil && f.ClientCredentials.TokenURL != "" {
			return f.ClientCredentials.TokenURL, nil
		}
	}
	return "", errors.New("auth scheme declares no token endpoint")
}

func oauthClientAuthStyle(o *toolauth.OAuth2Auth) (oauth2.AuthStyle, error) {
	switch m := o.TokenEndpointAuthMethod; {
	case m == "private_key_jwt":
		return 0, errors.New("token endpoint auth method private_key_jwt is not supported")
	case o.ClientSecret == "":
		return oauth2.AuthStyleInParams, nil
	case m == "" || m == "client_secret_basic":
		return oauth2.AuthStyleInHeader, nil
	case m == "client_secret_post":
		return oauth2.AuthStyleInParams, nil
	}
	return 0, errors.New("token endpoint auth method client_secret_jwt is not supported")
}

func credentialWithTokens(cred *toolauth.Credential, tok *oauth2.Token) *toolauth.Credential {
	o := *cred.OAuth2
	o.AccessToken = tok.AccessToken
	o.RefreshToken = tok.RefreshToken
	o.IDToken, _ = tok.Extra("id_token").(string)
	o.ExpiresIn = tok.ExpiresIn
	o.ExpiresAt = 0
	if !tok.Expiry.IsZero() {
		o.ExpiresAt = tok.Expiry.Unix()
	}
	out := *cred
	out.OAuth2 = &o
	return &out
}

// The prefixes of the session-state keys of the 401 recovery bookkeeping,
// each followed by the credential's derived store key. The claim is a "temp:"
// key, so it never outlives the invocation.
const (
	claimKeyPrefix         = session.KeyPrefixTemp + "_adk_reauth_attempted_"
	reauthBudgetKeyPrefix  = "_adk_reauth_requests:"
	refreshBudgetKeyPrefix = "_adk_recovery_refreshes:"
)

// The budgets of the 401 recovery, per credential, until a call with it gets
// a response other than 401.
const (
	maxRecoveryRefreshes = 1
	maxReauthRequests    = 1
)

func claimKey(storeKey string) string         { return claimKeyPrefix + storeKey }
func reauthBudgetKey(storeKey string) string  { return reauthBudgetKeyPrefix + storeKey }
func refreshBudgetKey(storeKey string) string { return refreshBudgetKeyPrefix + storeKey }

// budgetCount returns the recovery budget spent under key: 0 when it is not
// set or nil. A value that is not a number is an error wrapping
// ErrInvalidAuthConfig.
func budgetCount(ctx agent.Context, key string) (int, error) {
	v, err := ctx.State().Get(key)
	if errors.Is(err, session.ErrStateKeyNotExist) {
		return 0, nil
	}
	if err != nil {
		return 0, fmt.Errorf("openapitoolset: read %q: %w", key, err)
	}
	switch n := v.(type) {
	case nil:
		return 0, nil
	case int:
		return n, nil
	case int64:
		return int(n), nil
	case float64:
		return int(n), nil
	case json.Number:
		if i, err := n.Int64(); err == nil {
			return int(i), nil
		}
	}
	return 0, fmt.Errorf("%w: session state holds a %T under %q where a count is kept", ErrInvalidAuthConfig, v, key)
}

// recoveryOutcome is what [toolAuthHandler.handleUnauthorizedError] did.
type recoveryOutcome int

const (
	// recoveryFailed: nothing could be done; the 401 is reported to the model.
	recoveryFailed recoveryOutcome = iota
	// recoveryRefreshed: a new access token is stored; retry the call once.
	recoveryRefreshed
	// recoveryReauthRequested: the user is asked to sign in again and the
	// stored credential is evicted.
	recoveryReauthRequested
	// recoveryReauthLimitReached: the user already re-authorized this
	// credential and the API still refuses it.
	recoveryReauthLimitReached
)

// recoveryClaimKey names one claim: a credential's claim key in one session.
// A session is named by its app, user and ID together.
type recoveryClaimKey struct {
	appName, userID, sessionID, lockKey string
}

// recoveryClaims records the 401 recoveries in progress. It is package-level
// because what it guards is per session, not per tool: every tool of a
// session shares the session's state, including tools of separately built
// toolsets with the same credential, and the claim's "temp:" key lives in
// that shared state. mu guards held and makes the check-and-set of a claim's
// "temp:" key in session state atomic, which Go's concurrent tool calls,
// each with its own state delta, cannot get from the state alone.
var recoveryClaims = struct {
	mu   sync.Mutex
	held map[recoveryClaimKey]struct{}
}{held: map[recoveryClaimKey]struct{}{}}

// claimRecovery takes the right to recover the credential stored under
// storeKey in ctx's session, writing true under its claim key. It never
// waits: when another call holds the claim, it returns claimed false. When
// claimed is true, the caller must call release once, after any retry of the
// API call, which writes false under the claim key and frees the claim even
// when that write fails.
func (h *toolAuthHandler) claimRecovery(ctx agent.Context, storeKey string) (claimed bool, release func() error, err error) {
	lockKey := claimKey(storeKey)
	ck := recoveryClaimKey{appName: ctx.AppName(), userID: ctx.UserID(), sessionID: ctx.SessionID(), lockKey: lockKey}
	recoveryClaims.mu.Lock()
	defer recoveryClaims.mu.Unlock()
	if _, ok := recoveryClaims.held[ck]; ok {
		return false, nil, nil
	}
	v, err := ctx.State().Get(lockKey)
	if err != nil && !errors.Is(err, session.ErrStateKeyNotExist) {
		return false, nil, fmt.Errorf("openapitoolset: read recovery claim: %w", err)
	}
	if held, _ := v.(bool); held {
		return false, nil, nil
	}
	if err := ctx.State().Set(lockKey, true); err != nil {
		return false, nil, fmt.Errorf("openapitoolset: take recovery claim: %w", err)
	}
	recoveryClaims.held[ck] = struct{}{}
	release = func() error {
		recoveryClaims.mu.Lock()
		defer recoveryClaims.mu.Unlock()
		delete(recoveryClaims.held, ck)
		if err := ctx.State().Set(lockKey, false); err != nil {
			return fmt.Errorf("openapitoolset: release recovery claim: %w", err)
		}
		return nil
	}
	return true, release, nil
}

// noteSuccessfulCall refills the recovery budgets of the credential stored
// under storeKey after a response other than 401. A budget not spent is not
// written, so an ordinary call adds nothing to the state delta.
func (h *toolAuthHandler) noteSuccessfulCall(ctx agent.Context, storeKey string) error {
	for _, key := range []string{reauthBudgetKey(storeKey), refreshBudgetKey(storeKey)} {
		n, err := budgetCount(ctx, key)
		if err != nil {
			return err
		}
		if n == 0 {
			continue
		}
		if err := ctx.State().Set(key, 0); err != nil {
			return fmt.Errorf("openapitoolset: refill %q: %w", key, err)
		}
	}
	return nil
}

// handleUnauthorizedError recovers from a 401 to a call that sent a
// credential. The caller holds the claim of [toolAuthHandler.claimRecovery].
//
// A stored credential with a refresh token is refreshed once per budget,
// treated as expired whatever its recorded expiry. When that gives no new
// access token, an OAuth2 or OpenID Connect scheme asks the user to sign in
// again, once per budget, and evicts the stored credential. Errors are those
// of the session state and of a canceled ctx.
func (h *toolAuthHandler) handleUnauthorizedError(ctx agent.Context, storeKey string) (recoveryOutcome, error) {
	refreshKey := refreshBudgetKey(storeKey)
	refreshes, err := budgetCount(ctx, refreshKey)
	if err != nil {
		return recoveryFailed, err
	}
	stored, err := h.getStoredCredential(ctx, storeKey)
	if err != nil {
		return recoveryFailed, err
	}
	if stored != nil && stored.OAuth2 != nil && stored.OAuth2.RefreshToken != "" {
		if refreshes >= maxRecoveryRefreshes {
			return recoveryFailed, nil
		}
		_, outcome, err := h.refreshAndStore(ctx, storeKey, stored, true)
		if err != nil {
			return recoveryFailed, err
		}
		if outcome.newAccessToken || outcome.rotatedRefreshToken {
			if err := ctx.State().Set(refreshKey, refreshes+1); err != nil {
				return recoveryFailed, fmt.Errorf("openapitoolset: spend refresh budget: %w", err)
			}
		}
		if outcome.newAccessToken {
			return recoveryRefreshed, nil
		}
	}
	if h.scheme.Type != toolauth.SchemeTypeOAuth2 && h.scheme.Type != toolauth.SchemeTypeOpenIDConnect {
		return recoveryFailed, nil
	}
	reauthKey := reauthBudgetKey(storeKey)
	requests, err := budgetCount(ctx, reauthKey)
	if err != nil {
		return recoveryFailed, err
	}
	if requests >= maxReauthRequests {
		return recoveryReauthLimitReached, nil
	}
	// A credential request that cannot be built leaves the stored credential
	// and the budget alone, so the next call still has a credential to send.
	if h.checkRequestable() != nil || authflow.RequestCredential(ctx, h.authConfig()) != nil {
		return recoveryFailed, nil
	}
	if err := ctx.State().Set(reauthKey, requests+1); err != nil {
		return recoveryFailed, fmt.Errorf("openapitoolset: spend re-authorization budget: %w", err)
	}
	if err := h.removeCredential(ctx, storeKey); err != nil {
		return recoveryFailed, err
	}
	return recoveryReauthRequested, nil
}

// serviceAccountRefreshWindow is how long before its expiry a cached
// service-account token is exchanged again.
const serviceAccountRefreshWindow = 300 * time.Second

// serviceAccountDefaultLifetime is how long a service-account token whose
// expiry is unknown is kept.
const serviceAccountDefaultLifetime = time.Hour

// scopeCloudPlatform is the scope of an Application Default Credentials
// access token when the service account names none.
const scopeCloudPlatform = "https://www.googleapis.com/auth/cloud-platform"

// serviceAccountCacheKey names the token of one service-account
// configuration. The key and email are empty for Application Default
// Credentials.
type serviceAccountCacheKey struct {
	useDefault   bool
	privateKeyID string
	clientEmail  string
	scopes       string
	useIDToken   bool
	audience     string
}

// serviceAccountToken is an exchanged bearer credential and when it expires.
type serviceAccountToken struct {
	cred      *toolauth.Credential
	expiresAt time.Time
}

// serviceAccountCall is one exchange in progress, which callers needing the
// same token wait for instead of exchanging again.
type serviceAccountCall struct {
	done chan struct{}
	// Set before done is closed.
	tok serviceAccountToken
	err error
	// leaderCanceled is set when err is the end of the exchanging caller's
	// own context, which is no answer for a waiter.
	leaderCanceled bool
}

// serviceAccountCache keeps the tokens a toolset's tools, or one standalone
// tool, exchanged for service accounts, until serviceAccountRefreshWindow
// before they expire. A 401 does not evict a token. Safe for concurrent use;
// mu guards entries and inflight.
type serviceAccountCache struct {
	mu       sync.Mutex
	entries  map[serviceAccountCacheKey]serviceAccountToken
	inflight map[serviceAccountCacheKey]*serviceAccountCall
}

func newServiceAccountCache() *serviceAccountCache {
	return &serviceAccountCache{
		entries:  map[serviceAccountCacheKey]serviceAccountToken{},
		inflight: map[serviceAccountCacheKey]*serviceAccountCall{},
	}
}

// get returns a copy of the cached credential for key while it is fresh by
// ctx's clock, and otherwise runs exchange and caches its result. exchange
// must return when its context ends. Concurrent misses for one key run one
// exchange; a waiter returns when ctx ends, and exchanges itself when the
// exchanging caller's context ended first. ctx may be nil.
func (c *serviceAccountCache) get(ctx context.Context, key serviceAccountCacheKey, exchange func(context.Context) (serviceAccountToken, error)) (*toolauth.Credential, error) {
	var ctxDone <-chan struct{}
	if ctx != nil {
		ctxDone = ctx.Done()
	}
	for {
		now := platform.Now(ctx)
		c.mu.Lock()
		if e, ok := c.entries[key]; ok && now.Before(e.expiresAt.Add(-serviceAccountRefreshWindow)) {
			c.mu.Unlock()
			return cloneAuthCredential(e.cred), nil
		}
		if call, ok := c.inflight[key]; ok {
			c.mu.Unlock()
			select {
			case <-call.done:
			case <-ctxDone:
				return nil, fmt.Errorf("%w: service account token exchange: %w", ErrMissingAuthCredential, ctx.Err())
			}
			if call.leaderCanceled {
				continue
			}
			if call.err != nil {
				return nil, call.err
			}
			return cloneAuthCredential(call.tok.cred), nil
		}
		call := &serviceAccountCall{done: make(chan struct{})}
		c.inflight[key] = call
		c.mu.Unlock()

		call.tok, call.err = exchange(ctx)
		call.leaderCanceled = call.err != nil && ctx != nil && ctx.Err() != nil
		c.mu.Lock()
		delete(c.inflight, key)
		if call.err == nil {
			c.entries[key] = call.tok
		}
		c.mu.Unlock()
		close(call.done)
		if call.err != nil {
			return nil, call.err
		}
		return cloneAuthCredential(call.tok.cred), nil
	}
}

// exchangeServiceAccount returns the bearer credential cred's service account
// is exchanged for: an ID token for its audience, or an access token from its
// key or from Application Default Credentials, the latter carrying the quota
// project in an x-goog-user-project header. Tokens come from h.saCache while
// fresh. Every failure wraps ErrMissingAuthCredential and quotes no key
// material. ctx may be nil.
func (h *toolAuthHandler) exchangeServiceAccount(ctx context.Context, cred *toolauth.Credential) (*toolauth.Credential, error) {
	sa := cred.ServiceAccount
	if sa == nil {
		return nil, fmt.Errorf("%w: service account credentials are missing; provide them, or set UseDefaultCredential to use Application Default Credentials", ErrMissingAuthCredential)
	}
	sa = cloneAuthCredential(cred).ServiceAccount
	exchange := func(ctx context.Context) (serviceAccountToken, error) {
		return exchangeServiceAccountToken(ctx, sa)
	}
	if h.saCache == nil {
		tok, err := exchange(ctx)
		if err != nil {
			return nil, err
		}
		return tok.cred, nil
	}
	return h.saCache.get(ctx, serviceAccountKey(sa), exchange)
}

func serviceAccountKey(sa *toolauth.ServiceAccount) serviceAccountCacheKey {
	k := serviceAccountCacheKey{useDefault: sa.UseDefaultCredential, scopes: strings.Join(sa.Scopes, "\x00"), useIDToken: sa.UseIDToken, audience: sa.Audience}
	if !sa.UseDefaultCredential && sa.ServiceAccountCredential != nil {
		k.privateKeyID = sa.ServiceAccountCredential.PrivateKeyID
		k.clientEmail = sa.ServiceAccountCredential.ClientEmail
	}
	return k
}

// serviceAccountTokenTimeout bounds a service-account token exchange.
const serviceAccountTokenTimeout = 120 * time.Second

// exchangeServiceAccountToken makes the token request for sa. The request
// ends when ctx does and after serviceAccountTokenTimeout at the latest; the
// error then wraps the context's error.
func exchangeServiceAccountToken(ctx context.Context, sa *toolauth.ServiceAccount) (serviceAccountToken, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	ctx, cancel := context.WithTimeout(ctx, serviceAccountTokenTimeout)
	defer cancel()
	ctx = context.WithValue(ctx, oauth2.HTTPClient, tokenRequestClient(ctx))
	fail := func(err error) (serviceAccountToken, error) {
		if ctx.Err() != nil {
			// The token libraries quote a request's error with %v.
			err = ctx.Err()
		}
		return serviceAccountToken{}, fmt.Errorf("%w: service account token exchange failed: %w", ErrMissingAuthCredential, err)
	}
	if !sa.UseDefaultCredential && sa.ServiceAccountCredential == nil {
		return fail(errors.New("serviceAccountCredential is required unless UseDefaultCredential is set"))
	}
	var headers map[string]string
	var tok *oauth2.Token
	switch {
	case sa.UseIDToken:
		if sa.Audience == "" {
			return fail(errors.New("audience is required with UseIDToken"))
		}
		// Built here rather than through auth.ServiceAccount, whose ID-token
		// source requests the token on context.Background().
		opts := &idtoken.Options{Audience: sa.Audience, Client: oauth2.NewClient(ctx, nil), Logger: slog.New(slog.DiscardHandler)}
		if !sa.UseDefaultCredential {
			key, err := serviceAccountKeyJSON(sa.ServiceAccountCredential)
			if err != nil {
				return fail(err)
			}
			opts.CredentialsJSON = key
		}
		creds, err := idtoken.NewCredentials(opts)
		if err != nil {
			return fail(err)
		}
		it, err := creds.Token(ctx)
		if err != nil {
			return fail(err)
		}
		tok = &oauth2.Token{AccessToken: it.Value, Expiry: it.Expiry}
	case sa.UseDefaultCredential:
		scopes := sa.Scopes
		if len(scopes) == 0 {
			scopes = []string{scopeCloudPlatform}
		}
		creds, err := credentials.DetectDefault(&credentials.DetectOptions{
			Scopes: slices.Clone(scopes),
			Client: oauth2.NewClient(ctx, nil),
			// Discarded: the library's default logger can write token requests
			// and responses to stderr.
			Logger: slog.New(slog.DiscardHandler),
		})
		if err != nil {
			return fail(err)
		}
		at, err := creds.Token(ctx)
		if err != nil {
			return fail(err)
		}
		tok = &oauth2.Token{AccessToken: at.Value, Expiry: at.Expiry}
		// A project that cannot be found means no quota project.
		project, _ := creds.QuotaProjectID(ctx)
		if project == "" {
			project, _ = creds.ProjectID(ctx)
		}
		if project != "" {
			headers = map[string]string{"x-goog-user-project": project}
		}
	default:
		if len(sa.Scopes) == 0 {
			return fail(errors.New("scopes are required when using explicit service account credentials for access token exchange"))
		}
		key, err := serviceAccountKeyJSON(sa.ServiceAccountCredential)
		if err != nil {
			return fail(err)
		}
		if tok, err = providerToken(ctx, auth.ServiceAccount(auth.ServiceAccountConfig{JSONKey: key, Scopes: sa.Scopes})); err != nil {
			return fail(err)
		}
	}
	expiresAt := tok.Expiry
	if expiresAt.IsZero() {
		expiresAt = platform.Now(ctx).Add(serviceAccountDefaultLifetime)
	}
	return serviceAccountToken{
		cred: &toolauth.Credential{AuthType: toolauth.CredentialTypeHTTP, HTTP: &toolauth.HTTPAuth{
			Scheme: "bearer", Credentials: toolauth.HTTPCredentials{Token: tok.AccessToken}, AdditionalHeaders: headers,
		}},
		expiresAt: expiresAt,
	}, nil
}

// tokenRequestClient returns a copy of the client x/oauth2 uses under ctx
// (its oauth2.HTTPClient value, or http.DefaultClient) that sends every
// request under ctx. x/oauth2's service-account source sends its token
// request without a context, so this is what ends it when ctx ends.
func tokenRequestClient(ctx context.Context) *http.Client {
	c := *http.DefaultClient
	if hc, ok := ctx.Value(oauth2.HTTPClient).(*http.Client); ok && hc != nil {
		c = *hc
	}
	base := c.Transport
	if base == nil {
		base = http.DefaultTransport
	}
	c.Transport = contextTransport{ctx: ctx, base: base}
	return &c
}

// contextTransport sends each request through base under ctx.
type contextTransport struct {
	ctx  context.Context
	base http.RoundTripper
}

func (t contextTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	return t.base.RoundTrip(r.WithContext(t.ctx))
}

// providerToken returns a token from p, which must resolve to an
// auth.OAuth2Credential.
func providerToken(ctx context.Context, p auth.CredentialProvider) (*oauth2.Token, error) {
	c, err := p.Credential(ctx)
	if err != nil {
		return nil, err
	}
	oc, ok := c.(auth.OAuth2Credential)
	if !ok || oc.TokenSource == nil {
		return nil, fmt.Errorf("unexpected credential %T", c)
	}
	return oc.TokenSource.Token()
}

// serviceAccountKeyFile is a service-account key file, in Google's snake_case
// field names.
type serviceAccountKeyFile struct {
	Type                    string `json:"type"`
	ProjectID               string `json:"project_id,omitempty"`
	PrivateKeyID            string `json:"private_key_id,omitempty"`
	PrivateKey              string `json:"private_key,omitempty"`
	ClientEmail             string `json:"client_email,omitempty"`
	ClientID                string `json:"client_id,omitempty"`
	AuthURI                 string `json:"auth_uri,omitempty"`
	TokenURI                string `json:"token_uri,omitempty"`
	AuthProviderX509CertURL string `json:"auth_provider_x509_cert_url,omitempty"`
	ClientX509CertURL       string `json:"client_x509_cert_url,omitempty"`
	UniverseDomain          string `json:"universe_domain,omitempty"`
}

// serviceAccountKeyJSON returns sa as a key file. An empty Type is written as
// "service_account".
func serviceAccountKeyJSON(sa *toolauth.ServiceAccountCredential) ([]byte, error) {
	b, err := json.Marshal(serviceAccountKeyFile{
		Type:                    cmp.Or(sa.Type, "service_account"),
		ProjectID:               sa.ProjectID,
		PrivateKeyID:            sa.PrivateKeyID,
		PrivateKey:              sa.PrivateKey,
		ClientEmail:             sa.ClientEmail,
		ClientID:                sa.ClientID,
		AuthURI:                 sa.AuthURI,
		TokenURI:                sa.TokenURI,
		AuthProviderX509CertURL: sa.AuthProviderX509CertURL,
		ClientX509CertURL:       sa.ClientX509CertURL,
		UniverseDomain:          sa.UniverseDomain,
	})
	if err != nil {
		return nil, errors.New("service account key cannot be encoded")
	}
	return b, nil
}
