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

package authtool_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/authtool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolauth"
)

type discoveryMetadataServer struct {
	*httptest.Server

	tokenURL string
	requests atomic.Int32
	fail     atomic.Bool
}

func newDiscoveryMetadataServer(t *testing.T, tokenURL string) *discoveryMetadataServer {
	t.Helper()
	s := &discoveryMetadataServer{tokenURL: tokenURL}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.requests.Add(1)
		if s.fail.Load() {
			http.Error(w, "unavailable", http.StatusNotFound)
			return
		}
		if r.URL.Path != "/.well-known/oauth-authorization-server" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"issuer":                 s.URL,
			"authorization_endpoint": s.URL + "/auth",
			"token_endpoint":         s.tokenURL,
		})
	}))
	t.Cleanup(s.Close)
	return s
}

func (s *discoveryMetadataServer) count() int {
	return int(s.requests.Load())
}

func discoveryCCConfig(issuerURL string) *toolauth.Config {
	return &toolauth.Config{
		AuthScheme: toolauth.Scheme{
			Type:      toolauth.SchemeTypeOAuth2,
			IssuerURL: issuerURL,
			Flows: &toolauth.OAuthFlows{
				ClientCredentials: &toolauth.OAuthFlow{Scopes: map[string]string{"read": "Read"}},
			},
		},
		RawAuthCredential: &toolauth.Credential{
			AuthType: toolauth.CredentialTypeOAuth2,
			OAuth2: &toolauth.OAuth2Auth{
				ClientID:     "client-1",
				ClientSecret: "secret-1",
			},
		},
	}
}

func discoveryCodeConfig(issuerURL string) *toolauth.Config {
	return &toolauth.Config{
		AuthScheme: toolauth.Scheme{
			Type:      toolauth.SchemeTypeOAuth2,
			IssuerURL: issuerURL,
			Flows: &toolauth.OAuthFlows{
				AuthorizationCode: &toolauth.OAuthFlow{Scopes: map[string]string{"read": "Read"}},
			},
		},
		RawAuthCredential: &toolauth.Credential{
			AuthType: toolauth.CredentialTypeOAuth2,
			OAuth2: &toolauth.OAuth2Auth{
				ClientID:     "client-1",
				ClientSecret: "secret-1",
				RedirectURI:  "https://app.example/cb",
			},
		},
	}
}

// Verifies per-manager caching, pre-discovery key pinning across load/save/
// AuthConfig/RequestCredential, zero fetches when flow URLs are already set,
// and nil/zero-value safety on AuthConfig. Fails if metadata is refetched on
// every call, if the key changes after discovery, if discovery runs when URLs
// are present, or if nil/zero AuthConfig panics or returns non-nil.
func TestCredentialManager_DiscoveryCachesPerManagerAndPreservesPreDiscoveryKey(t *testing.T) {
	tokSrv := newTokenServer(t)
	metaSrv := newDiscoveryMetadataServer(t, tokSrv.URL)

	cfg := discoveryCCConfig(metaSrv.URL)
	preKey, err := cfg.Key()
	if err != nil {
		t.Fatalf("cfg.Key() error = %v", err)
	}

	m := newManager(t, cfg)
	if got := m.AuthConfig(); got != cfg {
		t.Fatalf("AuthConfig() before discovery = %p, want original cfg %p", got, cfg)
	}

	svc := newFakeService()
	cred, err := m.GetAuthCredential(newToolContext(t, svc))
	if err != nil || accessToken(cred) != "cc-access" {
		t.Fatalf("first GetAuthCredential() = %s, %v, want cc-access, nil", accessToken(cred), err)
	}
	if got := metaSrv.count(); got != 1 {
		t.Errorf("metadata requests after first call = %d, want 1", got)
	}
	resolved := m.AuthConfig()
	if resolved == nil || resolved.CredentialKey != preKey {
		t.Fatalf("AuthConfig().CredentialKey = %v, want %q", resolved, preKey)
	}
	if got := resolved.AuthScheme.Flows.ClientCredentials.TokenURL; got != tokSrv.URL {
		t.Errorf("AuthConfig() TokenURL = %q, want %q", got, tokSrv.URL)
	}
	if stored := svc.stored(t, cfg); accessToken(stored) != "cc-access" {
		t.Errorf("service stored under pre-discovery key = %s, want cc-access", accessToken(stored))
	}

	// Second call on the same manager reuses cached metadata (both with the
	// populated service and with a fresh empty service).
	cred2, err := m.GetAuthCredential(newToolContext(t, svc))
	if err != nil || accessToken(cred2) != "cc-access" {
		t.Fatalf("second GetAuthCredential() = %s, %v, want cc-access, nil", accessToken(cred2), err)
	}
	cred3, err := m.GetAuthCredential(newToolContext(t, newFakeService()))
	if err != nil || accessToken(cred3) != "cc-access" {
		t.Fatalf("third GetAuthCredential() = %s, %v, want cc-access, nil", accessToken(cred3), err)
	}
	if got := metaSrv.count(); got != 1 {
		t.Errorf("metadata requests after cached calls = %d, want 1", got)
	}

	// RequestCredential uses the effective config with discovered URL and pre-discovery key.
	reqCtx := newToolContext(t, nil)
	if err := m.RequestCredential(reqCtx); err != nil {
		t.Fatalf("RequestCredential() error = %v", err)
	}
	reqCfg := reqCtx.actions.RequestedAuthConfigs["call-1"]
	if reqCfg.CredentialKey != preKey {
		t.Errorf("RequestedAuthConfigs CredentialKey = %q, want %q", reqCfg.CredentialKey, preKey)
	}
	if got := reqCfg.AuthScheme.Flows.ClientCredentials.TokenURL; got != tokSrv.URL {
		t.Errorf("RequestedAuthConfigs TokenURL = %q, want %q", got, tokSrv.URL)
	}

	// A config whose flow URLs are already set makes zero discovery calls even with IssuerURL.
	t.Run("preset URLs skip discovery", func(t *testing.T) {
		presetMeta := newDiscoveryMetadataServer(t, tokSrv.URL)
		presetCfg := ccConfig(tokSrv.URL)
		presetCfg.AuthScheme.IssuerURL = presetMeta.URL
		cred, err := newManager(t, presetCfg).GetAuthCredential(newToolContext(t, newFakeService()))
		if err != nil || accessToken(cred) != "cc-access" {
			t.Fatalf("GetAuthCredential() = %s, %v, want cc-access, nil", accessToken(cred), err)
		}
		if got := presetMeta.count(); got != 0 {
			t.Errorf("metadata requests with preset URLs = %d, want 0", got)
		}
	})

	// Nil and zero-value CredentialManager.AuthConfig return nil without panicking.
	t.Run("nil and zero value AuthConfig", func(t *testing.T) {
		var nilMgr *authtool.CredentialManager
		if got := nilMgr.AuthConfig(); got != nil {
			t.Errorf("((*CredentialManager)(nil)).AuthConfig() = %+v, want nil", got)
		}
		if got := (&authtool.CredentialManager{}).AuthConfig(); got != nil {
			t.Errorf("(&CredentialManager{}).AuthConfig() = %+v, want nil", got)
		}
	})
}

// Verifies authorization-code discovery end to end through authtool.New:
// RequestCredential emits discovered URLs and pre-discovery key, tool.AuthConfig
// exposes the discovered TokenURL, and resuming with the user's code exchanges
// at the discovered TokenURL without refetching metadata.
func TestCredentialManager_DiscoveryAuthorizationCodeAndToolAuthConfig(t *testing.T) {
	tokSrv := newTokenServer(t)
	tokSrv.set(func(s *tokenServer) {
		s.body = `{"access_token":"code-access","token_type":"Bearer","expires_in":3600}`
	})
	metaSrv := newDiscoveryMetadataServer(t, tokSrv.URL)

	cfg := discoveryCodeConfig(metaSrv.URL)
	preKey, err := cfg.Key()
	if err != nil {
		t.Fatalf("cfg.Key() error = %v", err)
	}

	var rec toolRecorder
	tl, err := authtool.New(authtool.Config{
		Config:     functiontool.Config{Name: "fetch", Description: "Fetches data."},
		AuthConfig: cfg,
	}, func(ctx agent.Context, a noArgs, cred *toolauth.Credential, authErr error) (map[string]any, error) {
		rec.record(ctx, a, cred, authErr)
		return map[string]any{"token": accessToken(cred)}, nil
	})
	if err != nil {
		t.Fatalf("authtool.New() error = %v", err)
	}

	svc := newFakeService()
	ctx1 := newToolContext(t, svc)
	res1, err := toolRun(t, tl, ctx1, map[string]any{})
	if err != nil {
		t.Fatalf("first toolRun() error = %v", err)
	}
	if diff := cmp.Diff(map[string]any{"result": "Pending User Authorization."}, res1); diff != "" {
		t.Errorf("first toolRun() mismatch (-want +got):\n%s", diff)
	}
	if len(rec.all()) != 0 {
		t.Fatalf("handler ran %d times on pending call, want 0", len(rec.all()))
	}

	reqCfg, ok := ctx1.actions.RequestedAuthConfigs["call-1"]
	if !ok {
		t.Fatalf("RequestedAuthConfigs missing call-1: %+v", ctx1.actions.RequestedAuthConfigs)
	}
	wantAuthURL := metaSrv.URL + "/auth"
	if got := reqCfg.AuthScheme.Flows.AuthorizationCode.AuthorizationURL; got != wantAuthURL {
		t.Errorf("requested AuthorizationURL = %q, want %q", got, wantAuthURL)
	}
	if got := reqCfg.AuthScheme.Flows.AuthorizationCode.TokenURL; got != tokSrv.URL {
		t.Errorf("requested TokenURL = %q, want %q", got, tokSrv.URL)
	}
	if reqCfg.CredentialKey != preKey {
		t.Errorf("requested CredentialKey = %q, want %q", reqCfg.CredentialKey, preKey)
	}

	holder, ok := tl.(authConfigHolder)
	if !ok {
		t.Fatalf("%T has no AuthConfig() *toolauth.Config method", tl)
	}
	toolCfg := holder.AuthConfig()
	if toolCfg == nil || toolCfg.AuthScheme.Flows.AuthorizationCode.TokenURL != tokSrv.URL {
		t.Fatalf("tool.AuthConfig() TokenURL = %+v, want %q", toolCfg, tokSrv.URL)
	}
	if toolCfg.CredentialKey != preKey {
		t.Errorf("tool.AuthConfig().CredentialKey = %q, want %q", toolCfg.CredentialKey, preKey)
	}

	// Second call with the user's code answer exchanges at the discovered TokenURL
	// without issuing a second metadata fetch.
	ctx2 := newToolContext(t, svc)
	if err := ctx2.state.Set(session.KeyPrefixTemp+preKey, *oauthCred(toolauth.OAuth2Auth{AuthCode: "code-1"})); err != nil {
		t.Fatalf("State.Set() error = %v", err)
	}
	res2, err := toolRun(t, tl, ctx2, map[string]any{})
	if err != nil {
		t.Fatalf("second toolRun() error = %v", err)
	}
	if diff := cmp.Diff(map[string]any{"token": "code-access"}, res2); diff != "" {
		t.Errorf("second toolRun() mismatch (-want +got):\n%s", diff)
	}
	if got := metaSrv.count(); got != 1 {
		t.Errorf("metadata requests across both calls = %d, want 1", got)
	}
	if calls := rec.all(); len(calls) != 1 || accessToken(calls[0].cred) != "code-access" {
		t.Errorf("handler calls = %+v, want 1 call with code-access", calls)
	}
}

// Verifies discovery failure semantics: failed discovery returns an error
// wrapping authtool.ErrInvalidConfig with the expected text, makes zero service
// calls, causes authtool.New execution to return that error, and retries on a
// later call once metadata recovers; parent ctx cancellation returns a wrapped
// context.Canceled that does not wrap authtool.ErrInvalidConfig.
func TestCredentialManager_DiscoveryFailureRetryAndCancellation(t *testing.T) {
	const wantErrText = "OAuth scheme info is missing, and auto-discovery has failed to fill them in"

	t.Run("failure retries after recovery", func(t *testing.T) {
		tokSrv := newTokenServer(t)
		metaSrv := newDiscoveryMetadataServer(t, tokSrv.URL)
		metaSrv.fail.Store(true)

		cfg := discoveryCCConfig(metaSrv.URL)
		m := newManager(t, cfg)
		svc := newFakeService()

		cred, err := m.GetAuthCredential(newToolContext(t, svc))
		if cred != nil || err == nil {
			t.Fatalf("GetAuthCredential() = %+v, %v, want nil and error", cred, err)
		}
		if !errors.Is(err, authtool.ErrInvalidConfig) {
			t.Errorf("GetAuthCredential() error = %v, want errors.Is(_, ErrInvalidConfig)", err)
		}
		if !strings.Contains(err.Error(), wantErrText) {
			t.Errorf("GetAuthCredential() error = %q, want substring %q", err.Error(), wantErrText)
		}
		if _, saves := svc.counts(); saves != 0 {
			t.Errorf("service saves = %d, want 0", saves)
		}
		if m.AuthConfig() != cfg {
			t.Errorf("AuthConfig() after failed discovery changed from original cfg")
		}

		// authtool.New surfaces the same ErrInvalidConfig without calling handler or emitting a request.
		var rec toolRecorder
		tl, err := authtool.New(authtool.Config{
			Config:     functiontool.Config{Name: "fetch", Description: "Fetches data."},
			AuthConfig: cfg,
		}, func(ctx agent.Context, a noArgs, c *toolauth.Credential, authErr error) (map[string]any, error) {
			rec.record(ctx, a, c, authErr)
			return nil, nil
		})
		if err != nil {
			t.Fatalf("authtool.New() error = %v", err)
		}
		toolCtx := newToolContext(t, svc)
		if got, err := toolRun(t, tl, toolCtx, map[string]any{}); got != nil || err == nil || !strings.Contains(err.Error(), wantErrText) {
			t.Fatalf("toolRun() = %v, %v, want nil and error containing %q", got, err, wantErrText)
		} else if !errors.Is(err, authtool.ErrInvalidConfig) {
			t.Errorf("toolRun() error = %v, want errors.Is(_, ErrInvalidConfig)", err)
		}
		if len(rec.all()) != 0 {
			t.Errorf("handler ran %d times on discovery failure, want 0", len(rec.all()))
		}
		if len(toolCtx.actions.RequestedAuthConfigs) != 0 {
			t.Errorf("RequestedAuthConfigs = %+v, want empty", toolCtx.actions.RequestedAuthConfigs)
		}

		// Once metadata server recovers, retrying on the same manager succeeds.
		metaSrv.fail.Store(false)
		cred, err = m.GetAuthCredential(newToolContext(t, svc))
		if err != nil || accessToken(cred) != "cc-access" {
			t.Fatalf("retry GetAuthCredential() = %s, %v, want cc-access, nil", accessToken(cred), err)
		}
	})

	t.Run("parent context cancellation", func(t *testing.T) {
		started := make(chan struct{}, 1)
		blockingMeta := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
			select {
			case started <- struct{}{}:
			default:
			}
			<-r.Context().Done()
		}))
		t.Cleanup(blockingMeta.Close)

		cfg := discoveryCCConfig(blockingMeta.URL)
		m := newManager(t, cfg)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		go func() {
			<-started
			cancel()
		}()

		cred, err := m.GetAuthCredential(newToolContextFrom(t, ctx, newFakeService()))
		if cred != nil || !errors.Is(err, context.Canceled) {
			t.Fatalf("GetAuthCredential() = %+v, %v, want nil and context.Canceled", cred, err)
		}
		if errors.Is(err, authtool.ErrInvalidConfig) {
			t.Errorf("canceled GetAuthCredential() wrapped ErrInvalidConfig: %v", err)
		}
		if m.AuthConfig() != cfg {
			t.Errorf("AuthConfig() after canceled discovery changed from original cfg")
		}
	})
}

// Exercises concurrent GetAuthCredential, AuthConfig, RequestCredential, and
// RegisterCredentialExchanger calls across multiple users on one cold
// CredentialManager under -race.
func TestCredentialManager_DiscoveryConcurrentUsersAndAuthConfigRace(t *testing.T) {
	tokSrv := newTokenServer(t)
	metaSrv := newDiscoveryMetadataServer(t, tokSrv.URL)

	cfg := discoveryCCConfig(metaSrv.URL)
	preKey, err := cfg.Key()
	if err != nil {
		t.Fatalf("cfg.Key() error = %v", err)
	}
	m := newManager(t, cfg)

	const workers = 8
	errs := make(chan error, workers*3)
	var wg sync.WaitGroup
	for i := range workers {
		userID := fmt.Sprintf("user-%d", i)
		wg.Add(3)
		go func() {
			defer wg.Done()
			ctx := newToolContext(t, newFakeService())
			ctx.userID = userID
			cred, err := m.GetAuthCredential(ctx)
			if err != nil || accessToken(cred) != "cc-access" {
				errs <- fmt.Errorf("%s GetAuthCredential() = %s, %w", userID, accessToken(cred), err)
			}
		}()
		go func() {
			defer wg.Done()
			for range 10 {
				if ac := m.AuthConfig(); ac == nil {
					errs <- fmt.Errorf("%s AuthConfig() = nil", userID)
					return
				}
			}
			reqCtx := newToolContext(t, nil)
			reqCtx.userID = userID
			if err := m.RequestCredential(reqCtx); err != nil {
				errs <- fmt.Errorf("%s RequestCredential() error = %w", userID, err)
			}
		}()
		go func() {
			defer wg.Done()
			m.RegisterCredentialExchanger(toolauth.CredentialTypeAPIKey, &countingExchanger{})
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}

	if got := cfg.AuthScheme.Flows.ClientCredentials.TokenURL; got != "" {
		t.Errorf("shared cfg TokenURL mutated to %q, want empty", got)
	}
	if got := cfg.CredentialKey; got != "" {
		t.Errorf("shared cfg CredentialKey mutated to %q, want empty", got)
	}
	resolved := m.AuthConfig()
	if resolved == nil {
		t.Fatal("m.AuthConfig() = nil, want resolved config")
	}
	if got := resolved.AuthScheme.Flows.ClientCredentials.TokenURL; got != tokSrv.URL {
		t.Errorf("resolved TokenURL = %q, want %q", got, tokSrv.URL)
	}
	if resolved.CredentialKey != preKey {
		t.Errorf("resolved CredentialKey = %q, want %q", resolved.CredentialKey, preKey)
	}
	postReqCtx := newToolContext(t, nil)
	if err := m.RequestCredential(postReqCtx); err != nil {
		t.Fatalf("post-discovery RequestCredential() error = %v", err)
	}
	if got := postReqCtx.actions.RequestedAuthConfigs["call-1"].AuthScheme.Flows.ClientCredentials.TokenURL; got != tokSrv.URL {
		t.Errorf("post-discovery RequestCredential TokenURL = %q, want %q", got, tokSrv.URL)
	}
}

// Regression test for discovery immutability on a shared *toolauth.Config.
// Two CredentialManager instances and two authtool.New tools sharing one
// config each discover independently without mutating the caller's config or
// shifting the pre-discovery credential key. Fails if discovery writes into
// m.cfg in place instead of an immutable resolved copy.
func TestCredentialManager_DiscoveryDoesNotMutateSharedConfig(t *testing.T) {
	tokSrv := newTokenServer(t)
	metaSrv := newDiscoveryMetadataServer(t, tokSrv.URL)

	sharedCC := discoveryCCConfig(metaSrv.URL)
	preCCKey, err := sharedCC.Key()
	if err != nil {
		t.Fatalf("sharedCC.Key() error = %v", err)
	}

	m1 := newManager(t, sharedCC)
	m2 := newManager(t, sharedCC)
	svc := newFakeService()

	cred1, err := m1.GetAuthCredential(newToolContext(t, svc))
	if err != nil || accessToken(cred1) != "cc-access" {
		t.Fatalf("m1.GetAuthCredential() = %s, %v, want cc-access, nil", accessToken(cred1), err)
	}
	if got := sharedCC.AuthScheme.Flows.ClientCredentials.TokenURL; got != "" {
		t.Errorf("sharedCC TokenURL after m1 = %q, want empty", got)
	}
	if got := sharedCC.CredentialKey; got != "" {
		t.Errorf("sharedCC CredentialKey after m1 = %q, want empty", got)
	}
	if got := m1.AuthConfig().AuthScheme.Flows.ClientCredentials.TokenURL; got != tokSrv.URL {
		t.Errorf("m1.AuthConfig() TokenURL = %q, want %q", got, tokSrv.URL)
	}
	if got := m1.AuthConfig().CredentialKey; got != preCCKey {
		t.Errorf("m1.AuthConfig().CredentialKey = %q, want %q", got, preCCKey)
	}
	if got := m2.AuthConfig().AuthScheme.Flows.ClientCredentials.TokenURL; got != "" {
		t.Errorf("m2.AuthConfig() TokenURL before m2 runs = %q, want empty", got)
	}

	// m2 with the populated service uses the stored token without another discovery call.
	cred2, err := m2.GetAuthCredential(newToolContext(t, svc))
	if err != nil || accessToken(cred2) != "cc-access" {
		t.Fatalf("m2.GetAuthCredential(populated) = %s, %v, want cc-access, nil", accessToken(cred2), err)
	}
	if got := metaSrv.count(); got != 1 {
		t.Errorf("metadata requests after m2 with populated service = %d, want 1", got)
	}
	// Against an empty service, m2 discovers independently without mutating sharedCC.
	cred2Empty, err := m2.GetAuthCredential(newToolContext(t, newFakeService()))
	if err != nil || accessToken(cred2Empty) != "cc-access" {
		t.Fatalf("m2.GetAuthCredential(empty) = %s, %v, want cc-access, nil", accessToken(cred2Empty), err)
	}
	if got := metaSrv.count(); got != 2 {
		t.Errorf("metadata requests across m1 and m2 = %d, want 2", got)
	}
	if got := m2.AuthConfig().CredentialKey; got != preCCKey {
		t.Errorf("m2.AuthConfig().CredentialKey = %q, want %q", got, preCCKey)
	}
	if stored := svc.stored(t, sharedCC); accessToken(stored) != "cc-access" {
		t.Errorf("stored credential under sharedCC pre-discovery key = %s, want cc-access", accessToken(stored))
	}

	// Two authtool.New authorization-code tools sharing one config also leave
	// the shared config untouched and discover independently.
	sharedCode := discoveryCodeConfig(metaSrv.URL)
	preCodeKey, err := sharedCode.Key()
	if err != nil {
		t.Fatalf("sharedCode.Key() error = %v", err)
	}
	buildTool := func(name string) (toolRunner, authConfigHolder) {
		tl, err := authtool.New(authtool.Config{
			Config:     functiontool.Config{Name: name, Description: "Test tool."},
			AuthConfig: sharedCode,
		}, func(agent.Context, noArgs, *toolauth.Credential, error) (map[string]any, error) {
			return map[string]any{"ok": true}, nil
		})
		if err != nil {
			t.Fatalf("authtool.New(%s) error = %v", name, err)
		}
		return tl.(toolRunner), tl.(authConfigHolder)
	}
	t1, h1 := buildTool("t1")
	t2, h2 := buildTool("t2")

	ctx1 := newToolContext(t, nil)
	if _, err := t1.Run(ctx1, map[string]any{}); err != nil {
		t.Fatalf("t1.Run() error = %v", err)
	}
	if sharedCode.AuthScheme.Flows.AuthorizationCode.AuthorizationURL != "" ||
		sharedCode.AuthScheme.Flows.AuthorizationCode.TokenURL != "" ||
		sharedCode.CredentialKey != "" {
		t.Errorf("sharedCode mutated after t1: %+v", sharedCode)
	}
	if got := h2.AuthConfig().AuthScheme.Flows.AuthorizationCode.TokenURL; got != "" {
		t.Errorf("t2.AuthConfig() TokenURL before t2 runs = %q, want empty", got)
	}
	if got := h1.AuthConfig().CredentialKey; got != preCodeKey {
		t.Errorf("t1.AuthConfig().CredentialKey = %q, want %q", got, preCodeKey)
	}

	ctx2 := newToolContext(t, nil)
	if _, err := t2.Run(ctx2, map[string]any{}); err != nil {
		t.Fatalf("t2.Run() error = %v", err)
	}
	if got := metaSrv.count(); got != 4 {
		t.Errorf("metadata requests after t1 and t2 = %d, want 4", got)
	}
	if got := ctx2.actions.RequestedAuthConfigs["call-1"].AuthScheme.Flows.AuthorizationCode.TokenURL; got != tokSrv.URL {
		t.Errorf("t2 requested TokenURL = %q, want %q", got, tokSrv.URL)
	}
	if got := ctx2.actions.RequestedAuthConfigs["call-1"].CredentialKey; got != preCodeKey {
		t.Errorf("t2 requested CredentialKey = %q, want %q", got, preCodeKey)
	}
}

// Verifies that an expiring stored credential (within the 60-second refresh
// leeway) with a refresh token is refreshed at the discovered token endpoint
// and saved back under the pre-discovery credential key without mutating the
// caller's config. Fails if refresh uses the unresolved config's empty
// TokenURL instead of the discovered endpoint.
func TestCredentialManager_DiscoveryRefreshesExpiringStoredCredential(t *testing.T) {
	tokSrv := newTokenServer(t)
	tokSrv.set(func(s *tokenServer) { s.body = refreshTokenBody })
	metaSrv := newDiscoveryMetadataServer(t, tokSrv.URL)

	cfg := discoveryCodeConfig(metaSrv.URL)
	preKey, err := cfg.Key()
	if err != nil {
		t.Fatalf("cfg.Key() error = %v", err)
	}

	svc := newFakeService()
	svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
		ClientID:     "client-1",
		ClientSecret: "secret-1",
		AccessToken:  "stale-access",
		RefreshToken: "r-old",
		ExpiresAt:    fixedNow.Unix() + 20,
	}))

	m := newManager(t, cfg)

	cred, err := m.GetAuthCredential(newToolContextWithClock(t, svc, func() time.Time { return fixedNow }))
	if err != nil {
		t.Fatalf("GetAuthCredential() error = %v", err)
	}
	if accessToken(cred) != "cc-access" || cred.OAuth2.RefreshToken != "r-new" {
		t.Errorf("GetAuthCredential() = %s, refresh token %q, want cc-access, r-new", accessToken(cred), cred.OAuth2.RefreshToken)
	}
	reqs := tokSrv.seen()
	if len(reqs) != 1 {
		t.Fatalf("token requests = %d, want 1", len(reqs))
	}
	wantForm := url.Values{"grant_type": {"refresh_token"}, "refresh_token": {"r-old"}}
	if diff := cmp.Diff(wantForm, reqs[0].form); diff != "" {
		t.Errorf("refresh request form mismatch (-want +got):\n%s", diff)
	}
	if got := metaSrv.count(); got != 1 {
		t.Errorf("metadata requests = %d, want 1", got)
	}
	if stored := svc.stored(t, cfg); accessToken(stored) != "cc-access" || stored.OAuth2.RefreshToken != "r-new" {
		t.Errorf("stored credential under pre-discovery key = %s (%q), want cc-access (r-new)", accessToken(stored), stored.OAuth2.RefreshToken)
	}
	if got := m.AuthConfig().CredentialKey; got != preKey {
		t.Errorf("AuthConfig().CredentialKey = %q, want %q", got, preKey)
	}
	if got := cfg.AuthScheme.Flows.AuthorizationCode.TokenURL; got != "" {
		t.Errorf("caller cfg TokenURL mutated to %q, want empty", got)
	}
}

// Verifies that an unexpired stored access token skips metadata discovery on
// a fresh CredentialManager even when the metadata server is failing, while a
// custom exchanger still triggers discovery so it receives discovered URLs.
func TestCredentialManager_DiscoverySkippedWhenValidStoredTokenExists(t *testing.T) {
	t.Run("valid stored token skips discovery even when metadata server fails", func(t *testing.T) {
		metaSrv := newDiscoveryMetadataServer(t, "https://unused.example/token")
		metaSrv.fail.Store(true)

		cfg := discoveryCodeConfig(metaSrv.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID:     "client-1",
			ClientSecret: "secret-1",
			AccessToken:  "valid-access",
			RefreshToken: "r-1",
			ExpiresAt:    fixedNow.Unix() + 3600,
		}))

		m := newManager(t, cfg)
		cred, err := m.GetAuthCredential(newToolContextWithClock(t, svc, func() time.Time { return fixedNow }))
		if err != nil {
			t.Fatalf("GetAuthCredential() error = %v, want nil", err)
		}
		if got := accessToken(cred); got != "valid-access" {
			t.Errorf("GetAuthCredential() access token = %q, want %q", got, "valid-access")
		}
		if got := metaSrv.count(); got != 0 {
			t.Errorf("metadata requests = %d, want 0", got)
		}
	})

	t.Run("custom exchanger still runs discovery before Exchange", func(t *testing.T) {
		tokSrv := newTokenServer(t)
		metaSrv := newDiscoveryMetadataServer(t, tokSrv.URL)

		cfg := discoveryCodeConfig(metaSrv.URL)
		svc := newFakeService()
		svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{
			ClientID:     "client-1",
			ClientSecret: "secret-1",
			AccessToken:  "valid-access",
			ExpiresAt:    fixedNow.Unix() + 3600,
		}))

		var seenTokenURL string
		m := newManager(t, cfg)
		m.RegisterCredentialExchanger(toolauth.CredentialTypeOAuth2, funcExchanger{fn: func(_ agent.Context, c *toolauth.Config, cred *toolauth.Credential) (*toolauth.Credential, bool, error) {
			seenTokenURL = c.AuthScheme.Flows.AuthorizationCode.TokenURL
			return cred, false, nil
		}})

		cred, err := m.GetAuthCredential(newToolContextWithClock(t, svc, func() time.Time { return fixedNow }))
		if err != nil {
			t.Fatalf("GetAuthCredential() error = %v", err)
		}
		if got := accessToken(cred); got != "valid-access" {
			t.Errorf("GetAuthCredential() access token = %q, want %q", got, "valid-access")
		}
		if got := metaSrv.count(); got != 1 {
			t.Errorf("metadata requests = %d, want 1", got)
		}
		if seenTokenURL != tokSrv.URL {
			t.Errorf("custom exchanger saw TokenURL = %q, want %q", seenTokenURL, tokSrv.URL)
		}
	})
}

// RequestCredential asks the user with the authorization endpoint discovered
// from the issuer, also when no earlier GetAuthCredential discovered it:
// before any lookup, and after a usable stored token let GetAuthCredential skip
// discovery.
func TestRequestCredential_DiscoversMissingEndpoints(t *testing.T) {
	tests := []struct {
		name     string
		getFirst bool
	}{
		{name: "before any lookup"},
		{name: "after a stored token skipped discovery", getFirst: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			metaSrv := newDiscoveryMetadataServer(t, "https://idp.example/token")
			cfg := discoveryCodeConfig(metaSrv.URL)
			svc := newFakeService()
			svc.put(t, cfg, oauthCred(toolauth.OAuth2Auth{AccessToken: "stored-access"}))
			ctx := newToolContext(t, svc)
			m := newManager(t, cfg)
			if tt.getFirst {
				cred, err := m.GetAuthCredential(ctx)
				if err != nil || accessToken(cred) != "stored-access" {
					t.Fatalf("GetAuthCredential() = %q, %v, want %q, nil", accessToken(cred), err, "stored-access")
				}
				if got := metaSrv.count(); got != 0 {
					t.Fatalf("metadata requests after GetAuthCredential = %d, want 0", got)
				}
			}

			if err := m.RequestCredential(ctx); err != nil {
				t.Fatalf("RequestCredential() error = %v", err)
			}

			req, ok := ctx.actions.RequestedAuthConfigs["call-1"]
			if !ok {
				t.Fatalf("RequestedAuthConfigs has no entry for call-1")
			}
			if got, want := req.AuthScheme.Flows.AuthorizationCode.AuthorizationURL, metaSrv.URL+"/auth"; got != want {
				t.Errorf("requested AuthorizationURL = %q, want %q", got, want)
			}
		})
	}
}
