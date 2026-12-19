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

package openapitoolset_test

import (
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"log"
	"log/slog"
	"maps"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/adk/v2/tool/openapitoolset"
	"google.golang.org/adk/v2/tool/toolauth"
)

// saScheme is the scheme of the service-account tests; its token URL is
// never contacted.
var saScheme = toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2, Flows: &toolauth.OAuthFlows{ClientCredentials: &toolauth.OAuthFlow{
	TokenURL: "https://oauth2.mtls.googleapis.com/token", Scopes: map[string]string{},
}}}

// saPrivateKey is one RSA key in PEM form for every service-account test.
var saPrivateKey = sync.OnceValue(func() string {
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		panic(err)
	}
	der, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		panic(err)
	}
	return string(pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der}))
})

// saKeyID is the private key ID of saKey.
const saKeyID = "sa-key-id"

// saKey is a service-account key whose token URI is srv's /token.
func saKey(srv *credServer) *toolauth.ServiceAccountCredential {
	return &toolauth.ServiceAccountCredential{
		Type: "service_account", ProjectID: "p", PrivateKeyID: saKeyID, PrivateKey: saPrivateKey(),
		ClientEmail: "sa@p.iam.gserviceaccount.com", ClientID: "1", TokenURI: srv.URL + "/token",
	}
}

// saCred is a serviceAccount credential for sa.
func saCred(sa toolauth.ServiceAccount) *toolauth.Credential {
	return &toolauth.Credential{AuthType: toolauth.CredentialTypeServiceAccount, ServiceAccount: &sa}
}

// useADC makes Application Default Credentials read a key file for srv's
// /token holding extra fields, and isolates them from the machine's own.
func useADC(t *testing.T, srv *credServer, extra map[string]string) {
	t.Helper()
	k := saKey(srv)
	file := map[string]string{
		"type": k.Type, "private_key_id": k.PrivateKeyID, "private_key": k.PrivateKey,
		"client_email": k.ClientEmail, "client_id": k.ClientID, "token_uri": k.TokenURI,
	}
	maps.Copy(file, extra)
	b, err := json.Marshal(file)
	if err != nil {
		t.Fatal(err)
	}
	writeADCFile(t, b)
}

func writeADCFile(t *testing.T, content []byte) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "adc.json")
	if err := os.WriteFile(path, content, 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", path)
	t.Setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "")
	t.Setenv("GOOGLE_CLOUD_PROJECT", "")
	t.Setenv("GOOGLE_CLOUD_UNIVERSE_DOMAIN", "")
	t.Setenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", "false")
	t.Setenv("GOOGLE_AUTH_TRUST_BOUNDARY_ENABLED", "")
}

// saTokenBody is a token endpoint answer carrying access token at.
func saTokenBody(at string) tokenReply {
	return tokenReply{status: http.StatusOK, body: `{"access_token":"` + at + `","token_type":"Bearer","expires_in":3600}`}
}

// idToken is the ID token the endpoint mints: a JWT for https://svc that
// expires in 2100. Its signature is not checked.
var idToken = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9." +
	base64.RawURLEncoding.EncodeToString([]byte(`{"aud":"https://svc","exp":4102444800,"iat":1795435200}`)) + ".c2ln"

// saServer is a credServer whose /token endpoint mints service-account
// tokens, answering with script.token in order (saTokenBody("sa1") once used
// up), and whose API logs "api <Authorization> project=<x-goog-user-project>
// tenant=<X-Tenant>", "-" standing for a missing header, before answering
// with script.api. The token endpoint logs "satoken scope=<scope>" or
// "satoken audience=<target_audience>" from the signed assertion. With gate
// set, a token request waits until gate is closed.
func saServer(t *testing.T, script credScript, gate chan struct{}) *credServer {
	t.Helper()
	nToken := 0
	return newHookedCredServer(t, script, func(s *credServer, w http.ResponseWriter, r *http.Request) bool {
		if r.URL.Path != "/token" {
			s.note("api " + orDash(r.Header.Get("Authorization")) + " project=" + orDash(r.Header.Get("X-Goog-User-Project")) + " tenant=" + orDash(r.Header.Get("X-Tenant")))
			s.mu.Lock()
			reply := apiReply{status: http.StatusOK, body: `{"ok":true}`}
			if s.nAPI < len(s.script.api) {
				reply = s.script.api[s.nAPI]
			}
			s.nAPI++
			s.mu.Unlock()
			w.WriteHeader(reply.status)
			_, _ = io.WriteString(w, reply.body)
			return true
		}
		body, _ := io.ReadAll(r.Body)
		form, _ := url.ParseQuery(string(body))
		claims := assertionClaims(form.Get("assertion"))
		if aud, ok := claims["target_audience"].(string); ok {
			s.note("satoken audience=" + aud)
		} else {
			scope, _ := claims["scope"].(string)
			s.note("satoken scope=" + scope)
		}
		s.mu.Lock()
		reply := saTokenBody("sa1")
		if nToken < len(s.script.token) {
			reply = s.script.token[nToken]
		}
		nToken++
		s.mu.Unlock()
		s.tokenArrived <- struct{}{}
		if gate != nil {
			select {
			case <-gate:
			case <-r.Context().Done():
				return true
			}
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(reply.status)
		_, _ = io.WriteString(w, reply.body)
		return true
	})
}

func orDash(v string) string {
	if v == "" {
		return "-"
	}
	return v
}

// assertionClaims returns the claims of the signed JWT a service-account
// token request carries, or nil when it has none.
func assertionClaims(jwt string) map[string]any {
	parts := strings.Split(jwt, ".")
	if len(parts) != 3 {
		return nil
	}
	payload, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return nil
	}
	var claims map[string]any
	if err := json.Unmarshal(payload, &claims); err != nil {
		return nil
	}
	return claims
}

// saTool is a standalone tool calling GET /x on srv with cred under saScheme.
func saTool(t *testing.T, srv *credServer, cred *toolauth.Credential) *openapitoolset.RESTAPITool {
	t.Helper()
	return srv.tool(t, saScheme, cred)
}

func TestRun_ServiceAccountExplicitKey(t *testing.T) {
	for _, tc := range []struct {
		name    string
		keyType string
	}{
		{name: "key file type", keyType: "service_account"},
		{name: "empty type", keyType: ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := saServer(t, credScript{}, nil)
			key := saKey(srv)
			key.Type = tc.keyType
			rt := saTool(t, srv, saCred(toolauth.ServiceAccount{ServiceAccountCredential: key, Scopes: []string{"s1", "s2"}}))
			ctx := credCtx(t, srv, credCtxOptions{})
			got, err := rt.Run(ctx, map[string]any{})
			wantResult(t, got, err, okResult)
			srv.wantLog(t, "satoken scope=s1 s2", "api Bearer sa1 project=- tenant=-")
			wantDelta(t, ctx, nil)
		})
	}
}

func TestRun_ServiceAccountADC(t *testing.T) {
	for _, tc := range []struct {
		name    string
		file    map[string]string
		scopes  []string
		wantLog []string
	}{
		{
			name: "quota project and project", file: map[string]string{"quota_project_id": "qp", "project_id": "pp"},
			wantLog: []string{"satoken scope=https://www.googleapis.com/auth/cloud-platform", "api Bearer sa1 project=qp tenant=-"},
		},
		{
			name: "project only", file: map[string]string{"project_id": "pp"},
			wantLog: []string{"satoken scope=https://www.googleapis.com/auth/cloud-platform", "api Bearer sa1 project=pp tenant=-"},
		},
		{
			name:    "neither",
			wantLog: []string{"satoken scope=https://www.googleapis.com/auth/cloud-platform", "api Bearer sa1 project=- tenant=-"},
		},
		{
			name: "named scope", file: map[string]string{"project_id": "pp"}, scopes: []string{"s1"},
			wantLog: []string{"satoken scope=s1", "api Bearer sa1 project=pp tenant=-"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := saServer(t, credScript{}, nil)
			useADC(t, srv, tc.file)
			rt := saTool(t, srv, saCred(toolauth.ServiceAccount{UseDefaultCredential: true, Scopes: tc.scopes}))
			got, err := rt.Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
			wantResult(t, got, err, okResult)
			srv.wantLog(t, tc.wantLog...)
		})
	}

	t.Run("no default slog output under debug logging", func(t *testing.T) {
		srv := saServer(t, credScript{}, nil)
		useADC(t, srv, map[string]string{"project_id": "pp"})
		t.Setenv("GOOGLE_SDK_GO_LOGGING_LEVEL", "debug")
		// slog.SetDefault also redirects the log package's output and flags,
		// and restoring the built-in default logger does not undo that.
		prev, prevWriter, prevFlags := slog.Default(), log.Writer(), log.Flags()
		rec := &recordingSlogHandler{}
		slog.SetDefault(slog.New(rec))
		t.Cleanup(func() {
			slog.SetDefault(prev)
			log.SetOutput(prevWriter)
			log.SetFlags(prevFlags)
		})
		rt := saTool(t, srv, saCred(toolauth.ServiceAccount{UseDefaultCredential: true}))
		got, err := rt.Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
		wantResult(t, got, err, okResult)
		rec.mu.Lock()
		n := len(rec.records)
		rec.mu.Unlock()
		if n != 0 {
			t.Errorf("default slog received %d records during ADC exchange, want 0", n)
		}
	})
}

type recordingSlogHandler struct {
	mu      sync.Mutex
	records []slog.Record
}

func (h *recordingSlogHandler) Enabled(context.Context, slog.Level) bool { return true }
func (h *recordingSlogHandler) Handle(_ context.Context, r slog.Record) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.records = append(h.records, r)
	return nil
}
func (h *recordingSlogHandler) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *recordingSlogHandler) WithGroup(string) slog.Handler      { return h }

func TestRun_ServiceAccountIDToken(t *testing.T) {
	idReply := tokenReply{status: http.StatusOK, body: `{"id_token":"` + idToken + `"}`}
	wantLog := []string{"satoken audience=https://svc", "api Bearer " + idToken + " project=- tenant=-"}

	t.Run("explicit key without scopes", func(t *testing.T) {
		srv := saServer(t, credScript{token: []tokenReply{idReply}}, nil)
		rt := saTool(t, srv, saCred(toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), UseIDToken: true, Audience: "https://svc"}))
		got, err := rt.Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
		wantResult(t, got, err, okResult)
		srv.wantLog(t, wantLog...)
	})

	t.Run("default credentials", func(t *testing.T) {
		srv := saServer(t, credScript{token: []tokenReply{idReply}}, nil)
		useADC(t, srv, map[string]string{"quota_project_id": "qp"})
		rt := saTool(t, srv, saCred(toolauth.ServiceAccount{UseDefaultCredential: true, UseIDToken: true, Audience: "https://svc"}))
		got, err := rt.Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
		wantResult(t, got, err, okResult)
		srv.wantLog(t, wantLog...)
	})
}

func TestRun_ServiceAccountCache(t *testing.T) {
	explicit := func(srv *credServer, scopes ...string) toolauth.ServiceAccount {
		return toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), Scopes: scopes}
	}

	t.Run("second call reuses the token", func(t *testing.T) {
		srv := saServer(t, credScript{}, nil)
		rt := saTool(t, srv, saCred(explicit(srv, "s1")))
		for range 2 {
			got, err := rt.Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
			wantResult(t, got, err, okResult)
		}
		srv.wantLog(t, "satoken scope=s1", "api Bearer sa1 project=- tenant=-", "api Bearer sa1 project=- tenant=-")
	})

	t.Run("sibling tools of one toolset share it", func(t *testing.T) {
		srv := saServer(t, credScript{}, nil)
		ts := newToolset(t, openapitoolset.Config{Spec: fourOpSpec(srv.URL), AuthScheme: &saScheme, AuthCredential: saCred(explicit(srv, "s1")), AllowPrivateNetworkAccess: true})
		for _, name := range []string{"a", "b"} {
			got, err := mustTool(t, ts, name).Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
			wantResult(t, got, err, okResult)
		}
		srv.wantLog(t, "satoken scope=s1", "api Bearer sa1 project=- tenant=-", "api Bearer sa1 project=- tenant=-")
	})

	for _, tc := range []struct {
		name  string
		token []tokenReply
	}{
		{name: "300 s window", token: []tokenReply{saTokenBody("sa1"), saTokenBody("sa2")}},
		{name: "expiry unknown counts as one hour", token: []tokenReply{
			{status: http.StatusOK, body: `{"access_token":"sa1","token_type":"Bearer"}`},
			{status: http.StatusOK, body: `{"access_token":"sa2","token_type":"Bearer"}`},
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := saServer(t, credScript{token: tc.token}, nil)
			rt := saTool(t, srv, saCred(explicit(srv, "s1")))
			wall := time.Now()
			for _, now := range []time.Time{wall, wall.Add(3200 * time.Second), wall.Add(3400 * time.Second)} {
				got, err := rt.Run(credCtx(t, srv, credCtxOptions{now: now}), map[string]any{})
				wantResult(t, got, err, okResult)
			}
			srv.wantLog(t,
				"satoken scope=s1", "api Bearer sa1 project=- tenant=-", "api Bearer sa1 project=- tenant=-",
				"satoken scope=s1", "api Bearer sa2 project=- tenant=-")
		})
	}

	// A credential stored under the derived key goes through the same
	// cache, so one tool can exchange two service accounts.
	idReply := tokenReply{status: http.StatusOK, body: `{"id_token":"` + idToken + `"}`}
	for _, tc := range []struct {
		name       string
		token      []tokenReply
		configured func(srv *credServer) toolauth.ServiceAccount
		stored     func(srv *credServer) toolauth.ServiceAccount
	}{
		{
			name:       "different scopes",
			token:      []tokenReply{saTokenBody("sa1"), saTokenBody("sa2")},
			configured: func(srv *credServer) toolauth.ServiceAccount { return explicit(srv, "s1") },
			stored:     func(srv *credServer) toolauth.ServiceAccount { return explicit(srv, "s2") },
		},
		{
			name:       "different client email",
			token:      []tokenReply{saTokenBody("sa1"), saTokenBody("sa2")},
			configured: func(srv *credServer) toolauth.ServiceAccount { return explicit(srv, "s1") },
			stored: func(srv *credServer) toolauth.ServiceAccount {
				sa := explicit(srv, "s1")
				sa.ServiceAccountCredential.ClientEmail = "other@p.iam.gserviceaccount.com"
				return sa
			},
		},
		{
			name:       "different private key ID",
			token:      []tokenReply{saTokenBody("sa1"), saTokenBody("sa2")},
			configured: func(srv *credServer) toolauth.ServiceAccount { return explicit(srv, "s1") },
			stored: func(srv *credServer) toolauth.ServiceAccount {
				sa := explicit(srv, "s1")
				sa.ServiceAccountCredential.PrivateKeyID = "other-key-id"
				return sa
			},
		},
		{
			name:  "different audience",
			token: []tokenReply{idReply, idReply},
			configured: func(srv *credServer) toolauth.ServiceAccount {
				return toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), UseIDToken: true, Audience: "https://svc"}
			},
			stored: func(srv *credServer) toolauth.ServiceAccount {
				return toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), UseIDToken: true, Audience: "https://other"}
			},
		},
		{
			name:       "ID token vs access token",
			token:      []tokenReply{saTokenBody("sa1"), idReply},
			configured: func(srv *credServer) toolauth.ServiceAccount { return explicit(srv, "s1") },
			stored: func(srv *credServer) toolauth.ServiceAccount {
				return toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), UseIDToken: true, Audience: "https://svc"}
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := saServer(t, credScript{token: tc.token}, nil)
			configured := saCred(tc.configured(srv))
			rt := saTool(t, srv, configured)
			got, err := rt.Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
			wantResult(t, got, err, okResult)
			key, err := (&toolauth.Config{AuthScheme: saScheme, RawAuthCredential: configured}).Key()
			if err != nil {
				t.Fatal(err)
			}
			storeKey := strings.TrimPrefix(key, "adk_") + "_existing_exchanged_credential"
			got, err = rt.Run(credCtx(t, srv, credCtxOptions{state: map[string]any{storeKey: *saCred(tc.stored(srv))}}), map[string]any{})
			wantResult(t, got, err, okResult)
			if _, token := srv.counts(); token != 2 {
				t.Errorf("server saw %d token requests, want 2; log %v", token, srv.log())
			}
		})
	}

	t.Run("a 401 does not evict", func(t *testing.T) {
		srv := saServer(t, credScript{api: []apiReply{unauthorized("no")}}, nil)
		rt := saTool(t, srv, saCred(explicit(srv, "s1")))
		ctx := credCtx(t, srv, credCtxOptions{})
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, statusErr("x", 401, "no"))
		wantRequested(t, ctx, 0)
		got, err = rt.Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
		wantResult(t, got, err, okResult)
		srv.wantLog(t, "satoken scope=s1", "api Bearer sa1 project=- tenant=-", "api Bearer sa1 project=- tenant=-")
	})

	t.Run("separate toolsets do not share", func(t *testing.T) {
		srv := saServer(t, credScript{}, nil)
		for range 2 {
			ts := newToolset(t, openapitoolset.Config{Spec: fourOpSpec(srv.URL), AuthScheme: &saScheme, AuthCredential: saCred(explicit(srv, "s1")), AllowPrivateNetworkAccess: true})
			got, err := mustTool(t, ts, "a").Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
			wantResult(t, got, err, okResult)
		}
		if _, token := srv.counts(); token != 2 {
			t.Errorf("server saw %d token requests, want 2", token)
		}
	})
}

func TestRun_ServiceAccountConcurrentExchange(t *testing.T) {
	t.Run("one exchange for concurrent misses", func(t *testing.T) {
		gate := make(chan struct{})
		srv := saServer(t, credScript{}, gate)
		rt := saTool(t, srv, saCred(toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), Scopes: []string{"s1"}}))
		ctxs := sharedSession(t, srv, credCtxOptions{}, "app", "user", "", 8)
		var wg sync.WaitGroup
		errs := make(chan error, 8)
		for _, ctx := range ctxs {
			wg.Go(func() {
				got, err := rt.Run(ctx, map[string]any{})
				if err == nil && got["ok"] != true {
					err = errors.New("unexpected result")
				}
				errs <- err
			})
		}
		<-srv.tokenArrived
		// The fact checked is that no second exchange starts while the first
		// is held; 300 ms bounds the wait for one.
		select {
		case <-srv.tokenArrived:
			t.Error("a second token request arrived while the first was in flight")
		case <-time.After(300 * time.Millisecond):
		}
		close(gate)
		wg.Wait()
		close(errs)
		for err := range errs {
			if err != nil {
				t.Errorf("Run() error = %v", err)
			}
		}
		api, token := srv.counts()
		if api != 8 || token != 1 {
			t.Errorf("server saw %d API and %d token requests, want 8 and 1", api, token)
		}
		for _, e := range srv.log()[1:] {
			if e != "api Bearer sa1 project=- tenant=-" {
				t.Errorf("API request %q, want Bearer sa1", e)
			}
		}
	})

	t.Run("a waiter returns when its context ends", func(t *testing.T) {
		gate := make(chan struct{})
		srv := saServer(t, credScript{}, gate)
		rt := saTool(t, srv, saCred(toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), Scopes: []string{"s1"}}))
		first := make(chan error, 1)
		firstCtx := credCtx(t, srv, credCtxOptions{})
		go func() {
			_, err := rt.Run(firstCtx, map[string]any{})
			first <- err
		}()
		<-srv.tokenArrived
		base, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
		defer cancel()
		waiterCtx := credCtx(t, srv, credCtxOptions{base: base})
		waiter := make(chan error, 1)
		go func() {
			_, err := rt.Run(waiterCtx, map[string]any{})
			waiter <- err
		}()
		select {
		case err := <-waiter:
			if !errors.Is(err, context.DeadlineExceeded) {
				t.Errorf("waiter Run() error = %v, want %v", err, context.DeadlineExceeded)
			}
		case <-time.After(5 * time.Second):
			t.Error("waiter Run() did not return within 5 s of its context ending")
		}
		close(gate)
		if err := <-first; err != nil {
			t.Fatalf("first Run() error = %v", err)
		}
		got, err := rt.Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
		wantResult(t, got, err, okResult)
		srv.wantLog(t, "satoken scope=s1", "api Bearer sa1 project=- tenant=-", "api Bearer sa1 project=- tenant=-")
	})

	t.Run("a waiter exchanges itself when the first caller's context ends", func(t *testing.T) {
		gate := make(chan struct{})
		srv := saServer(t, credScript{}, gate)
		openGate := sync.OnceFunc(func() { close(gate) })
		t.Cleanup(openGate)
		rt := saTool(t, srv, saCred(toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), Scopes: []string{"s1"}}))
		firstBase, cancelFirst := context.WithCancel(t.Context())
		defer cancelFirst()
		firstCtx := credCtx(t, srv, credCtxOptions{base: firstBase})
		waiterCtx := credCtx(t, srv, credCtxOptions{})
		first := make(chan error, 1)
		go func() {
			_, err := rt.Run(firstCtx, map[string]any{})
			first <- err
		}()
		<-srv.tokenArrived
		waiter := make(chan error, 1)
		go func() {
			got, err := rt.Run(waiterCtx, map[string]any{})
			if err == nil && got["ok"] != true {
				err = fmt.Errorf("unexpected result %v", got)
			}
			waiter <- err
		}()
		// 200 ms lets the waiter queue behind the held exchange.
		time.Sleep(200 * time.Millisecond)
		cancelFirst()
		select {
		case err := <-first:
			if !errors.Is(err, context.Canceled) {
				t.Errorf("first Run() error = %v, want %v", err, context.Canceled)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("first Run() did not return within 2 s of its context ending")
		}
		select {
		case <-srv.tokenArrived:
		case <-time.After(2 * time.Second):
			t.Fatal("the waiter made no token request of its own")
		}
		openGate()
		if err := <-waiter; err != nil {
			t.Errorf("waiter Run() error = %v", err)
		}
		srv.wantLog(t, "satoken scope=s1", "satoken scope=s1", "api Bearer sa1 project=- tenant=-")
	})
}

func TestRun_ServiceAccountHungTokenEndpoint(t *testing.T) {
	idReply := tokenReply{status: http.StatusOK, body: `{"id_token":"` + idToken + `"}`}
	tests := []struct {
		name    string
		cred    func(t *testing.T, srv *credServer) *toolauth.Credential
		token   []tokenReply
		wantLog []string
	}{
		{
			name: "explicit key",
			cred: func(_ *testing.T, srv *credServer) *toolauth.Credential {
				return saCred(toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), Scopes: []string{"s1"}})
			},
			wantLog: []string{"satoken scope=s1", "satoken scope=s1", "api Bearer sa1 project=- tenant=-"},
		},
		{
			name: "default credentials",
			cred: func(t *testing.T, srv *credServer) *toolauth.Credential {
				useADC(t, srv, nil)
				return saCred(toolauth.ServiceAccount{UseDefaultCredential: true, Scopes: []string{"s1"}})
			},
			wantLog: []string{"satoken scope=s1", "satoken scope=s1", "api Bearer sa1 project=- tenant=-"},
		},
		{
			name: "ID token from explicit key",
			cred: func(_ *testing.T, srv *credServer) *toolauth.Credential {
				return saCred(toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), UseIDToken: true, Audience: "https://svc"})
			},
			token:   []tokenReply{idReply, idReply},
			wantLog: []string{"satoken audience=https://svc", "satoken audience=https://svc", "api Bearer " + idToken + " project=- tenant=-"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gate := make(chan struct{})
			srv := saServer(t, credScript{token: tc.token}, gate)
			openGate := sync.OnceFunc(func() { close(gate) })
			t.Cleanup(openGate)
			rt := saTool(t, srv, tc.cred(t, srv))
			base, cancel := context.WithTimeout(t.Context(), 300*time.Millisecond)
			defer cancel()
			ctx := credCtx(t, srv, credCtxOptions{base: base})
			done := make(chan error, 1)
			go func() {
				_, err := rt.Run(ctx, map[string]any{})
				done <- err
			}()
			select {
			case err := <-done:
				if !errors.Is(err, context.DeadlineExceeded) || !errors.Is(err, openapitoolset.ErrMissingAuthCredential) {
					t.Errorf("Run() error = %v, want %v wrapping %v", err, openapitoolset.ErrMissingAuthCredential, context.DeadlineExceeded)
				}
			case <-time.After(2 * time.Second):
				t.Fatal("Run() with a 300 ms context did not return within 2 s")
			}
			// The next call exchanges again: the hung exchange holds no
			// entry, and its abandoned request cannot complete into the cache.
			openGate()
			got, err := rt.Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
			wantResult(t, got, err, okResult)
			srv.wantLog(t, tc.wantLog...)
		})
	}
}

func TestRun_ServiceAccountExchangeFailure(t *testing.T) {
	tests := []struct {
		name      string
		cred      func(srv *credServer) *toolauth.Credential
		adc       []byte
		token     []tokenReply
		wantToken int
	}{
		{
			name: "explicit key without scopes",
			cred: func(srv *credServer) *toolauth.Credential {
				return saCred(toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv)})
			},
		},
		{
			name: "token endpoint refuses", token: []tokenReply{{status: 400, body: `{"error":"invalid_grant"}`}}, wantToken: 1,
			cred: func(srv *credServer) *toolauth.Credential {
				return saCred(toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), Scopes: []string{"s1"}})
			},
		},
		{
			name: "ID token endpoint refuses", token: []tokenReply{{status: 400, body: `{"error":"invalid_grant"}`}}, wantToken: 1,
			cred: func(srv *credServer) *toolauth.Credential {
				return saCred(toolauth.ServiceAccount{ServiceAccountCredential: saKey(srv), UseIDToken: true, Audience: "https://svc"})
			},
		},
		{
			name: "default credentials file is not JSON", adc: []byte("{not json"),
			cred: func(*credServer) *toolauth.Credential {
				return saCred(toolauth.ServiceAccount{UseDefaultCredential: true})
			},
		},
		{
			name: "no service account",
			cred: func(*credServer) *toolauth.Credential {
				return &toolauth.Credential{AuthType: toolauth.CredentialTypeServiceAccount}
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := saServer(t, credScript{token: tc.token}, nil)
			if tc.adc != nil {
				writeADCFile(t, tc.adc)
			}
			rt := saTool(t, srv, tc.cred(srv))
			ctx := credCtx(t, srv, credCtxOptions{})
			got, err := rt.Run(ctx, map[string]any{})
			if got != nil || !errors.Is(err, openapitoolset.ErrMissingAuthCredential) {
				t.Fatalf("Run() = %v, %v, want nil, error %v", got, err, openapitoolset.ErrMissingAuthCredential)
			}
			if msg := err.Error(); strings.Contains(msg, "BEGIN PRIVATE KEY") || strings.Contains(msg, saKeyID) {
				t.Errorf("Run() error quotes key material: %q", msg)
			}
			if api, token := srv.counts(); api != 0 || token != tc.wantToken {
				t.Errorf("server saw %d API and %d token requests, want 0 and %d", api, token, tc.wantToken)
			}
			wantDelta(t, ctx, nil)
		})
	}
}

func TestRun_ServiceAccountKeepsConfiguredHeaders(t *testing.T) {
	tenant := &toolauth.HTTPAuth{AdditionalHeaders: map[string]string{"X-Tenant": "t1"}}

	t.Run("service account", func(t *testing.T) {
		srv := saServer(t, credScript{}, nil)
		useADC(t, srv, map[string]string{"quota_project_id": "qp"})
		cred := saCred(toolauth.ServiceAccount{UseDefaultCredential: true})
		cred.HTTP = tenant
		got, err := saTool(t, srv, cred).Run(credCtx(t, srv, credCtxOptions{}), map[string]any{})
		wantResult(t, got, err, okResult)
		srv.wantLog(t, "satoken scope=https://www.googleapis.com/auth/cloud-platform", "api Bearer sa1 project=qp tenant=t1")
	})

	t.Run("OAuth2 answer", func(t *testing.T) {
		srv := saServer(t, credScript{}, nil)
		rt := newTool(t, openapitoolset.ToolConfig{
			Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/x", Method: "get"}, Operation: map[string]any{},
			AuthScheme: &oauth2Scheme, CredentialKey: "my_key", AllowPrivateNetworkAccess: true,
			AuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{ClientID: "cid", ClientSecret: "csecret"}, HTTP: tenant},
		})
		ctx := credCtx(t, srv, credCtxOptions{})
		if err := ctx.State().Set("temp:my_key", userAnswer("at1")); err != nil {
			t.Fatalf("State().Set() error = %v", err)
		}
		got, err := rt.Run(ctx, map[string]any{})
		wantResult(t, got, err, okResult)
		srv.wantLog(t, "api Bearer at1 project=- tenant=t1")
	})
}
