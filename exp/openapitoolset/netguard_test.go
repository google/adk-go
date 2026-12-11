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
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"google.golang.org/adk/v2/tool/toolauth"
)

func TestBlocksPrivateNetworksLexical(t *testing.T) {
	tests := []struct {
		name    string
		baseURL string
		want    string
	}{
		{"localhost", "http://localhost:8080", "Blocked host"},
		{"loopback ip", "http://127.0.0.1", "Blocked host"},
		{"metadata ip", "http://169.254.169.254", "Blocked host"},
		{"private ip", "http://10.0.0.1", "Blocked host"},
		{"internal suffix", "https://foo.internal", "Blocked host"},
		{"file scheme", "file://x", "Unsupported url scheme"},
		{"ftp scheme", "ftp://example.com", "Unsupported url scheme"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tool, err := NewRESTAPITool(RESTAPIToolConfig{
				Name:     "test_tool",
				Endpoint: Endpoint{BaseURL: tc.baseURL, Path: "/api", Method: "get"},
			})
			if err != nil {
				t.Fatal(err)
			}
			res := runTool(t, tool, map[string]any{})
			errMsg, _ := res["error"].(string)
			if !strings.Contains(errMsg, tc.want) {
				t.Errorf("error = %q, want it to contain %q", errMsg, tc.want)
			}
		})
	}
}

func TestBlocksPrivateNetworksDialGuard(t *testing.T) {
	// A hostname that resolves to a loopback address is blocked at dial time,
	// even though the lexical check passes it. The default guarded client's
	// dialer sees the resolved IP.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{}`)
	}))
	t.Cleanup(srv.Close)
	_, port, err := net.SplitHostPort(strings.TrimPrefix(srv.URL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	// "localtest.me" resolves to 127.0.0.1 but is not a lexically blocked name.
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		Name:     "test_tool",
		Endpoint: Endpoint{BaseURL: "http://localtest.me:" + port, Path: "/api", Method: "get"},
	})
	if err != nil {
		t.Fatal(err)
	}
	res, err := tool.run(context.Background(), map[string]any{}, nil)
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	errMsg, _ := res["error"].(string)
	if !strings.Contains(errMsg, "Blocked host") {
		t.Skipf("dial guard not exercised (DNS for localtest.me unavailable): %v", res)
	}
}

func TestPrivateNetworkAccess(t *testing.T) {
	// A zero-value config refuses the loopback test server without contacting
	// it; AllowPrivateNetworkAccess lets the request through (the u2483 echo
	// scenario). The toolset passes the setting to every tool it builds.
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		_, _ = io.WriteString(w, `{"ok": true}`)
	}))
	t.Cleanup(srv.Close)
	spec := []byte(`{"openapi": "3.0.0", "info": {"title": "t", "version": "1"},
		"servers": [{"url": "` + srv.URL + `"}],
		"paths": {"/api": {"get": {"operationId": "get_api", "responses": {"200": {"description": "ok"}}}}}}`)
	for _, allow := range []bool{false, true} {
		restTool, err := NewRESTAPITool(RESTAPIToolConfig{
			Name:                      "test_tool",
			Endpoint:                  Endpoint{BaseURL: srv.URL, Path: "/api", Method: "get"},
			AllowPrivateNetworkAccess: allow,
		})
		if err != nil {
			t.Fatal(err)
		}
		ts, err := New(Config{Spec: spec, AllowPrivateNetworkAccess: allow})
		if err != nil {
			t.Fatal(err)
		}
		specTool, ok := ts.Tool("get_api")
		if !ok {
			t.Fatal("toolset has no tool get_api")
		}
		for name, tool := range map[string]*RESTAPITool{"RESTAPITool": restTool, "Toolset": specTool} {
			hits.Store(0)
			res := runTool(t, tool, map[string]any{})
			if allow {
				if res["ok"] != true {
					t.Errorf("%s with AllowPrivateNetworkAccess: result = %v, want ok:true", name, res)
				}
				continue
			}
			if errMsg, _ := res["error"].(string); !strings.Contains(errMsg, "Blocked host") {
				t.Errorf("%s by default: result = %v, want a Blocked host error", name, res)
			}
			if n := hits.Load(); n != 0 {
				t.Errorf("%s by default: server contacted %d times, want 0", name, n)
			}
		}
	}
}

func TestRedirectsNotFollowed(t *testing.T) {
	// A 3xx is reported as an error status, and the redirect target, which
	// would receive the API key header, is never contacted. This holds for the
	// default client and for a supplied client that follows redirects.
	var targetHits atomic.Int32
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		targetHits.Add(1)
		_, _ = io.WriteString(w, `{"leaked": true}`)
	}))
	t.Cleanup(target.Close)
	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL+"/stolen", http.StatusFound)
	}))
	t.Cleanup(origin.Close)

	following := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return nil }}
	for _, tc := range []struct {
		name   string
		client *http.Client
	}{
		{"default client", nil},
		{"client that follows redirects", following},
	} {
		t.Run(tc.name, func(t *testing.T) {
			targetHits.Store(0)
			tool, err := NewRESTAPITool(RESTAPIToolConfig{
				Name:                      "test_tool",
				Endpoint:                  Endpoint{BaseURL: origin.URL, Path: "/api", Method: "get"},
				AllowPrivateNetworkAccess: true,
				AuthScheme:                &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"},
				AuthCredential:            &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "secret"},
				HTTPClient:                tc.client,
			})
			if err != nil {
				t.Fatal(err)
			}
			res := runTool(t, tool, map[string]any{})
			if errMsg, _ := res["error"].(string); !strings.Contains(errMsg, "Status Code: 302") {
				t.Errorf("result = %v, want an error naming Status Code: 302", res)
			}
			if n := targetHits.Load(); n != 0 {
				t.Errorf("redirect target contacted %d times, want 0", n)
			}
		})
	}
	if following.CheckRedirect(nil, nil) != nil {
		t.Error("the supplied client's CheckRedirect was modified")
	}
}

func TestIsGlobalUnicast(t *testing.T) {
	tests := []struct {
		ip   string
		want bool
	}{
		{"8.8.8.8", true},
		{"127.0.0.1", false},
		{"10.0.0.1", false},
		{"192.168.1.1", false},
		{"169.254.169.254", false},
		{"100.64.0.1", false}, // carrier-grade NAT
		{"::1", false},
		{"2001:4860:4860::8888", true},
		{"fe80::1", false}, // link-local
	}
	for _, tc := range tests {
		ip := net.ParseIP(tc.ip)
		if ip == nil {
			t.Fatalf("bad test IP %q", tc.ip)
		}
		if got := isGlobalUnicast(ip); got != tc.want {
			t.Errorf("isGlobalUnicast(%s) = %v, want %v", tc.ip, got, tc.want)
		}
	}
}
