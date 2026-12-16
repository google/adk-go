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

package agentregistry

import (
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/clientcert/clientcerttest"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/tool"
)

const (
	mcpToolName   = "get_data"
	mcpServerName = "projects/p/locations/l/mcpServers/data"
	// googleAPIsMCPURL is the MCP endpoint googleAPIsServer serves.
	googleAPIsMCPURL = "https://mcp.googleapis.com/mcp"
)

// TestMCPToolset_E2E is an end-to-end round trip: a real in-process MCP server
// over streamable HTTP is fronted by a faked registry record, and MCPToolset
// resolves that record, connects over the resolved endpoint, and lists the
// server's tools. It exercises endpoint resolution, the streamable-HTTP
// transport wiring, and egress-client selection: the registry client's
// credentials go to an https://*.googleapis.com endpoint and not to another
// host (adk-python test_get_mcp_toolset_auth_headers, :726, cases 1 and 2;
// TestIsGoogleAPI and TestEgressClient cover cases 3 and 4).
func TestMCPToolset_E2E(t *testing.T) {
	t.Run("resolves the record and lists the server's tools", func(t *testing.T) {
		h, _ := newMCPHandler(t)
		mcpSrv := httptest.NewServer(h)
		t.Cleanup(mcpSrv.Close)

		regSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if err := json.NewEncoder(w).Encode(mcpRecord(mcpSrv.URL)); err != nil {
				t.Errorf("encoding registry record: %v", err)
			}
		}))
		t.Cleanup(regSrv.Close)

		if names := listTools(t, newTestClient(regSrv)); !slices.Contains(names, mcpToolName) {
			t.Errorf("Tools() = %v, want it to contain %q", names, mcpToolName)
		}
	})

	t.Run("no option keeps the registry client's credentials off another host", func(t *testing.T) {
		h, seen := newMCPHandler(t)
		mcpSrv := httptest.NewServer(h)
		t.Cleanup(mcpSrv.Close)
		c := &Client{
			requester:  recordRequester{rec: mcpRecord(mcpSrv.URL)},
			httpClient: &http.Client{Transport: &bearerTransport{token: "registry-token"}},
		}

		listTools(t, c)

		headers := seen()
		if len(headers) == 0 {
			t.Fatal("the MCP server received no request")
		}
		for i, hdr := range headers {
			if _, ok := hdr["Authorization"]; ok {
				t.Errorf("request %d carried an Authorization header, want none", i)
			}
		}
	})

	t.Run("WithMCPHTTPClient and WithMCPHeaders reach the server", func(t *testing.T) {
		h, seen := newMCPHandler(t)
		mcpSrv := httptest.NewServer(h)
		t.Cleanup(mcpSrv.Close)
		c := &Client{requester: recordRequester{rec: mcpRecord(mcpSrv.URL)}}
		rec := &recordingTransport{}

		listTools(t, c, WithMCPHTTPClient(&http.Client{Transport: rec}), WithMCPHeaders(map[string]string{"X-Caller": "set"}))

		headers := seen()
		if got := rec.requests(); len(headers) == 0 || got != len(headers) {
			t.Errorf("the caller's client sent %d requests and the MCP server received %d, want the same nonzero count", got, len(headers))
		}
		for i, hdr := range headers {
			if hdr.Get("X-Caller") != "set" {
				t.Errorf("request %d lacks the header from WithMCPHeaders", i)
			}
		}
	})

	t.Run("a googleapis endpoint with no option carries the registry client's credentials", func(t *testing.T) {
		h, seen := newMCPHandler(t)
		tr := googleAPIsServer(t, h)
		// Keeps a regression that skips the registry client offline.
		useDefaultTransport(t, tr)
		c := &Client{
			requester:  recordRequester{rec: mcpRecord(googleAPIsMCPURL)},
			httpClient: &http.Client{Transport: &bearerTransport{base: tr, token: "registry-token"}},
		}

		listTools(t, c)

		headers := seen()
		if len(headers) == 0 {
			t.Fatal("the MCP server received no request")
		}
		for i, hdr := range headers {
			if hdr.Get("Authorization") != "Bearer registry-token" {
				t.Errorf("request %d does not carry the registry client's bearer token", i)
			}
		}
	})
}

// TestMCPToolset_RegistryAuthorizationBeatsHeaders pins the header precedence
// doc.go states: on a googleapis endpoint, the Authorization header of the
// registry's ADC client wins over one set with WithMCPHeaders, while other
// headers from WithMCPHeaders still arrive. adk-python lets a registry-level
// header provider replace the ADC bearer (test_get_mcp_toolset_auth_headers,
// :726, case 5); Go has no such provider, a difference egressClient declares.
func TestMCPToolset_RegistryAuthorizationBeatsHeaders(t *testing.T) {
	clientcerttest.ADC(t) // its token server answers "token"
	h, seen := newMCPHandler(t)
	useDefaultTransport(t, googleAPIsServer(t, h))
	c := newADCClient(t)

	listTools(t, c, WithMCPHeaders(map[string]string{"Authorization": "Bearer caller-token", "X-Caller": "set"}))

	headers := seen()
	if len(headers) == 0 {
		t.Fatal("the MCP server received no request")
	}
	for i, hdr := range headers {
		if hdr.Get("Authorization") != "Bearer token" {
			t.Errorf("request %d does not carry the bearer token from the fake ADC", i)
		}
		if hdr.Get("X-Caller") != "set" {
			t.Errorf("request %d lacks the header from WithMCPHeaders", i)
		}
	}
}

// TestMCPToolset_GoogleAPIsEgressSendsQuotaProject pins a declared difference
// from adk-python, whose MCP egress headers never carry x-goog-user-project
// (test_get_auth_headers, :984). Go's MCP egress to googleapis reuses the
// registry's ADC client, whose transport, from google.golang.org/api, sets
// X-Goog-User-Project from GOOGLE_CLOUD_QUOTA_PROJECT or the credentials'
// quota_project_id. No ADK code sets the header, so this test pins the
// dependency's behavior.
func TestMCPToolset_GoogleAPIsEgressSendsQuotaProject(t *testing.T) {
	clientcerttest.ADC(t) // blanks GOOGLE_CLOUD_QUOTA_PROJECT, so set it after
	// Read when New builds the client.
	t.Setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "quota-project")
	h, seen := newMCPHandler(t)
	useDefaultTransport(t, googleAPIsServer(t, h))
	c := newADCClient(t)

	listTools(t, c)

	headers := seen()
	if len(headers) == 0 {
		t.Fatal("the MCP server received no request")
	}
	for i, hdr := range headers {
		if got := hdr.Get("X-Goog-User-Project"); got != "quota-project" {
			t.Errorf("request %d X-Goog-User-Project = %q, want quota-project", i, got)
		}
	}
}

// TestMCPToolset_ADCTokenUnderConcurrency pins that MCP egress to googleapis
// shares the registry client's token: a valid or non-expiring token is reused,
// and a missing or expired one is fetched once, however many callers need it
// at the same time (adk-python
// test_valid_credentials_not_rerefreshed_across_mcp_calls, :1002, and
// test_invalid_credentials_refreshed_once_under_concurrency, :1045). The
// behavior comes from the oauth2.ReuseTokenSource in New's client, which holds
// its lock during a fetch. The test catches egress that builds a token source
// of its own.
//
// oauth2 treats a token as expired 10 seconds early, so a token issued for 5
// seconds stands for adk-python's expired and near-expiry cases alike. A token
// with 30 seconds left, which adk-python refreshes under google-auth's larger
// window, is reused here.
func TestMCPToolset_ADCTokenUnderConcurrency(t *testing.T) {
	const callers = 10
	tests := []struct {
		name        string
		expiresIn   []int // per token fetch, the last one repeating; 0 leaves expires_in out
		prime       bool  // fetch a token before the callers start
		wantFetches int32
	}{
		{name: "valid token is reused", expiresIn: []int{3600}, prime: true, wantFetches: 1},
		{name: "non-expiring token is reused", expiresIn: []int{0}, prime: true, wantFetches: 1},
		{name: "missing token is fetched once", expiresIn: []int{3600}, wantFetches: 1},
		{name: "token inside the early-expiry window is refreshed once", expiresIn: []int{5, 3600}, prime: true, wantFetches: 2},
		{name: "token with 30 seconds left is reused", expiresIn: []int{30, 3600}, prime: true, wantFetches: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			fetches := scriptedADC(t, tc.expiresIn...)
			// In this package both effects already hold, since TestMain's
			// PinOff leaves New without a client certificate. The test sets
			// them so that it does not depend on that. The first keeps the
			// refresh on oauth2's synchronous token source. The second, when
			// "true", makes the api library replace the TLS config, which
			// drops the fake server's certificate.
			t.Setenv("GOOGLE_API_GO_EXPERIMENTAL_DISABLE_NEW_AUTH_LIB", "true")
			t.Setenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", "")
			h, seen := newMCPHandler(t)
			useDefaultTransport(t, googleAPIsServer(t, h))
			c := newADCClient(t)

			if tc.prime {
				resp, err := c.httpClient.Get("https://mcp.googleapis.com/")
				if err != nil {
					t.Fatalf("priming Get() error = %v", err)
				}
				_ = resp.Body.Close()
				if got := fetches(); got != 1 {
					t.Fatalf("token fetches after priming = %d, want 1", got)
				}
			}

			before := len(seen())
			toolsets := make([]tool.Toolset, callers)
			defer func() {
				for _, ts := range toolsets {
					if ts == nil {
						continue
					}
					if err := ts.(io.Closer).Close(); err != nil {
						t.Errorf("Close() error = %v", err)
					}
				}
			}()
			start := make(chan struct{})
			var wg sync.WaitGroup
			for i := range callers {
				wg.Go(func() {
					<-start
					ts, err := c.MCPToolset(t.Context(), mcpServerName)
					if err != nil {
						t.Errorf("MCPToolset() error = %v", err)
						return
					}
					toolsets[i] = ts
					if _, err := ts.Tools(readonlyContext(t)); err != nil {
						t.Errorf("Tools() error = %v", err)
					}
				})
			}
			close(start)
			wg.Wait()

			if got := fetches(); got != tc.wantFetches {
				t.Errorf("token fetches = %d, want %d", got, tc.wantFetches)
			}
			headers := seen()[before:]
			if len(headers) == 0 {
				t.Fatal("the MCP server received no request from the callers")
			}
			want := fmt.Sprintf("Bearer token-%d", tc.wantFetches)
			for i, hdr := range headers {
				if hdr.Get("Authorization") != want {
					t.Errorf("request %d does not carry the token from fetch %d", i, tc.wantFetches)
				}
			}
		})
	}
}

// newMCPHandler returns a streamable-HTTP MCP server with one tool, get_data,
// and a function returning the headers of every request it has received. Its
// loopback check is off, because some tests reach it as mcp.googleapis.com.
func newMCPHandler(t *testing.T) (http.Handler, func() []http.Header) {
	t.Helper()
	server := mcp.NewServer(&mcp.Implementation{Name: "data_mcp", Version: "v1.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: mcpToolName, Description: "returns data"},
		func(context.Context, *mcp.CallToolRequest, struct{}) (*mcp.CallToolResult, struct{}, error) {
			return &mcp.CallToolResult{}, struct{}{}, nil
		})
	next := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server },
		&mcp.StreamableHTTPOptions{DisableLocalhostProtection: true})

	var (
		mu   sync.Mutex
		seen []http.Header
	)
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen = append(seen, r.Header.Clone())
		mu.Unlock()
		next.ServeHTTP(w, r)
	})
	return h, func() []http.Header {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(seen)
	}
}

// googleAPIsServer serves h over TLS and returns a transport that reaches it
// as any *.googleapis.com host: the transport sends every connection to such a
// host on port 443 to the server, trusts the server's certificate, and dials
// any other address as asked.
func googleAPIsServer(t *testing.T, h http.Handler) *http.Transport {
	t.Helper()
	srv := httptest.NewTLSServer(h)
	t.Cleanup(srv.Close)
	roots := x509.NewCertPool()
	roots.AddCert(srv.Certificate())
	addr := srv.Listener.Addr().String()
	tr := &http.Transport{
		DialContext: func(ctx context.Context, network, address string) (net.Conn, error) {
			if host, port, err := net.SplitHostPort(address); err == nil && port == "443" && strings.HasSuffix(host, ".googleapis.com") {
				address = addr
			}
			var d net.Dialer
			return d.DialContext(ctx, network, address)
		},
		// httptest's certificate names example.com.
		TLSClientConfig: &tls.Config{RootCAs: roots, ServerName: "example.com"},
	}
	t.Cleanup(tr.CloseIdleConnections)
	return tr
}

// useDefaultTransport makes tr http.DefaultTransport until the test ends. New
// clones http.DefaultTransport for its ADC client, and the token fetch goes
// through http.DefaultClient, so both reach the test's servers. Call it before
// New. The swap is process-wide, so a test that calls it must not run in
// parallel.
func useDefaultTransport(t *testing.T, tr http.RoundTripper) {
	t.Helper()
	orig := http.DefaultTransport
	http.DefaultTransport = tr
	t.Cleanup(func() { http.DefaultTransport = orig })
}

// newADCClient builds a Client with New's default ADC client, and a requester
// that answers every registry read with the MCP server record for
// googleAPIsMCPURL, so that the only use of the token is MCP egress.
func newADCClient(t *testing.T) *Client {
	t.Helper()
	c, err := New(t.Context(), Config{ProjectID: "my-project", Location: "us-central1"})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	c.requester = recordRequester{rec: mcpRecord(googleAPIsMCPURL)}
	return c
}

var testServiceAccountKey = sync.OnceValues(func() ([]byte, error) {
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		return nil, err
	}
	der, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		return nil, err
	}
	return pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der}), nil
})

// scriptedADC points Application Default Credentials at a fake service account
// whose token server answers its n-th fetch with the token "token-n" and the
// n-th value of expiresIn, the last one repeating; 0 leaves expires_in out. It
// returns a function reporting the number of fetches so far. Unlike
// clientcerttest.ADC, it lets a test count fetches and choose each token's
// lifetime.
func scriptedADC(t *testing.T, expiresIn ...int) (fetches func() int32) {
	t.Helper()
	if len(expiresIn) == 0 {
		t.Fatal("scriptedADC needs at least one expires_in value")
	}
	var n atomic.Int32
	tokens := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		i := int(n.Add(1))
		body := map[string]any{"access_token": fmt.Sprintf("token-%d", i), "token_type": "Bearer"}
		if secs := expiresIn[min(i, len(expiresIn))-1]; secs != 0 {
			body["expires_in"] = secs
		}
		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(body); err != nil {
			t.Errorf("encoding token response: %v", err)
		}
	}))
	t.Cleanup(tokens.Close)

	key, err := testServiceAccountKey()
	if err != nil {
		t.Fatal(err)
	}
	creds, err := json.Marshal(map[string]string{
		"type":         "service_account",
		"client_email": "test@example.iam.gserviceaccount.com",
		"private_key":  string(key),
		"token_uri":    tokens.URL,
	})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "adc.json")
	clientcerttest.WriteFile(t, path, creds)
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", path)
	t.Setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "")
	return n.Load
}

// recordRequester answers every registry read with rec.
type recordRequester struct {
	rec MCPServer
}

func (r recordRequester) Get(_ context.Context, _ string, _ url.Values, v any) error {
	b, err := json.Marshal(r.rec)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}

// mcpRecord is a registry record for an MCP server reached at uri.
func mcpRecord(uri string) MCPServer {
	return MCPServer{
		DisplayName: "Data MCP",
		MCPServerID: "data-mcp",
		Interfaces:  []Interface{{URL: uri, ProtocolBinding: bindingJSONRPC}},
	}
}

// listTools resolves the MCP server through c, lists the toolset's tools and
// closes it. It returns the tool names.
func listTools(t *testing.T, c *Client, opts ...MCPToolsetOption) []string {
	t.Helper()
	ts, err := c.MCPToolset(t.Context(), mcpServerName, opts...)
	if err != nil {
		t.Fatalf("MCPToolset() error = %v", err)
	}
	defer func() {
		if err := ts.(io.Closer).Close(); err != nil {
			t.Errorf("Close() error = %v", err)
		}
	}()

	tools, err := ts.Tools(readonlyContext(t))
	if err != nil {
		t.Fatalf("Tools() error = %v", err)
	}
	var names []string
	for _, tl := range tools {
		names = append(names, tl.Name())
	}
	return names
}

// readonlyContext is the context a toolset's Tools is called with.
func readonlyContext(t *testing.T) agent.ReadonlyContext {
	t.Helper()
	return icontext.NewReadonlyContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{}))
}
