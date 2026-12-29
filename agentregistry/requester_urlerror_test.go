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
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"syscall"
	"testing"
)

// TestClient_ListAgents_TransportErrorOmitsQuery checks that a transport
// failure names the endpoint without the list query, while errors.As, errors.Is
// and Timeout still see net/http's *url.Error.
func TestClient_ListAgents_TransportErrorOmitsQuery(t *testing.T) {
	const wantURL = "https://registry.test/v1/projects/p/locations/l/agents"
	cause := &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
	expired, cancel := context.WithTimeout(t.Context(), 0)
	defer cancel()
	tests := []struct {
		name      string
		ctx       context.Context
		opts      []ListOption
		rt        roundTripFunc
		wantQuery string
		wantErr   error
	}{
		{
			name:      "filter and page token",
			ctx:       t.Context(),
			opts:      []ListOption{WithFilter("type=A2A"), WithPageToken("next-page")},
			rt:        func(*http.Request) (*http.Response, error) { return nil, cause },
			wantQuery: "filter=type%3DA2A&pageToken=next-page",
			wantErr:   cause,
		},
		{
			name:    "no query",
			ctx:     t.Context(),
			rt:      func(*http.Request) (*http.Response, error) { return nil, cause },
			wantErr: cause,
		},
		{
			name:      "context deadline",
			ctx:       expired,
			opts:      []ListOption{WithPageToken("next-page")},
			rt:        func(r *http.Request) (*http.Response, error) { return nil, r.Context().Err() },
			wantQuery: "pageToken=next-page",
			wantErr:   context.DeadlineExceeded,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var sent *http.Request
			rt := func(r *http.Request) (*http.Response, error) {
				sent = r
				return tc.rt(r)
			}
			c := &Client{requester: newFakeRequester(roundTripFunc(rt))}

			_, err := c.ListAgents(tc.ctx, tc.opts...)

			ue, ok := errors.AsType[*url.Error](err)
			if !ok {
				t.Fatalf("ListAgents() error = %v, want a *url.Error in the chain", err)
			}
			if ue.URL != wantURL {
				t.Errorf("url.Error.URL = %q, want %q", ue.URL, wantURL)
			}
			if ue.Op != "Get" {
				t.Errorf("url.Error.Op = %q, want %q", ue.Op, "Get")
			}
			if !errors.Is(err, tc.wantErr) {
				t.Errorf("ListAgents() error = %v, want it to wrap %v", err, tc.wantErr)
			}
			if tc.wantErr == context.DeadlineExceeded && !ue.Timeout() {
				t.Error("url.Error.Timeout() = false, want true for a context deadline")
			}
			if msg := err.Error(); strings.Contains(msg, "?") || strings.Contains(msg, "pageToken") || strings.Contains(msg, "filter") {
				t.Errorf("ListAgents() error = %q, want no query in it", msg)
			}
			if sent == nil {
				t.Fatal("transport was not called")
			}
			if got := sent.URL.String(); got != wantURL+queryPart(tc.wantQuery) {
				t.Errorf("request URL after the error = %q, want it unchanged as %q", got, wantURL+queryPart(tc.wantQuery))
			}
		})
	}
}

// queryPart returns q as a URL query suffix, or "" when q is empty.
func queryPart(q string) string {
	if q == "" {
		return ""
	}
	return "?" + q
}

// TestClient_ListAgents_RedirectErrorOmitsQuery checks the URL net/http puts in
// a redirect-limit error, which it copies from the Location header as sent.
func TestClient_ListAgents_RedirectErrorOmitsQuery(t *testing.T) {
	tests := []struct {
		name     string
		location string // %s is the server's host:port
		wantURL  string // %s is the server's host:port
	}{
		{
			name:     "absolute location",
			location: "http://user:pass@%s/loop?pageToken=x#frag",
			wantURL:  "http://%s/loop",
		},
		{
			name:     "relative location",
			location: "/next?pageToken=x",
			wantURL:  "/next",
		},
		{
			name:     "empty query",
			location: "/next?",
			wantURL:  "/next",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var host string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Location", fmtHost(tc.location, host))
				w.WriteHeader(http.StatusFound)
			}))
			defer srv.Close()
			host = strings.TrimPrefix(srv.URL, "http://")

			_, err := newTestClient(srv).ListAgents(t.Context(), WithFilter("type=A2A"), WithPageToken("next-page"))

			ue, ok := errors.AsType[*url.Error](err)
			if !ok {
				t.Fatalf("ListAgents() error = %v, want a *url.Error in the chain", err)
			}
			if want := fmtHost(tc.wantURL, host); ue.URL != want {
				t.Errorf("url.Error.URL = %q, want %q", ue.URL, want)
			}
			if ue.Op != "Get" {
				t.Errorf("url.Error.Op = %q, want %q", ue.Op, "Get")
			}
			if msg := err.Error(); strings.ContainsAny(msg, "?#@") || strings.Contains(msg, "pageToken") {
				t.Errorf("ListAgents() error = %q, want only scheme, host and path in its URL", msg)
			}
		})
	}
}

// fmtHost substitutes host for a %s in s, if any.
func fmtHost(s, host string) string {
	return strings.ReplaceAll(s, "%s", host)
}

func TestURLErrorWithoutQuery(t *testing.T) {
	cause := errors.New("boom")
	tests := []struct {
		name, url, want string
	}{
		{"unparseable", "://registry.test/agents?pageToken=x", ""},
		{"query", "https://registry.test/agents?pageToken=x&filter=y", "https://registry.test/agents"},
		{"empty query", "https://registry.test/agents?", "https://registry.test/agents"},
		{"fragment", "https://registry.test/agents#f%20x", "https://registry.test/agents"},
		{"userinfo", "https://u:p@registry.test/agents", "https://registry.test/agents"},
		{"nothing to drop", "https://registry.test/agents", "https://registry.test/agents"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			in := &url.Error{Op: "Get", URL: tc.url, Err: cause}

			got := urlErrorWithoutQuery(in)

			if got.URL != tc.want {
				t.Errorf("URL = %q, want %q", got.URL, tc.want)
			}
			if got.Op != "Get" || got.Err != cause {
				t.Errorf("Op, Err = %q, %v, want %q, %v", got.Op, got.Err, "Get", cause)
			}
			if in.URL != tc.url {
				t.Errorf("input URL = %q, want it unchanged as %q", in.URL, tc.url)
			}
		})
	}
}
