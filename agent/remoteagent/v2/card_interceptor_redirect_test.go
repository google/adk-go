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

package remoteagent

import (
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	iremoteagent "google.golang.org/adk/v2/internal/agent/remoteagent"
)

// TestRemoteAgent_CardRequestInterceptorHeadersStayOffLaterHopsOfOtherOrigin
// pins that once a card GET has been redirected to another origin, the
// interceptors' headers stay off every later hop of the chain, also a hop that
// stays on that other origin. It fails when the check compares a hop only with
// the hop before it, so a hop that follows the first off-origin hop on the same
// origin gets the header.
func TestRemoteAgent_CardRequestInterceptorHeadersStayOffLaterHopsOfOtherOrigin(t *testing.T) {
	var mu sync.Mutex
	var atB []string
	b := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		atB = append(atB, r.URL.Path+" "+r.Header.Get("X-Api-Key"))
		mu.Unlock()
		if r.URL.Path == "/first" {
			http.Redirect(w, r, "/moved", http.StatusFound)
			return
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(b.Close)
	a := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, b.URL+"/first", http.StatusFound)
	}))
	t.Cleanup(a.Close)
	hook := func(agent.Context) (http.Header, error) { return http.Header{"X-Api-Key": {"secret"}}, nil }
	remote, err := NewA2A(A2AConfig{Name: "remote", AgentCardProvider: NewAgentCardProvider(a.URL), CardRequestInterceptors: []CardRequestInterceptor{hook}})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	_, _ = runHello(t, remote)

	mu.Lock()
	defer mu.Unlock()
	if diff := cmp.Diff([]string{"/first ", "/moved "}, atB); diff != "" {
		t.Errorf("requests the other origin received, with their X-Api-Key (-want +got):\n%s", diff)
	}
}

// requestlessRedirectTransport serves a card GET through redirects and records
// the X-Api-Key of each request for /moved.json, which it answers with a 404.
// A request for /hop is redirected to /moved.json by a response that carries
// its Request, as http.Transport sets it. Every other request is redirected to
// first by a response that carries no Request, as a caller's RoundTripper may
// leave it.
type requestlessRedirectTransport struct {
	first string
	mu    sync.Mutex
	moved []string
}

func (s *requestlessRedirectTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	switch req.URL.Path {
	case "/moved.json":
		s.mu.Lock()
		s.moved = append(s.moved, req.Header.Get("X-Api-Key"))
		s.mu.Unlock()
		return &http.Response{StatusCode: http.StatusNotFound, Body: http.NoBody, Request: req}, nil
	case "/hop":
		return &http.Response{StatusCode: http.StatusFound, Header: http.Header{"Location": {"/moved.json"}}, Body: http.NoBody, Request: req}, nil
	default:
		return &http.Response{StatusCode: http.StatusFound, Header: http.Header{"Location": {s.first}}, Body: http.NoBody}, nil
	}
}

// TestDefaultAgentCardFetcher_RedirectChainWithoutRequestGetsNoHeader pins that
// a redirected hop whose chain of earlier requests cannot be rebuilt, because
// a response in it carries no Request, is still followed but gets none of the
// interceptors' headers. It panics when the redirect check runs with an empty
// chain, and fails when a hop is checked against the part of its chain after
// such a response, which lets the header onto a later hop at another origin.
func TestDefaultAgentCardFetcher_RedirectChainWithoutRequestGetsNoHeader(t *testing.T) {
	tests := []struct {
		name  string
		first string
	}{
		{name: "hop after the response", first: "/moved.json"},
		{name: "later hop at another origin", first: "https://other.example/hop"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			stub := &requestlessRedirectTransport{first: tt.first}
			ctx := iremoteagent.WithCardFetchClient(t.Context(), &http.Client{Transport: stub})

			_, err := DefaultAgentCardFetcher()(ctx, "https://example.com", http.Header{"X-Api-Key": {"secret"}})

			if err == nil {
				t.Error("DefaultAgentCardFetcher() error = nil, want the error of the 404 at /moved.json")
			}
			stub.mu.Lock()
			defer stub.mu.Unlock()
			if diff := cmp.Diff([]string{""}, stub.moved); diff != "" {
				t.Errorf("X-Api-Key of the requests for /moved.json (-want +got):\n%s", diff)
			}
		})
	}
}
