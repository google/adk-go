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
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"testing/iotest"

	"google.golang.org/adk/v2/internal/version"
	"google.golang.org/adk/v2/internal/version/versiontest"
)

// newTestRequester returns a restRequester pointing at srv with a fixed parent
// path and quota project.
func newTestRequester(srv *httptest.Server) *restRequester {
	return &restRequester{
		httpClient:  srv.Client(),
		baseURL:     srv.URL,
		basePath:    "projects/p/locations/l",
		userProject: "p",
	}
}

// rtFunc is an http.RoundTripper that calls f with each request it receives
// and answers it with an empty 200 response.
type rtFunc func(*http.Request)

func (f rtFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	f(r)
	return &http.Response{
		StatusCode: http.StatusOK,
		Body:       http.NoBody,
		Header:     http.Header{},
		Request:    r,
	}, nil
}

func TestRestRequester_Get_RelativePathAndHeaders(t *testing.T) {
	var gotPath, gotQuery, gotContentType, gotUserProject string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotQuery = r.URL.RawQuery
		gotContentType = r.Header.Get("Content-Type")
		gotUserProject = r.Header.Get("x-goog-user-project")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"agents":[{"displayName":"Foo"}],"nextPageToken":"next"}`))
	}))
	defer srv.Close()

	var page ListAgentsResponse
	params := url.Values{}
	params.Set("pageSize", "5")
	if err := newTestRequester(srv).Get(context.Background(), "agents", params, &page); err != nil {
		t.Fatalf("Get() error = %v", err)
	}

	if want := "/projects/p/locations/l/agents"; gotPath != want {
		t.Errorf("request path = %q, want %q", gotPath, want)
	}
	if want := "pageSize=5"; gotQuery != want {
		t.Errorf("request query = %q, want %q", gotQuery, want)
	}
	if gotContentType != "application/json" {
		t.Errorf("Content-Type = %q, want application/json", gotContentType)
	}
	if gotUserProject != "p" {
		t.Errorf("x-goog-user-project = %q, want p", gotUserProject)
	}
	if len(page.Agents) != 1 || page.Agents[0].DisplayName != "Foo" || page.NextPageToken != "next" {
		t.Errorf("decoded page = %+v, want one agent Foo with nextPageToken", page)
	}
}

func TestRestRequester_Get_AbsoluteResourcePath(t *testing.T) {
	var gotPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		_, _ = w.Write([]byte(`{"displayName":"Bar"}`))
	}))
	defer srv.Close()

	var got MCPServer
	name := "projects/p/locations/l/mcpServers/bar"
	if err := newTestRequester(srv).Get(context.Background(), name, nil, &got); err != nil {
		t.Fatalf("Get() error = %v", err)
	}
	if want := "/" + name; gotPath != want {
		t.Errorf("request path = %q, want %q (absolute resource name, not prefixed with parent)", gotPath, want)
	}
	if got.DisplayName != "Bar" {
		t.Errorf("decoded DisplayName = %q, want Bar", got.DisplayName)
	}
}

func TestRestRequester_Get_APIError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		_, _ = w.Write([]byte(`{"error":"not found"}`))
	}))
	defer srv.Close()

	err := newTestRequester(srv).Get(context.Background(), "agents/missing", nil, &Agent{})
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		t.Fatalf("Get() error = %v, want *APIError", err)
	}
	if apiErr.StatusCode != http.StatusNotFound {
		t.Errorf("APIError.StatusCode = %d, want %d", apiErr.StatusCode, http.StatusNotFound)
	}
	if apiErr.Body != `{"error":"not found"}` {
		t.Errorf("APIError.Body = %q, want the raw response body", apiErr.Body)
	}
}

func TestRestRequester_Get_DecodeError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{not valid json`))
	}))
	defer srv.Close()

	err := newTestRequester(srv).Get(context.Background(), "agents", nil, &ListAgentsResponse{})
	if err == nil {
		t.Fatal("Get() error = nil, want a decode error")
	}
	if apiErr, ok := errors.AsType[*APIError](err); ok {
		t.Errorf("Get() returned *APIError %v, want a decode error", apiErr)
	}
}

func TestRestRequester_Get_NilOutSkipsDecode(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`not json but ignored`))
	}))
	defer srv.Close()

	if err := newTestRequester(srv).Get(context.Background(), "agents", nil, nil); err != nil {
		t.Errorf("Get() with nil out error = %v, want nil", err)
	}
}

func TestRestRequester_Get_NoUserProjectHeaderWhenEmpty(t *testing.T) {
	var hadHeader bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, hadHeader = r.Header["X-Goog-User-Project"]
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	rt := &restRequester{httpClient: srv.Client(), baseURL: srv.URL, basePath: "projects/p/locations/l"}
	if err := rt.Get(context.Background(), "agents", nil, nil); err != nil {
		t.Fatalf("Get() error = %v", err)
	}
	if hadHeader {
		t.Error("x-goog-user-project header set, want it omitted when userProject is empty")
	}
}

// Registry requests identify ADK in both headers, on the wire.
func TestRestRequester_Get_IdentifiesADK(t *testing.T) {
	versiontest.ClearRuntimeEnv(t)
	var got http.Header
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Clone()
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	if err := newTestRequester(srv).Get(context.Background(), "agents", nil, nil); err != nil {
		t.Fatalf("Get() error = %v", err)
	}
	want := version.TrackingHeader(nil) // 127.0.0.1 gets no runtime suffix
	for _, name := range []string{"User-Agent", "X-Goog-Api-Client"} {
		if vals := got.Values(name); len(vals) != 1 || vals[0] != want {
			t.Errorf("%s = %q, want [%q]", name, vals, want)
		}
	}
	if ua := got.Get("User-Agent"); !strings.HasPrefix(ua, "google-adk/") {
		t.Errorf("User-Agent = %q, want it to start with google-adk/", ua)
	}
	// The labels join the existing headers, not replace them.
	if got.Get("Content-Type") != "application/json" || got.Get("X-Goog-User-Project") != "p" {
		t.Errorf("Content-Type = %q, X-Goog-User-Project = %q, want application/json and p",
			got.Get("Content-Type"), got.Get("X-Goog-User-Project"))
	}
}

// The hosting runtime is reported to Google API endpoints only.
func TestRestRequester_Get_RuntimeSuffixOnGoogleAPIOnly(t *testing.T) {
	versiontest.ClearRuntimeEnv(t)
	t.Setenv("K_SERVICE", "svc")
	plain := version.TrackingHeader(nil)
	tagged := strings.Replace(plain, " ", "+cloud_run ", 1)

	for _, tt := range []struct {
		name    string
		baseURL string
		want    string
	}{
		{name: "production endpoint", baseURL: baseURLProd, want: tagged},
		{name: "mTLS endpoint", baseURL: baseURLMTLS, want: tagged},
		{name: "other https host", baseURL: "https://registry.example/v1", want: plain},
		{name: "http googleapis host", baseURL: "http://agentregistry.googleapis.com/v1", want: plain},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var sent http.Header
			rt := &restRequester{
				httpClient: &http.Client{Transport: rtFunc(func(r *http.Request) { sent = r.Header.Clone() })},
				baseURL:    tt.baseURL,
				basePath:   "projects/p/locations/l",
			}
			if err := rt.Get(context.Background(), "agents", nil, nil); err != nil {
				t.Fatalf("Get() error = %v", err)
			}
			for _, name := range []string{"User-Agent", "X-Goog-Api-Client"} {
				if vals := sent.Values(name); len(vals) != 1 || vals[0] != tt.want {
					t.Errorf("%s = %q, want [%q]", name, vals, tt.want)
				}
			}
		})
	}
}

// Registry requests through a client the caller supplies are labeled too, and
// go through that client as given.
func TestNew_CustomHTTPClientRequestsAreLabeled(t *testing.T) {
	versiontest.ClearRuntimeEnv(t)
	t.Setenv("GOOGLE_API_USE_MTLS_ENDPOINT", "")
	var sent http.Header
	hc := &http.Client{Transport: rtFunc(func(r *http.Request) { sent = r.Header.Clone() })}

	c, err := New(context.Background(), Config{ProjectID: "p", Location: "l", HTTPClient: hc})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	if err := c.requester.Get(context.Background(), "agents", nil, nil); err != nil {
		t.Fatalf("Get() error = %v", err)
	}
	want := version.TrackingHeader(nil)
	for _, name := range []string{"User-Agent", "X-Goog-Api-Client"} {
		if vals := sent.Values(name); len(vals) != 1 || vals[0] != want {
			t.Errorf("%s = %q, want [%q]", name, vals, want)
		}
	}
	if r, ok := c.requester.(*restRequester); !ok || r.httpClient != hc {
		t.Error("registry requests do not use the caller's client as given")
	}
}

// roundTripFunc adapts a function to http.RoundTripper.
type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// newFakeRequester returns a restRequester whose client never dials: every
// request goes to rt.
func newFakeRequester(rt http.RoundTripper) *restRequester {
	return &restRequester{
		httpClient: &http.Client{Transport: rt},
		baseURL:    "https://registry.test/v1",
		basePath:   "projects/p/locations/l",
	}
}

// adk-python test_make_request_raises_request_error (:1187).
func TestRestRequester_Get_NetworkError(t *testing.T) {
	cause := &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
	r := newFakeRequester(roundTripFunc(func(*http.Request) (*http.Response, error) { return nil, cause }))

	err := r.Get(t.Context(), "agents", nil, &ListAgentsResponse{})
	if !errors.Is(err, cause) || !errors.Is(err, syscall.ECONNREFUSED) {
		t.Errorf("Get() error = %v, want it to wrap the dial error", err)
	}
	if _, ok := errors.AsType[*APIError](err); ok {
		t.Error("Get() returned an *APIError for a transport failure")
	}
}

// adk-python test_make_request_raises_generic_exception (:1201) and
// test_make_request_error_handling (:2043).
func TestRestRequester_Get_OtherFailuresAreWrapped(t *testing.T) {
	boom, readFail := errors.New("boom"), errors.New("read failed")
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	tests := []struct {
		name string
		ctx  context.Context
		rt   roundTripFunc
		want error
	}{
		{"transport error", t.Context(), func(*http.Request) (*http.Response, error) { return nil, boom }, boom},
		// Honors the request context the way net/http's transport does.
		{"canceled context", canceled, func(r *http.Request) (*http.Response, error) { return nil, r.Context().Err() }, context.Canceled},
		{"body read failure", t.Context(), func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{},
				Request:    r,
				Body:       io.NopCloser(iotest.ErrReader(readFail)),
			}, nil
		}, readFail},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := newFakeRequester(tc.rt).Get(tc.ctx, "agents", nil, &ListAgentsResponse{})
			if !errors.Is(err, tc.want) {
				t.Errorf("Get() error = %v, want it to wrap %v", err, tc.want)
			}
			if _, ok := errors.AsType[*APIError](err); ok {
				t.Error("Get() returned an *APIError, want a plain wrapped error")
			}
		})
	}
}

// adk-python test_make_request_raises_http_status_error (:1170), plus the
// edges of the 2xx range that the 404 and 503 tests do not reach.
func TestRestRequester_Get_StatusRange(t *testing.T) {
	tests := []struct {
		status  int
		wantErr bool
	}{
		{http.StatusOK, false},
		{http.StatusNoContent, false},
		{299, false},
		{http.StatusMultipleChoices, true},
		{http.StatusBadRequest, true},
		{http.StatusInternalServerError, true},
	}
	for _, tc := range tests {
		t.Run(strconv.Itoa(tc.status), func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte("Internal Server Error"))
			}))
			defer srv.Close()

			err := newTestRequester(srv).Get(t.Context(), "agents", nil, nil)
			if !tc.wantErr {
				if err != nil {
					t.Fatalf("Get() error = %v, want nil", err)
				}
				return
			}
			apiErr, ok := errors.AsType[*APIError](err)
			if !ok || apiErr.StatusCode != tc.status {
				t.Fatalf("Get() error = %v, want *APIError with status %d", err, tc.status)
			}
			if apiErr.Body != "Internal Server Error" {
				t.Error("APIError.Body is not the raw response body")
			}
		})
	}
}

// Response bodies shaped like what the registry and a proxy in front of it
// return on a denial.
const (
	testDenialEnvelope = `{"error":{"code":403,"message":"Permission 'agentregistry.agents.get' denied on resource 'projects/p/locations/l/agents/a'","status":"PERMISSION_DENIED"}}`
	testProxyHTML      = `<html><head><title>403 Forbidden</title></head><body><p>Request blocked by proxy.</p></body></html>`
)

// withoutBody replaces body in msg with a placeholder, so a failure message can
// show a wrong error message without printing the response body.
func withoutBody(msg, body string) string {
	if body == "" {
		return msg
	}
	return strings.ReplaceAll(msg, body, "<Body>")
}

// TestAPIError_Error is the Go side of parity row 30. adk-python asserts only
// the "API request failed with status 500" prefix
// (test_agent_registry.py:1182-1184), which this message keeps. Unlike
// adk-python, the message leaves the response body out.
func TestAPIError_Error(t *testing.T) {
	tests := []struct {
		name string
		err  *APIError
		want string
	}{
		{
			name: "403 JSON envelope",
			err:  &APIError{StatusCode: http.StatusForbidden, Body: testDenialEnvelope},
			want: "agentregistry: API request failed with status 403 Forbidden",
		},
		{
			name: "403 HTML proxy page",
			err:  &APIError{StatusCode: http.StatusForbidden, Body: testProxyHTML},
			want: "agentregistry: API request failed with status 403 Forbidden",
		},
		{
			name: "500 empty body",
			err:  &APIError{StatusCode: http.StatusInternalServerError},
			want: "agentregistry: API request failed with status 500 Internal Server Error",
		},
		{
			name: "499 has no status text",
			err:  &APIError{StatusCode: 499, Body: "client closed request"},
			want: "agentregistry: API request failed with status 499",
		},
		{
			name: "599 has no status text",
			err:  &APIError{StatusCode: 599, Body: "network connect timeout"},
			want: "agentregistry: API request failed with status 599",
		},
		{
			name: "zero value",
			err:  &APIError{},
			want: "agentregistry: API request failed with status 0",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.err.Error(); got != tc.want {
				t.Errorf("Error() = %q, want %q", withoutBody(got, tc.err.Body), tc.want)
			}
		})
	}
}

// TestAPIError_ThroughClient checks that a denial reaching a caller through the
// public Client keeps its status and raw body on the typed error while the
// message leaves the body out.
func TestAPIError_ThroughClient(t *testing.T) {
	const want = "agentregistry: API request failed with status 403 Forbidden"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusForbidden)
		_, _ = w.Write([]byte(testDenialEnvelope))
	}))
	defer srv.Close()
	c := newTestClient(srv)

	tests := []struct {
		name string
		call func(context.Context) error
	}{
		{
			name: "GetAgent",
			call: func(ctx context.Context) error {
				_, err := c.GetAgent(ctx, "projects/p/locations/l/agents/a")
				return err
			},
		},
		{
			name: "AllAgents",
			call: func(ctx context.Context) error {
				for _, err := range c.AllAgents(ctx) {
					if err != nil {
						return err
					}
				}
				return nil
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.call(t.Context())
			apiErr, ok := errors.AsType[*APIError](err)
			if !ok {
				t.Fatalf("error is %T, want *APIError", err)
			}
			if apiErr.StatusCode != http.StatusForbidden {
				t.Errorf("APIError.StatusCode = %d, want %d", apiErr.StatusCode, http.StatusForbidden)
			}
			if apiErr.Body != testDenialEnvelope {
				t.Errorf("APIError.Body has %d bytes, want the %d-byte raw response body", len(apiErr.Body), len(testDenialEnvelope))
			}
			if got := err.Error(); got != want {
				t.Errorf("Error() = %q, want %q", withoutBody(got, testDenialEnvelope), want)
			}
		})
	}
}
