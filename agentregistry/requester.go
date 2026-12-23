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
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"

	"google.golang.org/adk/v2/internal/version"
)

// requester performs registry API GET requests: base-URL selection,
// authentication, routing, and JSON decoding. It is an internal seam so an
// alternative implementation (for example an internal, non-REST transport) can
// back the same [Client]; the default implementation ([restRequester]) talks to
// agentregistry.googleapis.com over REST.
type requester interface {
	// Get issues a GET for resourcePath — treated as an absolute resource name
	// when it begins with "projects/", otherwise resolved relative to the
	// configured parent (projects/<project>/locations/<location>) — applies
	// params as the query string, and decodes the JSON response body into v.
	// A non-2xx response is returned as an [*APIError].
	Get(ctx context.Context, resourcePath string, params url.Values, v any) error
}

// APIError is returned when the registry API responds with a non-2xx status.
//
// Its message holds only the status code and, when [net/http.StatusText]
// knows it, the status text, for example
// "agentregistry: API request failed with status 403 Forbidden". Use
// [errors.AsType] to read StatusCode and Body.
//
// Unlike adk-python, whose registry client formats the response body into its
// error message, Error leaves Body out, so the content of a response is never
// echoed into logs or traces that print the error.
type APIError struct {
	// StatusCode is the HTTP status code of the response.
	StatusCode int
	// Body is the raw response body, unscrubbed and unbounded. It is content
	// the service returned for the caller's request: treat it as customer
	// data, and keep it out of logs.
	Body string
}

// Error reports the status code and its text, never Body.
func (e *APIError) Error() string {
	msg := fmt.Sprintf("agentregistry: API request failed with status %d", e.StatusCode)
	if text := http.StatusText(e.StatusCode); text != "" {
		msg += " " + text
	}
	return msg
}

// restRequester is the default requester: it issues authenticated GETs to the
// third-party (public) Agent Registry REST endpoint. Get puts the ADK client
// labels in each request's user-agent and x-goog-api-client headers (see
// [version.WithTrackingHeaders]). The HTTP client's own Transport runs after
// that. A user-agent or x-goog-api-client a caller-supplied Config.HTTPClient
// sets with Header.Set replaces the labels in that header, and a User-Agent it
// adds with Header.Add is not sent, because net/http sends only the first
// user-agent value.
type restRequester struct {
	httpClient  *http.Client
	baseURL     string
	basePath    string // projects/<project>/locations/<location>
	userProject string // value for the x-goog-user-project quota header
}

var _ requester = (*restRequester)(nil)

func (r *restRequester) Get(ctx context.Context, resourcePath string, params url.Values, v any) error {
	var fullURL string
	if strings.HasPrefix(resourcePath, "projects/") {
		fullURL = r.baseURL + "/" + resourcePath
	} else {
		fullURL = r.baseURL + "/" + r.basePath + "/" + resourcePath
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, fullURL, nil)
	if err != nil {
		return fmt.Errorf("agentregistry: building request: %w", err)
	}
	if len(params) > 0 {
		req.URL.RawQuery = params.Encode()
	}
	req.Header.Set("Content-Type", "application/json")
	if r.userProject != "" {
		req.Header.Set("x-goog-user-project", r.userProject)
	}
	// Labels the request as ADK traffic, as adk-python's merge_tracking_headers
	// does in _make_request. Done here rather than in a transport so a
	// caller-supplied Config.HTTPClient is labeled without being copied.
	req.Header = version.WithTrackingHeaders(req.Header, req.URL)

	resp, err := r.httpClient.Do(req)
	if err != nil {
		if ue, ok := err.(*url.Error); ok {
			err = urlErrorWithoutQuery(ue)
		}
		return fmt.Errorf("agentregistry: GET %s: %w", resourcePath, err)
	}
	defer func() { _ = resp.Body.Close() }()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Errorf("agentregistry: reading response body: %w", err)
	}

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return &APIError{StatusCode: resp.StatusCode, Body: string(body)}
	}

	if v != nil {
		if err := json.Unmarshal(body, v); err != nil {
			return fmt.Errorf("agentregistry: decoding response: %w", err)
		}
	}
	return nil
}

// urlErrorWithoutQuery returns a copy of ue with the same Op and Err whose URL
// keeps only the scheme, host and path, so the list query (pageToken, filter)
// stays out of the error text and out of the URL a caller reads through
// errors.As. A URL that does not parse becomes empty: after a redirect it names
// a different hop than the request, so falling back to the request's URL would
// be wrong. ue is not modified.
//
// adk-python puts the whole transport error, query included, into its message
// (agent_registry.py, _make_request). ADK Go drops the query deliberately.
func urlErrorWithoutQuery(ue *url.Error) *url.Error {
	var clean string
	if u, err := url.Parse(ue.URL); err == nil {
		u.User = nil
		u.RawQuery = ""
		u.ForceQuery = false
		u.Fragment = ""
		u.RawFragment = ""
		clean = u.String()
	}
	return &url.Error{Op: ue.Op, URL: clean, Err: ue.Err}
}
