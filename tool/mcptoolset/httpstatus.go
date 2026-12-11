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

package mcptoolset

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
)

// statusTransport turns a 401 or 403 response to a POST into a statusError
// carrying the response body. The MCP SDK reports such a response by its
// status text alone, which hides the reason a server or proxy gave for
// refusing the request. A body that is a JSON-RPC error is passed through
// unchanged.
//
// GETs are left alone: the SDK treats a 4xx on its stream GET as a server
// without that stream.
type statusTransport struct {
	base http.RoundTripper
}

func (t *statusTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := t.base.RoundTrip(req)
	if err != nil || resp == nil || req.Method != http.MethodPost ||
		(resp.StatusCode != http.StatusUnauthorized && resp.StatusCode != http.StatusForbidden) {
		return resp, err
	}
	var body []byte
	if resp.Body != nil {
		body, _ = io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		_ = resp.Body.Close()
	}
	if msg, err := jsonrpc.DecodeMessage(body); err == nil {
		if r, ok := msg.(*jsonrpc.Response); ok && r.Error != nil {
			resp.Body = io.NopCloser(bytes.NewReader(body))
			return resp, nil
		}
	}
	if len(body) > 1000 {
		body = body[:1000]
	}
	// The error ends up in trace spans, which must be valid UTF-8.
	text := strings.ToValidUTF8(strings.TrimSpace(string(body)), "\uFFFD")
	return nil, &statusError{code: resp.StatusCode, body: text}
}

type statusError struct {
	code int
	body string
}

func (e *statusError) Error() string {
	msg := fmt.Sprintf("HTTP %d %s", e.code, http.StatusText(e.code))
	if e.body != "" {
		msg += ": " + e.body
	}
	return msg
}

// stripStatusURL removes the *url.Error that http.Client wraps around a
// statusError. Its URL can carry secrets in the query string.
func stripStatusURL(err error) error {
	var urlErr *url.Error
	if !errors.As(err, &urlErr) {
		return err
	}
	if statusErr, ok := urlErr.Err.(*statusError); ok {
		return replaceLeaf(err, urlErr, statusErr)
	}
	return err
}
