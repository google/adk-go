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

package agentregistry_test

import (
	"io"
	"net/http"
	"strings"
)

// httpClient serves the examples from memory, so go test runs them with no
// credentials and no network. Config has no base-URL override, so a custom
// transport is the only offline option.
var httpClient = &http.Client{Transport: fakeRegistry{}}

// fakeRegistry answers registry reads by path and returns 404 for anything
// else.
type fakeRegistry struct{}

var fakeRecords = map[string]string{
	"/agents": `{"agents": [
		{"name": "projects/my-project/locations/global/agents/weather", "displayName": "weather_agent"},
		{"name": "projects/my-project/locations/global/agents/billing", "displayName": "billing_agent"}]}`,
	"/agents/weather": `{"displayName": "weather_agent", "description": "Reports the weather.",
		"protocols": [{"type": "A2A_AGENT", "protocolVersion": "1.0",
			"interfaces": [{"url": "https://weather.example/a2a", "protocolBinding": "JSONRPC"}]}]}`,
	"/mcpServers/search": `{"displayName": "search",
		"interfaces": [{"url": "https://search.example/mcp", "protocolBinding": "JSONRPC"}]}`,
}

func (fakeRegistry) RoundTrip(req *http.Request) (*http.Response, error) {
	path, inProject := strings.CutPrefix(req.URL.Path, "/v1/projects/my-project/locations/global")
	body, ok := fakeRecords[path]
	ok = ok && inProject
	status := http.StatusOK
	if !ok {
		status, body = http.StatusNotFound, `{"error": {"code": 404}}`
	}
	return &http.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": {"application/json"}},
		Body:       io.NopCloser(strings.NewReader(body)),
		Request:    req,
	}, nil
}
