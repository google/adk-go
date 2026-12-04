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
	"encoding/pem"
	"fmt"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"

	"google.golang.org/adk/v2/tool/openapitoolset"
	"google.golang.org/adk/v2/tool/toolauth"
)

func ExampleRESTAPITool_Run() {
	// A stand-in for the real API.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"path":%q,"verbose":%q}`, r.URL.EscapedPath(), r.URL.Query().Get("verbose"))
	}))
	defer srv.Close()

	spec := fmt.Sprintf(`
openapi: 3.0.0
servers:
  - url: %s
paths:
  /pets/{petId}:
    get:
      operationId: getPet
      parameters:
        - name: petId
          in: path
          required: true
          schema: {type: string}
        - name: verbose
          in: query
          schema: {type: boolean}
`, srv.URL)
	ts, err := openapitoolset.New(openapitoolset.Config{SpecText: spec, SpecType: openapitoolset.SpecTypeYAML, AllowPrivateNetworkAccess: true})
	if err != nil {
		log.Fatal(err)
	}
	pet, _ := ts.Tool("get_pet")

	// The arguments use the declared names. The tool has no auth scheme, so a
	// nil context is enough; an agent passes the tool call's context.
	result, err := pet.Run(nil, map[string]any{"pet_id": "p 1", "verbose": true})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result["path"], result["verbose"])
	// Output:
	// /pets/p%201 true
}

// The specification declares an API key scheme, so Config.AuthCredential only
// has to supply the key. Every tool of the toolset sends it where the scheme
// says, here in the query parameter "apikey".
func ExampleNew_apiKey() {
	// A stand-in for the real API.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"apikey":%q}`, r.URL.Query().Get("apikey"))
	}))
	defer srv.Close()

	spec := fmt.Sprintf(`
openapi: 3.0.0
servers:
  - url: %s
security:
  - api_key: []
components:
  securitySchemes:
    api_key:
      type: apiKey
      in: query
      name: apikey
paths:
  /weather:
    get:
      operationId: getWeather
`, srv.URL)
	ts, err := openapitoolset.New(openapitoolset.Config{
		SpecText:                  spec,
		SpecType:                  openapitoolset.SpecTypeYAML,
		AllowPrivateNetworkAccess: true,
		AuthCredential: &toolauth.Credential{
			AuthType: toolauth.CredentialTypeAPIKey,
			APIKey:   "YOUR_API_KEY",
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	weather, _ := ts.Tool("get_weather")
	scheme := weather.AuthScheme()
	fmt.Println(scheme.Type, scheme.In, scheme.Name)

	// A configured API key is sent as it is. An agent passes the tool call's
	// context, where the tool first looks for a credential stored in the
	// session; without a context the tool skips that lookup.
	result, err := weather.Run(nil, map[string]any{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result["apikey"])
	// Output:
	// apiKey query apikey
	// YOUR_API_KEY
}

// By default (AllowPrivateNetworkAccess false), a tool refuses requests to
// loopback, private, link-local, or internal addresses and returns a
// model-facing error map without sending any HTTP request.
func ExampleRESTAPITool_Run_ssrfBlocked() {
	t, err := openapitoolset.NewTool(openapitoolset.ToolConfig{
		Name:      "fetch_local",
		Endpoint:  openapitoolset.Endpoint{BaseURL: "http://127.0.0.1", Path: "/secret", Method: "get"},
		Operation: map[string]any{},
	})
	if err != nil {
		log.Fatal(err)
	}
	result, err := t.Run(nil, map[string]any{})
	if err != nil {
		log.Fatal(err)
	}
	msg := result["error"].(string)
	fmt.Println(strings.Contains(msg, "Blocked host."))
	// Output:
	// true
}

// Query parameters follow OpenAPI style and explode rules: exploded object
// parameters with declared properties spread only those properties, deepObject
// writes name[key]=value, and cookie parameters are sent unquoted in one
// Cookie header.
func ExampleRESTAPITool_Run_queryAndCookieParams() {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"query":%q,"cookie":%q}`, r.URL.RawQuery, r.Header.Get("Cookie"))
	}))
	defer srv.Close()

	spec := fmt.Sprintf(`
openapi: 3.0.0
servers:
  - url: %s
paths:
  /search:
    get:
      operationId: searchItems
      parameters:
        - name: filter
          in: query
          style: form
          explode: true
          schema:
            type: object
            properties:
              color: {type: string}
        - name: meta
          in: query
          style: deepObject
          explode: true
          schema:
            type: object
        - name: flags
          in: cookie
          schema:
            type: array
            items: {type: boolean}
`, srv.URL)
	ts, err := openapitoolset.New(openapitoolset.Config{
		SpecText:                  spec,
		SpecType:                  openapitoolset.SpecTypeYAML,
		AllowPrivateNetworkAccess: true,
	})
	if err != nil {
		log.Fatal(err)
	}
	search, _ := ts.Tool("search_items")
	result, err := search.Run(nil, map[string]any{
		"filter": map[string]any{"color": "blue", "undeclared": "dropped"},
		"meta":   map[string]any{"tier": "gold"},
		"flags":  []any{true, false},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result["query"])
	fmt.Println(result["cookie"])
	// Output:
	// color=blue&meta%5Btier%5D=gold
	// flags=true,false
}

// Config.CABundlePath trusts a PEM CA certificate file on the default HTTP
// client without replacing HTTPClient (keeping automatic Google API mTLS
// active for googleapis.com endpoints).
func ExampleNew_caBundlePath() {
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"ok":true}`)
	}))
	defer srv.Close()

	caFile, err := os.CreateTemp("", "example-ca-*.pem")
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = os.Remove(caFile.Name()) }()
	if err := pem.Encode(caFile, &pem.Block{Type: "CERTIFICATE", Bytes: srv.Certificate().Raw}); err != nil {
		log.Fatal(err)
	}
	if err := caFile.Close(); err != nil {
		log.Fatal(err)
	}

	spec := fmt.Sprintf(`{"openapi":"3.0.0","servers":[{"url":%q}],"paths":{"/ping":{"get":{"operationId":"ping"}}}}`, srv.URL)
	ts, err := openapitoolset.New(openapitoolset.Config{
		SpecText:                  spec,
		SpecType:                  openapitoolset.SpecTypeJSON,
		CABundlePath:              caFile.Name(),
		AllowPrivateNetworkAccess: true,
	})
	if err != nil {
		log.Fatal(err)
	}
	ping, _ := ts.Tool("ping")
	result, err := ping.Run(nil, map[string]any{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result["ok"])
	// Output:
	// true
}
