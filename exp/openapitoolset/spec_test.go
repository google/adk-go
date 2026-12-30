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
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/getkin/kin-openapi/openapi3"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
)

// parse loads a JSON spec and parses it, failing the test on error.
func parse(t *testing.T, jsonSpec string) []*parsedOperation {
	t.Helper()
	doc, err := loadSpec([]byte(jsonSpec), newSpecLimits())
	if err != nil {
		t.Fatalf("loadSpec: %v", err)
	}
	ops, err := parseSpec(doc, false, newSpecLimits())
	if err != nil {
		t.Fatalf("parseSpec: %v", err)
	}
	return ops
}

// findParam returns the parameter with the given originalName and location.
func findParam(params []*apiParameter, name, location string) *apiParameter {
	for _, p := range params {
		if p.originalName == name && p.location == location {
			return p
		}
	}
	return nil
}

const minimalSpec = `{
  "openapi": "3.1.0",
  "info": {"title": "Minimal API", "version": "1.0.0"},
  "paths": {
    "/test": {
      "get": {
        "summary": "Test GET endpoint",
        "operationId": "testGet",
        "responses": {
          "200": {
            "description": "Successful response",
            "content": {"application/json": {"schema": {"type": "string"}}}
          }
        }
      }
    }
  }
}`

func TestParseMinimalSpec(t *testing.T) {
	ops := parse(t, minimalSpec)
	if len(ops) != 1 {
		t.Fatalf("got %d operations, want 1", len(ops))
	}
	op := ops[0]
	if op.name != "test_get" {
		t.Errorf("name = %q, want test_get", op.name)
	}
	if op.endpoint.Path != "/test" {
		t.Errorf("path = %q, want /test", op.endpoint.Path)
	}
	if op.endpoint.Method != "get" {
		t.Errorf("method = %q, want get", op.endpoint.Method)
	}
}

func TestParseSpecNoOperationID(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "Minimal API", "version": "1.0.0"},
  "paths": {"/test": {"get": {"responses": {"200": {"description": "ok"}}}}}
}`
	ops := parse(t, spec)
	if len(ops) != 1 {
		t.Fatalf("got %d operations, want 1", len(ops))
	}
	if ops[0].name != "test_get" {
		t.Errorf("name = %q, want test_get (auto-generated)", ops[0].name)
	}
}

func TestParseSpecMultipleMethods(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "API", "version": "1.0.0"},
  "paths": {
    "/test": {
      "get": {"operationId": "testGet", "responses": {"200": {"description": "ok"}}},
      "post": {"operationId": "testPost", "responses": {"200": {"description": "ok"}}}
    }
  }
}`
	ops := parse(t, spec)
	if len(ops) != 2 {
		t.Fatalf("got %d operations, want 2", len(ops))
	}
	names := map[string]bool{}
	for _, op := range ops {
		names[op.name] = true
	}
	if !names["test_get"] || !names["test_post"] {
		t.Errorf("names = %v, want test_get and test_post", names)
	}
}

func TestParseSpecWithParameters(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "API", "version": "1.0.0"},
  "paths": {
    "/test": {
      "get": {
        "operationId": "testGet",
        "parameters": [
          {"name": "param1", "in": "query", "schema": {"type": "string"}},
          {"name": "param2", "in": "header", "schema": {"type": "integer"}}
        ],
        "responses": {"200": {"description": "ok"}}
      }
    }
  }
}`
	ops := parse(t, spec)
	params := ops[0].params
	if len(params) != 2 {
		t.Fatalf("got %d params, want 2", len(params))
	}
	if params[0].originalName != "param1" || params[0].location != "query" {
		t.Errorf("param[0] = %q/%q, want param1/query", params[0].originalName, params[0].location)
	}
	if params[1].originalName != "param2" || params[1].location != "header" {
		t.Errorf("param[1] = %q/%q, want param2/header", params[1].originalName, params[1].location)
	}
}

func TestParseSpecWithRequestBody(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "API", "version": "1.0.0"},
  "paths": {
    "/test": {
      "post": {
        "operationId": "testPostWithBody",
        "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {"name": {"type": "string"}}}}}},
        "responses": {"200": {"description": "ok"}}
      }
    }
  }
}`
	ops := parse(t, spec)
	op := ops[0]
	if op.name != "test_post_with_body" {
		t.Errorf("name = %q, want test_post_with_body", op.name)
	}
	if len(op.params) != 1 || op.params[0].originalName != "name" {
		t.Fatalf("params = %+v, want one named name", op.params)
	}
	if op.params[0].location != "body" {
		t.Errorf("location = %q, want body", op.params[0].location)
	}
}

func TestParseSpecWithReference(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "API with Refs", "version": "1.0.0"},
  "paths": {
    "/test_ref": {
      "get": {
        "operationId": "testGetRef",
        "parameters": [{"name": "body", "in": "query", "schema": {"$ref": "#/components/schemas/MySchema"}}],
        "responses": {"200": {"description": "ok"}}
      }
    }
  },
  "components": {"schemas": {"MySchema": {"type": "object", "properties": {"name": {"type": "string"}}}}}
}`
	ops := parse(t, spec)
	p := ops[0].params[0]
	if p.schema["type"] != "object" {
		t.Errorf("resolved ref type = %v, want object", p.schema["type"])
	}
	props, ok := p.schema["properties"].(map[string]any)
	if !ok || props["name"] == nil {
		t.Errorf("resolved ref properties = %v, want name", p.schema["properties"])
	}
}

func TestParseSpecWithCircularReference(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "Circular", "version": "1.0.0"},
  "paths": {
    "/circular": {
      "get": {
        "operationId": "getCircular",
        "parameters": [{"name": "a", "in": "query", "schema": {"$ref": "#/components/schemas/A"}}],
        "responses": {"200": {"description": "ok"}}
      }
    }
  },
  "components": {"schemas": {
    "A": {"type": "object", "properties": {"b": {"$ref": "#/components/schemas/B"}}},
    "B": {"type": "object", "properties": {"a": {"$ref": "#/components/schemas/A"}}}
  }}
}`
	// The cycle must not hang or crash; it is broken by dropping the repeated $ref.
	ops := parse(t, spec)
	if len(ops) != 1 {
		t.Fatalf("got %d operations, want 1", len(ops))
	}
}

func TestParseNoPaths(t *testing.T) {
	ops := parse(t, `{"openapi": "3.1.0", "info": {"title": "No Paths", "version": "1.0.0"}}`)
	if len(ops) != 0 {
		t.Errorf("got %d operations, want 0", len(ops))
	}
}

func TestParseEmptyPathItem(t *testing.T) {
	ops := parse(t, `{"openapi": "3.1.0", "info": {"title": "x", "version": "1"}, "paths": {"/empty": null}}`)
	if len(ops) != 0 {
		t.Errorf("got %d operations, want 0", len(ops))
	}
}

func TestParseSpecServers(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "API", "version": "1.0.0"},
  "servers": [{"url": "https://api.example.com"}, {"url": "http://localhost:8000"}],
  "paths": {"/test": {"get": {"operationId": "testGet", "responses": {"200": {"description": "ok"}}}}}
}`
	op := parse(t, spec)[0]
	if op.endpoint.BaseURL != "https://api.example.com" {
		t.Errorf("baseURL = %q, want https://api.example.com", op.endpoint.BaseURL)
	}
}

func TestParseSpecServerVariables(t *testing.T) {
	tests := []struct {
		name, server, want string
	}{
		{
			name:   "host and path",
			server: `{"url": "https://{region}.api.example.com/{basePath}", "variables": {"region": {"default": "us", "enum": ["us", "eu"]}, "basePath": {"default": "v2"}}}`,
			want:   "https://us.api.example.com/v2",
		},
		{
			name:   "repeated placeholder",
			server: `{"url": "https://{v}.example.com/{v}", "variables": {"v": {"default": "x"}}}`,
			want:   "https://x.example.com/x",
		},
		{
			name:   "empty default",
			server: `{"url": "https://api.example.com{basePath}", "variables": {"basePath": {"default": ""}}}`,
			want:   "https://api.example.com",
		},
		{
			name:   "placeholder without variable",
			server: `{"url": "https://{region}.example.com", "variables": {"other": {"default": "x"}}}`,
			want:   "https://{region}.example.com",
		},
		{
			name:   "literal dollar in default",
			server: `{"url": "https://example.com/{stage}", "variables": {"stage": {"default": "$1"}}}`,
			want:   "https://example.com/$1",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spec := `{
  "openapi": "3.0.3",
  "info": {"title": "API", "version": "1.0.0"},
  "servers": [` + tc.server + `],
  "paths": {"/test": {"get": {"operationId": "testGet", "responses": {"200": {"description": "ok"}}}}}
}`
			op := parse(t, spec)[0]
			if op.endpoint.BaseURL != tc.want {
				t.Errorf("baseURL = %q, want %q", op.endpoint.BaseURL, tc.want)
			}
		})
	}
}

func TestParseSpecNoServers(t *testing.T) {
	op := parse(t, minimalSpec)[0]
	if op.endpoint.BaseURL != "" {
		t.Errorf("baseURL = %q, want empty", op.endpoint.BaseURL)
	}
}

func TestParseSpecDescription(t *testing.T) {
	tests := []struct {
		name, descField, want string
	}{
		{"description", `"description": "This is a test description.",`, "This is a test description."},
		{"empty", `"description": "", "summary": "",`, ""},
		{"none", ``, ""},
		{"summary_fallback", `"summary": "A summary",`, "A summary"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spec := `{
  "openapi": "3.1.0",
  "info": {"title": "API", "version": "1.0.0"},
  "paths": {"/test": {"get": {"operationId": "testGet", ` + tc.descField + ` "responses": {"200": {"description": "ok"}}}}}
}`
			op := parse(t, spec)[0]
			if op.description != tc.want {
				t.Errorf("description = %q, want %q", op.description, tc.want)
			}
		})
	}
}

func TestParseExternalRefError(t *testing.T) {
	// A reference to another document must be refused before it is fetched
	// or read, so that a spec cannot make New reach the network or the disk.
	const marker = "EXTERNAL DOCUMENT CONTENT"
	var requests atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		requests.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"x": {"type": "string", "description": %q}}`, marker)
	}))
	t.Cleanup(srv.Close)
	file := filepath.Join(t.TempDir(), "external.json")
	if err := os.WriteFile(file, fmt.Appendf(nil, `{"x": {"type": "string", "description": %q}}`, marker), 0o600); err != nil {
		t.Fatal(err)
	}

	tests := map[string]string{
		"http URL":      srv.URL + "/external.json#/x",
		"file URL":      "file://" + filepath.ToSlash(file) + "#/x",
		"absolute path": filepath.ToSlash(file) + "#/x",
		"relative path": "external_file.json#/x",
	}
	for name, ref := range tests {
		t.Run(name, func(t *testing.T) {
			spec := fmt.Sprintf(`{
  "openapi": "3.1.0",
  "info": {"title": "x", "version": "1"},
  "paths": {"/external": {"get": {"parameters": [{"name": "a", "in": "query", "schema": {"$ref": %q}}], "responses": {"200": {"description": "ok"}}}}}
}`, ref)
			requests.Store(0)
			for _, load := range []struct {
				name string
				run  func() error
			}{
				{"loadSpec", func() error { _, err := loadSpec([]byte(spec), newSpecLimits()); return err }},
				{"New", func() error {
					_, err := New(Config{Spec: []byte(spec), HTTPClient: testClient})
					return err
				}},
			} {
				err := load.run()
				if err == nil || !strings.Contains(err.Error(), "disallowed external reference") {
					t.Errorf("%s error = %v, want a disallowed external reference error", load.name, err)
				}
				if err != nil && strings.Contains(err.Error(), marker) {
					t.Errorf("%s error = %v, want no content of the external document", load.name, err)
				}
			}
			if n := requests.Load(); n != 0 {
				t.Errorf("server got %d requests, want 0", n)
			}
		})
	}
}

func TestParseSpecDeepRefs(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "Deep Refs", "version": "1.0.0"},
  "paths": {
    "/path1": {
      "post": {
        "operationId": "postPath1",
        "requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Request1"}}}},
        "responses": {"200": {"description": "ok"}}
      }
    }
  },
  "components": {"schemas": {
    "Request1": {"type": "object", "properties": {"req1_prop1": {"$ref": "#/components/schemas/Level1_1"}}},
    "Level1_1": {"type": "object", "properties": {"level1_1_prop1": {"$ref": "#/components/schemas/Level2_1"}}},
    "Level2_1": {"type": "object", "properties": {"level2_1_prop1": {"$ref": "#/components/schemas/Level3"}}},
    "Level3": {"type": "integer"}
  }}
}`
	op := parse(t, spec)[0]
	if op.name != "post_path1" {
		t.Fatalf("name = %q, want post_path1", op.name)
	}
	p := findParam(op.params, "req1_prop1", "body")
	if p == nil {
		t.Fatal("req1_prop1 not found")
	}
	// Walk req1_prop1 -> level1_1_prop1 -> level2_1_prop1 -> integer.
	l1 := p.schema["properties"].(map[string]any)["level1_1_prop1"].(map[string]any)
	l2 := l1["properties"].(map[string]any)["level2_1_prop1"].(map[string]any)
	if l2["type"] != "integer" {
		t.Errorf("deeply nested type = %v, want integer", l2["type"])
	}
}

func TestParseSpecDuplicateParameterNames(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "Dup", "version": "1.0.0"},
  "paths": {
    "/duplicate": {
      "post": {
        "operationId": "createWithDuplicate",
        "parameters": [{"name": "name", "in": "query", "schema": {"type": "string"}}],
        "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {"name": {"type": "integer"}}}}}},
        "responses": {"200": {"description": "ok"}}
      }
    }
  }
}`
	op := parse(t, spec)[0]
	if len(op.params) != 2 {
		t.Fatalf("got %d params, want 2", len(op.params))
	}
	query := findParam(op.params, "name", "query")
	body := findParam(op.params, "name", "body")
	if query == nil || query.pyName != "name" {
		t.Errorf("query param = %+v, want py_name name", query)
	}
	if body == nil || body.pyName != "name_0" {
		t.Errorf("body param = %+v, want py_name name_0", body)
	}
}

func TestParseSpecPathLevelParameters(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "Combine", "version": "1.0.0"},
  "paths": {
    "/test": {
      "parameters": [{"name": "global_param", "in": "query", "schema": {"type": "string"}}],
      "get": {
        "parameters": [{"name": "local_param", "in": "header", "schema": {"type": "integer"}}],
        "operationId": "testGet",
        "responses": {"200": {"description": "ok"}}
      }
    }
  }
}`
	op := parse(t, spec)[0]
	if len(op.params) != 2 {
		t.Fatalf("got %d params, want 2", len(op.params))
	}
	if findParam(op.params, "global_param", "query") == nil {
		t.Error("global_param (query) not found")
	}
	if findParam(op.params, "local_param", "header") == nil {
		t.Error("local_param (header) not found")
	}
}

func TestParseSpecOperationParamOverridesPathLevel(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "Accounts", "version": "1.0.0"},
  "paths": {
    "/accounts/{accountId}": {
      "parameters": [
        {"name": "accountId", "in": "path", "required": true, "schema": {"type": "string"}, "description": "Shared account id"},
        {"name": "accountId", "in": "header", "schema": {"type": "string"}}
      ],
      "get": {
        "operationId": "getAccount",
        "parameters": [{"name": "accountId", "in": "path", "required": true, "schema": {"type": "string"}, "description": "Account id, e.g. ACC-123"}],
        "responses": {"200": {"description": "ok"}}
      }
    }
  }
}`
	op := parse(t, spec)[0]
	var gotOrder [][2]string
	for _, p := range op.params {
		gotOrder = append(gotOrder, [2]string{p.originalName, p.location})
	}
	want := [][2]string{{"accountId", "path"}, {"accountId", "header"}}
	if len(gotOrder) != 2 || gotOrder[0] != want[0] || gotOrder[1] != want[1] {
		t.Fatalf("param order = %v, want %v", gotOrder, want)
	}
	// The operation-level path parameter wins, so its description is used.
	if d, _ := op.params[0].schema["description"].(string); d != "Account id, e.g. ACC-123" {
		t.Errorf("accountId description = %q, want the operation-level one", d)
	}
}

func TestParseSpecPathParamRequiredWhenOverrideOmitsIt(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "Accounts", "version": "1.0.0"},
  "paths": {
    "/accounts/{accountId}": {
      "parameters": [{"name": "accountId", "in": "path", "required": true, "schema": {"type": "string"}}],
      "get": {
        "operationId": "getAccount",
        "parameters": [
          {"name": "accountId", "in": "path", "schema": {"type": "string"}},
          {"name": "expand", "in": "query", "schema": {"type": "string"}}
        ],
        "responses": {"200": {"description": "ok"}}
      }
    }
  }
}`
	op := parse(t, spec)[0]
	required := map[string]bool{}
	for _, p := range op.params {
		required[p.originalName] = p.required
	}
	if !required["accountId"] {
		t.Error("accountId should be required even though the override omits the flag")
	}
	if required["expand"] {
		t.Error("expand should not be required")
	}
}

func TestParseSpecInvalidTypeSanitized(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "Any type", "version": "1.0.0"},
  "paths": {"/test": {"get": {"operationId": "testAnyType", "responses": {"200": {"description": "ok", "content": {"application/json": {"schema": {"type": "Any"}}}}}}}}
}`
	ops := parse(t, spec)
	if len(ops) != 1 || ops[0].name != "test_any_type" {
		t.Fatalf("ops = %+v, want one named test_any_type", ops)
	}
}

func TestParseSpecNestedInvalidTypes(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "Nested invalid", "version": "1.0.0"},
  "paths": {"/test": {"post": {
    "operationId": "testNestedInvalid",
    "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {
      "valid_prop": {"type": "string"},
      "invalid_prop": {"type": "Unknown"},
      "nested_obj": {"type": "object", "properties": {"deeply_invalid": {"type": "CustomType"}}}
    }}}}},
    "responses": {"200": {"description": "ok"}}
  }}}
}`
	op := parse(t, spec)[0]
	names := map[string]bool{}
	for _, p := range op.params {
		names[p.originalName] = true
	}
	for _, want := range []string{"valid_prop", "invalid_prop", "nested_obj"} {
		if !names[want] {
			t.Errorf("param %q missing; got %v", want, names)
		}
	}
	// The invalid nested type is dropped.
	invalid := findParam(op.params, "invalid_prop", "body")
	if _, ok := invalid.schema["type"]; ok {
		t.Errorf("invalid_prop kept its type; want it dropped")
	}
}

func TestSanitizeType(t *testing.T) {
	tests := []struct {
		name string
		in   any
		// want is the type left, or nil when it is dropped.
		want any
	}{
		{"drops invalid", "Any", nil},
		{"keeps valid", "string", "string"},
		{"lowercases", "Integer", "integer"},
		{"filters list", []any{"string", "Any", "null", "Unknown"}, []any{"string", "null"}},
		{"dedupes list", []any{"string", "String"}, []any{"string"}},
		{"drops all-invalid list", []any{"Any", "Unknown"}, nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m := map[string]any{"type": tc.in}
			sanitizeType(m)
			got, ok := m["type"]
			if tc.want == nil {
				if ok {
					t.Errorf("type = %v; want dropped", got)
				}
				return
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("type mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestParseSpecKeepsPropertyNamedType(t *testing.T) {
	// A property literally named "type" (common in calendar-style specs) must
	// not be treated as a type keyword.
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "API", "version": "1.0.0"},
  "paths": {"/test": {"get": {
    "operationId": "testGet",
    "parameters": [{"name": "p", "in": "query", "schema": {"type": "object", "properties": {"type": {"type": "string"}}}}],
    "responses": {"200": {"description": "ok"}}
  }}}
}`
	op := parse(t, spec)[0]
	props, _ := op.params[0].schema["properties"].(map[string]any)
	typeProp, ok := props["type"].(map[string]any)
	if !ok {
		t.Fatalf("properties = %v, want a property named type", op.params[0].schema["properties"])
	}
	if typeProp["type"] != "string" {
		t.Errorf("type property schema = %v, want type string", typeProp)
	}
}

func TestParseSpecKeepsSpecOrder(t *testing.T) {
	// kin-openapi holds paths, media types and properties in Go maps; the
	// tools and their body arguments still come in the order of the text.
	spec := `
openapi: 3.0.0
info: {title: Order, version: "1"}
paths:
  /zeta:
    post:
      operationId: zetaOp
      requestBody:
        content:
          text/plain: {schema: {type: string}}
          application/json:
            schema:
              type: object
              properties:
                second: {type: string}
                first: {type: string}
      responses: {"200": {description: ok}}
  /alpha:
    get:
      operationId: alphaOp
      responses: {"200": {description: ok}}
`
	ops := parse(t, spec)
	var names []string
	for _, op := range ops {
		names = append(names, op.name)
	}
	if diff := cmp.Diff([]string{"zeta_op", "alpha_op"}, names); diff != "" {
		t.Errorf("operation order mismatch (-want +got):\n%s", diff)
	}
	if ops[0].body == nil || ops[0].body.mediaType != "text/plain" {
		t.Errorf("body = %+v, want the first media type, text/plain", ops[0].body)
	}
}

func TestParseSpecKeepsBodyPropertyOrder(t *testing.T) {
	spec := `{
  "openapi": "3.0.0",
  "info": {"title": "Order", "version": "1"},
  "paths": {"/x": {"post": {
    "operationId": "x",
    "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {
      "zulu": {"type": "string"}, "alpha": {"type": "string"}, "mike": {"$ref": "#/components/schemas/M"}
    }}}}},
    "responses": {"200": {"description": "ok"}}
  }}},
  "components": {"schemas": {"M": {"type": "integer"}}}
}`
	var names []string
	for _, p := range parse(t, spec)[0].params {
		names = append(names, p.originalName)
	}
	if diff := cmp.Diff([]string{"zulu", "alpha", "mike"}, names); diff != "" {
		t.Errorf("body argument order mismatch (-want +got):\n%s", diff)
	}
}

func TestParseSpecMissingRefError(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "x", "version": "1"},
  "paths": {"/x": {"get": {"parameters": [{"name": "a", "in": "query", "schema": {"$ref": "#/components/schemas/Missing"}}], "responses": {"200": {"description": "ok"}}}}}
}`
	if _, err := loadSpec([]byte(spec), newSpecLimits()); err == nil {
		t.Fatal("loadSpec succeeded, want error for a reference that points at nothing")
	}
}

func TestParseSpecCircularReferenceIsCut(t *testing.T) {
	spec := `{
  "openapi": "3.1.0",
  "info": {"title": "Circular", "version": "1.0.0"},
  "paths": {"/c": {"get": {
    "operationId": "getCircular",
    "parameters": [{"name": "a", "in": "query", "schema": {"$ref": "#/components/schemas/A"}}],
    "responses": {"200": {"description": "ok"}}
  }}},
  "components": {"schemas": {
    "A": {"type": "object", "properties": {"b": {"$ref": "#/components/schemas/B"}}},
    "B": {"type": "object", "properties": {"a": {"$ref": "#/components/schemas/A"}}}
  }}
}`
	schema := parse(t, spec)[0].params[0].schema
	b := schema["properties"].(map[string]any)["b"].(map[string]any)
	if b["type"] != "object" {
		t.Errorf("b = %v, want the inlined object schema", b)
	}
	a := b["properties"].(map[string]any)["a"].(map[string]any)
	if len(a) != 0 {
		t.Errorf("a = %v, want the empty schema where the cycle repeats", a)
	}
}

// refDAGSpec returns a spec whose request body is a chain of depth schemas,
// each referring to the next twice, so that inlining it yields 2^depth
// copies of the last.
func refDAGSpec(depth int) string {
	var b strings.Builder
	b.WriteString(`{"openapi": "3.0.3", "info": {"title": "t", "version": "1"},
  "paths": {"/x": {"post": {"operationId": "x",
    "requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/S0"}}}},
    "responses": {"200": {"description": "ok"}}}}},
  "components": {"schemas": {`)
	for i := range depth {
		fmt.Fprintf(&b, `"S%d": {"type": "object", "properties": {"a": {"$ref": "#/components/schemas/S%d"}, "b": {"$ref": "#/components/schemas/S%d"}}}, `, i, i+1, i+1)
	}
	fmt.Fprintf(&b, `"S%d": {"type": "string"}}}}`, depth)
	return b.String()
}

func TestNewRejectsExponentialRefExpansion(t *testing.T) {
	// Unbounded, depth 30 would inline 2^30 schemas into one argument.
	_, err := New(Config{Spec: []byte(refDAGSpec(30)), HTTPClient: testClient})
	if !errors.Is(err, errSchemasTooLarge) || !errors.Is(err, errSpecTooLarge) {
		t.Fatalf("New error = %v, want errSchemasTooLarge", err)
	}
}

// sharedDAGSpec returns a spec whose one operation has params query
// parameters, each referring to the same 12-level schema DAG of 8,191 nodes,
// every schema in it carrying a description of descBytes bytes.
func sharedDAGSpec(params, descBytes int) []byte {
	desc := strings.Repeat("d", descBytes)
	var b strings.Builder
	b.WriteString(`{"openapi": "3.0.3", "info": {"title": "t", "version": "1"},
  "paths": {"/x": {"get": {"operationId": "x", "parameters": [`)
	for i := range params {
		if i > 0 {
			b.WriteString(",")
		}
		fmt.Fprintf(&b, `{"name": "q%d", "in": "query", "schema": {"$ref": "#/components/schemas/S0"}}`, i)
	}
	b.WriteString(`], "responses": {"200": {"description": "ok"}}}}},
  "components": {"schemas": {`)
	for i := range 12 {
		fmt.Fprintf(&b, `"S%d": {"type": "object", "description": %q, "properties": {"a": {"$ref": "#/components/schemas/S%d"}, "b": {"$ref": "#/components/schemas/S%d"}}},`, i, desc, i+1, i+1)
	}
	b.WriteString(`"S12": {"type": "string"}}}}`)
	return []byte(b.String())
}

func TestNewSpecWideSchemaBudget(t *testing.T) {
	for _, tc := range []struct {
		name              string
		params, descBytes int
	}{
		// Each parameter holds 8,191 nodes, 20 of them 163,820; budgeted per
		// argument, 3 KB of spec held 81 MiB.
		{name: "nodes across parameters", params: 20},
		// One parameter of 8,191 nodes, each with a 4 KB description that
		// inlining copies: 32 MiB of keywords.
		{name: "bytes of keywords", params: 1, descBytes: 4 << 10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := New(Config{Spec: sharedDAGSpec(tc.params, tc.descBytes), HTTPClient: testClient})
			if !errors.Is(err, errSchemasTooLarge) || !errors.Is(err, errSpecTooLarge) {
				t.Fatalf("New error = %v, want errSchemasTooLarge", err)
			}
		})
	}
	// The same shape under both totals loads.
	if _, err := New(Config{Spec: sharedDAGSpec(2, 100), HTTPClient: testClient}); err != nil {
		t.Errorf("New with 2 parameters error = %v, want nil", err)
	}
}

func TestNewAcceptsSharedRefsUnderCap(t *testing.T) {
	// 2^10 copies is well under the cap and loads.
	ts, err := New(Config{Spec: []byte(refDAGSpec(10)), HTTPClient: testClient})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := ts.Tool("x"); !ok {
		t.Error("tool x missing")
	}
}

// aliasFanOutSpec returns a YAML spec whose schema at each of depth levels
// has nine properties aliasing the level below, so expanding its aliases
// produces about 9^depth schemas. No operation uses them.
func aliasFanOutSpec(depth int) string {
	var b strings.Builder
	b.WriteString("openapi: 3.0.0\ninfo: {title: t, version: \"1\"}\npaths: {}\ncomponents:\n  schemas:\n    l0: &a0 {type: string}\n")
	for i := 1; i <= depth; i++ {
		fmt.Fprintf(&b, "    l%d: &a%d {type: object, properties: {", i, i)
		for j := 1; j <= 9; j++ {
			if j > 1 {
				b.WriteString(", ")
			}
			fmt.Fprintf(&b, "p%d: *a%d", j, i-1)
		}
		b.WriteString("}}\n")
	}
	return b.String()
}

func TestNewRejectsYAMLAliasExpansion(t *testing.T) {
	// Unchecked, five levels (716 bytes) decode into about 59,000 schemas and
	// 176 MB, and every further level multiplies that by nine.
	start := time.Now()
	_, err := New(Config{Spec: []byte(aliasFanOutSpec(5)), HTTPClient: testClient})
	if !errors.Is(err, errAliasesTooLarge) || !errors.Is(err, errSpecTooLarge) {
		t.Fatalf("New error = %v, want errAliasesTooLarge", err)
	}
	if d := time.Since(start); d > 100*time.Millisecond {
		t.Errorf("New took %v, want it to refuse before decoding", d)
	}
}

func TestNewRejectsYAMLAliasedStrings(t *testing.T) {
	// One 16 KB string aliased 400 times under an operation extension: few
	// nodes, but 6.4 MB once expanded. Unchecked, it allocates about 80 MB and
	// keeps 6 MB of operation JSON, and every further key of 400 aliases adds
	// as much again.
	var b strings.Builder
	fmt.Fprintf(&b, "openapi: 3.0.0\ninfo: {title: t, version: \"1\"}\nx-s: &s %s\npaths:\n  /a:\n    get:\n      operationId: a\n      responses: {\"200\": {description: ok}}\n      x-k: [*s", strings.Repeat("s", 16<<10))
	for range 399 {
		b.WriteString(", *s")
	}
	b.WriteString("]\n")
	_, err := New(Config{Spec: []byte(b.String()), HTTPClient: testClient})
	if !errors.Is(err, errAliasesTooLarge) || !errors.Is(err, errSpecTooLarge) {
		t.Fatalf("New error = %v, want errAliasesTooLarge", err)
	}
}

func TestNewAcceptsYAMLAnchors(t *testing.T) {
	// Anchors used as specs use them: a parameter shared by two operations,
	// and a schema merged into another with a merge key.
	const spec = `
openapi: 3.0.0
info: {title: t, version: "1"}
servers: [{url: "http://example.com"}]
paths:
  /pets:
    get:
      operationId: list_pets
      parameters:
        - &limit {name: limit, in: query, schema: {type: integer}}
      responses: {"200": {description: ok}}
  /toys:
    get:
      operationId: list_toys
      parameters: [*limit]
      responses: {"200": {description: ok}}
  /pet:
    post:
      operationId: add_pet
      requestBody:
        content:
          application/json:
            schema:
              type: object
              properties:
                pet:
                  <<: &named {type: object, properties: {name: {type: string}}}
                  required: [name]
      responses: {"200": {description: ok}}
`
	ts, err := New(Config{Spec: []byte(spec), HTTPClient: testClient})
	if err != nil {
		t.Fatalf("New error = %v", err)
	}
	for name, want := range map[string]string{
		"list_pets": `"limit"`,
		"list_toys": `"limit"`,
		"add_pet":   `"name":{"type":"string"}`,
	} {
		tl, ok := ts.Tool(name)
		if !ok {
			t.Fatalf("tool %s missing", name)
		}
		b, err := json.Marshal(tl.Declaration().ParametersJsonSchema)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(b), want) {
			t.Errorf("%s parameters = %s, want them to contain %s", name, b, want)
		}
	}
}

func TestSchemaMapDeeplyNestedIsLinear(t *testing.T) {
	// When each level encoded the whole subtree below it, 1,000 nested items
	// took 15 s and 7.6 GB. Specs that deep are refused before loading (see
	// maxDepth), so the schema is built in Go and converted directly.
	// Allocations are counted rather than time measured, so the test does not
	// depend on machine load: with linear work, doubling the depth about
	// doubles them, while the old quadratic work quadrupled them.
	nested := func(depth int) *openapi3.SchemaRef {
		s := &openapi3.SchemaRef{Value: &openapi3.Schema{Type: &openapi3.Types{"string"}}}
		for range depth {
			s = &openapi3.SchemaRef{Value: &openapi3.Schema{Type: &openapi3.Types{"array"}, Items: s}}
		}
		return s
	}
	allocs := func(depth int) float64 {
		s := nested(depth)
		return testing.AllocsPerRun(1, func() {
			if _, err := schemaMap(s, newSpecLimits()); err != nil {
				t.Fatal(err)
			}
		})
	}
	if small, large := allocs(500), allocs(1000); large > 3*small {
		t.Errorf("schemaMap allocated %.0f times at depth 1000 and %.0f at depth 500, want about twice as many", large, small)
	}

	const depth = 1000
	v, err := schemaMap(nested(depth), newSpecLimits())
	if err != nil {
		t.Fatal(err)
	}
	levels := 0
	for v["type"] == "array" {
		v, _ = v["items"].(map[string]any)
		levels++
	}
	if levels != depth || v["type"] != "string" {
		t.Errorf("schema has %d array levels over %v, want %d over a string", levels, v["type"], depth)
	}
}

// TestNewQueryOperation checks that an OpenAPI 3.2 query operation gets a
// tool that sends the QUERY method with its body, after the path's other
// operations, and that a custom method in additionalOperations gets none.
func TestNewQueryOperation(t *testing.T) {
	var gotMethod, gotBody string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		gotMethod, gotBody = r.Method, string(b)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"count": 2}`)
	}))
	t.Cleanup(srv.Close)
	spec := `{"openapi": "3.2.0", "info": {"title": "t", "version": "1"}, "servers": [{"url": "` + srv.URL + `"}],
  "paths": {"/pets": {
    "get": {"operationId": "list_pets", "responses": {"200": {"description": "ok"}}},
    "query": {"operationId": "search_pets",
      "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {"kind": {"type": "string"}}}}}},
      "responses": {"200": {"description": "ok"}}},
    "additionalOperations": {"PURGE": {"operationId": "purge_pets", "responses": {"200": {"description": "ok"}}}}}}}`
	ts, err := New(Config{Spec: []byte(spec), HTTPClient: testClient})
	if err != nil {
		t.Fatalf("New error = %v", err)
	}
	var names []string
	for _, tl := range ts.tools {
		names = append(names, tl.Name())
	}
	if diff := cmp.Diff([]string{"list_pets", "search_pets"}, names); diff != "" {
		t.Errorf("tools mismatch (-want +got):\n%s", diff)
	}
	tl, ok := ts.Tool("search_pets")
	if !ok {
		t.Fatal("tool search_pets missing")
	}
	if got := tl.Endpoint().Method; got != "query" {
		t.Errorf("endpoint method = %q, want query", got)
	}
	res := runTool(t, tl, map[string]any{"kind": "cat"})
	if gotMethod != "QUERY" || gotBody != `{"kind":"cat"}` || res["count"] != float64(2) {
		t.Errorf("sent %s %s, result %v; want QUERY {\"kind\":\"cat\"} and count 2", gotMethod, gotBody, res)
	}
}

// TestNewRecursiveRefWithSiblings checks that a recursive schema referenced
// by $refs with sibling keywords, which OpenAPI 3.1 allows and for which
// kin-openapi makes a separate copy per $ref, is cut at the repeat as in 3.0,
// where the siblings are dropped and the copies shared; and that a schema
// referenced twice side by side, not nested, is expanded both times.
func TestNewRecursiveRefWithSiblings(t *testing.T) {
	spec := func(version string) []byte {
		var props []string
		for i := range 8 {
			props = append(props, fmt.Sprintf(`"r%d": {"$ref": "#/components/schemas/Issue", "description": "rel"}`, i))
		}
		return []byte(`{"openapi": "` + version + `", "info": {"title": "t", "version": "1"},
  "paths": {"/i": {"post": {"operationId": "x",
    "requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Issue"}}}},
    "responses": {"200": {"description": "ok"}}}}},
  "components": {"schemas": {
    "Tag": {"type": "object", "properties": {"name": {"type": "string"}}},
    "Issue": {"type": "object", "properties": {
      "first": {"$ref": "#/components/schemas/Tag", "description": "a"},
      "second": {"$ref": "#/components/schemas/Tag", "description": "b"},
      ` + strings.Join(props, ", ") + `}}}}}`)
	}
	declaration := func(version string) map[string]any {
		ts, err := New(Config{Spec: spec(version), HTTPClient: testClient})
		if err != nil {
			t.Fatalf("New(%s) error = %v", version, err)
		}
		tl, _ := ts.Tool("x")
		return tl.Declaration().ParametersJsonSchema.(map[string]any)
	}
	got := declaration("3.1.0")
	props := got["properties"].(map[string]any)
	for i := range 8 {
		if r := props[fmt.Sprintf("r%d", i)].(map[string]any); r["type"] != nil {
			t.Errorf("r%d = %v, want the cycle cut", i, r)
		}
	}
	for _, name := range []string{"first", "second"} {
		if tag := props[name].(map[string]any); tag["type"] != "object" || tag["properties"] == nil {
			t.Errorf("%s = %v, want Tag expanded", name, tag)
		}
	}
	// 3.0 drops $ref siblings, so only the descriptions differ.
	want := declaration("3.0.3")
	ignoreDescriptions := cmpopts.IgnoreMapEntries(func(k string, _ any) bool { return k == "description" })
	if diff := cmp.Diff(want, got, ignoreDescriptions); diff != "" {
		t.Errorf("3.1 declaration differs from 3.0 beyond descriptions (-3.0 +3.1):\n%s", diff)
	}
}

func TestNewKeepsOperationRefs(t *testing.T) {
	// A response schema reused twice per level would expand to 2^30 copies
	// if inlined; Operation leaves the references in place, so New is fast.
	var b strings.Builder
	b.WriteString(`{"openapi": "3.0.3", "info": {"title": "t", "version": "1"},
  "paths": {"/x": {"get": {"operationId": "x",
    "parameters": [{"$ref": "#/components/parameters/q"}],
    "x-meta": {"$ref": "#/components/schemas/S30"},
    "responses": {"200": {"description": "ok", "content": {"application/json": {
      "schema": {"$ref": "#/components/schemas/S0"},
      "example": {"doc": {"$ref": "#/components/schemas/S30"}}}}}}}}},
  "components": {"parameters": {"q": {"name": "q", "in": "query", "schema": {"type": "integer"}}},
    "schemas": {`)
	for i := range 30 {
		fmt.Fprintf(&b, `"S%d": {"type": "object", "properties": {"a": {"$ref": "#/components/schemas/S%d"}, "b": {"$ref": "#/components/schemas/S%d"}}}, `, i, i+1, i+1)
	}
	b.WriteString(`"S30": {"type": "string"}}}}`)

	start := time.Now()
	ts, err := New(Config{Spec: []byte(b.String()), HTTPClient: testClient})
	if err != nil {
		t.Fatal(err)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("New took %v, want it not to expand the response schema", d)
	}
	tool, _ := ts.Tool("x")
	op := tool.Operation()
	content := op["responses"].(map[string]any)["200"].(map[string]any)["content"].(map[string]any)["application/json"].(map[string]any)
	for name, got := range map[string]any{
		"parameter":       op["parameters"].([]any)[0],
		"response schema": content["schema"],
		"example":         content["example"].(map[string]any)["doc"],
		"extension":       op["x-meta"],
	} {
		if _, isRef := got.(map[string]any)["$ref"]; !isRef {
			t.Errorf("%s = %v, want the $ref as written", name, got)
		}
	}
	// The declaration still has the referenced parameter's schema.
	if diff := cmp.Diff(map[string]any{"q": map[string]any{"type": "integer", "description": ""}}, tool.parameters["properties"]); diff != "" {
		t.Errorf("declaration properties mismatch (-want +got):\n%s", diff)
	}
}
