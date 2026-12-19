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
	"net/http"
	"strings"
	"testing"
)

func TestNewRESTAPITool(t *testing.T) {
	tl, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient:  testClient,
		Name:        "one_of_request",
		Description: "",
		Endpoint:    Endpoint{BaseURL: "https://example.com", Path: "/one_of_request", Method: "post"},
		Operation: map[string]any{
			"operationId": "one_of_request",
			"requestBody": map[string]any{
				"content": map[string]any{
					"application/json": map[string]any{
						"schema": map[string]any{
							"oneOf":         []any{map[string]any{"type": "object", "properties": map[string]any{"type": map[string]any{"type": "string"}, "stage": map[string]any{"type": "string"}}}},
							"discriminator": map[string]any{"propertyName": "type"},
						},
					},
				},
			},
			"responses": map[string]any{"200": map[string]any{"description": "ok"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if tl.Name() != "one_of_request" {
		t.Errorf("name = %q", tl.Name())
	}
	props := tl.parameters["properties"].(map[string]any)
	if _, ok := props["body"]; !ok {
		t.Errorf("properties = %v, want body", props)
	}
	if _, ok := props[""]; ok {
		t.Error("empty-named property present")
	}
}

func TestNewRESTAPIToolEmptyOperation(t *testing.T) {
	tl, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "items_get_direct",
		Endpoint:   Endpoint{BaseURL: "http://localhost:1", Path: "/items", Method: "get"},
	})
	if err != nil {
		t.Fatal(err)
	}
	props := tl.parameters["properties"].(map[string]any)
	if len(props) != 0 {
		t.Errorf("properties = %v, want empty", props)
	}
	if op := tl.Operation(); len(op) != 0 {
		t.Errorf("Operation() = %v, want empty", op)
	}
}

func TestNewRESTAPIToolOperation(t *testing.T) {
	tl, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "get_item",
		Endpoint:   Endpoint{BaseURL: "https://example.com", Path: "/items/{id}", Method: "get"},
		Operation: map[string]any{
			"operationId": "getItem",
			"parameters":  []any{map[string]any{"name": "id", "in": "path", "required": true, "schema": map[string]any{"type": "string"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := tl.Endpoint(); got.Path != "/items/{id}" || got.Method != "get" {
		t.Errorf("Endpoint() = %+v", got)
	}
	op := tl.Operation()
	if op["operationId"] != "getItem" {
		t.Errorf("operationId = %v, want getItem", op["operationId"])
	}
	if params, _ := op["parameters"].([]any); len(params) != 1 {
		t.Errorf("parameters = %v, want one", op["parameters"])
	}
}

func TestNewRESTAPIToolRequiresName(t *testing.T) {
	if _, err := NewRESTAPITool(RESTAPIToolConfig{HTTPClient: testClient}); err == nil {
		t.Fatal("NewRESTAPITool succeeded, want error without a name")
	}
}

func TestNewRESTAPIToolRequiresHTTPClient(t *testing.T) {
	_, err := NewRESTAPITool(RESTAPIToolConfig{Name: "test_tool"})
	if err == nil || !strings.Contains(err.Error(), "HTTPClient is required") {
		t.Fatalf("NewRESTAPITool error = %v, want one naming the missing HTTPClient", err)
	}
}

func TestNewRESTAPIToolRequiresCheckRedirect(t *testing.T) {
	_, err := NewRESTAPITool(RESTAPIToolConfig{Name: "test_tool", HTTPClient: http.DefaultClient})
	if err == nil || !strings.Contains(err.Error(), "RESTAPIToolConfig.HTTPClient.CheckRedirect is required") {
		t.Fatalf("NewRESTAPITool error = %v, want one naming the missing CheckRedirect", err)
	}
}

func TestNewRESTAPIToolNameTruncated(t *testing.T) {
	long := ""
	for range 80 {
		long += "a"
	}
	tl, err := NewRESTAPITool(RESTAPIToolConfig{HTTPClient: testClient, Name: long})
	if err != nil {
		t.Fatal(err)
	}
	if len(tl.Name()) != maxToolNameLength {
		t.Errorf("name length = %d, want %d", len(tl.Name()), maxToolNameLength)
	}
}

func TestDeclaration(t *testing.T) {
	ts, err := New(Config{HTTPClient: testClient, Spec: loadFixture(t)})
	if err != nil {
		t.Fatal(err)
	}
	get, _ := ts.Tool("calendar_calendars_get")
	decl := get.Declaration()
	if decl.Name != "calendar_calendars_get" {
		t.Errorf("decl.Name = %q", decl.Name)
	}
	schema, ok := decl.ParametersJsonSchema.(map[string]any)
	if !ok {
		t.Fatalf("ParametersJsonSchema is %T, want map", decl.ParametersJsonSchema)
	}
	if schema["title"] != "calendar.calendars.get_Arguments" {
		t.Errorf("title = %v, want calendar.calendars.get_Arguments", schema["title"])
	}
	if schema["type"] != "object" {
		t.Errorf("type = %v, want object", schema["type"])
	}
	props := schema["properties"].(map[string]any)
	if _, ok := props["calendar_id"]; !ok {
		t.Errorf("calendar_id missing from %v", props)
	}
}
