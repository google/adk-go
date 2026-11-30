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
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/tool/openapitoolset"
)

func newTool(t *testing.T, cfg openapitoolset.ToolConfig) *openapitoolset.RESTAPITool {
	t.Helper()
	rt, err := openapitoolset.NewTool(cfg)
	if err != nil {
		t.Fatalf("NewTool() error = %v", err)
	}
	return rt
}

// opTool returns a tool named "t" for a GET of op.
func opTool(t *testing.T, op map[string]any) *openapitoolset.RESTAPITool {
	t.Helper()
	return newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "get"}, Operation: op})
}

// jsonOp decodes the JSON text of an Operation object.
func jsonOp(t *testing.T, text string) map[string]any {
	t.Helper()
	var op map[string]any
	if err := json.Unmarshal([]byte(text), &op); err != nil {
		t.Fatalf("json.Unmarshal(%s) error = %v", text, err)
	}
	return op
}

func toJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}
	return string(b)
}

func declJSON(t *testing.T, rt *openapitoolset.RESTAPITool) string {
	t.Helper()
	decl := rt.Declaration()
	if decl == nil {
		t.Fatal("Declaration() = nil")
	}
	return toJSON(t, decl.ParametersJsonSchema)
}

func propJSON(t *testing.T, rt *openapitoolset.RESTAPITool, name string) string {
	t.Helper()
	decl := rt.Declaration()
	if decl == nil {
		t.Fatal("Declaration() = nil")
	}
	schema, ok := decl.ParametersJsonSchema.(map[string]any)
	if !ok {
		t.Fatalf("ParametersJsonSchema is %T, want map[string]any", decl.ParametersJsonSchema)
	}
	props, ok := schema["properties"].(map[string]any)
	if !ok {
		t.Fatalf("properties is %T, want map[string]any", schema["properties"])
	}
	p, ok := props[name]
	if !ok {
		t.Fatalf("property %q missing; declaration is %s", name, toJSON(t, schema))
	}
	return toJSON(t, p)
}

func propertyNames(t *testing.T, rt *openapitoolset.RESTAPITool) []string {
	t.Helper()
	schema, ok := rt.Declaration().ParametersJsonSchema.(map[string]any)
	if !ok {
		t.Fatalf("ParametersJsonSchema is %T, want map[string]any", rt.Declaration().ParametersJsonSchema)
	}
	props, _ := schema["properties"].(map[string]any)
	names := []string{}
	for k := range props {
		names = append(names, k)
	}
	slices.Sort(names)
	return names
}

func wantErr(t *testing.T, err, sentinel error, text string) {
	t.Helper()
	if !errors.Is(err, sentinel) {
		t.Fatalf("error = %v, want one wrapping %v", err, sentinel)
	}
	if !strings.Contains(err.Error(), text) {
		t.Fatalf("error = %q, want it to contain %q", err, text)
	}
}

// bodyOp returns an Operation map whose JSON request body has the given schema.
func bodyOp(schema any) map[string]any {
	return map[string]any{"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{"schema": schema}}}}
}

func TestNewTool_NameKeptAndCutToSixtyRunes(t *testing.T) {
	tests := []struct{ name, want string }{
		{"MyTool.v1", "MyTool.v1"},
		{strings.Repeat("é", 61), strings.Repeat("é", 60)},
	}
	for _, tc := range tests {
		rt := newTool(t, openapitoolset.ToolConfig{Name: tc.name, Endpoint: openapitoolset.Endpoint{Method: "get"}, Operation: map[string]any{}})
		if got := rt.Name(); got != tc.want {
			t.Errorf("Name() = %q, want %q", got, tc.want)
		}
	}
}

func TestDeclaration_ParametersSchemaShape(t *testing.T) {
	rt := newTool(t, openapitoolset.ToolConfig{Name: "a_get", Description: "Gets it", Endpoint: openapitoolset.Endpoint{Method: "get"}, Operation: map[string]any{}})
	decl := rt.Declaration()
	if decl.Name != "a_get" || decl.Description != "Gets it" {
		t.Errorf("Declaration() name, description = %q, %q, want a_get, Gets it", decl.Name, decl.Description)
	}
	if got, want := declJSON(t, rt), `{"properties":{},"required":[],"title":"unnamed_Arguments","type":"object"}`; got != want {
		t.Errorf("declaration = %s, want %s", got, want)
	}
	withID := opTool(t, map[string]any{"operationId": "calendar.get"})
	if got, want := declJSON(t, withID), `{"properties":{},"required":[],"title":"calendar.get_Arguments","type":"object"}`; got != want {
		t.Errorf("declaration with id = %s, want %s", got, want)
	}
}

func TestDeclaration_ParameterProperties(t *testing.T) {
	rt := opTool(t, jsonOp(t, `{
		"operationId": "op",
		"parameters": [
			{"name": "id", "in": "path", "required": true, "schema": {"type": "string"}},
			{"name": "X-Trace-Id", "in": "header", "schema": {"type": "string"}},
			{"name": "sid", "in": "cookie", "schema": {"type": "string"}},
			{"name": "opt", "in": "query", "description": "D"},
			{"name": "bare", "in": "query"},
			{"$ref": "#/components/parameters/missing"}
		],
		"requestBody": {"content": {"application/json": {
			"schema": {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}
		}}}
	}`))
	want := `{"properties":{"a":{"type":"integer"},"bare":{"description":""},"id":{"description":"","type":"string"},"opt":{"description":"D"},"sid":{"description":"","type":"string"},"x_trace_id":{"description":"","type":"string"}},"required":["id","a"],"title":"op_Arguments","type":"object"}`
	if got := declJSON(t, rt); got != want {
		t.Errorf("declaration = %s, want %s", got, want)
	}
}

func TestDeclaration_ParameterDescriptionNotWrittenIntoOperation(t *testing.T) {
	rt := opTool(t, map[string]any{"parameters": []any{map[string]any{
		"name": "id", "in": "query", "description": "The id", "schema": map[string]any{"type": "string"},
	}}})
	params := rt.Operation()["parameters"].([]any)
	if got, want := toJSON(t, params[0].(map[string]any)["schema"]), `{"type":"string"}`; got != want {
		t.Errorf("Operation() parameter schema = %s, want %s", got, want)
	}
	if got, want := propJSON(t, rt, "id"), `{"description":"The id","type":"string"}`; got != want {
		t.Errorf("declaration property = %s, want %s", got, want)
	}
}

func TestDeclaration_DropsNullSchemaFields(t *testing.T) {
	rt := opTool(t, map[string]any{"parameters": []any{map[string]any{
		"name": "p", "in": "query",
		"schema": map[string]any{"type": "string", "default": nil, "example": nil, "enum": []any{"a", nil}},
	}}})
	if got, want := propJSON(t, rt, "p"), `{"description":"","enum":["a",null],"type":"string"}`; got != want {
		t.Errorf("property p = %s, want %s", got, want)
	}
}

func TestNewTool_BooleanSchemas(t *testing.T) {
	rejected := []struct {
		name string
		op   map[string]any
		text string
	}{
		{"parameter true", map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": true}}}, "schema must be an object"},
		{"parameter false", map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": false}}}, "schema must be an object"},
		{"media type true", bodyOp(true), "schema must be an object"},
		{"media type false", bodyOp(false), "schema must be an object"},
		{"property false", bodyOp(map[string]any{"type": "object", "properties": map[string]any{"a": false}}), "unsatisfiable false schema"},
	}
	for _, tc := range rejected {
		t.Run(tc.name, func(t *testing.T) {
			rt, err := openapitoolset.NewTool(openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "post"}, Operation: tc.op})
			wantErr(t, err, openapitoolset.ErrInvalidOperation, tc.text)
			if rt != nil {
				t.Errorf("NewTool() tool = %v, want nil", rt)
			}
		})
	}
	t.Run("true sub-schemas", func(t *testing.T) {
		rt := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "post"}, Operation: bodyOp(map[string]any{
			"type": "object",
			"properties": map[string]any{
				"a": true,
				"l": map[string]any{"type": "array", "items": true},
				"m": map[string]any{"type": "object", "additionalProperties": true},
			},
		})})
		want := `{"properties":{"a":{},"l":{"items":true,"type":"array"},"m":{"additionalProperties":true,"type":"object"}},"required":[],"title":"unnamed_Arguments","type":"object"}`
		if got := declJSON(t, rt); got != want {
			t.Errorf("declaration = %s, want %s", got, want)
		}
	})
}

func TestDeclaration_PropertyNames(t *testing.T) {
	type row struct {
		in, name string
		preserve bool
		want     string
	}
	rows := []row{
		{"query", "calendarId", false, "calendar_id"},
		{"query", "HTTPServer", false, "http_server"},
		{"query", "user.name", false, "user_name"},
		{"query", "if", false, "param_if"},
		{"query", "None", false, "none"},
		{"query", "from", false, "param_from"},
		{"query", "Class", false, "param_class"},
		{"query", "async", false, "param_async"},
		{"query", "match", false, "match"},
		{"query", "$", false, "query_param"},
		{"query", "", false, "query_param"},
		{"path", "$", false, "path_param"},
		{"header", "$", false, "header_param"},
		{"cookie", "$", false, "cookie_param"},
		{"body", "$", false, "body"},
		{"query", "if", true, "param_if"},
		{"query", "None", true, "param_None"},
		{"query", "Class", true, "Class"},
		{"query", "a-b", true, "a-b"},
		{"query", "123abc", true, "123abc"},
		{"query", "", true, "query_param"},
	}
	for _, r := range rows {
		t.Run(fmt.Sprintf("%s %q preserve=%v", r.in, r.name, r.preserve), func(t *testing.T) {
			op := map[string]any{"parameters": []any{map[string]any{"name": r.name, "in": r.in}}}
			if r.in == "body" {
				op = bodyOp(map[string]any{"type": "object", "properties": map[string]any{r.name: map[string]any{}}})
			}
			rt := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "get"}, Operation: op, PreservePropertyNames: r.preserve})
			if diff := cmp.Diff([]string{r.want}, propertyNames(t, rt)); diff != "" {
				t.Errorf("property names mismatch (-want +got):\n%s", diff)
			}
		})
	}
	t.Run("all 35 reserved words, preserve mode", func(t *testing.T) {
		reserved := strings.Fields("False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield")
		params := []any{}
		want := []string{}
		for _, k := range reserved {
			params = append(params, map[string]any{"name": k, "in": "query"})
			want = append(want, "param_"+k)
		}
		slices.Sort(want)
		rt := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "get"}, Operation: map[string]any{"parameters": params}, PreservePropertyNames: true})
		if diff := cmp.Diff(want, propertyNames(t, rt)); diff != "" {
			t.Errorf("property names mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestDeclaration_DedupesParameterNames(t *testing.T) {
	tests := []struct {
		name   string
		params []any
		want   string
	}{
		{
			name: "suffix skips a name already taken",
			params: []any{
				map[string]any{"name": "test", "in": "query", "description": "P1"},
				map[string]any{"name": "test_0", "in": "query", "description": "P2"},
				map[string]any{"name": "test", "in": "header", "description": "P3"},
			},
			want: `{"test":{"description":"P1"},"test_0":{"description":"P2"},"test_1":{"description":"P3"}}`,
		},
		{
			name: "later parameter collides with a generated name",
			params: []any{
				map[string]any{"name": "test", "in": "query", "description": "P1"},
				map[string]any{"name": "test", "in": "header", "description": "P2"},
				map[string]any{"name": "test_0", "in": "query", "description": "P3"},
			},
			want: `{"test":{"description":"P1"},"test_0":{"description":"P2"},"test_0_0":{"description":"P3"}}`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rt := opTool(t, map[string]any{"operationId": "op", "parameters": tc.params})
			schema := rt.Declaration().ParametersJsonSchema.(map[string]any)
			if got := toJSON(t, schema["properties"]); got != tc.want {
				t.Errorf("properties = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestDeclaration_RequestBodyForms(t *testing.T) {
	tests := []struct {
		name string
		op   string // JSON of the operation
		want string // JSON of properties and required
	}{
		{
			name: "object",
			op:   `{"requestBody":{"content":{"application/json":{"schema":{"type":"object","required":["a","zz"],"properties":{"a":{"type":"string"},"b":{"type":"string"}}}}}}}`,
			want: `{"a":{"type":"string"},"b":{"type":"string"}} ["a"]`,
		},
		{
			name: "object without properties",
			op:   `{"requestBody":{"content":{"application/json":{"schema":{"type":"object"}}}}}`,
			want: `{} []`,
		},
		{
			name: "array renamed after a parameter named array",
			op:   `{"parameters":[{"name":"array","in":"query"}],"requestBody":{"content":{"application/json":{"schema":{"type":"array","items":{"type":"string"}}}}}}`,
			want: `{"array":{"description":""},"array_0":{"items":{"type":"string"},"type":"array"}} []`,
		},
		{
			name: "typeless schema",
			op:   `{"requestBody":{"content":{"application/json":{"schema":{"properties":{"x":{"type":"string"}}}}}}}`,
			want: `{"body":{"properties":{"x":{"type":"string"}}}} []`,
		},
		{
			name: "anyOf",
			op:   `{"requestBody":{"content":{"application/json":{"schema":{"anyOf":[{"type":"string"},{"type":"integer"}]}}}}}`,
			want: `{"body":{"anyOf":[{"type":"string"},{"type":"integer"}]}} []`,
		},
		{
			name: "allOf",
			op:   `{"requestBody":{"content":{"application/json":{"schema":{"allOf":[{"type":"string"}]}}}}}`,
			want: `{"body":{"allOf":[{"type":"string"}]}} []`,
		},
		{
			name: "scalar",
			op:   `{"requestBody":{"content":{"application/json":{"schema":{"type":"string","description":"s"}}}}}`,
			want: `{"body":{"description":"s","type":"string"}} []`,
		},
		{
			name: "list type",
			op:   `{"requestBody":{"content":{"application/json":{"schema":{"type":["object","null"],"properties":{"x":{"type":"string"}}}}}}}`,
			want: `{"body":{"properties":{"x":{"type":"string"}},"type":["object","null"]}} []`,
		},
		{
			name: "empty content",
			op:   `{"requestBody":{"content":{}}}`,
			want: `{} []`,
		},
		{
			name: "media type without schema",
			op:   `{"requestBody":{"content":{"application/json":{}}}}`,
			want: `{"body":{}} []`,
		},
		{
			name: "first media type in sorted order only",
			op:   `{"requestBody":{"content":{"text/xml":{"schema":{"type":"object","properties":{"a":{"type":"string"}}}},"text/plain":{"schema":{"type":"string"}}}}}`,
			want: `{"body":{"type":"string"}} []`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rt := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "post"}, Operation: jsonOp(t, tc.op)})
			schema := rt.Declaration().ParametersJsonSchema.(map[string]any)
			if got := toJSON(t, schema["properties"]) + " " + toJSON(t, schema["required"]); got != tc.want {
				t.Errorf("properties and required = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestNewTool_DirectConstruction(t *testing.T) {
	empty := opTool(t, map[string]any{})
	if got, want := declJSON(t, empty), `{"properties":{},"required":[],"title":"unnamed_Arguments","type":"object"}`; got != want {
		t.Errorf("declaration = %s, want %s", got, want)
	}
	if got := toJSON(t, empty.Operation()); got != `{}` {
		t.Errorf("Operation() = %s, want {}", got)
	}

	op := map[string]any{"summary": "s", "parameters": []any{map[string]any{"name": "a", "in": "query"}}}
	rt := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{BaseURL: "https://h", Path: "/p", Method: "POST"}, Operation: op})
	op["summary"] = "changed"
	op["parameters"].([]any)[0].(map[string]any)["name"] = "b"
	if got, want := toJSON(t, rt.Operation()), `{"parameters":[{"in":"query","name":"a"}],"summary":"s"}`; got != want {
		t.Errorf("Operation() after caller change = %s, want %s", got, want)
	}
	if diff := cmp.Diff(openapitoolset.Endpoint{BaseURL: "https://h", Path: "/p", Method: "POST"}, rt.Endpoint()); diff != "" {
		t.Errorf("Endpoint() mismatch (-want +got):\n%s", diff)
	}
	if rt.IsLongRunning() {
		t.Error("IsLongRunning() = true, want false")
	}
}

func TestNewTool_AcceptsTypedGoCollections(t *testing.T) {
	rt := opTool(t, map[string]any{
		"parameters": []map[string]any{{"name": "n", "in": "query", "schema": map[string]any{"type": "integer", "default": 3}}},
		"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{
			"schema": map[string]any{"type": "object", "required": []string{"a"}, "properties": map[string]any{"a": map[string]any{"type": "string"}}},
		}}},
	})
	want := `{"properties":{"a":{"type":"string"},"n":{"default":3,"description":"","type":"integer"}},"required":["a"],"title":"unnamed_Arguments","type":"object"}`
	if got := declJSON(t, rt); got != want {
		t.Errorf("declaration = %s, want %s", got, want)
	}
}

func TestNewTool_RejectsInvalidOperationsAndConfig(t *testing.T) {
	get := openapitoolset.Endpoint{Method: "get"}
	tests := []struct {
		name     string
		cfg      openapitoolset.ToolConfig
		sentinel error
		text     string
	}{
		{"empty name", openapitoolset.ToolConfig{Endpoint: get, Operation: map[string]any{}}, openapitoolset.ErrInvalidToolConfig, "Name is required"},
		{"empty method", openapitoolset.ToolConfig{Name: "t", Operation: map[string]any{}}, openapitoolset.ErrInvalidToolConfig, "Endpoint.Method is required"},
		{"nil operation", openapitoolset.ToolConfig{Name: "t", Endpoint: get}, openapitoolset.ErrInvalidToolConfig, "Operation is required"},
		{"operation not JSON-serializable", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"x": func() {}}}, openapitoolset.ErrInvalidOperation, "json"},
		{"parameters is an object", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": map[string]any{}}}, openapitoolset.ErrInvalidOperation, "parameters must be an array"},
		{"parameter without name", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"in": "query"}}}}, openapitoolset.ErrInvalidOperation, "has no string name"},
		{"parameter without in", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p"}}}}, openapitoolset.ErrInvalidOperation, "in must be one of"},
		{"parameter in body", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "body"}}}}, openapitoolset.ErrInvalidOperation, "in must be one of"},
		{"parameter is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{"p"}}}, openapitoolset.ErrInvalidOperation, "must be an object"},
		{"request body is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"requestBody": "x"}}, openapitoolset.ErrInvalidOperation, "requestBody must be an object"},
		{"request body without content", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"requestBody": map[string]any{}}}, openapitoolset.ErrInvalidOperation, "content object"},
		{"request body reference", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"requestBody": map[string]any{"$ref": "#/components/requestBodies/B"}}}, openapitoolset.ErrInvalidOperation, "unresolved reference"},
		{"responses is an array", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": []any{}}}, openapitoolset.ErrInvalidOperation, "responses must be an object"},
		{"2xx response is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": map[string]any{"200": "x"}}}, openapitoolset.ErrInvalidOperation, "response 200 must be an object"},
		{"2xx response without description", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": map[string]any{"201": map[string]any{}}}}, openapitoolset.ErrInvalidOperation, "string description"},
		{"2xx response reference", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": map[string]any{"200": map[string]any{"$ref": "#/components/responses/R"}}}}, openapitoolset.ErrInvalidOperation, "unresolved reference"},
		{"2xx response schema type", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": map[string]any{"200": map[string]any{"description": "ok", "content": map[string]any{"application/json": map[string]any{"schema": map[string]any{"type": "Any"}}}}}}}, openapitoolset.ErrInvalidOperation, "schema type must be one of"},
		{"invalid schema type", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": map[string]any{"type": "Any"}}}}}, openapitoolset.ErrInvalidOperation, "schema type must be one of"},
		{"sub-schema is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": map[string]any{"type": "array", "items": "x"}}}}}, openapitoolset.ErrInvalidOperation, "a schema must be an object or a boolean"},
		{"properties is an array", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: bodyOp(map[string]any{"type": "object", "properties": []any{}})}, openapitoolset.ErrInvalidOperation, "properties must be an object"},
		{"anyOf is an object", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: bodyOp(map[string]any{"anyOf": map[string]any{}})}, openapitoolset.ErrInvalidOperation, "anyOf must be an array of schemas"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rt, err := openapitoolset.NewTool(tc.cfg)
			wantErr(t, err, tc.sentinel, tc.text)
			if rt != nil {
				t.Errorf("NewTool() tool = %v, want nil", rt)
			}
		})
	}

	t.Run("null parameters", func(t *testing.T) {
		direct := opTool(t, map[string]any{"parameters": nil})
		if got := propertyNames(t, direct); len(got) != 0 {
			t.Errorf("property names = %v, want none", got)
		}
	})
	t.Run("non-2xx responses are not validated", func(t *testing.T) {
		rt := opTool(t, map[string]any{"responses": map[string]any{"404": "x", "200": map[string]any{"description": "ok"}}})
		if rt.Name() != "t" {
			t.Errorf("Name() = %q, want t", rt.Name())
		}
	})
}

func TestRESTAPITool_OperationIsACopy(t *testing.T) {
	rt := opTool(t, map[string]any{"summary": "s", "parameters": []any{map[string]any{"name": "a", "in": "query"}}})

	delete(rt.Operation(), "summary")
	delete(rt.Declaration().ParametersJsonSchema.(map[string]any), "properties")

	if got, want := toJSON(t, rt.Operation()), `{"parameters":[{"in":"query","name":"a"}],"summary":"s"}`; got != want {
		t.Errorf("Operation() = %s, want %s", got, want)
	}
	if got, want := declJSON(t, rt), `{"properties":{"a":{"description":""}},"required":[],"title":"unnamed_Arguments","type":"object"}`; got != want {
		t.Errorf("declaration = %s, want %s", got, want)
	}
}

// Fails when a zero-value or nil *RESTAPITool panics or returns a
// declaration, an operation or an endpoint.
func TestRESTAPITool_ZeroValueIsInvalid(t *testing.T) {
	tests := map[string]*openapitoolset.RESTAPITool{
		"zero value":  new(openapitoolset.RESTAPITool),
		"nil pointer": nil,
	}
	for name, rt := range tests {
		t.Run(name, func(t *testing.T) {
			if got := rt.Declaration(); got != nil {
				t.Errorf("Declaration() = %+v, want nil", got)
			}
			if got := rt.Operation(); got != nil {
				t.Errorf("Operation() = %v, want nil", got)
			}
			if got := rt.Endpoint(); got != (openapitoolset.Endpoint{}) {
				t.Errorf("Endpoint() = %+v, want Endpoint{}", got)
			}
		})
	}
	if got := (*openapitoolset.RESTAPITool)(nil).Name(); got != "" {
		t.Errorf("nil Name() = %q, want empty", got)
	}
	if got := (*openapitoolset.RESTAPITool)(nil).Description(); got != "" {
		t.Errorf("nil Description() = %q, want empty", got)
	}
}

func TestRESTAPITool_OperationDropsNullKeys(t *testing.T) {
	rt := opTool(t, map[string]any{
		"description": nil,
		"x-top":       nil,
		"x-list":      []any{nil, map[string]any{"k": nil}},
		"custom":      []any{"a", nil},
		"parameters": []any{
			map[string]any{"name": "p", "in": "query", "schema": map[string]any{"type": "string", "default": nil, "enum": []any{"a", nil}}},
			map[string]any{"name": "q", "in": "query", "schema": map[string]any{"type": "object", "default": map[string]any{"z": nil}}},
		},
	})
	want := `{"custom":["a",null],"parameters":[{"in":"query","name":"p","schema":{"enum":["a",null],"type":"string"}},{"in":"query","name":"q","schema":{"default":{"z":null},"type":"object"}}],"x-list":[null,{"k":null}]}`
	if got := toJSON(t, rt.Operation()); got != want {
		t.Errorf("Operation() = %s, want %s", got, want)
	}
	if got, want := propJSON(t, rt, "q"), `{"default":{},"description":"","type":"object"}`; got != want {
		t.Errorf("property q = %s, want %s", got, want)
	}

	// Every $defs entry is a schema, whatever its name, as every properties entry is.
	defs := opTool(t, map[string]any{
		"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": map[string]any{
			"type": "object",
			"$defs": map[string]any{
				"Item":    map[string]any{"type": "object", "default": map[string]any{"z": nil}},
				"example": map[string]any{"type": "string", "description": nil},
			},
		}}},
	})
	wantDefs := `{"parameters":[{"in":"query","name":"p","schema":{"$defs":{"Item":{"default":{"z":null},"type":"object"},"example":{"type":"string"}},"type":"object"}}]}`
	if got := toJSON(t, defs.Operation()); got != wantDefs {
		t.Errorf("Operation() with $defs = %s, want %s", got, wantDefs)
	}
}
