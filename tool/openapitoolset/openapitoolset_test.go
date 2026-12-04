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
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/openapitoolset"
	"google.golang.org/adk/v2/tool/toolauth"
)

func newToolset(t *testing.T, cfg openapitoolset.Config) *openapitoolset.Toolset {
	t.Helper()
	ts, err := openapitoolset.New(cfg)
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	if ts == nil {
		t.Fatal("New() returned a nil toolset and no error")
	}
	return ts
}

func yamlToolset(t *testing.T, text string) *openapitoolset.Toolset {
	t.Helper()
	return newToolset(t, openapitoolset.Config{SpecText: text, SpecType: openapitoolset.SpecTypeYAML})
}

func jsonToolset(t *testing.T, text string) *openapitoolset.Toolset {
	t.Helper()
	return newToolset(t, openapitoolset.Config{SpecText: text})
}

func newTool(t *testing.T, cfg openapitoolset.ToolConfig) *openapitoolset.RESTAPITool {
	t.Helper()
	rt, err := openapitoolset.NewTool(cfg)
	if err != nil {
		t.Fatalf("NewTool() error = %v", err)
	}
	return rt
}

func toolNames(t *testing.T, ts tool.Toolset) []string {
	t.Helper()
	tools, err := ts.Tools(nil)
	if err != nil {
		t.Fatalf("Tools() error = %v", err)
	}
	names := []string{}
	for _, tl := range tools {
		names = append(names, tl.Name())
	}
	return names
}

func mustTool(t *testing.T, ts *openapitoolset.Toolset, name string) *openapitoolset.RESTAPITool {
	t.Helper()
	rt, ok := ts.Tool(name)
	if !ok || rt == nil {
		t.Fatalf("Tool(%q) = (%v, %v), want a tool", name, rt, ok)
	}
	return rt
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

// pingSpec returns a Spec map with one operation whose operationId is id.
func pingSpec(id string) map[string]any {
	return map[string]any{"paths": map[string]any{"/p": map[string]any{"get": map[string]any{"operationId": id}}}}
}

func TestNew_AcceptsSpecInputForms(t *testing.T) {
	tests := []struct {
		name string
		cfg  openapitoolset.Config
	}{
		{"json text, empty type", openapitoolset.Config{SpecText: `{"paths":{"/p":{"get":{"operationId":"ping"}}}}`}},
		{"json text, json type", openapitoolset.Config{SpecText: `{"paths":{"/p":{"get":{"operationId":"ping"}}}}`, SpecType: openapitoolset.SpecTypeJSON}},
		{"yaml text", openapitoolset.Config{SpecText: "paths:\n  /p:\n    get:\n      operationId: ping\n", SpecType: openapitoolset.SpecTypeYAML}},
		{"spec map ignores spec type", openapitoolset.Config{Spec: pingSpec("ping"), SpecType: "xml"}},
		{"spec map wins over text", openapitoolset.Config{Spec: pingSpec("ping"), SpecText: `{"paths":{"/p":{"get":{"operationId":"pong"}}}}`}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ts := newToolset(t, tc.cfg)
			if diff := cmp.Diff([]string{"ping"}, toolNames(t, ts)); diff != "" {
				t.Errorf("tool names mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestNew_RejectsBadSpecInput(t *testing.T) {
	tests := []struct {
		name     string
		cfg      openapitoolset.Config
		sentinel error
		text     string
	}{
		{"empty config", openapitoolset.Config{}, openapitoolset.ErrNoSpec, ""},
		{"empty spec map and text", openapitoolset.Config{Spec: map[string]any{}}, openapitoolset.ErrNoSpec, ""},
		{"json array root", openapitoolset.Config{SpecText: "[1]"}, openapitoolset.ErrInvalidSpec, "The OpenAPI specification must be an object"},
		{"yaml scalar root", openapitoolset.Config{SpecText: "just text", SpecType: openapitoolset.SpecTypeYAML}, openapitoolset.ErrInvalidSpec, "The OpenAPI specification must be an object"},
		{"malformed json", openapitoolset.Config{SpecText: "{"}, openapitoolset.ErrInvalidSpec, ""},
		{"trailing json value", openapitoolset.Config{SpecText: "{} {}"}, openapitoolset.ErrInvalidSpec, ""},
		{"unknown spec type", openapitoolset.Config{SpecText: "{}", SpecType: "xml"}, openapitoolset.ErrUnsupportedSpecType, "Unsupported spec type: xml"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ts, err := openapitoolset.New(tc.cfg)
			wantErr(t, err, tc.sentinel, tc.text)
			if ts != nil {
				t.Errorf("New() toolset = %v, want nil", ts)
			}
		})
	}
}

func TestNew_DoesNotMutateOrAliasCallerSpec(t *testing.T) {
	param := map[string]any{"name": "p", "in": "query", "schema": map[string]any{"type": "string"}}
	spec := map[string]any{
		"paths": map[string]any{"/a": map[string]any{"get": map[string]any{
			"operationId": "get_a",
			"parameters":  []any{map[string]any{"$ref": "#/components/parameters/P"}},
		}}},
		"components": map[string]any{"parameters": map[string]any{"P": param}},
	}
	before := toJSON(t, spec)

	ts := newToolset(t, openapitoolset.Config{Spec: spec})

	if after := toJSON(t, spec); after != before {
		t.Errorf("caller spec changed by New:\nbefore %s\nafter  %s", before, after)
	}
	spec["paths"] = nil
	delete(param, "name")
	got := toJSON(t, mustTool(t, ts, "get_a").Operation()["parameters"])
	if want := `[{"in":"query","name":"p","schema":{"type":"string"}}]`; got != want {
		t.Errorf("Operation()[parameters] = %s, want %s", got, want)
	}
}

func TestNew_AcceptsTypedGoCollections(t *testing.T) {
	typed := map[string]any{
		"servers": []map[string]any{{"url": "https://a.example"}},
		"paths": map[string]any{"/items": map[string]any{"post": map[string]any{
			"operationId": "createItem",
			"parameters": []map[string]any{
				{"name": "limit", "in": "query", "required": true, "schema": map[string]any{"type": "integer", "default": 5}},
			},
			"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{
				"schema": map[string]any{
					"type":       "object",
					"required":   []string{"id"},
					"properties": map[string]any{"id": map[string]any{"type": "string"}},
				},
			}}},
		}}},
	}
	untyped := map[string]any{
		"servers": []any{map[string]any{"url": "https://a.example"}},
		"paths": map[string]any{"/items": map[string]any{"post": map[string]any{
			"operationId": "createItem",
			"parameters": []any{
				map[string]any{"name": "limit", "in": "query", "required": true, "schema": map[string]any{"type": "integer", "default": 5.0}},
			},
			"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{
				"schema": map[string]any{
					"type":       "object",
					"required":   []any{"id"},
					"properties": map[string]any{"id": map[string]any{"type": "string"}},
				},
			}}},
		}}},
	}
	for name, spec := range map[string]map[string]any{"typed": typed, "untyped": untyped} {
		t.Run(name, func(t *testing.T) {
			rt := mustTool(t, newToolset(t, openapitoolset.Config{Spec: spec}), "create_item")
			if got := rt.Endpoint().BaseURL; got != "https://a.example" {
				t.Errorf("Endpoint().BaseURL = %q, want %q", got, "https://a.example")
			}
			want := `{"properties":{"id":{"type":"string"},"limit":{"default":5,"description":"","type":"integer"}},"required":["limit","id"],"title":"createItem_Arguments","type":"object"}`
			if got := declJSON(t, rt); got != want {
				t.Errorf("declaration = %s, want %s", got, want)
			}
		})
	}
}

func TestToolset_ListsToolsInSpecOrder(t *testing.T) {
	tests := []struct {
		name string
		cfg  openapitoolset.Config
		want []string
	}{
		{
			name: "json text keeps document order",
			cfg:  openapitoolset.Config{SpecText: `{"paths":{"/zeta":{"get":{"operationId":"zeta_get"}},"/alpha":{"get":{"operationId":"alpha_get"}}}}`},
			want: []string{"zeta_get", "alpha_get"},
		},
		{
			name: "yaml text keeps document order",
			cfg: openapitoolset.Config{SpecType: openapitoolset.SpecTypeYAML, SpecText: `
paths:
  /zeta:
    get: {operationId: zeta_get}
  /alpha:
    get: {operationId: alpha_get}
`},
			want: []string{"zeta_get", "alpha_get"},
		},
		{
			name: "spec map sorts paths",
			cfg: openapitoolset.Config{Spec: map[string]any{"paths": map[string]any{
				"/zeta":  map[string]any{"get": map[string]any{"operationId": "zeta_get"}},
				"/alpha": map[string]any{"get": map[string]any{"operationId": "alpha_get"}},
			}}},
			want: []string{"alpha_get", "zeta_get"},
		},
		{
			name: "fixed method order",
			cfg: openapitoolset.Config{SpecType: openapitoolset.SpecTypeYAML, SpecText: `
paths:
  /m:
    trace: {operationId: m_trace}
    delete: {operationId: m_delete}
    post: {operationId: m_post}
    get: {operationId: m_get}
    options: {operationId: m_options}
    patch: {operationId: m_patch}
    put: {operationId: m_put}
    head: {operationId: m_head}
`},
			want: []string{"m_get", "m_post", "m_put", "m_delete", "m_patch", "m_head", "m_options", "m_trace"},
		},
		{
			name: "null path item skipped",
			cfg: openapitoolset.Config{SpecType: openapitoolset.SpecTypeYAML, SpecText: `
paths:
  /a: null
  /b:
    get: {operationId: b_get}
`},
			want: []string{"b_get"},
		},
		{
			name: "path-level keys are not methods",
			cfg: openapitoolset.Config{SpecType: openapitoolset.SpecTypeYAML, SpecText: `
paths:
  /c:
    summary: s
    x-ext: 1
    parameters: []
    get: {operationId: c_get}
`},
			want: []string{"c_get"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if diff := cmp.Diff(tc.want, toolNames(t, newToolset(t, tc.cfg))); diff != "" {
				t.Errorf("tool names mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

const twoToolsYAML = `
paths:
  /item:
    get: {operationId: getItem}
  /items:
    get: {operationId: listItems}
`

func TestToolset_FilterPrefixAndLookup(t *testing.T) {
	t.Run("filter on unprefixed names", func(t *testing.T) {
		ts := newToolset(t, openapitoolset.Config{
			SpecText: twoToolsYAML, SpecType: openapitoolset.SpecTypeYAML,
			ToolFilter:     tool.AllowedToolsPredicate([]string{"get_item"}),
			ToolNamePrefix: "my_api",
		})
		if diff := cmp.Diff([]string{"my_api_get_item"}, toolNames(t, ts)); diff != "" {
			t.Errorf("Tools() names mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"get_item"}, toolNames(t, ts.Unwrap())); diff != "" {
			t.Errorf("Unwrap().Tools() names mismatch (-want +got):\n%s", diff)
		}
		if got := mustTool(t, ts, "list_items").Name(); got != "list_items" {
			t.Errorf("Tool(list_items).Name() = %q, want list_items", got)
		}
	})
	t.Run("filter does not see prefixed names", func(t *testing.T) {
		ts := newToolset(t, openapitoolset.Config{
			SpecText: twoToolsYAML, SpecType: openapitoolset.SpecTypeYAML,
			ToolFilter:     tool.AllowedToolsPredicate([]string{"my_api_get_item"}),
			ToolNamePrefix: "my_api",
		})
		if diff := cmp.Diff([]string{}, toolNames(t, ts)); diff != "" {
			t.Errorf("Tools() names mismatch (-want +got):\n%s", diff)
		}
	})
	t.Run("prefixed tools and lookup", func(t *testing.T) {
		ts := newToolset(t, openapitoolset.Config{SpecText: twoToolsYAML, SpecType: openapitoolset.SpecTypeYAML, ToolNamePrefix: "my_api"})
		first, err := ts.Tools(nil)
		if err != nil {
			t.Fatalf("Tools() error = %v", err)
		}
		rt, ok := first[0].(*openapitoolset.RESTAPITool)
		if !ok {
			t.Fatalf("Tools()[0] is %T, want *RESTAPITool", first[0])
		}
		if got := rt.Declaration().Name; got != "my_api_get_item" {
			t.Errorf("prefixed Declaration().Name = %q, want my_api_get_item", got)
		}
		first[0] = nil
		if diff := cmp.Diff([]string{"my_api_get_item", "my_api_list_items"}, toolNames(t, ts)); diff != "" {
			t.Errorf("second Tools() names mismatch (-want +got):\n%s", diff)
		}
		if got := mustTool(t, ts, "get_item").Name(); got != "get_item" {
			t.Errorf("Tool(get_item).Name() = %q, want get_item", got)
		}
		for _, name := range []string{"my_api_get_item", "", "nope"} {
			if got, ok := ts.Tool(name); ok || got != nil {
				t.Errorf("Tool(%q) = (%v, %v), want (nil, false)", name, got, ok)
			}
		}
	})
}

func TestToolset_ListsDuplicateToolNames(t *testing.T) {
	ts := yamlToolset(t, `
paths:
  /a:
    get: {operationId: getItem}
  /b:
    get: {operationId: get_item}
`)
	if diff := cmp.Diff([]string{"get_item", "get_item_2"}, toolNames(t, ts)); diff != "" {
		t.Errorf("tool names mismatch (-want +got):\n%s", diff)
	}
	if got := mustTool(t, ts, "get_item").Endpoint().Path; got != "/a" {
		t.Errorf("Tool(get_item).Endpoint().Path = %q, want /a", got)
	}
	if got := mustTool(t, ts, "get_item_2").Endpoint().Path; got != "/b" {
		t.Errorf("Tool(get_item_2).Endpoint().Path = %q, want /b", got)
	}
}

func TestToolset_ConcurrentUse(t *testing.T) {
	ts := yamlToolset(t, `
paths:
  /item:
    get:
      operationId: getItem
      parameters:
        - {name: id, in: query, schema: {type: string}}
`)
	var wg sync.WaitGroup
	for range 16 {
		wg.Go(func() {
			for range 50 {
				tools, err := ts.Tools(nil)
				if err != nil {
					t.Errorf("Tools() error = %v", err)
					return
				}
				tools[0] = nil
				rt, ok := ts.Tool("get_item")
				if !ok {
					t.Error("Tool(get_item) not found")
					return
				}
				rt.Declaration().ParametersJsonSchema.(map[string]any)["x"] = 1
				rt.Operation()["x"] = 1
			}
		})
	}
	wg.Wait()
	want := `{"properties":{"id":{"description":"","type":"string"}},"required":[],"title":"getItem_Arguments","type":"object"}`
	if got := declJSON(t, mustTool(t, ts, "get_item")); got != want {
		t.Errorf("declaration = %s, want %s", got, want)
	}
}

func TestNew_ToolNames(t *testing.T) {
	tests := []struct {
		operationID string
		want        string
	}{
		{"calendar.calendars.get", "calendar_calendars_get"},
		{"createUser", "create_user"},
		{"HTTPServerError", "http_server_error"},
		{"XMLHttpRequest2go", "xml_http_request2go"},
		{"éa", "a"},
		{strings.Repeat("a", 59) + "_yz", strings.Repeat("a", 59)},
		{strings.Repeat("x", 70), strings.Repeat("x", 60)},
	}
	for _, tc := range tests {
		t.Run(tc.operationID, func(t *testing.T) {
			ts := newToolset(t, openapitoolset.Config{Spec: pingSpec(tc.operationID)})
			if diff := cmp.Diff([]string{tc.want}, toolNames(t, ts)); diff != "" {
				t.Errorf("tool names mismatch (-want +got):\n%s", diff)
			}
		})
	}
	noID := []struct {
		path, method, want string
	}{
		{"/items", "get", "items_get"},
		{"/Users/{userId}/Orders", "post", "users_user_id_orders_post"},
		{"/", "get", "get"},
	}
	for _, tc := range noID {
		t.Run(tc.method+" "+tc.path, func(t *testing.T) {
			spec := map[string]any{"paths": map[string]any{tc.path: map[string]any{tc.method: map[string]any{}}}}
			if diff := cmp.Diff([]string{tc.want}, toolNames(t, newToolset(t, openapitoolset.Config{Spec: spec}))); diff != "" {
				t.Errorf("tool names mismatch (-want +got):\n%s", diff)
			}
		})
	}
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

func TestNew_RejectsEmptyOperationID(t *testing.T) {
	cfgs := map[string]openapitoolset.Config{
		"empty string": {Spec: pingSpec("")},
		"yaml null":    {SpecText: "paths:\n  /p:\n    get:\n      operationId:\n", SpecType: openapitoolset.SpecTypeYAML},
	}
	for name, cfg := range cfgs {
		t.Run(name, func(t *testing.T) {
			ts, err := openapitoolset.New(cfg)
			wantErr(t, err, openapitoolset.ErrInvalidOperation, "Operation ID is missing")
			if ts != nil {
				t.Errorf("New() toolset = %v, want nil", ts)
			}
		})
	}
}

func TestNew_DescriptionFallback(t *testing.T) {
	tests := []struct {
		name string
		op   map[string]any
		want string
	}{
		{"description wins", map[string]any{"operationId": "op", "description": "D", "summary": "S"}, "D"},
		{"empty description", map[string]any{"operationId": "op", "description": "", "summary": "S"}, "S"},
		{"summary only", map[string]any{"operationId": "op", "summary": "S"}, "S"},
		{"neither", map[string]any{"operationId": "op"}, ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spec := map[string]any{"paths": map[string]any{"/a": map[string]any{"get": tc.op}}}
			if got := mustTool(t, newToolset(t, openapitoolset.Config{Spec: spec}), "op").Description(); got != tc.want {
				t.Errorf("Description() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestNew_EndpointFromSpec(t *testing.T) {
	tests := []struct {
		name    string
		servers string
		want    openapitoolset.Endpoint
	}{
		{"first server, trailing slash kept", `servers: [{url: "https://x/v1/"}, {url: "https://y"}]`, openapitoolset.Endpoint{BaseURL: "https://x/v1/", Path: "/a/{id}", Method: "get"}},
		{"no servers", ``, openapitoolset.Endpoint{Path: "/a/{id}", Method: "get"}},
		{"server without url", `servers: [{}]`, openapitoolset.Endpoint{Path: "/a/{id}", Method: "get"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ts := yamlToolset(t, tc.servers+"\npaths:\n  /a/{id}:\n    get: {operationId: g}\n")
			if diff := cmp.Diff(tc.want, mustTool(t, ts, "g").Endpoint()); diff != "" {
				t.Errorf("Endpoint() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestNew_OperationHoldsResolvedPathLevelParameters(t *testing.T) {
	ts := yamlToolset(t, `
paths:
  /items:
    parameters:
      - $ref: '#/components/parameters/Q'
      - $ref: '#/components/parameters/H'
    get:
      parameters:
        - {name: a, in: query}
  /none:
    get: {operationId: none}
components:
  parameters:
    Q: {name: q, in: query}
    H: {name: h, in: header}
`)
	op := mustTool(t, ts, "items_get").Operation()
	if got, want := toJSON(t, op["parameters"]), `[{"in":"query","name":"a"},{"in":"query","name":"q"},{"in":"header","name":"h"}]`; got != want {
		t.Errorf("Operation()[parameters] = %s, want %s", got, want)
	}
	if got := op["operationId"]; got != "items_get" {
		t.Errorf("Operation()[operationId] = %v, want items_get", got)
	}
	if got := toJSON(t, mustTool(t, ts, "none").Operation()["parameters"]); got != `[]` {
		t.Errorf("Operation()[parameters] without parameters = %s, want []", got)
	}
}

func TestNew_OperationParameterOverridesPathLevelParameter(t *testing.T) {
	ts := yamlToolset(t, `
paths:
  /a:
    parameters:
      - {name: q, in: query, schema: {type: integer}}
    get:
      operationId: same
      parameters:
        - {name: q, in: query, schema: {type: string}}
  /b:
    parameters:
      - {name: q, in: header, schema: {type: integer}}
    get:
      operationId: other
      parameters:
        - {name: q, in: query, schema: {type: string}}
`)
	same := mustTool(t, ts, "same")
	if got, want := declJSON(t, same), `{"properties":{"q":{"description":"","type":"string"}},"required":[],"title":"same_Arguments","type":"object"}`; got != want {
		t.Errorf("declaration = %s, want %s", got, want)
	}
	if got, want := toJSON(t, same.Operation()["parameters"]), `[{"in":"query","name":"q","schema":{"type":"string"}}]`; got != want {
		t.Errorf("Operation()[parameters] = %s, want %s", got, want)
	}
	if got, want := declJSON(t, mustTool(t, ts, "other")), `{"properties":{"q":{"description":"","type":"string"},"q_0":{"description":"","type":"integer"}},"required":[],"title":"other_Arguments","type":"object"}`; got != want {
		t.Errorf("declaration with another location = %s, want %s", got, want)
	}
}

func TestNew_ParameterDescriptionNotWrittenIntoOperation(t *testing.T) {
	ts := yamlToolset(t, `
paths:
  /a:
    get:
      operationId: op
      parameters:
        - {name: id, in: query, description: The id, schema: {type: string}}
        - {name: tag, in: query, description: Param desc, schema: {type: string, description: Schema desc}}
`)
	rt := mustTool(t, ts, "op")
	params := rt.Operation()["parameters"].([]any)
	if got, want := toJSON(t, params[0].(map[string]any)["schema"]), `{"type":"string"}`; got != want {
		t.Errorf("Operation() parameter schema = %s, want %s", got, want)
	}
	if got, want := propJSON(t, rt, "id"), `{"description":"The id","type":"string"}`; got != want {
		t.Errorf("declaration property id = %s, want %s", got, want)
	}
	if got, want := propJSON(t, rt, "tag"), `{"description":"Schema desc","type":"string"}`; got != want {
		t.Errorf("declaration property tag = %s, want %s", got, want)
	}
}

func TestDeclaration_PathParameterIsAlwaysRequired(t *testing.T) {
	tests := []struct {
		name  string
		param map[string]any
		want  string
	}{
		{"path required omitted", map[string]any{"name": "id", "in": "path", "schema": map[string]any{"type": "string"}}, `["id"]`},
		{"path required false", map[string]any{"name": "id", "in": "path", "required": false, "schema": map[string]any{"type": "string"}}, `["id"]`},
		{"query required true", map[string]any{"name": "q", "in": "query", "required": true, "schema": map[string]any{"type": "string"}}, `["q"]`},
		{"query required false", map[string]any{"name": "q", "in": "query", "required": false, "schema": map[string]any{"type": "string"}}, `[]`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rt := newTool(t, openapitoolset.ToolConfig{
				Name:      "t",
				Endpoint:  openapitoolset.Endpoint{Method: "get"},
				Operation: map[string]any{"parameters": []any{tc.param}},
			})
			schema := rt.Declaration().ParametersJsonSchema.(map[string]any)
			if got := toJSON(t, schema["required"]); got != tc.want {
				t.Errorf("required = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestPreservesLargeIntegers(t *testing.T) {
	const largeInt int64 = 9007199254740993
	wantProp := `{"default":9007199254740993,"description":"","enum":[9007199254740993],"type":"integer"}`

	t.Run("NewTool Go map", func(t *testing.T) {
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:     "t",
			Endpoint: openapitoolset.Endpoint{Method: "get"},
			Operation: map[string]any{"parameters": []any{map[string]any{
				"name": "id", "in": "query",
				"schema": map[string]any{"type": "integer", "default": largeInt, "enum": []any{largeInt}},
			}}},
		})
		if got := propJSON(t, rt, "id"); got != wantProp {
			t.Errorf("declaration property id = %s, want %s", got, wantProp)
		}
		wantOp := `{"parameters":[{"in":"query","name":"id","schema":{"default":9007199254740993,"enum":[9007199254740993],"type":"integer"}}]}`
		if got := toJSON(t, rt.Operation()); got != wantOp {
			t.Errorf("Operation() = %s, want %s", got, wantOp)
		}
	})

	t.Run("New JSON text", func(t *testing.T) {
		rt := mustTool(t, jsonToolset(t, `{"paths":{"/a":{"get":{"operationId":"op","parameters":[{"name":"id","in":"query","schema":{"type":"integer","default":9007199254740993,"enum":[9007199254740993]}}]}}}}`), "op")
		if got := propJSON(t, rt, "id"); got != wantProp {
			t.Errorf("declaration property id = %s, want %s", got, wantProp)
		}
	})

	t.Run("New YAML text", func(t *testing.T) {
		rt := mustTool(t, yamlToolset(t, "paths:\n  /a:\n    get:\n      operationId: op\n      parameters:\n        - name: id\n          in: query\n          schema:\n            type: integer\n            default: 9007199254740993\n            enum: [9007199254740993]\n"), "op")
		if got := propJSON(t, rt, "id"); got != wantProp {
			t.Errorf("declaration property id = %s, want %s", got, wantProp)
		}
	})
}

// oneParamSpec is a YAML spec with paths before components whose operation op
// has one query parameter p with the given schema.
func oneParamSpec(schema, schemas string) string {
	return fmt.Sprintf(`
paths:
  /a:
    get:
      operationId: op
      parameters:
        - name: p
          in: query
          schema: %s
components:
  schemas: %s
`, schema, schemas)
}

func TestNew_ResolvesInternalRefs(t *testing.T) {
	tests := []struct {
		name, schema, schemas, want string
	}{
		{
			name:    "siblings dropped",
			schema:  `{"$ref": "#/components/schemas/S", "description": "dropped"}`,
			schemas: `{"S": {"type": "string"}}`,
			want:    `{"description":"","type":"string"}`,
		},
		{
			name:    "self cycle cut",
			schema:  `{"$ref": "#/components/schemas/Node"}`,
			schemas: `{"Node": {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}, "v": {"type": "string"}}}}`,
			want:    `{"description":"","properties":{"child":{},"v":{"type":"string"}},"type":"object"}`,
		},
		{
			name:    "cycle cut keeps siblings",
			schema:  `{"$ref": "#/components/schemas/Node"}`,
			schemas: `{"Node": {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node", "description": "kid"}, "v": {"type": "string"}}}}`,
			want:    `{"description":"","properties":{"child":{"description":"kid"},"v":{"type":"string"}},"type":"object"}`,
		},
		{
			name:    "two-step cycle",
			schema:  `{"$ref": "#/components/schemas/A"}`,
			schemas: `{"A": {"type": "object", "properties": {"b": {"$ref": "#/components/schemas/B"}}}, "B": {"type": "object", "properties": {"a": {"$ref": "#/components/schemas/A"}}}}`,
			want:    `{"description":"","properties":{"b":{"properties":{"a":{}},"type":"object"}},"type":"object"}`,
		},
		{
			name:    "no ~1 unescaping",
			schema:  `{"$ref": "#/paths/~1a/get/operationId"}`,
			schemas: `{}`,
			want:    `{"$ref":"#/paths/~1a/get/operationId","description":""}`,
		},
		{
			name:    "null target stays dangling",
			schema:  `{"$ref": "#/components/schemas/N"}`,
			schemas: `{"N": null}`,
			want:    `{"$ref":"#/components/schemas/N","description":""}`,
		},
		{
			name:    "property named $ref",
			schema:  `{"type": "object", "properties": {"$ref": {"type": "string"}}}`,
			schemas: `{}`,
			want:    `{"description":"","properties":{"$ref":{"type":"string"}},"type":"object"}`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rt := mustTool(t, yamlToolset(t, oneParamSpec(tc.schema, tc.schemas)), "op")
			if got := propJSON(t, rt, "p"); got != tc.want {
				t.Errorf("property p = %s, want %s", got, tc.want)
			}
		})
	}
	t.Run("one target used twice", func(t *testing.T) {
		rt := mustTool(t, yamlToolset(t, `
paths:
  /a:
    get:
      operationId: op
      parameters:
        - {name: p, in: query, schema: {$ref: '#/components/schemas/S'}}
        - {name: q, in: query, schema: {$ref: '#/components/schemas/S'}}
components:
  schemas:
    S: {type: string}
`), "op")
		for _, name := range []string{"p", "q"} {
			if got, want := propJSON(t, rt, name), `{"description":"","type":"string"}`; got != want {
				t.Errorf("property %s = %s, want %s", name, got, want)
			}
		}
	})
}

func TestNew_DanglingRefUsedTwiceStaysDangling(t *testing.T) {
	rt := mustTool(t, yamlToolset(t, `
paths:
  /a:
    get:
      operationId: op
      parameters:
        - {name: p, in: query, schema: {$ref: '#/c/missing'}}
        - {name: q, in: query, schema: {$ref: '#/c/missing'}}
`), "op")
	for _, name := range []string{"p", "q"} {
		if got, want := propJSON(t, rt, name), `{"$ref":"#/c/missing","description":""}`; got != want {
			t.Errorf("property %s = %s, want %s", name, got, want)
		}
	}

	ts := yamlToolset(t, `
paths:
  /a:
    get:
      operationId: one
      parameters: [{$ref: '#/components/parameters/missing'}]
  /b:
    get:
      operationId: two
      parameters: [{$ref: '#/components/parameters/missing'}]
`)
	if diff := cmp.Diff([]string{"one", "two"}, toolNames(t, ts)); diff != "" {
		t.Errorf("tool names mismatch (-want +got):\n%s", diff)
	}
	for _, name := range []string{"one", "two"} {
		want := `{"properties":{},"required":[],"title":"` + name + `_Arguments","type":"object"}`
		if got := declJSON(t, mustTool(t, ts, name)); got != want {
			t.Errorf("declaration of %s = %s, want %s", name, got, want)
		}
	}
}

func TestNew_RefCutDependsOnTraversalOrder(t *testing.T) {
	ref := func(name string) map[string]any { return map[string]any{"$ref": "#/components/schemas/" + name} }
	spec := map[string]any{
		"paths": map[string]any{"/a": map[string]any{"get": map[string]any{
			"operationId": "op",
			"parameters":  []any{map[string]any{"name": "p", "in": "query", "schema": ref("A")}},
		}}},
		"components": map[string]any{"schemas": map[string]any{
			"A": map[string]any{"type": "object", "properties": map[string]any{"b": ref("B")}},
			"B": map[string]any{"type": "object", "properties": map[string]any{"a": ref("A")}},
		}},
	}
	fromMap := mustTool(t, newToolset(t, openapitoolset.Config{Spec: spec}), "op")
	if got, want := propJSON(t, fromMap, "p"), `{"description":"","properties":{"b":{}},"type":"object"}`; got != want {
		t.Errorf("property p from Spec map = %s, want %s", got, want)
	}

	text := `{"paths":{"/a":{"get":{"operationId":"op","parameters":[{"name":"p","in":"query","schema":{"$ref":"#/components/schemas/A"}}]}}},` +
		`"components":{"schemas":{"A":{"type":"object","properties":{"b":{"$ref":"#/components/schemas/B"}}},"B":{"type":"object","properties":{"a":{"$ref":"#/components/schemas/A"}}}}}}`
	fromText := mustTool(t, jsonToolset(t, text), "op")
	if got, want := propJSON(t, fromText, "p"), `{"description":"","properties":{"b":{"properties":{"a":{}},"type":"object"}},"type":"object"}`; got != want {
		t.Errorf("property p from JSON text = %s, want %s", got, want)
	}
}

func TestNew_ExternalRefIsError(t *testing.T) {
	for _, ref := range []string{"other.yaml#/x", "http://h/x.json#/y"} {
		t.Run(ref, func(t *testing.T) {
			ts, err := openapitoolset.New(openapitoolset.Config{SpecText: oneParamSpec(`{"$ref": "`+ref+`"}`, `{}`), SpecType: openapitoolset.SpecTypeYAML})
			wantErr(t, err, openapitoolset.ErrExternalRef, "External references not supported: "+ref)
			if ts != nil {
				t.Errorf("New() toolset = %v, want nil", ts)
			}
		})
	}
}

func TestNew_UnresolvedRefsInBodyAndResponse(t *testing.T) {
	tests := []struct {
		name string
		op   string
		text string // empty when the spec builds
	}{
		{"request body ref", `{"operationId":"op","requestBody":{"$ref":"#/components/requestBodies/R"}}`, "Request body contains unresolved reference"},
		{"smallest 2xx response ref", `{"operationId":"op","responses":{"200":{"$ref":"#/components/responses/R"}}}`, "openapitoolset"},
		{"larger 2xx response ref", `{"operationId":"op","responses":{"200":{"description":"ok"},"201":{"$ref":"#/components/responses/R"}}}`, ""},
		{"non-2xx response ref", `{"operationId":"op","responses":{"404":{"$ref":"#/components/responses/R"}}}`, ""},
		{"false response schema", `{"operationId":"op","responses":{"200":{"description":"ok","content":{"application/json":{"schema":false}}}}}`, "openapitoolset"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ts, err := openapitoolset.New(openapitoolset.Config{SpecText: `{"paths":{"/a":{"get":` + tc.op + `}}}`})
			if tc.text == "" {
				if err != nil {
					t.Fatalf("New() error = %v, want nil", err)
				}
				mustTool(t, ts, "op")
				return
			}
			wantErr(t, err, openapitoolset.ErrInvalidOperation, tc.text)
		})
	}
}

func TestNew_SanitizesSchemaTypes(t *testing.T) {
	ts := jsonToolset(t, `{
		"paths": {"/a": {"get": {
			"operationId": "op",
			"security": [{"k": []}],
			"parameters": [{"name": "p", "in": "query", "schema": {"type": "object", "properties": {
				"a": {"type": "Any"},
				"b": {"type": "String"},
				"c": {"type": ["String", "Any", "string", "null"]},
				"d": {"type": ["Any"]},
				"type": {"type": "string"},
				"e": {"type": "object", "example": {"type": "Widget"}}
			}}}]
		}}},
		"components": {"securitySchemes": {"k": {"type": "apiKey", "in": "header", "name": "X", "x-meta": {"type": "Foo"}}}}
	}`)
	rt := mustTool(t, ts, "op")
	want := `{"description":"","properties":{"a":{},"b":{"type":"string"},"c":{"type":["string","null"]},"d":{},"e":{"example":{},"type":"object"},"type":{"type":"string"}},"type":"object"}`
	if got := propJSON(t, rt, "p"); got != want {
		t.Errorf("property p = %s, want %s", got, want)
	}
	wantScheme := &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X", Extra: map[string]any{"x-meta": map[string]any{"type": "Foo"}}}
	if diff := cmp.Diff(wantScheme, rt.AuthScheme()); diff != "" {
		t.Errorf("AuthScheme() mismatch (-want +got):\n%s", diff)
	}
}

const nonStringKeysYAML = `
paths:
  /a:
    get:
      operationId: getItem
      x-codes:
        200: ok
      parameters:
        - name: p
          in: query
          schema:
            type: string
            example:
              1: a
      responses:
        %s:
          description: ok
`

func TestNew_YAMLNonStringKeys(t *testing.T) {
	rt := mustTool(t, yamlToolset(t, fmt.Sprintf(nonStringKeysYAML, `"200"`)), "get_item")
	if got, want := toJSON(t, rt.Operation()["x-codes"]), `{"200":"ok"}`; got != want {
		t.Errorf("Operation()[x-codes] = %s, want %s", got, want)
	}
	if got, want := propJSON(t, rt, "p"), `{"description":"","example":{"1":"a"},"type":"string"}`; got != want {
		t.Errorf("property p = %s, want %s", got, want)
	}

	ts, err := openapitoolset.New(openapitoolset.Config{SpecText: fmt.Sprintf(nonStringKeysYAML, `200`), SpecType: openapitoolset.SpecTypeYAML})
	wantErr(t, err, openapitoolset.ErrInvalidOperation, "200")
	if ts != nil {
		t.Errorf("New() toolset = %v, want nil", ts)
	}
}

func TestDeclaration_ParametersSchemaShape(t *testing.T) {
	rt := mustTool(t, yamlToolset(t, "paths:\n  /a:\n    get: {description: Gets it}\n"), "a_get")
	decl := rt.Declaration()
	if decl.Name != "a_get" || decl.Description != "Gets it" {
		t.Errorf("Declaration() name, description = %q, %q, want a_get, Gets it", decl.Name, decl.Description)
	}
	if got, want := declJSON(t, rt), `{"properties":{},"required":[],"title":"a_get_Arguments","type":"object"}`; got != want {
		t.Errorf("declaration = %s, want %s", got, want)
	}

	direct := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "get"}, Operation: map[string]any{}})
	if got, want := declJSON(t, direct), `{"properties":{},"required":[],"title":"unnamed_Arguments","type":"object"}`; got != want {
		t.Errorf("direct declaration = %s, want %s", got, want)
	}
	withID := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "get"}, Operation: map[string]any{"operationId": "calendar.get"}})
	if got, want := declJSON(t, withID), `{"properties":{},"required":[],"title":"calendar.get_Arguments","type":"object"}`; got != want {
		t.Errorf("direct declaration with id = %s, want %s", got, want)
	}
}

func TestDeclaration_ParameterProperties(t *testing.T) {
	rt := mustTool(t, yamlToolset(t, `
paths:
  /a/{id}:
    post:
      operationId: op
      parameters:
        - {name: id, in: path, required: true, schema: {type: string}}
        - {name: X-Trace-Id, in: header, schema: {type: string}}
        - {name: sid, in: cookie, schema: {type: string}}
        - {name: opt, in: query, description: D}
        - {name: bare, in: query}
        - {$ref: '#/components/parameters/missing'}
      requestBody:
        content:
          application/json:
            schema: {type: object, required: [a], properties: {a: {type: integer}}}
`), "op")
	want := `{"properties":{"a":{"type":"integer"},"bare":{"description":""},"id":{"description":"","type":"string"},"opt":{"description":"D"},"sid":{"description":"","type":"string"},"x_trace_id":{"description":"","type":"string"}},"required":["id","a"],"title":"op_Arguments","type":"object"}`
	if got := declJSON(t, rt); got != want {
		t.Errorf("declaration = %s, want %s", got, want)
	}
}

func TestDeclaration_DropsNullSchemaFields(t *testing.T) {
	rt := mustTool(t, yamlToolset(t, oneParamSpec(`{type: string, default: null, example: null, enum: ["a", null]}`, `{}`)), "op")
	if got, want := propJSON(t, rt, "p"), `{"description":"","enum":["a",null],"type":"string"}`; got != want {
		t.Errorf("property p = %s, want %s", got, want)
	}
}

// bodyOp returns an Operation map whose JSON request body has the given schema.
func bodyOp(schema any) map[string]any {
	return map[string]any{"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{"schema": schema}}}}
}

func TestNewTool_BooleanSchemas(t *testing.T) {
	rejected := []struct {
		name string
		op   map[string]any
		text string
	}{
		{"parameter true", map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": true}}}, "openapitoolset"},
		{"parameter false", map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": false}}}, "openapitoolset"},
		{"media type true", bodyOp(true), "openapitoolset"},
		{"media type false", bodyOp(false), "openapitoolset"},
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
	t.Run("all 35 keywords, preserve mode", func(t *testing.T) {
		keywords := strings.Fields("False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield")
		params := []any{}
		want := []string{}
		for _, k := range keywords {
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

func TestNew_DedupesParameterNames(t *testing.T) {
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
			spec := map[string]any{"paths": map[string]any{"/a": map[string]any{"get": map[string]any{"operationId": "op", "parameters": tc.params}}}}
			rt := mustTool(t, newToolset(t, openapitoolset.Config{Spec: spec}), "op")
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
		op   string // JSON of the operation after operationId
		want string // JSON of properties and required
	}{
		{
			name: "object",
			op:   `"requestBody":{"content":{"application/json":{"schema":{"type":"object","required":["a","zz"],"properties":{"a":{"type":"string"},"b":{"type":"string"}}}}}}`,
			want: `{"a":{"type":"string"},"b":{"type":"string"}} ["a"]`,
		},
		{
			name: "object without properties",
			op:   `"requestBody":{"content":{"application/json":{"schema":{"type":"object"}}}}`,
			want: `{} []`,
		},
		{
			name: "array renamed after a parameter named array",
			op:   `"parameters":[{"name":"array","in":"query"}],"requestBody":{"content":{"application/json":{"schema":{"type":"array","items":{"type":"string"}}}}}`,
			want: `{"array":{"description":""},"array_0":{"items":{"type":"string"},"type":"array"}} []`,
		},
		{
			name: "typeless schema",
			op:   `"requestBody":{"content":{"application/json":{"schema":{"properties":{"x":{"type":"string"}}}}}}`,
			want: `{"body":{"properties":{"x":{"type":"string"}}}} []`,
		},
		{
			name: "anyOf",
			op:   `"requestBody":{"content":{"application/json":{"schema":{"anyOf":[{"type":"string"},{"type":"integer"}]}}}}`,
			want: `{"body":{"anyOf":[{"type":"string"},{"type":"integer"}]}} []`,
		},
		{
			name: "allOf",
			op:   `"requestBody":{"content":{"application/json":{"schema":{"allOf":[{"type":"string"}]}}}}`,
			want: `{"body":{"allOf":[{"type":"string"}]}} []`,
		},
		{
			name: "scalar",
			op:   `"requestBody":{"content":{"application/json":{"schema":{"type":"string","description":"s"}}}}`,
			want: `{"body":{"description":"s","type":"string"}} []`,
		},
		{
			name: "list type",
			op:   `"requestBody":{"content":{"application/json":{"schema":{"type":["object","null"],"properties":{"x":{"type":"string"}}}}}}`,
			want: `{"body":{"properties":{"x":{"type":"string"}},"type":["object","null"]}} []`,
		},
		{
			name: "empty content",
			op:   `"requestBody":{"content":{}}`,
			want: `{} []`,
		},
		{
			name: "media type without schema",
			op:   `"requestBody":{"content":{"application/json":{}}}`,
			want: `{"body":{}} []`,
		},
		{
			name: "first media type only",
			op:   `"requestBody":{"content":{"text/plain":{"schema":{"type":"string"}},"application/json":{"schema":{"type":"object","properties":{"a":{"type":"string"}}}}}}`,
			want: `{"body":{"type":"string"}} []`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rt := mustTool(t, jsonToolset(t, `{"paths":{"/a":{"post":{"operationId":"op",`+tc.op+`}}}}`), "op")
			schema := rt.Declaration().ParametersJsonSchema.(map[string]any)
			if got := toJSON(t, schema["properties"]) + " " + toJSON(t, schema["required"]); got != tc.want {
				t.Errorf("properties and required = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestNewTool_DirectConstruction(t *testing.T) {
	empty := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "get"}, Operation: map[string]any{}})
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

func TestNewTool_RejectsInvalidOperationsAndConfig(t *testing.T) {
	get := openapitoolset.Endpoint{Method: "get"}
	bodyOp := func(schema any) map[string]any {
		return map[string]any{"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{"schema": schema}}}}
	}
	tests := []struct {
		name     string
		cfg      openapitoolset.ToolConfig
		sentinel error
		text     string
	}{
		{"empty name", openapitoolset.ToolConfig{Endpoint: get, Operation: map[string]any{}}, openapitoolset.ErrInvalidToolConfig, ""},
		{"empty method", openapitoolset.ToolConfig{Name: "t", Operation: map[string]any{}}, openapitoolset.ErrInvalidToolConfig, ""},
		{"nil operation", openapitoolset.ToolConfig{Name: "t", Endpoint: get}, openapitoolset.ErrInvalidToolConfig, ""},
		{"parameter without name", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"in": "query"}}}}, openapitoolset.ErrInvalidOperation, ""},
		{"parameter without in", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p"}}}}, openapitoolset.ErrInvalidOperation, "in must be one of"},
		{"parameter in body", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "body"}}}}, openapitoolset.ErrInvalidOperation, "in must be one of"},
		{"parameter is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{"p"}}}, openapitoolset.ErrInvalidOperation, "must be an object"},
		{"parameter is a number", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{123}}}, openapitoolset.ErrInvalidOperation, "got number"},
		{"parameter required is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "required": "true"}}}}, openapitoolset.ErrInvalidOperation, "required must be a boolean"},
		{"request body is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"requestBody": "x"}}, openapitoolset.ErrInvalidOperation, "requestBody must be an object"},
		{"request body without content", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"requestBody": map[string]any{}}}, openapitoolset.ErrInvalidOperation, "content object"},
		{"request body reference", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"requestBody": map[string]any{"$ref": "#/components/requestBodies/B"}}}, openapitoolset.ErrInvalidOperation, "unresolved reference"},
		{"responses is an array", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": []any{}}}, openapitoolset.ErrInvalidOperation, "responses must be an object"},
		{"2xx response is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": map[string]any{"200": "x"}}}, openapitoolset.ErrInvalidOperation, "response 200 must be an object"},
		{"smallest 2xx response is validated first", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": map[string]any{"200": "x", "201": map[string]any{"description": "ok"}}}}, openapitoolset.ErrInvalidOperation, "response 200 must be an object"},
		{"2xx response without description", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": map[string]any{"201": map[string]any{}}}}, openapitoolset.ErrInvalidOperation, "string description"},
		{"2xx response reference", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": map[string]any{"200": map[string]any{"$ref": "#/components/responses/R"}}}}, openapitoolset.ErrInvalidOperation, "unresolved reference"},
		{"2xx response schema type", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": map[string]any{"200": map[string]any{"description": "ok", "content": map[string]any{"application/json": map[string]any{"schema": map[string]any{"type": "Any"}}}}}}}, openapitoolset.ErrInvalidOperation, "schema type must be one of"},
		{"invalid schema type", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": map[string]any{"type": "Any"}}}}}, openapitoolset.ErrInvalidOperation, "schema type must be one of"},
		{"invalid list schema type", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": map[string]any{"type": []any{"string", "Any"}}}}}}, openapitoolset.ErrInvalidOperation, "schema type must be one of"},
		{"invalid nested property schema type", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: bodyOp(map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "Any"}}})}, openapitoolset.ErrInvalidOperation, "schema type must be one of"},
		{"invalid anyOf schema type", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: bodyOp(map[string]any{"anyOf": []any{map[string]any{"type": "Any"}}})}, openapitoolset.ErrInvalidOperation, "schema type must be one of"},
		{"sub-schema is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": map[string]any{"type": "array", "items": "x"}}}}}, openapitoolset.ErrInvalidOperation, "a schema must be an object or a boolean"},
		{"additionalProperties is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: bodyOp(map[string]any{"type": "object", "additionalProperties": "x"})}, openapitoolset.ErrInvalidOperation, "a schema must be an object or a boolean"},
		{"anyOf contains null", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: bodyOp(map[string]any{"anyOf": []any{map[string]any{"type": "string"}, nil}})}, openapitoolset.ErrInvalidOperation, "a schema must be an object or a boolean, got null"},
		{"oneOf contains null", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": map[string]any{"oneOf": []any{nil, map[string]any{"type": "integer"}}}}}}}, openapitoolset.ErrInvalidOperation, "a schema must be an object or a boolean, got null"},
		{"prefixItems contains null", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": map[string]any{"type": "array", "prefixItems": []any{nil}}}}}}, openapitoolset.ErrInvalidOperation, "a schema must be an object or a boolean, got null"},
		{"property schema is null", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: bodyOp(map[string]any{"type": "object", "properties": map[string]any{"a": nil}})}, openapitoolset.ErrInvalidOperation, "a schema must be an object or a boolean, got null"},
		{"defs entry is null", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": map[string]any{"type": "object", "$defs": map[string]any{"Item": nil}}}}}}, openapitoolset.ErrInvalidOperation, "a schema must be an object or a boolean, got null"},
		{"properties is an array", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: bodyOp(map[string]any{"type": "object", "properties": []any{}})}, openapitoolset.ErrInvalidOperation, "properties must be an object"},
		{"anyOf is an object", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: bodyOp(map[string]any{"anyOf": map[string]any{}})}, openapitoolset.ErrInvalidOperation, "anyOf must be an array of schemas"},
		{"body schema required is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: bodyOp(map[string]any{"type": "object", "required": "a", "properties": map[string]any{"a": map[string]any{"type": "string"}}})}, openapitoolset.ErrInvalidOperation, "required must be an array of strings"},
		{"body schema required contains number", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: bodyOp(map[string]any{"type": "object", "required": []any{1}, "properties": map[string]any{"a": map[string]any{"type": "string"}}})}, openapitoolset.ErrInvalidOperation, "required must be an array of strings"},
		{"parameter schema required is a string", openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{"name": "p", "in": "query", "schema": map[string]any{"type": "object", "required": "a"}}}}}, openapitoolset.ErrInvalidOperation, "required must be an array of strings"},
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

	t.Run("invalid schema type sanitized on a spec", func(t *testing.T) {
		rt := mustTool(t, yamlToolset(t, oneParamSpec(`{type: Any}`, `{}`)), "op")
		if got := propJSON(t, rt, "p"); got != `{"description":""}` {
			t.Errorf("property p = %s, want {\"description\":\"\"}", got)
		}
	})
	t.Run("null parameters", func(t *testing.T) {
		ts := yamlToolset(t, `
paths:
  /a:
    get:
      operationId: opnull
      parameters:
  /b:
    parameters:
    get:
      operationId: pathnull
`)
		for _, name := range []string{"opnull", "pathnull"} {
			want := `{"properties":{},"required":[],"title":"` + name + `_Arguments","type":"object"}`
			if got := declJSON(t, mustTool(t, ts, name)); got != want {
				t.Errorf("declaration of %s = %s, want %s", name, got, want)
			}
		}
		direct := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": nil}})
		if got := propertyNames(t, direct); len(got) != 0 {
			t.Errorf("direct tool property names = %v, want none", got)
		}
	})
	t.Run("null optional parameter required and schema sub-schema", func(t *testing.T) {
		rt := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"parameters": []any{map[string]any{
			"name": "p", "in": "query", "required": nil,
			"schema": map[string]any{"type": "array", "items": nil, "required": nil},
		}}}})
		if got, want := propJSON(t, rt, "p"), `{"description":"","type":"array"}`; got != want {
			t.Errorf("property p = %s, want %s", got, want)
		}
	})
	t.Run("non-2xx and higher 2xx responses are not validated", func(t *testing.T) {
		rt := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": map[string]any{
			"100": "x",
			"200": map[string]any{"description": "ok"},
			"201": "x",
			"404": "x",
		}}})
		if rt.Name() != "t" {
			t.Errorf("Name() = %q, want t", rt.Name())
		}
		only404 := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: get, Operation: map[string]any{"responses": map[string]any{"404": "x"}}})
		if only404.Name() != "t" {
			t.Errorf("Name() = %q, want t", only404.Name())
		}
	})
}

func TestRESTAPITool_AccessorsReturnCopies(t *testing.T) {
	scheme := &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"}
	cred := &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "k"}
	rt := newTool(t, openapitoolset.ToolConfig{
		Name: "t", Endpoint: openapitoolset.Endpoint{Method: "get"},
		Operation:  map[string]any{"summary": "s", "parameters": []any{map[string]any{"name": "a", "in": "query"}}},
		AuthScheme: scheme, AuthCredential: cred,
	})
	scheme.Name = "changed"
	cred.APIKey = "changed"

	delete(rt.Operation(), "summary")
	delete(rt.Declaration().ParametersJsonSchema.(map[string]any), "properties")
	rt.AuthScheme().Type = toolauth.SchemeTypeHTTP
	rt.AuthCredential().APIKey = "x"

	if got, want := toJSON(t, rt.Operation()), `{"parameters":[{"in":"query","name":"a"}],"summary":"s"}`; got != want {
		t.Errorf("Operation() = %s, want %s", got, want)
	}
	if got, want := declJSON(t, rt), `{"properties":{"a":{"description":""}},"required":[],"title":"unnamed_Arguments","type":"object"}`; got != want {
		t.Errorf("declaration = %s, want %s", got, want)
	}
	if diff := cmp.Diff(&toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"}, rt.AuthScheme()); diff != "" {
		t.Errorf("AuthScheme() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(&toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "k"}, rt.AuthCredential()); diff != "" {
		t.Errorf("AuthCredential() mismatch (-want +got):\n%s", diff)
	}

	none := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "get"}, Operation: map[string]any{}})
	if none.AuthScheme() != nil || none.AuthCredential() != nil {
		t.Errorf("AuthScheme(), AuthCredential() = %v, %v, want nil, nil", none.AuthScheme(), none.AuthCredential())
	}
}

// Fails when a zero-value or nil *RESTAPITool panics, runs, packs itself into
// a request, or returns a declaration, an operation or an endpoint.
func TestRESTAPITool_ZeroValueIsInvalid(t *testing.T) {
	tests := map[string]*openapitoolset.RESTAPITool{
		"zero value":  new(openapitoolset.RESTAPITool),
		"nil pointer": nil,
	}
	for name, rt := range tests {
		t.Run(name, func(t *testing.T) {
			if got, err := rt.Run(nil, map[string]any{}); !errors.Is(err, openapitoolset.ErrInvalidToolConfig) || got != nil {
				t.Errorf("Run() = (%v, %v), want (nil, ErrInvalidToolConfig)", got, err)
			}
			if got, err := rt.RunRaw(nil, map[string]any{}); !errors.Is(err, openapitoolset.ErrInvalidToolConfig) || got != nil {
				t.Errorf("RunRaw() = (%v, %v), want (nil, ErrInvalidToolConfig)", got, err)
			}
			req := &model.LLMRequest{}
			if err := rt.ProcessRequest(nil, req); !errors.Is(err, openapitoolset.ErrInvalidToolConfig) {
				t.Errorf("ProcessRequest() error = %v, want ErrInvalidToolConfig", err)
			}
			if req.Tools != nil || req.Config != nil {
				t.Errorf("ProcessRequest() wrote Tools = %v, Config = %v, want both nil", req.Tools, req.Config)
			}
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
}

// Fails when a zero-value or nil *Toolset panics or lists, finds or unwraps a
// tool.
func TestToolset_ZeroValueIsEmpty(t *testing.T) {
	tests := map[string]*openapitoolset.Toolset{
		"zero value":  new(openapitoolset.Toolset),
		"nil pointer": nil,
	}
	for name, ts := range tests {
		t.Run(name, func(t *testing.T) {
			if got := ts.Name(); got != "openapi_toolset" {
				t.Errorf("Name() = %q, want %q", got, "openapi_toolset")
			}
			if got, err := ts.Tools(nil); got != nil || err != nil {
				t.Errorf("Tools() = (%v, %v), want (nil, nil)", got, err)
			}
			if got, ok := ts.Tool("x"); got != nil || ok {
				t.Errorf("Tool(%q) = (%v, %v), want (nil, false)", "x", got, ok)
			}
			if got := ts.Unwrap(); got != nil {
				t.Errorf("Unwrap() = %v, want nil", got)
			}
		})
	}
}

// Fails when ProcessRequest does not register the tool under its listed
// (prefixed) name or does not add its declaration to the request.
func TestRESTAPITool_ProcessRequestPacksToolAndDeclaration(t *testing.T) {
	ts := newToolset(t, openapitoolset.Config{
		SpecText:       "paths:\n  /a: {get: {operationId: getA}}\n  /b: {get: {operationId: getB}}\n",
		SpecType:       openapitoolset.SpecTypeYAML,
		ToolNamePrefix: "api",
	})
	tools, err := ts.Tools(nil)
	if err != nil || len(tools) != 2 {
		t.Fatalf("Tools() = (%v, %v), want two tools", tools, err)
	}
	req := &model.LLMRequest{}
	for _, lt := range tools {
		if err := lt.(*openapitoolset.RESTAPITool).ProcessRequest(nil, req); err != nil {
			t.Fatalf("ProcessRequest(%s) error = %v", lt.Name(), err)
		}
	}
	if req.Tools["api_get_a"] != tools[0] || req.Tools["api_get_b"] != tools[1] || len(req.Tools) != 2 {
		t.Errorf("req.Tools = %v, want api_get_a and api_get_b mapped to the listed tools", req.Tools)
	}
	if req.Config == nil || len(req.Config.Tools) != 1 {
		t.Fatalf("req.Config = %+v, want one genai.Tool", req.Config)
	}
	decls := req.Config.Tools[0].FunctionDeclarations
	if len(decls) != 2 || decls[0].Name != "api_get_a" || decls[1].Name != "api_get_b" {
		t.Errorf("function declarations = %s, want api_get_a then api_get_b", toJSON(t, decls))
	}
	if got, want := toJSON(t, decls[0].ParametersJsonSchema), `{"properties":{},"required":[],"title":"getA_Arguments","type":"object"}`; got != want {
		t.Errorf("api_get_a parameters = %s, want %s", got, want)
	}
}

func TestRESTAPITool_OperationDropsNullKeys(t *testing.T) {
	rt := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "get"}, Operation: map[string]any{
		"description": nil,
		"x-top":       nil,
		"x-list":      []any{nil, map[string]any{"k": nil}},
		"custom":      []any{"a", nil},
		"parameters": []any{
			map[string]any{"name": "p", "in": "query", "schema": map[string]any{"type": "string", "default": nil, "enum": []any{"a", nil}}},
			map[string]any{"name": "q", "in": "query", "schema": map[string]any{"type": "object", "default": map[string]any{"z": nil}}},
		},
	}})
	want := `{"custom":["a",null],"parameters":[{"in":"query","name":"p","schema":{"enum":["a",null],"type":"string"}},{"in":"query","name":"q","schema":{"default":{"z":null},"type":"object"}}],"x-list":[null,{"k":null}]}`
	if got := toJSON(t, rt.Operation()); got != want {
		t.Errorf("Operation() = %s, want %s", got, want)
	}
	if got, want := propJSON(t, rt, "q"), `{"default":{},"description":"","type":"object"}`; got != want {
		t.Errorf("property q = %s, want %s", got, want)
	}

	// Every $defs entry is a schema, whatever its name, as every properties entry is.
	defs := newTool(t, openapitoolset.ToolConfig{Name: "t", Endpoint: openapitoolset.Endpoint{Method: "get"}, Operation: map[string]any{
		"parameters": []any{map[string]any{
			"name": "p", "in": "query",
			"example":  map[string]any{"m": nil},
			"examples": map[string]any{"e1": map[string]any{"value": map[string]any{"v": nil}, "summary": nil}},
			"schema": map[string]any{
				"type":     "object",
				"const":    map[string]any{"c": nil},
				"example":  map[string]any{"ex": nil},
				"examples": []any{map[string]any{"exs": nil}},
				"x-meta":   map[string]any{"xm": nil},
				"additionalProperties": map[string]any{
					"type":        "object",
					"description": nil,
					"default":     map[string]any{"sub": nil},
				},
				"$defs": map[string]any{
					"Item":    map[string]any{"type": "object", "default": map[string]any{"z": nil}},
					"example": map[string]any{"type": "string", "description": nil},
				},
			},
		}},
	}})
	wantDefs := `{"parameters":[{"example":{"m":null},"examples":{"e1":{"value":{"v":null}}},"in":"query","name":"p","schema":{"$defs":{"Item":{"default":{"z":null},"type":"object"},"example":{"type":"string"}},"additionalProperties":{"default":{"sub":null},"type":"object"},"const":{"c":null},"example":{"ex":null},"examples":[{"exs":null}],"type":"object","x-meta":{"xm":null}}}]}`
	if got := toJSON(t, defs.Operation()); got != wantDefs {
		t.Errorf("Operation() with keep-whole fields = %s, want %s", got, wantDefs)
	}
}

func TestRESTAPITool_ConcurrentAccess(t *testing.T) {
	rt := newTool(t, openapitoolset.ToolConfig{
		Name:        "get_item",
		Description: "Gets an item.",
		Endpoint:    openapitoolset.Endpoint{BaseURL: "https://api.example", Path: "/items/{id}", Method: "GET"},
		Operation: map[string]any{
			"operationId": "getItem",
			"x-ext":       map[string]any{"k": "v"},
			"parameters": []any{
				map[string]any{"name": "id", "in": "path", "schema": map[string]any{"type": "string", "default": map[string]any{"nested": "a"}}},
			},
		},
	})
	var wg sync.WaitGroup
	for range 16 {
		wg.Go(func() {
			for range 50 {
				if rt.Name() != "get_item" || rt.Description() != "Gets an item." || rt.IsLongRunning() {
					t.Errorf("unexpected metadata")
				}
				if rt.Endpoint().Method != "GET" {
					t.Errorf("unexpected endpoint")
				}
				op := rt.Operation()
				op["x-ext"].(map[string]any)["k"] = "mutated"
				delete(op, "operationId")

				decl := rt.Declaration()
				schema := decl.ParametersJsonSchema.(map[string]any)
				schema["required"].([]string)[0] = "mutated"
				delete(schema, "properties")
			}
		})
	}
	wg.Wait()
	if got, want := toJSON(t, rt.Operation()["x-ext"]), `{"k":"v"}`; got != want {
		t.Errorf("Operation()[x-ext] after concurrent mutations = %s, want %s", got, want)
	}
	if got, want := toJSON(t, rt.Declaration().ParametersJsonSchema.(map[string]any)["required"]), `["id"]`; got != want {
		t.Errorf("Declaration() required after concurrent mutations = %s, want %s", got, want)
	}
}

const securitySpec = `{
	"security": [{"apiKey": []}],
	"components": {"securitySchemes": {
		"apiKey": {"type": "apiKey", "in": "header", "name": "X-Key"},
		"other": {"type": "apiKey", "in": "query", "name": "k"}
	}},
	"paths": {"/a": {
		"get": {"operationId": "empty", "security": []},
		"post": {"operationId": "missing", "security": [{"missing": []}]},
		"put": {"operationId": "first", "security": [{"apiKey": []}, {"other": []}]},
		"head": {"operationId": "optional", "security": [{"other": []}, {}]},
		"delete": {"operationId": "other", "security": [{"other": []}]},
		"patch": {"operationId": "inherit"}
	}}
}`

func TestNew_SecuritySchemeSelection(t *testing.T) {
	apiKey := &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Key"}
	other := &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "query", Name: "k"}
	ts := jsonToolset(t, securitySpec)
	tests := []struct {
		tool string
		want *toolauth.Scheme
	}{
		{"empty", nil},
		{"missing", nil},
		{"first", apiKey},
		{"other", other},
		{"inherit", apiKey},
		{"optional", nil},
	}
	for _, tc := range tests {
		if diff := cmp.Diff(tc.want, mustTool(t, ts, tc.tool).AuthScheme()); diff != "" {
			t.Errorf("Tool(%s).AuthScheme() mismatch (-want +got):\n%s", tc.tool, diff)
		}
	}

	unknownGlobal := jsonToolset(t, `{"security":[{"nosuch":[]}],"paths":{"/a":{"get":{"operationId":"op"}}}}`)
	if got := mustTool(t, unknownGlobal, "op").AuthScheme(); got != nil {
		t.Errorf("AuthScheme() with an unknown global scheme = %v, want nil", got)
	}

	const multiKey = `{"security":[{"B":[],"A":[]}],"components":{"securitySchemes":{"A":{"type":"apiKey","in":"header","name":"A"},"B":{"type":"apiKey","in":"header","name":"B"}}},"paths":{"/a":{"get":{"operationId":"op"}}}}`
	if got := mustTool(t, jsonToolset(t, multiKey), "op").AuthScheme(); got == nil || got.Name != "B" {
		t.Errorf("AuthScheme() from text = %v, want the scheme named B", got)
	}
	var spec map[string]any
	if err := json.Unmarshal([]byte(multiKey), &spec); err != nil {
		t.Fatal(err)
	}
	if got := mustTool(t, newToolset(t, openapitoolset.Config{Spec: spec}), "op").AuthScheme(); got == nil || got.Name != "A" {
		t.Errorf("AuthScheme() from Spec map = %v, want the scheme named A", got)
	}
}

func TestNew_RejectsInvalidSelectedScheme(t *testing.T) {
	const spec = `{"components":{"securitySchemes":{"o":{"type":"oauth2","flows":{"authorizationCode":{"scopes":{}}}}}},"paths":{"/a":{"get":{"operationId":"op"%s}}}}`
	ts, err := openapitoolset.New(openapitoolset.Config{SpecText: fmt.Sprintf(spec, `,"security":[{"o":[]}]`)})
	wantErr(t, err, openapitoolset.ErrInvalidSpec, "")
	if ts != nil {
		t.Errorf("New() toolset = %v, want nil", ts)
	}
	mustTool(t, jsonToolset(t, fmt.Sprintf(spec, ``)), "op")
}

func TestNew_ToolsetAuthOverrides(t *testing.T) {
	const spec = `{"security":[{"k":[]}],"components":{"securitySchemes":{"k":{"type":"apiKey","in":"header","name":"X-API-Key"}}},"paths":{"/a":{"get":{"operationId":"one"},"post":{"operationId":"two"}}}}`
	specScheme := &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-API-Key"}

	credOnly := newToolset(t, openapitoolset.Config{SpecText: spec, AuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "k"}})
	oauth := &toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2, Flows: &toolauth.OAuthFlows{
		AuthorizationCode: &toolauth.OAuthFlow{AuthorizationURL: "https://e/a", TokenURL: "https://e/t", Scopes: map[string]string{"read": "Read"}},
	}}
	schemeOnly := newToolset(t, openapitoolset.Config{SpecText: spec, AuthScheme: oauth, CredentialKey: "ck"})
	for _, name := range []string{"one", "two"} {
		rt := mustTool(t, credOnly, name)
		if diff := cmp.Diff(specScheme, rt.AuthScheme()); diff != "" {
			t.Errorf("credential only: Tool(%s).AuthScheme() mismatch (-want +got):\n%s", name, diff)
		}
		if diff := cmp.Diff(&toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "k"}, rt.AuthCredential()); diff != "" {
			t.Errorf("credential only: Tool(%s).AuthCredential() mismatch (-want +got):\n%s", name, diff)
		}
		if got := rt.CredentialKey(); got != "" {
			t.Errorf("credential only: Tool(%s).CredentialKey() = %q, want empty", name, got)
		}

		rt = mustTool(t, schemeOnly, name)
		if diff := cmp.Diff(oauth, rt.AuthScheme()); diff != "" {
			t.Errorf("scheme only: Tool(%s).AuthScheme() mismatch (-want +got):\n%s", name, diff)
		}
		if got := rt.AuthCredential(); got != nil {
			t.Errorf("scheme only: Tool(%s).AuthCredential() = %v, want nil", name, got)
		}
		if got := rt.CredentialKey(); got != "ck" {
			t.Errorf("scheme only: Tool(%s).CredentialKey() = %q, want ck", name, got)
		}
	}
}

func TestNew_YAMLMergeKeysAndDates(t *testing.T) {
	rt := mustTool(t, yamlToolset(t, `
x-defs:
  base: &base {type: string, description: from base}
  a: &a {description: A}
  b: &b {description: B, type: integer}
paths:
  /a:
    get:
      operationId: op
      parameters:
        - name: own
          in: query
          schema:
            <<: *base
            description: own
        - name: seq
          in: query
          schema:
            <<: [*a, *b]
        - name: day
          in: query
          schema: {type: string, example: 2024-01-01}
`), "op")
	tests := []struct{ prop, want string }{
		{"own", `{"description":"own","type":"string"}`},
		{"seq", `{"description":"A","type":"integer"}`},
		{"day", `{"description":"","example":"2024-01-01","type":"string"}`},
	}
	for _, tc := range tests {
		if got := propJSON(t, rt, tc.prop); got != tc.want {
			t.Errorf("property %s = %s, want %s", tc.prop, got, tc.want)
		}
	}
}

// A YAML timestamp reads as ISO 8601 text, with a six-digit fraction when it
// is not zero and "Z" or ±HH:MM for a zone; a quoted scalar, or a date without
// two-digit month and day, stays a string.
func TestNew_YAMLTimestampsInISOForm(t *testing.T) {
	rt := mustTool(t, yamlToolset(t, `
paths:
  /a:
    get:
      operationId: op
      x-date: 2024-01-01
      x-space: 2024-1-2 3:04:05
      x-zero: 2024-01-01T10:00:00+00:00
      x-tz: 2024-01-01T10:00:00 -5
      x-frac: 2024-01-01T10:00:00.123456789Z
      x-zerofrac: 2024-01-01T10:00:00.000
      x-half: 2024-01-01t10:00:00.5-00:30
      x-short: 2024-1-1
      x-quoted: "2024-01-01 10:00:00"
      parameters:
        - name: day
          in: query
          schema: {type: string, example: 2024-01-01 10:00:00, enum: [2024-01-01T10:00:00Z, 2024-01-03]}
`), "op")
	op := rt.Operation()
	want := map[string]any{
		"x-date":     "2024-01-01",
		"x-space":    "2024-01-02T03:04:05",
		"x-zero":     "2024-01-01T10:00:00Z",
		"x-tz":       "2024-01-01T10:00:00-05:00",
		"x-frac":     "2024-01-01T10:00:00.123456Z",
		"x-zerofrac": "2024-01-01T10:00:00",
		"x-half":     "2024-01-01T10:00:00.500000-00:30",
		"x-short":    "2024-1-1",
		"x-quoted":   "2024-01-01 10:00:00",
	}
	for k, w := range want {
		if op[k] != w {
			t.Errorf("Operation()[%s] = %#v, want %q", k, op[k], w)
		}
	}
	if got, want := propJSON(t, rt, "day"), `{"description":"","enum":["2024-01-01T10:00:00Z","2024-01-03"],"example":"2024-01-01T10:00:00","type":"string"}`; got != want {
		t.Errorf("property day = %s, want %s", got, want)
	}
	day := rt.Declaration().ParametersJsonSchema.(map[string]any)["properties"].(map[string]any)["day"].(map[string]any)
	if got, want := day["example"], any("2024-01-01T10:00:00"); got != want {
		t.Errorf("declaration example = %#v, want the string %q", got, want)
	}
}

// An unquoted YAML date is not a string, so a string field of the operation
// rejects it; a date that does not exist is a specification error.
func TestNew_YAMLDateIsNotAString(t *testing.T) {
	const tmpl = `
paths:
  /a:
    get:
      operationId: %s
      parameters: [{name: %s, in: query, schema: {type: %s}}]
      responses: {'200': {description: %s}}
`
	tests := []struct {
		name               string
		id, pname, typ, rd string
		sentinel           error
		text               string
	}{
		{"operationId", "2024-01-01", "p", "string", "ok", openapitoolset.ErrInvalidOperation, "Operation ID is missing"},
		{"parameter name", "op", "2024-01-01", "string", "ok", openapitoolset.ErrInvalidOperation, "name"},
		{"schema type", "op", "p", "2024-01-01 10:00:00", "ok", openapitoolset.ErrInvalidOperation, "schema type"},
		{"response description", "op", "p", "string", "2024-01-01", openapitoolset.ErrInvalidOperation, "description"},
		{"day out of range", "op", "p", "string", "2024-02-30", openapitoolset.ErrInvalidSpec, "2024-02-30"},
		{"offset of a day", "op", "p", "string", "2024-01-01T10:00:00+24:00", openapitoolset.ErrInvalidSpec, "+24:00"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ts, err := openapitoolset.New(openapitoolset.Config{SpecText: fmt.Sprintf(tmpl, tc.id, tc.pname, tc.typ, tc.rd), SpecType: openapitoolset.SpecTypeYAML})
			wantErr(t, err, tc.sentinel, tc.text)
			if ts != nil {
				t.Errorf("New() toolset = %v, want nil", ts)
			}
		})
	}
}

// YAML .inf and .nan read as null, so the operation and the declaration
// encode as JSON.
func TestNew_YAMLNonFiniteFloatsAreNull(t *testing.T) {
	rt := mustTool(t, yamlToolset(t, `
paths:
  /a:
    get:
      operationId: op
      x-list: [.inf, 1]
      parameters:
        - name: n
          in: query
          schema: {type: number, example: .inf, default: -.Inf, enum: [.NaN, 1.5]}
`), "op")
	if got, want := toJSON(t, rt.Operation()["x-list"]), `[null,1]`; got != want {
		t.Errorf("Operation()[x-list] = %s, want %s", got, want)
	}
	if got, want := propJSON(t, rt, "n"), `{"description":"","enum":[null,1.5],"type":"number"}`; got != want {
		t.Errorf("property n = %s, want %s", got, want)
	}
}
