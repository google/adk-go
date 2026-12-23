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
	"net/http"
	"os"
	"strings"
	"testing"
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool"
)

func loadFixture(t *testing.T) []byte {
	t.Helper()
	data, err := os.ReadFile("testdata/test.yaml")
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func toolNames(t *testing.T, ts *Toolset) []string {
	t.Helper()
	tools, err := ts.Tools(nil)
	if err != nil {
		t.Fatal(err)
	}
	names := make([]string, len(tools))
	for i, tl := range tools {
		names[i] = tl.Name()
	}
	return names
}

func TestNewFromYAML(t *testing.T) {
	ts, err := New(Config{HTTPClient: testClient, Spec: loadFixture(t)})
	if err != nil {
		t.Fatal(err)
	}
	if got := len(toolNames(t, ts)); got != 5 {
		t.Fatalf("got %d tools, want 5", got)
	}
}

func TestNewFromSpecMap(t *testing.T) {
	doc, err := loadSpec(loadFixture(t), newSpecLimits())
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	var specMap map[string]any
	if err := json.Unmarshal(b, &specMap); err != nil {
		t.Fatal(err)
	}
	ts, err := New(Config{HTTPClient: testClient, SpecMap: specMap})
	if err != nil {
		t.Fatal(err)
	}
	if got := len(toolNames(t, ts)); got != 5 {
		t.Fatalf("got %d tools, want 5", got)
	}
}

func TestNewRejectsBothSpecAndMap(t *testing.T) {
	_, err := New(Config{HTTPClient: testClient, Spec: []byte("{}"), SpecMap: map[string]any{"openapi": "3.0.0"}})
	if err == nil {
		t.Fatal("New succeeded, want error when both Spec and SpecMap are set")
	}
}

func TestNewRejectsNoSpec(t *testing.T) {
	if _, err := New(Config{HTTPClient: testClient}); err == nil {
		t.Fatal("New succeeded, want error when neither Spec nor SpecMap is set")
	}
}

func TestNewRejectsSwagger(t *testing.T) {
	// A Swagger document has no "openapi" version, so the version check
	// refuses it.
	petstore, err := os.ReadFile("testdata/swagger2.json")
	if err != nil {
		t.Fatal(err)
	}
	tests := map[string]string{
		"petstore json":    string(petstore),
		"yaml":             "swagger: \"2.0\"\ninfo: {title: t, version: \"1\"}\nhost: api.example.com\npaths:\n  /pets:\n    get:\n      parameters: [{name: limit, in: query, type: integer}]\n      responses: {\"200\": {description: ok}}\n",
		"unquoted version": "swagger: 2.0\ninfo: {title: t, version: \"1\"}\npaths: {}\n",
		"no paths":         `{"swagger": "2.0", "info": {"title": "t", "version": "1"}}`,
	}
	for name, spec := range tests {
		t.Run(name, func(t *testing.T) {
			_, err := New(Config{Spec: []byte(spec), HTTPClient: testClient})
			if !errors.Is(err, errUnsupportedVersion) {
				t.Fatalf("New error = %v, want errUnsupportedVersion", err)
			}
		})
	}
	t.Run("spec map", func(t *testing.T) {
		var m map[string]any
		if err := json.Unmarshal(petstore, &m); err != nil {
			t.Fatal(err)
		}
		_, err := New(Config{SpecMap: m, HTTPClient: testClient})
		if !errors.Is(err, errUnsupportedVersion) {
			t.Fatalf("New error = %v, want errUnsupportedVersion", err)
		}
	})
}

func TestNewOpenAPIVersion(t *testing.T) {
	spec := func(version string) string {
		v := ""
		if version != "" {
			v = fmt.Sprintf(`"openapi": %q, `, version)
		}
		return `{` + v + `"info": {"title": "t", "version": "1"}, "paths": {"/x": {"get": {"operationId": "x", "responses": {"200": {"description": "ok"}}}}}}`
	}
	for _, version := range []string{"3.0.0", "3.0.4", "3.1.0", "3.1.2", "3.2.0"} {
		if _, err := New(Config{Spec: []byte(spec(version)), HTTPClient: testClient}); err != nil {
			t.Errorf("openapi %q: New error = %v, want nil", version, err)
		}
	}
	rejected := map[string]string{
		"no version":   spec(""),
		"not a spec":   "foo: bar\n",
		"empty object": "{}",
		"version 4":    spec("4.0.0"),
		"version 2.0":  spec("2.0"),
		"unknown 3.x":  spec("3.9.0"),
	}
	for name, s := range rejected {
		_, err := New(Config{Spec: []byte(s), HTTPClient: testClient})
		if !errors.Is(err, errUnsupportedVersion) {
			t.Errorf("%s: New error = %v, want errUnsupportedVersion", name, err)
		}
	}
}

func TestNewRequiresHTTPClient(t *testing.T) {
	_, err := New(Config{Spec: loadFixture(t)})
	if err == nil || !strings.Contains(err.Error(), "HTTPClient is required") {
		t.Fatalf("New error = %v, want one naming the missing HTTPClient", err)
	}
}

// TestNewRequiresCheckRedirect checks that a client which would follow
// redirects without the caller having chosen to, such as http.DefaultClient,
// is refused before any tool exists.
func TestNewRequiresCheckRedirect(t *testing.T) {
	for _, c := range []*http.Client{http.DefaultClient, {Timeout: time.Minute}} {
		_, err := New(Config{Spec: loadFixture(t), HTTPClient: c})
		if err == nil || !strings.Contains(err.Error(), "Config.HTTPClient.CheckRedirect is required") {
			t.Errorf("New(%+v) error = %v, want one naming the missing CheckRedirect", c, err)
		}
	}
}

func TestToolExisting(t *testing.T) {
	ts, err := New(Config{HTTPClient: testClient, Spec: loadFixture(t)})
	if err != nil {
		t.Fatal(err)
	}
	tl, ok := ts.Tool("calendar_calendars_insert")
	if !ok {
		t.Fatal("calendar_calendars_insert not found")
	}
	if tl.Name() != "calendar_calendars_insert" {
		t.Errorf("name = %q", tl.Name())
	}
	if tl.Description() != "Creates a secondary calendar." {
		t.Errorf("description = %q", tl.Description())
	}
	if tl.endpoint.Method != "post" {
		t.Errorf("method = %q, want post", tl.endpoint.Method)
	}
	if tl.endpoint.BaseURL != "https://www.googleapis.com/calendar/v3" {
		t.Errorf("baseURL = %q", tl.endpoint.BaseURL)
	}
	if tl.endpoint.Path != "/calendars" {
		t.Errorf("path = %q, want /calendars", tl.endpoint.Path)
	}

	get, ok := ts.Tool("calendar_calendars_get")
	if !ok {
		t.Fatal("calendar_calendars_get not found")
	}
	if get.endpoint.Path != "/calendars/{calendarId}" {
		t.Errorf("get path = %q", get.endpoint.Path)
	}
	for _, name := range []string{"calendar_calendars_update", "calendar_calendars_delete", "calendar_calendars_patch"} {
		if _, ok := ts.Tool(name); !ok {
			t.Errorf("%q not found", name)
		}
	}
}

func TestToolAccessors(t *testing.T) {
	ts, err := New(Config{HTTPClient: testClient, Spec: loadFixture(t)})
	if err != nil {
		t.Fatal(err)
	}
	get, ok := ts.Tool("calendar_calendars_get")
	if !ok {
		t.Fatal("calendar_calendars_get not found")
	}
	wantEndpoint := Endpoint{BaseURL: "https://www.googleapis.com/calendar/v3", Path: "/calendars/{calendarId}", Method: "get"}
	if got := get.Endpoint(); got != wantEndpoint {
		t.Errorf("Endpoint() = %+v, want %+v", got, wantEndpoint)
	}

	op := get.Operation()
	if op["operationId"] != "calendar.calendars.get" {
		t.Errorf("operationId = %v", op["operationId"])
	}
	params, _ := op["parameters"].([]any)
	// calendarId, then the seven path-level parameters merged in.
	if len(params) != 8 {
		t.Fatalf("got %d parameters, want 8: %v", len(params), params)
	}
	first, _ := params[0].(map[string]any)
	if first["name"] != "calendarId" || first["in"] != "path" || first["required"] != true {
		t.Errorf("parameters[0] = %v, want the calendarId path parameter", first)
	}
	// A path-level parameter is a $ref in the spec, and stays one.
	last, _ := params[7].(map[string]any)
	if last["$ref"] != "#/components/parameters/userIp" {
		t.Errorf("parameters[7] = %v, want the userIp $ref", last)
	}
	schema := op["responses"].(map[string]any)["200"].(map[string]any)["content"].(map[string]any)["application/json"].(map[string]any)["schema"].(map[string]any)
	if schema["$ref"] != "#/components/schemas/Calendar" {
		t.Errorf("response schema = %v, want the Calendar $ref", schema)
	}

	op["operationId"] = "changed"
	if get.Operation()["operationId"] != "calendar.calendars.get" {
		t.Error("modifying the result of Operation() changed the tool")
	}
}

func TestToolNonExisting(t *testing.T) {
	ts, err := New(Config{HTTPClient: testClient, Spec: loadFixture(t)})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := ts.Tool("non_existent_tool"); ok {
		t.Fatal("non_existent_tool should not be found")
	}
}

func TestToolNamePrefix(t *testing.T) {
	ts, err := New(Config{HTTPClient: testClient, Spec: loadFixture(t), ToolNamePrefix: "my_api"})
	if err != nil {
		t.Fatal(err)
	}
	names := toolNames(t, ts)
	if len(names) != 5 {
		t.Fatalf("got %d tools, want 5", len(names))
	}
	found := false
	for _, n := range names {
		if len(n) < len("my_api_") || n[:len("my_api_")] != "my_api_" {
			t.Errorf("name %q is not prefixed", n)
		}
		if n == "my_api_calendar_calendars_insert" {
			found = true
		}
	}
	if !found {
		t.Errorf("my_api_calendar_calendars_insert not in %v", names)
	}
	// Lookup uses the unprefixed name.
	if _, ok := ts.Tool("calendar_calendars_insert"); !ok {
		t.Error("lookup should use unprefixed names")
	}
	if _, ok := ts.Tool("my_api_calendar_calendars_insert"); ok {
		t.Error("lookup should not match prefixed names")
	}
}

func TestToolFilter(t *testing.T) {
	filter := tool.AllowedToolsPredicate([]string{"calendar_calendars_get", "calendar_calendars_delete"})
	ts, err := New(Config{HTTPClient: testClient, Spec: loadFixture(t), ToolFilter: filter})
	if err != nil {
		t.Fatal(err)
	}
	names := toolNames(t, ts)
	if len(names) != 2 {
		t.Fatalf("got %d tools, want 2: %v", len(names), names)
	}
	// The filter does not affect direct lookup.
	if _, ok := ts.Tool("calendar_calendars_insert"); !ok {
		t.Error("Tool lookup should ignore the filter")
	}
}

func TestToolFilterWithPrefix(t *testing.T) {
	// The filter sees unprefixed names even when a prefix is set.
	filter := tool.AllowedToolsPredicate([]string{"calendar_calendars_get"})
	ts, err := New(Config{HTTPClient: testClient, Spec: loadFixture(t), ToolNamePrefix: "my_api", ToolFilter: filter})
	if err != nil {
		t.Fatal(err)
	}
	names := toolNames(t, ts)
	if len(names) != 1 || names[0] != "my_api_calendar_calendars_get" {
		t.Fatalf("names = %v, want [my_api_calendar_calendars_get]", names)
	}
}

func TestPreservePropertyNamesToolset(t *testing.T) {
	ts, err := New(Config{HTTPClient: testClient, Spec: loadFixture(t), PreservePropertyNames: true})
	if err != nil {
		t.Fatal(err)
	}
	get, ok := ts.Tool("calendar_calendars_get")
	if !ok {
		t.Fatal("calendar_calendars_get not found")
	}
	props := get.parameters["properties"].(map[string]any)
	if _, ok := props["calendarId"]; !ok {
		t.Errorf("calendarId not preserved; got %v", props)
	}

	tsDefault, err := New(Config{HTTPClient: testClient, Spec: loadFixture(t)})
	if err != nil {
		t.Fatal(err)
	}
	getDefault, _ := tsDefault.Tool("calendar_calendars_get")
	propsDefault := getDefault.parameters["properties"].(map[string]any)
	if _, ok := propsDefault["calendar_id"]; !ok {
		t.Errorf("calendar_id missing in default mode; got %v", propsDefault)
	}
	if _, ok := propsDefault["calendarId"]; ok {
		t.Error("calendarId present in default mode; want snake_case only")
	}
}

func TestDisambiguateTruncatedNames(t *testing.T) {
	prefix := "list_all_company_organization_department_users_by_filter_crit"
	if len(prefix) <= maxToolNameLength {
		t.Fatalf("test prefix must exceed %d chars", maxToolNameLength)
	}
	spec := []byte(`{
  "openapi": "3.0.0",
  "info": {"title": "Test API", "version": "1.0"},
  "servers": [{"url": "https://api.example.com"}],
  "paths": {
    "/users/v1": {"get": {"operationId": "` + prefix + `v1", "responses": {"200": {"description": "OK"}}}},
    "/users/v2": {"get": {"operationId": "` + prefix + `v2", "responses": {"200": {"description": "OK"}}}}
  }
}`)
	ts, err := New(Config{HTTPClient: testClient, Spec: spec})
	if err != nil {
		t.Fatal(err)
	}
	names := toolNames(t, ts)
	seen := map[string]bool{}
	for _, n := range names {
		if seen[n] {
			t.Fatalf("names collided: %v", names)
		}
		seen[n] = true
		if len(n) > maxToolNameLength {
			t.Errorf("name %q exceeds %d chars", n, maxToolNameLength)
		}
	}
	// Both endpoints stay reachable.
	t1, _ := ts.Tool(names[0])
	t2, _ := ts.Tool(names[1])
	if t1.endpoint.Path != "/users/v1" {
		t.Errorf("tool 1 path = %q, want /users/v1", t1.endpoint.Path)
	}
	if t2.endpoint.Path != "/users/v2" {
		t.Errorf("tool 2 path = %q, want /users/v2", t2.endpoint.Path)
	}
}

func TestDisambiguateSkipsReservedSuffix(t *testing.T) {
	tests := []struct {
		operationIDs []string
		want         []string
	}{
		{[]string{"getItem", "get_item", "get_item_2"}, []string{"get_item", "get_item_3", "get_item_2"}},
		{[]string{"get_item_2", "getItem", "get_item"}, []string{"get_item_2", "get_item", "get_item_3"}},
	}
	for _, tc := range tests {
		paths := ""
		for i, id := range tc.operationIDs {
			if i > 0 {
				paths += ","
			}
			paths += `"/items/` + string(rune('0'+i)) + `": {"get": {"operationId": "` + id + `", "responses": {"200": {"description": "OK"}}}}`
		}
		spec := []byte(`{"openapi": "3.0.0", "info": {"title": "x", "version": "1"}, "servers": [{"url": "https://api.example.com"}], "paths": {` + paths + `}}`)
		ts, err := New(Config{HTTPClient: testClient, Spec: spec})
		if err != nil {
			t.Fatal(err)
		}
		names := toolNames(t, ts)
		if len(names) != len(tc.want) {
			t.Fatalf("got %d names, want %d: %v", len(names), len(tc.want), names)
		}
		for i := range names {
			if names[i] != tc.want[i] {
				t.Errorf("names = %v, want %v", names, tc.want)
				break
			}
		}
	}
}

// TestToolsUsesReadonlyContext checks a filter receives the context it is given.
func TestToolsUsesReadonlyContext(t *testing.T) {
	var gotCtx bool
	filter := func(ctx agent.ReadonlyContext, _ tool.Tool) bool {
		gotCtx = true
		return true
	}
	ts, err := New(Config{HTTPClient: testClient, Spec: loadFixture(t), ToolFilter: filter})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ts.Tools(nil); err != nil {
		t.Fatal(err)
	}
	if !gotCtx {
		t.Error("filter was not called")
	}
}
