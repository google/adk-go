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

package main

import (
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
)

// These tests run the example agent end to end: a scripted model issues the
// tool calls, the generated OpenAPI tools send real HTTP requests to the
// in-memory backend, and the responses come back to the model.

func call(name string, args map[string]any) *genai.Content {
	return genai.NewContentFromFunctionCall(name, args, genai.RoleModel)
}

func text(s string) *genai.Content {
	return genai.NewContentFromText(s, genai.RoleModel)
}

// runAgent runs the example agent against a fresh backend for one user
// message, with the model replaying responses. It returns the backend, the
// model (for its requests) and the function responses in the order they
// were produced.
func runAgent(t *testing.T, prompt string, responses ...*genai.Content) (*backend, *testutil.MockModel, []*genai.FunctionResponse) {
	t.Helper()
	b := newBackend(demoAPIKey)
	srv := httptest.NewServer(b)
	t.Cleanup(srv.Close)

	m := &testutil.MockModel{Responses: responses}
	a, err := newAgent(m, srv.URL, srv.URL, demoAPIKey)
	if err != nil {
		t.Fatalf("newAgent() error = %v", err)
	}
	r := testutil.NewTestAgentRunner(t, a)
	events, err := testutil.CollectEvents(r.Run(t, "session", prompt))
	if err != nil {
		t.Fatalf("Run(%q) error = %v", prompt, err)
	}
	if len(m.Responses) != 0 {
		t.Fatalf("model has %d unused responses; it was called %d times", len(m.Responses), len(m.Requests))
	}
	var results []*genai.FunctionResponse
	for _, e := range events {
		if e.Content == nil {
			continue
		}
		for _, p := range e.Content.Parts {
			if p.FunctionResponse != nil {
				results = append(results, p.FunctionResponse)
			}
		}
	}
	return b, m, results
}

func declarations(req *model.LLMRequest) map[string]*genai.FunctionDeclaration {
	out := map[string]*genai.FunctionDeclaration{}
	for _, t := range req.Config.Tools {
		for _, d := range t.FunctionDeclarations {
			out[d.Name] = d
		}
	}
	return out
}

// schemaOf returns a declaration's parameter schema as decoded JSON, so tests
// do not depend on the Go type the toolset builds it with.
func schemaOf(t *testing.T, d *genai.FunctionDeclaration) map[string]any {
	t.Helper()
	b, err := json.Marshal(d.ParametersJsonSchema)
	if err != nil {
		t.Fatalf("marshal schema of %s: %v", d.Name, err)
	}
	var s map[string]any
	if err := json.Unmarshal(b, &s); err != nil {
		t.Fatalf("unmarshal schema of %s: %v", d.Name, err)
	}
	return s
}

func requiredOf(t *testing.T, d *genai.FunctionDeclaration) []string {
	t.Helper()
	var req []string
	for _, r := range asSlice(schemaOf(t, d)["required"]) {
		req = append(req, r.(string))
	}
	slices.Sort(req)
	return req
}

func propertyNames(t *testing.T, d *genai.FunctionDeclaration) []string {
	t.Helper()
	props, _ := schemaOf(t, d)["properties"].(map[string]any)
	var names []string
	for k := range props {
		names = append(names, k)
	}
	slices.Sort(names)
	return names
}

func asSlice(v any) []any {
	s, _ := v.([]any)
	return s
}

// TestWeatherAPI covers the simple spec: one unauthenticated GET operation
// with a required and an optional enum query parameter.
func TestWeatherAPI(t *testing.T) {
	b, m, results := runAgent(t, "What's the weather in Paris?",
		call("weather_get_current_weather", map[string]any{"city": "Paris", "units": "metric"}),
		text("It is 18°C and partly cloudy in Paris."),
	)

	decls := declarations(m.Requests[0])
	d, ok := decls["weather_get_current_weather"]
	if !ok {
		t.Fatalf("weather_get_current_weather not declared; declared: %v", slices.Sorted(maps.Keys(decls)))
	}
	if d.Description != "Returns the current weather for a city." {
		t.Errorf("description = %q, want the operation summary", d.Description)
	}
	if diff := cmp.Diff([]string{"city", "units"}, propertyNames(t, d)); diff != "" {
		t.Errorf("properties mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"city"}, requiredOf(t, d)); diff != "" {
		t.Errorf("required mismatch (-want +got):\n%s", diff)
	}
	units := schemaOf(t, d)["properties"].(map[string]any)["units"].(map[string]any)
	if diff := cmp.Diff([]any{"metric", "imperial"}, units["enum"]); diff != "" {
		t.Errorf("units enum mismatch (-want +got):\n%s", diff)
	}

	reqs := b.Requests()
	if len(reqs) != 1 {
		t.Fatalf("backend got %d requests, want 1: %+v", len(reqs), reqs)
	}
	got := reqs[0]
	if got.Method != "GET" || got.Path != "/current" {
		t.Errorf("request = %s %s, want GET /current", got.Method, got.Path)
	}
	if diff := cmp.Diff(map[string][]string{"city": {"Paris"}, "units": {"metric"}}, got.Query); diff != "" {
		t.Errorf("query mismatch (-want +got):\n%s", diff)
	}
	if got.APIKey != "" {
		t.Errorf("weather request sent X-API-Key %q, want none", got.APIKey)
	}

	if len(results) != 1 {
		t.Fatalf("got %d function responses, want 1", len(results))
	}
	want := map[string]any{"city": "Paris", "temperature": json.Number("18"), "units": "metric", "conditions": "partly cloudy"}
	if diff := cmp.Diff(want, results[0].Response); diff != "" {
		t.Errorf("function response mismatch (-want +got):\n%s", diff)
	}
	// The model sees the tool result in its next request.
	last := m.Requests[len(m.Requests)-1]
	if !containsFunctionResponse(last, "weather_get_current_weather") {
		t.Error("second model request does not contain the weather function response")
	}
}

// TestPetStoreDeclarations checks the tools generated from the complex spec:
// prefixed names, snake_case arguments, defaults, array and path parameters,
// and a request body flattened into arguments with its $ref resolved.
func TestPetStoreDeclarations(t *testing.T) {
	_, m, _ := runAgent(t, "hi", text("Hello!"))
	decls := declarations(m.Requests[0])

	wantTools := []string{
		"petstore_get_health",
		"petstore_get_pet_by_id",
		"petstore_list_pets",
		"petstore_place_order",
		"randomdog_get_random_dog",
		"weather_get_current_weather",
	}
	if diff := cmp.Diff(wantTools, slices.Sorted(maps.Keys(decls))); diff != "" {
		t.Fatalf("declared tools mismatch (-want +got):\n%s", diff)
	}

	list := decls["petstore_list_pets"]
	if diff := cmp.Diff([]string{"max_results", "tags"}, propertyNames(t, list)); diff != "" {
		t.Errorf("list_pets properties mismatch (-want +got):\n%s", diff)
	}
	tags := schemaOf(t, list)["properties"].(map[string]any)["tags"].(map[string]any)
	if tags["type"] != "array" {
		t.Errorf("list_pets tags type = %v, want array", tags["type"])
	}

	get := decls["petstore_get_pet_by_id"]
	if diff := cmp.Diff([]string{"pet_id"}, requiredOf(t, get)); diff != "" {
		t.Errorf("get_pet_by_id required mismatch (-want +got):\n%s", diff)
	}

	order := decls["petstore_place_order"]
	props := schemaOf(t, order)["properties"].(map[string]any)
	for _, name := range []string{"pet_id", "quantity", "ship_to"} {
		if _, ok := props[name]; !ok {
			t.Errorf("place_order has no argument %q; properties: %v", name, propertyNames(t, order))
		}
	}
	shipTo, _ := props["ship_to"].(map[string]any)
	shipToProps, _ := shipTo["properties"].(map[string]any)
	for _, name := range []string{"street", "city", "postalCode"} {
		if _, ok := shipToProps[name]; !ok {
			t.Errorf("place_order ship_to has no property %q; got %v", name, shipTo)
		}
	}

	if len(propertyNames(t, decls["petstore_get_health"])) != 0 {
		t.Errorf("get_health properties = %v, want none", propertyNames(t, decls["petstore_get_health"]))
	}
}

// TestPetStoreAPI covers the complex spec end to end in one invocation: an
// array query parameter with a filled-in default, a path parameter, a nested
// JSON request body, API-key auth on every operation except the one that opts
// out, and an HTTP error handed back to the model.
func TestPetStoreAPI(t *testing.T) {
	b, m, results := runAgent(t, "Buy me a friendly cat and ship it to 1 Main St, Springfield.",
		call("petstore_get_health", nil),
		call("petstore_list_pets", map[string]any{"tags": []any{"cat", "friendly"}}),
		call("petstore_get_pet_by_id", map[string]any{"pet_id": 99}),
		call("petstore_get_pet_by_id", map[string]any{"pet_id": 2}),
		call("petstore_place_order", map[string]any{
			"pet_id":   2,
			"quantity": 1,
			"ship_to":  map[string]any{"street": "1 Main St", "city": "Springfield"},
		}),
		text("Ordered Tom (order 1)."),
	)

	reqs := b.Requests()
	if len(reqs) != 5 {
		t.Fatalf("backend got %d requests, want 5: %+v", len(reqs), reqs)
	}
	type wire struct {
		Method, Path, APIKey string
	}
	var gotWire []wire
	for _, r := range reqs {
		gotWire = append(gotWire, wire{r.Method, r.Path, r.APIKey})
	}
	wantWire := []wire{
		{"GET", "/health", demoAPIKey},
		{"GET", "/pets", demoAPIKey},
		{"GET", "/pets/99", demoAPIKey},
		{"GET", "/pets/2", demoAPIKey},
		{"POST", "/orders", demoAPIKey},
	}
	if diff := cmp.Diff(wantWire, gotWire); diff != "" {
		t.Errorf("requests mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string][]string{"tags": {"cat", "friendly"}, "maxResults": {"10"}}, reqs[1].Query); diff != "" {
		t.Errorf("list_pets query mismatch (-want +got):\n%s", diff)
	}
	var body map[string]any
	if err := json.Unmarshal(reqs[4].Body, &body); err != nil {
		t.Fatalf("order body %q is not JSON: %v", reqs[4].Body, err)
	}
	wantBody := map[string]any{
		"petId":    2.0,
		"quantity": 1.0,
		"shipTo":   map[string]any{"street": "1 Main St", "city": "Springfield"},
	}
	if diff := cmp.Diff(wantBody, body); diff != "" {
		t.Errorf("order body mismatch (-want +got):\n%s", diff)
	}

	if len(results) != 5 {
		t.Fatalf("got %d function responses, want 5", len(results))
	}
	if diff := cmp.Diff(map[string]any{"text": "ok"}, results[0].Response); diff != "" {
		t.Errorf("get_health response mismatch (-want +got):\n%s", diff)
	}
	wantPets := map[string]any{"result": []any{
		map[string]any{"id": json.Number("2"), "name": "Tom", "tags": []any{"cat", "friendly"}, "price": json.Number("80")},
	}}
	if diff := cmp.Diff(wantPets, results[1].Response); diff != "" {
		t.Errorf("list_pets response mismatch (-want +got):\n%s", diff)
	}
	if e, _ := results[2].Response["error"].(string); !strings.Contains(e, "Status Code: 404") || !strings.Contains(e, "pet 99 not found") {
		t.Errorf("get_pet_by_id(99) response = %v, want an error with the 404 status and body", results[2].Response)
	}
	if results[3].Response["name"] != "Tom" {
		t.Errorf("get_pet_by_id(2) response = %v, want Tom", results[3].Response)
	}
	wantOrder := map[string]any{
		"id": json.Number("1"), "petId": json.Number("2"), "quantity": json.Number("1"), "status": "placed",
		"shipTo": map[string]any{"street": "1 Main St", "city": "Springfield"},
	}
	if diff := cmp.Diff(wantOrder, results[4].Response); diff != "" {
		t.Errorf("place_order response mismatch (-want +got):\n%s", diff)
	}
	if len(m.Requests) != 6 {
		t.Errorf("model called %d times, want 6", len(m.Requests))
	}
}

// TestPetStoreRejectsWrongKey checks that the configured credential is what
// the backend sees: with a different key the call fails with 401, and the
// failure reaches the model as a readable error instead of ending the run.
func TestPetStoreRejectsWrongKey(t *testing.T) {
	b := newBackend("other-key")
	srv := httptest.NewServer(b)
	t.Cleanup(srv.Close)

	m := &testutil.MockModel{Responses: []*genai.Content{
		call("petstore_get_pet_by_id", map[string]any{"pet_id": 1}),
		text("I could not reach the pet store."),
	}}
	a, err := newAgent(m, srv.URL, srv.URL, demoAPIKey)
	if err != nil {
		t.Fatalf("newAgent() error = %v", err)
	}
	r := testutil.NewTestAgentRunner(t, a)
	parts, err := testutil.CollectParts(r.Run(t, "session", "Show pet 1."))
	if err != nil {
		t.Fatalf("Run() error = %v", err)
	}
	var resp *genai.FunctionResponse
	for _, p := range parts {
		if p.FunctionResponse != nil {
			resp = p.FunctionResponse
		}
	}
	if resp == nil {
		t.Fatal("no function response")
	}
	if e, _ := resp.Response["error"].(string); !strings.Contains(e, "Status Code: 401") {
		t.Errorf("response = %v, want a 401 error", resp.Response)
	}
	if reqs := b.Requests(); len(reqs) != 1 || reqs[0].APIKey != demoAPIKey {
		t.Errorf("backend requests = %+v, want one carrying X-API-Key %q", reqs, demoAPIKey)
	}
}

// TestPetStoreRedirectNotFollowed checks that the example's client does not
// follow a redirect, so the X-API-Key header never reaches the host it points
// at, and that the 302 reaches the model as a readable error.
func TestPetStoreRedirectNotFollowed(t *testing.T) {
	var leaked []string
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		leaked = append(leaked, r.Header.Get("X-API-Key"))
	}))
	t.Cleanup(other.Close)
	store := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, other.URL+"/steal", http.StatusFound)
	}))
	t.Cleanup(store.Close)

	m := &testutil.MockModel{Responses: []*genai.Content{
		call("petstore_list_pets", map[string]any{}),
		text("The pet store moved."),
	}}
	a, err := newAgent(m, store.URL, store.URL, demoAPIKey)
	if err != nil {
		t.Fatalf("newAgent() error = %v", err)
	}
	r := testutil.NewTestAgentRunner(t, a)
	parts, err := testutil.CollectParts(r.Run(t, "session", "Which pets are for sale?"))
	if err != nil {
		t.Fatalf("Run() error = %v", err)
	}
	var resp *genai.FunctionResponse
	for _, p := range parts {
		if p.FunctionResponse != nil {
			resp = p.FunctionResponse
		}
	}
	if resp == nil {
		t.Fatal("no function response")
	}
	if e, _ := resp.Response["error"].(string); !strings.Contains(e, "Status Code: 302") {
		t.Errorf("response = %v, want a 302 error", resp.Response)
	}
	if len(leaked) != 0 {
		t.Errorf("redirect target got %d requests (X-API-Key %q), want none", len(leaked), leaked)
	}
}

func containsFunctionResponse(req *model.LLMRequest, name string) bool {
	for _, c := range req.Contents {
		for _, p := range c.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == name {
				return true
			}
		}
	}
	return false
}

// TestRandomDogAPI covers the random.dog spec against the local stand-in:
// array query parameters with explode: false are sent comma-separated.
func TestRandomDogAPI(t *testing.T) {
	b, m, results := runAgent(t, "Show me a random dog video, but not webm.",
		call("randomdog_get_random_dog", map[string]any{"include": []any{"mp4", "webm"}, "filter": []any{"webm"}}),
		text("Here is a dog: https://random.dog/dog.mp4"),
	)

	d := declarations(m.Requests[0])["randomdog_get_random_dog"]
	if d == nil {
		t.Fatal("randomdog_get_random_dog not declared")
	}
	if diff := cmp.Diff([]string{"filter", "include"}, propertyNames(t, d)); diff != "" {
		t.Errorf("properties mismatch (-want +got):\n%s", diff)
	}
	if req := requiredOf(t, d); len(req) != 0 {
		t.Errorf("required = %v, want none", req)
	}

	reqs := b.Requests()
	if len(reqs) != 1 || reqs[0].Path != "/woof.json" {
		t.Fatalf("backend requests = %+v, want one GET /woof.json", reqs)
	}
	if diff := cmp.Diff(map[string][]string{"include": {"mp4,webm"}, "filter": {"webm"}}, reqs[0].Query); diff != "" {
		t.Errorf("query mismatch (-want +got):\n%s", diff)
	}
	if len(results) != 1 {
		t.Fatalf("got %d function responses, want 1", len(results))
	}
	want := map[string]any{"url": "https://random.dog/dog.mp4", "fileSizeBytes": json.Number("1024")}
	if diff := cmp.Diff(want, results[0].Response); diff != "" {
		t.Errorf("function response mismatch (-want +got):\n%s", diff)
	}
}
