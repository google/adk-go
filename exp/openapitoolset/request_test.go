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
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"math"
	"mime"
	"mime/multipart"
	"net/url"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

// testTool builds a tool directly from parts, for request-building tests that
// need precise control over the parameters.
func testTool(endpoint Endpoint, params []*apiParameter, body *requestBodyInfo) *RESTAPITool {
	return &RESTAPITool{name: "test_tool", endpoint: endpoint, params: params, body: body}
}

var sampleEndpoint = Endpoint{BaseURL: "https://example.com", Path: "/test", Method: "get"}

func TestPrepareRequestQueryAndBody(t *testing.T) {
	tool := testTool(
		sampleEndpoint,
		[]*apiParameter{
			{originalName: "param1", pyName: "param1", location: "body"},
			{originalName: "param2", pyName: "param2", location: "body"},
			{originalName: "testQueryParam", pyName: "test_query_param", location: "query"},
		},
		&requestBodyInfo{mediaType: "application/json", object: true},
	)
	req, err := tool.prepareRequest(map[string]any{
		"param1":           "value1",
		"param2":           float64(123),
		"test_query_param": "query_value",
	})
	if err != nil {
		t.Fatal(err)
	}
	if req.method != "get" {
		t.Errorf("method = %q, want get", req.method)
	}
	if req.url != "https://example.com/test" {
		t.Errorf("url = %q", req.url)
	}
	if got := req.query.Get("testQueryParam"); got != "query_value" {
		t.Errorf("query testQueryParam = %q", got)
	}
	var body map[string]any
	if err := json.Unmarshal(req.body, &body); err != nil {
		t.Fatalf("body: %v", err)
	}
	if body["param1"] != "value1" || body["param2"] != float64(123) {
		t.Errorf("json body = %v, want {param1:value1, param2:123}", body)
	}
	if req.contentType != "application/json" {
		t.Errorf("content type = %q", req.contentType)
	}
}

func TestPrepareRequestFalsyQueryParams(t *testing.T) {
	tool := testTool(sampleEndpoint, []*apiParameter{
		{originalName: "flag", pyName: "flag", location: "query"},
		{originalName: "offset", pyName: "offset", location: "query"},
		{originalName: "cursor", pyName: "cursor", location: "query"},
		{originalName: "empty_param", pyName: "empty_param", location: "query"},
	}, nil)
	req, err := tool.prepareRequest(map[string]any{
		"flag":        false,
		"offset":      float64(0),
		"cursor":      nil,
		"empty_param": "",
	})
	if err != nil {
		t.Fatal(err)
	}
	// False, 0 and "" are kept; nil is omitted.
	want := url.Values{"flag": {"false"}, "offset": {"0"}, "empty_param": {""}}
	if !maps.EqualFunc(req.query, want, slicesEqual) {
		t.Errorf("query = %v, want %v", req.query, want)
	}
}

func slicesEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestPrepareRequestQueryStyleAndExplode(t *testing.T) {
	objectProps := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"status": map[string]any{}, "priority": map[string]any{}, "active": map[string]any{},
		},
	}
	tests := []struct {
		name       string
		schemaType string
		style      string
		explode    *bool
		value      any
		want       url.Values
	}{
		{
			"object default explode", "object", "", nil,
			map[string]any{"status": "open", "priority": "P1"},
			url.Values{"status": {"open"}, "priority": {"P1"}},
		},
		{
			"object drops undeclared", "object", "", nil,
			map[string]any{"status": "open", "priority": "P1", "undeclared": "dropped"},
			url.Values{"status": {"open"}, "priority": {"P1"}},
		},
		{
			"object form not exploded", "object", "form", new(false),
			map[string]any{"status": "open", "priority": nil, "active": true},
			url.Values{"match": {"active,true,status,open"}},
		}, // keys sorted (Go cannot keep spec order)
		{
			"object form empty", "object", "form", new(false),
			map[string]any{"priority": nil},
			url.Values{},
		},
		{
			"deep object", "object", "deepObject", new(true),
			map[string]any{"status": "open", "priority": "P1"},
			url.Values{"match[status]": {"open"}, "match[priority]": {"P1"}},
		},
		{
			"array default explode", "array", "", nil,
			[]any{"a", nil, "b"},
			url.Values{"match": {"a", "b"}},
		},
		{
			"array form not exploded", "array", "form", new(false),
			[]any{"a", nil, "b"},
			url.Values{"match": {"a,b"}},
		},
		{"array all nil", "array", "form", new(false), []any{nil}, url.Values{}},
		{
			"array space delimited", "array", "spaceDelimited", new(false),
			[]any{"a", "b"},
			url.Values{"match": {"a b"}},
		},
		{
			"array pipe delimited", "array", "pipeDelimited", new(false),
			[]any{"a", "b"},
			url.Values{"match": {"a|b"}},
		},
		{"string", "string", "form", new(false), "plain", url.Values{"match": {"plain"}}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			schema := map[string]any{"type": tc.schemaType}
			if tc.schemaType == "object" {
				schema = objectProps
			}
			tool := testTool(sampleEndpoint, []*apiParameter{
				{originalName: "match", pyName: "match", location: "query", schema: schema, style: tc.style, explode: tc.explode},
			}, nil)
			req, err := tool.prepareRequest(map[string]any{"match": tc.value})
			if err != nil {
				t.Fatal(err)
			}
			if !maps.EqualFunc(req.query, tc.want, slicesEqual) {
				t.Errorf("query = %v, want %v", req.query, tc.want)
			}
		})
	}
}

func TestPrepareRequestQueryObjectWithoutProperties(t *testing.T) {
	for _, schema := range []map[string]any{
		{"type": "object"},
		{"type": "object", "additionalProperties": map[string]any{"type": "string"}},
	} {
		tool := testTool(sampleEndpoint, []*apiParameter{
			{originalName: "filter", pyName: "filter", location: "query", schema: schema},
		}, nil)
		req, err := tool.prepareRequest(map[string]any{"filter": map[string]any{"status": "open", "priority": "P1"}})
		if err != nil {
			t.Fatal(err)
		}
		want := url.Values{"status": {"open"}, "priority": {"P1"}}
		if !maps.EqualFunc(req.query, want, slicesEqual) {
			t.Errorf("schema %v: query = %v, want %v", schema, req.query, want)
		}
	}
}

func TestPrepareRequestExplodedObjectPreservesOtherQueryParams(t *testing.T) {
	tool := testTool(
		Endpoint{BaseURL: "https://example.com", Path: "/items?api-version=2024-01-01", Method: "get"},
		[]*apiParameter{
			{originalName: "api_key", pyName: "api_key", location: "query"},
			{originalName: "limit", pyName: "limit", location: "query"},
			{originalName: "page", pyName: "page", location: "query"},
			{originalName: "filter", pyName: "filter", location: "query", schema: map[string]any{"type": "object"}},
		}, nil)
	req, err := tool.prepareRequest(map[string]any{
		"api_key": "secret",
		"limit":   float64(10),
		"filter": map[string]any{
			"status": "open", "api_key": "spoofed", "limit": float64(999), "page": float64(2), "api-version": "spoofed",
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := url.Values{
		"api_key":     {"secret"},
		"limit":       {"10"},
		"status":      {"open"},
		"api-version": {"2024-01-01"},
	}
	if !maps.EqualFunc(req.query, want, slicesEqual) {
		t.Errorf("query = %v, want %v", req.query, want)
	}
}

func TestPrepareRequestArrayBody(t *testing.T) {
	tool := testTool(sampleEndpoint,
		[]*apiParameter{{originalName: "array", pyName: "array", location: "body"}},
		&requestBodyInfo{mediaType: "application/json", object: false})
	req, err := tool.prepareRequest(map[string]any{"array": []any{"item1", "item2"}})
	if err != nil {
		t.Fatal(err)
	}
	var body []any
	if err := json.Unmarshal(req.body, &body); err != nil {
		t.Fatalf("body: %v", err)
	}
	if len(body) != 2 || body[0] != "item1" || body[1] != "item2" {
		t.Errorf("json body = %v, want [item1 item2]", body)
	}
}

func TestPrepareRequestArrayBodyWithConflict(t *testing.T) {
	// A query param and an array body both named "array": the body is renamed
	// array_0 by the parser and still sent as the JSON payload.
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "test_op",
		Endpoint:   sampleEndpoint,
		Operation: map[string]any{
			"operationId": "test_op",
			"parameters":  []any{map[string]any{"name": "array", "in": "query", "schema": map[string]any{"type": "string"}}},
			"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{
				"schema": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
			}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	req, err := tool.prepareRequest(map[string]any{"array": "query_val", "array_0": []any{"item1", "item2"}})
	if err != nil {
		t.Fatal(err)
	}
	var body []any
	if err := json.Unmarshal(req.body, &body); err != nil {
		t.Fatalf("body: %v", err)
	}
	if len(body) != 2 {
		t.Errorf("json body = %v, want 2 items", body)
	}
	if got := req.query.Get("array"); got != "query_val" {
		t.Errorf("query array = %q, want query_val", got)
	}
}

func TestPrepareRequestStringBody(t *testing.T) {
	tool := testTool(sampleEndpoint,
		[]*apiParameter{{originalName: "", pyName: "input_string", location: "body"}},
		&requestBodyInfo{mediaType: "text/plain", object: false})
	req, err := tool.prepareRequest(map[string]any{"input_string": "test_value"})
	if err != nil {
		t.Fatal(err)
	}
	if string(req.body) != "test_value" {
		t.Errorf("body = %q, want test_value", req.body)
	}
	if req.contentType != "text/plain" {
		t.Errorf("content type = %q", req.contentType)
	}
}

func TestPrepareRequestBodyMediaTypeParameters(t *testing.T) {
	objectParams := []*apiParameter{{originalName: "name", pyName: "name", location: "body"}}
	stringParams := []*apiParameter{{originalName: "", pyName: "body", location: "body"}}
	tests := []struct {
		mediaType string
		object    bool
		value     any
		want      string
	}{
		{"application/json; charset=utf-8", true, "José", `{"name":"José"}`},
		{"Application/JSON", true, "José", `{"name":"José"}`},
		{" application/json ", true, "José", `{"name":"José"}`},
		{"application/vnd.api+json; charset=UTF-8", true, "José", `{"name":"José"}`},
		{"application/json; charset", true, "José", `{"name":"José"}`},
		{"application/json; a=1; a=2", true, "José", `{"name":"José"}`},
		{"application/x-www-form-urlencoded; charset=utf-8", true, "José", "name=Jos%C3%A9"},
		{"text/plain; charset=utf-8", false, "José", "José"},
		{"Text/Plain", false, "José", "José"},
		{"text/plain; charset=ISO-8859-1", false, "José", "Jos\xe9"},
		{"application/octet-stream; charset=latin1", false, "é", "\xe9"},
	}
	for _, tc := range tests {
		t.Run(tc.mediaType, func(t *testing.T) {
			params, args := stringParams, map[string]any{"body": tc.value}
			if tc.object {
				params, args = objectParams, map[string]any{"name": tc.value}
			}
			tool := testTool(sampleEndpoint, params, &requestBodyInfo{mediaType: tc.mediaType, object: tc.object})
			req, err := tool.prepareRequest(args)
			if err != nil {
				t.Fatal(err)
			}
			if string(req.body) != tc.want {
				t.Errorf("body = %q, want %q", req.body, tc.want)
			}
			// The declared media type is sent as written.
			if req.contentType != tc.mediaType {
				t.Errorf("content type = %q, want %q", req.contentType, tc.mediaType)
			}
		})
	}
}

func TestPrepareRequestTextBodyCharsetError(t *testing.T) {
	for _, mediaType := range []string{"text/plain; charset=iso-8859-1", "text/plain; charset=us-ascii", "text/plain; charset=bogus"} {
		tool := testTool(sampleEndpoint,
			[]*apiParameter{{originalName: "", pyName: "body", location: "body"}},
			&requestBodyInfo{mediaType: mediaType, object: false})
		_, err := tool.prepareRequest(map[string]any{"body": "€"})
		if _, ok := errors.AsType[*inputValidationError](err); !ok {
			t.Errorf("%s: error = %v, want inputValidationError", mediaType, err)
		}
	}
}

func TestPrepareRequestOctetStream(t *testing.T) {
	tool := testTool(sampleEndpoint,
		[]*apiParameter{{originalName: "", pyName: "data", location: "body"}},
		&requestBodyInfo{mediaType: "application/octet-stream", object: false})
	req, err := tool.prepareRequest(map[string]any{"data": "binary_data"})
	if err != nil {
		t.Fatal(err)
	}
	if string(req.body) != "binary_data" {
		t.Errorf("body = %q", req.body)
	}
	if req.contentType != "application/octet-stream" {
		t.Errorf("content type = %q", req.contentType)
	}
}

func TestPrepareRequestFormData(t *testing.T) {
	tool := testTool(sampleEndpoint,
		[]*apiParameter{{originalName: "key1", pyName: "key1", location: "body"}},
		&requestBodyInfo{mediaType: "application/x-www-form-urlencoded", object: true})
	req, err := tool.prepareRequest(map[string]any{"key1": "value1"})
	if err != nil {
		t.Fatal(err)
	}
	form, err := url.ParseQuery(string(req.body))
	if err != nil {
		t.Fatal(err)
	}
	if form.Get("key1") != "value1" {
		t.Errorf("form = %v, want key1=value1", form)
	}
	if req.contentType != "application/x-www-form-urlencoded" {
		t.Errorf("content type = %q", req.contentType)
	}
}

func TestPrepareRequestFormDataSerialization(t *testing.T) {
	explodeFalse := false
	params := []*apiParameter{
		{originalName: "name", pyName: "name", location: "body"},
		{originalName: "nick", pyName: "nick", location: "body"},
		{originalName: "tags", pyName: "tags", location: "body"},
		{originalName: "csv", pyName: "csv", location: "body", explode: &explodeFalse},
		{originalName: "pipes", pyName: "pipes", location: "body", style: "pipeDelimited"},
		{originalName: "meta", pyName: "meta", location: "body"},
		{originalName: "filter", pyName: "filter", location: "body", style: "deepObject"},
	}
	tool := testTool(sampleEndpoint, params,
		&requestBodyInfo{mediaType: "application/x-www-form-urlencoded", object: true})
	tests := []struct {
		name string
		args map[string]any
		want string
	}{
		{"scalars", map[string]any{"name": "Rex", "tags": true}, "name=Rex&tags=true"},
		{"nil is blank", map[string]any{"name": "Rex", "nick": nil}, "name=Rex&nick="},
		{"array repeats key", map[string]any{"tags": []any{"a", "b"}}, "tags=a&tags=b"},
		{"empty array omitted", map[string]any{"name": "Rex", "tags": []any{}}, "name=Rex"},
		{"explode false joins", map[string]any{"csv": []any{"a", "b"}}, "csv=a%2Cb"},
		{"pipeDelimited", map[string]any{"pipes": []any{"a", "b"}}, "pipes=a%7Cb"},
		{"object spreads", map[string]any{"meta": map[string]any{"k": "v", "n": 1.0}}, "k=v&n=1"},
		{"object cannot overwrite a field", map[string]any{"name": "Rex", "meta": map[string]any{"name": "Mallory", "k": "v"}}, "k=v&name=Rex"},
		{"deepObject", map[string]any{"filter": map[string]any{"k": "v"}}, "filter%5Bk%5D=v"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req, err := tool.prepareRequest(tc.args)
			if err != nil {
				t.Fatal(err)
			}
			if got := string(req.body); got != tc.want {
				t.Errorf("body = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestPrepareRequestMultipart(t *testing.T) {
	tool := testTool(sampleEndpoint,
		[]*apiParameter{{originalName: "file1", pyName: "file1", location: "body"}},
		&requestBodyInfo{mediaType: "multipart/form-data", object: true})
	req, err := tool.prepareRequest(map[string]any{"file1": "file_content"})
	if err != nil {
		t.Fatal(err)
	}
	// The boundary-bearing Content-Type is set by the multipart writer, not the
	// bare media type, so net/http does not have to generate one.
	if req.contentType == "multipart/form-data" || req.contentType == "" {
		t.Errorf("content type = %q, want one carrying a boundary", req.contentType)
	}
}

type multipartPart struct{ disposition, contentType, body string }

// multipartParts returns the parts that a tool sends for a multipart/form-data
// media type, given as JSON.
func multipartParts(t *testing.T, media string, args map[string]any) ([]multipartPart, error) {
	t.Helper()
	ts, err := New(Config{HTTPClient: testClient, Spec: []byte(`{
  "openapi": "3.1.0",
  "info": {"title": "Pets", "version": "1"},
  "servers": [{"url": "https://example.com"}],
  "paths": {"/pets": {"post": {
    "operationId": "addPet",
    "requestBody": {"content": {"multipart/form-data": ` + media + `}},
    "responses": {"200": {"description": "ok"}}
  }}}
}`)})
	if err != nil {
		t.Fatal(err)
	}
	tool, ok := ts.Tool("add_pet")
	if !ok {
		t.Fatal("tool add_pet not found")
	}
	req, err := tool.prepareRequest(args)
	if err != nil {
		return nil, err
	}
	_, params, err := mime.ParseMediaType(req.contentType)
	if err != nil {
		t.Fatalf("content type %q: %v", req.contentType, err)
	}
	var parts []multipartPart
	r := multipart.NewReader(bytes.NewReader(req.body), params["boundary"])
	for {
		p, err := r.NextPart()
		if err == io.EOF {
			return parts, nil
		}
		if err != nil {
			t.Fatal(err)
		}
		body, err := io.ReadAll(p)
		if err != nil {
			t.Fatal(err)
		}
		parts = append(parts, multipartPart{p.Header.Get("Content-Disposition"), p.Header.Get("Content-Type"), string(body)})
	}
}

func TestPrepareRequestMultipartParts(t *testing.T) {
	const binary = `{"type": "string", "format": "binary"}`
	const files = `{"type": "array", "items": ` + binary + `}`
	field := func(body string) multipartPart {
		return multipartPart{`form-data; name="p"`, "", body}
	}
	file := func(body string) multipartPart {
		return multipartPart{`form-data; name="p"; filename="upload"`, "application/octet-stream", body}
	}
	object := func(body string) multipartPart {
		return multipartPart{`form-data; name="p"`, "application/json", body}
	}
	tests := []struct {
		name     string
		schema   string // of the property p
		encoding string // of the property p
		value    any
		want     []multipartPart
	}{
		{name: "string", schema: `{"type": "string"}`, value: "a", want: []multipartPart{field("a")}},
		{name: "integer", schema: `{"type": "integer"}`, value: 3.0, want: []multipartPart{field("3")}},
		{name: "any type", schema: `{}`, value: "a", want: []multipartPart{field("a")}},
		{name: "text media type", schema: `{"type": "string", "contentMediaType": "application/json"}`, value: "[1]", want: []multipartPart{field("[1]")}},
		{name: "text in allOf with a media type", schema: `{"allOf": [{"type": "string"}], "contentMediaType": "text/markdown"}`, value: "a", want: []multipartPart{field("a")}},
		{name: "nullable text with a media type", schema: `{"anyOf": [{"type": ["null", "string"]}], "contentMediaType": "text/markdown"}`, value: "a", want: []multipartPart{field("a")}},
		{name: "base64", schema: `{"contentMediaType": "image/png", "contentEncoding": "base64"}`, value: "QQ==", want: []multipartPart{field("QQ==")}},
		{name: "base64 of pydantic", schema: `{"type": "string", "format": "base64", "contentMediaType": "application/octet-stream"}`, value: "QQ==", want: []multipartPart{field("QQ==")}},
		{name: "file or its URL", schema: `{"anyOf": [` + binary + `, {"type": "string", "format": "uri"}]}`, value: "https://example.com/a", want: []multipartPart{field("https://example.com/a")}},
		{name: "file or its ID", schema: `{"oneOf": [` + binary + `, {"type": "integer"}]}`, value: 7.0, want: []multipartPart{field("7")}},
		{name: "file or number", schema: `{"oneOf": [` + binary + `, {"type": "number"}]}`, value: 1.5, want: []multipartPart{field("1.5")}},
		{name: "file or boolean", schema: `{"oneOf": [` + binary + `, {"type": "boolean"}]}`, value: true, want: []multipartPart{field("true")}},
		{name: "files or their URLs", schema: `{"type": "array", "items": {"anyOf": [` + binary + `, {"type": "string"}]}}`, value: []any{"https://example.com/a"}, want: []multipartPart{field("https://example.com/a")}},

		{name: "file", schema: binary, value: "A", want: []multipartPart{file("A")}},
		{name: "file as bytes", schema: binary, value: []byte("A\xff"), want: []multipartPart{file("A\xff")}},
		{name: "file by media type", schema: `{"contentMediaType": "image/png"}`, value: "A", want: []multipartPart{file("A")}},
		{name: "file of FastAPI", schema: `{"type": "string", "contentMediaType": "application/octet-stream"}`, value: "A", want: []multipartPart{file("A")}},
		{name: "file in allOf", schema: `{"allOf": [` + binary + `], "description": "A photo."}`, value: "A", want: []multipartPart{file("A")}},
		{name: "file in oneOf", schema: `{"oneOf": [{"type": "null"}, ` + binary + `]}`, value: "A", want: []multipartPart{file("A")}},
		{name: "nullable file", schema: `{"anyOf": [` + binary + `, {"type": "null"}]}`, value: "A", want: []multipartPart{file("A")}},
		{name: "file or object", schema: `{"anyOf": [` + binary + `, {"type": "object"}]}`, value: "A", want: []multipartPart{file("A")}},
		{name: "null for a file", schema: `{"anyOf": [` + binary + `, {"type": "null"}]}`, value: nil, want: []multipartPart{field("")}},
		{name: "files", schema: files, value: []any{"A", "B"}, want: []multipartPart{file("A"), file("B")}},
		{name: "nullable files", schema: `{"anyOf": [` + files + `, {"type": "null"}]}`, value: []any{"A", "B"}, want: []multipartPart{file("A"), file("B")}},
		{name: "list of nullable files", schema: `{"type": "array", "items": {"anyOf": [` + binary + `, {"type": "null"}]}}`, value: []any{"A", nil}, want: []multipartPart{file("A")}},
		{name: "one file or several", schema: `{"anyOf": [` + binary + `, ` + files + `]}`, value: "A", want: []multipartPart{file("A")}},
		{name: "files in one value", schema: files, encoding: `{"explode": false}`, value: []any{"A", "B"}, want: []multipartPart{file("A"), file("B")}},

		{name: "array", schema: `{"type": "array"}`, value: []any{"a,b", nil, "c"}, want: []multipartPart{field("a,b"), field("c")}},
		{name: "empty array", schema: `{"type": "array"}`, value: []any{}},
		{name: "exploded array", schema: `{"type": "array"}`, encoding: `{"explode": true}`, value: []any{"a", "b"}, want: []multipartPart{field("a"), field("b")}},
		{name: "null for an array in one value", schema: `{"type": ["array", "null"]}`, encoding: `{"explode": false}`, value: nil, want: []multipartPart{field("")}},
		{name: "array in one value", schema: `{"type": "array"}`, encoding: `{"explode": false}`, value: []any{"a", "b"}, want: []multipartPart{field("a,b")}},
		{name: "nested array", schema: `{"type": "array"}`, value: []any{[]any{1.0, 2.0}, []any{3.0}}, want: []multipartPart{object("[1,2]"), object("[3]")}},
		{name: "objects", schema: `{"type": "array"}`, value: []any{map[string]any{"id": "x"}, map[string]any{"id": "y"}}, want: []multipartPart{object(`{"id":"x"}`), object(`{"id":"y"}`)}},
		{name: "object", schema: `{"type": "object"}`, value: map[string]any{"name": "Ann", "city": "Pune, India"}, want: []multipartPart{object(`{"city":"Pune, India","name":"Ann"}`)}},
		{name: "object in one value", schema: `{"type": "object"}`, encoding: `{"explode": false}`, value: map[string]any{"a": "b"}, want: []multipartPart{field("a,b")}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if tc.encoding == "" {
				tc.encoding = "{}"
			}
			media := `{"schema": {"type": "object", "properties": {"p": ` + tc.schema + `}}, "encoding": {"p": ` + tc.encoding + `}}`
			got, err := multipartParts(t, media, map[string]any{"p": tc.value})
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(tc.want, got, cmp.AllowUnexported(multipartPart{})); diff != "" {
				t.Errorf("parts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// The arguments have other names than the properties of the body.
func TestPrepareRequestMultipartArgumentNames(t *testing.T) {
	const media = `{
  "schema": {"type": "object", "properties": {
    "petName": {"type": "string"},
    "profileImage": {"type": "string", "format": "binary"},
    "tagIds": {"type": "array", "items": {"type": "string"}}
  }},
  "encoding": {"tagIds": {"explode": false}}
}`
	got, err := multipartParts(t, media, map[string]any{"pet_name": "Rex", "profile_image": "PNG", "tag_ids": []any{"a", "b"}})
	if err != nil {
		t.Fatal(err)
	}
	want := []multipartPart{
		{`form-data; name="petName"`, "", "Rex"},
		{`form-data; name="profileImage"; filename="upload"`, "application/octet-stream", "PNG"},
		{`form-data; name="tagIds"`, "", "a,b"},
	}
	if diff := cmp.Diff(want, got, cmp.AllowUnexported(multipartPart{})); diff != "" {
		t.Errorf("parts mismatch (-want +got):\n%s", diff)
	}
}

// A body whose schema has no type is one argument that holds every property.
func TestPrepareRequestMultipartUntypedBody(t *testing.T) {
	const (
		photo = `{"properties": {"photo": {"type": "string", "format": "binary"}}}`
		file  = `form-data; name="photo"; filename="upload"`
	)
	for _, tc := range []struct {
		name, media string
		property    string
		value       any
		want        multipartPart
	}{
		{"file", `{"schema": ` + photo + `}`, "photo", "PNG", multipartPart{file, "application/octet-stream", "PNG"}},
		{"file in allOf", `{"schema": {"allOf": [` + photo + `]}}`, "photo", "PNG", multipartPart{file, "application/octet-stream", "PNG"}},
		{"file in oneOf in allOf", `{"schema": {"allOf": [{"oneOf": [` + photo + `]}]}}`, "photo", "PNG", multipartPart{file, "application/octet-stream", "PNG"}},
		{"file described elsewhere", `{"schema": {"allOf": [` + photo + `, {"properties": {"photo": {"title": "Photo"}}}]}}`, "photo", "PNG", multipartPart{file, "application/octet-stream", "PNG"}},
		{"file or text", `{"schema": {"oneOf": [` + photo + `, {"properties": {"photo": {"type": "string"}}}]}}`, "photo", "https://example.com/a", multipartPart{`form-data; name="photo"`, "", "https://example.com/a"}},
		{"other property", `{"schema": ` + photo + `}`, "name", "Rex", multipartPart{`form-data; name="name"`, "", "Rex"}},
		{"array in one value", `{"schema": ` + photo + `, "encoding": {"tags": {"explode": false}}}`, "tags", []any{"a", "b"}, multipartPart{`form-data; name="tags"`, "", "a,b"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := multipartParts(t, tc.media, map[string]any{"body": map[string]any{tc.property: tc.value}})
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff([]multipartPart{tc.want}, got, cmp.AllowUnexported(multipartPart{})); diff != "" {
				t.Errorf("parts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// The name of an object's part is escaped as mime/multipart escapes the others.
func TestPrepareRequestMultipartObjectName(t *testing.T) {
	const schema = `{"properties": {"a\"b\\c\u00a0d": {"type": "object"}}}`
	got, err := multipartParts(t, `{"schema": `+schema+`}`, map[string]any{"body": map[string]any{"a\"b\\c\u00a0d": map[string]any{}}})
	if err != nil {
		t.Fatal(err)
	}
	want := []multipartPart{{"form-data; name=\"a\\\"b\\\\c\u00a0d\"", "application/json", "{}"}}
	if diff := cmp.Diff(want, got, cmp.AllowUnexported(multipartPart{})); diff != "" {
		t.Errorf("parts mismatch (-want +got):\n%s", diff)
	}
}

func TestPrepareRequestMultipartUnencodable(t *testing.T) {
	_, err := multipartParts(t, `{"schema": {"properties": {"p": {"type": "object"}}}}`, map[string]any{"body": map[string]any{"p": map[string]any{"n": math.NaN()}}})
	if err == nil {
		t.Error("prepareRequest succeeded with NaN in an object, want an error")
	}
}

func TestPrepareRequestPathParam(t *testing.T) {
	tool := testTool(
		Endpoint{BaseURL: "https://example.com", Path: "/test/{user_id}", Method: "get"},
		[]*apiParameter{{originalName: "user_id", pyName: "user_id", location: "path"}}, nil)
	req, err := tool.prepareRequest(map[string]any{"user_id": "123"})
	if err != nil {
		t.Fatal(err)
	}
	if req.url != "https://example.com/test/123" {
		t.Errorf("url = %q", req.url)
	}
}

func TestPrepareRequestPathParamPercentEncoded(t *testing.T) {
	tool := testTool(
		Endpoint{BaseURL: "https://example.com", Path: "/users/{user_id}/messages", Method: "get"},
		[]*apiParameter{{originalName: "user_id", pyName: "user_id", location: "path"}}, nil)
	tests := []struct {
		value, want string
	}{
		{"foo/bar", "https://example.com/users/foo%2Fbar/messages"},
		{"me?impersonate=other#", "https://example.com/users/me%3Fimpersonate%3Dother%23/messages"},
		{"file..txt", "https://example.com/users/file..txt/messages"},
		{".gitignore", "https://example.com/users/.gitignore/messages"},
		{"ok.txt", "https://example.com/users/ok.txt/messages"},
	}
	for _, tc := range tests {
		req, err := tool.prepareRequest(map[string]any{"user_id": tc.value})
		if err != nil {
			t.Fatalf("%q: %v", tc.value, err)
		}
		if req.url != tc.want {
			t.Errorf("%q: url = %q, want %q", tc.value, req.url, tc.want)
		}
		if len(req.query) != 0 {
			t.Errorf("%q: query = %v, want empty", tc.value, req.query)
		}
	}
}

func TestPrepareRequestPathParamRejectsDotSegments(t *testing.T) {
	tool := testTool(
		Endpoint{BaseURL: "https://example.com", Path: "/users/{user_id}/messages", Method: "get"},
		[]*apiParameter{{originalName: "user_id", pyName: "user_id", location: "path"}}, nil)
	for _, value := range []string{".", "..", "../../admin/v1/tenants", "foo/../bar", `..\admin`, "./x"} {
		_, err := tool.prepareRequest(map[string]any{"user_id": value})
		if _, ok := errors.AsType[*inputValidationError](err); !ok {
			t.Errorf("%q: error = %v, want inputValidationError", value, err)
		}
	}
}

func TestPrepareRequestMissingRequiredPathParam(t *testing.T) {
	tool := testTool(
		Endpoint{BaseURL: "https://example.com", Path: "/users/{user_id}/messages", Method: "get"},
		[]*apiParameter{{originalName: "user_id", pyName: "user_id", location: "path", required: true}}, nil)
	_, err := tool.prepareRequest(map[string]any{})
	var invalid *inputValidationError
	if !errors.As(err, &invalid) {
		t.Fatalf("error = %v, want inputValidationError", err)
	}
	if got := invalid.Error(); !strings.Contains(got, "user_id") {
		t.Errorf("error = %q, want it to name user_id", got)
	}
}

func TestPrepareRequestEmptyPathParamIsMissing(t *testing.T) {
	tool := testTool(
		Endpoint{BaseURL: "https://example.com", Path: "/pets/{petId}", Method: "get"},
		[]*apiParameter{{originalName: "petId", pyName: "pet_id", location: "path", required: true}}, nil)
	tests := []struct {
		name  string
		value any
	}{
		{"nil", nil},
		{"empty string", ""},
		{"spaces", "  "},
		{"tab and newline", "\t\n"},
		{"empty array", []any{}},
		{"array of nil", []any{nil}},
		{"empty object", map[string]any{}},
		{"object of nil", map[string]any{"a": nil}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := tool.prepareRequest(map[string]any{"pet_id": tc.value})
			var invalid *inputValidationError
			if !errors.As(err, &invalid) {
				t.Fatalf("error = %v, want inputValidationError", err)
			}
			if got := invalid.Error(); !strings.Contains(got, "Missing required path parameter") || !strings.Contains(got, "pet_id") {
				t.Errorf("error = %q, want the missing path parameter error naming pet_id", got)
			}
		})
	}
}

func TestPrepareRequestPathParamKeepsSurroundingSpaces(t *testing.T) {
	tool := testTool(
		Endpoint{BaseURL: "https://example.com", Path: "/pets/{petId}", Method: "get"},
		[]*apiParameter{{originalName: "petId", pyName: "pet_id", location: "path", required: true}}, nil)
	tests := []struct {
		value any
		want  string
	}{
		{" 7 ", "https://example.com/pets/%207%20"},
		{"a b", "https://example.com/pets/a%20b"},
		{0.0, "https://example.com/pets/0"},
		{false, "https://example.com/pets/false"},
	}
	for _, tc := range tests {
		req, err := tool.prepareRequest(map[string]any{"pet_id": tc.value})
		if err != nil {
			t.Fatalf("%#v: %v", tc.value, err)
		}
		if req.url != tc.want {
			t.Errorf("%#v: url = %q, want %q", tc.value, req.url, tc.want)
		}
	}
}

func TestPrepareRequestCookieValue(t *testing.T) {
	tool := testTool(sampleEndpoint,
		[]*apiParameter{{originalName: "session", pyName: "session", location: "cookie"}}, nil)
	for _, value := range []string{"abc123", "a b", "a,b", ""} {
		req, err := tool.prepareRequest(map[string]any{"session": value})
		if err != nil {
			t.Errorf("%q: %v", value, err)
		} else if req.cookies["session"] != value {
			t.Errorf("%q: cookie = %q", value, req.cookies["session"])
		}
	}
	for _, value := range []string{`a"b`, "a;b=c", `a\b`, "José", `"quoted"`, "a\tb"} {
		_, err := tool.prepareRequest(map[string]any{"session": value})
		invalid, ok := errors.AsType[*inputValidationError](err)
		if !ok {
			t.Errorf("%q: error = %v, want inputValidationError", value, err)
			continue
		}
		if want := `Cookie parameter "session" contains characters a cookie cannot carry.`; invalid.Error() != want {
			t.Errorf("%q: error = %q, want %q", value, invalid.Error(), want)
		}
	}
}

func TestPrepareRequestRequiredParamDefault(t *testing.T) {
	tool := testTool(
		Endpoint{BaseURL: "https://example.com", Path: "/users/{userId}/messages", Method: "get"},
		[]*apiParameter{{originalName: "userId", pyName: "user_id", location: "path", required: true, schema: map[string]any{"type": "string", "default": "me"}}}, nil)
	req, err := tool.prepareRequest(map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if req.url != "https://example.com/users/me/messages" {
		t.Errorf("url = %q, want the default applied", req.url)
	}
}

func TestPrepareRequestHeaderAndCookie(t *testing.T) {
	tool := testTool(sampleEndpoint, []*apiParameter{
		{originalName: "X-Custom-Header", pyName: "x_custom_header", location: "header"},
		{originalName: "session_id", pyName: "session_id", location: "cookie"},
	}, nil)
	req, err := tool.prepareRequest(map[string]any{"x_custom_header": "header_value", "session_id": "cookie_value"})
	if err != nil {
		t.Fatal(err)
	}
	if req.headers["X-Custom-Header"] != "header_value" {
		t.Errorf("header = %q", req.headers["X-Custom-Header"])
	}
	if req.cookies["session_id"] != "cookie_value" {
		t.Errorf("cookie = %q", req.cookies["session_id"])
	}
}

func TestPrepareRequestSerializesHeaderAndCookieValues(t *testing.T) {
	tests := []struct {
		value        any
		wantHeader   string
		wantPathPart string
	}{
		{float64(50), "50", "50"},
		{1.5, "1.5", "1.5"},
		{true, "true", "true"},
		{false, "false", "false"},
		{[]any{"a", "b", float64(3)}, "a,b,3", "a%2Cb%2C3"},
		{[]any{true, false}, "true,false", "true%2Cfalse"},
		{[]any{float64(1), nil, true}, "1,true", "1%2Ctrue"},
		{"already-a-string", "already-a-string", "already-a-string"},
	}
	for _, tc := range tests {
		tool := testTool(
			Endpoint{BaseURL: "https://example.com", Path: "/items/{item_filter}", Method: "get"},
			[]*apiParameter{
				{originalName: "item_filter", pyName: "item_filter", location: "path"},
				{originalName: "X-Page-Size", pyName: "x_page_size", location: "header"},
				{originalName: "page_size", pyName: "page_size", location: "cookie"},
			}, nil)
		req, err := tool.prepareRequest(map[string]any{"item_filter": tc.value, "x_page_size": tc.value, "page_size": tc.value})
		if err != nil {
			t.Fatalf("%v: %v", tc.value, err)
		}
		if req.url != "https://example.com/items/"+tc.wantPathPart {
			t.Errorf("%v: url = %q, want path part %q", tc.value, req.url, tc.wantPathPart)
		}
		if req.headers["X-Page-Size"] != tc.wantHeader {
			t.Errorf("%v: header = %q, want %q", tc.value, req.headers["X-Page-Size"], tc.wantHeader)
		}
		if req.cookies["page_size"] != tc.wantHeader {
			t.Errorf("%v: cookie = %q, want %q", tc.value, req.cookies["page_size"], tc.wantHeader)
		}
	}
}

func TestPrepareRequestOmitsNoneHeaderAndCookie(t *testing.T) {
	tool := testTool(sampleEndpoint, []*apiParameter{
		{originalName: "X-Page-Size", pyName: "x_page_size", location: "header"},
		{originalName: "page_size", pyName: "page_size", location: "cookie"},
	}, nil)
	req, err := tool.prepareRequest(map[string]any{"x_page_size": nil, "page_size": nil})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := req.headers["X-Page-Size"]; ok {
		t.Error("nil header should be omitted")
	}
	if _, ok := req.cookies["page_size"]; ok {
		t.Error("nil cookie should be omitted")
	}
}

func TestPrepareRequestUnknownParameter(t *testing.T) {
	tool := testTool(sampleEndpoint, []*apiParameter{
		{originalName: "known_param", pyName: "known_param", location: "query"},
	}, nil)
	req, err := tool.prepareRequest(map[string]any{"known_param": "value", "unknown_param": "unknown"})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := req.query["unknown_param"]; ok {
		t.Error("unknown parameter should be ignored")
	}
}

func TestPrepareRequestBaseURLHandling(t *testing.T) {
	noBase := testTool(Endpoint{BaseURL: "", Path: "/no_base", Method: "get"}, nil, nil)
	req, err := noBase.prepareRequest(map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if req.url != "/no_base" {
		t.Errorf("url = %q, want /no_base", req.url)
	}

	trailing := testTool(Endpoint{BaseURL: "https://example.com/", Path: "/trailing", Method: "get"}, nil, nil)
	req, err = trailing.prepareRequest(map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if req.url != "https://example.com/trailing" {
		t.Errorf("url = %q, want the trailing slash removed", req.url)
	}
}

func TestPrepareRequestMultipleMimeTypes(t *testing.T) {
	// The first media type of the request body is used.
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "test_op",
		Endpoint:   sampleEndpoint,
		Operation: map[string]any{
			"operationId": "test_op",
			"requestBody": map[string]any{"content": map[string]any{
				"application/json": map[string]any{"schema": map[string]any{"type": "string"}},
				"text/plain":       map[string]any{"schema": map[string]any{"type": "string"}},
			}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if tool.body.mediaType != "application/json" {
		t.Errorf("media type = %q, want application/json (first)", tool.body.mediaType)
	}
}

func TestPrepareRequestEmbeddedQueryParams(t *testing.T) {
	tool := testTool(Endpoint{
		BaseURL: "https://integrations.googleapis.com",
		Path:    "/v2/projects/p/integrations/Flow:execute?triggerId=api_trigger/Flow#POST_files",
		Method:  "post",
	}, nil, nil)
	req, err := tool.prepareRequest(map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if got := req.query.Get("triggerId"); got != "api_trigger/Flow" {
		t.Errorf("triggerId = %q", got)
	}
	if req.url != "https://integrations.googleapis.com/v2/projects/p/integrations/Flow:execute" {
		t.Errorf("url = %q, want query and fragment stripped", req.url)
	}
	if _, ok := req.query["POST_files"]; ok {
		t.Errorf("query = %v, want no POST_files from the fragment label", req.query)
	}
}

func TestPrepareRequestEmbeddedAndExplicitQueryParams(t *testing.T) {
	tool := testTool(Endpoint{BaseURL: "https://example.com", Path: "/api?embedded_key=embedded_val", Method: "get"},
		[]*apiParameter{{originalName: "explicit_key", pyName: "explicit_key", location: "query"}}, nil)
	req, err := tool.prepareRequest(map[string]any{"explicit_key": "explicit_val"})
	if err != nil {
		t.Fatal(err)
	}
	if req.query.Get("embedded_key") != "embedded_val" || req.query.Get("explicit_key") != "explicit_val" {
		t.Errorf("query = %v, want both keys", req.query)
	}
}

func TestPrepareRequestExplicitQueryParamPrecedence(t *testing.T) {
	tool := testTool(Endpoint{BaseURL: "https://example.com", Path: "/api?key=embedded", Method: "get"},
		[]*apiParameter{{originalName: "key", pyName: "key", location: "query"}}, nil)
	req, err := tool.prepareRequest(map[string]any{"key": "explicit"})
	if err != nil {
		t.Fatal(err)
	}
	if got := req.query.Get("key"); got != "explicit" {
		t.Errorf("key = %q, want explicit (explicit wins over embedded)", got)
	}
}

func TestPrepareRequestStripsFragmentOnly(t *testing.T) {
	tool := testTool(Endpoint{BaseURL: "https://example.com", Path: "/api#fragment", Method: "get"}, nil, nil)
	req, err := tool.prepareRequest(map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if req.url != "https://example.com/api" {
		t.Errorf("url = %q, want fragment stripped", req.url)
	}
	if len(req.query) != 0 {
		t.Errorf("query = %v, want empty", req.query)
	}
}

func TestPrepareRequestEmbeddedBlankKeys(t *testing.T) {
	tests := []struct {
		path string
		want url.Values
	}{
		// A fragment's blank keys are dropped, as adk-python's parse_qs does.
		{"/api#fragment", url.Values{}},
		{"/api#a&b=", url.Values{}},
		{"/api#x=1", url.Values{"x": {"1"}}},
		{"/api#a&x=1", url.Values{"x": {"1"}}},
		{"/api?a#a", url.Values{"a": {""}}},
		// The query string's blank keys are kept, unlike adk-python.
		{"/api?flag", url.Values{"flag": {""}}},
		{"/api?a=&b=1", url.Values{"a": {""}, "b": {"1"}}},
	}
	for _, tc := range tests {
		tool := testTool(Endpoint{BaseURL: "https://example.com", Path: tc.path, Method: "get"}, nil, nil)
		req, err := tool.prepareRequest(map[string]any{})
		if err != nil {
			t.Fatalf("%s: %v", tc.path, err)
		}
		if req.url != "https://example.com/api" {
			t.Errorf("%s: url = %q, want query and fragment stripped", tc.path, req.url)
		}
		if got := req.query.Encode(); got != tc.want.Encode() {
			t.Errorf("%s: query = %q, want %q", tc.path, got, tc.want.Encode())
		}
	}
}
