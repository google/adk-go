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
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/openapitoolset"
	"google.golang.org/adk/v2/tool/toolauth"
)

func TestRun_ExplodedObjectAdditionalPropertiesAndStyles(t *testing.T) {
	tests := []struct {
		name      string
		param     map[string]any
		args      map[string]any
		wantQuery string
	}{
		{
			name: "additionalProperties true keeps undeclared",
			param: map[string]any{
				"name": "filter", "in": "query",
				"schema": map[string]any{
					"type":                 "object",
					"properties":           map[string]any{"a": map[string]any{"type": "integer"}},
					"additionalProperties": true,
				},
			},
			args:      map[string]any{"filter": map[string]any{"a": 1, "extra": "x"}},
			wantQuery: "a=1&extra=x",
		},
		{
			name: "additionalProperties schema keeps undeclared",
			param: map[string]any{
				"name": "filter", "in": "query",
				"schema": map[string]any{
					"type":                 "object",
					"properties":           map[string]any{"a": map[string]any{"type": "integer"}},
					"additionalProperties": map[string]any{"type": "string"},
				},
			},
			args:      map[string]any{"filter": map[string]any{"a": 1, "extra": "x"}},
			wantQuery: "a=1&extra=x",
		},
		{
			name: "additionalProperties empty object keeps undeclared",
			param: map[string]any{
				"name": "filter", "in": "query",
				"schema": map[string]any{
					"type":                 "object",
					"properties":           map[string]any{"a": map[string]any{"type": "integer"}},
					"additionalProperties": map[string]any{},
				},
			},
			args:      map[string]any{"filter": map[string]any{"a": 1, "extra": "x"}},
			wantQuery: "a=1&extra=x",
		},
		{
			name: "additionalProperties false drops undeclared",
			param: map[string]any{
				"name": "filter", "in": "query",
				"schema": map[string]any{
					"type":                 "object",
					"properties":           map[string]any{"a": map[string]any{"type": "integer"}},
					"additionalProperties": false,
				},
			},
			args:      map[string]any{"filter": map[string]any{"a": 1, "extra": "x"}},
			wantQuery: "a=1",
		},
		{
			name: "additionalProperties null drops undeclared",
			param: map[string]any{
				"name": "filter", "in": "query",
				"schema": map[string]any{
					"type":                 "object",
					"properties":           map[string]any{"a": map[string]any{"type": "integer"}},
					"additionalProperties": nil,
				},
			},
			args:      map[string]any{"filter": map[string]any{"a": 1, "extra": "x"}},
			wantQuery: "a=1",
		},
		{
			name: "empty properties drops all keys",
			param: map[string]any{
				"name": "filter", "in": "query",
				"schema": map[string]any{
					"type":       "object",
					"properties": map[string]any{},
				},
			},
			args:      map[string]any{"filter": map[string]any{"a": 1}},
			wantQuery: "",
		},
		{
			name: "all-null exploded object omitted",
			param: map[string]any{
				"name": "filter", "in": "query",
				"schema": map[string]any{"type": "object"},
			},
			args:      map[string]any{"filter": map[string]any{"a": nil}},
			wantQuery: "",
		},
		{
			name: "empty exploded object omitted",
			param: map[string]any{
				"name": "filter", "in": "query",
				"schema": map[string]any{"type": "object"},
			},
			args:      map[string]any{"filter": map[string]any{}},
			wantQuery: "",
		},
		{
			name: "non-form style with explicit explode true spreads typed map",
			param: map[string]any{
				"name": "filter", "in": "query", "style": "spaceDelimited", "explode": true,
				"schema": map[string]any{"type": "object"},
			},
			args:      map[string]any{"filter": map[string]int{"b": 2, "a": 1}},
			wantQuery: "a=1&b=2",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{
				Name:                      "x",
				Endpoint:                  openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/items", Method: "get"},
				Operation:                 map[string]any{"parameters": []any{tc.param}},
				AllowPrivateNetworkAccess: true,
			})
			got, err := rt.Run(toolContext(t), tc.args)
			wantResult(t, got, err, okResult)
			if gotQuery := srv.only(t).rawQuery; gotQuery != tc.wantQuery {
				t.Errorf("rawQuery = %q, want %q", gotQuery, tc.wantQuery)
			}
		})
	}
}

func TestRun_SpreadQueryPrecedenceEdges(t *testing.T) {
	t.Run("apiKey query credential blocks spread override", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:     "x",
			Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/items", Method: "get"},
			Operation: map[string]any{
				"parameters": []any{
					map[string]any{"name": "filter", "in": "query", "schema": map[string]any{"type": "object"}},
				},
			},
			AuthScheme:                &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "query", Name: "api_key"},
			AuthCredential:            &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "real"},
			AllowPrivateNetworkAccess: true,
		})
		got, err := rt.Run(toolContext(t), map[string]any{"filter": map[string]any{"api_key": "spoof", "ok": "1"}})
		wantResult(t, got, err, okResult)
		if gotQuery := srv.only(t).rawQuery; gotQuery != "ok=1&api_key=real" {
			t.Errorf("rawQuery = %q, want %q", gotQuery, "ok=1&api_key=real")
		}
	})

	t.Run("fragment query param overrides spread key", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:     "x",
			Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/items#api-version=2024-01-01", Method: "get"},
			Operation: map[string]any{
				"parameters": []any{
					map[string]any{"name": "filter", "in": "query", "schema": map[string]any{"type": "object"}},
				},
			},
			AllowPrivateNetworkAccess: true,
		})
		got, err := rt.Run(toolContext(t), map[string]any{"filter": map[string]any{"api-version": "spoof", "ok": "1"}})
		wantResult(t, got, err, okResult)
		if gotQuery := srv.only(t).rawQuery; gotQuery != "api-version=2024-01-01&ok=1" {
			t.Errorf("rawQuery = %q, want %q", gotQuery, "api-version=2024-01-01&ok=1")
		}
	})

	t.Run("explicit declared param overrides earlier spread and path template", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:     "x",
			Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/items?limit=1", Method: "get"},
			Operation: map[string]any{
				"parameters": []any{
					map[string]any{"name": "filter", "in": "query", "schema": map[string]any{"type": "object"}},
					map[string]any{"name": "limit", "in": "query", "schema": map[string]any{"type": "integer"}},
				},
			},
			AllowPrivateNetworkAccess: true,
		})
		got, err := rt.Run(toolContext(t), map[string]any{"filter": map[string]any{"limit": 99}, "limit": 5})
		wantResult(t, got, err, okResult)
		if gotQuery := srv.only(t).rawQuery; gotQuery != "limit=5" {
			t.Errorf("rawQuery = %q, want %q", gotQuery, "limit=5")
		}
	})

	t.Run("deepObject obeys spread precedence", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:     "x",
			Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/items?filter[x]=pinned", Method: "get"},
			Operation: map[string]any{
				"parameters": []any{
					map[string]any{"name": "filter", "in": "query", "style": "deepObject", "schema": map[string]any{"type": "object"}},
					map[string]any{"name": "filter[secret]", "in": "query", "schema": map[string]any{"type": "string"}},
				},
			},
			AllowPrivateNetworkAccess: true,
		})
		got, err := rt.Run(toolContext(t), map[string]any{"filter": map[string]any{"secret": "spoof", "ok": "1", "x": "spoof"}})
		wantResult(t, got, err, okResult)
		if gotQuery := srv.only(t).rawQuery; gotQuery != "filter%5Bok%5D=1&filter%5Bx%5D=pinned" {
			t.Errorf("rawQuery = %q, want %q", gotQuery, "filter%5Bok%5D=1&filter%5Bx%5D=pinned")
		}
	})

	t.Run("exploded member matching originalName is non-spread", func(t *testing.T) {
		srv := newAPIServer(t, nil)
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:     "x",
			Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/items?match=old", Method: "get"},
			Operation: map[string]any{
				"parameters": []any{
					map[string]any{"name": "match", "in": "query", "schema": map[string]any{"type": "object"}},
				},
			},
			AllowPrivateNetworkAccess: true,
		})
		got, err := rt.Run(toolContext(t), map[string]any{"match": map[string]any{"match": "override"}})
		wantResult(t, got, err, okResult)
		if gotQuery := srv.only(t).rawQuery; gotQuery != "match=override" {
			t.Errorf("rawQuery = %q, want %q", gotQuery, "match=override")
		}
	})
}

func TestRun_DeepObjectAndNonExplodedObjectEdges(t *testing.T) {
	tests := []struct {
		name      string
		param     map[string]any
		args      map[string]any
		wantQuery string
	}{
		{
			name: "deepObject ignores explode false and properties allowlist",
			param: map[string]any{
				"name": "match", "in": "query", "style": "deepObject", "explode": false,
				"schema": map[string]any{
					"type":       "object",
					"properties": map[string]any{"a": map[string]any{"type": "string"}},
				},
			},
			args:      map[string]any{"match": map[string]any{"a": "1", "extra": "2", "n": nil}},
			wantQuery: "match%5Ba%5D=1&match%5Bextra%5D=2",
		},
		{
			name: "deepObject with explode true still uses bracketed keys",
			param: map[string]any{
				"name": "match", "in": "query", "style": "deepObject", "explode": true,
				"schema": map[string]any{"type": "object"},
			},
			args:      map[string]any{"match": map[string]any{"a": "1"}},
			wantQuery: "match%5Ba%5D=1",
		},
		{
			name: "deepObject all-nil omitted",
			param: map[string]any{
				"name": "match", "in": "query", "style": "deepObject",
				"schema": map[string]any{"type": "object"},
			},
			args:      map[string]any{"match": map[string]any{"n": nil}},
			wantQuery: "",
		},
		{
			name: "spaceDelimited object defaults to non-exploded comma join",
			param: map[string]any{
				"name": "match", "in": "query", "style": "spaceDelimited",
				"schema": map[string]any{"type": "object"},
			},
			args:      map[string]any{"match": map[string]any{"b": true, "a": 1, "c": nil}},
			wantQuery: "match=a%2C1%2Cb%2Ctrue",
		},
		{
			name: "pipeDelimited object defaults to non-exploded comma join",
			param: map[string]any{
				"name": "match", "in": "query", "style": "pipeDelimited",
				"schema": map[string]any{"type": "object"},
			},
			args:      map[string]any{"match": map[string]any{"b": true, "a": 1, "c": nil}},
			wantQuery: "match=a%2C1%2Cb%2Ctrue",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{
				Name:                      "x",
				Endpoint:                  openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/items", Method: "get"},
				Operation:                 map[string]any{"parameters": []any{tc.param}},
				AllowPrivateNetworkAccess: true,
			})
			got, err := rt.Run(toolContext(t), tc.args)
			wantResult(t, got, err, okResult)
			if gotQuery := srv.only(t).rawQuery; gotQuery != tc.wantQuery {
				t.Errorf("rawQuery = %q, want %q", gotQuery, tc.wantQuery)
			}
		})
	}
}

func TestRun_ArrayQuerySerializationEdges(t *testing.T) {
	tests := []struct {
		name      string
		param     map[string]any
		args      map[string]any
		wantQuery string
	}{
		{
			name: "form exploded all-null omitted",
			param: map[string]any{
				"name": "q", "in": "query", "style": "form",
				"schema": map[string]any{"type": "array"},
			},
			args:      map[string]any{"q": []any{nil}},
			wantQuery: "",
		},
		{
			name: "form exploded empty omitted",
			param: map[string]any{
				"name": "q", "in": "query",
				"schema": map[string]any{"type": "array"},
			},
			args:      map[string]any{"q": []any{}},
			wantQuery: "",
		},
		{
			name: "spaceDelimited defaults to explode false",
			param: map[string]any{
				"name": "q", "in": "query", "style": "spaceDelimited",
				"schema": map[string]any{"type": "array"},
			},
			args:      map[string]any{"q": []any{true, nil, 42}},
			wantQuery: "q=true+42",
		},
		{
			name: "pipeDelimited defaults to explode false",
			param: map[string]any{
				"name": "q", "in": "query", "style": "pipeDelimited",
				"schema": map[string]any{"type": "array"},
			},
			args:      map[string]any{"q": []any{"x", nil, "y"}},
			wantQuery: "q=x%7Cy",
		},
		{
			name: "pipeDelimited with explicit explode true repeats key",
			param: map[string]any{
				"name": "q", "in": "query", "style": "pipeDelimited", "explode": true,
				"schema": map[string]any{"type": "array"},
			},
			args:      map[string]any{"q": []any{"x", nil, "y"}},
			wantQuery: "q=x&q=y",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{
				Name:                      "x",
				Endpoint:                  openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/items", Method: "get"},
				Operation:                 map[string]any{"parameters": []any{tc.param}},
				AllowPrivateNetworkAccess: true,
			})
			got, err := rt.Run(toolContext(t), tc.args)
			wantResult(t, got, err, okResult)
			if gotQuery := srv.only(t).rawQuery; gotQuery != tc.wantQuery {
				t.Errorf("rawQuery = %q, want %q", gotQuery, tc.wantQuery)
			}
		})
	}
}

func TestNew_DisambiguationPrefixFilterAndWideRunes(t *testing.T) {
	t.Run("prefix and filter apply after disambiguation", func(t *testing.T) {
		spec := `
paths:
  /a:
    get: {operationId: getItem}
  /b:
    get: {operationId: get_item}
`
		ts := newToolset(t, openapitoolset.Config{
			SpecText:       spec,
			SpecType:       openapitoolset.SpecTypeYAML,
			ToolNamePrefix: "svc",
		})
		if diff := cmp.Diff([]string{"svc_get_item", "svc_get_item_2"}, toolNames(t, ts)); diff != "" {
			t.Errorf("Tools() names mismatch (-want +got):\n%s", diff)
		}
		if got := mustTool(t, ts, "get_item_2").Endpoint().Path; got != "/b" {
			t.Errorf("Tool(get_item_2).Endpoint().Path = %q, want /b", got)
		}

		filtered := newToolset(t, openapitoolset.Config{
			SpecText:       spec,
			SpecType:       openapitoolset.SpecTypeYAML,
			ToolNamePrefix: "svc",
			ToolFilter:     tool.StringPredicate([]string{"get_item_2"}),
		})
		if diff := cmp.Diff([]string{"svc_get_item_2"}, toolNames(t, filtered)); diff != "" {
			t.Errorf("filtered Tools() names mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("disambiguation skips later reserved suffix", func(t *testing.T) {
		spec := `
paths:
  /a:
    get: {operationId: getItem}
  /b:
    get: {operationId: get_item}
  /c:
    get: {operationId: get_item_2}
`
		ts := newToolset(t, openapitoolset.Config{SpecText: spec, SpecType: openapitoolset.SpecTypeYAML})
		if diff := cmp.Diff([]string{"get_item", "get_item_3", "get_item_2"}, toolNames(t, ts)); diff != "" {
			t.Errorf("Tools() names mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("11 colliding 60-char trailing-underscore tools narrow suffix width", func(t *testing.T) {
		base := strings.Repeat("a", 57) + "_bb"
		var b strings.Builder
		b.WriteString("paths:\n")
		for i := range 11 {
			fmt.Fprintf(&b, "  /p%d:\n    get: {operationId: %sc%d}\n", i, base, i)
		}
		ts := newToolset(t, openapitoolset.Config{
			SpecText: b.String(),
			SpecType: openapitoolset.SpecTypeYAML,
		})
		names := toolNames(t, ts)
		if len(names) != 11 {
			t.Fatalf("len(names) = %d, want 11", len(names))
		}
		for i, name := range names {
			if rc := utf8.RuneCountInString(name); rc > 60 {
				t.Errorf("names[%d] = %q has %d runes, want <= 60", i, name, rc)
			}
		}
		if !strings.HasSuffix(names[1], "__2") {
			t.Errorf("names[1] = %q, want suffix __2", names[1])
		}
		if !strings.HasSuffix(names[9], "_10") {
			t.Errorf("names[9] = %q, want suffix _10", names[9])
		}
		if !strings.HasSuffix(names[10], "_11") {
			t.Errorf("names[10] = %q, want suffix _11", names[10])
		}
	})

	t.Run("colliding multi-byte unicode names stay valid UTF-8 within 60 runes", func(t *testing.T) {
		wide := strings.Repeat("é", 65)
		rt := newTool(t, openapitoolset.ToolConfig{
			Name:      wide,
			Endpoint:  openapitoolset.Endpoint{BaseURL: "https://api.example.com", Path: "/a", Method: "get"},
			Operation: map[string]any{},
		})
		if !utf8.ValidString(rt.Name()) || utf8.RuneCountInString(rt.Name()) != 60 {
			t.Errorf("NewTool(wide).Name() = %q (valid=%v, runes=%d), want 60 valid UTF-8 runes", rt.Name(), utf8.ValidString(rt.Name()), utf8.RuneCountInString(rt.Name()))
		}

		opID := strings.Repeat("é", 65)
		ts, err := openapitoolset.New(openapitoolset.Config{
			SpecText: fmt.Sprintf(`{"paths":{"/a":{"get":{"operationId":%q}},"/b":{"get":{"operationId":%q}}}}`, opID, opID),
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		names := toolNames(t, ts)
		if len(names) != 2 {
			t.Fatalf("len(names) = %d, want 2", len(names))
		}
		for i, name := range names {
			if !utf8.ValidString(name) {
				t.Errorf("names[%d] is invalid UTF-8", i)
			}
			if rc := utf8.RuneCountInString(name); rc > 60 {
				t.Errorf("names[%d] rune count = %d, want <= 60", i, rc)
			}
		}
	})
}

func TestNewTool_PathParamRequiredAndNonPathOptional(t *testing.T) {
	rt := newTool(t, openapitoolset.ToolConfig{
		Name:     "op",
		Endpoint: openapitoolset.Endpoint{BaseURL: "https://example.com", Path: "/items/{id}/{sub}", Method: "get"},
		Operation: map[string]any{
			"parameters": []any{
				map[string]any{"name": "id", "in": "path", "schema": map[string]any{"type": "string"}},
				map[string]any{"name": "sub", "in": "path", "required": false, "schema": map[string]any{"type": "string"}},
				map[string]any{"name": "X-Trace", "in": "header", "schema": map[string]any{"type": "string"}},
				map[string]any{"name": "sid", "in": "cookie", "schema": map[string]any{"type": "string"}},
			},
		},
	})
	schema, _ := rt.Declaration().ParametersJsonSchema.(map[string]any)
	req, _ := schema["required"].([]string)
	if diff := cmp.Diff([]string{"id", "sub"}, req); diff != "" {
		t.Errorf("required mismatch (-want +got):\n%s", diff)
	}
}
