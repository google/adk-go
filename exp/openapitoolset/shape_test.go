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
	"encoding/base64"
	"errors"
	"fmt"
	"strings"
	"testing"
)

// refDiamondSpec returns a YAML spec with a 14-level diamond of $refs into
// untyped data at base, held under holder: unchecked, kin-openapi decodes it
// 2^14 times, which takes about a second.
func refDiamondSpec(holder, base string) []byte {
	var b strings.Builder
	b.WriteString("openapi: 3.0.3\ninfo: {title: t, version: \"1\"}\npaths: {}\ncomponents:\n  schemas:\n    S: {$ref: '" + base + "/l0'}\n" + holder + "\n")
	for i := range 14 {
		fmt.Fprintf(&b, "        l%d: {type: object, properties: {a: {$ref: '%s/l%d'}, b: {$ref: '%s/l%d'}}}\n", i, base, i+1, base, i+1)
	}
	b.WriteString("        l14: {type: string}\n")
	return []byte(b.String())
}

func TestNewRejectsRefOutsideComponent(t *testing.T) {
	for _, tc := range []struct {
		name string
		spec []byte
	}{
		{name: "into an extension", spec: refDiamondSpec("x-d:", "#/x-d")},
		{name: "into an example", spec: refDiamondSpec("    X:\n      type: object\n      example:", "#/components/schemas/X/example")},
		{name: "into a default", spec: refDiamondSpec("    X:\n      type: object\n      default:", "#/components/schemas/X/default")},
		{name: "into a component, JSON", spec: []byte(`{"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": {},
  "components": {"schemas": {"Pet": {"type": "object", "properties": {"name": {"type": "string"}}},
    "Name": {"$ref": "#/components/schemas/Pet/properties/name"}}}}`)},
		// kin-openapi keeps components.pathItems as untyped extension data.
		{name: "into pathItems", spec: refDiamondSpec("  pathItems:", "#/components/pathItems")},
		// url.Parse decodes %2F before the fragment is split, so
		// #/components/schemas/X%2Fexample%2Fl0 reaches into X's example
		// while looking like one component name.
		{name: "percent-encoded slash", spec: []byte(strings.ReplaceAll(
			string(refDiamondSpec("    X:\n      type: object\n      example:", "#/components/schemas/X%2Fexample")),
			"%2Fexample/l", "%2Fexample%2Fl"))},
		{name: "YAML key alias", spec: aliasKeyDiamondSpec()},
		// A number float64 cannot hold must not end the scan.
		{name: "after 1e400", spec: jsonDiamondSpec(`"x-big": 1e400, `, "$ref")},
		// kin-openapi built with Go 1.26 matches $ref without regard to case.
		{name: "$REF in JSON", spec: jsonDiamondSpec("", "$REF")},
		{name: "$REF in YAML", spec: []byte("openapi: 3.0.3\ninfo: {title: t, version: \"1\"}\npaths: {}\ncomponents:\n  schemas:\n    S: {$REF: '#/x-d/l0'}\nx-d: {l0: {type: string}}\n")},
		// kin-openapi takes an alias key's anchor name as the key when the
		// alias stands for a mapping.
		{name: "YAML key alias of a mapping anchored $ref", spec: yamlDiamondSpec("x-k: &$ref {a: b}\n", func(to string) string { return "*$ref : '" + to + "'" })},
		// The decoder reads a !!binary scalar as its base64-decoded text.
		{name: "YAML !!binary value", spec: yamlDiamondSpec("", func(to string) string {
			return "$ref: !!binary " + base64.StdEncoding.EncodeToString([]byte(to))
		})},
		{name: "YAML !!binary key", spec: yamlDiamondSpec("", func(to string) string {
			return "!!binary " + base64.StdEncoding.EncodeToString([]byte("$ref")) + " : '" + to + "'"
		})},
		{name: "into paths", spec: []byte("openapi: 3.0.3\ninfo: {title: t, version: \"1\"}\npaths:\n  /a:\n    get:\n      operationId: a\n      parameters: [{name: q, in: query, schema: {type: string}}]\n      responses: {\"200\": {description: ok}}\n  /b:\n    get:\n      operationId: b\n      parameters: [{$ref: '#/paths/~1a/get/parameters/0'}]\n      responses: {\"200\": {description: ok}}\n")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := New(Config{Spec: tc.spec, HTTPClient: testClient})
			if !errors.Is(err, errRefTarget) {
				t.Fatalf("New error = %v, want errRefTarget", err)
			}
		})
	}
}

// aliasKeyDiamondSpec returns refDiamondSpec's extension diamond with every
// $ref key written as an alias of "$ref".
func aliasKeyDiamondSpec() []byte {
	var b strings.Builder
	b.WriteString("openapi: 3.0.3\ninfo: {title: t, version: \"1\"}\nx-k: &k '$ref'\npaths: {}\ncomponents:\n  schemas:\n    S: {*k : '#/x-d/l0'}\nx-d:\n")
	for i := range 14 {
		fmt.Fprintf(&b, "  l%d: {type: object, properties: {a: {*k : '#/x-d/l%d'}, b: {*k : '#/x-d/l%d'}}}\n", i, i+1, i+1)
	}
	b.WriteString("  l14: {type: string}\n")
	return []byte(b.String())
}

// yamlDiamondSpec returns a YAML spec with a 14-level diamond under the
// extension x-d, each reference written by ref, and extra written before
// paths.
func yamlDiamondSpec(extra string, ref func(to string) string) []byte {
	var b strings.Builder
	b.WriteString("openapi: 3.0.3\ninfo: {title: t, version: \"1\"}\n" + extra + "paths: {}\ncomponents:\n  schemas:\n    S: {" + ref("#/x-d/l0") + "}\nx-d:\n")
	for i := range 14 {
		next := fmt.Sprintf("#/x-d/l%d", i+1)
		fmt.Fprintf(&b, "  l%d: {type: object, properties: {a: {%s}, b: {%s}}}\n", i, ref(next), ref(next))
	}
	b.WriteString("  l14: {type: string}\n")
	return []byte(b.String())
}

// jsonDiamondSpec returns a JSON spec with refDiamondSpec's extension
// diamond, its $refs written with key, and prefix written first among the
// top-level members.
func jsonDiamondSpec(prefix, key string) []byte {
	var levels []string
	for i := range 14 {
		levels = append(levels, fmt.Sprintf(`"l%d": {"type": "object", "properties": {"a": {%q: "#/x-d/l%d"}, "b": {%q: "#/x-d/l%d"}}}`, i, key, i+1, key, i+1))
	}
	levels = append(levels, `"l14": {"type": "string"}`)
	return []byte(`{` + prefix + `"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": {},
  "components": {"schemas": {"S": {` + fmt.Sprintf("%q", key) + `: "#/x-d/l0"}}}, "x-d": {` + strings.Join(levels, ", ") + `}}`)
}

func TestNewAcceptsEscapedComponentName(t *testing.T) {
	// ~1 is an escaped "/" inside one name, which kin-openapi unescapes
	// after splitting the fragment, so this names the component "a/b".
	spec := []byte(`{"openapi": "3.0.3", "info": {"title": "t", "version": "1"},
  "paths": {"/x": {"post": {"operationId": "x",
    "requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/a~1b"}}}},
    "responses": {"200": {"description": "ok"}}}}},
  "components": {"schemas": {"a/b": {"type": "object", "properties": {"name": {"type": "string"}}}}}}`)
	if _, err := New(Config{Spec: spec, HTTPClient: testClient}); err != nil {
		t.Errorf("New error = %v, want nil", err)
	}
}

// nestedSpec returns a spec whose schema N nests depth levels of $refs with
// sibling properties in YAML, or of arrays in JSON with a U+0085, which sends
// kin-openapi down its slower decoding path: shapes its decoding is quadratic
// in.
func nestedSpec(depth int, json bool) []byte {
	if json {
		s := `{"type": "string", "description": "\u0085"}`
		for range depth {
			s = `{"type": "array", "items": ` + s + `}`
		}
		return []byte(`{"openapi": "3.1.0", "info": {"title": "t", "version": "1"}, "paths": {}, "components": {"schemas": {"N": ` + s + `}}}`)
	}
	s := "{type: string}"
	for range depth {
		s = "{$ref: '#/components/schemas/T', properties: {a: " + s + "}}"
	}
	return []byte("openapi: 3.1.0\ninfo: {title: t, version: \"1\"}\npaths: {}\ncomponents:\n  schemas:\n    T: {type: object}\n    N: " + s + "\n")
}

func TestNewRejectsDeepNesting(t *testing.T) {
	aliased := []byte("openapi: 3.0.3\ninfo: {title: t, version: \"1\"}\npaths: {}\nx-deep: &d " + strings.Repeat("[", 40) + strings.Repeat("]", 40) +
		"\ncomponents:\n  schemas:\n    N: {type: object, x-a: {b: {c: " + strings.Repeat("[", 30) + "*d" + strings.Repeat("]", 30) + "}}}\n")
	for _, tc := range []struct {
		name string
		spec []byte
	}{
		{name: "YAML", spec: nestedSpec(100, false)},
		{name: "JSON with U+0085", spec: nestedSpec(100, true)},
		{name: "through an alias", spec: aliased},
		{name: "JSON after 1e400", spec: []byte(strings.Replace(string(nestedSpec(100, true)), `{"openapi"`, `{"x-big": 1e400, "openapi"`, 1))},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := New(Config{Spec: tc.spec, HTTPClient: testClient})
			if !errors.Is(err, errSpecTooDeep) || !errors.Is(err, errSpecTooLarge) {
				t.Fatalf("New error = %v, want errSpecTooDeep", err)
			}
		})
	}
	// The document, components, schemas and the innermost schema take 4
	// levels; each nesting level takes 2 maps in YAML ($ref and properties)
	// and 1 in JSON. So 30 and 60 levels reach the limit exactly, and one more
	// passes it.
	for _, tc := range []struct {
		json  bool
		depth int
		ok    bool
	}{
		{false, (maxDepth - 4) / 2, true},
		{false, (maxDepth-4)/2 + 1, false},
		{true, maxDepth - 4, true},
		{true, maxDepth - 3, false},
	} {
		_, err := New(Config{Spec: nestedSpec(tc.depth, tc.json), HTTPClient: testClient})
		if (err == nil) != tc.ok || (err != nil && !errors.Is(err, errSpecTooDeep)) {
			t.Errorf("New(nested %d, JSON %v) error = %v, want ok %v", tc.depth, tc.json, err, tc.ok)
		}
	}
}
