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
