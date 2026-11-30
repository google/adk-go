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
	"fmt"
	"maps"
	"slices"
	"strings"
)

// orderedMap is a JSON object that remembers the order of its keys. An
// operation given as a Go map holds its keys in sorted order. The order
// decides request-body property order and the first media type.
type orderedMap struct {
	keys   []string
	values map[string]any
}

func newOrderedMap() *orderedMap {
	return &orderedMap{values: map[string]any{}}
}

// get returns the value of key. It may be called on a nil map.
func (m *orderedMap) get(key string) (any, bool) {
	if m == nil {
		return nil, false
	}
	v, ok := m.values[key]
	return v, ok
}

// set sets the value of key, keeping the position of a key already present.
func (m *orderedMap) set(key string, v any) {
	if _, ok := m.values[key]; !ok {
		m.keys = append(m.keys, key)
	}
	m.values[key] = v
}

func (m *orderedMap) len() int {
	if m == nil {
		return 0
	}
	return len(m.keys)
}

// getString returns the value of key when it is a string.
func (m *orderedMap) getString(key string) (string, bool) {
	v, _ := m.get(key)
	s, ok := v.(string)
	return s, ok
}

// getMap returns the value of key when it is an object.
func (m *orderedMap) getMap(key string) (*orderedMap, bool) {
	v, _ := m.get(key)
	om, ok := v.(*orderedMap)
	return om, ok
}

// keysOrNil returns the keys of m, or nil when m is nil.
func (m *orderedMap) keysOrNil() []string {
	if m == nil {
		return nil
	}
	return m.keys
}

// normalizeFromGoMap turns a caller's map into an internal value tree through
// a JSON round trip, so typed Go collections ([]string, []map[string]any) and
// integers read like their JSON forms, and the caller's data is never shared.
// Object keys are sorted. wrap is the sentinel returned errors wrap.
func normalizeFromGoMap(m map[string]any, wrap error) (*orderedMap, error) {
	data, err := json.Marshal(m)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", wrap, err)
	}
	var plain map[string]any
	if err := json.Unmarshal(data, &plain); err != nil {
		return nil, fmt.Errorf("%w: %w", wrap, err)
	}
	return fromPlainValue(plain).(*orderedMap), nil
}

// fromPlainValue converts a JSON value tree of map[string]any and []any into
// one of *orderedMap and []any, with object keys in sorted order.
func fromPlainValue(v any) any {
	switch v := v.(type) {
	case map[string]any:
		m := newOrderedMap()
		for _, k := range slices.Sorted(maps.Keys(v)) {
			m.set(k, fromPlainValue(v[k]))
		}
		return m
	case []any:
		out := make([]any, len(v))
		for i, e := range v {
			out[i] = fromPlainValue(e)
		}
		return out
	}
	return v
}

// toPlainValue converts an internal value tree into a new tree of
// map[string]any, []any and JSON scalars.
func toPlainValue(v any) any {
	switch v := v.(type) {
	case *orderedMap:
		out := make(map[string]any, len(v.keys))
		for _, k := range v.keys {
			out[k] = toPlainValue(v.values[k])
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(v))
		for k, e := range v {
			out[k] = toPlainValue(e)
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, e := range v {
			out[i] = toPlainValue(e)
		}
		return out
	case []string:
		return slices.Clone(v)
	}
	return v
}

// cloneValue returns a deep copy of an internal value tree.
func cloneValue(v any) any {
	switch v := v.(type) {
	case *orderedMap:
		out := newOrderedMap()
		for _, k := range v.keys {
			out.set(k, cloneValue(v.values[k]))
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, e := range v {
			out[i] = cloneValue(e)
		}
		return out
	}
	return v
}

// toDeclarationValue converts a schema into the plain form a function
// declaration carries, leaving out every object entry whose value is null at
// any depth. Null elements of arrays stay.
func toDeclarationValue(v any) any {
	switch v := v.(type) {
	case *orderedMap:
		out := make(map[string]any, len(v.keys))
		for _, k := range v.keys {
			if e := v.values[k]; e != nil {
				out[k] = toDeclarationValue(e)
			}
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, e := range v {
			out[i] = toDeclarationValue(e)
		}
		return out
	}
	return v
}

// nullContext says what an object being walked by dropNulls is.
type nullContext int

const (
	nullContextModel     nullContext = iota // an OpenAPI model object other than a schema
	nullContextSchema                       // a schema
	nullContextSchemaMap                    // a map from names to schemas
)

var (
	// subSchemaKeys are the schema keywords whose value is a schema or an
	// array of schemas.
	subSchemaKeys = map[string]bool{
		"items": true, "additionalProperties": true, "not": true, "if": true, "then": true,
		"else": true, "contains": true, "propertyNames": true, "unevaluatedItems": true,
		"unevaluatedProperties": true, "contentSchema": true, "allOf": true, "anyOf": true,
		"oneOf": true, "prefixItems": true,
	}
	// schemaMapKeys are the schema keywords whose value maps names to schemas.
	schemaMapKeys = map[string]bool{
		"properties": true, "patternProperties": true, "$defs": true, "dependentSchemas": true,
	}
	// anySchemaKeys and anyModelKeys are the fields of a schema and of the
	// other OpenAPI objects that hold arbitrary JSON values, which dropNulls
	// copies unchanged.
	anySchemaKeys = map[string]bool{"default": true, "const": true, "enum": true, "example": true, "examples": true}
	anyModelKeys  = map[string]bool{"example": true, "value": true}
)

// dropNulls returns a copy of a plain operation without null-valued keys.
// Null elements of arrays, the content of fields that hold arbitrary JSON
// values, and the content of extension (x-) keys are kept.
func dropNulls(v any) any {
	return dropNullsIn(v, nullContextModel)
}

func dropNullsIn(v any, c nullContext) any {
	switch v := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(v))
		for k, e := range v {
			if e == nil {
				continue
			}
			if keptWhole(k, c) {
				out[k] = e
				continue
			}
			out[k] = dropNullsIn(e, childNullContext(k, c))
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, e := range v {
			out[i] = dropNullsIn(e, c)
		}
		return out
	}
	return v
}

func keptWhole(key string, c nullContext) bool {
	switch c {
	case nullContextSchema:
		return anySchemaKeys[key] || strings.HasPrefix(key, "x-")
	case nullContextModel:
		return anyModelKeys[key] || strings.HasPrefix(key, "x-")
	}
	return false
}

func childNullContext(key string, c nullContext) nullContext {
	switch c {
	case nullContextSchemaMap:
		return nullContextSchema
	case nullContextSchema:
		switch {
		case subSchemaKeys[key]:
			return nullContextSchema
		case schemaMapKeys[key]:
			return nullContextSchemaMap
		}
	case nullContextModel:
		if key == "schema" {
			return nullContextSchema
		}
	}
	return nullContextModel
}
