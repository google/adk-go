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
	"fmt"
	"io"
	"maps"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// orderedMap is a JSON object that remembers the order of its keys: document
// order for a specification given as text, sorted order for one given as a Go
// map. The order decides tool order, request-body property order, the first
// media type, the first security scheme and where $ref cycles are cut.
type orderedMap struct {
	keys   []string
	values map[string]any
	// nonStringKeys holds the keys that came from YAML scalars that are not
	// strings (200:, 1:, true:), kept as their source text. It is nil for JSON
	// text and Go maps.
	nonStringKeys map[string]bool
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

// setFrom sets key to v and carries over whether src holds key as a
// non-string YAML key.
func (m *orderedMap) setFrom(src *orderedMap, key string, v any) {
	m.set(key, v)
	if src.nonStringKeys[key] {
		if m.nonStringKeys == nil {
			m.nonStringKeys = map[string]bool{}
		}
		m.nonStringKeys[key] = true
	}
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

// decodeOrderedJSON decodes JSON text, keeping the key order of every object.
// A key that appears twice keeps its first position and its last value.
func decodeOrderedJSON(text string) (any, error) {
	dec := json.NewDecoder(strings.NewReader(text))
	dec.UseNumber()
	v, err := readJSONValue(dec)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidSpec, err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("%w: unexpected data after the JSON value", ErrInvalidSpec)
	}
	return v, nil
}

func readJSONValue(dec *json.Decoder) (any, error) {
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	delim, ok := tok.(json.Delim)
	if !ok {
		return tok, nil
	}
	switch delim {
	case '{':
		m := newOrderedMap()
		for dec.More() {
			keyTok, err := dec.Token()
			if err != nil {
				return nil, err
			}
			key, ok := keyTok.(string)
			if !ok {
				return nil, fmt.Errorf("object key is %T, want a string", keyTok)
			}
			v, err := readJSONValue(dec)
			if err != nil {
				return nil, err
			}
			m.set(key, v)
		}
		if _, err := dec.Token(); err != nil {
			return nil, err
		}
		return m, nil
	case '[':
		list := []any{}
		for dec.More() {
			v, err := readJSONValue(dec)
			if err != nil {
				return nil, err
			}
			list = append(list, v)
		}
		if _, err := dec.Token(); err != nil {
			return nil, err
		}
		return list, nil
	}
	return nil, fmt.Errorf("unexpected JSON delimiter %q", delim)
}

// decodeOrderedYAML decodes one YAML document, keeping the key order of every
// mapping and expanding merge keys. Empty text decodes to nil. A timestamp
// decodes to a yamlTimestamp, and .inf and .nan to nil. A mapping key that is
// a scalar but not a string is kept under its source text and recorded in
// nonStringKeys: decoding accepts such keys, and only the Operation model's
// typed mappings reject them (validateOperationModel).
func decodeOrderedYAML(text string) (any, error) {
	dec := yaml.NewDecoder(strings.NewReader(text))
	var doc yaml.Node
	if err := dec.Decode(&doc); err != nil {
		if errors.Is(err, io.EOF) {
			return nil, nil
		}
		return nil, fmt.Errorf("%w: %w", ErrInvalidSpec, err)
	}
	var next yaml.Node
	if err := dec.Decode(&next); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("%w: the YAML text holds more than one document", ErrInvalidSpec)
	}
	v, err := fromYAMLNode(&doc, map[*yaml.Node]bool{})
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidSpec, err)
	}
	return v, nil
}

// fromYAMLNode converts n to a JSON value. expanding holds the alias targets
// being converted, so that a recursive alias is an error rather than an
// endless loop.
func fromYAMLNode(n *yaml.Node, expanding map[*yaml.Node]bool) (any, error) {
	n, release, err := followAlias(n, expanding)
	if err != nil {
		return nil, err
	}
	defer release()
	switch n.Kind {
	case yaml.DocumentNode:
		if len(n.Content) == 0 {
			return nil, nil
		}
		return fromYAMLNode(n.Content[0], expanding)
	case yaml.MappingNode:
		pairs, err := mappingPairs(n, expanding)
		if err != nil {
			return nil, err
		}
		m := newOrderedMap()
		for _, p := range pairs {
			keyNode, release, err := followAlias(p[0], expanding)
			if err != nil {
				return nil, err
			}
			release()
			if keyNode.Kind != yaml.ScalarNode {
				return nil, fmt.Errorf("line %d: a mapping key must be a scalar", keyNode.Line)
			}
			v, err := fromYAMLNode(p[1], expanding)
			if err != nil {
				return nil, err
			}
			m.set(keyNode.Value, v)
			if keyNode.ShortTag() != "!!str" {
				if m.nonStringKeys == nil {
					m.nonStringKeys = map[string]bool{}
				}
				m.nonStringKeys[keyNode.Value] = true
			}
		}
		return m, nil
	case yaml.SequenceNode:
		list := make([]any, 0, len(n.Content))
		for _, c := range n.Content {
			v, err := fromYAMLNode(c, expanding)
			if err != nil {
				return nil, err
			}
			list = append(list, v)
		}
		return list, nil
	case yaml.ScalarNode:
		plain := n.Style == 0
		if plain || n.ShortTag() == "!!timestamp" {
			ts, ok, err := parseYAMLTimestamp(n.Value, plain)
			if err != nil {
				return nil, fmt.Errorf("line %d: %w", n.Line, err)
			}
			if ok {
				return ts, nil
			}
		}
		if n.ShortTag() == "!!timestamp" {
			// A tagged timestamp that does not match the grammar stays a string.
			return n.Value, nil
		}
		var v any
		if err := n.Decode(&v); err != nil {
			return nil, fmt.Errorf("line %d: %w", n.Line, err)
		}
		return jsonNumber(v), nil
	}
	return nil, fmt.Errorf("line %d: unsupported YAML node", n.Line)
}

// followAlias returns the node n stands for, following aliases, and a
// function that ends the expansion of the alias targets it marked.
func followAlias(n *yaml.Node, expanding map[*yaml.Node]bool) (*yaml.Node, func(), error) {
	var marked []*yaml.Node
	release := func() {
		for _, a := range marked {
			delete(expanding, a)
		}
	}
	for n.Kind == yaml.AliasNode {
		if expanding[n.Alias] {
			release()
			return nil, nil, fmt.Errorf("line %d: recursive YAML alias", n.Line)
		}
		expanding[n.Alias] = true
		marked = append(marked, n.Alias)
		n = n.Alias
	}
	return n, release, nil
}

// mappingPairs returns the key and value nodes of mapping n with merge keys
// ("<<") expanded: the merged pairs come before n's own pairs, so an own key
// wins and keeps the merged key's position.
func mappingPairs(n *yaml.Node, expanding map[*yaml.Node]bool) ([][2]*yaml.Node, error) {
	var merged, own [][2]*yaml.Node
	for i := 0; i+1 < len(n.Content); i += 2 {
		k, v := n.Content[i], n.Content[i+1]
		if k.Kind != yaml.ScalarNode || k.ShortTag() != "!!merge" {
			own = append(own, [2]*yaml.Node{k, v})
			continue
		}
		pairs, err := mergePairs(v, expanding)
		if err != nil {
			return nil, err
		}
		merged = append(merged, pairs...)
	}
	return append(merged, own...), nil
}

// mergePairs returns the pairs the value of a merge key contributes: those
// of a mapping, or of a sequence of mappings taken from the last to the
// first, so that an earlier mapping wins.
func mergePairs(v *yaml.Node, expanding map[*yaml.Node]bool) ([][2]*yaml.Node, error) {
	v, release, err := followAlias(v, expanding)
	if err != nil {
		return nil, err
	}
	defer release()
	switch v.Kind {
	case yaml.MappingNode:
		return mappingPairs(v, expanding)
	case yaml.SequenceNode:
		var out [][2]*yaml.Node
		for _, c := range slices.Backward(v.Content) {
			sub, releaseSub, err := followAlias(c, expanding)
			if err != nil {
				return nil, err
			}
			if sub.Kind != yaml.MappingNode {
				releaseSub()
				return nil, fmt.Errorf("line %d: a merge key needs mappings", sub.Line)
			}
			pairs, err := mappingPairs(sub, expanding)
			releaseSub()
			if err != nil {
				return nil, err
			}
			out = append(out, pairs...)
		}
		return out, nil
	}
	return nil, fmt.Errorf("line %d: a merge key needs a mapping or a sequence of mappings", v.Line)
}

// yamlTimestamp is a YAML timestamp, held as ISO 8601 text: YYYY-MM-DD for a
// date; YYYY-MM-DDTHH:MM:SS for a datetime, followed by a six-digit fraction
// when it is not zero and by "Z" or ±HH:MM when the timestamp has a zone. It
// is not a string, so the string fields of an operation reject it.
type yamlTimestamp string

// pyYAMLTimestamp is the timestamp grammar: a date, then optionally a time
// after "T", "t" or blanks, with an optional fraction and an optional zone,
// "Z" or ±H[H][:MM], after optional blanks. A plain scalar of date only needs
// two-digit month and day.
var pyYAMLTimestamp = regexp.MustCompile(`^([0-9]{4})-([0-9]{1,2})-([0-9]{1,2})` +
	`(?:(?:[Tt]|[ \t]+)([0-9]{1,2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]*))?` +
	`(?:[ \t]*(Z|([-+])([0-9]{1,2})(?::([0-9]{2}))?))?)?$`)

// parseYAMLTimestamp returns the timestamp text holds, in the form of
// yamlTimestamp, and false when text is not a timestamp. plain says the text
// is an untagged plain scalar. A timestamp of a day or time that does not
// exist is an error.
func parseYAMLTimestamp(text string, plain bool) (yamlTimestamp, bool, error) {
	m := pyYAMLTimestamp.FindStringSubmatch(text)
	if m == nil {
		return "", false, nil
	}
	year, month, day, hourText := m[1], m[2], m[3], m[4]
	if plain && hourText == "" && (len(month) != 2 || len(day) != 2) {
		return "", false, nil
	}
	num := func(s string) int {
		n, _ := strconv.Atoi(s)
		return n
	}
	y, mo, d, h, mi, sec := num(year), num(month), num(day), num(hourText), num(m[5]), num(m[6])
	t := time.Date(y, time.Month(mo), d, h, mi, sec, 0, time.UTC)
	if y < 1 || t.Year() != y || int(t.Month()) != mo || t.Day() != d || t.Hour() != h || t.Minute() != mi || t.Second() != sec {
		return "", false, fmt.Errorf("invalid timestamp %q", text)
	}
	if hourText == "" {
		return yamlTimestamp(t.Format(time.DateOnly)), true, nil
	}
	out := t.Format("2006-01-02T15:04:05")
	if frac := (m[7] + "000000")[:6]; frac != "000000" {
		out += "." + frac
	}
	switch {
	case m[9] != "":
		offset := num(m[10])*60 + num(m[11])
		if offset >= 24*60 {
			return "", false, fmt.Errorf("invalid timestamp %q", text)
		}
		if offset == 0 {
			out += "Z"
		} else {
			out += fmt.Sprintf("%s%02d:%02d", m[9], offset/60, offset%60)
		}
	case m[8] == "Z":
		out += "Z"
	}
	return yamlTimestamp(out), true, nil
}

// jsonNumber turns the integer types the YAML decoder produces into
// json.Number so 64-bit integers above 2^53 are preserved without rounding,
// and turns an infinite or NaN float into nil, which encodes as JSON null.
func jsonNumber(v any) any {
	switch n := v.(type) {
	case int:
		return json.Number(strconv.Itoa(n))
	case int64:
		return json.Number(strconv.FormatInt(n, 10))
	case uint64:
		return json.Number(strconv.FormatUint(n, 10))
	case float64:
		if math.IsInf(n, 0) || math.IsNaN(n) {
			return nil
		}
	}
	return v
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
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var plain map[string]any
	if err := dec.Decode(&plain); err != nil {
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
	case yamlTimestamp:
		return string(v)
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
			out.setFrom(v, k, cloneValue(v.values[k]))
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
	// other operation objects that hold any value, whose content dropNulls
	// copies unchanged.
	anySchemaKeys = map[string]bool{"default": true, "const": true, "enum": true, "example": true, "examples": true}
	anyModelKeys  = map[string]bool{"example": true, "value": true}
)

// dropNulls returns a copy of a plain operation without null-valued keys.
// Null elements of arrays, and the content of the fields in anySchemaKeys and
// anyModelKeys and of extension (x-) keys, are kept.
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
