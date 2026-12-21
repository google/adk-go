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
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/getkin/kin-openapi/openapi3"
)

// orderedKeys returns the keys of m in the order they appear in the spec.
// kin-openapi holds objects as Go maps, so the order is read back from the
// position the loader recorded for each entry; adk-python works on dicts,
// whose order decides which tools come first, which parameter gets a dedupe
// suffix and which media type is used. Entries without a recorded position,
// such as those of a spec decoded without the loader, come out sorted by key.
func orderedKeys[V any](m map[string]V, origin func(V) *openapi3.Origin) []string {
	type keyPos struct {
		key       string
		line, col int
	}
	keys := make([]keyPos, 0, len(m))
	for k, v := range m {
		kp := keyPos{key: k}
		if o := origin(v); o != nil && o.Key != nil {
			kp.line, kp.col = o.Key.Line, o.Key.Column
		}
		keys = append(keys, kp)
	}
	slices.SortFunc(keys, func(a, b keyPos) int {
		return cmp.Or(cmp.Compare(a.line, b.line), cmp.Compare(a.col, b.col), strings.Compare(a.key, b.key))
	})
	out := make([]string, len(keys))
	for i, kp := range keys {
		out[i] = kp.key
	}
	return out
}

func pathItemOrigin(p *openapi3.PathItem) *openapi3.Origin {
	if p == nil {
		return nil
	}
	return p.Origin
}

func mediaTypeOrigin(m *openapi3.MediaType) *openapi3.Origin {
	if m == nil {
		return nil
	}
	return m.Origin
}

// schemaRefOrigin is the position of the reference itself rather than of
// the schema it points at, which for a $ref lies elsewhere in the spec.
func schemaRefOrigin(s *openapi3.SchemaRef) *openapi3.Origin {
	if s == nil {
		return nil
	}
	if s.Origin != nil && s.Origin.Key != nil {
		return s.Origin
	}
	if s.Value != nil {
		return s.Value.Origin
	}
	return nil
}

// schemaMap returns the JSON schema a SchemaRef holds, as the map a function
// declaration carries. References the loader resolved are inlined; a schema
// that refers back to one it is nested in is cut at the repeat and becomes
// the empty schema, as adk-python's _resolve_references breaks a cycle. A
// reference left unresolved, which only an operation given to
// [NewRESTAPITool] can hold, is kept as {"$ref": ...}. Invalid schema types
// are dropped as described in [sanitizeType]. No schema and the boolean
// schema true accept anything, so both are the empty schema. The boolean
// schema false accepts nothing: as the schema of a parameter or request body,
// which no argument could then satisfy, it is an error, while inside one, as
// in a tuple's "items": false, it is kept as false. This is where adk-python's
// _schema_from_openapi rejects it. A schema whose inlined form exceeds
// [maxExpandedNodes] schemas is an error, and so is one that takes spec past
// what is left of its [schemaBudget].
func schemaMap(s *openapi3.SchemaRef, spec *schemaBudget) (map[string]any, error) {
	if isFalseSchema(s) {
		return nil, errFalseSchema
	}
	v, err := (&schemaConverter{stack: map[*openapi3.Schema]bool{}, budget: maxExpandedNodes, spec: spec}).convert(s)
	if err != nil {
		return nil, err
	}
	return v.(map[string]any), nil
}

var errFalseSchema = errors.New("uses an unsatisfiable false schema")

// maxExpandedNodes caps how many nodes inlining the references of one schema
// may produce. A schema reached through several references is
// copied once for each, so a few kilobytes of schemas that each refer to the
// next twice expand to 2^depth copies: 18 levels allocate gigabytes. Real
// specs stay far below the cap. Together with [maxSpecNodes] and
// [maxSpecBytes], which bound all the arguments of a spec, and
// [maxAliasNodes], which bounds the copies YAML aliases make while the spec
// is loaded, it keeps a small spec from exhausting memory. adk-python has no
// such cap.
const maxExpandedNodes = 10_000

var errSpecTooLarge = fmt.Errorf("inlining its references produces more than %d nodes", maxExpandedNodes)

// maxSpecNodes and maxSpecBytes cap the argument schemas of a whole spec, or
// of a tool made on its own, with their references inlined: how many schema
// nodes they hold, and how many bytes their own keywords encode to. Without
// them every argument gets [maxExpandedNodes] anew, so a few kilobytes of
// parameters that each refer to the same large schema hold memory in
// proportion to their number, and nodes that each carry a long description
// are counted as one each. The Stripe and GitHub specs use under a fifth of
// the nodes and an eighth of the bytes.
const (
	maxSpecNodes = 100_000
	maxSpecBytes = 16 << 20
)

var errSchemasTooLarge = fmt.Errorf("its argument schemas, with their references inlined, exceed %d nodes or %d bytes in total", maxSpecNodes, maxSpecBytes)

// schemaBudget is what is left of [maxSpecNodes] and [maxSpecBytes] for the
// argument schemas still to be converted.
type schemaBudget struct {
	nodes, bytes int
}

func newSchemaBudget() *schemaBudget {
	return &schemaBudget{nodes: maxSpecNodes, bytes: maxSpecBytes}
}

// isFalseSchema reports whether s is the boolean schema false.
func isFalseSchema(s *openapi3.SchemaRef) bool {
	return s != nil && s.Value != nil && s.Value.Always != nil && !*s.Value.Always
}

type schemaConverter struct {
	// stack holds the schemas being converted, to break reference cycles.
	stack map[*openapi3.Schema]bool
	// budget is how many more schemas may be converted; see
	// [maxExpandedNodes].
	budget int
	// spec is the budget shared by every schema of the spec or tool.
	spec *schemaBudget
}

// convert returns the JSON schema s holds: a map, or the boolean false for
// the false schema.
func (c *schemaConverter) convert(s *openapi3.SchemaRef) (any, error) {
	if s == nil {
		return map[string]any{}, nil
	}
	if s.Value == nil {
		if s.Ref != "" {
			return map[string]any{"$ref": s.Ref}, nil
		}
		return map[string]any{}, nil
	}
	if c.budget--; c.budget < 0 {
		return nil, errSpecTooLarge
	}
	if c.spec.nodes--; c.spec.nodes < 0 {
		return nil, errSchemasTooLarge
	}
	v := s.Value
	if v.Always != nil {
		if *v.Always {
			return map[string]any{}, nil
		}
		return false, nil
	}
	if c.stack[v] {
		return map[string]any{}, nil
	}
	c.stack[v] = true
	defer delete(c.stack, v)

	// The schema's own keywords come from kin-openapi's encoding; its
	// sub-schemas are then added in their converted form, since the encoding
	// writes a resolved reference back as a $ref. They are cleared from the
	// copy that is encoded: encoding a schema encodes its whole subtree, so
	// each level of a deeply nested schema would encode everything below it
	// again, and 1,000 nested items would take seconds and gigabytes.
	b, err := json.Marshal(ownKeywords(v))
	if err != nil {
		return nil, err
	}
	if c.spec.bytes -= len(b); c.spec.bytes < 0 {
		return nil, errSchemasTooLarge
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	sanitizeType(m)

	single := map[string]*openapi3.SchemaRef{
		"not": v.Not, "items": v.Items, "contains": v.Contains, "propertyNames": v.PropertyNames,
		"if": v.If, "then": v.Then, "else": v.Else, "contentSchema": v.ContentSchema,
		"additionalProperties":  v.AdditionalProperties.Schema,
		"unevaluatedItems":      v.UnevaluatedItems.Schema,
		"unevaluatedProperties": v.UnevaluatedProperties.Schema,
	}
	for k, sub := range single {
		if sub == nil {
			continue
		}
		if m[k], err = c.convert(sub); err != nil {
			return nil, fmt.Errorf("%s: %w", k, err)
		}
	}
	lists := map[string]openapi3.SchemaRefs{
		"allOf": v.AllOf, "anyOf": v.AnyOf, "oneOf": v.OneOf, "prefixItems": v.PrefixItems,
	}
	for k, subs := range lists {
		if len(subs) == 0 {
			continue
		}
		out := make([]any, len(subs))
		for i, sub := range subs {
			if out[i], err = c.convert(sub); err != nil {
				return nil, fmt.Errorf("%s[%d]: %w", k, i, err)
			}
		}
		m[k] = out
	}
	maps := map[string]openapi3.Schemas{
		"properties": v.Properties, "patternProperties": v.PatternProperties,
		"dependentSchemas": v.DependentSchemas, "$defs": v.Defs,
	}
	for k, subs := range maps {
		if len(subs) == 0 {
			continue
		}
		out := make(map[string]any, len(subs))
		for name, sub := range subs {
			if out[name], err = c.convert(sub); err != nil {
				return nil, fmt.Errorf("%s %q: %w", k, name, err)
			}
		}
		m[k] = out
	}
	return m, nil
}

// ownKeywords returns a copy of s without the sub-schemas convert adds
// itself. A BoolSchema keeps its boolean, which kin-openapi encodes in place
// of its schema, so a keyword set both ways comes out as convert writes it.
// The keywords left are those kin-openapi encodes only when set, so a
// sub-schema is converted exactly when the full encoding would have had it.
func ownKeywords(s *openapi3.Schema) *openapi3.Schema {
	own := *s
	own.Not, own.Items, own.Contains, own.PropertyNames = nil, nil, nil, nil
	own.If, own.Then, own.Else, own.ContentSchema = nil, nil, nil, nil
	own.AdditionalProperties.Schema = nil
	own.UnevaluatedItems.Schema = nil
	own.UnevaluatedProperties.Schema = nil
	own.AllOf, own.AnyOf, own.OneOf, own.PrefixItems = nil, nil, nil, nil
	own.Properties, own.PatternProperties, own.DependentSchemas, own.Defs = nil, nil, nil, nil
	return &own
}

// validSchemaTypes are the JSON Schema types OpenAPI 3.0 and 3.1 allow.
var validSchemaTypes = map[string]bool{
	"array": true, "boolean": true, "integer": true, "null": true,
	"number": true, "object": true, "string": true,
}

// sanitizeType fixes, in place, the type keyword of one schema: a valid type
// is lowercased, and an invalid one, such as the "Any" some generated specs
// use, is dropped. It is adk-python's _sanitize_schema_types, applied to one
// schema at a time.
func sanitizeType(m map[string]any) {
	switch typ := m["type"].(type) {
	case string:
		if t := strings.ToLower(typ); validSchemaTypes[t] {
			m["type"] = t
		} else {
			delete(m, "type")
		}
	case []any:
		var valid []any
		seen := map[string]bool{}
		for _, entry := range typ {
			s, ok := entry.(string)
			if !ok {
				continue
			}
			if t := strings.ToLower(s); validSchemaTypes[t] && !seen[t] {
				seen[t] = true
				valid = append(valid, t)
			}
		}
		if len(valid) > 0 {
			m["type"] = valid
		} else {
			delete(m, "type")
		}
	}
}
