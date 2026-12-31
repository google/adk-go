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

// Package schemautil converts between the schema forms ADK handles.
package schemautil

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"
)

// Walk visits schema objects in a JSON-decoded schema or list of schemas.
// It follows the same keywords as adk-python's lowercase_schema_types so that
// defaults, examples, enums and constants are never visited as schemas.
func Walk(node any, visit func(map[string]any)) {
	switch v := node.(type) {
	case map[string]any:
		visit(v)
		for key, child := range v {
			switch key {
			case "$defs", "definitions", "defs", "dependentSchemas", "patternProperties", "properties":
				// These maps use application-defined names, even for keys like "type".
				schemas, _ := child.(map[string]any)
				for _, schema := range schemas {
					Walk(schema, visit)
				}
			case "additionalItems", "additionalProperties", "additional_properties", "contains",
				"else", "if", "items", "not", "propertyNames", "then", "unevaluatedItems", "unevaluatedProperties":
				Walk(child, visit)
			case "allOf", "all_of", "anyOf", "any_of", "oneOf", "one_of", "prefixItems":
				if schemas, ok := child.([]any); ok {
					Walk(schemas, visit)
				}
			}
		}
	case []any:
		for _, schema := range v {
			Walk(schema, visit)
		}
	}
}

// LowercaseTypes converts genai's uppercase type names to JSON Schema type names
// in place, including each member of a type union.
func LowercaseTypes(schema any) {
	Walk(schema, func(node map[string]any) {
		switch typ := node["type"].(type) {
		case string:
			node["type"] = strings.ToLower(typ)
		case []any:
			// A literal value may share the original slice with the type union.
			names := slices.Clone(typ)
			for i, item := range typ {
				if name, ok := item.(string); ok {
					names[i] = strings.ToLower(name)
				}
			}
			node["type"] = names
		}
	})
}

// nullRejectingKeywords can reject null whatever the type beside them allows.
var nullRejectingKeywords = []string{
	"$ref", "$dynamicRef", "allOf", "all_of", "oneOf", "one_of", "not", "if", "then", "else",
}

var anyOfKeywords = []string{"anyOf", "any_of"}

// DropNullableRefSiblings removes the constraints beside the $ref of each
// nullable schema in a JSON-decoded schema, in place. NullableToJSONSchema
// moves such a $ref into an anyOf, and a structured output schema cannot have
// a type or properties beside that.
func DropNullableRefSiblings(schema map[string]any) {
	Walk(schema, func(node map[string]any) {
		_, isRef := node["$ref"]
		if nullable, _ := node["nullable"].(bool); !nullable || !isRef {
			return
		}
		for key := range node {
			switch key {
			case "$ref", "nullable", "title", "description", "$defs", "definitions":
			default:
				delete(node, key)
			}
		}
	})
}

// NullableToJSONSchema rewrites the OpenAPI "nullable" keyword of a
// JSON-decoded schema in place as JSON Schema, which has no such keyword. As in
// adk-python's lowercase_schema_types, the type and enum of a nullable schema
// also accept null, and only keywords that would still reject it move into an
// anyOf with a null branch, so that a $ref into properties, items or $defs
// keeps resolving. Type names must be lowercase already. Where the root has to
// be an object, the caller removes its nullable first. It reports whether it
// removed a nullable keyword.
func NullableToJSONSchema(schema map[string]any) bool {
	changed := false
	Walk(schema, func(node map[string]any) {
		nullable, ok := node["nullable"]
		changed = changed || ok
		delete(node, "nullable")
		if nullable == true {
			acceptNull(node)
		}
	})
	return changed
}

func acceptNull(node map[string]any) {
	_, typed := node["type"]
	switch typ := node["type"].(type) {
	case string:
		if typ != "null" {
			node["type"] = []any{typ, "null"}
		}
	case []any:
		node["type"] = withValue(typ, "null")
	}

	enum, hasEnum := node["enum"].([]any)
	if value, ok := node["const"]; ok {
		delete(node, "const")
		matches := !hasEnum || slices.ContainsFunc(enum, func(v any) bool { return jsonschema.Equal(v, value) })
		enum, hasEnum = nil, true
		if matches {
			enum = []any{value}
		}
	}
	if hasEnum {
		node["enum"] = withValue(enum, nil)
	}

	null := map[string]any{"type": "null"}
	constraints := takeKeywords(node, nullRejectingKeywords)
	anyOf := takeKeywords(node, anyOfKeywords)
	if len(constraints) > 0 || (typed && len(anyOf) > 0) {
		maps.Copy(constraints, anyOf)
		node["anyOf"] = []any{constraints, null}
		return
	}
	for key, value := range anyOf {
		if branches, ok := value.([]any); ok {
			value = append(slices.Clone(branches), null)
		}
		node[key] = value
	}
}

// takeKeywords removes keys from node and returns those it had.
func takeKeywords(node map[string]any, keys []string) map[string]any {
	taken := map[string]any{}
	for _, key := range keys {
		if value, ok := node[key]; ok {
			taken[key] = value
			delete(node, key)
		}
	}
	return taken
}

// withValue returns a copy of list that contains value, which is a string or
// nil.
func withValue(list []any, value any) []any {
	list = slices.Clone(list)
	if slices.Contains(list, value) {
		return list
	}
	return append(list, value)
}

// GeminiToJSONSchema converts a Gemini Schema into a JSON Schema map.
func GeminiToJSONSchema(schema *genai.Schema) (map[string]any, error) {
	if schema == nil {
		return nil, errors.New("schemautil: gemini schema is nil")
	}
	data, err := json.Marshal(schema)
	if err != nil {
		return nil, fmt.Errorf("schemautil: marshal gemini schema: %w", err)
	}
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("schemautil: unmarshal gemini schema: %w", err)
	}
	normalizeGeminiSchemaMap(raw)
	return raw, nil
}

// normalizeGeminiSchemaMap normalizes a marshaled genai.Schema map in place into
// JSON Schema, recursively normalizing schema child nodes. Like adk-python's
// gemini_to_json_schema, it keeps the OpenAPI "nullable" keyword and leaves
// enum values as strings whatever the type, so the result is close to, but
// not strictly, standard JSON Schema.
func normalizeGeminiSchemaMap(raw map[string]any) {
	delete(raw, "propertyOrdering")

	typeStr, _ := raw["type"].(string)
	geminiType := genai.Type(strings.ToUpper(typeStr))

	// Omitted/unspecified types impose no JSON Schema type constraint. Vertex
	// function declarations also mark a union as OBJECT plus anyOf; that OBJECT
	// is a placeholder, so the anyOf branches carry the type.
	isUnionPlaceholder := false
	if geminiType == genai.TypeObject {
		if anyOf, ok := raw["anyOf"].([]any); ok {
			for _, elem := range anyOf {
				if subSchema, ok := elem.(map[string]any); ok {
					subTypeStr, _ := subSchema["type"].(string)
					subType := genai.Type(strings.ToUpper(subTypeStr))
					if subType != "" && subType != genai.TypeUnspecified && subType != genai.TypeObject {
						isUnionPlaceholder = true
						break
					}
				}
			}
		}
	}

	if geminiType == "" || geminiType == genai.TypeUnspecified || isUnionPlaceholder {
		delete(raw, "type")
	} else {
		raw["type"] = strings.ToLower(string(geminiType))
	}

	if nullable, ok := raw["nullable"].(bool); ok && !nullable {
		delete(raw, "nullable")
	}

	if geminiType != genai.TypeString {
		delete(raw, "pattern")
		delete(raw, "minLength")
		delete(raw, "maxLength")
	}

	if geminiType != genai.TypeNumber && geminiType != genai.TypeInteger {
		delete(raw, "minimum")
		delete(raw, "maximum")
	}

	if geminiType != genai.TypeArray {
		delete(raw, "items")
		delete(raw, "minItems")
		delete(raw, "maxItems")
	} else if items, ok := raw["items"].(map[string]any); ok {
		normalizeGeminiSchemaMap(items)
	}

	if geminiType != genai.TypeObject {
		delete(raw, "properties")
		delete(raw, "required")
		delete(raw, "minProperties")
		delete(raw, "maxProperties")
	} else if props, ok := raw["properties"].(map[string]any); ok {
		for _, v := range props {
			if propSchema, ok := v.(map[string]any); ok {
				normalizeGeminiSchemaMap(propSchema)
			}
		}
	}

	if anyOf, ok := raw["anyOf"].([]any); ok {
		for _, elem := range anyOf {
			if subSchema, ok := elem.(map[string]any); ok {
				normalizeGeminiSchemaMap(subSchema)
			}
		}
	}
}
