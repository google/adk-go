// Copyright 2025 Google LLC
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

package utils

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"strings"

	"google.golang.org/genai"
)

// matchType checks if the value matches the schema type.
func matchType(value any, schema *genai.Schema, isInput bool) (bool, error) {
	if schema == nil {
		return false, fmt.Errorf("schema is nil")
	}

	if value == nil {
		return schema.Nullable != nil && *schema.Nullable, nil
	}

	// Convert type to upper case to match the type in the schema.
	switch genai.Type(strings.ToUpper(string(schema.Type))) {
	case genai.TypeString:
		_, ok := value.(string)
		return ok, nil
	case genai.TypeInteger:
		f, ok := value.(float64)
		if !ok {
			return false, nil
		}
		return f == math.Trunc(f), nil
	case genai.TypeBoolean:
		_, ok := value.(bool)
		return ok, nil
	case genai.TypeNumber:
		_, ok := value.(float64)
		return ok, nil
	case genai.TypeArray:
		val := reflect.ValueOf(value)
		if val.Kind() != reflect.Slice {
			return false, nil
		}
		if schema.Items == nil {
			return false, fmt.Errorf("array schema missing items definition")
		}
		for i := range val.Len() {
			ok, err := matchType(val.Index(i).Interface(), schema.Items, isInput)
			if err != nil {
				return false, fmt.Errorf("array item %d: %w", i, err)
			}
			if !ok {
				return false, nil
			}
		}
		return true, nil
	case genai.TypeObject:
		obj, ok := value.(map[string]any)
		if !ok {
			return false, nil
		}
		err := ValidateMapOnSchema(obj, schema, isInput)
		return err == nil, err
	default:
		return false, fmt.Errorf("unsupported type: %s", schema.Type)
	}
}

// ValidateMapOnSchema validates a map against a schema.
func ValidateMapOnSchema(args map[string]any, schema *genai.Schema, isInput bool) error {
	if schema == nil {
		return fmt.Errorf("schema cannot be nil")
	}

	properties := schema.Properties
	if properties == nil {
		properties = make(map[string]*genai.Schema)
	}

	argType := "input"
	if !isInput {
		argType = "output"
	}

	for key, value := range args {
		propSchema, exists := properties[key]
		if !exists {
			// Note: OpenAPI schemas can allow additional properties. This implementation assumes strictness.
			return fmt.Errorf("%s arg: '%q' does not exist in schema properties", argType, key)
		}
		ok, err := matchType(value, propSchema, isInput)
		if err != nil {
			return fmt.Errorf("%s arg: '%q' validation failed: %w", argType, key, err)
		}
		if !ok {
			if !isInput {
				return fmt.Errorf("%s arg: '%q' type mismatch, expected schema type %s, got value of type %T", argType, key, propSchema.Type, value)
			}
			return fmt.Errorf("%s arg: '%q' type mismatch, expected schema type %s, got value %v of type %T", argType, key, propSchema.Type, value, value)
		}
	}

	for _, requiredKey := range schema.Required {
		if _, exists := args[requiredKey]; !exists {
			return fmt.Errorf("%q args does not contain required key: '%q'", argType, requiredKey)
		}
	}
	return nil
}

// ValidateOutputSchema strips any outer markdown code fence from output,
// parses the result as a JSON object, and validates it against schema. It
// returns the decoded map on success (or nil for a JSON "null" reply when
// schema has no required keys), or (nil, err) when schema is nil, output is
// not a valid JSON object, or the map fails schema validation.
//
// Safe for concurrent use; schema is read-only.
func ValidateOutputSchema(output string, schema *genai.Schema) (map[string]any, error) {
	if schema == nil {
		return nil, fmt.Errorf("schema cannot be nil")
	}
	var outputMap map[string]any
	err := json.Unmarshal([]byte(stripJSONCodeFence(output)), &outputMap)
	if err != nil {
		return nil, fmt.Errorf("failed to parse output JSON: %w", err)
	}

	if err := ValidateMapOnSchema(outputMap, schema, false); err != nil { // isInput = false
		return nil, err
	}
	return outputMap, nil
}

func stripJSONCodeFence(s string) string {
	trimmed := strings.TrimSpace(s)
	if len(trimmed) < 6 || !strings.HasPrefix(trimmed, "```") || !strings.HasSuffix(trimmed, "```") {
		return s
	}
	inner := trimmed[3 : len(trimmed)-3]
	i := 0
	for i < len(inner) && isFenceLangChar(inner[i]) {
		i++
	}
	for i < len(inner) && (inner[i] == ' ' || inner[i] == '\t') {
		i++
	}
	if strings.HasPrefix(inner[i:], "\r\n") {
		i += 2
	} else if i < len(inner) && inner[i] == '\n' {
		i++
	}
	return strings.TrimSpace(inner[i:])
}

func isFenceLangChar(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_'
}

// ValidateOutputSchemaValue parses output as JSON and validates the value
// against schema, removing any wrapping markdown code fence before parsing.
// Unlike ValidateOutputSchema, the value may be of any type the schema allows:
// an object, an array, a scalar, or null for a nullable schema. A schema
// without a type but with properties or required keys is an object schema. It
// returns the decoded value (a map[string]any, []any or scalar), or an error
// when schema is nil, output is not valid JSON, or the value fails schema
// validation. The error never quotes the value, and schema is read-only.
func ValidateOutputSchemaValue(output string, schema *genai.Schema) (any, error) {
	if schema == nil {
		return nil, fmt.Errorf("schema cannot be nil")
	}
	var parsed any
	if err := json.Unmarshal([]byte(stripJSONCodeFence(output)), &parsed); err != nil {
		return nil, fmt.Errorf("failed to parse output JSON: %w", err)
	}

	target := schema
	if schema.Type == "" && (len(schema.Properties) > 0 || len(schema.Required) > 0) {
		s := *schema
		s.Type = genai.TypeObject
		target = &s
	}

	ok, err := matchType(parsed, target, false)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("output type mismatch, expected schema type %s, got value of type %T", target.Type, parsed)
	}
	return parsed, nil
}
