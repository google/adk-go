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
	"errors"
	"fmt"
	"math"
	"reflect"
	"strconv"
	"strings"

	"google.golang.org/genai"
)

// isUnion reports whether schema is an AnyOf union with no Type of its own.
func isUnion(schema *genai.Schema) bool {
	t := genai.Type(strings.ToUpper(string(schema.Type)))
	return (t == "" || t == genai.TypeUnspecified) && len(schema.AnyOf) > 0
}

// isNumeric reports whether value is a Go numeric value (any integer or float
// type, or json.Number). If integral is true, the value must also have no
// fractional part. NaN and infinities are never integral.
func isNumeric(value any, integral bool) bool {
	isFloat := func(f float64) bool {
		if !integral {
			return true
		}
		return !math.IsNaN(f) && !math.IsInf(f, 0) && f == math.Trunc(f)
	}
	switch v := value.(type) {
	case int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64, uintptr:
		return true
	case float32:
		return isFloat(float64(v))
	case float64:
		return isFloat(v)
	case json.Number:
		if _, err := v.Int64(); err == nil {
			return true
		}
		f, err := v.Float64()
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return false
		}
		if !integral {
			return true
		}
		if ok, known := isIntegralDecimal(string(v)); known {
			return ok
		}
		return isFloat(f)
	default:
		return false
	}
}

// maxDecimalExp bounds the exponent so the digit arithmetic cannot overflow.
const maxDecimalExp = 1 << 20

// isIntegralDecimal reports whether s, a decimal number literal such as
// "5.0", "-2e3" or "1.5E-2", has no fractional part. It works on the digits
// and exponent directly, so values that would round to an integer as a
// float64 are still rejected. known is false if s is not a plain decimal
// literal.
func isIntegralDecimal(s string) (ok, known bool) {
	s = strings.TrimLeft(s, "+-")
	mantissa, expStr := s, ""
	if i := strings.IndexAny(s, "eE"); i >= 0 {
		mantissa, expStr = s[:i], s[i+1:]
	}
	intPart, fracPart, _ := strings.Cut(mantissa, ".")
	digits := intPart + fracPart
	if digits == "" || strings.Trim(digits, "0123456789") != "" {
		return false, false
	}
	trimmed := strings.TrimRight(digits, "0")
	if strings.TrimLeft(trimmed, "0") == "" {
		return true, true // zero
	}
	exp := 0
	if expStr != "" {
		e, err := strconv.Atoi(expStr)
		if errors.Is(err, strconv.ErrRange) || e > maxDecimalExp || e < -maxDecimalExp {
			// A nonzero value scaled by a huge exponent: integral only
			// if the exponent is positive.
			return !strings.HasPrefix(expStr, "-"), true
		}
		if err != nil {
			return false, false
		}
		exp = e
	}
	// Digits left after the decimal point once trailing zeros are dropped
	// and the exponent is applied.
	fracDigits := len(fracPart) - (len(digits) - len(trimmed)) - exp
	return fracDigits <= 0, true
}

// matchType checks if the value matches the schema type.
func matchType(value any, schema *genai.Schema, isInput bool) (bool, error) {
	if schema == nil {
		return false, fmt.Errorf("schema is nil")
	}

	if value == nil && schema.Nullable != nil && *schema.Nullable {
		return true, nil
	}

	// A schema that sets Type keeps validating against Type alone.
	if isUnion(schema) {
		for _, branch := range schema.AnyOf {
			// An object branch reports a mismatch as an error, so an error
			// rules out only that branch.
			if ok, _ := matchType(value, branch, isInput); ok {
				return true, nil
			}
		}
		return false, nil
	}

	// Convert type to upper case to match the type in the schema.
	schemaType := genai.Type(strings.ToUpper(string(schema.Type)))
	if value == nil {
		return schemaType == genai.TypeNULL, nil
	}

	switch schemaType {
	case genai.TypeString:
		_, ok := value.(string)
		return ok, nil
	case genai.TypeInteger:
		return isNumeric(value, true), nil
	case genai.TypeBoolean:
		_, ok := value.(bool)
		return ok, nil
	case genai.TypeNumber:
		return isNumeric(value, false), nil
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
	case genai.TypeNULL:
		return false, nil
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
		if !ok && isUnion(propSchema) {
			return fmt.Errorf("%s arg: '%q' matches none of the %d anyOf schemas, got %T", argType, key, len(propSchema.AnyOf), value)
		}
		if !ok {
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

// ValidateOutputSchema validates an output JSON string against a schema.
func ValidateOutputSchema(output string, schema *genai.Schema) (map[string]any, error) {
	if schema == nil {
		return nil, fmt.Errorf("schema cannot be nil")
	}
	var outputMap map[string]any
	err := json.Unmarshal([]byte(output), &outputMap)
	if err != nil {
		return nil, fmt.Errorf("failed to parse output JSON: %w", err)
	}

	// JSON null unmarshals into a nil map without error. Decide its
	// acceptance by the schema's nullability, not by its required keys:
	// matchType accepts only an explicitly nullable schema or a null type.
	// As a fallback, preserve the object-path behavior upstream tests pin:
	// when Nullable is unset and an empty object satisfies the schema, a
	// null reply is accepted as no output. An explicitly non-nullable
	// schema never takes the fallback.
	if outputMap == nil {
		ok, err := matchType(nil, schema, false)
		if err != nil {
			return nil, err
		}
		if ok {
			return nil, nil
		}
		if schema.Nullable == nil {
			if err := ValidateMapOnSchema(map[string]any{}, schema, false); err == nil {
				return nil, nil
			}
		}
		return nil, fmt.Errorf("output type mismatch: expected schema type %s, got %T", schema.Type, nil)
	}

	if err := ValidateMapOnSchema(outputMap, schema, false); err != nil { // isInput = false
		return nil, err
	}
	return outputMap, nil
}

// ValidateOutput parses an agent's output JSON and validates it against its
// output schema, whatever type the schema declares. Object schemas, including
// those that set Properties but no Type, go through ValidateOutputSchema, so a
// null reply they accept is returned as a nil map.
func ValidateOutput(output string, schema *genai.Schema) (any, error) {
	switch genai.Type(strings.ToUpper(string(schema.Type))) {
	case "", genai.TypeUnspecified, genai.TypeObject:
		if !isUnion(schema) || len(schema.Properties) > 0 {
			return ValidateOutputSchema(output, schema)
		}
	}
	return ValidateOutputValue(output, schema)
}

// ValidateOutputValue parses an output JSON value and validates its shape
// against the schema, including schemas for arrays and primitive values.
func ValidateOutputValue(output string, schema *genai.Schema) (any, error) {
	var value any
	if err := json.Unmarshal([]byte(output), &value); err != nil {
		return nil, fmt.Errorf("failed to parse output JSON: %w", err)
	}
	ok, err := matchType(value, schema, false)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("output type mismatch: expected schema type %s, got %T", schema.Type, value)
	}
	return value, nil
}
