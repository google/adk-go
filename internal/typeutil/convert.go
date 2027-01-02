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

// Package typeutil is a collection of type handling utility functions.
package typeutil

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
)

// maxExactFloatInt is 2^53, the largest magnitude integer that IEEE-754 float64
// represents consecutively without rounding. Integers within [-2^53, 2^53] keep
// float64 for compatibility with standard encoding/json into any, while larger
// 64-bit integers stay int64/uint64 so they are not rounded across boundaries.
const maxExactFloatInt = 1 << 53

var (
	jsonNumberType   = reflect.TypeFor[json.Number]()
	mapStringAnyType = reflect.TypeFor[map[string]any]()
	sliceAnyType     = reflect.TypeFor[[]any]()
)

// ConvertToWithJSONSchema converts the given value to another type using json marshal/unmarshal.
// If non-nil resolvedSchema is provided, validation against the resolvedSchema will run
// during the conversion.
func ConvertToWithJSONSchema[From, To any](v From, resolvedSchema *jsonschema.Resolved) (To, error) {
	var zero To
	rawArgs, err := json.Marshal(v)
	if err != nil {
		return zero, err
	}
	if resolvedSchema != nil {
		if err := validateJSON(rawArgs, resolvedSchema); err != nil {
			return zero, err
		}
	}
	var typed To
	if err := UnmarshalJSON(rawArgs, &typed); err != nil {
		return zero, err
	}
	return typed, nil
}

// ValidateWithJSONSchema validates a Go value against a resolved schema by
// first converting it to its JSON-decoded form to avoid struct validation issues.
func ValidateWithJSONSchema(v any, resolvedSchema *jsonschema.Resolved) error {
	if resolvedSchema == nil {
		return nil
	}
	rawArgs, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return validateJSON(rawArgs, resolvedSchema)
}

func validateJSON(rawArgs []byte, resolvedSchema *jsonschema.Resolved) error {
	// Validate the JSON-decoded form rather than the Go value:
	// struct validation can't account for `omitempty` or custom
	// marshaling (see
	// https://github.com/google/jsonschema-go/issues/23).
	var decoded any
	if err := UnmarshalJSON(rawArgs, &decoded); err != nil {
		return err
	}
	// An absent input (e.g. a tool invoked with no arguments)
	// should satisfy an object schema.
	if decoded == nil && schemaExpectsObject(resolvedSchema) {
		decoded = map[string]any{}
	}
	return resolvedSchema.Validate(decoded)
}

// UnmarshalJSON unmarshals JSON into dst while preserving 64-bit integers beyond
// float64's exact integer range (|n| > 2^53) as int64 or uint64 when decoding
// into any/map/slice destinations. Numbers with decimals or exponents, and
// integers within [-2^53, 2^53], still decode to float64.
func UnmarshalJSON(data []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return errors.New("unexpected trailing JSON content")
		}
		return err
	}
	return normalizeReflect(reflect.ValueOf(dst))
}

func parseJSONNumber(n json.Number) (any, error) {
	s := n.String()
	if !strings.ContainsAny(s, ".eE") {
		if i, err := strconv.ParseInt(s, 10, 64); err == nil {
			if i >= -maxExactFloatInt && i <= maxExactFloatInt {
				return float64(i), nil
			}
			return i, nil
		}
		if u, err := strconv.ParseUint(s, 10, 64); err == nil {
			return u, nil
		}
	}
	return strconv.ParseFloat(s, 64)
}

func normalizeAny(v any) (any, error) {
	switch val := v.(type) {
	case json.Number:
		return parseJSONNumber(val)
	case map[string]any:
		for k, item := range val {
			n, err := normalizeAny(item)
			if err != nil {
				return nil, err
			}
			val[k] = n
		}
		return val, nil
	case []any:
		for i, item := range val {
			n, err := normalizeAny(item)
			if err != nil {
				return nil, err
			}
			val[i] = n
		}
		return val, nil
	default:
		return val, nil
	}
}

func normalizeReflect(v reflect.Value) error {
	for v.IsValid() && v.Kind() == reflect.Pointer {
		if v.IsNil() {
			return nil
		}
		v = v.Elem()
	}
	if !v.IsValid() {
		return nil
	}
	switch v.Kind() {
	case reflect.Interface:
		if v.IsNil() {
			return nil
		}
		elem := v.Elem()
		if elem.Type() == jsonNumberType {
			num, err := parseJSONNumber(elem.Interface().(json.Number))
			if err != nil {
				return err
			}
			if v.CanSet() {
				v.Set(reflect.ValueOf(num))
			}
			return nil
		}
		return normalizeReflect(elem)
	case reflect.Map:
		if v.IsNil() {
			return nil
		}
		if v.Type() == mapStringAnyType {
			_, err := normalizeAny(v.Interface())
			return err
		}
		for iter := v.MapRange(); iter.Next(); {
			mv := iter.Value()
			if mv.Kind() == reflect.Interface && !mv.IsNil() && mv.Elem().Type() == jsonNumberType {
				num, err := parseJSONNumber(mv.Elem().Interface().(json.Number))
				if err != nil {
					return err
				}
				v.SetMapIndex(iter.Key(), reflect.ValueOf(num))
				continue
			}
			if err := normalizeReflect(mv); err != nil {
				return err
			}
		}
	case reflect.Slice, reflect.Array:
		if v.Kind() == reflect.Slice && v.IsNil() {
			return nil
		}
		if v.Type() == sliceAnyType {
			_, err := normalizeAny(v.Interface())
			return err
		}
		for i := range v.Len() {
			if err := normalizeReflect(v.Index(i)); err != nil {
				return err
			}
		}
	case reflect.Struct:
		for i := range v.NumField() {
			f := v.Field(i)
			if !f.CanSet() {
				continue
			}
			if err := normalizeReflect(f); err != nil {
				return err
			}
		}
	}
	return nil
}

// schemaExpectsObject reports whether the resolved schema's root type
// is (or includes) "object". Used to decide whether a JSON `null`
// input should be treated as an empty object for validation.
func schemaExpectsObject(resolved *jsonschema.Resolved) bool {
	if resolved == nil {
		return false
	}
	root := resolved.Schema()
	if root == nil {
		return false
	}
	if root.Type == "object" {
		return true
	}
	return slices.Contains(root.Types, "object")
}
