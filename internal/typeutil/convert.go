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
	"math/big"
	"reflect"
	"slices"

	"github.com/google/jsonschema-go/jsonschema"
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
		// Validate the JSON-decoded form rather than the Go value:
		// struct validation can't account for `omitempty` or custom
		// marshaling (see
		// https://github.com/google/jsonschema-go/issues/23).
		var decoded any
		if err := json.Unmarshal(rawArgs, &decoded); err != nil {
			return zero, err
		}
		// An absent input (e.g. a tool invoked with no arguments)
		// should satisfy an object schema.
		if decoded == nil && schemaExpectsObject(resolvedSchema) {
			decoded = map[string]any{}
		}
		if err := resolvedSchema.Validate(decoded); err != nil {
			return zero, err
		}
	}
	var typed To
	if err := json.Unmarshal(rawArgs, &typed); err != nil {
		return zero, err
	}
	return typed, nil
}

// ConvertToMapPreservingLargeIntegers converts v to a map[string]any the way
// ConvertToWithJSONSchema does, except that an integer that would not survive
// being stored as a float64 and encoded to JSON again, such as an integer
// beyond 2^53, is kept as a [json.Number] holding its original digits. That
// includes an integer a float64 holds exactly but that encoding/json writes
// with different digits, because it writes the shortest decimal that
// round-trips to the same float64. Every other number is a float64, as it is
// after ConvertToWithJSONSchema.
//
// A number outside the float64 range is still an error, as it is for
// ConvertToWithJSONSchema.
func ConvertToMapPreservingLargeIntegers[From any](v From, resolvedSchema *jsonschema.Resolved) (map[string]any, error) {
	rawArgs, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	if resolvedSchema != nil {
		// Validate the JSON-decoded form, as ConvertToWithJSONSchema does.
		// Numbers are kept as json.Number, which the schema validator reads
		// as numbers, so a large integer is checked with its exact value.
		decoded, err := decodeUseNumber(rawArgs)
		if err != nil {
			return nil, err
		}
		// An absent input should satisfy an object schema.
		if decoded == nil && schemaExpectsObject(resolvedSchema) {
			decoded = map[string]any{}
		}
		if err := resolvedSchema.Validate(decoded); err != nil {
			return nil, err
		}
	}
	decoded, err := decodeUseNumber(rawArgs)
	if err != nil {
		return nil, err
	}
	if decoded == nil {
		return nil, nil
	}
	typed, ok := decoded.(map[string]any)
	if !ok {
		// Report the same error json.Unmarshal into a map gives.
		var m map[string]any
		return nil, json.Unmarshal(rawArgs, &m)
	}
	exact, err := restoreExactNumbers(typed)
	if err != nil {
		return nil, err
	}
	return exact.(map[string]any), nil
}

// decodeUseNumber decodes one JSON value, keeping numbers as json.Number.
func decodeUseNumber(data []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	return v, nil
}

// restoreExactNumbers replaces each json.Number in v, a value decoded with
// UseNumber, with the float64 json.Unmarshal produces, except an integer that
// json.Marshal of that float64 would not write back with the same digits,
// which stays a json.Number. It returns an error for a number outside the
// float64 range, which json.Unmarshal into a float64 also rejects.
func restoreExactNumbers(v any) (any, error) {
	switch x := v.(type) {
	case json.Number:
		f, err := x.Float64()
		if err != nil {
			return nil, &json.UnmarshalTypeError{Value: "number " + x.String(), Type: reflect.TypeFor[float64]()}
		}
		// Only integers can lose their value this way in a sense that
		// matters: a float literal is rounded to the nearest float64 either
		// way, and json.Unmarshal produces that same float64.
		want, ok := new(big.Rat).SetString(x.String())
		if ok && want.IsInt() && !encodesAsSameInteger(f, x.String()) {
			return x, nil
		}
		return f, nil
	case map[string]any:
		for k, e := range x {
			c, err := restoreExactNumbers(e)
			if err != nil {
				return nil, err
			}
			x[k] = c
		}
		return x, nil
	case []any:
		for i, e := range x {
			c, err := restoreExactNumbers(e)
			if err != nil {
				return nil, err
			}
			x[i] = c
		}
		return x, nil
	default:
		return v, nil
	}
}

// encodesAsSameInteger reports whether encoding f with encoding/json writes
// the integer text orig. encoding/json writes a float64 as the shortest
// decimal that round-trips to it, so an integer that f holds exactly can
// still be written with different digits, such as 1<<60 as
// 1152921504606847000.
func encodesAsSameInteger(f float64, orig string) bool {
	b, err := json.Marshal(f)
	return err == nil && string(b) == orig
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
	var decoded any
	if err := json.Unmarshal(rawArgs, &decoded); err != nil {
		return err
	}
	if decoded == nil && schemaExpectsObject(resolvedSchema) {
		decoded = map[string]any{}
	}
	return resolvedSchema.Validate(decoded)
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
