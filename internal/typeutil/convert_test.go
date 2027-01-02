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

package typeutil

import (
	"math"
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
)

func mustResolve[T any](t *testing.T) *jsonschema.Resolved {
	t.Helper()
	s, err := jsonschema.For[T](nil)
	if err != nil {
		t.Fatalf("jsonschema.For[%T]: %v", *new(T), err)
	}
	r, err := s.Resolve(nil)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	return r
}

// TestConvertToWithJSONSchema_NilInputObjectSchema checks that a nil
// input (a tool invoked with no arguments) validates against an object
// schema.
func TestConvertToWithJSONSchema_NilInputObjectSchema(t *testing.T) {
	schema := mustResolve[map[string]any](t)

	var in map[string]any
	got, err := ConvertToWithJSONSchema[map[string]any, map[string]any](in, schema)
	if err != nil {
		t.Fatalf("ConvertToWithJSONSchema(nil map, object schema) returned error: %v", err)
	}
	if len(got) != 0 {
		t.Errorf("got %v, want nil/empty map", got)
	}
}

// TestConvertToWithJSONSchema_ScalarInputs checks that scalar and
// array inputs validate against matching non-object schemas.
func TestConvertToWithJSONSchema_ScalarInputs(t *testing.T) {
	t.Run("string", func(t *testing.T) {
		schema := mustResolve[string](t)
		got, err := ConvertToWithJSONSchema[string, string]("hello", schema)
		if err != nil {
			t.Fatalf("string input against string schema: %v", err)
		}
		if got != "hello" {
			t.Errorf("got %q, want %q", got, "hello")
		}
	})

	t.Run("slice", func(t *testing.T) {
		schema := mustResolve[[]int](t)
		got, err := ConvertToWithJSONSchema[[]int, []int]([]int{1, 2, 3}, schema)
		if err != nil {
			t.Fatalf("slice input against array schema: %v", err)
		}
		if len(got) != 3 {
			t.Errorf("got %v, want [1 2 3]", got)
		}
	})
}

// TestConvertToWithJSONSchema_NilInputNonObjectSchema checks that a nil
// input is rejected by a non-object schema rather than coerced.
func TestConvertToWithJSONSchema_NilInputNonObjectSchema(t *testing.T) {
	schema := mustResolve[string](t)

	var in *string
	_, err := ConvertToWithJSONSchema[*string, *string](in, schema)
	if err == nil {
		t.Fatal("expected validation error for null against string schema, got nil")
	}
}

// TestConvertToWithJSONSchema_TypeMismatchStillFails checks that a
// non-null value of the wrong type is still rejected by an object
// schema.
func TestConvertToWithJSONSchema_TypeMismatchStillFails(t *testing.T) {
	schema := mustResolve[map[string]any](t)

	_, err := ConvertToWithJSONSchema[string, map[string]any]("not-an-object", schema)
	if err == nil {
		t.Fatal("expected validation error for string against object schema, got nil")
	}
}

// TestConvertToWithJSONSchema_NoSchemaSkipsValidation verifies that a
// nil schema bypasses validation entirely.
func TestConvertToWithJSONSchema_NoSchemaSkipsValidation(t *testing.T) {
	got, err := ConvertToWithJSONSchema[map[string]any, map[string]any](nil, nil)
	if err != nil {
		t.Fatalf("nil schema should skip validation, got error: %v", err)
	}
	if got != nil {
		t.Errorf("got %v, want nil", got)
	}
}

func TestConvertToWithJSONSchema_PreservesLargeIntegers(t *testing.T) {
	type idObj struct {
		ID int64 `json:"id"`
	}
	exactConst := any(int64(9007199254740993))
	exactSchema, err := (&jsonschema.Schema{
		Type: "object",
		Properties: map[string]*jsonschema.Schema{
			"id": {Type: "integer", Const: &exactConst},
		},
		Required: []string{"id"},
	}).Resolve(nil)
	if err != nil {
		t.Fatalf("Resolve(exactSchema): %v", err)
	}

	gotAny, err := ConvertToWithJSONSchema[any, any](idObj{ID: 9007199254740993}, exactSchema)
	if err != nil {
		t.Fatalf("ConvertToWithJSONSchema[any, any] failed: %v", err)
	}
	gotMap, ok := gotAny.(map[string]any)
	if !ok {
		t.Fatalf("got %T, want map[string]any", gotAny)
	}
	if got, ok := gotMap["id"].(int64); !ok || got != 9007199254740993 {
		t.Errorf("got id = %v (%T), want int64(9007199254740993)", gotMap["id"], gotMap["id"])
	}

	if err := ValidateWithJSONSchema(idObj{ID: 9007199254740993}, exactSchema); err != nil {
		t.Errorf("ValidateWithJSONSchema(9007199254740993) failed: %v", err)
	}
	if err := ValidateWithJSONSchema(idObj{ID: 9007199254740992}, exactSchema); err == nil {
		t.Error("ValidateWithJSONSchema(9007199254740992) succeeded against const 9007199254740993, want error")
	}

	t.Run("unmarshal_preserves_boundaries_and_nested_containers", func(t *testing.T) {
		raw := []byte(`{"ordinary":42,"boundaryPos":9007199254740992,"boundaryNeg":-9007199254740992,"bigInt":9007199254740993,"maxInt":9223372036854775807,"minInt":-9223372036854775808,"maxUint":18446744073709551615,"floatVal":1.5,"expVal":1e3,"arr":[42,9007199254740993]}`)
		var decoded map[string]any
		if err := UnmarshalJSON(raw, &decoded); err != nil {
			t.Fatalf("UnmarshalJSON failed: %v", err)
		}
		if got, ok := decoded["ordinary"].(float64); !ok || got != 42 {
			t.Errorf("ordinary = %v (%T), want float64(42)", decoded["ordinary"], decoded["ordinary"])
		}
		if got, ok := decoded["boundaryPos"].(float64); !ok || got != float64(1<<53) {
			t.Errorf("boundaryPos = %v (%T), want float64(2^53)", decoded["boundaryPos"], decoded["boundaryPos"])
		}
		if got, ok := decoded["boundaryNeg"].(float64); !ok || got != -float64(1<<53) {
			t.Errorf("boundaryNeg = %v (%T), want float64(-2^53)", decoded["boundaryNeg"], decoded["boundaryNeg"])
		}
		if got, ok := decoded["bigInt"].(int64); !ok || got != 9007199254740993 {
			t.Errorf("bigInt = %v (%T), want int64(9007199254740993)", decoded["bigInt"], decoded["bigInt"])
		}
		if got, ok := decoded["maxInt"].(int64); !ok || got != math.MaxInt64 {
			t.Errorf("maxInt = %v (%T), want math.MaxInt64", decoded["maxInt"], decoded["maxInt"])
		}
		if got, ok := decoded["minInt"].(int64); !ok || got != math.MinInt64 {
			t.Errorf("minInt = %v (%T), want math.MinInt64", decoded["minInt"], decoded["minInt"])
		}
		if got, ok := decoded["maxUint"].(uint64); !ok || got != math.MaxUint64 {
			t.Errorf("maxUint = %v (%T), want math.MaxUint64", decoded["maxUint"], decoded["maxUint"])
		}
		if got, ok := decoded["floatVal"].(float64); !ok || got != 1.5 {
			t.Errorf("floatVal = %v (%T), want float64(1.5)", decoded["floatVal"], decoded["floatVal"])
		}
		if got, ok := decoded["expVal"].(float64); !ok || got != 1000 {
			t.Errorf("expVal = %v (%T), want float64(1000)", decoded["expVal"], decoded["expVal"])
		}
		arr, ok := decoded["arr"].([]any)
		if !ok || len(arr) != 2 {
			t.Fatalf("arr = %v (%T), want []any of len 2", decoded["arr"], decoded["arr"])
		}
		if got, ok := arr[0].(float64); !ok || got != 42 {
			t.Errorf("arr[0] = %v (%T), want float64(42)", arr[0], arr[0])
		}
		if got, ok := arr[1].(int64); !ok || got != 9007199254740993 {
			t.Errorf("arr[1] = %v (%T), want int64(9007199254740993)", arr[1], arr[1])
		}
	})

	t.Run("struct_with_any_field", func(t *testing.T) {
		type holder struct {
			Extra any `json:"extra"`
		}
		got, err := ConvertToWithJSONSchema[map[string]any, holder](
			map[string]any{"extra": int64(9007199254740993)},
			nil,
		)
		if err != nil {
			t.Fatalf("ConvertToWithJSONSchema failed: %v", err)
		}
		if n, ok := got.Extra.(int64); !ok || n != 9007199254740993 {
			t.Errorf("Extra = %v (%T), want int64(9007199254740993)", got.Extra, got.Extra)
		}
	})

	t.Run("rejects_trailing_json_tokens", func(t *testing.T) {
		var dst any
		if err := UnmarshalJSON([]byte(`{"id":1}{"id":2}`), &dst); err == nil {
			t.Fatal("expected error for trailing JSON content, got nil")
		}
	})
}
