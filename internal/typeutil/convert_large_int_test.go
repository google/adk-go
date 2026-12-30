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
	"encoding/json"
	"math"
	"reflect"
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
)

func TestConvertToMapPreservingLargeIntegers(t *testing.T) {
	type nested struct {
		ID  int64   `json:"id"`
		Neg int64   `json:"neg"`
		F   float64 `json:"f"`
	}
	type record struct {
		ID     int64            `json:"id"`
		Small  int              `json:"small"`
		Big    uint64           `json:"big"`
		Ratio  float64          `json:"ratio"`
		Nested nested           `json:"nested"`
		List   []int64          `json:"list"`
		Objs   []nested         `json:"objs"`
		Counts map[string]int64 `json:"counts"`
	}
	in := record{
		ID:    1<<53 + 1,
		Small: 7,
		Big:   math.MaxUint64,
		Ratio: 0.1,
		Nested: nested{
			ID:  1 << 53,
			Neg: -(1<<53 + 1),
			F:   2.5,
		},
		List:   []int64{1, -(1<<62 + 1), 1<<53 + 3},
		Objs:   []nested{{ID: 1<<60 + 1}},
		Counts: map[string]int64{"a": 1<<53 + 5, "b": 3},
	}
	got, err := ConvertToMapPreservingLargeIntegers(in, nil)
	if err != nil {
		t.Fatalf("ConvertToMapPreservingLargeIntegers() error = %v", err)
	}
	want := map[string]any{
		"id":    json.Number("9007199254740993"),
		"small": float64(7),
		"big":   json.Number("18446744073709551615"),
		"ratio": 0.1,
		"nested": map[string]any{
			"id":  float64(1 << 53),
			"neg": json.Number("-9007199254740993"),
			"f":   2.5,
		},
		"list": []any{float64(1), json.Number("-4611686018427387905"), json.Number("9007199254740995")},
		"objs": []any{map[string]any{"id": json.Number("1152921504606846977"), "neg": float64(0), "f": float64(0)}},
		"counts": map[string]any{
			"a": json.Number("9007199254740997"),
			"b": float64(3),
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("ConvertToMapPreservingLargeIntegers() =\n%#v\nwant\n%#v", got, want)
	}
}

func TestConvertToMapPreservingLargeIntegers_MapInput(t *testing.T) {
	in := map[string]any{
		"id":     int64(1<<53 + 1),
		"u":      uint64(math.MaxUint64 - 1),
		"n":      -3,
		"f":      1e2,
		"nested": map[string]any{"ts": int64(1766000000123456789)},
		"list":   []any{int64(-1<<62 - 1), int64(math.MinInt64), 2.25},
	}
	got, err := ConvertToMapPreservingLargeIntegers(in, nil)
	if err != nil {
		t.Fatalf("ConvertToMapPreservingLargeIntegers() error = %v", err)
	}
	want := map[string]any{
		"id":     json.Number("9007199254740993"),
		"u":      json.Number("18446744073709551614"),
		"n":      float64(-3),
		"f":      float64(100),
		"nested": map[string]any{"ts": json.Number("1766000000123456789")},
		"list":   []any{json.Number("-4611686018427387905"), json.Number("-9223372036854775808"), 2.25},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("ConvertToMapPreservingLargeIntegers() =\n%#v\nwant\n%#v", got, want)
	}
	// The result marshals back to the exact integers.
	b, err := json.Marshal(got)
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}
	if wantJSON := `{"f":100,"id":9007199254740993,"list":[-4611686018427387905,-9223372036854775808,2.25],"n":-3,"nested":{"ts":1766000000123456789},"u":18446744073709551614}`; string(b) != wantJSON {
		t.Errorf("json.Marshal() = %s, want %s", b, wantJSON)
	}
}

func TestConvertToMapPreservingLargeIntegers_NonObjectAndNil(t *testing.T) {
	if _, err := ConvertToMapPreservingLargeIntegers(42, nil); err == nil {
		t.Error("ConvertToMapPreservingLargeIntegers(42) error = nil, want an error for a non-object")
	}
	if _, err := ConvertToMapPreservingLargeIntegers([]int{1}, nil); err == nil {
		t.Error("ConvertToMapPreservingLargeIntegers([]int) error = nil, want an error for a non-object")
	}
	got, err := ConvertToMapPreservingLargeIntegers[map[string]any](nil, nil)
	if err != nil || got != nil {
		t.Errorf("ConvertToMapPreservingLargeIntegers(nil) = %v, %v, want nil, nil", got, err)
	}
}

func TestConvertToMapPreservingLargeIntegers_OutOfFloat64Range(t *testing.T) {
	_, err := ConvertToMapPreservingLargeIntegers(map[string]any{"x": json.RawMessage("1e400")}, nil)
	if err == nil {
		t.Error("ConvertToMapPreservingLargeIntegers(1e400) error = nil, want an out-of-range error")
	}
}

func TestConvertToMapPreservingLargeIntegers_SchemaValidation(t *testing.T) {
	schema := &jsonschema.Schema{
		Type: "object",
		Properties: map[string]*jsonschema.Schema{
			"id": {Type: "integer", Maximum: new(float64(1 << 53))},
		},
	}
	resolved, err := schema.Resolve(nil)
	if err != nil {
		t.Fatal(err)
	}
	// 2^53+1 is above the maximum; rounding it to 2^53 would let it pass.
	if _, err := ConvertToMapPreservingLargeIntegers(map[string]any{"id": int64(1<<53 + 1)}, resolved); err == nil {
		t.Error("ConvertToMapPreservingLargeIntegers(2^53+1, maximum 2^53) error = nil, want a validation error")
	}
	if _, err := ConvertToMapPreservingLargeIntegers(map[string]any{"id": 5}, resolved); err != nil {
		t.Errorf("ConvertToMapPreservingLargeIntegers(5) error = %v, want nil", err)
	}
	if _, err := ConvertToMapPreservingLargeIntegers(map[string]any{"id": "x"}, resolved); err == nil {
		t.Error("ConvertToMapPreservingLargeIntegers(string id) error = nil, want a validation error")
	}
}

// TestConvertToMapPreservingLargeIntegers_ExactFloatWithDifferentDigits checks
// integers that a float64 holds exactly but that encoding/json writes with
// different digits, because it writes the shortest decimal that round-trips
// to the same float64. They keep their original digits as a json.Number, and
// integers that encoding/json writes back unchanged stay float64.
func TestConvertToMapPreservingLargeIntegers_ExactFloatWithDifferentDigits(t *testing.T) {
	in := map[string]any{
		"p60":     int64(1 << 60),
		"n60":     int64(-(1 << 60)),
		"p55":     int64(1 << 55),
		"p59":     int64(1 << 59),
		"p62":     int64(1 << 62),
		"min":     int64(math.MinInt64),
		"p53":     int64(1 << 53),
		"p54":     int64(1 << 54),
		"e18":     int64(1e18),
		"small":   int64(-42),
		"nested":  map[string]any{"id": uint64(1) << 60},
		"list":    []any{int64(1<<60 + 1), int64(1 << 60), int64(1 << 54)},
		"maxint":  int64(math.MaxInt64),
		"ratio":   0.1,
		"wholefl": float64(1 << 60),
	}
	got, err := ConvertToMapPreservingLargeIntegers(in, nil)
	if err != nil {
		t.Fatalf("ConvertToMapPreservingLargeIntegers() error = %v", err)
	}
	want := map[string]any{
		"p60":     json.Number("1152921504606846976"),
		"n60":     json.Number("-1152921504606846976"),
		"p55":     json.Number("36028797018963968"),
		"p59":     json.Number("576460752303423488"),
		"p62":     json.Number("4611686018427387904"),
		"min":     json.Number("-9223372036854775808"),
		"p53":     float64(1 << 53),
		"p54":     float64(1 << 54),
		"e18":     float64(1e18),
		"small":   float64(-42),
		"nested":  map[string]any{"id": json.Number("1152921504606846976")},
		"list":    []any{json.Number("1152921504606846977"), json.Number("1152921504606846976"), float64(1 << 54)},
		"maxint":  json.Number("9223372036854775807"),
		"ratio":   0.1,
		"wholefl": float64(1 << 60),
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("ConvertToMapPreservingLargeIntegers() =\n%#v\nwant\n%#v", got, want)
	}
	// Marshaling the result writes every integer with its original digits.
	b, err := json.Marshal(got)
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}
	wantJSON := `{"e18":1000000000000000000,"list":[1152921504606846977,1152921504606846976,18014398509481984],"maxint":9223372036854775807,"min":-9223372036854775808,"n60":-1152921504606846976,"nested":{"id":1152921504606846976},"p53":9007199254740992,"p54":18014398509481984,"p55":36028797018963968,"p59":576460752303423488,"p60":1152921504606846976,"p62":4611686018427387904,"ratio":0.1,"small":-42,"wholefl":1152921504606847000}`
	if string(b) != wantJSON {
		t.Errorf("json.Marshal() = %s, want %s", b, wantJSON)
	}
}
