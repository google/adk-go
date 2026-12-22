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

package converters_test

import (
	"encoding/json"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/converters"
)

// 2^53 and 2^53+1 are the same float64, so the second is the smallest integer
// a float64 cannot tell from its neighbor.
const (
	beyondFloat64     = int64(1) << 53
	beyondFloat64Next = beyondFloat64 + 1
)

func TestToMapStructureKeepsLargeIntegersExact(t *testing.T) {
	tests := []struct {
		name string
		in   any
		want string
	}{
		{
			name: "integer a float64 cannot hold",
			in:   map[string]any{"account_id": beyondFloat64Next},
			want: `{"account_id":9007199254740993}`,
		},
		{
			name: "unsigned integer beyond int64",
			in:   map[string]any{"account_id": uint64(18446744073709551615)},
			want: `{"account_id":18446744073709551615}`,
		},
		{
			name: "the same digits arriving as a json.Number",
			in:   map[string]any{"account_id": json.Number("9007199254740993")},
			want: `{"account_id":9007199254740993}`,
		},
		{
			name: "nested in a slice",
			in:   map[string]any{"ids": []any{beyondFloat64Next, 1}},
			want: `{"ids":[9007199254740993,1]}`,
		},
		{
			name: "nested in a map",
			in:   map[string]any{"page": map[string]any{"cursor": beyondFloat64Next}},
			want: `{"page":{"cursor":9007199254740993}}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := converters.ToMapStructure(tt.in)
			if err != nil {
				t.Fatalf("ToMapStructure() error = %v", err)
			}
			got, err := json.Marshal(m)
			if err != nil {
				t.Fatalf("json.Marshal() error = %v", err)
			}
			if string(got) != tt.want {
				t.Errorf("ToMapStructure() marshalled to %s, want %s", got, tt.want)
			}
		})
	}
}

func TestToMapStructureNarrowsEverythingElseToFloat64(t *testing.T) {
	// Only a large integer keeps its digits. Everything a float64 writes back
	// unchanged is still a float64, so a caller reading one out of the map is
	// not handed a json.Number by surprise. Checking the type as well as the
	// value is the point: marshaling the map hides the difference, since a
	// json.Number and the float64 it narrows to write the same JSON.
	tests := []struct {
		name string
		in   any
		want float64
	}{
		{name: "an integer a float64 does hold", in: 42, want: 42},
		{name: "the largest integer a float64 tells from its neighbor", in: beyondFloat64, want: 9007199254740992},
		{name: "a fraction a float64 holds", in: 1.5, want: 1.5},
		// No float64 is exactly 23.3, but 23.3 is what both the digits and
		// the float64 are written as, so narrowing loses nothing.
		{name: "a fraction no float64 is exactly", in: 23.3, want: 23.3},
		{name: "a recurring fraction", in: 0.1, want: 0.1},
		// Digits a float64 does not write back, but not an integer: the same
		// number spelled another way, which narrowing has always collapsed.
		{name: "a fraction with a trailing zero", in: json.Number("2.50"), want: 2.5},
		{name: "an integer written with an exponent", in: json.Number("1e3"), want: 1000},
		// Underflow: strconv reports no error and gives zero, and decoding
		// straight into a map has always given zero here too.
		{name: "a fraction no float64 reaches", in: json.Number("1e-324"), want: 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := converters.ToMapStructure(map[string]any{"v": tt.in})
			if err != nil {
				t.Fatalf("ToMapStructure() error = %v", err)
			}
			got, ok := m["v"].(float64)
			if !ok {
				t.Fatalf("m[\"v\"] is %T (%v), want float64", m["v"], m["v"])
			}
			if got != tt.want {
				t.Errorf("m[\"v\"] = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestToMapStructureNarrowsNestedNumbers(t *testing.T) {
	m, err := converters.ToMapStructure(map[string]any{
		"cursor": beyondFloat64Next,
		"page":   map[string]any{"size": 20},
		"ids":    []any{1, 2},
	})
	if err != nil {
		t.Fatalf("ToMapStructure() error = %v", err)
	}
	if _, ok := m["cursor"].(json.Number); !ok {
		t.Errorf("m[\"cursor\"] is %T, want json.Number", m["cursor"])
	}
	// Nested values are narrowed too, rather than left as the json.Number the
	// decode produced.
	if nested := m["page"].(map[string]any)["size"]; !isFloat64(nested) {
		t.Errorf("m[\"page\"][\"size\"] is %T, want float64", nested)
	}
	for i, elem := range m["ids"].([]any) {
		if !isFloat64(elem) {
			t.Errorf("m[\"ids\"][%d] is %T, want float64", i, elem)
		}
	}
}

func isFloat64(v any) bool {
	_, ok := v.(float64)
	return ok
}

func TestToMapStructureFunctionResponseReachesTheWireExact(t *testing.T) {
	// The conversion server/adka2a/v2 runs on every data part it sends.
	fr := &genai.FunctionResponse{
		Name:     "lookup",
		Response: map[string]any{"account_id": beyondFloat64Next},
	}

	m, err := converters.ToMapStructure(fr)
	if err != nil {
		t.Fatalf("ToMapStructure() error = %v", err)
	}
	onTheWire, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}
	if want := `{"name":"lookup","response":{"account_id":9007199254740993}}`; string(onTheWire) != want {
		t.Errorf("function response reached the wire as %s, want %s", onTheWire, want)
	}
}

func TestToMapStructureErrors(t *testing.T) {
	tests := []struct {
		name string
		in   any
	}{
		{name: "not an object", in: 5},
		{name: "a number no float64 holds", in: map[string]any{"x": json.Number("1e400")}},
		{name: "the same number inside a slice", in: map[string]any{"x": []any{json.Number("1e400")}}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// The error is the one json.Unmarshal into a map reports, so a
			// caller matching on it keeps working.
			raw, err := json.Marshal(tt.in)
			if err != nil {
				t.Fatalf("json.Marshal() error = %v", err)
			}
			var plain map[string]any
			want := json.Unmarshal(raw, &plain)
			if want == nil {
				t.Fatalf("json.Unmarshal(%s) did not fail, so there is nothing to match", raw)
			}

			if _, err := converters.ToMapStructure(tt.in); err == nil {
				t.Fatalf("ToMapStructure() succeeded, want error %v", want)
			} else if diff := cmp.Diff(want.Error(), err.Error()); diff != "" {
				t.Errorf("ToMapStructure() error mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToMapStructureDuplicateKeyStillDecodes(t *testing.T) {
	// A raw document can hold the same key twice, and both decodes keep the
	// last one. Decoding into a map parses every value as a float64 as it
	// reads, so it used to reject a document whose discarded duplicate was
	// out of range; reading the digits first does not, and this one now
	// decodes. The map it gives is the one the surviving key says.
	m, err := converters.ToMapStructure(json.RawMessage(`{"x":1e400,"x":1}`))
	if err != nil {
		t.Fatalf("ToMapStructure() error = %v", err)
	}
	if diff := cmp.Diff(map[string]any{"x": float64(1)}, m); diff != "" {
		t.Errorf("ToMapStructure() mismatch (-want +got):\n%s", diff)
	}
}

func TestToMapStructureNull(t *testing.T) {
	// json.Unmarshal of null into a map leaves it nil and reports no error.
	m, err := converters.ToMapStructure(nil)
	if err != nil {
		t.Fatalf("ToMapStructure(nil) error = %v", err)
	}
	if m != nil {
		t.Errorf("ToMapStructure(nil) = %v, want nil", m)
	}
}
