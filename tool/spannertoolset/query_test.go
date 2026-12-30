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

package spannertoolset

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func readStream(t *testing.T, body string) (*resultSet, error) {
	t.Helper()
	return readResultSet(json.NewDecoder(strings.NewReader(body)))
}

const twoStringColumns = `"metadata":{"rowType":{"fields":[{"name":"a","type":{"code":"STRING"}},{"name":"b","type":{"code":"STRING"}}]}}`

func TestReadResultSet(t *testing.T) {
	tests := []struct {
		name     string
		body     string
		wantRows [][]any
	}{
		{
			name:     "rows in one part",
			body:     `[{` + twoStringColumns + `,"values":["1","2","3","4"]}]`,
			wantRows: [][]any{{"1", "2"}, {"3", "4"}},
		},
		{
			name:     "a row across parts",
			body:     `[{` + twoStringColumns + `,"values":["1"]},{"values":["2","3"]},{"values":["4"]}]`,
			wantRows: [][]any{{"1", "2"}, {"3", "4"}},
		},
		{
			name:     "a chunked string",
			body:     `[{` + twoStringColumns + `,"values":["1","ab"],"chunkedValue":true},{"values":["cd"]}]`,
			wantRows: [][]any{{"1", "abcd"}},
		},
		{
			name:     "a value chunked over three parts",
			body:     `[{` + twoStringColumns + `,"values":["1","a"],"chunkedValue":true},{"values":["b"],"chunkedValue":true},{"values":["c","x","y"]}]`,
			wantRows: [][]any{{"1", "abc"}, {"x", "y"}},
		},
		{
			name:     "a part without values inside a chunked value",
			body:     `[{` + twoStringColumns + `,"values":["1","ab"],"chunkedValue":true},{},{"values":["cd"]}]`,
			wantRows: [][]any{{"1", "abcd"}},
		},
		{
			name:     "a null",
			body:     `[{` + twoStringColumns + `,"values":["1",null]}]`,
			wantRows: [][]any{{"1", nil}},
		},
		{
			name:     "no rows",
			body:     `[{` + twoStringColumns + `}]`,
			wantRows: nil,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rs, err := readStream(t, tc.body)
			if err != nil {
				t.Fatalf("readResultSet() error = %v", err)
			}
			if diff := cmp.Diff(tc.wantRows, rs.rows); diff != "" {
				t.Errorf("rows mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestReadResultSet_Errors(t *testing.T) {
	tests := []struct {
		name string
		body string
		want string
	}{
		{"not an array", `{"values":[]}`, "malformed Spanner query response"},
		{"empty body", ``, "malformed Spanner query response"},
		{"undecodable part", `[{"values":}]`, "decoding the Spanner query response"},
		{"error after rows", `[{` + twoStringColumns + `,"values":["1","2"]},{"error":{"code":3,"message":"Division by zero"}}]`, "Division by zero"},
		{"ends inside a row", `[{` + twoStringColumns + `,"values":["1"]}]`, "ended in the middle of a row"},
		{"ends inside a chunked value", `[{` + twoStringColumns + `,"values":["1","a"],"chunkedValue":true}]`, "ended in the middle of a row"},
		{"ends inside a chunked first value", `[{` + twoStringColumns + `,"values":["a"],"chunkedValue":true}]`, "ended in the middle of a row"},
		{"chunks that cannot merge", `[{` + twoStringColumns + `,"values":["1","a"],"chunkedValue":true},{"values":[2]}]`, "cannot merge chunked Spanner values"},
		{"value of the wrong type", `[{` + twoStringColumns + `,"values":["1",true]}]`, "column 1: invalid Spanner STRING value"},
		{"unsupported type", `[{"metadata":{"rowType":{"fields":[{"name":"n","type":{"code":"INT64"}}]}},"values":["1"]}]`, "column 0: unsupported Spanner type INT64"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := readStream(t, tc.body)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("readResultSet() error = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestMergeChunks(t *testing.T) {
	tests := []struct {
		name string
		a, b any
		want any
	}{
		{"strings", "ab", "cd", "abcd"},
		{"lists of strings merge the edge", []any{"a", "b"}, []any{"c", "d"}, []any{"a", "bc", "d"}},
		{"lists of numbers concatenate", []any{1.0, 2.0}, []any{3.0}, []any{1.0, 2.0, 3.0}},
		{"nested lists", []any{[]any{"a", "b"}}, []any{[]any{"c"}, []any{"d"}}, []any{[]any{"a", "bc"}, []any{"d"}}},
		{"empty first list", []any{}, []any{"a"}, []any{"a"}},
		{"empty second list", []any{"a"}, []any{}, []any{"a"}},
		{"a null edge is not merged", []any{"a", nil}, []any{"b"}, []any{"a", nil, "b"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := mergeChunks(tc.a, tc.b)
			if err != nil {
				t.Fatalf("mergeChunks() error = %v", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("mergeChunks() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestMergeChunks_DoesNotChangeFirstList(t *testing.T) {
	a := make([]any, 2, 4)
	a[0], a[1] = "a", "b"
	if _, err := mergeChunks(a, []any{"c", "d"}); err != nil {
		t.Fatalf("mergeChunks() error = %v", err)
	}
	if diff := cmp.Diff([]any{"a", "b"}, a); diff != "" {
		t.Errorf("first list changed (-want +got):\n%s", diff)
	}
}

func TestMergeChunks_Errors(t *testing.T) {
	tests := []struct {
		name string
		a, b any
	}{
		{"string and number", "a", 1.0},
		{"list and string", []any{"a"}, "b"},
		{"number", 1.0, 2.0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got, err := mergeChunks(tc.a, tc.b); err == nil {
				t.Errorf("mergeChunks() = %v, want an error", got)
			}
		})
	}
}
