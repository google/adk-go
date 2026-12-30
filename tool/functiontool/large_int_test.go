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

package functiontool_test

import (
	"bytes"
	"encoding/json"
	"math"
	"reflect"
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// TestFunctionTool_LargeIntegersKeptExact checks that integers beyond 2^53 in
// struct and map results reach the caller with their exact value, as a
// json.Number, while every other number stays a float64.
func TestFunctionTool_LargeIntegersKeptExact(t *testing.T) {
	type inner struct {
		TS  int64   `json:"ts"`
		Val float64 `json:"val"`
	}
	type record struct {
		ID     int64            `json:"id"`
		Count  int              `json:"count"`
		Neg    int64            `json:"neg"`
		Big    uint64           `json:"big"`
		Ratio  float64          `json:"ratio"`
		Inner  inner            `json:"inner"`
		List   []int64          `json:"list"`
		Items  []inner          `json:"items"`
		Lookup map[string]int64 `json:"lookup"`
	}
	rec := record{
		ID:     1<<53 + 1,
		Count:  3,
		Neg:    -(1<<53 + 1),
		Big:    math.MaxUint64,
		Ratio:  0.25,
		Inner:  inner{TS: 1766000000123456789, Val: 1.5},
		List:   []int64{2, 1<<53 + 3},
		Items:  []inner{{TS: -(1 << 60) - 1}},
		Lookup: map[string]int64{"k": 1<<53 + 7, "small": 1},
	}
	wantRecord := map[string]any{
		"id":    json.Number("9007199254740993"),
		"count": float64(3),
		"neg":   json.Number("-9007199254740993"),
		"big":   json.Number("18446744073709551615"),
		"ratio": 0.25,
		"inner": map[string]any{"ts": json.Number("1766000000123456789"), "val": 1.5},
		"list":  []any{float64(2), json.Number("9007199254740995")},
		"items": []any{map[string]any{"ts": json.Number("-1152921504606846977"), "val": float64(0)}},
		"lookup": map[string]any{
			"k":     json.Number("9007199254740999"),
			"small": float64(1),
		},
	}
	m := map[string]any{
		"id":     int64(1<<53 + 1),
		"u":      uint64(1<<63 + 1),
		"nested": map[string]any{"neg": int64(-(1<<53 + 9)), "f": 2.5},
		"list":   []any{int64(1<<53 + 11), 4},
	}
	wantMap := map[string]any{
		"id":     json.Number("9007199254740993"),
		"u":      json.Number("9223372036854775809"),
		"nested": map[string]any{"neg": json.Number("-9007199254741001"), "f": 2.5},
		"list":   []any{json.Number("9007199254741003"), float64(4)},
	}

	run := func(t *testing.T, tl tool.Tool) map[string]any {
		t.Helper()
		ft, ok := tl.(toolinternal.FunctionTool)
		if !ok {
			t.Fatalf("%T does not implement toolinternal.FunctionTool", tl)
		}
		got, err := ft.Run(createToolContext(t), map[string]any{})
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		return got
	}

	t.Run("struct_result", func(t *testing.T) {
		tl, err := functiontool.New(functiontool.Config{Name: "lookup", Description: "d"},
			func(agent.Context, struct{}) (record, error) { return rec, nil })
		if err != nil {
			t.Fatal(err)
		}
		got := run(t, tl)
		if !reflect.DeepEqual(got, wantRecord) {
			t.Errorf("Run() = %#v, want %#v", got, wantRecord)
		}
		b, err := json.Marshal(got)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Contains(b, []byte("\"id\":9007199254740993,")) {
			t.Errorf("json.Marshal(Run()) = %s, want it to contain id 9007199254740993", b)
		}
	})

	t.Run("pointer_to_struct_result", func(t *testing.T) {
		tl, err := functiontool.New(functiontool.Config{Name: "lookup", Description: "d"},
			func(agent.Context, struct{}) (*record, error) { return &rec, nil })
		if err != nil {
			t.Fatal(err)
		}
		if got := run(t, tl); !reflect.DeepEqual(got, wantRecord) {
			t.Errorf("Run() = %#v, want %#v", got, wantRecord)
		}
	})

	t.Run("map_result", func(t *testing.T) {
		tl, err := functiontool.New(functiontool.Config{Name: "lookup", Description: "d"},
			func(agent.Context, struct{}) (map[string]any, error) { return m, nil })
		if err != nil {
			t.Fatal(err)
		}
		if got := run(t, tl); !reflect.DeepEqual(got, wantMap) {
			t.Errorf("Run() = %#v, want %#v", got, wantMap)
		}
	})

	t.Run("bare_int64_result_still_wrapped", func(t *testing.T) {
		tl, err := functiontool.New(functiontool.Config{Name: "lookup", Description: "d"},
			func(agent.Context, struct{}) (int64, error) { return 1<<53 + 1, nil })
		if err != nil {
			t.Fatal(err)
		}
		want := map[string]any{"result": int64(1<<53 + 1)}
		if got := run(t, tl); !reflect.DeepEqual(got, want) {
			t.Errorf("Run() = %#v, want %#v", got, want)
		}
	})
}
