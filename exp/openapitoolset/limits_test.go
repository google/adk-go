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

package openapitoolset

import (
	"errors"
	"math"
	"strings"
	"testing"
)

func TestBudgetSpend(t *testing.T) {
	errSpent := errors.New("spent")
	for _, tc := range []struct {
		name  string
		spend []amount
		want  []error
	}{
		{name: "up to the limit", spend: []amount{{2, 5}, {1, 5}}, want: []error{nil, nil}},
		{name: "one node past", spend: []amount{{3, 0}, {1, 0}}, want: []error{nil, errSpent}},
		{name: "one byte past", spend: []amount{{0, 10}, {0, 1}}, want: []error{nil, errSpent}},
		{name: "stays spent", spend: []amount{{4, 0}, {0, 0}, {0, 0}}, want: []error{errSpent, errSpent, errSpent}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := &budget{left: amount{nodes: 3, bytes: 10}, err: errSpent}
			for i, a := range tc.spend {
				if err := b.spend(a); err != tc.want[i] {
					t.Errorf("spend #%d %+v = %v, want %v", i, a, err, tc.want[i])
				}
			}
		})
	}
}

func TestLimitErrorsWrapSpecTooLarge(t *testing.T) {
	lim := newSpecLimits()
	for _, err := range []error{lim.aliases.err, lim.schemas.err} {
		if !errors.Is(err, errSpecTooLarge) {
			t.Errorf("%v does not wrap errSpecTooLarge", err)
		}
	}
}

// TestParseSpecSharesSchemaBudget checks that the schema budget is spent by
// all operations of a spec together, not given anew to each: three operations
// whose arguments hold 4 schema nodes each fit a budget of 12 and fail one of
// 11, at the third operation, though each alone is far under it.
func TestParseSpecSharesSchemaBudget(t *testing.T) {
	op := func(id string) string {
		return `{"operationId": "` + id + `", "parameters": [{"name": "q", "in": "query", "schema":
      {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}, "c": {"type": "string"}}}}],
      "responses": {"200": {"description": "ok"}}}`
	}
	spec := `{"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": {
    "/a": {"get": ` + op("a") + `}, "/b": {"get": ` + op("b") + `}, "/c": {"get": ` + op("c") + `}}}`
	parse := func(nodes int) error {
		lim := newSpecLimits()
		doc, err := loadSpec([]byte(spec), lim)
		if err != nil {
			t.Fatal(err)
		}
		lim.schemas.left = amount{nodes: nodes, bytes: math.MaxInt}
		_, err = parseSpec(doc, false, lim)
		return err
	}
	if err := parse(12); err != nil {
		t.Errorf("parseSpec with 12 nodes left: %v, want nil", err)
	}
	err := parse(11)
	if !errors.Is(err, errSchemasTooLarge) || !strings.HasPrefix(err.Error(), "GET /c:") {
		t.Errorf("parseSpec with 11 nodes left: %v, want errSchemasTooLarge at GET /c", err)
	}
}
