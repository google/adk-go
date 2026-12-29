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
	"math"
	"reflect"
	"strings"
	"testing"

	"google.golang.org/genai"
)

func TestMatchType(t *testing.T) {
	tests := []struct {
		name      string
		value     any
		schema    *genai.Schema
		isInput   bool
		wantMatch bool
		wantErr   bool
	}{
		{
			name:      "nil schema",
			value:     "test",
			schema:    nil,
			isInput:   true,
			wantMatch: false,
			wantErr:   true,
		},
		{
			name:      "nil value",
			value:     nil,
			schema:    &genai.Schema{Type: genai.TypeString},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "nil value not nullable",
			value:     nil,
			schema:    &genai.Schema{Type: genai.TypeString, Nullable: new(false)},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "nil value nullable",
			value:     nil,
			schema:    &genai.Schema{Type: genai.TypeString, Nullable: new(true)},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "string match",
			value:     "test",
			schema:    &genai.Schema{Type: genai.TypeString},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "string mismatch",
			value:     123.0,
			schema:    &genai.Schema{Type: genai.TypeString},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer match",
			value:     123.0,
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "integer mismatch float",
			value:     123.45,
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer mismatch type",
			value:     "123",
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "number match",
			value:     123.45,
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "number mismatch",
			value:     "123.45",
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer int",
			value:     5,
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "integer int64",
			value:     int64(5),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "integer uint",
			value:     uint(5),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "integer float32 integral",
			value:     float32(5),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "integer float32 fractional",
			value:     float32(5.5),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer json.Number integral",
			value:     json.Number("5"),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "integer json.Number integral float form",
			value:     json.Number("5.0"),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "integer json.Number fractional",
			value:     json.Number("5.5"),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer float32 +Inf",
			value:     float32(math.Inf(1)),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer float32 -Inf",
			value:     float32(math.Inf(-1)),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer float64 +Inf",
			value:     math.Inf(1),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer float64 NaN",
			value:     math.NaN(),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer json.Number exponent form",
			value:     json.Number("2e3"),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "integer json.Number negative exponent integral",
			value:     json.Number("120e-1"),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "integer json.Number rounds to integer",
			value:     json.Number("1.0000000000000001"),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer json.Number large fractional",
			value:     json.Number("9007199254740992.5"),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer json.Number underflows to zero",
			value:     json.Number("1e-400"),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "integer json.Number zero with exponent",
			value:     json.Number("0.0e-400"),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "integer json.Number invalid",
			value:     json.Number("abc"),
			schema:    &genai.Schema{Type: genai.TypeInteger},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "number int",
			value:     5,
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "number uint64",
			value:     uint64(5),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "number float32",
			value:     float32(5.5),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "number json.Number fractional",
			value:     json.Number("5.5"),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "number json.Number invalid",
			value:     json.Number("abc"),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "number float32 +Inf",
			value:     float32(math.Inf(1)),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "number float32 -Inf",
			value:     float32(math.Inf(-1)),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "number float32 NaN",
			value:     float32(math.NaN()),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "number float64 +Inf",
			value:     math.Inf(1),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "number float64 -Inf",
			value:     math.Inf(-1),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "number float64 NaN",
			value:     math.NaN(),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "number json.Number NaN",
			value:     json.Number("NaN"),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "number json.Number Inf",
			value:     json.Number("Inf"),
			schema:    &genai.Schema{Type: genai.TypeNumber},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "boolean match",
			value:     true,
			schema:    &genai.Schema{Type: genai.TypeBoolean},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "boolean mismatch",
			value:     "true",
			schema:    &genai.Schema{Type: genai.TypeBoolean},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "array match",
			value:     []any{"a", "b"},
			schema:    &genai.Schema{Type: genai.TypeArray, Items: &genai.Schema{Type: genai.TypeString}},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "array mismatch type",
			value:     "not an array",
			schema:    &genai.Schema{Type: genai.TypeArray, Items: &genai.Schema{Type: genai.TypeString}},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "array mismatch item type",
			value:     []any{"a", 1.0},
			schema:    &genai.Schema{Type: genai.TypeArray, Items: &genai.Schema{Type: genai.TypeString}},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "array missing items",
			value:     []any{"a", "b"},
			schema:    &genai.Schema{Type: genai.TypeArray},
			isInput:   true,
			wantMatch: false,
			wantErr:   true,
		},
		{
			name:      "object match",
			value:     map[string]any{"foo": "bar"},
			schema:    &genai.Schema{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"foo": {Type: genai.TypeString}}},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "object mismatch type",
			value:     "not an object",
			schema:    &genai.Schema{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"foo": {Type: genai.TypeString}}},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "object mismatch property type",
			value:     map[string]any{"foo": 123.0},
			schema:    &genai.Schema{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"foo": {Type: genai.TypeString}}},
			isInput:   true,
			wantMatch: false,
			wantErr:   true, // This will fail ValidateMapOnSchema, which returns error
		},
		{
			name:      "anyOf matches first branch",
			value:     "abc",
			schema:    &genai.Schema{AnyOf: []*genai.Schema{{Type: genai.TypeString}, {Type: genai.TypeInteger}}},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "anyOf matches second branch",
			value:     7.0,
			schema:    &genai.Schema{AnyOf: []*genai.Schema{{Type: genai.TypeString}, {Type: genai.TypeInteger}}},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "anyOf matches no branch",
			value:     true,
			schema:    &genai.Schema{AnyOf: []*genai.Schema{{Type: genai.TypeString}, {Type: genai.TypeInteger}}},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "anyOf with null branch accepts nil",
			value:     nil,
			schema:    &genai.Schema{AnyOf: []*genai.Schema{{Type: genai.TypeString}, {Type: genai.TypeNULL}}},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "anyOf without null branch rejects nil",
			value:     nil,
			schema:    &genai.Schema{AnyOf: []*genai.Schema{{Type: genai.TypeString}, {Type: genai.TypeInteger}}},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "nullable anyOf accepts nil",
			value:     nil,
			schema:    &genai.Schema{AnyOf: []*genai.Schema{{Type: genai.TypeString}}, Nullable: new(true)},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:  "anyOf object branches match second",
			value: map[string]any{"text": "hi"},
			schema: &genai.Schema{AnyOf: []*genai.Schema{
				{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"url": {Type: genai.TypeString}}, Required: []string{"url"}},
				{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"text": {Type: genai.TypeString}}, Required: []string{"text"}},
			}},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:  "anyOf object branches match none",
			value: map[string]any{"other": "hi"},
			schema: &genai.Schema{AnyOf: []*genai.Schema{
				{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"url": {Type: genai.TypeString}}, Required: []string{"url"}},
				{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"text": {Type: genai.TypeString}}, Required: []string{"text"}},
			}},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:  "anyOf array items",
			value: []any{"a", 1.0, nil},
			schema: &genai.Schema{Type: genai.TypeArray, Items: &genai.Schema{AnyOf: []*genai.Schema{
				{Type: genai.TypeString}, {Type: genai.TypeInteger}, {Type: genai.TypeNULL},
			}}},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:  "anyOf array items mismatch",
			value: []any{"a", 1.5},
			schema: &genai.Schema{Type: genai.TypeArray, Items: &genai.Schema{AnyOf: []*genai.Schema{
				{Type: genai.TypeString}, {Type: genai.TypeInteger},
			}}},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "anyOf with unspecified type",
			value:     "abc",
			schema:    &genai.Schema{Type: genai.TypeUnspecified, AnyOf: []*genai.Schema{{Type: genai.TypeString}}},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			// The value fails both anyOf branches, but Type alone decides.
			name:  "typed schema ignores anyOf",
			value: map[string]any{},
			schema: &genai.Schema{
				Type:       genai.TypeObject,
				Properties: map[string]*genai.Schema{"a": {Type: genai.TypeString}, "b": {Type: genai.TypeString}},
				AnyOf:      []*genai.Schema{{Required: []string{"a"}}, {Required: []string{"b"}}},
			},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "null match",
			value:     nil,
			schema:    &genai.Schema{Type: genai.TypeNULL},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
		{
			name:      "null mismatch",
			value:     "test",
			schema:    &genai.Schema{Type: genai.TypeNULL},
			isInput:   true,
			wantMatch: false,
			wantErr:   false,
		},
		{
			name:      "no type and no anyOf",
			value:     "test",
			schema:    &genai.Schema{},
			isInput:   true,
			wantMatch: false,
			wantErr:   true,
		},
		{
			name:      "unsupported type",
			value:     123,
			schema:    &genai.Schema{Type: "UNSUPPORTED"},
			isInput:   true,
			wantMatch: false,
			wantErr:   true,
		},
		{
			name:      "lowercase type in schema",
			value:     "test",
			schema:    &genai.Schema{Type: "string"},
			isInput:   true,
			wantMatch: true,
			wantErr:   false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotMatch, err := matchType(tt.value, tt.schema, tt.isInput)
			if (err != nil) != tt.wantErr {
				t.Errorf("matchType() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if gotMatch != tt.wantMatch {
				t.Errorf("matchType() = %v, want %v", gotMatch, tt.wantMatch)
			}
		})
	}
}

func TestValidateMapOnSchema(t *testing.T) {
	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"str_field": {Type: genai.TypeString},
			"int_field": {Type: genai.TypeInteger},
		},
		Required: []string{"str_field"},
	}
	schemaNilProps := &genai.Schema{
		Type: genai.TypeObject,
	}

	tests := []struct {
		name    string
		args    map[string]any
		schema  *genai.Schema
		isInput bool
		wantErr bool
	}{
		{
			name:    "valid map",
			args:    map[string]any{"str_field": "hello", "int_field": 123.0},
			schema:  schema,
			isInput: true,
			wantErr: false,
		},
		{
			name:    "valid map with only required fields",
			args:    map[string]any{"str_field": "hello"},
			schema:  schema,
			isInput: true,
			wantErr: false,
		},
		{
			name:    "missing required field",
			args:    map[string]any{"int_field": 123.0},
			schema:  schema,
			isInput: true,
			wantErr: true,
		},
		{
			name:    "extra field",
			args:    map[string]any{"str_field": "hello", "extra": "field"},
			schema:  schema,
			isInput: true,
			wantErr: true,
		},
		{
			name:    "type mismatch",
			args:    map[string]any{"str_field": 123.0},
			schema:  schema,
			isInput: true,
			wantErr: true,
		},
		{
			name:    "nil schema",
			args:    map[string]any{"str_field": "hello"},
			schema:  nil,
			isInput: true,
			wantErr: true,
		},
		{
			name:    "nil properties and no args",
			args:    map[string]any{},
			schema:  schemaNilProps,
			isInput: true,
			wantErr: false,
		},
		{
			name:    "nil properties and some args",
			args:    map[string]any{"some": "arg"},
			schema:  schemaNilProps,
			isInput: true,
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := ValidateMapOnSchema(tt.args, tt.schema, tt.isInput); (err != nil) != tt.wantErr {
				t.Errorf("ValidateMapOnSchema() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestValidateMapOnSchema_AnyOfMismatchOmitsValue(t *testing.T) {
	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"id": {AnyOf: []*genai.Schema{{Type: genai.TypeInteger}, {Type: genai.TypeBoolean}}},
		},
	}
	err := ValidateMapOnSchema(map[string]any{"id": "secret-value"}, schema, false)
	if err == nil {
		t.Fatal("ValidateMapOnSchema() succeeded unexpectedly, want error")
	}
	if strings.Contains(err.Error(), "secret-value") {
		t.Error("ValidateMapOnSchema() error contains the argument value")
	}
}

func TestValidateOutputSchema(t *testing.T) {
	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"result": {Type: genai.TypeString},
		},
		Required: []string{"result"},
	}

	tests := []struct {
		name       string
		output     string
		schema     *genai.Schema
		wantOutput map[string]any
		wantErr    bool
	}{
		{
			name:       "valid output",
			output:     `{"result": "success"}`,
			schema:     schema,
			wantOutput: map[string]any{"result": "success"},
			wantErr:    false,
		},
		{
			name:       "invalid json",
			output:     `{"result": "success"`,
			schema:     schema,
			wantOutput: nil,
			wantErr:    true,
		},
		{
			name:       "schema mismatch",
			output:     `{"wrong_key": "failure"}`,
			schema:     schema,
			wantOutput: nil,
			wantErr:    true,
		},
		{
			name:       "nil schema",
			output:     `{"result": "success"}`,
			schema:     nil,
			wantOutput: nil,
			wantErr:    true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotOutput, err := ValidateOutputSchema(tt.output, tt.schema)
			if (err != nil) != tt.wantErr {
				t.Errorf("ValidateOutputSchema() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !tt.wantErr && !reflect.DeepEqual(gotOutput, tt.wantOutput) {
				t.Errorf("ValidateOutputSchema() = %v, want %v", gotOutput, tt.wantOutput)
			}
		})
	}
}

func TestValidateOutput(t *testing.T) {
	city := map[string]*genai.Schema{"city": {Type: genai.TypeString}}
	nilMap := map[string]any(nil)
	tests := []struct {
		name    string
		schema  *genai.Schema
		output  string
		want    any
		wantErr bool
	}{
		{name: "object", schema: &genai.Schema{Type: genai.TypeObject, Properties: city}, output: `{"city":"Paris"}`, want: map[string]any{"city": "Paris"}},
		{name: "object null", schema: &genai.Schema{Type: genai.TypeObject, Properties: city}, output: `null`, want: nilMap},
		{name: "lowercase object null", schema: &genai.Schema{Type: "object", Properties: city}, output: `null`, want: nilMap},
		{name: "unspecified type null", schema: &genai.Schema{Type: genai.TypeUnspecified, Properties: city}, output: `null`, want: nilMap},
		{name: "unset type null", schema: &genai.Schema{Properties: city}, output: `null`, want: nilMap},
		{
			name:   "unset type with properties and anyOf",
			schema: &genai.Schema{Properties: city, AnyOf: []*genai.Schema{{Required: []string{"city"}}}},
			output: `{"city":"Paris"}`,
			want:   map[string]any{"city": "Paris"},
		},
		{name: "anyOf", schema: &genai.Schema{AnyOf: []*genai.Schema{{Type: genai.TypeString}}}, output: `"a"`, want: "a"},
		{name: "anyOf without a match", schema: &genai.Schema{AnyOf: []*genai.Schema{{Type: genai.TypeString}}}, output: `{}`, wantErr: true},
		{name: "string", schema: &genai.Schema{Type: genai.TypeString}, output: `"a"`, want: "a"},
		{name: "string mismatch", schema: &genai.Schema{Type: genai.TypeString}, output: `1`, wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ValidateOutput(tc.output, tc.schema)
			if (err != nil) != tc.wantErr {
				t.Fatalf("ValidateOutput() error = %v, wantErr %v", err, tc.wantErr)
			}
			if !tc.wantErr && !reflect.DeepEqual(got, tc.want) {
				t.Errorf("ValidateOutput() = %#v, want %#v", got, tc.want)
			}
		})
	}
}
