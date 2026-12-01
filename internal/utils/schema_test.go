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
	"reflect"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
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

func TestValidateOutputSchemaValue(t *testing.T) {
	tests := []struct {
		name           string
		output         string
		schema         *genai.Schema
		want           any
		wantErrSubstr  string
		forbidInErrStr string
	}{
		{
			name:   "typeless_object_with_properties",
			output: `{"k": "v"}`,
			schema: &genai.Schema{
				Properties: map[string]*genai.Schema{
					"k": {Type: genai.TypeString},
				},
				Required: []string{"k"},
			},
			want: map[string]any{"k": "v"},
		},
		{
			name:   "typeless_object_with_required_only_missing_key",
			output: `{}`,
			schema: &genai.Schema{
				Required: []string{"k"},
			},
			wantErrSubstr: `"output" args does not contain required key`,
		},
		{
			name:   "typeless_object_array_mismatch",
			output: `[1, 2]`,
			schema: &genai.Schema{
				Properties: map[string]*genai.Schema{
					"k": {Type: genai.TypeString},
				},
			},
			wantErrSubstr: "output type mismatch",
		},
		{
			name:   "typeless_nullable_object_null_accepted",
			output: "null",
			schema: &genai.Schema{
				Properties: map[string]*genai.Schema{
					"k": {Type: genai.TypeString},
				},
				Nullable: new(true),
			},
			want: nil,
		},
		{
			name:   "array_of_objects",
			output: `[{"item": "a"}, {"item": "b"}]`,
			schema: &genai.Schema{
				Type: genai.TypeArray,
				Items: &genai.Schema{
					Type: genai.TypeObject,
					Properties: map[string]*genai.Schema{
						"item": {Type: genai.TypeString},
					},
					Required: []string{"item"},
				},
			},
			want: []any{
				map[string]any{"item": "a"},
				map[string]any{"item": "b"},
			},
		},
		{
			name:   "empty_array",
			output: "[]",
			schema: &genai.Schema{
				Type:  genai.TypeArray,
				Items: &genai.Schema{Type: genai.TypeString},
			},
			want: []any{},
		},
		{
			name:   "scalar_string",
			output: `"hello"`,
			schema: &genai.Schema{Type: genai.TypeString},
			want:   "hello",
		},
		{
			name:   "scalar_integer",
			output: "42",
			schema: &genai.Schema{Type: genai.TypeInteger},
			want:   float64(42),
		},
		{
			name:   "scalar_number",
			output: "3.5",
			schema: &genai.Schema{Type: genai.TypeNumber},
			want:   float64(3.5),
		},
		{
			name:   "scalar_boolean",
			output: "true",
			schema: &genai.Schema{Type: genai.TypeBoolean},
			want:   true,
		},
		{
			name:   "explicit_object_nullable_null_accepted",
			output: "null",
			schema: &genai.Schema{
				Type: genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"k": {Type: genai.TypeString},
				},
				Nullable: new(true),
			},
			want: nil,
		},
		{
			name:   "non_nullable_null_rejected",
			output: "null",
			schema: &genai.Schema{
				Type: genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"k": {Type: genai.TypeString},
				},
			},
			wantErrSubstr: "output type mismatch",
		},
		{
			name:          "nil_schema",
			output:        `{}`,
			schema:        nil,
			wantErrSubstr: "schema cannot be nil",
		},
		{
			name:          "empty_output_invalid_json",
			output:        "",
			schema:        &genai.Schema{Type: genai.TypeString},
			wantErrSubstr: "failed to parse output JSON",
		},
		{
			name:   "array_item_mismatch",
			output: `["ok", 9]`,
			schema: &genai.Schema{
				Type:  genai.TypeArray,
				Items: &genai.Schema{Type: genai.TypeString},
			},
			wantErrSubstr: "output type mismatch",
		},
		{
			name:          "array_missing_items",
			output:        `[]`,
			schema:        &genai.Schema{Type: genai.TypeArray},
			wantErrSubstr: "array schema missing items definition",
		},
		{
			name:          "empty_schema_unsupported_type",
			output:        `{}`,
			schema:        &genai.Schema{},
			wantErrSubstr: "unsupported type",
		},
		{
			name:           "root_scalar_mismatch_omits_payload",
			output:         `"TOP_SECRET_TEXT"`,
			schema:         &genai.Schema{Type: genai.TypeInteger},
			wantErrSubstr:  "output type mismatch, expected schema type INTEGER, got value of type string",
			forbidInErrStr: "TOP_SECRET_TEXT",
		},
		{
			name:   "object_property_mismatch_omits_payload",
			output: `{"k": "TOP_SECRET_TEXT"}`,
			schema: &genai.Schema{
				Type: genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"k": {Type: genai.TypeInteger},
				},
			},
			wantErrSubstr:  "type mismatch, expected schema type INTEGER, got value of type string",
			forbidInErrStr: "TOP_SECRET_TEXT",
		},
		{
			name:   "array_of_objects_property_mismatch_omits_payload",
			output: `[{"k": "TOP_SECRET_TEXT"}]`,
			schema: &genai.Schema{
				Type: genai.TypeArray,
				Items: &genai.Schema{
					Type: genai.TypeObject,
					Properties: map[string]*genai.Schema{
						"k": {Type: genai.TypeInteger},
					},
				},
			},
			wantErrSubstr:  "array item 0:",
			forbidInErrStr: "TOP_SECRET_TEXT",
		},
		{
			name:   "fenced_json_object_with_lang",
			output: "```json\n{\"k\": \"v\"}\n```",
			schema: &genai.Schema{
				Type: genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"k": {Type: genai.TypeString},
				},
				Required: []string{"k"},
			},
			want: map[string]any{"k": "v"},
		},
		{
			name:   "fenced_json_array_without_lang",
			output: "```\n[\"a\", \"b\"]\n```",
			schema: &genai.Schema{
				Type:  genai.TypeArray,
				Items: &genai.Schema{Type: genai.TypeString},
			},
			want: []any{"a", "b"},
		},
		{
			name:   "fenced_json_with_surrounding_whitespace_and_crlf",
			output: "  \r\n```JSON  \r\n{\"k\": \"v\"}\r\n```  \n",
			schema: &genai.Schema{
				Type: genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"k": {Type: genai.TypeString},
				},
			},
			want: map[string]any{"k": "v"},
		},
		{
			name:          "unclosed_fence_rejected",
			output:        "```json\n{\"k\": \"v\"}",
			schema:        &genai.Schema{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"k": {Type: genai.TypeString}}},
			wantErrSubstr: "failed to parse output JSON",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var before *genai.Schema
			if tt.schema != nil {
				cp := *tt.schema
				if tt.schema.Nullable != nil {
					n := *tt.schema.Nullable
					cp.Nullable = &n
				}
				if tt.schema.Properties != nil {
					cp.Properties = make(map[string]*genai.Schema, len(tt.schema.Properties))
					for k, v := range tt.schema.Properties {
						if v != nil {
							vcp := *v
							cp.Properties[k] = &vcp
						} else {
							cp.Properties[k] = nil
						}
					}
				}
				if tt.schema.Required != nil {
					cp.Required = append([]string(nil), tt.schema.Required...)
				}
				if tt.schema.Items != nil {
					icp := *tt.schema.Items
					cp.Items = &icp
				}
				before = &cp
			}

			got, err := ValidateOutputSchemaValue(tt.output, tt.schema)
			if diff := cmp.Diff(before, tt.schema); diff != "" {
				t.Errorf("ValidateOutputSchemaValue() mutated input schema (-before +after):\n%s", diff)
			}

			if tt.wantErrSubstr != "" {
				if err == nil {
					t.Fatalf("ValidateOutputSchemaValue() error = nil, want error containing %q", tt.wantErrSubstr)
				}
				if got != nil {
					t.Errorf("ValidateOutputSchemaValue() = %#v, want nil on error", got)
				}
				if !strings.Contains(err.Error(), tt.wantErrSubstr) {
					t.Errorf("ValidateOutputSchemaValue() error = %q, want substring %q", err.Error(), tt.wantErrSubstr)
				}
				if tt.forbidInErrStr != "" && strings.Contains(err.Error(), tt.forbidInErrStr) {
					t.Errorf("ValidateOutputSchemaValue() error leaked forbidden text %q", tt.forbidInErrStr)
				}
				return
			}

			if err != nil {
				t.Fatalf("ValidateOutputSchemaValue() unexpected error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("ValidateOutputSchemaValue() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
