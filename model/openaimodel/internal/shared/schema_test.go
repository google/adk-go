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

package shared

import (
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/schemautil"
)

func TestSchemaToMap(t *testing.T) {
	tests := []struct {
		name    string
		schema  *genai.Schema
		wantErr bool
		want    map[string]any
	}{
		{
			name:   "nil schema",
			schema: nil,
			want:   nil,
		},
		{
			name:   "string type",
			schema: &genai.Schema{Type: genai.TypeString},
			want:   map[string]any{"type": "string"}, // Marshals as "STRING" if using standard json, but we lower it
		},
		{
			name: "literal type fields",
			schema: &genai.Schema{
				Type:       genai.TypeObject,
				Properties: map[string]*genai.Schema{"type": {Type: genai.TypeString}},
				Default:    map[string]any{"type": "HTTP"},
				Example:    map[string]any{"type": "HTTPS"},
			},
			want: map[string]any{
				"type":       "object",
				"properties": map[string]any{"type": map[string]any{"type": "string"}},
				"default":    map[string]any{"type": "HTTP"},
				"example":    map[string]any{"type": "HTTPS"},
			},
		},
		{
			name: "nullable property",
			schema: &genai.Schema{
				Type:       genai.TypeObject,
				Properties: map[string]*genai.Schema{"note": {Type: genai.TypeString, Nullable: new(true)}},
			},
			want: map[string]any{
				"type":       "object",
				"properties": map[string]any{"note": map[string]any{"type": []any{"string", "null"}}},
			},
		},
		{
			name:    "invalid type",
			schema:  &genai.Schema{Example: make(chan int)},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := SchemaToMap(tc.schema)
			if (err != nil) != tc.wantErr {
				t.Fatalf("SchemaToMap() error = %v, wantErr %v", err, tc.wantErr)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Error("SchemaToMap returned an unexpected schema")
			}
		})
	}
}

func TestNormalizeSchema(t *testing.T) {
	tests := []struct {
		name    string
		schema  any
		want    map[string]any
		wantErr bool
	}{
		{
			name:    "nil schema",
			schema:  nil,
			wantErr: true,
		},
		{
			name:   "map schema",
			schema: map[string]any{"type": "object"},
			want:   map[string]any{"type": "object"},
		},
		{
			name: "struct schema",
			schema: struct {
				Type string `json:"type"`
			}{Type: "array"},
			want: map[string]any{"type": "array"},
		},
		{
			name:    "invalid schema",
			schema:  func() {}, // unmarshalable
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := NormalizeSchema(tc.schema)
			if (err != nil) != tc.wantErr {
				t.Fatalf("NormalizeSchema() error = %v, wantErr %v", err, tc.wantErr)
			}
			if !tc.wantErr && got["type"] != tc.want["type"] {
				t.Fatalf("NormalizeSchema() = %v, want %v", got, tc.want)
			}
		})
	}
}

// TestNormalizeSchemaNullable covers the nullable schemas ADK itself passes as
// JSON schemas: functioncallmodifier's come from GeminiToJSONSchema, and
// set_model_response's is a genai.Schema. The root's nullable is dropped.
func TestNormalizeSchemaNullable(t *testing.T) {
	schema := &genai.Schema{
		Type:     genai.TypeObject,
		Nullable: new(true),
		Properties: map[string]*genai.Schema{
			"note":  {Type: genai.TypeString, Nullable: new(true)},
			"empty": {Type: genai.TypeNULL, Nullable: new(true)},
		},
	}
	jsonSchema, err := schemautil.GeminiToJSONSchema(schema)
	if err != nil {
		t.Fatalf("GeminiToJSONSchema() error = %v", err)
	}
	want := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"note":  map[string]any{"type": []any{"string", "null"}},
			"empty": map[string]any{"type": "null"},
		},
	}
	for name, input := range map[string]any{"json schema": jsonSchema, "genai schema": schema} {
		t.Run(name, func(t *testing.T) {
			got, err := NormalizeSchema(input)
			if err != nil {
				t.Fatalf("NormalizeSchema() error = %v", err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("NormalizeSchema() = %#v, want %#v", got, want)
			}
		})
	}
}

// TestNormalizeResponseSchema checks nullable references as strict mode sends
// them: a nullable $ref keeps accepting its object, and the root stays an
// object when it is a $ref to a nullable definition.
func TestNormalizeResponseSchema(t *testing.T) {
	const strictItem = `{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}`
	tests := []struct {
		name   string
		schema string
		want   string
	}{
		{
			name: "typed nullable ref",
			schema: `{
				"type": "object",
				"properties": {
					"item": {"type": "object", "$ref": "#/$defs/Item", "description": "d", "nullable": true},
					"more": {"type": "object", "$ref": "#/$defs/Item", "properties": {"b": {"type": "string"}}, "nullable": true}
				},
				"$defs": {"Item": {"type": "object", "properties": {"a": {"type": "string"}}}}
			}`,
			want: `{
				"type": "object",
				"properties": {
					"item": {"anyOf": [{"$ref": "#/$defs/Item"}, {"type": "null"}], "description": "d"},
					"more": {"anyOf": [{"$ref": "#/$defs/Item"}, {"type": "null"}]}
				},
				"required": ["item", "more"],
				"additionalProperties": false,
				"$defs": {"Item": ` + strictItem + `}
			}`,
		},
		{
			name: "root ref to a nullable definition",
			schema: `{
				"$ref": "#/$defs/Alias",
				"$defs": {
					"Alias": {"$ref": "#/$defs/Root", "nullable": true},
					"Root": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Root"}}, "allOf": [{"$ref": "#/$defs/Item"}], "nullable": true},
					"Item": {"type": "object", "properties": {"a": {"type": "string"}}}
				}
			}`,
			want: `{
				"type": "object",
				"properties": {"next": {"$ref": "#/$defs/Root"}},
				"required": ["next"],
				"additionalProperties": false,
				"allOf": [{"$ref": "#/$defs/Item"}],
				"$defs": {
					"Alias": {"anyOf": [{"$ref": "#/$defs/Root"}, {"type": "null"}]},
					"Root": {
						"type": ["object", "null"],
						"properties": {"next": {"$ref": "#/$defs/Root"}},
						"required": ["next"],
						"additionalProperties": false,
						"anyOf": [{"allOf": [{"$ref": "#/$defs/Item"}]}, {"type": "null"}]
					},
					"Item": ` + strictItem + `
				}
			}`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			schema, err := NormalizeResponseSchema(json.RawMessage(tc.schema))
			if err != nil {
				t.Fatalf("NormalizeResponseSchema() error = %v", err)
			}
			EnforceStrictOpenAISchema(schema)
			data, err := json.Marshal(schema)
			if err != nil {
				t.Fatalf("json.Marshal() error = %v", err)
			}
			var got, want any
			if err := json.Unmarshal(data, &got); err != nil {
				t.Fatalf("json.Unmarshal() error = %v", err)
			}
			if err := json.Unmarshal([]byte(tc.want), &want); err != nil {
				t.Fatalf("json.Unmarshal(want) error = %v", err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("schema = %s, want %s", data, tc.want)
			}
		})
	}

	if _, err := NormalizeResponseSchema(nil); !errors.Is(err, ErrEmptyJSONSchema) {
		t.Errorf("NormalizeResponseSchema(nil) error = %v, want ErrEmptyJSONSchema", err)
	}
}

// A tool's parameters are not sent as strict, so they keep a root $ref and the
// type beside a nullable one.
func TestNormalizeSchemaKeepsToolRefs(t *testing.T) {
	got, err := NormalizeSchema(map[string]any{
		"$ref":  "#/$defs/Args",
		"$defs": map[string]any{"Args": map[string]any{"type": "object", "$ref": "#/$defs/X", "nullable": true}},
	})
	if err != nil {
		t.Fatalf("NormalizeSchema() error = %v", err)
	}
	want := map[string]any{
		"$ref": "#/$defs/Args",
		"$defs": map[string]any{"Args": map[string]any{
			"type":  []any{"object", "null"},
			"anyOf": []any{map[string]any{"$ref": "#/$defs/X"}, map[string]any{"type": "null"}},
		}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("NormalizeSchema() = %v, want %v", got, want)
	}
}

func TestResponseFormatName(t *testing.T) {
	tests := []struct {
		name   string
		schema *genai.Schema
		want   string
	}{
		{
			name:   "nil schema",
			schema: nil,
			want:   DefaultResponseFormatName,
		},
		{
			name:   "no title",
			schema: &genai.Schema{Type: genai.TypeObject},
			want:   DefaultResponseFormatName,
		},
		{
			name:   "title already a legal name",
			schema: &genai.Schema{Title: "Custom-Title_2"},
			want:   "Custom-Title_2",
		},
		{
			name:   "title of exactly 64 characters is kept",
			schema: &genai.Schema{Title: strings.Repeat("a", 64)},
			want:   strings.Repeat("a", 64),
		},
		{
			name:   "title with a space falls back to the default",
			schema: &genai.Schema{Title: "Weather Report"},
			want:   DefaultResponseFormatName,
		},
		{
			name:   "title with a trailing newline falls back to the default",
			schema: &genai.Schema{Title: "Weather\n"},
			want:   DefaultResponseFormatName,
		},
		{
			name:   "non-ascii title falls back to the default",
			schema: &genai.Schema{Title: "天気予報"},
			want:   DefaultResponseFormatName,
		},
		{
			name:   "title longer than 64 characters falls back to the default",
			schema: &genai.Schema{Title: strings.Repeat("a", 65)},
			want:   DefaultResponseFormatName,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := ResponseFormatName(tc.schema); got != tc.want {
				t.Errorf("ResponseFormatName() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestEnforceStrictOpenAISchema(t *testing.T) {
	t.Run("recursive root ref inlines definition and preserves defs", func(t *testing.T) {
		schema := map[string]any{
			"$ref": "#/$defs/TreeNode",
			"$defs": map[string]any{
				"TreeNode": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"value": map[string]any{"type": "string"},
						"children": map[string]any{
							"type": "array",
							"items": map[string]any{
								"$ref":        "#/$defs/TreeNode",
								"description": "should be stripped on nested ref",
							},
						},
					},
				},
			},
		}

		EnforceStrictOpenAISchema(schema)

		want := map[string]any{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"children", "value"},
			"properties": map[string]any{
				"value": map[string]any{"type": "string"},
				"children": map[string]any{
					"type":  "array",
					"items": map[string]any{"$ref": "#/$defs/TreeNode"},
				},
			},
			"$defs": map[string]any{
				"TreeNode": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"children", "value"},
					"properties": map[string]any{
						"value": map[string]any{"type": "string"},
						"children": map[string]any{
							"type":  "array",
							"items": map[string]any{"$ref": "#/$defs/TreeNode"},
						},
					},
				},
			},
		}
		if !reflect.DeepEqual(schema, want) {
			t.Fatalf("EnforceStrictOpenAISchema() =\n%#v\nwant\n%#v", schema, want)
		}

		// Mutating the inlined root must not alias $defs.
		rootProps := schema["properties"].(map[string]any)
		rootProps["extra"] = map[string]any{"type": "boolean"}
		defProps := schema["$defs"].(map[string]any)["TreeNode"].(map[string]any)["properties"].(map[string]any)
		if _, leaked := defProps["extra"]; leaked {
			t.Fatal("root properties aliased $defs.TreeNode.properties")
		}
	})

	t.Run("chained root ref follows defs chain", func(t *testing.T) {
		schema := map[string]any{
			"$ref": "#/$defs/Alias",
			"$defs": map[string]any{
				"Alias": map[string]any{"$ref": "#/$defs/Target"},
				"Target": map[string]any{
					"type":       "object",
					"properties": map[string]any{"id": map[string]any{"type": "string"}},
				},
			},
		}

		EnforceStrictOpenAISchema(schema)

		if _, hasRef := schema["$ref"]; hasRef {
			t.Fatalf("expected root $ref to be inlined, got %#v", schema)
		}
		if schema["type"] != "object" || schema["additionalProperties"] != false {
			t.Fatalf("expected strict object at root, got %#v", schema)
		}
		if _, hasDefs := schema["$defs"]; !hasDefs {
			t.Fatalf("expected $defs to be preserved, got %#v", schema)
		}
	})

	t.Run("cyclic root ref terminates without infinite loop", func(t *testing.T) {
		schema := map[string]any{
			"$ref":        "#/$defs/A",
			"description": "extra",
			"$defs": map[string]any{
				"A": map[string]any{"$ref": "#/$defs/B"},
				"B": map[string]any{"$ref": "#/$defs/A"},
			},
		}

		EnforceStrictOpenAISchema(schema)

		want := map[string]any{"$ref": "#/$defs/A"}
		if !reflect.DeepEqual(schema, want) {
			t.Fatalf("cyclic root ref got %#v, want %#v", schema, want)
		}
	})

	t.Run("root keys take precedence over referenced def keys", func(t *testing.T) {
		schema := map[string]any{
			"$ref":        "#/$defs/Node",
			"description": "root description",
			"$defs": map[string]any{
				"Node": map[string]any{
					"type":        "object",
					"description": "def description",
					"properties":  map[string]any{"name": map[string]any{"type": "string"}},
				},
			},
		}

		EnforceStrictOpenAISchema(schema)

		if got := schema["description"]; got != "root description" {
			t.Fatalf("root description = %v, want %q", got, "root description")
		}
	})

	t.Run("unresolvable external root ref strips siblings without panic", func(t *testing.T) {
		schema := map[string]any{
			"$ref":        "https://example.com/schema.json",
			"description": "should be stripped",
			"$defs": map[string]any{
				"Local": map[string]any{"type": "object"},
			},
		}

		EnforceStrictOpenAISchema(schema)

		want := map[string]any{"$ref": "https://example.com/schema.json"}
		if !reflect.DeepEqual(schema, want) {
			t.Fatalf("external ref = %#v, want %#v", schema, want)
		}
	})

	t.Run("nested ref still strips sibling keywords", func(t *testing.T) {
		schema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"child": map[string]any{
					"$ref":        "#/$defs/Child",
					"description": "not allowed alongside $ref",
				},
			},
			"$defs": map[string]any{
				"Child": map[string]any{"type": "object"},
			},
		}

		EnforceStrictOpenAISchema(schema)

		child := schema["properties"].(map[string]any)["child"].(map[string]any)
		wantChild := map[string]any{"$ref": "#/$defs/Child"}
		if !reflect.DeepEqual(child, wantChild) {
			t.Fatalf("nested ref = %#v, want %#v", child, wantChild)
		}
	})

	t.Run("normalize schema numeric constraints preserved across root ref clone", func(t *testing.T) {
		raw := map[string]any{
			"$ref": "#/$defs/Score",
			"$defs": map[string]any{
				"Score": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"value": map[string]any{
							"type":    "integer",
							"minimum": 1,
						},
					},
				},
			},
		}

		normalized, err := NormalizeSchema(raw)
		if err != nil {
			t.Fatalf("NormalizeSchema() error = %v", err)
		}
		EnforceStrictOpenAISchema(normalized)

		encoded, err := json.Marshal(normalized)
		if err != nil {
			t.Fatalf("json.Marshal() error = %v", err)
		}
		var roundTrip map[string]any
		if err := json.Unmarshal(encoded, &roundTrip); err != nil {
			t.Fatalf("json.Unmarshal() error = %v", err)
		}
		minVal := roundTrip["properties"].(map[string]any)["value"].(map[string]any)["minimum"]
		if _, isNum := minVal.(float64); !isNum {
			t.Fatalf("minimum decoded as %T (%v), want numeric JSON value", minVal, minVal)
		}
	})

	t.Run("nullable object type array enforces strict schema", func(t *testing.T) {
		schema := map[string]any{
			"type": []any{"null", "object"},
			"properties": map[string]any{
				"city": map[string]any{"type": "string"},
				"unit": map[string]any{"type": "string"},
			},
			"required": []any{"city"},
		}

		EnforceStrictOpenAISchema(schema)

		if got := schema["additionalProperties"]; got != false {
			t.Fatalf("additionalProperties = %v, want false", got)
		}
		wantReq := []string{"city", "unit"}
		if got := schema["required"]; !reflect.DeepEqual(got, wantReq) {
			t.Fatalf("required = %#v, want %#v", got, wantReq)
		}
	})

	t.Run("nullable object string slice type enforces strict schema", func(t *testing.T) {
		schema := map[string]any{
			"type": []string{"object", "null"},
			"properties": map[string]any{
				"name": map[string]any{"type": "string"},
			},
		}

		EnforceStrictOpenAISchema(schema)

		if got := schema["additionalProperties"]; got != false {
			t.Fatalf("additionalProperties = %v, want false", got)
		}
		wantReq := []string{"name"}
		if got := schema["required"]; !reflect.DeepEqual(got, wantReq) {
			t.Fatalf("required = %#v, want %#v", got, wantReq)
		}
	})
}
