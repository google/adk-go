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

package anthropicmodel

import (
	"bytes"
	"encoding/json"
	"errors"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/schemautil"
)

// marshalToolInputSchema returns input_schema as it appears in the serialized
// tool, so the tests also catch a copy of the schema that loses its order.
func marshalToolInputSchema(t *testing.T, decl *genai.FunctionDeclaration) []byte {
	t.Helper()
	tool, err := convertFunctionDeclaration(decl)
	if err != nil {
		t.Fatalf("convertFunctionDeclaration(%q) error = %v", decl.Name, err)
	}
	data, err := json.Marshal(tool)
	if err != nil {
		t.Fatalf("json.Marshal(%q) error = %v", decl.Name, err)
	}
	var fields struct {
		InputSchema json.RawMessage `json:"input_schema"`
	}
	if err := json.Unmarshal(data, &fields); err != nil {
		t.Fatalf("json.Unmarshal(%s) error = %v", data, err)
	}
	return fields.InputSchema
}

func topLevelKeys(t *testing.T, data []byte) []string {
	t.Helper()
	dec := json.NewDecoder(bytes.NewReader(data))
	if _, err := dec.Token(); err != nil {
		t.Fatalf("decoding %s: %v", data, err)
	}
	var keys []string
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			t.Fatalf("decoding %s: %v", data, err)
		}
		keys = append(keys, tok.(string))
		var skip json.RawMessage
		if err := dec.Decode(&skip); err != nil {
			t.Fatalf("decoding %s: %v", data, err)
		}
	}
	return keys
}

func TestBuildToolInputSchemaStableKeyOrder(t *testing.T) {
	nested := map[string]any{"type": "object", "title": "N", "description": "n", "properties": map[string]any{"v": map[string]any{"type": "string"}}}
	for _, decl := range []*genai.FunctionDeclaration{
		{Name: "two_extras", ParametersJsonSchema: map[string]any{
			"type":                 "object",
			"properties":           map[string]any{"q": map[string]any{"type": "string"}},
			"$schema":              "http://json-schema.org/draft-07/schema#",
			"additionalProperties": false,
		}},
		{Name: "five_extras", ParametersJsonSchema: map[string]any{
			"type":                 "object",
			"properties":           map[string]any{"o": nested},
			"required":             []any{"o"},
			"$schema":              "http://json-schema.org/draft-07/schema#",
			"additionalProperties": false,
			"title":                "Five",
			"description":          "Five extra keywords.",
			"$defs":                map[string]any{"a": nested, "b": nested},
		}},
	} {
		t.Run(decl.Name, func(t *testing.T) {
			first := marshalToolInputSchema(t, decl)
			for range 20 {
				if got := marshalToolInputSchema(t, decl); !bytes.Equal(got, first) {
					t.Fatalf("identical schema serialized differently:\n%s\n%s", first, got)
				}
			}
		})
	}
}

func TestToolInputSchemaPreservesLiteralValues(t *testing.T) {
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"channel": map[string]any{
				"enum": []any{map[string]any{"type": "SMS"}, map[string]any{"type": "EMAIL"}},
			},
			"protocol": map[string]any{"const": map[string]any{"type": "HTTP"}},
		},
	}
	data := marshalToolInputSchema(t, &genai.FunctionDeclaration{Name: "notify", ParametersJsonSchema: schema})
	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal("failed to decode tool input schema")
	}
	if !cmp.Equal(got, schema) {
		t.Error("tool input schema changed literal constraints")
	}
}

// TestToolInputSchemaNullableParameter covers both places a declaration can
// carry a nullable schema: functioncallmodifier writes the output of
// GeminiToJSONSchema to ParametersJsonSchema, and set_model_response a
// genai.Schema. The root's nullable is dropped.
func TestToolInputSchemaNullableParameter(t *testing.T) {
	schema := &genai.Schema{
		Type:       genai.TypeObject,
		Nullable:   new(true),
		Properties: map[string]*genai.Schema{"note": {Type: genai.TypeString, Nullable: new(true)}},
	}
	jsonSchema, err := schemautil.GeminiToJSONSchema(schema)
	if err != nil {
		t.Fatalf("GeminiToJSONSchema() error = %v", err)
	}
	want := map[string]any{
		"type":       "object",
		"properties": map[string]any{"note": map[string]any{"type": []any{"string", "null"}}},
	}
	for _, decl := range []*genai.FunctionDeclaration{
		{Name: "parameters", Parameters: schema},
		{Name: "json_schema", ParametersJsonSchema: jsonSchema},
		{Name: "genai_schema_as_json_schema", ParametersJsonSchema: schema},
	} {
		t.Run(decl.Name, func(t *testing.T) {
			var got map[string]any
			if err := json.Unmarshal(marshalToolInputSchema(t, decl), &got); err != nil {
				t.Fatalf("json.Unmarshal() error = %v", err)
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("schema mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Null is not a valid tool input, so a nullable root must not turn its allOf
// into a union with null.
func TestToolInputSchemaNullableRootKeepsConstraints(t *testing.T) {
	allOf := []any{map[string]any{"required": []any{"note"}}}
	data := marshalToolInputSchema(t, &genai.FunctionDeclaration{Name: "save", ParametersJsonSchema: map[string]any{
		"type": "object", "allOf": allOf, "nullable": true,
	}})
	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}
	want := map[string]any{"type": "object", "properties": map[string]any{}, "allOf": allOf}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("schema mismatch (-want +got):\n%s", diff)
	}
}

func TestUnwrapOutputSchemaTextNull(t *testing.T) {
	if got := unwrapOutputSchemaText(`{"result": null}`); got != "null" {
		t.Errorf("unwrapOutputSchemaText() = %q, want null", got)
	}
}

func TestBuildToolInputSchemaContent(t *testing.T) {
	props := map[string]any{"q": map[string]any{"type": "string"}}
	for _, tc := range []struct {
		name     string
		schema   map[string]any
		want     map[string]any
		wantKeys []string // checked when set
	}{
		{
			name:   "no_extras",
			schema: map[string]any{"type": "object", "properties": props, "required": []any{"q"}},
			want:   map[string]any{"type": "object", "properties": props, "required": []any{"q"}},
		},
		{
			name:   "one_extra",
			schema: map[string]any{"type": "object", "properties": props, "additionalProperties": false},
			want:   map[string]any{"type": "object", "properties": props, "additionalProperties": false},
		},
		{
			name: "three_extras",
			schema: map[string]any{
				"type": "object", "properties": props, "required": []any{"q"},
				"title": "T", "$schema": "s", "$defs": map[string]any{"d": map[string]any{"type": "STRING", "title": "D"}},
			},
			want: map[string]any{
				"type": "object", "properties": props, "required": []any{"q"},
				"title": "T", "$schema": "s", "$defs": map[string]any{"d": map[string]any{"type": "string", "title": "D"}},
			},
			wantKeys: []string{"properties", "required", "type", "$defs", "$schema", "title"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data := marshalToolInputSchema(t, &genai.FunctionDeclaration{Name: tc.name, ParametersJsonSchema: tc.schema})
			var got map[string]any
			if err := json.Unmarshal(data, &got); err != nil {
				t.Fatalf("json.Unmarshal(%s) error = %v", data, err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("schema mismatch (-want +got):\n%s", diff)
			}
			if tc.wantKeys != nil {
				if diff := cmp.Diff(tc.wantKeys, topLevelKeys(t, data)); diff != "" {
					t.Errorf("key order mismatch (-want +got):\n%s", diff)
				}
			}
		})
	}

	// The SDK rejects an empty key, and the sorted path must not hide that.
	t.Run("empty_key", func(t *testing.T) {
		decl := &genai.FunctionDeclaration{Name: "empty_key", ParametersJsonSchema: map[string]any{"type": "object", "": 1, "title": "t"}}
		schema, err := buildToolInputSchema(decl)
		if err != nil {
			t.Fatalf("buildToolInputSchema() error = %v", err)
		}
		if data, err := schema.MarshalJSON(); err == nil {
			t.Errorf("MarshalJSON() = %s, want an error", data)
		}
	})

	for name, schema := range map[string]any{
		"null_schema":   json.RawMessage(`null`),
		"not_an_object": []any{1, 2},
		"unmarshalable": map[string]any{"f": func() {}},
	} {
		t.Run(name, func(t *testing.T) {
			cfg := &genai.GenerateContentConfig{Tools: []*genai.Tool{{FunctionDeclarations: []*genai.FunctionDeclaration{{Name: name, ParametersJsonSchema: schema}}}}}
			if _, _, err := buildToolsAndChoice(cfg, nil); !errors.Is(err, ErrInvalidConfig) {
				t.Errorf("buildToolsAndChoice() error = %v, want %v", err, ErrInvalidConfig)
			}
		})
	}
}

func TestToolUseIDSanitizerPairing(t *testing.T) {
	type step struct {
		call bool
		id   string
		name string
		want string
	}
	call := func(id, name, want string) step { return step{call: true, id: id, name: name, want: want} }
	result := func(id, name, want string) step { return step{id: id, name: name, want: want} }

	tests := []struct {
		name  string
		steps []step
	}{
		{
			name: "result without an ID answers a call with an invalid ID",
			steps: []step{
				call("functions.search:0", "search", "toolu_fallback_0"),
				result("", "search", "toolu_fallback_0"),
			},
		},
		{
			name: "results without an ID answer calls in order",
			steps: []step{
				call("bad:1", "search", "toolu_fallback_0"),
				call("bad:2", "search", "toolu_fallback_1"),
				result("", "search", "toolu_fallback_0"),
				result("", "search", "toolu_fallback_1"),
			},
		},
		{
			name: "tool name wins over call order",
			steps: []step{
				call("bad:1", "search", "toolu_fallback_0"),
				call("bad:2", "fetch", "toolu_fallback_1"),
				result("", "fetch", "toolu_fallback_1"),
				result("", "search", "toolu_fallback_0"),
			},
		},
		{
			name: "unknown tool name takes the oldest call",
			steps: []step{
				call("", "search", "toolu_fallback_0"),
				call("", "fetch", "toolu_fallback_1"),
				result("", "", "toolu_fallback_0"),
				result("", "other", "toolu_fallback_1"),
			},
		},
		{
			name: "call answered by its own ID is not answered again",
			steps: []step{
				call("bad:1", "search", "toolu_fallback_0"),
				call("bad:2", "search", "toolu_fallback_1"),
				result("bad:1", "search", "toolu_fallback_0"),
				result("", "search", "toolu_fallback_1"),
			},
		},
		{
			name: "call without an ID is preferred",
			steps: []step{
				call("bad:1", "search", "toolu_fallback_0"),
				call("", "search", "toolu_fallback_1"),
				result("", "search", "toolu_fallback_1"),
				result("bad:1", "search", "toolu_fallback_0"),
			},
		},
		{
			name: "result with an unknown ID is not a call to answer",
			steps: []step{
				result("bad:9", "search", "toolu_fallback_0"),
				call("bad:1", "search", "toolu_fallback_1"),
				result("", "search", "toolu_fallback_1"),
			},
		},
		{
			name: "result with nothing to answer gets its own ID",
			steps: []step{
				result("", "search", "toolu_fallback_0"),
			},
		},
		{
			name: "valid IDs are kept",
			steps: []step{
				call("toolu_1", "search", "toolu_1"),
				result("toolu_1", "search", "toolu_1"),
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := newToolUseIDSanitizer()
			for i, st := range tc.steps {
				if got := s.sanitize(st.id, st.name, st.call); got != st.want {
					t.Errorf("step %d: sanitize(%q, %q, %t) = %q, want %q", i, st.id, st.name, st.call, got, st.want)
				}
			}
		})
	}
}
