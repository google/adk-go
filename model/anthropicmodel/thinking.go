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
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/anthropics/anthropic-sdk-go"
	"google.golang.org/genai"
)

func validateThinkingConfig(tc *genai.ThinkingConfig) error {
	if tc == nil {
		return nil
	}
	if tc.ThinkingLevel != "" {
		return fmt.Errorf("%w: ThinkingConfig.ThinkingLevel is not supported on Claude; configure ClientConfig.Effort instead", ErrInvalidConfig)
	}
	if tc.ThinkingBudget == nil {
		return fmt.Errorf("%w: ThinkingConfig.ThinkingBudget must be set explicitly when ThinkingConfig is provided (0 to disable, >0 for manual budget, <0 for adaptive thinking)", ErrInvalidConfig)
	}
	// IncludeThoughts is ignored by design; thought parts are always returned when thinking is active.
	return nil
}

func isThinkingEnabled(tc *genai.ThinkingConfig) bool {
	return tc != nil && tc.ThinkingBudget != nil && *tc.ThinkingBudget != 0
}

func buildThinkingParam(cfg *genai.GenerateContentConfig, modelID string) anthropic.ThinkingConfigParamUnion {
	if cfg == nil || cfg.ThinkingConfig == nil || cfg.ThinkingConfig.ThinkingBudget == nil {
		return anthropic.ThinkingConfigParamUnion{}
	}
	budget := *cfg.ThinkingConfig.ThinkingBudget
	switch {
	case budget == 0:
		// Claude 5.5 rejects {"type":"disabled"} and asks for between_tools to
		// turn thinking off. All other models still accept disabled.
		if thinkingDisableUsesBetweenTools(modelID) {
			between := anthropic.NewThinkingConfigBetweenToolsParam()
			return anthropic.ThinkingConfigParamUnion{OfBetweenTools: &between}
		}
		disabled := anthropic.NewThinkingConfigDisabledParam()
		return anthropic.ThinkingConfigParamUnion{OfDisabled: &disabled}
	case budget < 0:
		return anthropic.ThinkingConfigParamUnion{
			OfAdaptive: &anthropic.ThinkingConfigAdaptiveParam{
				Display: anthropic.ThinkingConfigAdaptiveDisplaySummarized,
			},
		}
	default:
		return anthropic.ThinkingConfigParamOfEnabled(int64(budget))
	}
}

// thinkingDisableUsesBetweenTools reports whether modelID turns thinking off
// with {"type":"between_tools"} instead of {"type":"disabled"}.
func thinkingDisableUsesBetweenTools(modelID string) bool {
	m := strings.ToLower(modelID)
	// Substring match also covers versioned IDs such as claude-sonnet-5-5@20260928.
	return strings.Contains(m, "sonnet-5-5") ||
		strings.Contains(m, "opus-5-5")
}

func validateOutputFormatConfig(cfg *genai.GenerateContentConfig) error {
	if cfg == nil {
		return nil
	}
	if cfg.ResponseSchema != nil && cfg.ResponseJsonSchema != nil {
		return fmt.Errorf("%w: ResponseSchema and ResponseJsonSchema cannot both be set", ErrInvalidConfig)
	}
	mime := strings.ToLower(strings.TrimSpace(cfg.ResponseMIMEType))
	if mime != "" && mime != "text/plain" && mime != "application/json" {
		return fmt.Errorf("%w: ResponseMIMEType %q is not supported", ErrInvalidConfig, cfg.ResponseMIMEType)
	}
	if mime == "text/plain" && (cfg.ResponseSchema != nil || cfg.ResponseJsonSchema != nil) {
		return fmt.Errorf("%w: ResponseMIMEType %q cannot be combined with ResponseSchema or ResponseJsonSchema", ErrInvalidConfig, cfg.ResponseMIMEType)
	}
	if mime == "application/json" && cfg.ResponseSchema == nil && cfg.ResponseJsonSchema == nil {
		return fmt.Errorf("%w: ResponseMIMEType \"application/json\" requires ResponseSchema or ResponseJsonSchema", ErrInvalidConfig)
	}
	if cfg.ResponseSchema != nil || cfg.ResponseJsonSchema != nil {
		if _, _, err := buildOutputFormatSchema(cfg); err != nil {
			return err
		}
	}
	return nil
}

const wrappedOutputSchemaKey = "result"

func buildOutputFormatSchema(cfg *genai.GenerateContentConfig) (map[string]any, bool, error) {
	if cfg == nil || (cfg.ResponseSchema == nil && cfg.ResponseJsonSchema == nil) {
		return nil, false, nil
	}
	var (
		rawSchema any
		fieldName string
	)
	if cfg.ResponseJsonSchema != nil {
		rawSchema = cfg.ResponseJsonSchema
		fieldName = "ResponseJsonSchema"
	} else {
		rawSchema = cfg.ResponseSchema
		fieldName = "ResponseSchema"
	}

	data, err := json.Marshal(rawSchema)
	if err != nil {
		return nil, false, fmt.Errorf("%w: failed to marshal %s: %v", ErrInvalidConfig, fieldName, err)
	}
	var schemaMap map[string]any
	if err := json.Unmarshal(data, &schemaMap); err != nil || len(schemaMap) == 0 {
		return nil, false, fmt.Errorf("%w: %s must be a non-empty JSON schema", ErrInvalidConfig, fieldName)
	}
	lowercaseSchemaTypes(schemaMap)
	if _, hasType := schemaMap["type"]; !hasType {
		if _, hasProps := schemaMap["properties"]; hasProps {
			schemaMap["type"] = "object"
		}
	}
	moveUnsupportedSchemaKeywords(schemaMap)
	normalizeOutputSchemaObjects(schemaMap)
	if rootType, _ := schemaMap["type"].(string); rootType == "object" {
		return schemaMap, false, nil
	}
	rewriteWrappedSchemaRefs(schemaMap)
	wrapped := map[string]any{
		"type": "object",
		"properties": map[string]any{
			wrappedOutputSchemaKey: schemaMap,
		},
		"required":             []string{wrappedOutputSchemaKey},
		"additionalProperties": false,
	}
	for _, defsKey := range []string{"$defs", "definitions"} {
		if defs, ok := schemaMap[defsKey]; ok {
			wrapped[defsKey] = defs
			delete(schemaMap, defsKey)
		}
	}
	return wrapped, true, nil
}

func rewriteWrappedSchemaRefs(node any) {
	switch v := node.(type) {
	case map[string]any:
		if ref, ok := v["$ref"].(string); ok {
			switch {
			case ref == "#":
				v["$ref"] = "#/properties/" + wrappedOutputSchemaKey
			case ref == "#/$defs" || strings.HasPrefix(ref, "#/$defs/") ||
				ref == "#/definitions" || strings.HasPrefix(ref, "#/definitions/"):
				// $defs and definitions are hoisted to the wrapper root.
			case strings.HasPrefix(ref, "#/"):
				v["$ref"] = "#/properties/" + wrappedOutputSchemaKey + ref[1:]
			}
		}
		for _, child := range v {
			rewriteWrappedSchemaRefs(child)
		}
	case []any:
		for _, elem := range v {
			rewriteWrappedSchemaRefs(elem)
		}
	}
}

// supportedOutputSchemaKeywords is the set of JSON Schema keywords Claude
// accepts in output_config.format. It is supportedSchemaKeys from
// anthropic-sdk-go's schemautil.go without "oneOf", plus "default" and
// "definitions", following
// https://platform.claude.com/docs/en/build-with-claude/structured-outputs#json-schema-limitations.
var supportedOutputSchemaKeywords = map[string]bool{
	"$ref":                 true,
	"$defs":                true,
	"definitions":          true,
	"type":                 true,
	"anyOf":                true,
	"allOf":                true,
	"description":          true,
	"title":                true,
	"default":              true,
	"enum":                 true,
	"const":                true,
	"properties":           true,
	"additionalProperties": true,
	"required":             true,
	"items":                true,
	"minItems":             true,
	"format":               true,
	"pattern":              true,
}

// supportedOutputSchemaFormats is the set of format values Claude accepts.
var supportedOutputSchemaFormats = map[string]bool{
	"date-time": true,
	"time":      true,
	"date":      true,
	"duration":  true,
	"email":     true,
	"hostname":  true,
	"uri":       true,
	"ipv4":      true,
	"ipv6":      true,
	"uuid":      true,
}

// moveUnsupportedSchemaKeywords removes the keywords Claude rejects in
// output_config.format from schema and its subschemas, and appends them to
// that schema's description as "{keyword: value, ...}" so the model still sees
// the constraint. A format outside supportedOutputSchemaFormats, a minItems
// other than 0 or 1, and an items array (the tuple form) are moved the same
// way. oneOf becomes anyOf when the schema has no anyOf, and is moved
// otherwise. On a schema with $ref the rejected keywords are dropped without a
// note, as anthropic-sdk-go does, so no description is added beside a
// reference.
//
// This follows the keyword step of transformSchema in anthropic-sdk-go,
// except that default and definitions are kept, supported keywords beside a
// $ref are kept, and format and minItems are checked on every type rather
// than only on strings and arrays.
func moveUnsupportedSchemaKeywords(schema map[string]any) {
	if oneOf, ok := schema["oneOf"]; ok {
		if _, hasAnyOf := schema["anyOf"]; !hasAnyOf {
			schema["anyOf"] = oneOf
			delete(schema, "oneOf")
		}
	}
	moved := map[string]any{}
	for k, v := range schema {
		if !supportedOutputSchemaKeywords[k] {
			moved[k] = v
			delete(schema, k)
		}
	}
	if v, ok := schema["format"]; ok {
		if f, _ := v.(string); !supportedOutputSchemaFormats[f] {
			moved["format"] = v
			delete(schema, "format")
		}
	}
	if v, ok := schema["minItems"]; ok {
		if n, ok := v.(float64); !ok || (n != 0 && n != 1) {
			moved["minItems"] = v
			delete(schema, "minItems")
		}
	}
	if v, ok := schema["items"].([]any); ok {
		moved["items"] = v
		delete(schema, "items")
	}

	// Recurse only where a keyword holds subschemas. The keys of properties and
	// $defs are names, and enum, const and default hold values, so a nested
	// "minimum" there is not a keyword.
	for _, k := range []string{"properties", "$defs", "definitions"} {
		named, _ := schema[k].(map[string]any)
		for _, sub := range named {
			if s, ok := sub.(map[string]any); ok {
				moveUnsupportedSchemaKeywords(s)
			}
		}
	}
	for _, k := range []string{"items", "additionalProperties", "anyOf", "allOf"} {
		switch v := schema[k].(type) {
		case map[string]any:
			moveUnsupportedSchemaKeywords(v)
		case []any:
			for _, elem := range v {
				if s, ok := elem.(map[string]any); ok {
					moveUnsupportedSchemaKeywords(s)
				}
			}
		}
	}

	if _, isRef := schema["$ref"]; len(moved) == 0 || isRef {
		return
	}
	parts := make([]string, 0, len(moved))
	for _, k := range slices.Sorted(maps.Keys(moved)) {
		parts = append(parts, k+": "+formatSchemaKeywordValue(moved[k]))
	}
	note := "{" + strings.Join(parts, ", ") + "}"
	if desc, _ := schema["description"].(string); desc != "" {
		note = desc + "\n\n" + note
	}
	schema["description"] = note
}

// formatSchemaKeywordValue renders a moved keyword's value for a description.
// Strings are written bare and everything else as JSON.
func formatSchemaKeywordValue(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	// v was decoded from JSON, so it always marshals.
	b, _ := json.Marshal(v)
	return string(b)
}

func normalizeOutputSchemaObjects(node any) {
	switch v := node.(type) {
	case map[string]any:
		if t, _ := v["type"].(string); t == "object" {
			if _, ok := v["properties"]; !ok {
				v["properties"] = map[string]any{}
			}
			if _, ok := v["additionalProperties"]; !ok {
				v["additionalProperties"] = false
			}
		}
		for _, child := range v {
			normalizeOutputSchemaObjects(child)
		}
	case []any:
		for _, elem := range v {
			normalizeOutputSchemaObjects(elem)
		}
	}
}

func buildOutputConfigParam(effort Effort, cfg *genai.GenerateContentConfig) (anthropic.OutputConfigParam, bool, error) {
	var out anthropic.OutputConfigParam
	if effort != "" {
		out.Effort = anthropic.OutputConfigEffort(effort)
	}
	schemaMap, unwrap, err := buildOutputFormatSchema(cfg)
	if err != nil {
		return anthropic.OutputConfigParam{}, false, err
	}
	if schemaMap != nil {
		out.Format = anthropic.JSONOutputFormatParam{
			Schema: schemaMap,
		}
	}
	return out, unwrap, nil
}
