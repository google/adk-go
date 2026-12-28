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

// Package genaijson normalizes JSON produced by different Gen AI clients.
package genaijson

import (
	"strings"
	"unicode"
)

// NormalizeContent returns content with Go's camelCase schema keys and standard
// base64 byte fields. Tool arguments, tool results, and part metadata retain
// their original keys and values.
func NormalizeContent(v any) any {
	v = camelizeKeys(v)
	stdBase64Fields(v)
	return v
}

// userKeyFields hold map-valued genai fields whose keys are user data (tool
// arguments and results, part metadata) and must reach the caller unchanged.
var userKeyFields = map[string]bool{"args": true, "response": true, "partMetadata": true}

// camelizeKeys renames snake_case object keys to the lowerCamelCase names in
// genai's JSON tags. Both the adk-go server (helper.ConvertSnake) and Python
// agents (model_dump_json without by_alias) emit snake_case keys. camelCase
// input passes through unchanged. Values of userKeyFields are copied without
// descending into them.
func camelizeKeys(v any) any {
	switch v := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(v))
		for k, val := range v {
			k = snakeToCamel(k)
			if userKeyFields[k] {
				out[k] = val
				continue
			}
			out[k] = camelizeKeys(val)
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, val := range v {
			out[i] = camelizeKeys(val)
		}
		return out
	default:
		return v
	}
}

func snakeToCamel(s string) string {
	if !strings.Contains(s, "_") {
		return s
	}
	var b strings.Builder
	upper := false
	for _, r := range s {
		if r == '_' {
			upper = b.Len() > 0
			continue
		}
		if upper {
			r = unicode.ToUpper(r)
			upper = false
		}
		b.WriteRune(r)
	}
	return b.String()
}

// stdBase64Fields rewrites every bytes field under content to standard
// base64 in place: thoughtSignature, and data inside an inlineData object,
// at any depth (a function response carries its own media parts). Pydantic
// emits bytes as URL-safe base64, while encoding/json decodes []byte only
// from standard base64, so a Python agent's value would otherwise fail the
// whole line. User-data maps are skipped: they must reach the caller as
// written. content must be a value returned by camelizeKeys, which the caller
// owns.
func stdBase64Fields(v any) {
	switch v := v.(type) {
	case map[string]any:
		for k, val := range v {
			if userKeyFields[k] {
				continue
			}
			switch k {
			case "thoughtSignature":
				if s, ok := val.(string); ok {
					v[k] = stdBase64(s)
				}
			case "inlineData":
				if blob, ok := val.(map[string]any); ok {
					if s, ok := blob["data"].(string); ok {
						blob["data"] = stdBase64(s)
					}
				}
			}
			stdBase64Fields(val)
		}
	case []any:
		for _, val := range v {
			stdBase64Fields(val)
		}
	}
}

// stdBase64 converts URL-safe base64 to the standard alphabet, drops line
// breaks, which encoding/json ignores as well, and restores missing padding.
// Standard padded input on one line is returned unchanged.
func stdBase64(s string) string {
	if strings.ContainsAny(s, "-_\r\n") {
		s = strings.NewReplacer("-", "+", "_", "/", "\r", "", "\n", "").Replace(s)
	}
	if r := len(s) % 4; r != 0 {
		s += strings.Repeat("=", 4-r)
	}
	return s
}
