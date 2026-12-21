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
	"fmt"
	"maps"
	"net/http"
	"slices"

	"github.com/getkin/kin-openapi/openapi3"
)

// apiParameter is one argument of a REST API tool: adk-python's ApiParameter
// (tools/openapi_tool/common/common.py).
type apiParameter struct {
	// originalName is the name in the spec, and location is where the value
	// goes: path, query, header, cookie or body.
	originalName string
	location     string
	// pyName is the argument name the model sees, adk-python's py_name.
	pyName string
	// schema is the argument's JSON schema as it appears in the declaration.
	schema   map[string]any
	required bool
	// style and explode are the OpenAPI serialization of a query parameter,
	// or of a property of an application/x-www-form-urlencoded body (from the
	// media type's encoding), left at "" and nil for the default.
	style   string
	explode *bool
}

// defaultParamNames name an argument whose spec name yields no usable name,
// such as the body of a scalar request.
var defaultParamNames = map[string]string{
	"body":   "body",
	"query":  "query_param",
	"path":   "path_param",
	"header": "header_param",
	"cookie": "cookie_param",
}

// newAPIParameter names the argument the way adk-python's ApiParameter does:
// the spec name when preserveName is set, else (or when that is empty) the
// spec name in snake_case, else a default for the location. Unlike
// adk-python, it does not prefix Python keywords with "param_": the names are
// map keys here, not Python identifiers.
func newAPIParameter(originalName, location string, schema map[string]any, required, preserveName bool) *apiParameter {
	var pyName string
	if preserveName {
		pyName = originalName
	}
	if pyName == "" {
		pyName = snakeCase(originalName)
	}
	if pyName == "" {
		pyName = defaultParamNames[location]
	}
	if pyName == "" {
		pyName = "value"
	}
	return &apiParameter{
		originalName: originalName,
		location:     location,
		pyName:       pyName,
		schema:       schema,
		required:     required,
	}
}

// requestBodyInfo describes how an operation's request body is sent: the media
// type the body is encoded as, and whether its schema is an object (whose
// properties are spread across several arguments) rather than a single value.
type requestBodyInfo struct {
	mediaType string
	object    bool
}

// parseOperation returns the arguments of an OpenAPI operation object: its
// parameters, then its request body, with clashing names made unique, plus how
// the request body is sent. It is adk-python's OperationParser
// (openapi_spec_parser/operation_parser.py). The body info is nil when the
// operation has no request body.
func parseOperation(op *openapi3.Operation, preserveNames bool, budget *schemaBudget) ([]*apiParameter, *requestBodyInfo, error) {
	params, err := operationParameters(op, preserveNames, budget)
	if err != nil {
		return nil, nil, err
	}
	body, info, err := requestBodyParameters(op, preserveNames, budget)
	if err != nil {
		return nil, nil, err
	}
	params = append(params, body...)
	dedupeParamNames(params)
	if err := checkHeaderParams(params); err != nil {
		return nil, nil, err
	}
	return params, info, nil
}

// checkHeaderParams reports header parameters that name the same header.
// Header names are case-insensitive, so "X-Id" and "x-id" would be sent as one
// header with only one of the two values, and a "user-agent" parameter would
// replace the User-Agent the tool sets. adk-python sends both values as two
// headers; here the spec is refused instead, since nothing at call time can
// tell which value the server should get.
func checkHeaderParams(params []*apiParameter) error {
	seen := map[string]string{"User-Agent": ""}
	for _, p := range params {
		if p.location != "header" {
			continue
		}
		key := http.CanonicalHeaderKey(p.originalName)
		prev, ok := seen[key]
		switch {
		case ok && prev == "":
			return fmt.Errorf("header parameter %q is the %s header the tool sets", p.originalName, key)
		case ok:
			return fmt.Errorf("header parameters %q and %q are the same header", prev, p.originalName)
		}
		seen[key] = p.originalName
	}
	return nil
}

var parameterLocations = map[string]bool{"query": true, "header": true, "path": true, "cookie": true}

func operationParameters(op *openapi3.Operation, preserveNames bool, budget *schemaBudget) ([]*apiParameter, error) {
	var params []*apiParameter
	for i, ref := range op.Parameters {
		// A reference left unresolved is skipped rather than rejected, as in
		// adk-python: one dangling pointer must not take down every tool.
		if ref == nil || ref.Value == nil {
			continue
		}
		p := ref.Value
		if p.Name == "" {
			return nil, fmt.Errorf("parameter %d has no name", i)
		}
		if !parameterLocations[p.In] {
			return nil, fmt.Errorf("parameter %q has an unsupported location", p.Name)
		}
		schema, err := schemaMap(p.Schema, budget)
		if err != nil {
			return nil, fmt.Errorf("parameter %q: %w", p.Name, err)
		}
		if d, _ := schema["description"].(string); d == "" {
			// adk-python writes the parameter's description into its schema,
			// as "" when there is none.
			schema["description"] = p.Description
		}
		// OpenAPI requires every path parameter, and the URL cannot be built
		// without one, so it is required even when the spec leaves the flag out.
		required := p.In == "path" || p.Required
		param := newAPIParameter(p.Name, p.In, schema, required, preserveNames)
		param.style = p.Style
		param.explode = p.Explode
		params = append(params, param)
	}
	return params, nil
}

// requestBodyParameters returns the arguments for the first media type of
// the request body, plus how it is sent: an object's properties, one argument
// "array" for an array, and one argument for anything else.
func requestBodyParameters(op *openapi3.Operation, preserveNames bool, budget *schemaBudget) ([]*apiParameter, *requestBodyInfo, error) {
	if op.RequestBody == nil {
		return nil, nil, nil
	}
	if op.RequestBody.Value == nil {
		return nil, nil, fmt.Errorf("request body contains unresolved reference %q", op.RequestBody.Ref)
	}
	content := op.RequestBody.Value.Content
	if len(content) == 0 {
		return nil, nil, nil
	}
	mediaType := orderedKeys(content, mediaTypeOrigin)[0]
	media := content[mediaType]
	if media == nil {
		return nil, nil, fmt.Errorf("request body media type %q must be an object", mediaType)
	}
	schema, err := schemaMap(media.Schema, budget)
	if err != nil {
		return nil, nil, fmt.Errorf("request body media type %q: %w", mediaType, err)
	}

	switch typ, _ := schema["type"].(string); typ {
	case "object":
		info := &requestBodyInfo{mediaType: mediaType, object: true}
		props, _ := schema["properties"].(map[string]any)
		if len(props) == 0 {
			return nil, info, nil
		}
		required := map[string]bool{}
		if list, ok := schema["required"].([]any); ok {
			for _, r := range list {
				if s, ok := r.(string); ok {
					required[s] = true
				}
			}
		}
		// The properties are taken in the order of the spec, which the
		// converted schema, a Go map, no longer holds.
		var names []string
		if s := media.Schema; s != nil && s.Value != nil && len(s.Value.Properties) == len(props) {
			names = orderedKeys(s.Value.Properties, schemaRefOrigin)
		} else {
			names = slices.Sorted(maps.Keys(props))
		}
		params := make([]*apiParameter, 0, len(names))
		for _, name := range names {
			// A property no value satisfies would be an argument the model
			// can never fill, so it is rejected, as by adk-python; a false
			// schema nested deeper is a valid constraint and is kept.
			if props[name] == false {
				return nil, nil, fmt.Errorf("request body media type %q: properties %q: %w", mediaType, name, errFalseSchema)
			}
			ps, _ := props[name].(map[string]any)
			if ps == nil {
				ps = map[string]any{}
			}
			param := newAPIParameter(name, "body", ps, required[name], preserveNames)
			if enc := media.Encoding[name]; enc != nil {
				param.style = enc.Style
				param.explode = enc.Explode
			}
			params = append(params, param)
		}
		return params, info, nil
	case "array":
		info := &requestBodyInfo{mediaType: mediaType, object: false}
		return []*apiParameter{newAPIParameter("array", "body", schema, false, false)}, info, nil
	}
	// A body without a type, such as a oneOf, gets the name "body" rather
	// than an empty one; a scalar keeps adk-python's empty name, which also
	// ends up as "body".
	name := ""
	if truthy(schema["oneOf"]) || truthy(schema["anyOf"]) || truthy(schema["allOf"]) || !truthy(schema["type"]) {
		name = "body"
	}
	info := &requestBodyInfo{mediaType: mediaType, object: false}
	return []*apiParameter{newAPIParameter(name, "body", schema, false, false)}, info, nil
}

// truthy reports whether v is true in Python's sense.
func truthy(v any) bool {
	switch v := v.(type) {
	case nil:
		return false
	case bool:
		return v
	case string:
		return v != ""
	case []any:
		return len(v) > 0
	case map[string]any:
		return len(v) > 0
	case float64:
		return v != 0
	}
	return true
}

// dedupeParamNames renames arguments whose names clash to name_0, name_1 and
// so on, in order. It is adk-python's _dedupe_param_names, which counts only
// the names it started with, so a renamed argument can still clash with one
// that was given that name in the spec.
func dedupeParamNames(params []*apiParameter) {
	counts := map[string]int{}
	for _, p := range params {
		n, seen := counts[p.pyName]
		if !seen {
			counts[p.pyName] = 0
			continue
		}
		counts[p.pyName] = n + 1
		p.pyName = fmt.Sprintf("%s_%d", p.pyName, n)
	}
}

// parametersSchema returns the JSON schema of a tool's arguments, as
// adk-python's get_json_schema builds it. required is always present, even
// when it is empty.
func parametersSchema(operationID string, params []*apiParameter) map[string]any {
	props := make(map[string]any, len(params))
	required := []string{}
	for _, p := range params {
		props[p.pyName] = p.schema
		if p.required {
			required = append(required, p.pyName)
		}
	}
	title := operationID
	if title == "" {
		title = "unnamed"
	}
	return map[string]any{
		"properties": props,
		"required":   required,
		"title":      title + "_Arguments",
		"type":       "object",
	}
}
