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
	"strings"
)

// apiParam is one parameter of a tool's declaration: an operation parameter,
// a property of an object request body, or the whole request body.
type apiParam struct {
	// declName is the name the declaration offers the model, unique within
	// the operation.
	declName string
	// schema is the parameter's schema as the declaration shows it.
	schema   *orderedMap
	required bool
}

// parsedOpDetails is what parseOperation reads from an operation.
type parsedOpDetails struct {
	params []apiParam
	// schema is the declaration's parameters JSON schema.
	schema map[string]any
}

var (
	validSchemaTypes   = map[string]bool{"array": true, "boolean": true, "integer": true, "null": true, "number": true, "object": true, "string": true}
	parameterLocations = map[string]bool{"query": true, "header": true, "path": true, "cookie": true}
	// singleSubSchemaKeys and listSubSchemaKeys are the schema keywords whose
	// value is one schema or an array of schemas.
	singleSubSchemaKeys = []string{"items", "contains", "additionalProperties", "propertyNames", "unevaluatedItems", "unevaluatedProperties", "contentSchema", "not", "if", "then", "else"}
	listSubSchemaKeys   = []string{"prefixItems", "allOf", "anyOf", "oneOf"}
	schemaMapKeyOrder   = []string{"properties", "patternProperties", "$defs", "dependentSchemas"}
)

func invalidOperation(format string, args ...any) error {
	return fmt.Errorf("%w: "+format, append([]any{ErrInvalidOperation}, args...)...)
}

// parseOperation validates op and computes its declaration parameters and
// schema.
func parseOperation(op *orderedMap, preservePropertyNames bool) (*parsedOpDetails, error) {
	if err := validateOperationModel(op); err != nil {
		return nil, err
	}
	params, err := processOperationParameters(op, preservePropertyNames)
	if err != nil {
		return nil, err
	}
	bodyParams, err := processRequestBody(op, preservePropertyNames)
	if err != nil {
		return nil, err
	}
	if err := processReturnValue(op); err != nil {
		return nil, err
	}
	params = dedupeParamNames(append(params, bodyParams...))
	return &parsedOpDetails{
		params: params,
		schema: buildJSONSchema(op, params),
	}, nil
}

// validateOperationModel checks the parts of an OpenAPI Operation object
// that the parser reads: parameters, requestBody and responses, and the
// schemas under them. Other fields are not checked.
func validateOperationModel(op *orderedMap) error {
	if err := validateParameters(op); err != nil {
		return err
	}
	if err := validateRequestBody(op); err != nil {
		return err
	}
	responses, _ := op.get("responses")
	if responses == nil {
		return nil
	}
	if _, ok := responses.(*orderedMap); !ok {
		return invalidOperation("responses must be an object, got %s", jsonTypeName(responses))
	}
	return nil
}

func validateParameters(op *orderedMap) error {
	params, _ := op.get("parameters")
	if params == nil {
		return nil
	}
	list, ok := params.([]any)
	if !ok {
		return invalidOperation("parameters must be an array, got %s", jsonTypeName(params))
	}
	for i, p := range list {
		pm, ok := p.(*orderedMap)
		if !ok {
			return invalidOperation("parameter %d must be an object, got %s", i, jsonTypeName(p))
		}
		if _, isRef := pm.getString("$ref"); isRef {
			continue
		}
		if _, ok := pm.getString("name"); !ok {
			return invalidOperation("parameter %d has no string name", i)
		}
		if in, _ := pm.getString("in"); !parameterLocations[in] {
			return invalidOperation("parameter %d: in must be one of query, header, path or cookie", i)
		}
		if err := validateTopSchema(pm, fmt.Sprintf("parameter %d", i)); err != nil {
			return err
		}
	}
	return nil
}

func validateRequestBody(op *orderedMap) error {
	body, _ := op.get("requestBody")
	if body == nil {
		return nil
	}
	bm, ok := body.(*orderedMap)
	if !ok {
		return invalidOperation("requestBody must be an object, got %s", jsonTypeName(body))
	}
	if _, isRef := bm.getString("$ref"); isRef {
		return nil
	}
	content, ok := bm.getMap("content")
	if !ok {
		return invalidOperation("requestBody must have a content object")
	}
	for _, mt := range content.keys {
		mo, ok := content.values[mt].(*orderedMap)
		if !ok {
			return invalidOperation("request body media type %q must be an object", mt)
		}
		if err := validateTopSchema(mo, fmt.Sprintf("request body media type %q", mt)); err != nil {
			return err
		}
	}
	return nil
}

// validateTopSchema checks the schema of a Parameter or MediaType object,
// which must be a schema object: booleans are rejected there.
func validateTopSchema(holder *orderedMap, context string) error {
	schema, _ := holder.get("schema")
	if schema == nil {
		return nil
	}
	if _, ok := schema.(*orderedMap); !ok {
		return invalidOperation("%s: schema must be an object, got %s", context, jsonTypeName(schema))
	}
	return validateSchemaNode(schema, context)
}

// validateSchemaNode checks a schema: its type is a valid type name or a list
// of them, its sub-schemas are schemas or booleans, and its property maps are
// objects of schemas.
func validateSchemaNode(schema any, context string) error {
	switch s := schema.(type) {
	case nil, bool:
		return nil
	case *orderedMap:
		if err := validateSchemaType(s, context); err != nil {
			return err
		}
		for _, k := range singleSubSchemaKeys {
			if err := validateSchemaNode(schemaValue(s, k), context); err != nil {
				return err
			}
		}
		for _, k := range listSubSchemaKeys {
			v, _ := s.get(k)
			if v == nil {
				continue
			}
			list, ok := v.([]any)
			if !ok {
				return invalidOperation("%s: %s must be an array of schemas", context, k)
			}
			for _, e := range list {
				if err := validateSchemaNode(e, context); err != nil {
					return err
				}
			}
		}
		for _, k := range schemaMapKeyOrder {
			v, _ := s.get(k)
			if v == nil {
				continue
			}
			m, ok := v.(*orderedMap)
			if !ok {
				return invalidOperation("%s: %s must be an object", context, k)
			}
			for _, name := range m.keys {
				if err := validateSchemaNode(m.values[name], context); err != nil {
					return err
				}
			}
		}
		return nil
	}
	return invalidOperation("%s: a schema must be an object or a boolean, got %s", context, jsonTypeName(schema))
}

// schemaValue returns the value of key, or nil when it is absent.
func schemaValue(s *orderedMap, key string) any {
	v, _ := s.get(key)
	return v
}

func validateSchemaType(s *orderedMap, context string) error {
	t, _ := s.get("type")
	switch t := t.(type) {
	case nil:
		return nil
	case string:
		if validSchemaTypes[t] {
			return nil
		}
	case []any:
		ok := true
		for _, e := range t {
			name, isString := e.(string)
			ok = ok && isString && validSchemaTypes[name]
		}
		if ok {
			return nil
		}
	}
	return invalidOperation("%s: schema type must be one of array, boolean, integer, null, number, object or string", context)
}

// jsonTypeName names the JSON type of v.
func jsonTypeName(v any) string {
	switch v.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case float64:
		return "number"
	case string:
		return "string"
	case []any:
		return "array"
	case *orderedMap:
		return "object"
	}
	return fmt.Sprintf("%T", v)
}

// normalizeSchema returns a copy of a schema value for a declaration
// parameter: a null value, or true where allowBool is set, is the empty
// schema. false is an error, as it accepts no value.
func normalizeSchema(val any, context string, allowBool bool) (*orderedMap, error) {
	switch v := val.(type) {
	case nil:
		return newOrderedMap(), nil
	case bool:
		if !v {
			return nil, invalidOperation("%s uses an unsatisfiable false schema", context)
		}
		if allowBool {
			return newOrderedMap(), nil
		}
	case *orderedMap:
		return cloneValue(v).(*orderedMap), nil
	}
	return nil, invalidOperation("%s must be an OpenAPI schema, got %s", context, jsonTypeName(val))
}

// processOperationParameters reads the operation's parameters. Unresolved
// references are skipped, so that one dangling pointer does not make the
// whole operation unusable.
func processOperationParameters(op *orderedMap, preservePropertyNames bool) ([]apiParam, error) {
	list, _ := op.values["parameters"].([]any)
	var params []apiParam
	for _, p := range list {
		pm, ok := p.(*orderedMap)
		if !ok {
			continue
		}
		if _, isRef := pm.getString("$ref"); isRef {
			continue
		}
		name, _ := pm.getString("name")
		location, _ := pm.getString("in")
		schemaVal, _ := pm.get("schema")
		schema, err := normalizeSchema(schemaVal, fmt.Sprintf("operation parameter %q", name), false)
		if err != nil {
			return nil, err
		}
		// The parameter's description goes into the declaration's copy of the
		// schema; the operation's own schema object is left as it is.
		if d, _ := schema.getString("description"); d == "" {
			desc, _ := pm.getString("description")
			schema.set("description", desc)
		}
		required, _ := pm.values["required"].(bool)
		params = append(params, newAPIParam(name, location, schema, required, preservePropertyNames))
	}
	return params, nil
}

func newAPIParam(name, location string, schema *orderedMap, required, preservePropertyNames bool) apiParam {
	return apiParam{
		declName: inferParamName(name, location, preservePropertyNames),
		schema:   schema,
		required: required,
	}
}

// locationDefaultNames name a parameter whose own name gives no identifier.
var locationDefaultNames = map[string]string{
	"body":   "body",
	"query":  "query_param",
	"path":   "path_param",
	"header": "header_param",
	"cookie": "cookie_param",
}

// inferParamName returns the declaration name of a parameter: its name in
// snake_case (or unchanged when preservePropertyNames is set) with reserved
// words prefixed by "param_", or a name derived from its location when that
// is empty.
func inferParamName(originalName, location string, preservePropertyNames bool) string {
	base := originalName
	if !preservePropertyNames {
		base = toSnakeCase(originalName)
	}
	if name := prefixReservedName(base); name != "" {
		return name
	}
	if name, ok := locationDefaultNames[location]; ok {
		return name
	}
	return "value"
}

// processRequestBody reads the first media type of the request body: an
// object schema gives one parameter per property, an array schema one
// parameter named "array", and any other schema one parameter named "body".
func processRequestBody(op *orderedMap, preservePropertyNames bool) ([]apiParam, error) {
	body, _ := op.get("requestBody")
	if body == nil {
		return nil, nil
	}
	bm := body.(*orderedMap)
	if ref, isRef := bm.getString("$ref"); isRef {
		return nil, invalidOperation("Request body contains unresolved reference %q", ref)
	}
	content, _ := bm.getMap("content")
	if content.len() == 0 {
		return nil, nil
	}
	mediaType := content.keys[0]
	mediaObj := content.values[mediaType].(*orderedMap)
	schemaVal, _ := mediaObj.get("schema")
	schema, err := normalizeSchema(schemaVal, fmt.Sprintf("request body media type %q", mediaType), false)
	if err != nil {
		return nil, err
	}
	bodyType, _ := schema.getString("type")

	switch bodyType {
	case "object":
		props, _ := schema.getMap("properties")
		required := map[string]bool{}
		if reqList, ok := schema.values["required"].([]any); ok {
			for _, r := range reqList {
				if s, ok := r.(string); ok {
					required[s] = true
				}
			}
		}
		var params []apiParam
		for _, name := range props.keysOrNil() {
			propSchema, err := normalizeSchema(props.values[name], fmt.Sprintf("request body property %q", name), true)
			if err != nil {
				return nil, err
			}
			params = append(params, newAPIParam(name, "body", propSchema, required[name], preservePropertyNames))
		}
		return params, nil
	case "array":
		return []apiParam{newAPIParam("array", "body", schema, false, preservePropertyNames)}, nil
	}
	return []apiParam{newAPIParam("body", "body", schema, false, preservePropertyNames)}, nil
}

// processReturnValue validates the response the tool's return value comes
// from: the smallest response code starting with "2", and the schema of its
// first media type that has one.
func processReturnValue(op *orderedMap) error {
	responses, _ := op.getMap("responses")
	var code string
	for _, k := range responses.keysOrNil() {
		if strings.HasPrefix(k, "2") && (code == "" || k < code) {
			code = k
		}
	}
	if code == "" {
		return nil
	}
	resp, ok := responses.values[code].(*orderedMap)
	if !ok {
		return invalidOperation("response %s must be an object, got %s", code, jsonTypeName(responses.values[code]))
	}
	if ref, isRef := resp.getString("$ref"); isRef {
		return invalidOperation("Response contains unresolved reference %q", ref)
	}
	if _, ok := resp.getString("description"); !ok {
		return invalidOperation("response %s must have a string description", code)
	}
	contentVal, _ := resp.get("content")
	if contentVal == nil {
		return nil
	}
	content, ok := contentVal.(*orderedMap)
	if !ok {
		return invalidOperation("response %s: content must be an object", code)
	}
	for _, mt := range content.keys {
		mo, ok := content.values[mt].(*orderedMap)
		if !ok {
			return invalidOperation("response media type %q must be an object", mt)
		}
		schema, _ := mo.get("schema")
		if schema == nil {
			continue
		}
		context := fmt.Sprintf("response media type %q", mt)
		if _, err := normalizeSchema(schema, context, false); err != nil {
			return err
		}
		return validateSchemaNode(schema, context)
	}
	return nil
}

// dedupeParamNames gives a parameter whose name is already taken the first
// free name of the form <name>_<n>, counting n from 0 per name.
func dedupeParamNames(params []apiParam) []apiParam {
	used := map[string]bool{}
	counts := map[string]int{}
	for i := range params {
		base := params[i].declName
		if !used[base] {
			used[base] = true
			continue
		}
		n := counts[base]
		name := fmt.Sprintf("%s_%d", base, n)
		for used[name] {
			n++
			name = fmt.Sprintf("%s_%d", base, n)
		}
		counts[base] = n + 1
		params[i].declName = name
		used[name] = true
	}
	return params
}

// buildJSONSchema returns the declaration's parameters schema.
func buildJSONSchema(op *orderedMap, params []apiParam) map[string]any {
	props := make(map[string]any, len(params))
	required := []string{}
	for _, p := range params {
		props[p.declName] = toDeclarationValue(p.schema)
		if p.required {
			required = append(required, p.declName)
		}
	}
	id, _ := op.getString("operationId")
	if id == "" {
		id = "unnamed"
	}
	return map[string]any{
		"type":       "object",
		"title":      id + "_Arguments",
		"properties": props,
		"required":   required,
	}
}
