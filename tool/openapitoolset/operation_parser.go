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
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// apiParam is one parameter of a tool's declaration: an operation parameter,
// a property of an object request body, or the whole request body.
type apiParam struct {
	// originalName is the name sent on the wire.
	originalName string
	// location is "path", "query", "header", "cookie" or "body".
	location string
	// pyName is the name the declaration offers the model, unique within the
	// operation.
	pyName string
	// schema is the parameter's schema as the declaration shows it.
	schema   *orderedMap
	required bool
	// style and explode carry OpenAPI query parameter serialization directives.
	style   string
	explode *bool
	// hasDefault reports whether the schema has a non-null default, held in
	// defaultVal.
	hasDefault bool
	defaultVal any
}

// parsedOpDetails is what parseOperation reads from an operation.
type parsedOpDetails struct {
	params []apiParam
	// mediaType is the first media type of the request body, or "".
	mediaType string
	// bodyType is the string type of the request body's schema, or "" when it
	// has none or a list of types.
	bodyType string
	// schema is the declaration's parameters JSON schema.
	schema map[string]any
	// authSchemeName is the security scheme the operation's own security
	// requirement names, or "".
	authSchemeName string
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

// requiredSchemeName returns the name of the security scheme a security
// requirement list asks for: the first key of its first requirement, or ""
// when the list is empty or holds an empty requirement, which OpenAPI uses to
// make authentication optional.
func requiredSchemeName(securityVal any) string {
	list, ok := securityVal.([]any)
	if !ok || len(list) == 0 {
		return ""
	}
	for _, req := range list {
		if m, ok := req.(*orderedMap); !ok || m.len() == 0 {
			return ""
		}
	}
	return list[0].(*orderedMap).keys[0]
}

// parseOperation validates op and computes its declaration parameters and
// schema. requireOpID makes an empty or null operationId an error, as it is
// for operations of a specification.
func parseOperation(op *orderedMap, preservePropertyNames, requireOpID bool) (*parsedOpDetails, error) {
	if err := validateOperationModel(op); err != nil {
		return nil, err
	}
	if requireOpID {
		if id, _ := op.getString("operationId"); id == "" {
			return nil, invalidOperation("Operation ID is missing")
		}
	}
	params, err := processOperationParameters(op, preservePropertyNames)
	if err != nil {
		return nil, err
	}
	bodyParams, mediaType, bodyType, err := processRequestBody(op, preservePropertyNames)
	if err != nil {
		return nil, err
	}
	if err := processReturnValue(op); err != nil {
		return nil, err
	}
	params = dedupeParamNames(append(params, bodyParams...))
	security, _ := op.get("security")
	return &parsedOpDetails{
		params:         params,
		mediaType:      mediaType,
		bodyType:       bodyType,
		schema:         buildJSONSchema(op, params),
		authSchemeName: requiredSchemeName(security),
	}, nil
}

// validateOperationModel checks the parts of an OpenAPI Operation object
// that the parser reads: parameters, requestBody and responses, the schemas
// under them, and that the keys of responses, of content maps and of schema
// maps such as properties are strings. Other fields are not checked.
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
	rm, ok := responses.(*orderedMap)
	if !ok {
		return invalidOperation("responses must be an object, got %s", jsonTypeName(responses))
	}
	return checkStringKeys(rm, "responses")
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
		if req, _ := pm.get("required"); req != nil {
			if _, ok := req.(bool); !ok {
				return invalidOperation("parameter %d: required must be a boolean, got %s", i, jsonTypeName(req))
			}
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
	if err := checkStringKeys(content, "requestBody.content"); err != nil {
		return err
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
// of them, its required field is an array of strings, its sub-schemas are
// schemas or booleans, and its property maps have string keys.
func validateSchemaNode(schema any, context string) error {
	switch s := schema.(type) {
	case bool:
		return nil
	case *orderedMap:
		if err := validateSchemaType(s, context); err != nil {
			return err
		}
		if err := validateSchemaRequired(s, context); err != nil {
			return err
		}
		for _, k := range singleSubSchemaKeys {
			v, _ := s.get(k)
			if v == nil {
				continue
			}
			if err := validateSchemaNode(v, context); err != nil {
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
			if err := checkStringKeys(m, context+" "+k); err != nil {
				return err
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

func validateSchemaRequired(s *orderedMap, context string) error {
	req, _ := s.get("required")
	if req == nil {
		return nil
	}
	list, ok := req.([]any)
	if !ok {
		return invalidOperation("%s: required must be an array of strings, got %s", context, jsonTypeName(req))
	}
	for _, e := range list {
		if _, ok := e.(string); !ok {
			return invalidOperation("%s: required must be an array of strings, got element %s", context, jsonTypeName(e))
		}
	}
	return nil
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

// checkStringKeys rejects a key of m that came from a YAML scalar that is not
// a string.
func checkStringKeys(m *orderedMap, location string) error {
	for _, k := range m.keys {
		if m.nonStringKeys[k] {
			return invalidOperation("%s: key %s must be a string", location, k)
		}
	}
	return nil
}

// jsonTypeName names the JSON type of v.
func jsonTypeName(v any) string {
	switch v.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case float64, json.Number:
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
// references are skipped, so that one dangling pointer does not take down the
// whole toolset.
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
		// The description goes into the declaration's copy of the schema only,
		// not into the operation's own schema object.
		if d, _ := schema.getString("description"); d == "" {
			desc, _ := pm.getString("description")
			schema.set("description", desc)
		}
		required, _ := pm.values["required"].(bool)
		required = location == "path" || required
		style, _ := pm.getString("style")
		var explode *bool
		if b, ok := pm.values["explode"].(bool); ok {
			explode = &b
		}
		param := newAPIParam(name, location, schema, required, preservePropertyNames)
		param.style = style
		param.explode = explode
		params = append(params, param)
	}
	return params, nil
}

func newAPIParam(name, location string, schema *orderedMap, required, preservePropertyNames bool) apiParam {
	p := apiParam{
		originalName: name,
		location:     location,
		pyName:       inferParamName(name, location, preservePropertyNames),
		schema:       schema,
		required:     required,
	}
	if d, _ := schema.get("default"); d != nil {
		p.hasDefault = true
		p.defaultVal = d
	}
	return p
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
// snake_case (or unchanged when preservePropertyNames is set) with the words
// in reservedParamNames prefixed by "param_", or a name derived from its location
// when that is empty.
func inferParamName(originalName, location string, preservePropertyNames bool) string {
	base := originalName
	if !preservePropertyNames {
		base = toSnakeCase(originalName)
	}
	if name := prefixReservedParamName(base); name != "" {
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
func processRequestBody(op *orderedMap, preservePropertyNames bool) ([]apiParam, string, string, error) {
	body, _ := op.get("requestBody")
	if body == nil {
		return nil, "", "", nil
	}
	bm := body.(*orderedMap)
	if ref, isRef := bm.getString("$ref"); isRef {
		return nil, "", "", invalidOperation("Request body contains unresolved reference %q", ref)
	}
	content, _ := bm.getMap("content")
	if content.len() == 0 {
		return nil, "", "", nil
	}
	mediaType := content.keys[0]
	mediaObj := content.values[mediaType].(*orderedMap)
	schemaVal, _ := mediaObj.get("schema")
	schema, err := normalizeSchema(schemaVal, fmt.Sprintf("request body media type %q", mediaType), false)
	if err != nil {
		return nil, "", "", err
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
				return nil, "", "", err
			}
			params = append(params, newAPIParam(name, "body", propSchema, required[name], preservePropertyNames))
		}
		return params, mediaType, bodyType, nil
	case "array":
		return []apiParam{newAPIParam("array", "body", schema, false, preservePropertyNames)}, mediaType, bodyType, nil
	}
	// Both names become "body" in the declaration; the original name stays
	// "body" or empty.
	name := ""
	if !hasType(schema) || hasAny(schema, "oneOf", "anyOf", "allOf") {
		name = "body"
	}
	return []apiParam{newAPIParam(name, "body", schema, false, preservePropertyNames)}, mediaType, bodyType, nil
}

// keysOrNil returns the keys of m, or nil when m is nil.
func (m *orderedMap) keysOrNil() []string {
	if m == nil {
		return nil
	}
	return m.keys
}

// hasType reports whether schema has a non-empty type or list of types.
func hasType(schema *orderedMap) bool {
	switch t := schema.values["type"].(type) {
	case string:
		return t != ""
	case []any:
		return len(t) > 0
	}
	return false
}

// hasAny reports whether m has a non-empty array under any of keys.
func hasAny(m *orderedMap, keys ...string) bool {
	return slices.ContainsFunc(keys, func(k string) bool {
		list, _ := m.values[k].([]any)
		return len(list) > 0
	})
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
	if err := checkStringKeys(content, "response "+code+" content"); err != nil {
		return err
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
		base := params[i].pyName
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
		params[i].pyName = name
		used[name] = true
	}
	return params
}

// buildJSONSchema returns the declaration's parameters schema.
func buildJSONSchema(op *orderedMap, params []apiParam) map[string]any {
	props := make(map[string]any, len(params))
	required := []string{}
	for _, p := range params {
		props[p.pyName] = toDeclarationValue(p.schema)
		if p.required {
			required = append(required, p.pyName)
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
