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
	"strings"

	"google.golang.org/adk/v2/tool/toolauth"
)

// parsedOperation is one operation of a specification, ready to become a
// tool.
type parsedOperation struct {
	name        string
	description string
	endpoint    Endpoint
	op          *orderedMap
	details     *parsedOpDetails
	scheme      *toolauth.Scheme
}

// httpMethods is the order in which a path item's operations become tools.
var httpMethods = []string{"get", "post", "put", "delete", "patch", "head", "options", "trace"}

// parseSpecInput decodes the specification cfg holds: Spec when it is
// non-empty, SpecText otherwise.
func parseSpecInput(cfg Config) (*orderedMap, error) {
	if len(cfg.Spec) > 0 {
		return normalizeFromGoMap(cfg.Spec, ErrInvalidSpec)
	}
	if cfg.SpecText == "" {
		return nil, ErrNoSpec
	}
	var v any
	var err error
	switch cfg.SpecType {
	case "", SpecTypeJSON:
		v, err = decodeOrderedJSON(cfg.SpecText)
	case SpecTypeYAML:
		v, err = decodeOrderedYAML(cfg.SpecText)
	default:
		return nil, fmt.Errorf("%w: Unsupported spec type: %s", ErrUnsupportedSpecType, cfg.SpecType)
	}
	if err != nil {
		return nil, err
	}
	m, ok := v.(*orderedMap)
	if !ok {
		return nil, fmt.Errorf("%w: The OpenAPI specification must be an object", ErrInvalidSpec)
	}
	return m, nil
}

// refResolver replaces internal JSON references ({"$ref": "#/..."}) with
// copies of their targets.
type refResolver struct {
	doc *orderedMap
	// seen holds every reference met so far in the traversal; a reference
	// met again before it is resolved closes a cycle.
	seen   map[string]bool
	cache  map[string]any
	failed map[string]bool
}

// resolveReferences returns a copy of spec with internal references resolved.
// A reference met again while its target is being resolved is a cycle: that
// occurrence loses its $ref and keeps its other keys. A reference whose
// target does not exist, or is null, stays as it is at every occurrence. The
// keys next to a resolved $ref are dropped. A reference that does not start
// with "#" is an error wrapping ErrExternalRef.
func resolveReferences(spec *orderedMap) (*orderedMap, error) {
	r := &refResolver{doc: spec, seen: map[string]bool{}, cache: map[string]any{}, failed: map[string]bool{}}
	v, err := r.resolve(spec)
	if err != nil {
		return nil, err
	}
	return v.(*orderedMap), nil
}

func (r *refResolver) resolve(v any) (any, error) {
	switch v := v.(type) {
	case *orderedMap:
		if ref, ok := v.getString("$ref"); ok {
			return r.resolveRefObject(v, ref)
		}
		out := newOrderedMap()
		for _, k := range v.keys {
			e, err := r.resolve(v.values[k])
			if err != nil {
				return nil, err
			}
			out.setFrom(v, k, e)
		}
		return out, nil
	case []any:
		out := make([]any, len(v))
		for i, e := range v {
			var err error
			if out[i], err = r.resolve(e); err != nil {
				return nil, err
			}
		}
		return out, nil
	}
	return v, nil
}

func (r *refResolver) resolveRefObject(obj *orderedMap, ref string) (any, error) {
	if r.failed[ref] {
		return cloneValue(obj), nil
	}
	if r.seen[ref] {
		if cached, ok := r.cache[ref]; ok {
			return cloneValue(cached), nil
		}
		cut := newOrderedMap()
		for _, k := range obj.keys {
			if k != "$ref" {
				cut.setFrom(obj, k, cloneValue(obj.values[k]))
			}
		}
		return cut, nil
	}
	r.seen[ref] = true
	target, err := r.lookup(ref)
	if err != nil {
		return nil, err
	}
	if target == nil {
		r.failed[ref] = true
		return cloneValue(obj), nil
	}
	resolved, err := r.resolve(target)
	if err != nil {
		return nil, err
	}
	r.cache[ref] = resolved
	return cloneValue(resolved), nil
}

// lookup returns the value ref points to in the document, or nil when there
// is none. The parts of the pointer are used as written: "~1" and "~0" are
// not unescaped.
func (r *refResolver) lookup(ref string) (any, error) {
	parts := strings.Split(ref, "/")
	if parts[0] != "#" {
		return nil, fmt.Errorf("%w: External references not supported: %s", ErrExternalRef, ref)
	}
	var current any = r.doc
	for _, part := range parts[1:] {
		m, ok := current.(*orderedMap)
		if !ok {
			return nil, nil
		}
		if current, ok = m.get(part); !ok {
			return nil, nil
		}
	}
	return current, nil
}

// sanitizeSchemaTypes returns a copy of spec in which every object inside a
// "schema" or "schemas" value has a valid JSON Schema type: a type name is
// lower-cased and dropped when it is not one of array, boolean, integer,
// null, number, object and string, and a list of types keeps the valid names
// once each, in order, and is dropped when none is left. It exists because
// some services publish types such as "Any".
func sanitizeSchemaTypes(spec *orderedMap) *orderedMap {
	return sanitizeValue(spec, false).(*orderedMap)
}

func sanitizeValue(v any, inSchema bool) any {
	switch v := v.(type) {
	case *orderedMap:
		out := newOrderedMap()
		for _, k := range v.keys {
			e := sanitizeValue(v.values[k], inSchema || k == "schema" || k == "schemas")
			if inSchema && k == "type" {
				var keep bool
				if e, keep = sanitizedType(e); !keep {
					continue
				}
			}
			out.setFrom(v, k, e)
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, e := range v {
			out[i] = sanitizeValue(e, inSchema)
		}
		return out
	}
	return v
}

// sanitizedType returns the sanitized value of a schema's type and whether
// the type stays.
func sanitizedType(t any) (any, bool) {
	switch t := t.(type) {
	case string:
		lower := strings.ToLower(t)
		return lower, validSchemaTypes[lower]
	case []any:
		var valid []any
		seen := map[string]bool{}
		for _, e := range t {
			s, ok := e.(string)
			if !ok {
				continue
			}
			lower := strings.ToLower(s)
			if validSchemaTypes[lower] && !seen[lower] {
				seen[lower] = true
				valid = append(valid, lower)
			}
		}
		return valid, len(valid) > 0
	}
	return t, true
}

// collectOperations returns the operations of a resolved and sanitized
// specification in tool order.
func collectOperations(spec *orderedMap, preservePropertyNames bool) ([]parsedOperation, error) {
	baseURL := ""
	if servers, ok := spec.values["servers"].([]any); ok && len(servers) > 0 {
		if first, ok := servers[0].(*orderedMap); ok {
			baseURL, _ = first.getString("url")
		}
	}
	globalSecurity, _ := spec.get("security")
	globalSchemeName := requiredSchemeName(globalSecurity)
	components, _ := spec.getMap("components")
	authSchemes, _ := components.getMap("securitySchemes")

	pathsVal, _ := spec.get("paths")
	if pathsVal == nil {
		return nil, nil
	}
	paths, ok := pathsVal.(*orderedMap)
	if !ok {
		return nil, fmt.Errorf("%w: paths must be an object", ErrInvalidSpec)
	}
	var ops []parsedOperation
	for _, path := range paths.keys {
		itemVal := paths.values[path]
		if itemVal == nil {
			continue
		}
		item, ok := itemVal.(*orderedMap)
		if !ok {
			return nil, fmt.Errorf("%w: path item %q must be an object", ErrInvalidSpec, path)
		}
		for _, method := range httpMethods {
			opVal, _ := item.get(method)
			if opVal == nil {
				continue
			}
			parsed, err := parseSpecOperation(opVal, item, path, method, preservePropertyNames)
			if err != nil {
				return nil, err
			}
			parsed.endpoint = Endpoint{BaseURL: baseURL, Path: path, Method: method}
			schemeName := parsed.details.authSchemeName
			if security, _ := parsed.op.get("security"); schemeName == "" && security == nil {
				schemeName = globalSchemeName
			}
			if parsed.scheme, err = lookupScheme(authSchemes, schemeName); err != nil {
				return nil, fmt.Errorf("%s %s: %w", method, path, err)
			}
			ops = append(ops, *parsed)
		}
	}
	return ops, nil
}

// parseSpecOperation parses the operation at path and method, merging in the
// path item's parameters and naming it after its path and method when it has
// no operationId.
func parseSpecOperation(opVal any, item *orderedMap, path, method string, preservePropertyNames bool) (*parsedOperation, error) {
	src, ok := opVal.(*orderedMap)
	if !ok {
		return nil, invalidOperation("%s %s: the operation must be an object, got %s", method, path, jsonTypeName(opVal))
	}
	op := cloneValue(src).(*orderedMap)
	opParams, _ := op.get("parameters")
	pathParams, _ := item.get("parameters")
	merged, err := mergeOperationParameters(opParams, pathParams)
	if err != nil {
		return nil, fmt.Errorf("%s %s: %w", method, path, err)
	}
	op.set("parameters", merged)
	if _, ok := op.get("operationId"); !ok {
		op.set("operationId", toSnakeCase(path+"_"+method))
	}
	details, err := parseOperation(op, preservePropertyNames, true)
	if err != nil {
		return nil, fmt.Errorf("%s %s: %w", method, path, err)
	}
	id, _ := op.getString("operationId")
	description, _ := op.getString("description")
	if description == "" {
		description, _ = op.getString("summary")
	}
	return &parsedOperation{
		// The cut name is snake-cased a second time, which drops an
		// underscore the cut leaves at the end.
		name:        truncateRunes(toSnakeCase(truncateRunes(toSnakeCase(id), maxToolNameLen)), maxToolNameLen),
		description: description,
		op:          op,
		details:     details,
	}, nil
}

// mergeOperationParameters returns the operation's parameters followed by
// the path item's parameters that the operation does not redefine with the
// same name and location, as OpenAPI specifies. A null list counts as empty.
func mergeOperationParameters(opParamsVal, pathParamsVal any) ([]any, error) {
	opParams, err := parameterList(opParamsVal)
	if err != nil {
		return nil, err
	}
	pathParams, err := parameterList(pathParamsVal)
	if err != nil {
		return nil, err
	}
	defined := map[paramKey]bool{}
	merged := make([]any, 0, len(opParams)+len(pathParams))
	for _, p := range opParams {
		if k, ok := parameterKey(p); ok {
			defined[k] = true
		}
		merged = append(merged, cloneValue(p))
	}
	for _, p := range pathParams {
		if k, ok := parameterKey(p); ok && defined[k] {
			continue
		}
		merged = append(merged, cloneValue(p))
	}
	return merged, nil
}

func parameterList(v any) ([]any, error) {
	if v == nil {
		return nil, nil
	}
	list, ok := v.([]any)
	if !ok {
		return nil, invalidOperation("parameters must be an array, got %s", jsonTypeName(v))
	}
	return list, nil
}

// paramKey identifies a parameter by its name and location.
type paramKey struct{ name, in string }

// parameterKey returns the key of a parameter object that has a string name
// and location.
func parameterKey(p any) (paramKey, bool) {
	m, ok := p.(*orderedMap)
	if !ok {
		return paramKey{}, false
	}
	name, okName := m.getString("name")
	in, okIn := m.getString("in")
	return paramKey{name, in}, okName && okIn
}

// lookupScheme returns the security scheme named name, or nil when name is
// empty or names no scheme.
func lookupScheme(schemes *orderedMap, name string) (*toolauth.Scheme, error) {
	if name == "" {
		return nil, nil
	}
	v, _ := schemes.get(name)
	if v == nil {
		return nil, nil
	}
	data, err := json.Marshal(toPlainValue(v))
	if err != nil {
		return nil, fmt.Errorf("%w: security scheme %q: %w", ErrInvalidSpec, name, err)
	}
	var scheme toolauth.Scheme
	if err := json.Unmarshal(data, &scheme); err != nil {
		return nil, fmt.Errorf("%w: security scheme %q: %w", ErrInvalidSpec, name, err)
	}
	return &scheme, nil
}
