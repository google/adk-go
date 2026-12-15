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
	"errors"
	"fmt"
	"strings"

	"github.com/getkin/kin-openapi/openapi3"

	"google.golang.org/adk/v2/tool/toolauth"
)

// parsedOperation is one operation of a spec, ready to become a tool:
// adk-python's ParsedOperation (openapi_spec_parser/openapi_spec_parser.py).
type parsedOperation struct {
	// name is the snake_case operationId, at most maxToolNameLength long.
	name        string
	description string
	endpoint    Endpoint
	operationID string
	params      []*apiParameter
	// body describes how the request body is sent, or nil when there is none.
	body *requestBodyInfo
	// authScheme is the scheme the operation's security requirement names,
	// or nil when it needs none.
	authScheme *toolauth.Scheme
	// operation is the JSON of the Operation object, with the path item's
	// parameters merged in and local references resolved.
	operation []byte
}

// httpMethods are the operation keys of a path item, in the order
// adk-python visits them.
var httpMethods = []string{"get", "post", "put", "delete", "patch", "head", "options", "trace"}

// loadSpec parses JSON or YAML text into an OpenAPI document with
// kin-openapi. Local $ref references are resolved by the loader, and a
// reference to another document is an error, so loading a spec never reads a
// file or the network. The positions of the entries are recorded, so that
// [orderedKeys] can recover the order of the text. The document is not
// validated: like adk-python, the toolset accepts specs with mistakes in
// parts it does not use, such as the invalid schema types [sanitizeType]
// drops.
func loadSpec(data []byte) (*openapi3.T, error) {
	loader := openapi3.NewLoader()
	loader.IncludeOrigin = true
	loader.IsExternalRefsAllowed = false
	return loader.LoadFromData(data)
}

// parseSpec turns an OpenAPI document into its operations. It is
// adk-python's OpenApiSpecParser.parse: each method of each path is parsed,
// in the order of the spec.
func parseSpec(doc *openapi3.T, preserveNames bool) ([]*parsedOperation, error) {
	// The first server's URL, as adk-python takes it.
	var baseURL string
	if len(doc.Servers) > 0 && doc.Servers[0] != nil {
		baseURL = doc.Servers[0].URL
	}
	globalScheme := requiredSchemeName(doc.Security)
	var schemes openapi3.SecuritySchemes
	if doc.Components != nil {
		schemes = doc.Components.SecuritySchemes
	}
	if doc.Paths == nil {
		return nil, nil
	}
	paths := doc.Paths.Map()
	// The document as JSON, which the operations' local references are
	// resolved against.
	var root map[string]any
	if b, err := json.Marshal(doc); err != nil {
		return nil, err
	} else if err := json.Unmarshal(b, &root); err != nil {
		return nil, err
	}

	var ops []*parsedOperation
	for _, path := range orderedKeys(paths, pathItemOrigin) {
		pathItem := paths[path]
		if pathItem == nil {
			continue
		}
		for _, method := range httpMethods {
			op := pathItem.GetOperation(strings.ToUpper(method))
			if op == nil {
				continue
			}
			parsed, err := parseSpecOperation(op, pathItem, path, method, baseURL, globalScheme, schemes, preserveNames)
			if err != nil {
				return nil, fmt.Errorf("%s %s: %w", strings.ToUpper(method), path, err)
			}
			if parsed.operation, err = resolvedOperationJSON(parsed.operation, root); err != nil {
				return nil, fmt.Errorf("%s %s: %w", strings.ToUpper(method), path, err)
			}
			ops = append(ops, parsed)
		}
	}
	return ops, nil
}

func parseSpecOperation(op *openapi3.Operation, pathItem *openapi3.PathItem, path, method, baseURL, globalScheme string, schemes openapi3.SecuritySchemes, preserveNames bool) (*parsedOperation, error) {
	// Each operation gets its own copy: the path item's parameters are added
	// to it, and the path item is shared by its methods.
	opCopy := *op
	op = &opCopy

	// Path-level parameters are appended, except those an operation-level
	// parameter of the same name and location overrides, so the model is not
	// asked for the same value twice.
	type paramKey struct{ name, in string }
	overridden := map[paramKey]bool{}
	for _, p := range op.Parameters {
		if p != nil && p.Value != nil {
			overridden[paramKey{p.Value.Name, p.Value.In}] = true
		}
	}
	params := append(openapi3.Parameters{}, op.Parameters...)
	for _, p := range pathItem.Parameters {
		if p != nil && p.Value != nil && overridden[paramKey{p.Value.Name, p.Value.In}] {
			continue
		}
		params = append(params, p)
	}
	op.Parameters = params

	if op.OperationID == "" {
		op.OperationID = snakeCase(path + "_" + method)
	}
	if op.OperationID == "" {
		return nil, errors.New("operation ID is missing")
	}

	parameters, body, err := parseOperation(op, preserveNames)
	if err != nil {
		return nil, err
	}

	// An operation that declares security of its own overrides the global
	// requirement, including when it declares that none is needed.
	schemeName := globalScheme
	if op.Security != nil {
		schemeName = requiredSchemeName(*op.Security)
	}
	var scheme *toolauth.Scheme
	if schemeName != "" {
		if ref := schemes[schemeName]; ref != nil && ref.Value != nil {
			if scheme, err = decodeScheme(ref.Value); err != nil {
				return nil, fmt.Errorf("security scheme %q: %w", schemeName, err)
			}
		}
	}

	description := op.Description
	if description == "" {
		description = op.Summary
	}
	opJSON, err := json.Marshal(op)
	if err != nil {
		return nil, err
	}
	return &parsedOperation{
		name:        truncate(snakeCase(op.OperationID), maxToolNameLength),
		description: description,
		endpoint:    Endpoint{BaseURL: baseURL, Path: path, Method: method},
		operationID: op.OperationID,
		params:      parameters,
		body:        body,
		authScheme:  scheme,
		operation:   opJSON,
	}, nil
}

// resolvedOperationJSON returns the operation JSON op with every local
// reference "#/..." replaced by the value it points at in root. A reference
// that refers back to a value it is nested in is cut to {}, as schemas are
// for the function declaration; one that points at nothing is left as is.
func resolvedOperationJSON(op []byte, root map[string]any) ([]byte, error) {
	var v any
	if err := json.Unmarshal(op, &v); err != nil {
		return nil, err
	}
	return json.Marshal(resolveLocalRefs(v, root, map[string]bool{}))
}

func resolveLocalRefs(v any, root map[string]any, active map[string]bool) any {
	switch x := v.(type) {
	case map[string]any:
		if ref, ok := x["$ref"].(string); ok && strings.HasPrefix(ref, "#/") {
			if active[ref] {
				return map[string]any{}
			}
			if target, ok := jsonPointer(root, ref[2:]); ok {
				active[ref] = true
				defer delete(active, ref)
				return resolveLocalRefs(target, root, active)
			}
		}
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = resolveLocalRefs(val, root, active)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, val := range x {
			out[i] = resolveLocalRefs(val, root, active)
		}
		return out
	}
	return v
}

// jsonPointer looks up the JSON pointer p (without its leading "#/") in root.
func jsonPointer(root any, p string) (any, bool) {
	cur := root
	for tok := range strings.SplitSeq(p, "/") {
		tok = strings.ReplaceAll(strings.ReplaceAll(tok, "~1", "/"), "~0", "~")
		m, ok := cur.(map[string]any)
		if !ok {
			return nil, false
		}
		if cur, ok = m[tok]; !ok {
			return nil, false
		}
	}
	return cur, true
}

// decodeScheme converts a kin-openapi security scheme to a toolauth one. Both
// use the OpenAPI field names, so the JSON encoding of one decodes as the
// other.
func decodeScheme(s *openapi3.SecurityScheme) (*toolauth.Scheme, error) {
	b, err := json.Marshal(s)
	if err != nil {
		return nil, err
	}
	var out toolauth.Scheme
	if err := json.Unmarshal(b, &out); err != nil {
		return nil, err
	}
	return &out, nil
}
