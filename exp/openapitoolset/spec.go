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
//
// A document whose "openapi" version kin-openapi does not know as 3.0, 3.1 or
// 3.2 is an error, where adk-python reads any document as OpenAPI 3. A
// Swagger 2.0 spec read that way has its parameter types, host and body
// parameters dropped without a word, leaving tools with untyped arguments and
// no server; a document with no version, such as one that is not a spec at
// all, would give a toolset with no tools.
func loadSpec(data []byte) (*openapi3.T, error) {
	loader := openapi3.NewLoader()
	loader.IncludeOrigin = true
	loader.IsExternalRefsAllowed = false
	doc, err := loader.LoadFromData(data)
	if err != nil {
		return nil, err
	}
	if !doc.IsOpenAPI30() && !doc.IsOpenAPI31OrLater() {
		return nil, fmt.Errorf("%w: openapi version %q", errUnsupportedVersion, doc.OpenAPI)
	}
	return doc, nil
}

// errUnsupportedVersion is the error for a document whose "openapi" version
// is not one kin-openapi reads: 3.0.x up to 3.0.4, 3.1.x up to 3.1.2, or
// 3.2.x up to 3.2.1.
var errUnsupportedVersion = errors.New("not a supported OpenAPI 3 document")

// parseSpec turns an OpenAPI document into its operations. It is
// adk-python's OpenApiSpecParser.parse: each method of each path is parsed,
// in the order of the spec.
func parseSpec(doc *openapi3.T, preserveNames bool) ([]*parsedOperation, error) {
	// The first server's URL, as adk-python takes it.
	var baseURL string
	if len(doc.Servers) > 0 && doc.Servers[0] != nil {
		baseURL = doc.Servers[0].URL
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
			parsed, err := parseSpecOperation(op, pathItem, path, method, baseURL, preserveNames)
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

func parseSpecOperation(op *openapi3.Operation, pathItem *openapi3.PathItem, path, method, baseURL string, preserveNames bool) (*parsedOperation, error) {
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
		operation:   opJSON,
	}, nil
}

// resolvedOperationJSON returns the operation JSON op with every local
// reference "#/..." replaced by the value it points at in root. A reference
// that refers back to a value it is nested in is cut to {}, as schemas are
// for the function declaration; one that points at nothing is left as is. A
// result of more than [maxExpandedNodes] objects and arrays is an error.
func resolvedOperationJSON(op []byte, root map[string]any) ([]byte, error) {
	var v any
	if err := json.Unmarshal(op, &v); err != nil {
		return nil, err
	}
	r := &refResolver{root: root, active: map[string]bool{}, budget: maxExpandedNodes}
	resolved, err := r.resolve(v)
	if err != nil {
		return nil, err
	}
	return json.Marshal(resolved)
}

type refResolver struct {
	root map[string]any
	// active holds the references being resolved, to break cycles.
	active map[string]bool
	// budget is how many more objects and arrays may be copied; see
	// [maxExpandedNodes].
	budget int
}

func (r *refResolver) resolve(v any) (any, error) {
	switch x := v.(type) {
	case map[string]any:
		if ref, ok := x["$ref"].(string); ok && strings.HasPrefix(ref, "#/") {
			if r.active[ref] {
				return map[string]any{}, nil
			}
			if target, ok := jsonPointer(r.root, ref[2:]); ok {
				r.active[ref] = true
				defer delete(r.active, ref)
				return r.resolve(target)
			}
		}
		if r.budget--; r.budget < 0 {
			return nil, errSpecTooLarge
		}
		out := make(map[string]any, len(x))
		for k, val := range x {
			resolved, err := r.resolve(val)
			if err != nil {
				return nil, err
			}
			out[k] = resolved
		}
		return out, nil
	case []any:
		if r.budget--; r.budget < 0 {
			return nil, errSpecTooLarge
		}
		out := make([]any, len(x))
		for i, val := range x {
			resolved, err := r.resolve(val)
			if err != nil {
				return nil, err
			}
			out[i] = resolved
		}
		return out, nil
	}
	return v, nil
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
