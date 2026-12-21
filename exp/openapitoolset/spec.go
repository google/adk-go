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
	"go.yaml.in/yaml/v4"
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
	// parameters merged in and its references left as they are.
	operation []byte
}

// httpMethods are the operation keys of a path item, in the order
// adk-python visits them, followed by OpenAPI 3.2's query, which adk-python
// does not visit: the package reads 3.2 specs, and query is the one standard
// method 3.2 adds.
var httpMethods = []string{"get", "post", "put", "delete", "patch", "head", "options", "trace", "query"}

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
func loadSpec(data []byte, lim *specLimits) (*openapi3.T, error) {
	if err := checkYAMLAliases(data, &lim.aliases); err != nil {
		return nil, err
	}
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

// checkYAMLAliases spends what expanding the aliases in data would add from
// b, and returns b's error once it is spent. It parses data into a node
// tree, where an alias stays a pointer to its anchor, and measures each
// anchor's expansion once. JSON has no aliases, so a JSON document is not
// parsed twice; data that does not parse is left for the loader to report.
func checkYAMLAliases(data []byte, b *budget) error {
	if json.Valid(data) {
		return nil
	}
	var root yaml.Node
	if err := yaml.Unmarshal(data, &root); err != nil {
		return nil
	}
	c := aliasCounter{
		budget: b,
		sizes:  map[*yaml.Node]amount{},
		open:   map[*yaml.Node]bool{},
	}
	return c.walk(&root)
}

// aliasCounter spends what a YAML tree's aliases expand to from a budget.
type aliasCounter struct {
	budget *budget
	// sizes holds the expansion of each node already measured.
	sizes map[*yaml.Node]amount
	// open holds the nodes being measured, so that an anchor whose value
	// aliases itself, which the decoder rejects, does not recurse forever.
	open map[*yaml.Node]bool
}

// walk visits the nodes of the tree at n as written and spends the expansion
// of each alias's anchor, returning the budget's error once it is spent.
func (c *aliasCounter) walk(n *yaml.Node) error {
	if n.Kind == yaml.AliasNode {
		return c.budget.spend(c.size(n.Alias))
	}
	for _, child := range n.Content {
		if err := c.walk(child); err != nil {
			return err
		}
	}
	return nil
}

// size returns how many nodes, and bytes of keys and scalar values, n
// expands to with its aliases followed. Each count stops just past
// [aliasLimit], so that it cannot overflow.
func (c *aliasCounter) size(n *yaml.Node) amount {
	if n == nil || c.open[n] {
		return amount{nodes: 1}
	}
	if s, ok := c.sizes[n]; ok {
		return s
	}
	c.open[n] = true
	defer delete(c.open, n)
	s := amount{nodes: 1, bytes: len(n.Value)}
	if n.Kind == yaml.AliasNode {
		s = c.size(n.Alias)
	} else {
		for _, child := range n.Content {
			cs := c.size(child)
			s.nodes = min(s.nodes+cs.nodes, aliasLimit.nodes+1)
			s.bytes = min(s.bytes+cs.bytes, aliasLimit.bytes+1)
			if s.nodes > aliasLimit.nodes || s.bytes > aliasLimit.bytes {
				break
			}
		}
	}
	c.sizes[n] = s
	return s
}

// errUnsupportedVersion is the error for a document whose "openapi" version
// is not one kin-openapi reads: 3.0.x up to 3.0.4, 3.1.x up to 3.1.2, or
// 3.2.x up to 3.2.1.
var errUnsupportedVersion = errors.New("not a supported OpenAPI 3 document")

// parseSpec turns an OpenAPI document into its operations. It is
// adk-python's OpenApiSpecParser.parse: each method of each path is parsed,
// in the order of the spec.
func parseSpec(doc *openapi3.T, preserveNames bool, lim *specLimits) ([]*parsedOperation, error) {
	// The first server's URL, as adk-python takes it.
	var baseURL string
	if len(doc.Servers) > 0 && doc.Servers[0] != nil {
		baseURL = doc.Servers[0].URL
	}
	if doc.Paths == nil {
		return nil, nil
	}
	paths := doc.Paths.Map()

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
			parsed, err := parseSpecOperation(op, pathItem, path, method, baseURL, preserveNames, lim)
			if err != nil {
				return nil, fmt.Errorf("%s %s: %w", strings.ToUpper(method), path, err)
			}
			ops = append(ops, parsed)
		}
	}
	return ops, nil
}

func parseSpecOperation(op *openapi3.Operation, pathItem *openapi3.PathItem, path, method, baseURL string, preserveNames bool, lim *specLimits) (*parsedOperation, error) {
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

	parameters, body, err := parseOperation(op, preserveNames, lim)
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
