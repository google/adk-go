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
	if err := checkYAMLAliases(data); err != nil {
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

// maxAliasNodes caps how many nodes the YAML aliases in a spec may add when
// they are expanded. The YAML decoder kin-openapi uses builds a separate copy
// of the anchored node for every alias it meets, so a spec of under a
// kilobyte whose anchors each alias the one before nine times expands to
// hundreds of millions of nodes and exhausts memory inside the loader, before
// [maxExpandedNodes] is checked. The decoder's own alias limit is a ratio of
// aliases to nodes, which that shape stays far below. Real specs that use
// anchors add a few hundred nodes at most.
const maxAliasNodes = 100_000

var errTooManyAliasNodes = fmt.Errorf("its YAML aliases expand to more than %d nodes", maxAliasNodes)

// checkYAMLAliases returns errTooManyAliasNodes when expanding the aliases in
// data would add more than maxAliasNodes nodes. It parses data into a node
// tree, where an alias stays a pointer to its anchor, and computes each
// anchor's expanded size once. JSON has no aliases, so a JSON document is not
// parsed twice; data that does not parse is left for the loader to report.
func checkYAMLAliases(data []byte) error {
	if json.Valid(data) {
		return nil
	}
	var root yaml.Node
	if err := yaml.Unmarshal(data, &root); err != nil {
		return nil
	}
	c := aliasCounter{sizes: map[*yaml.Node]int{}, open: map[*yaml.Node]bool{}}
	if !c.walk(&root) {
		return errTooManyAliasNodes
	}
	return nil
}

// aliasCounter adds up the nodes a YAML tree's aliases expand to.
type aliasCounter struct {
	// added is the number of nodes the aliases met so far add.
	added int
	// sizes holds the expanded size of each node already measured, capped at
	// maxAliasNodes+1.
	sizes map[*yaml.Node]int
	// open holds the nodes being measured, so that an anchor whose value
	// aliases itself, which the decoder rejects, does not recurse forever.
	open map[*yaml.Node]bool
}

// walk visits the nodes of the tree at n as written, adding the expanded size
// of each alias's anchor. It reports false once the aliases add more than
// maxAliasNodes nodes.
func (c *aliasCounter) walk(n *yaml.Node) bool {
	if n.Kind == yaml.AliasNode {
		c.added += c.size(n.Alias)
		return c.added <= maxAliasNodes
	}
	for _, child := range n.Content {
		if !c.walk(child) {
			return false
		}
	}
	return true
}

// size returns how many nodes n expands to with its aliases followed, capped
// at maxAliasNodes+1 so that the count cannot overflow.
func (c *aliasCounter) size(n *yaml.Node) int {
	if n == nil || c.open[n] {
		return 1
	}
	if s, ok := c.sizes[n]; ok {
		return s
	}
	c.open[n] = true
	defer delete(c.open, n)
	s := 1
	if n.Kind == yaml.AliasNode {
		s = c.size(n.Alias)
	} else {
		for _, child := range n.Content {
			if s += c.size(child); s > maxAliasNodes {
				s = maxAliasNodes + 1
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

	var ops []*parsedOperation
	budget := newSchemaBudget()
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
			parsed, err := parseSpecOperation(op, pathItem, path, method, baseURL, preserveNames, budget)
			if err != nil {
				return nil, fmt.Errorf("%s %s: %w", strings.ToUpper(method), path, err)
			}
			ops = append(ops, parsed)
		}
	}
	return ops, nil
}

func parseSpecOperation(op *openapi3.Operation, pathItem *openapi3.PathItem, path, method, baseURL string, preserveNames bool, budget *schemaBudget) (*parsedOperation, error) {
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

	parameters, body, err := parseOperation(op, preserveNames, budget)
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
