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

	"google.golang.org/genai"
)

// RESTAPITool is an immutable tool.Tool that describes one OpenAPI HTTP
// operation to the model through its function declaration.
// A zero-value *RESTAPITool is invalid: Declaration and Operation return nil,
// and Endpoint returns Endpoint{}.
// Safe for concurrent use after construction.
type RESTAPITool struct {
	initialized bool
	name        string
	description string
	endpoint    Endpoint
	operation   *orderedMap
	declSchema  map[string]any
}

// NewTool constructs a standalone [RESTAPITool] directly from a single OpenAPI Operation object.
//
// Preconditions: cfg.Name and cfg.Endpoint.Method must be non-empty, and cfg.Operation must be
// a non-nil JSON-serializable map (an empty map[string]any{} is valid).
// cfg.Operation is normalized and deep-copied, so caller mutations after NewTool returns do
// not affect the tool.
//
// Postconditions: returns an immutable *RESTAPITool with parsed parameters, declaration schema,
// Endpoint.Method preserved as supplied, and Name truncated to 60 runes without snake-casing.
// The operation's parameters, requestBody and 2xx response must be valid OpenAPI objects, and
// every schema type must be a JSON Schema type name: a type such as "Any" is an error.
// Failures: returns (nil, err) wrapping ErrInvalidToolConfig or ErrInvalidOperation.
func NewTool(cfg ToolConfig) (*RESTAPITool, error) {
	switch {
	case cfg.Name == "":
		return nil, fmt.Errorf("%w: Name is required", ErrInvalidToolConfig)
	case cfg.Endpoint.Method == "":
		return nil, fmt.Errorf("%w: Endpoint.Method is required", ErrInvalidToolConfig)
	case cfg.Operation == nil:
		return nil, fmt.Errorf("%w: Operation is required", ErrInvalidToolConfig)
	}
	op, err := normalizeFromGoMap(cfg.Operation, ErrInvalidOperation)
	if err != nil {
		return nil, err
	}
	details, err := parseOperation(op, cfg.PreservePropertyNames)
	if err != nil {
		return nil, err
	}
	return newRESTAPITool(truncateRunes(cfg.Name, maxToolNameLen), cfg.Description, cfg.Endpoint, op, details), nil
}

func newRESTAPITool(name, description string, endpoint Endpoint, op *orderedMap, details *parsedOpDetails) *RESTAPITool {
	return &RESTAPITool{
		initialized: true,
		name:        name,
		description: description,
		endpoint:    endpoint,
		operation:   op,
		declSchema:  details.schema,
	}
}

func (t *RESTAPITool) valid() bool {
	return t != nil && t.initialized
}

// Name returns the tool's name (at most 60 runes). Safe for concurrent use.
func (t *RESTAPITool) Name() string {
	if t == nil {
		return ""
	}
	return t.name
}

// Description returns the tool's description. Safe for concurrent use.
func (t *RESTAPITool) Description() string {
	if t == nil {
		return ""
	}
	return t.description
}

// IsLongRunning reports false. Safe for concurrent use.
func (t *RESTAPITool) IsLongRunning() bool {
	return false
}

// Endpoint returns the tool's HTTP endpoint (BaseURL, Path, and Method in the case the
// caller supplied). Safe for concurrent use.
func (t *RESTAPITool) Endpoint() Endpoint {
	if t == nil {
		return Endpoint{}
	}
	return t.endpoint
}

// Operation returns a deep copy of the tool's OpenAPI Operation object with null-valued
// keys removed. Null elements of arrays, and the contents of example, examples, default,
// const, enum, value and x- fields, are kept. It returns nil on a zero-value *RESTAPITool.
// Safe for concurrent use.
func (t *RESTAPITool) Operation() map[string]any {
	if !t.valid() {
		return nil
	}
	return dropNulls(toPlainValue(t.operation)).(map[string]any)
}

// Declaration returns a fresh copy of the tool's Gemini function declaration with
// ParametersJsonSchema set to {properties, required, title, type: "object"}, or nil on a
// zero-value *RESTAPITool. Safe for concurrent use.
func (t *RESTAPITool) Declaration() *genai.FunctionDeclaration {
	if !t.valid() {
		return nil
	}
	return &genai.FunctionDeclaration{
		Name:                 t.name,
		Description:          t.description,
		ParametersJsonSchema: toPlainValue(t.declSchema),
	}
}
