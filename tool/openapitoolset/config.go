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

// Endpoint identifies the HTTP target of a [RESTAPITool].
// The zero value has empty fields and is invalid for [NewTool] (Method is required).
// Endpoint is an immutable value type and safe for concurrent use.
type Endpoint struct {
	// BaseURL is the URL the path is appended to, such as the first server URL
	// of the specification. It may be empty.
	BaseURL string
	// Path is the path template, such as "/items/{id}". It may be empty.
	Path string
	// Method is the HTTP method. [NewTool] keeps the case the caller gave.
	Method string
}

// ToolConfig configures a standalone [RESTAPITool] constructed by [NewTool].
// The zero value is invalid because Name, Endpoint.Method, and Operation are required.
type ToolConfig struct {
	// Name is the tool name offered to the model (truncated to 60 runes). Required.
	Name string
	// Description describes the tool to the model.
	Description string
	// Endpoint specifies the target base URL, path template, and HTTP method. Endpoint.Method is required.
	Endpoint Endpoint
	// Operation is the OpenAPI 3 Operation object as a JSON-serializable map. Required (an empty
	// non-nil map[string]any{} is valid); normalized and deep-copied via JSON round trip at construction.
	// Note: because Go maps are unordered, request-body properties and first media type use sorted key order.
	Operation map[string]any
	// PreservePropertyNames keeps original operation parameter/property names instead of
	// converting them to snake_case. A name that is a reserved word still gets the
	// prefix "param_".
	PreservePropertyNames bool
}
