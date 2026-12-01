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

import "errors"

var (
	// ErrNoSpec indicates that neither a non-empty Spec nor SpecText was provided to New.
	ErrNoSpec = errors.New("openapitoolset: no OpenAPI specification provided")
	// ErrUnsupportedSpecType indicates an unknown Config.SpecType value.
	ErrUnsupportedSpecType = errors.New("openapitoolset: unsupported spec type")
	// ErrInvalidSpec indicates a malformed OpenAPI document or non-object root value.
	ErrInvalidSpec = errors.New("openapitoolset: invalid OpenAPI specification")
	// ErrExternalRef indicates an external JSON Reference ($ref not starting with "#").
	ErrExternalRef = errors.New("openapitoolset: external references not supported")
	// ErrInvalidOperation indicates an OpenAPI Operation that fails parsing or validation.
	ErrInvalidOperation = errors.New("openapitoolset: invalid operation")
	// ErrInvalidToolConfig indicates an invalid Config passed to New or ToolConfig passed to NewTool.
	ErrInvalidToolConfig = errors.New("openapitoolset: invalid tool configuration")
	// ErrMissingAuthCredential indicates a missing or incomplete credential required to request authorization.
	ErrMissingAuthCredential = errors.New("openapitoolset: missing auth credential")
	// ErrInvalidAuthConfig indicates an incompatible auth scheme and credential combination.
	ErrInvalidAuthConfig = errors.New("openapitoolset: invalid auth configuration")
)
