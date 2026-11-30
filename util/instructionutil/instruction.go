// Copyright 2025 Google LLC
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

// Package instructionutil provides utilities to work with agent instructions.
package instructionutil

import (
	"fmt"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
)

// InjectSessionState populates state and artifact placeholders in template in a
// single left-to-right pass without rescanning substituted values. If template
// contains no '{' byte, it returns template, nil without reading session state
// or artifacts.
//
// Each matched {name} (or multi-brace {{name}}) placeholder strips leading and
// trailing braces and outer whitespace around name:
//   - State variables: name must be an underscore or a Unicode ID_Start
//     character followed by Unicode ID_Continue characters (excluding U+309B
//     and U+309C), optionally preceded by an app:, user:, or temp: prefix.
//     A nil state value renders as "", and any other value is formatted with
//     %v. Placeholders with invalid state names are left as literal text with
//     their braces intact.
//   - Artifacts: {artifact.file_name} loads the latest version of file_name
//     from the artifact service and inserts its text content (or "" for binary
//     inline data or an empty part).
//   - Literal escapes: a placeholder directly preceded by $ or \ (such as
//     "${key}", "${{key}}", or "\{key}") is left as literal text.
//   - Optional placeholders: appending ? directly to the name ({key?} or
//     {artifact.file_name?}) renders "" when the state key or artifact does
//     not exist.
//
// On failure, InjectSessionState returns "", err:
//   - Missing required state keys wrap
//     [google.golang.org/adk/v2/session.ErrStateKeyNotExist] and name the key
//     (and the agent when non-empty).
//   - Missing required artifacts wrap [io/fs.ErrNotExist] and name the artifact
//     (and the agent when non-empty). An artifact service that returns no
//     part counts as a missing artifact.
//   - When no artifact service is configured, any {artifact.*} placeholder,
//     required or optional, fails with an uninitialized artifact service error.
//   - Systemic state or artifact errors and context cancellation propagate even
//     on optional ? placeholders.
//
// ctx must be the context ADK passes to an InstructionProvider or
// GlobalInstructionProvider, or a non-nil [agent.Context] such as one passed to
// a callback, plugin callback, or tool. Any nil or other ReadonlyContext
// returns an "unexpected context type: %T" error, and a valid state placeholder
// when session state is unavailable returns a "session state is not available"
// error. InjectSessionState is safe for concurrent use when the underlying
// session state and artifact service of ctx are safe for concurrent use.
func InjectSessionState(ctx agent.ReadonlyContext, template string) (string, error) {
	switch c := ctx.(type) {
	case *icontext.ReadonlyContext:
		return llminternal.InjectSessionState(c.InvocationContext, template)
	case agent.Context:
		return llminternal.InjectContextState(c, template)
	}
	return "", fmt.Errorf("unexpected context type: %T", ctx)
}
