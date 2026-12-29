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

// InjectSessionState populates values in the instruction template, e.g. state,
// artifact, etc.
//   - There can be placeholders like {key_name} that will be resolved by ADK
//     at runtime using session state and context.
//   - key_name must be an underscore or a Unicode ID_Start character
//     followed by Unicode ID_Continue characters, optionally after an
//     app:, user: or temp: prefix; otherwise the placeholder is left
//     as literal text.
//   - An object, a list or a float from the state is written as JSON.
//   - {artifact.key_name} can be used to insert the text content of the
//     artifact named key_name.
//   - A placeholder directly preceded by $ or \ is treated as a literal,
//     so "${key_name}", "${{key_name}}" and "\{key_name}" are left as is.
//
// If the state variable or artifact does not exist, the agent will raise an
// error. If you want to ignore the error, you can append a ? to the
// variable name as in {var?}.
//
// ctx is the context ADK passes to an InstructionProvider, or an
// [agent.Context], such as the one ADK passes to a callback, a plugin
// callback or a tool. Any other ReadonlyContext returns an error, as does a
// state placeholder when the context has no state.
func InjectSessionState(ctx agent.ReadonlyContext, template string) (string, error) {
	switch c := ctx.(type) {
	case *icontext.ReadonlyContext:
		return llminternal.InjectSessionState(c.InvocationContext, template)
	case agent.Context:
		return llminternal.InjectContextState(c, template)
	}
	return "", fmt.Errorf("unexpected context type: %T", ctx)
}
