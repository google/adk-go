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

// Package tooltype defines the gen_ai.tool.type values and the internal
// Reporter interface built-in tools implement to report their semantic
// convention tool type.
package tooltype

// Type is a gen_ai.tool.type attribute value.
type Type string

const (
	// Function is a client-side tool that executes a predefined function with
	// model-generated parameters.
	Function Type = "function"
	// Extension is an agent-side tool that directly calls an external API.
	Extension Type = "extension"
	// Datastore is a tool that queries external data for retrieval or knowledge
	// updates.
	Datastore Type = "datastore"
)

// Reporter is implemented by built-in tools that know their gen_ai.tool.type.
// Framework routing and agent-delegation tools omit it because no documented
// semconv category fits them. Because Type lives in an internal package,
// external tools cannot implement Reporter.
type Reporter interface {
	GenAIToolType() Type
}

// Resolve returns the gen_ai.tool.type reported by tool, or empty if unknown.
func Resolve(tool any) Type {
	if r, ok := tool.(Reporter); ok {
		return r.GenAIToolType()
	}
	return ""
}
